"""Shared RDX1/RDX2 binary stdio protocol codec for C++ `duplex_s2s_cli --stream-stdio`."""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import struct
from typing import Any, Callable, Deque, Optional, Sequence

CMD_QUIT = 0
CMD_STEP = 1
CMD_RESET = 2
CMD_SET_PARAMS = 3

HANDSHAKE_FMT = "<4siiii"
HANDSHAKE_SIZE = struct.calcsize(HANDSHAKE_FMT)  # 20 bytes

FRAME_HDR_FMT = "<BBBBiifI"
FRAME_HDR_SIZE = struct.calcsize(FRAME_HDR_FMT)  # 20 bytes

V2_EXTRA_FMT = "<If"
V2_EXTRA_SIZE = struct.calcsize(V2_EXTRA_FMT)  # 8 bytes

CONTROL_NAMES: dict[int, str] = {
    65530: "<|duplex_sil|>",
    65531: "<|agent_bos|>",
    65532: "<|agent_eos|>",
    65533: "<|tool_pad|>",
    65534: "<|tool_call|>",
    65535: "<|tool_end|>",
}


@dataclass(frozen=True)
class RdxHandshake:
    magic: bytes
    proto_v2: bool
    in_sr: int
    out_sr: int
    in_frame_samples: int
    out_frame_samples: int

    @property
    def in_frame_bytes(self) -> int:
        return self.in_frame_samples * 4

    @property
    def out_frame_bytes(self) -> int:
        return self.out_frame_samples * 4


def parse_handshake(raw: bytes) -> RdxHandshake:
    if len(raw) != HANDSHAKE_SIZE:
        raise ValueError(f"Expected {HANDSHAKE_SIZE}-byte RDX handshake, got {len(raw)}")
    magic, in_sr, out_sr, in_f, out_f = struct.unpack(HANDSHAKE_FMT, raw)
    if magic not in (b"RDX1", b"RDX2"):
        raise RuntimeError(f"Unexpected RDX handshake magic: {magic!r}")
    if in_sr <= 0 or out_sr <= 0 or in_f <= 0 or out_f <= 0:
        raise RuntimeError(
            f"Invalid RDX handshake parameters: in_sr={in_sr}, out_sr={out_sr}, in_f={in_f}, out_f={out_f}"
        )
    return RdxHandshake(
        magic=magic,
        proto_v2=(magic == b"RDX2"),
        in_sr=in_sr,
        out_sr=out_sr,
        in_frame_samples=in_f,
        out_frame_samples=out_f,
    )


def encode_step_request(pcm_f32_bytes: bytes, expected_bytes: int) -> bytes:
    if len(pcm_f32_bytes) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes PCM, got {len(pcm_f32_bytes)}")
    return bytes((CMD_STEP,)) + pcm_f32_bytes


def encode_reset_request() -> bytes:
    return bytes((CMD_RESET,))


def encode_quit_request() -> bytes:
    return bytes((CMD_QUIT,))


def encode_set_params_request(temperature: float, top_p: float, rep_penalty: float) -> bytes:
    return bytes((CMD_SET_PARAMS,)) + struct.pack(
        "<fff", float(temperature), float(top_p), float(rep_penalty)
    )


class AsyncRdxEngineClient:
    """Async client for `duplex_s2s_cli --stream-stdio` with timeouts and stderr draining."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        startup_timeout: float = 60.0,
        step_timeout: float = 10.0,
        on_stderr: Optional[Callable[[str], None]] = None,
        max_stderr_lines: int = 80,
    ) -> None:
        self.cmd = [str(c) for c in cmd]
        self.startup_timeout = float(startup_timeout)
        self.step_timeout = float(step_timeout)
        self.on_stderr = on_stderr
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.handshake: Optional[RdxHandshake] = None
        self._stderr_lines: Deque[str] = deque(maxlen=max_stderr_lines)
        self._stderr_task: Optional[asyncio.Task[None]] = None
        self._io_lock = asyncio.Lock()

    @property
    def recent_stderr(self) -> str:
        return "\n".join(self._stderr_lines)

    async def _drain_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        try:
            while True:
                line = await self.proc.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                self._stderr_lines.append(text)
                if self.on_stderr is not None:
                    self.on_stderr(text)
        except asyncio.CancelledError:
            pass

    async def start(self) -> RdxHandshake:
        self.proc = await asyncio.create_subprocess_exec(
            *self.cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        try:
            raw_hdr = await asyncio.wait_for(
                self.proc.stdout.readexactly(HANDSHAKE_SIZE),
                timeout=self.startup_timeout,
            )
            self.handshake = parse_handshake(raw_hdr)
            return self.handshake
        except Exception as exc:
            await self.close()
            tail = self.recent_stderr
            detail = f" (stderr: {tail})" if tail else ""
            raise RuntimeError(f"RDX engine startup handshake failed: {exc}{detail}") from exc

    async def step(self, pcm_f32_bytes: bytes) -> tuple[dict[str, Any], bytes]:
        if self.proc is None or self.handshake is None:
            raise RuntimeError("RDX engine client is not started")
        assert self.proc.stdin is not None and self.proc.stdout is not None
        hs = self.handshake
        req = encode_step_request(pcm_f32_bytes, hs.in_frame_bytes)
        async with self._io_lock:
            self.proc.stdin.write(req)
            await asyncio.wait_for(self.proc.stdin.drain(), timeout=self.step_timeout)

            hdr = await asyncio.wait_for(
                self.proc.stdout.readexactly(FRAME_HDR_SIZE),
                timeout=self.step_timeout,
            )
            msg_type, is_silent, fade_out, user_state, tok_id, tool_tok, lat_ms, text_len = struct.unpack(
                FRAME_HDR_FMT, hdr
            )
            if msg_type != CMD_STEP:
                raise RuntimeError(f"Unexpected RDX frame response type={msg_type}")

            text_bytes = (
                await asyncio.wait_for(self.proc.stdout.readexactly(text_len), timeout=self.step_timeout)
                if text_len > 0
                else b""
            )
            user_text = ""
            ttfa_ms = 0.0
            if hs.proto_v2:
                v2_hdr = await asyncio.wait_for(
                    self.proc.stdout.readexactly(V2_EXTRA_SIZE), timeout=self.step_timeout
                )
                user_len, ttfa_ms = struct.unpack(V2_EXTRA_FMT, v2_hdr)
                if user_len > 0:
                    user_bytes = await asyncio.wait_for(
                        self.proc.stdout.readexactly(user_len), timeout=self.step_timeout
                    )
                    user_text = user_bytes.decode("utf-8", errors="replace")

            pcm_out = await asyncio.wait_for(
                self.proc.stdout.readexactly(hs.out_frame_bytes),
                timeout=self.step_timeout,
            )
            meta: dict[str, Any] = {
                "type": "meta",
                "token_id": int(tok_id),
                "tool_token_id": int(tool_tok),
                "control": CONTROL_NAMES.get(int(tok_id), ""),
                "text": text_bytes.decode("utf-8", errors="replace"),
                "user_text": user_text,
                "user_final": (user_state == 2),
                "ttfa_ms": round(float(ttfa_ms), 1),
                "latency_ms": round(float(lat_ms), 2),
                "is_silent": bool(is_silent),
                "fade_out": bool(fade_out),
            }
            return meta, pcm_out

    async def reset(self) -> None:
        if self.proc is None or self.handshake is None:
            raise RuntimeError("RDX engine client is not started")
        assert self.proc.stdin is not None and self.proc.stdout is not None
        async with self._io_lock:
            self.proc.stdin.write(encode_reset_request())
            await asyncio.wait_for(self.proc.stdin.drain(), timeout=self.step_timeout)
            ack = await asyncio.wait_for(self.proc.stdout.readexactly(1), timeout=self.step_timeout)
            if ack != bytes((CMD_RESET,)):
                raise RuntimeError(f"Unexpected RDX reset ack: {ack!r}")

    async def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None and proc.returncode is None:
            try:
                if proc.stdin is not None and not proc.stdin.is_closing():
                    proc.stdin.write(encode_quit_request())
                    await asyncio.wait_for(proc.stdin.drain(), timeout=1.0)
                    proc.stdin.close()
            except Exception:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.5)
            except asyncio.TimeoutError:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except asyncio.CancelledError:
                pass
            self._stderr_task = None
