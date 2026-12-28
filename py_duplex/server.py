"""Unified Full-Duplex Web & Mobile Server (`v4.2-stream`) for RWKV-Duplex.

Serves:
  - `GET /`                         : Full-Duplex Web Console (`web/index.html`)
  - `GET /ws`                       : Full-Duplex Binary PCM16 + JSON WebSocket
  - `GET /api/info`                 : Runtime probe (model, VRAM, streaming mode, voices) for Mobile & Web
  - `GET /api/voices`               : Canonical built-in 8-character voice catalog
  - `GET /mobile-bundle/{rel_path}` : Authenticated offline mobile ONNX + 8-voice pack & SHA-256 `manifest.json`
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hmac
import json
import logging
import math
import queue
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, suppress
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import torch
from aiohttp import WSMsgType, web

from py_duplex.audio_utils import FRAME_BYTES, pcm16_rms, pcm_f32_to_i16_b64
from py_duplex.config import BUNDLE_DIR, WEB_DIR, DuplexConfig, resolve_engine_command
from py_duplex.dsh_live_tools import DshLiveToolExecutor
from py_duplex.engine_client import EngineProcessError, V4Client
from py_duplex.tts_synth import AssistantSynth
from py_duplex.voices import (
    VOICE_PERSONAS,
    build_persona_system_prompt,
    get_voice,
    list_voice_dicts,
)

MAX_FRAMES = 30 * 1000 // 80
DEFAULT_VAD_THRESH = 0.012
MIN_VAD_THRESH = 0.003
MAX_VAD_THRESH = 0.08
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; style-src 'self'; "
        "script-src 'self'; connect-src 'self' ws: wss:; worker-src 'self'; "
        "object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
    ),
}
log = logging.getLogger("duplex")


async def _await_uninterruptible(fut):
    """Drains a thread-pool future even if the surrounding asyncio task is cancelled."""
    cancelled = False
    while True:
        try:
            res = await fut
            break
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError
    return res


def _config_from_args(args: Any) -> DuplexConfig:
    if isinstance(args, DuplexConfig):
        return args
    defaults = DuplexConfig()
    models_raw = getattr(args, "models_dir", None)
    remote_gpu = getattr(args, "remote_gpu_id", None)
    cmix_raw = getattr(args, "cmix_sparse", None)
    return DuplexConfig(
        profile=getattr(args, "profile", None) or defaults.profile,
        gpu_id=int(getattr(args, "gpu_id", defaults.gpu_id)),
        remote_gpu_id=int(remote_gpu) if remote_gpu is not None else None,
        ssh_host=getattr(args, "ssh_host", None),
        remote_dir=getattr(args, "remote_dir", None) or defaults.remote_dir,
        models_dir=Path(models_raw) if models_raw is not None else defaults.models_dir,
        cli_bin=getattr(args, "cli_bin", None),
        model=getattr(args, "model", None),
        vocab=getattr(args, "vocab", None),
        sensevoice=getattr(args, "sensevoice", None),
        ctrl_adapter=getattr(args, "ctrl_adapter", None),
        ctrl_miss=getattr(args, "ctrl_miss", None),
        content_proj=getattr(args, "content_proj", None),
        content_miss=getattr(args, "content_miss", None),
        sys_prompt_file=getattr(args, "sys_prompt_file", None),
        sv_left_ctx=int(getattr(args, "sv_left_ctx", defaults.sv_left_ctx)),
        lookahead_lfr=int(getattr(args, "lookahead_lfr", defaults.lookahead_lfr)),
        cmix_sparse=str(cmix_raw) if cmix_raw else defaults.cmix_sparse,
        wkv16=bool(getattr(args, "wkv16", defaults.wkv16)),
        gpu_embedding=bool(getattr(args, "gpu_embedding", defaults.gpu_embedding)),
        no_sv_tp=bool(getattr(args, "no_sv_tp", defaults.no_sv_tp)),
        voice=getattr(args, "voice", None) or defaults.voice,
        tts_backend=getattr(args, "tts_backend", None) or defaults.tts_backend,
        tts_size=getattr(args, "tts_size", None) or defaults.tts_size,
        tts_model=getattr(args, "tts_model", None),
        vocoder_model=getattr(args, "vocoder_model", None),
        tts_max_seq_len=int(getattr(args, "tts_max_seq_len", defaults.tts_max_seq_len)),
        tts_chunk_size=int(getattr(args, "tts_chunk_size", defaults.tts_chunk_size)),
        host=getattr(args, "host", None) or defaults.host,
        port=int(getattr(args, "port", defaults.port)),
        token=str(getattr(args, "token", "") or ""),
        search=bool(getattr(args, "search", defaults.search)),
    )


class Runtime:
    """Owns the native C++/HIP/CUDA engine worker and 24 kHz streaming TTS synthesizer."""

    def __init__(self, args: Any):
        self.cfg = _config_from_args(args)
        self.args = args
        self.native = ThreadPoolExecutor(1, "duplex")
        self.voice = ThreadPoolExecutor(1, "synth")
        self.tools = DshLiveToolExecutor() if self.cfg.search else None
        self.busy = False
        self.engine: Optional[V4Client] = None
        self.synth: Optional[AssistantSynth] = None
        self._active_system_prompt: Optional[str] = None

    def engine_info(self):
        ready = getattr(self.engine, "ready_info", None) or {}
        voices = self.synth.available_voices() if self.synth is not None else list_voice_dicts()
        active_voice = getattr(self.synth, "active_speaker", self.cfg.voice)
        return {
            "profile": self.cfg.resolved_profile(),
            "model_name": ready.get("model_name", ""),
            "model_layers": ready.get("model_layers", 0),
            "model_hidden_size": ready.get("model_hidden_size", 0),
            "quantized": bool(ready.get("quantized", False)),
            "vram_used_mib": ready.get("vram_used_mib", 0.0),
            "use_wkv32": bool(ready.get("use_wkv32", True)),
            "streaming_segments": bool(ready.get("streaming_segments", False)),
            "supports_system_prompt": bool(ready.get("supports_system_prompt", False)),
            "tts_backend": self.cfg.tts_backend,
            "tts_size": self.cfg.tts_size,
            "tts_chunk_size": self.cfg.tts_chunk_size,
            "voices": voices,
            "voice": active_voice,
        }

    def has_voice(self, voice_id: str) -> bool:
        if self.synth is None:
            return False
        return bool(self.synth.has_voice(voice_id))

    def set_voice(self, voice_id: str) -> bool:
        if self.synth is None:
            return False
        return bool(self.synth.set_voice(voice_id))

    def load_voice(self):
        if self.cfg.tts_backend == "zipvoice":
            self.synth = AssistantSynth(
                self.cfg.models_dir, "cpu", self.cfg.voice, tts_backend="zipvoice", chunk_size=0
            )
            return
        torch.cuda.set_device(self.cfg.gpu_id)
        device = f"cuda:{self.cfg.gpu_id}"
        self.synth = AssistantSynth(
            self.cfg.models_dir,
            device,
            self.cfg.voice,
            tts_backend=self.cfg.tts_backend,
            tts_size=self.cfg.tts_size,
            max_seq_len=self.cfg.tts_max_seq_len,
            chunk_size=self.cfg.tts_chunk_size,
            tts_model=self.cfg.tts_model,
            vocoder_model=self.cfg.vocoder_model,
        )

    def _desired_persona_prompt(self) -> Optional[str]:
        if self._active_system_prompt:
            return self._active_system_prompt
        if self.cfg.sys_prompt_file:
            return None
        active_vid = (getattr(self.synth, "active_speaker", None) or self.cfg.voice or "").strip().lower()
        if active_vid in VOICE_PERSONAS:
            return build_persona_system_prompt(active_vid)
        return None

    def _restart_engine_on_native_thread(self) -> None:
        old = self.engine
        self.engine = None
        if old is not None:
            with suppress(Exception):
                old._force_terminate()
        cmd = resolve_engine_command(self.cfg)
        new_eng = V4Client(cmd, self.cfg.gpu_id)
        self.engine = new_eng
        if new_eng.ready_info.get("supports_system_prompt"):
            prompt = self._desired_persona_prompt()
            if prompt:
                new_eng.call({"cmd": "set_system_prompt", "system_prompt": prompt})

    def _call_sync_with_recovery(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.engine is not None
        if self.engine.proc.poll() is not None:
            log.error(
                "Native duplex_v4_cli exited unexpectedly (returncode=%s); restarting V4Client...",
                self.engine.proc.returncode,
            )
            self._restart_engine_on_native_thread()
        assert self.engine is not None
        try:
            return self.engine.call(payload)
        except EngineProcessError as exc:
            log.error("Native duplex_v4_cli failed during '%s': %s; restarting V4Client...", payload.get("cmd"), exc)
            try:
                self._restart_engine_on_native_thread()
            except Exception:
                log.exception("Failed to restart V4Client after crash")
            raise

    async def lifespan(self, app):
        loop = asyncio.get_running_loop()
        cmd = resolve_engine_command(self.cfg)
        self.engine = await loop.run_in_executor(self.native, V4Client, cmd, self.cfg.gpu_id)
        try:
            await loop.run_in_executor(self.voice, self.load_voice)
            # Sync initial character persona prompt at startup unless --sys-prompt-file is explicitly configured
            if (
                not self.cfg.sys_prompt_file
                and self.engine.ready_info.get("supports_system_prompt")
                and self.cfg.voice.lower() in VOICE_PERSONAS
            ):
                prompt = build_persona_system_prompt(self.cfg.voice)
                self._active_system_prompt = prompt
                await self.call("set_system_prompt", system_prompt=prompt)
            yield
        finally:
            if self.tools is not None:
                with suppress(Exception):
                    self.tools.close()
            if self.engine is not None:
                try:
                    await asyncio.wait_for(
                        loop.run_in_executor(self.native, self.engine.close),
                        timeout=4.0,
                    )
                except Exception:
                    proc = getattr(self.engine, "proc", None)
                    if proc is not None and proc.poll() is None:
                        with suppress(Exception):
                            proc.terminate()
                        try:
                            await asyncio.to_thread(proc.wait, 2.0)
                        except Exception:
                            with suppress(Exception):
                                proc.kill()
                            with suppress(Exception):
                                await asyncio.to_thread(proc.wait, 1.0)
            self.native.shutdown(wait=False, cancel_futures=True)
            self.voice.shutdown(wait=False, cancel_futures=True)

    async def call(self, cmd, **kwargs):
        assert self.engine is not None
        return await asyncio.get_running_loop().run_in_executor(
            self.native, self._call_sync_with_recovery, dict(cmd=cmd, **kwargs)
        )

    async def call_stream(self, cmd, **kwargs):
        assert self.engine is not None
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def worker():
            try:
                assert self.engine is not None
                if self.engine.proc.poll() is not None:
                    log.error(
                        "Native duplex_v4_cli exited before '%s' stream (returncode=%s); restarting V4Client...",
                        cmd,
                        self.engine.proc.returncode,
                    )
                    self._restart_engine_on_native_thread()
                assert self.engine is not None
                for kind, obj in self.engine.call_stream(dict(cmd=cmd, **kwargs)):
                    loop.call_soon_threadsafe(q.put_nowait, (kind, obj))
            except EngineProcessError as exc:
                log.error("Native duplex_v4_cli crashed during streaming '%s': %s; restarting V4Client...", cmd, exc)
                try:
                    self._restart_engine_on_native_thread()
                except Exception:
                    log.exception("Failed to restart V4Client after stream crash")
                loop.call_soon_threadsafe(q.put_nowait, ("err", exc))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("err", exc))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, ("eof", None))

        fut = loop.run_in_executor(self.native, worker)
        try:
            while True:
                kind, obj = await q.get()
                if kind in ("segment", "done"):
                    yield kind, obj
                    if kind == "done":
                        break
                elif kind == "err":
                    raise obj
                else:
                    break
        finally:
            await _await_uninterruptible(fut)

    async def audio(self, segments):
        assert self.synth is not None
        waves = await asyncio.get_running_loop().run_in_executor(
            self.voice, self.synth.synth_turn_segments, segments
        )
        return [pcm_f32_to_i16_b64(wave) for wave in waves]

    async def audio_stream(self, segments):
        assert self.synth is not None
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        cancel_ev = threading.Event()

        def worker():
            try:
                for seg, wave in zip(segments, self.synth.iter_turn_segments(segments), strict=True):
                    if cancel_ev.is_set():
                        break
                    b64 = pcm_f32_to_i16_b64(wave)
                    loop.call_soon_threadsafe(q.put_nowait, ("clip", seg, b64))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("err", exc, None))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, ("done", None, None))

        fut = loop.run_in_executor(self.voice, worker)
        try:
            while True:
                kind, a, b = await q.get()
                if kind == "clip":
                    yield a, b
                elif kind == "err":
                    raise a
                else:
                    break
        finally:
            cancel_ev.set()
            await _await_uninterruptible(fut)

    async def tts_chunk_stream(self, seg_queue: queue.Queue, cancel_ev: threading.Event):
        assert self.synth is not None
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def worker():
            prev_raw = None
            prev_txt = ""
            try:
                while not cancel_ev.is_set():
                    try:
                        seg = seg_queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if seg is None or cancel_ev.is_set():
                        break
                    seg_idx = int(seg["seg_idx"])
                    chunk_idx = 0
                    seg_txt = str(seg.get("text", "")).strip()
                    if seg_txt.endswith(("，", ",", "、", "：")):
                        pause_s = 0.045
                    elif seg_txt.endswith(("。", "！", "？", "!", "?", "；")):
                        pause_s = 0.115
                    else:
                        pause_s = 0.06
                    for wav_chunk, is_last, full_raw, clean_txt in self.synth.iter_segment_chunks(
                        seg,
                        prev_raw=prev_raw,
                        prev_txt=prev_txt,
                        add_tail_pause_s=pause_s,
                        cancel_ev=cancel_ev,
                    ):
                        if cancel_ev.is_set():
                            break
                        b64 = pcm_f32_to_i16_b64(wav_chunk)
                        loop.call_soon_threadsafe(
                            q.put_nowait, ("chunk", seg_idx, chunk_idx, bool(is_last), b64)
                        )
                        chunk_idx += 1
                        if is_last and full_raw is not None:
                            prev_raw = full_raw
                            prev_txt = clean_txt
                    if chunk_idx == 0 and not cancel_ev.is_set():
                        # Empty/tag-only segment produced 0 audio samples -> emit completion marker
                        loop.call_soon_threadsafe(
                            q.put_nowait, ("chunk", seg_idx, 0, True, "")
                        )
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("err", exc, 0, False, ""))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, ("done", None, 0, False, ""))

        fut = loop.run_in_executor(self.voice, worker)
        try:
            while True:
                kind, a, b, c, d = await q.get()
                if kind == "chunk":
                    yield a, b, c, d
                elif kind == "err":
                    raise a
                else:
                    break
        finally:
            cancel_ev.set()
            seg_queue.put(None)
            await _await_uninterruptible(fut)


class Session:
    """Single active full-duplex WebSocket call session with exact segment-ACK rollback."""

    def __init__(self, runtime, ws):
        self.rt = runtime
        self.ws = ws
        self.job = None
        self._cancel_ev = None
        self._turn_lock = asyncio.Lock()
        self._finalize_lock = asyncio.Lock()
        self.serial = 0
        self.active = False
        self.turn_id = 0
        self.turn_done = False
        self.native_busy = False
        self.vad_thresh = DEFAULT_VAD_THRESH
        self.chunks_sent = 0
        self.sent = self.played = self.total = 0
        self._pending_confirms: list[tuple[int, int]] = []
        self._empty_segments: set[int] = set()
        self._pcm_buf = bytearray()
        self.preroll = deque(maxlen=5)
        self._turn_audio_frames = []
        self.clear_input()

    def clear_input(self):
        self.preroll.clear()
        self.frames = []
        self.quiet = self.voiced = 0

    async def emit(self, kind, **data):
        await self.ws.send_json(dict(type=kind, **data))

    async def cancel_job(self):
        if self._cancel_ev is not None:
            self._cancel_ev.set()
        if self.job and self.job is not asyncio.current_task():
            self.job.cancel()
            with suppress(asyncio.CancelledError):
                await self.job
            self.job = None
        self._cancel_ev = None

    async def _flush_pending_confirms(self):
        if not self._pending_confirms or self.native_busy:
            return
        pending = list(self._pending_confirms)
        self._pending_confirms.clear()
        for tid, sidx in pending:
            await self.rt.call("confirm_played", turn_id=(tid or self.turn_id), seg_idx=sidx)

    async def _confirm_one_segment(self, seg_idx: int):
        self.played += 1
        if self.native_busy:
            self._pending_confirms.append((self.turn_id, seg_idx))
        else:
            await self._flush_pending_confirms()
            await self.rt.call("confirm_played", turn_id=self.turn_id, seg_idx=seg_idx)

    async def finish(
        self,
        aborted: bool,
        *,
        turn_id: Optional[int] = None,
        reason: str = "",
    ):
        if turn_id is not None and self.serial != turn_id:
            return
        if not self.active:
            return
        fin_serial = self.serial
        fin_reason = reason or ("barge_in" if aborted else "done")
        self.active = False
        if aborted:
            await self.emit("stop", id=fin_serial, reason=fin_reason)
        await self.cancel_job()
        async with self._finalize_lock:
            try:
                await self._flush_pending_confirms()
                result = await self.rt.call("finalize", aborted=aborted)
            except EngineProcessError as exc:
                log.warning("Engine unavailable during finalize(aborted=%s): %s", aborted, exc)
                self._pending_confirms.clear()
                result = {"parity_diff": 0.0, "confirmed_turns": 0}
            await self.emit(
                "finish",
                id=fin_serial,
                played=self.played,
                aborted=aborted,
                reason=fin_reason,
                parity=result.get("parity_diff", 0.0),
                history=result.get("confirmed_turns", 0),
            )
            if self.serial == fin_serial:
                self._turn_audio_frames = []
                self._pending_confirms.clear()
                self._empty_segments.clear()
                self.clear_input()

    async def _abort_and_drain_turn(self, reason: str = "reset"):
        await self.finish(True, reason=reason)
        if self._finalize_lock.locked():
            async with self._finalize_lock:
                pass
        await self.cancel_job()

    async def begin(self, text=None):
        async with self._turn_lock:
            captured_frames = list(self.frames) if text is None else []
            await self._abort_and_drain_turn(reason="reset")
            self.serial += 1
            my_serial = self.serial
            self.active = True
            self.turn_id = 0
            self.turn_done = False
            self.native_busy = False
            self.chunks_sent = 0
            self.sent = self.played = self.total = 0
            self._pending_confirms.clear()
            self._empty_segments.clear()
            if text is None:
                self._turn_audio_frames = captured_frames
                payload = dict(
                    cmd="begin_turn_audio",
                    pcm_i16_b64=base64.b64encode(b"".join(captured_frames)).decode("ascii"),
                )
                label = f"语音消息 · {len(captured_frames)*0.08:.1f} 秒"
            else:
                self._turn_audio_frames = []
                payload = dict(cmd="begin_turn", user_text=text)
                label = text
            self.clear_input()
            await self.emit("begin", id=my_serial, text=label)
            self.job = asyncio.create_task(self.respond(payload, turn_serial=my_serial))

    async def _run_tool_step(self, turn, attempt):
        name = str(turn.get("tool_name") or "")
        raw_args = turn.get("tool_args_json")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else {}
        except Exception:
            args = {}
        if not isinstance(args, dict):
            args = {}

        if name == "no_tool":
            return name, True, str(args.get("reason") or "")

        if self.rt.tools and name in {"web_search", "web_fetch"}:
            if attempt >= 2:
                return (
                    name,
                    False,
                    "工具调用次数已达上限，请直接基于已有检索结果自然回答，不要再调用工具。",
                )
            await self.emit("notice", text="正在联网搜索" if name == "web_search" else "正在读取网页")
            try:
                result, ok, _ = await asyncio.wait_for(
                    asyncio.to_thread(self.rt.tools.execute, name, args),
                    12,
                )
                return name, ok, result
            except asyncio.CancelledError:
                raise
            except Exception:
                log.warning("Live tool '%s' execution failed", name, exc_info=True)
                await self.emit("notice", text="搜索不可用，正在生成本地回复")
                return (
                    name,
                    False,
                    "当前无法联网，请直接说明限制，依据已有信息回答，不再请求工具。",
                )

        if attempt >= 2:
            return (
                name,
                False,
                "工具调用次数已达上限，请直接基于已有检索结果自然回答，不要再调用工具。",
            )
        if attempt == 0:
            await self.emit("notice", text="本次会话未执行联网请求")
        return name, False, "当前无法联网，请直接说明限制，依据已有信息回答，不再请求工具。"

    async def _respond_streaming(self, payload, my_serial: int):
        seg_queue: queue.Queue = queue.Queue()
        cancel_ev = threading.Event()
        self._cancel_ev = cancel_ev

        async def pump_tts():
            async with aclosing(self.rt.tts_chunk_stream(seg_queue, cancel_ev)) as stream:
                async for seg_idx, chunk_idx, is_last, pcm_b64 in stream:
                    if pcm_b64:
                        self.chunks_sent += 1
                    if is_last:
                        self.sent += 1
                        if not pcm_b64:
                            self._empty_segments.add(seg_idx)
                    await self.emit(
                        "audio",
                        id=my_serial,
                        index=seg_idx,
                        chunk=chunk_idx,
                        is_last=is_last,
                        pcm=pcm_b64,
                    )
                    if is_last and not pcm_b64 and self.played == seg_idx:
                        await self._confirm_one_segment(seg_idx)

        tts_task = asyncio.create_task(pump_tts())
        try:
            async def run_stream_call(req_kwargs):
                turn_resp = None
                self.native_busy = True
                try:
                    async with aclosing(self.rt.call_stream(**req_kwargs)) as stream:
                        async for ev_kind, ev_data in stream:
                            if ev_kind == "segment":
                                self.turn_id = ev_data["turn_id"]
                                await self.emit(
                                    "segment",
                                    id=my_serial,
                                    index=ev_data["seg_idx"],
                                    text=ev_data["text"],
                                    emotion=ev_data.get("emotion", "自然"),
                                    elapsed_ms=ev_data.get("elapsed_ms", 0.0),
                                )
                                seg_queue.put(ev_data)
                            elif ev_kind == "done":
                                turn_resp = ev_data
                finally:
                    self.native_busy = False
                await self._flush_pending_confirms()
                return turn_resp

            turn = await run_stream_call(dict(**payload, max_tokens=240, temperature=0.4))
            for attempt in range(3):
                if not turn or not turn.get("is_tool_call"):
                    break
                name, ok, result = await self._run_tool_step(turn, attempt)
                turn = await run_stream_call(
                    dict(
                        cmd="tool_result",
                        tool_name=name,
                        ok=ok,
                        result=result,
                        max_tokens=320,
                        temperature=0.4,
                    )
                )

            segments = turn["segments"] if turn else []
            if not segments:
                cancel_ev.set()
                seg_queue.put(None)
                await tts_task
                await self.emit("notice", text="模型未返回可播放内容，请换个问法重试")
                await self.finish(True, turn_id=my_serial, reason="empty")
                return

            self.turn_id = turn["turn_id"]
            self.total = len(segments)
            self.turn_done = True
            await self.emit(
                "answer",
                id=my_serial,
                segments=[s["text"] for s in segments],
                prefill=turn["prefill_ms"],
                decode=turn["decode_ms"],
                first_segment=turn.get("first_segment_ms", turn["decode_ms"]),
                tokens=turn["generated_tokens"],
                emotion=turn["emotion_tag"],
            )
            seg_queue.put(None)
            await tts_task
            while self.played < self.sent and self.played in self._empty_segments:
                await self._confirm_one_segment(self.played)
            if self.active and self.serial == my_serial and self.played == self.total:
                await self.finish(False, turn_id=my_serial, reason="done")
        finally:
            cancel_ev.set()
            seg_queue.put(None)
            if not tts_task.done():
                tts_task.cancel()
            with suppress(asyncio.CancelledError):
                await tts_task

    async def respond(self, payload, turn_serial: Optional[int] = None):
        my_serial = self.serial if turn_serial is None else turn_serial
        try:
            has_stream = (
                callable(getattr(type(self.rt), "call_stream", None))
                and callable(getattr(type(self.rt), "tts_chunk_stream", None))
            )
            if has_stream:
                await self._respond_streaming(payload, my_serial)
                return

            turn = await self.rt.call(**payload, max_tokens=240, temperature=0.4)
            for attempt in range(3):
                if not turn["is_tool_call"]:
                    break
                name, ok, result = await self._run_tool_step(turn, attempt)
                turn = await self.rt.call(
                    "tool_result",
                    tool_name=name,
                    ok=ok,
                    result=result,
                    max_tokens=320,
                    temperature=0.4,
                )
            segments = turn["segments"]
            if not segments:
                await self.emit("notice", text="模型未返回可播放内容，请换个问法重试")
                await self.finish(True, turn_id=my_serial, reason="empty")
                return
            self.turn_id = turn["turn_id"]
            self.total = len(segments)
            self.turn_done = True
            await self.emit(
                "answer",
                id=my_serial,
                segments=[s["text"] for s in segments],
                prefill=turn["prefill_ms"],
                decode=turn["decode_ms"],
                first_segment=turn.get("first_segment_ms", turn["decode_ms"]),
                tokens=turn["generated_tokens"],
                emotion=turn["emotion_tag"],
            )
            if callable(getattr(type(self.rt), "audio_stream", None)):
                async with aclosing(self.rt.audio_stream(segments)) as stream:
                    async for seg, audio in stream:
                        sidx = int(seg["seg_idx"])
                        if audio:
                            self.chunks_sent += 1
                        else:
                            self._empty_segments.add(sidx)
                        self.sent += 1
                        await self.emit(
                            "audio",
                            id=my_serial,
                            index=sidx,
                            chunk=0,
                            is_last=True,
                            pcm=audio,
                        )
                        if not audio and self.played == sidx:
                            await self._confirm_one_segment(sidx)
            else:
                clips = await self.rt.audio(segments)
                for seg, audio in zip(segments, clips, strict=True):
                    sidx = int(seg["seg_idx"])
                    if audio:
                        self.chunks_sent += 1
                    else:
                        self._empty_segments.add(sidx)
                    self.sent += 1
                    await self.emit(
                        "audio",
                        id=my_serial,
                        index=sidx,
                        chunk=0,
                        is_last=True,
                        pcm=audio,
                    )
                    if not audio and self.played == sidx:
                        await self._confirm_one_segment(sidx)
            while self.played < self.sent and self.played in self._empty_segments:
                await self._confirm_one_segment(self.played)
            if self.active and self.serial == my_serial and self.played == self.total:
                await self.finish(False, turn_id=my_serial, reason="done")
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Generation failed")
            if not self.ws.closed:
                await self.emit("notice", text="本轮生成失败，请重试或查看服务日志")
                await self.finish(True, turn_id=my_serial, reason="error")

    async def frame(self, pcm):
        if len(pcm) != FRAME_BYTES:
            raise ValueError("Expected 80 ms PCM16")
        speaking = self.chunks_sent > 0 or self.sent > 0
        if self.native_busy:
            rms = pcm16_rms(pcm)
            voiced = rms >= self.vad_thresh
            if self.frames or voiced:
                if not self.frames:
                    self.frames.extend(self.preroll)
                    self.preroll.clear()
                self.frames.append(pcm)
                self.quiet = 0 if voiced else self.quiet + 1
                self.voiced += int(voiced)
            else:
                self.preroll.append(pcm)
            if self.active and not speaking and self.voiced >= 2:
                overlap = (self._turn_audio_frames + self.frames)[-MAX_FRAMES:]
                await self.finish(True, reason="barge_in")
                self.frames = overlap
                await self.emit("listening")
            elif self.quiet >= 7 or len(self.frames) >= MAX_FRAMES:
                self.clear_input()
            return

        state = 0
        if self.active:
            state = 2
            if speaking:
                state = 3 if (self.total > 0 and self.played >= self.total * 0.6) else 1
        dec = await self.rt.call(
            "step",
            agent_state=state,
            pcm_i16_b64=base64.b64encode(pcm).decode("ascii"),
        )
        if dec["ctrl_ms"]:
            await self.emit(
                "control",
                ms=dec["ctrl_ms"],
                gain=dec["tts_gain"],
                backchannel=dec["ignored_backchannel"],
                soft_ducking=dec.get("soft_ducking", False),
                action=dec.get("action", 0),
                probs=dec.get("probs"),
            )
        voiced = dec["rms"] >= self.vad_thresh
        if self.frames or voiced:
            if not self.frames:
                self.frames.extend(self.preroll)
                self.preroll.clear()
                if not self.active:
                    await self.emit("listening")
            self.frames.append(pcm)
            self.quiet = 0 if voiced else self.quiet + 1
            self.voiced += int(voiced)
        else:
            self.preroll.append(pcm)
        if self.active:
            if dec["triggered_barge_in"] or (not speaking and self.voiced >= 2):
                prior = self._turn_audio_frames if not speaking else []
                overlap = (prior + self.frames)[-MAX_FRAMES:]
                await self.finish(True, reason="barge_in")
                self.frames = overlap
                await self.emit("listening")
            elif self.quiet >= 7 or len(self.frames) >= MAX_FRAMES:
                self.clear_input()
            return
        if self.frames and (
            dec["triggered_turn_complete"] or self.quiet >= 17 or len(self.frames) >= MAX_FRAMES
        ):
            await self.begin()

    async def command(self, data):
        if not isinstance(data, dict):
            return
        kind = data.get("type")
        if kind == "text":
            raw_text = data.get("text")
            if not isinstance(raw_text, str):
                return
            text = raw_text.strip()
            if text and len(text) <= 1000:
                await self.begin(text)
        elif kind == "played" and self.active and data.get("id") == self.serial:
            idx = data.get("index")
            if isinstance(idx, int) and not isinstance(idx, bool) and self.played <= idx < self.sent:
                while self.played < idx and self.played in self._empty_segments:
                    await self._confirm_one_segment(self.played)
                if idx == self.played and self.played < self.sent:
                    await self._confirm_one_segment(idx)
                    while self.played < self.sent and self.played in self._empty_segments:
                        await self._confirm_one_segment(self.played)
                if self.turn_done and self.played == self.total:
                    await self.finish(False, turn_id=self.serial, reason="done")
        elif kind == "voice":
            vid = str(data.get("voice", "")).strip().lower()
            set_fn = getattr(self.rt, "set_voice", None)
            if not vid or not callable(set_fn):
                return
            has_voice_method = callable(getattr(type(self.rt), "has_voice", None))
            async with self._turn_lock:
                if has_voice_method:
                    if not self.rt.has_voice(vid):
                        return
                    await self._abort_and_drain_turn(reason="reset")
                    if not set_fn(vid):
                        return
                else:
                    info_pre = (
                        self.rt.engine_info()
                        if callable(getattr(type(self.rt), "engine_info", None))
                        else {}
                    )
                    known_voices = info_pre.get("voices")
                    if isinstance(known_voices, list) and known_voices:
                        if not any(isinstance(v, dict) and v.get("id") == vid for v in known_voices):
                            return
                        await self._abort_and_drain_turn(reason="reset")
                        if not set_fn(vid):
                            return
                    else:
                        if self.active:
                            await self._abort_and_drain_turn(reason="reset")
                        if not set_fn(vid):
                            return

                info = (
                    self.rt.engine_info()
                    if callable(getattr(type(self.rt), "engine_info", None))
                    else {}
                )
                persona_reset = False
                if info.get("supports_system_prompt") and vid in VOICE_PERSONAS:
                    prompt = build_persona_system_prompt(vid)
                    if hasattr(self.rt, "_active_system_prompt"):
                        self.rt._active_system_prompt = prompt
                    await self.rt.call("set_system_prompt", system_prompt=prompt)
                    persona_reset = True
                if persona_reset:
                    await self.emit("voice", voice=vid, context_reset=True)
                    spec = get_voice(vid)
                    await self.emit(
                        "notice",
                        text=f"已切换至 {spec.name_zh}（{spec.tag}）· 已同步人设并开启新会话",
                    )
                else:
                    await self.emit("voice", voice=vid)
        elif kind == "config":
            raw_vt = data.get("vad_threshold")
            if (
                isinstance(raw_vt, (int, float))
                and not isinstance(raw_vt, bool)
                and math.isfinite(raw_vt)
            ):
                self.vad_thresh = max(MIN_VAD_THRESH, min(MAX_VAD_THRESH, float(raw_vt)))
        elif kind == "interrupt":
            async with self._turn_lock:
                await self._abort_and_drain_turn(reason="interrupt")
                self.clear_input()
                await self.emit("idle")
        elif kind == "reset":
            async with self._turn_lock:
                await self._abort_and_drain_turn(reason="reset")
                self.clear_input()
                self._pcm_buf.clear()
                await self.rt.call("reset")
                await self.emit("reset")

    async def _handle_binary_message(self, raw_bytes: bytes):
        if not raw_bytes or len(raw_bytes) % 2 != 0:
            self._pcm_buf.clear()
            await self.emit("notice", text="忽略长度异常的二进制音频帧")
            return
        if not self._pcm_buf and len(raw_bytes) == FRAME_BYTES:
            await self.frame(raw_bytes)
            return
        if len(self._pcm_buf) + len(raw_bytes) > FRAME_BYTES * 16:
            self._pcm_buf.clear()
        self._pcm_buf.extend(raw_bytes)
        while len(self._pcm_buf) >= FRAME_BYTES:
            chunk = bytes(self._pcm_buf[:FRAME_BYTES])
            del self._pcm_buf[:FRAME_BYTES]
            await self.frame(chunk)

    async def run(self):
        try:
            await self.rt.call("reset")
            info = self.rt.engine_info() if callable(getattr(type(self.rt), "engine_info", None)) else {}
            await self.emit("ready", search=bool(self.rt.tools), **info)
            async for msg in self.ws:
                if msg.type == WSMsgType.BINARY:
                    await self._handle_binary_message(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        payload = json.loads(msg.data)
                    except (ValueError, TypeError):
                        await self.emit("notice", text="忽略无效的 JSON 消息")
                        continue
                    if not isinstance(payload, dict):
                        await self.emit("notice", text="忽略非对象格式的控制消息")
                        continue
                    await self.command(payload)
        finally:
            await self.cancel_job()
            try:
                await self.rt.call("reset")
            except EngineProcessError as exc:
                log.warning("Engine reset skipped during session teardown: %s", exc)
            except Exception:
                log.warning("Unexpected error resetting engine during session teardown", exc_info=True)


def _check_request_auth(request, expected_token: str) -> bool:
    if not expected_token:
        return True
    auth = request.headers.get("Authorization", "")
    got = auth[7:].strip() if auth.lower().startswith("bearer ") else request.query.get("token", "")
    if not got:
        return False
    return hmac.compare_digest(got.encode("utf-8"), expected_token.encode("utf-8"))


def create_app(args: Any) -> web.Application:
    rt = Runtime(args)
    allow_lan = rt.cfg.host not in LOCAL_HOSTS
    expected_token = rt.cfg.token.strip()

    @web.middleware
    async def security_middleware(request: web.Request, handler):
        try:
            if not allow_lan and request.url.host not in LOCAL_HOSTS:
                raise web.HTTPForbidden()
            origin = request.headers.get("Origin")
            if origin and urlsplit(origin).netloc != request.host:
                raise web.HTTPForbidden()
            resp = await handler(request)
        except web.HTTPException as exc:
            for hk, hv in SECURITY_HEADERS.items():
                exc.headers.setdefault(hk, hv)
            raise
        if not resp.prepared:
            for hk, hv in SECURITY_HEADERS.items():
                resp.headers.setdefault(hk, hv)
        return resp

    app = web.Application(middlewares=[security_middleware])
    app.cleanup_ctx.append(rt.lifespan)

    async def connect(request):
        if not _check_request_auth(request, expected_token):
            raise web.HTTPUnauthorized()
        ws = web.WebSocketResponse(
            heartbeat=20,
            max_msg_size=32768,
        )
        for hk, hv in SECURITY_HEADERS.items():
            ws.headers.setdefault(hk, hv)
        await ws.prepare(request)
        if rt.busy:
            await ws.close(code=1013, message="已有通话，请先在其他页面挂断".encode())
            return ws
        rt.busy = True
        try:
            await Session(rt, ws).run()
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            rt.busy = False
        return ws

    async def api_info(request):
        if not _check_request_auth(request, expected_token):
            raise web.HTTPUnauthorized()
        payload = {
            "ok": True,
            "protocol": "rwkv-duplex-v4.2-stream",
            "busy": rt.busy,
            "search": bool(rt.tools),
            "auth_required": bool(expected_token),
            **rt.engine_info(),
        }
        return web.json_response(payload)

    async def api_voices(request):
        if not _check_request_auth(request, expected_token):
            raise web.HTTPUnauthorized()
        info = rt.engine_info()
        return web.json_response({"voice": info["voice"], "voices": info["voices"]})

    async def mobile_bundle_file(request: web.Request):
        if not _check_request_auth(request, expected_token):
            raise web.HTTPUnauthorized()
        rel_raw = request.match_info.get("rel_path", "")
        if not rel_raw or "\x00" in rel_raw:
            raise web.HTTPNotFound()
        rel_parts = Path(rel_raw).parts
        if not rel_parts or any(p in {"", "."} for p in rel_parts):
            raise web.HTTPNotFound()
        if any(p == ".." for p in rel_parts):
            raise web.HTTPForbidden()
        if not BUNDLE_DIR.is_dir():
            raise web.HTTPNotFound()
        bundle_root = BUNDLE_DIR.resolve()
        cur = BUNDLE_DIR
        for part in rel_parts:
            cur = cur / part
            if cur.is_symlink():
                raise web.HTTPForbidden()
        candidate = BUNDLE_DIR / rel_raw
        resolved_unchecked = candidate.resolve(strict=False)
        try:
            resolved_unchecked.relative_to(bundle_root)
        except ValueError:
            raise web.HTTPForbidden()
        if resolved_unchecked == bundle_root or not resolved_unchecked.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(resolved_unchecked)

    async def index(request):
        return web.FileResponse(WEB_DIR / "index.html")

    app.router.add_get("/", index)
    app.router.add_get("/ws", connect)
    app.router.add_get("/api/info", api_info)
    app.router.add_get("/api/voices", api_voices)
    app.router.add_get("/mobile-bundle/{rel_path:.*}", mobile_bundle_file)
    app.router.add_static("/static/", WEB_DIR)
    return app


def build_arg_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description="RWKV-Duplex v4.2 Full-Duplex Web & Mobile Server")
    parser.add_argument(
        "--profile",
        choices=("auto", "1.5b-bilingual-allrwkv", "1.5b-w8a16", "2.9b-fp16"),
        default="auto",
        help="Model profile preset (default: auto-detect Pure All-RWKV 1.5B, 1.5B W8A16, or 2.9B FP16)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN/mobile App)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", default="", help="Optional Bearer/query access token")
    parser.add_argument("--gpu-id", type=int, default=0, help="Local GPU device index for TTS / local engine")
    parser.add_argument("--remote-gpu-id", type=int, default=None, help="Optional remote HIP GPU index over SSH")
    parser.add_argument("--ssh-host", help="Optional remote HIP engine host, e.g. mi250-1")
    parser.add_argument("--remote-dir", default="~/rwkv-duplex-v4", help="Remote engine root directory over SSH")
    parser.add_argument("--models-dir", type=Path, default=DuplexConfig().models_dir, help="Local models directory")
    parser.add_argument("--cli-bin", help="Override duplex_v4_cli binary path")
    parser.add_argument("--search", action="store_true", help="Allow model web_search requests")
    parser.add_argument("--model", help="Override RWKV-7 model path (.pth or .rwkvq)")
    parser.add_argument("--vocab", help="Override RWKV tokenizer vocab file")
    parser.add_argument("--sensevoice", help="Override SenseVoice encoder .safetensors path")
    parser.add_argument("--ctrl-adapter", help="Override S_ctrl adapter .pth")
    parser.add_argument("--ctrl-miss", help="Override S_ctrl MiSS/NoRA .pth (pass 'none' to disable)")
    parser.add_argument("--content-proj", help="Override S_content projector .pth")
    parser.add_argument("--content-miss", help="Optional S_content MiSS/NoRA .pth")
    parser.add_argument("--sv-left-ctx", type=int, default=24)
    parser.add_argument("--lookahead-lfr", type=int, default=0)
    parser.add_argument("--cmix-sparse", default="off")
    parser.add_argument("--wkv16", action="store_true", help="Use FP16 WKV states")
    parser.add_argument("--gpu-embedding", action="store_true", help="Keep emb+ln0 on GPU VRAM")
    parser.add_argument("--no-sv-tp", action="store_true", help="Skip SenseVoice 20-layer tp_encoders")
    parser.add_argument("--sys-prompt-file", help="Custom compact system prompt file")
    parser.add_argument("--voice", default="march7th", help="Initial built-in speaker id")
    parser.add_argument("--tts-backend", choices=("qwen", "rwkv", "rwkv_pure", "zipvoice"), default="qwen")
    parser.add_argument("--tts-size", choices=("0.6B", "1.7B"), default="0.6B")
    parser.add_argument("--tts-model", help="Optional explicit TTS / Pure RWKV Talker checkpoint")
    parser.add_argument("--vocoder-model", help="Optional explicit Pure RWKV 24kHz Vocoder checkpoint")
    parser.add_argument("--tts-max-seq-len", type=int, default=256)
    parser.add_argument("--tts-chunk-size", type=int, default=4, help="Codec frames per TTS stream chunk (4=~333ms)")
    return parser


def run_server(argv=None) -> int:
    DshLiveToolExecutor._load_local_env()
    logging.basicConfig(level=logging.INFO)
    args = build_arg_parser().parse_args(argv)
    web.run_app(create_app(args), host=args.host, port=args.port)
    return 0
