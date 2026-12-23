"""Unified Full-Duplex Web & Mobile Server (`v4.2-stream`) for RWKV-Duplex.

Serves:
  - `GET /`               : Full-Duplex Web Console (`web/index.html`)
  - `GET /ws`             : Full-Duplex Binary PCM16 + JSON WebSocket
  - `GET /api/info`       : Runtime probe (model, VRAM, streaming mode, voices) for Mobile & Web
  - `GET /api/voices`     : Canonical built-in 8-character voice catalog
  - `GET /mobile-bundle/` : Offline mobile ONNX + 8-voice pack & SHA-256 `manifest.json`
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hmac
import json
import logging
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
from py_duplex.engine_client import V4Client
from py_duplex.tts_synth import AssistantSynth
from py_duplex.voices import (
    VOICE_PERSONAS,
    build_persona_system_prompt,
    get_voice,
    list_voice_dicts,
)

MAX_FRAMES = 30 * 1000 // 80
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
    return DuplexConfig(
        profile=getattr(args, "profile", "auto"),
        gpu_id=getattr(args, "gpu_id", 0),
        ssh_host=getattr(args, "ssh_host", None),
        models_dir=Path(getattr(args, "models_dir", DuplexConfig().models_dir)),
        cli_bin=getattr(args, "cli_bin", None),
        model=getattr(args, "model", None),
        ctrl_adapter=getattr(args, "ctrl_adapter", None),
        ctrl_miss=getattr(args, "ctrl_miss", None),
        content_proj=getattr(args, "content_proj", None),
        sys_prompt_file=getattr(args, "sys_prompt_file", None),
        wkv16=bool(getattr(args, "wkv16", False)),
        no_sv_tp=bool(getattr(args, "no_sv_tp", False)),
        voice=getattr(args, "voice", "march7th"),
        tts_backend=getattr(args, "tts_backend", "qwen"),
        tts_size=getattr(args, "tts_size", "0.6B"),
        tts_model=getattr(args, "tts_model", None),
        tts_max_seq_len=int(getattr(args, "tts_max_seq_len", 256)),
        tts_chunk_size=int(getattr(args, "tts_chunk_size", 4)),
        host=getattr(args, "host", "127.0.0.1"),
        port=int(getattr(args, "port", 8765)),
        token=str(getattr(args, "token", "") or ""),
        search=bool(getattr(args, "search", False)),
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
            tts_backend="qwen",
            tts_size=self.cfg.tts_size,
            max_seq_len=self.cfg.tts_max_seq_len,
            chunk_size=self.cfg.tts_chunk_size,
            tts_model=self.cfg.tts_model,
        )

    async def lifespan(self, app):
        loop = asyncio.get_running_loop()
        cmd = resolve_engine_command(self.cfg)
        self.engine = await loop.run_in_executor(self.native, V4Client, cmd, self.cfg.gpu_id)
        try:
            await loop.run_in_executor(self.voice, self.load_voice)
            # Sync initial character persona prompt at startup if engine supports it
            if (
                self.engine.ready_info.get("supports_system_prompt")
                and self.cfg.voice.lower() in VOICE_PERSONAS
            ):
                await self.call(
                    "set_system_prompt",
                    system_prompt=build_persona_system_prompt(self.cfg.voice),
                )
            yield
        finally:
            await loop.run_in_executor(self.native, self.engine.close)
            self.native.shutdown()
            self.voice.shutdown()

    async def call(self, cmd, **kwargs):
        assert self.engine is not None
        return await asyncio.get_running_loop().run_in_executor(
            self.native, self.engine.call, dict(cmd=cmd, **kwargs)
        )

    async def call_stream(self, cmd, **kwargs):
        assert self.engine is not None
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def worker():
            try:
                for kind, obj in self.engine.call_stream(dict(cmd=cmd, **kwargs)):
                    loop.call_soon_threadsafe(q.put_nowait, (kind, obj))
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
        self.serial = 0
        self.active = False
        self.turn_id = 0
        self.turn_done = False
        self.native_busy = False
        self.chunks_sent = 0
        self.sent = self.played = self.total = 0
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

    async def finish(self, aborted):
        if not self.active:
            return
        self.active = False
        if aborted:
            await self.emit("stop", id=self.serial)
        await self.cancel_job()
        result = await self.rt.call("finalize", aborted=aborted)
        await self.emit(
            "finish",
            id=self.serial,
            played=self.played,
            aborted=aborted,
            parity=result["parity_diff"],
            history=result["confirmed_turns"],
        )
        self._turn_audio_frames = []
        self.clear_input()

    async def begin(self, text=None):
        await self.finish(True)
        self.serial += 1
        self.active = True
        self.turn_id = 0
        self.turn_done = False
        self.native_busy = False
        self.chunks_sent = 0
        self.sent = self.played = self.total = 0
        if text is None:
            self._turn_audio_frames = list(self.frames)
            payload = dict(
                cmd="begin_turn_audio",
                pcm_i16_b64=base64.b64encode(b"".join(self.frames)).decode("ascii"),
            )
            label = f"语音消息 · {len(self.frames)*0.08:.1f} 秒"
        else:
            self._turn_audio_frames = []
            payload = dict(cmd="begin_turn", user_text=text)
            label = text
        self.clear_input()
        await self.emit("begin", id=self.serial, text=label)
        self.job = asyncio.create_task(self.respond(payload))

    async def _run_tool_step(self, turn, attempt):
        name = turn["tool_name"]
        ok, result = False, "当前无法联网，请直接说明限制，依据已有信息回答，不再请求工具。"
        if name == "no_tool":
            ok, result = True, json.loads(turn["tool_args_json"]).get("reason", "")
        elif self.rt.tools and name in {"web_search", "web_fetch"} and attempt < 2:
            await self.emit("notice", text="正在联网搜索" if name == "web_search" else "正在读取网页")
            try:
                result, ok, _ = await asyncio.wait_for(
                    asyncio.to_thread(self.rt.tools.execute, name, json.loads(turn["tool_args_json"])),
                    12,
                )
            except (ValueError, TimeoutError, OSError):
                await self.emit("notice", text="搜索不可用，正在生成本地回复")
        elif attempt == 0:
            await self.emit("notice", text="本次会话未执行联网请求")
        return name, ok, result

    async def _respond_streaming(self, payload):
        seg_queue: queue.Queue = queue.Queue()
        cancel_ev = threading.Event()
        self._cancel_ev = cancel_ev

        async def pump_tts():
            async with aclosing(self.rt.tts_chunk_stream(seg_queue, cancel_ev)) as stream:
                async for seg_idx, chunk_idx, is_last, pcm_b64 in stream:
                    self.chunks_sent += 1
                    if is_last:
                        self.sent += 1
                    await self.emit(
                        "audio",
                        id=self.serial,
                        index=seg_idx,
                        chunk=chunk_idx,
                        is_last=is_last,
                        pcm=pcm_b64,
                    )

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
                                    id=self.serial,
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
                await self.finish(True)
                return

            self.turn_id = turn["turn_id"]
            self.total = len(segments)
            self.turn_done = True
            await self.emit(
                "answer",
                id=self.serial,
                segments=[s["text"] for s in segments],
                prefill=turn["prefill_ms"],
                decode=turn["decode_ms"],
                first_segment=turn.get("first_segment_ms", turn["decode_ms"]),
                tokens=turn["generated_tokens"],
                emotion=turn["emotion_tag"],
            )
            seg_queue.put(None)
            await tts_task
            if self.active and self.played == self.total:
                await self.finish(False)
        finally:
            cancel_ev.set()
            seg_queue.put(None)
            if not tts_task.done():
                tts_task.cancel()
            with suppress(asyncio.CancelledError):
                await tts_task

    async def respond(self, payload):
        try:
            has_stream = (
                callable(getattr(type(self.rt), "call_stream", None))
                and callable(getattr(type(self.rt), "tts_chunk_stream", None))
            )
            if has_stream:
                await self._respond_streaming(payload)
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
                await self.finish(True)
                return
            self.turn_id = turn["turn_id"]
            self.total = len(segments)
            self.turn_done = True
            await self.emit(
                "answer",
                id=self.serial,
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
                        self.chunks_sent += 1
                        self.sent += 1
                        await self.emit(
                            "audio",
                            id=self.serial,
                            index=seg["seg_idx"],
                            chunk=0,
                            is_last=True,
                            pcm=audio,
                        )
            else:
                clips = await self.rt.audio(segments)
                for seg, audio in zip(segments, clips, strict=True):
                    self.chunks_sent += 1
                    self.sent += 1
                    await self.emit(
                        "audio",
                        id=self.serial,
                        index=seg["seg_idx"],
                        chunk=0,
                        is_last=True,
                        pcm=audio,
                    )
            if self.active and self.played == self.total:
                await self.finish(False)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Generation failed")
            if not self.ws.closed:
                await self.emit("notice", text="本轮生成失败，请重试或查看服务日志")
                await self.finish(True)

    async def frame(self, pcm):
        if len(pcm) != FRAME_BYTES:
            raise ValueError("Expected 80 ms PCM16")
        speaking = self.chunks_sent > 0 or self.sent > 0
        if self.native_busy:
            rms = pcm16_rms(pcm)
            voiced = rms >= 0.015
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
                await self.finish(True)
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
        voiced = dec["rms"] >= 0.015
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
                await self.finish(True)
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
        kind = data.get("type")
        if kind == "text":
            text = data["text"].strip()
            if text and len(text) <= 1000:
                await self.begin(text)
        elif kind == "played" and self.active and data.get("id") == self.serial:
            if data.get("index") == self.played and self.played < self.sent:
                await self.rt.call("confirm_played", turn_id=self.turn_id, seg_idx=self.played)
                self.played += 1
                if self.turn_done and self.played == self.total:
                    await self.finish(False)
        elif kind == "voice":
            vid = str(data.get("voice", "")).strip().lower()
            set_fn = getattr(self.rt, "set_voice", None)
            if vid and callable(set_fn) and set_fn(vid):
                info = self.rt.engine_info() if callable(getattr(type(self.rt), "engine_info", None)) else {}
                persona_reset = False
                if info.get("supports_system_prompt") and vid in VOICE_PERSONAS:
                    await self.finish(True)
                    await self.rt.call("set_system_prompt", system_prompt=build_persona_system_prompt(vid))
                    persona_reset = True
                if persona_reset:
                    await self.emit("voice", voice=vid, context_reset=True)
                    spec = get_voice(vid)
                    await self.emit("notice", text=f"已切换至 {spec.name_zh}（{spec.tag}）· 已同步人设并开启新会话")
                else:
                    await self.emit("voice", voice=vid)
        elif kind == "interrupt":
            await self.finish(True)
            self.clear_input()
            await self.emit("idle")
        elif kind == "reset":
            await self.finish(True)
            self.clear_input()
            await self.rt.call("reset")
            await self.emit("reset")

    async def run(self):
        try:
            await self.rt.call("reset")
            info = self.rt.engine_info() if callable(getattr(type(self.rt), "engine_info", None)) else {}
            await self.emit("ready", search=bool(self.rt.tools), **info)
            async for msg in self.ws:
                if msg.type == WSMsgType.BINARY:
                    await self.frame(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    await self.command(json.loads(msg.data))
        finally:
            await self.cancel_job()
            await self.rt.call("reset")


def _check_request_auth(request, expected_token: str) -> bool:
    if not expected_token:
        return True
    auth = request.headers.get("Authorization", "")
    got = auth[7:].strip() if auth.lower().startswith("bearer ") else request.query.get("token", "")
    return bool(got) and hmac.compare_digest(got, expected_token)


def create_app(args: Any) -> web.Application:
    rt = Runtime(args)
    app = web.Application()
    app.cleanup_ctx.append(rt.lifespan)
    allow_lan = rt.cfg.host not in {"127.0.0.1", "localhost", "::1"}
    expected_token = rt.cfg.token.strip()

    async def connect(request):
        origin = request.headers.get("Origin")
        if not allow_lan and request.url.host not in {"127.0.0.1", "localhost", "::1"}:
            raise web.HTTPForbidden()
        if origin and urlsplit(origin).netloc != request.host:
            raise web.HTTPForbidden()
        if not _check_request_auth(request, expected_token):
            raise web.HTTPUnauthorized()
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=32768)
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

    async def index(request):
        return web.FileResponse(WEB_DIR / "index.html")

    app.router.add_get("/", index)
    app.router.add_get("/ws", connect)
    app.router.add_get("/api/info", api_info)
    app.router.add_get("/api/voices", api_voices)
    app.router.add_static("/static/", WEB_DIR)
    if BUNDLE_DIR.is_dir():
        app.router.add_static("/mobile-bundle/", BUNDLE_DIR)
    return app


def build_arg_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description="RWKV-Duplex v4.2 Full-Duplex Web & Mobile Server")
    parser.add_argument(
        "--profile",
        choices=("auto", "1.5b-w8a16", "2.9b-fp16"),
        default="auto",
        help="Model profile preset (default: auto-detect 1.5B W8A16 Puff or 2.9B FP16)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN/mobile App)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", default="", help="Optional Bearer/query access token")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--ssh-host", help="Optional remote HIP engine host, e.g. mi250-1")
    parser.add_argument("--cli-bin", help="Override duplex_v4_cli binary path")
    parser.add_argument("--search", action="store_true", help="Allow model web_search requests")
    parser.add_argument("--model", help="Override RWKV-7 model path (.pth or .rwkvq)")
    parser.add_argument("--ctrl-adapter", help="Override S_ctrl adapter .pth")
    parser.add_argument("--ctrl-miss", help="Override S_ctrl MiSS/NoRA .pth (pass 'none' to disable)")
    parser.add_argument("--content-proj", help="Override S_content projector .pth")
    parser.add_argument("--wkv16", action="store_true", help="Use FP16 WKV states")
    parser.add_argument("--no-sv-tp", action="store_true", help="Skip SenseVoice 20-layer tp_encoders")
    parser.add_argument("--sys-prompt-file", help="Custom compact system prompt file")
    parser.add_argument("--voice", default="march7th", help="Initial built-in speaker id")
    parser.add_argument("--tts-backend", choices=("qwen", "zipvoice"), default="qwen")
    parser.add_argument("--tts-size", choices=("0.6B", "1.7B"), default="0.6B")
    parser.add_argument("--tts-model", help="Optional explicit Qwen3-TTS CustomVoice checkpoint dir")
    parser.add_argument("--tts-max-seq-len", type=int, default=256)
    parser.add_argument("--tts-chunk-size", type=int, default=4, help="Codec frames per TTS stream chunk (4=~333ms)")
    return parser


def run_server(argv=None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = build_arg_parser().parse_args(argv)
    web.run_app(create_app(args), host=args.host, port=args.port)
    return 0
