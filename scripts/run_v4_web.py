"""Local, single-session browser bridge for the V4.2 native stdio engine."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

if __package__:
    from . import run_v4_vocal_demo as demo
else:
    import run_v4_vocal_demo as demo

WEB = demo.ROOT / "web"
FRAME_BYTES = demo.CHUNK_16K * 2  # mono signed PCM16, 80 ms
MAX_FRAMES = 30 * 1000 // 80
log = logging.getLogger("duplex")


class Runtime:
    def __init__(self, args):
        self.args = args
        self.cfg = demo.parse_args(["--gpu-id", str(args.gpu_id)])
        self.native = ThreadPoolExecutor(1, "duplex")
        self.voice = ThreadPoolExecutor(1, "synth")
        self.tools = demo.DshLiveToolExecutor() if args.search else None
        self.busy = False

    def load_voice(self):
        demo.torch.cuda.set_device(self.args.gpu_id)
        device = f"cuda:{self.args.gpu_id}"
        if not demo.VIVIAN_REF[0].exists():
            demo.torch.manual_seed(42)
            demo.synthesize_user_clips(self.cfg.models_dir, device, "vivian")
        self.synth = demo.AssistantSynth(self.cfg.models_dir, device, "vivian")

    async def lifespan(self, app):
        loop = asyncio.get_running_loop()
        cfg = self.cfg
        cmd = demo.engine_command(cfg)
        self.engine = await loop.run_in_executor(self.native, demo.V4Client, cmd, cfg.gpu_id)
        try:
            await loop.run_in_executor(self.voice, self.load_voice)
            yield
        finally:
            await loop.run_in_executor(self.native, self.engine.close)
            self.native.shutdown()
            self.voice.shutdown()

    async def call(self, cmd, **kwargs):
        # Even a cancelled generation must finish its stdio read before the next command.
        return await asyncio.get_running_loop().run_in_executor(
            self.native, self.engine.call, dict(cmd=cmd, **kwargs))

    async def audio(self, segments):
        # Preserve the acoustic context across segments within this turn.
        waves = await asyncio.get_running_loop().run_in_executor(
            self.voice, self.synth.synth_turn_segments, segments)
        return [demo.pcm_f32_to_i16_b64(wave) for wave in waves]


class Session:
    def __init__(self, runtime, ws):
        self.rt = runtime
        self.ws = ws
        self.job = None
        self.serial = 0
        self.active = False
        self.sent = self.played = self.total = 0
        self.preroll = deque(maxlen=5)
        self.clear_input()

    def clear_input(self):
        self.preroll.clear()
        self.frames = []
        self.quiet = self.voiced = 0

    async def emit(self, kind, **data):
        await self.ws.send_json(dict(type=kind, **data))

    async def cancel_job(self):
        if self.job and self.job is not asyncio.current_task():
            self.job.cancel()
            with suppress(asyncio.CancelledError):
                await self.job
        self.job = None

    async def finish(self, aborted):
        if not self.active:
            return
        self.active = False
        if aborted:
            await self.emit("stop", id=self.serial)
        await self.cancel_job()
        result = await self.rt.call("finalize", aborted=aborted)
        await self.emit("finish", id=self.serial, played=self.played, aborted=aborted,
                        parity=result["parity_diff"], history=result["confirmed_turns"])
        self.clear_input()

    async def begin(self, text=None):
        await self.finish(True)
        self.serial += 1
        self.active = True
        self.sent = self.played = self.total = 0
        if text is None:
            payload = dict(cmd="begin_turn_audio", pcm_i16_b64=base64.b64encode(
                b"".join(self.frames)).decode("ascii"))
            label = f"语音消息 · {len(self.frames)*0.08:.1f} 秒"
        else:
            payload = dict(cmd="begin_turn", user_text=text)
            label = text
        self.clear_input()
        await self.emit("begin", id=self.serial, text=label)
        self.job = asyncio.create_task(self.respond(payload))

    async def respond(self, payload):
        try:
            turn = await self.rt.call(**payload, max_tokens=240, temperature=0.4)
            # The model can request a follow-up search after a tool response.
            # Keep the same active turn and cap both external calls and retries.
            for attempt in range(3):
                if not turn["is_tool_call"]:
                    break
                name = turn["tool_name"]
                ok, result = False, "当前无法联网，请直接说明限制，依据已有信息回答，不再请求工具。"
                if name == "no_tool":
                    ok, result = True, json.loads(turn["tool_args_json"]).get("reason", "")
                elif self.rt.tools and name == "web_search" and attempt < 2:
                    await self.emit("notice", text="正在联网搜索")
                    try:
                        result, ok, _ = await asyncio.wait_for(asyncio.to_thread(
                            self.rt.tools.execute, name, json.loads(turn["tool_args_json"])), 12)
                    except (ValueError, TimeoutError, OSError):
                        await self.emit("notice", text="搜索不可用，正在生成本地回复")
                elif attempt == 0:
                    await self.emit("notice", text="本次会话未执行联网请求")
                turn = await self.rt.call("tool_result", tool_name=name,
                                          ok=ok, result=result, max_tokens=320, temperature=0.4)
            segments = turn["segments"]
            if not segments:
                await self.emit("notice", text="模型未返回可播放内容，请换个问法重试")
                await self.finish(True)
                return
            self.turn_id = turn["turn_id"]
            self.total = len(segments)
            await self.emit("answer", id=self.serial, segments=[s["text"] for s in segments],
                            prefill=turn["prefill_ms"], decode=turn["decode_ms"],
                            tokens=turn["generated_tokens"], emotion=turn["emotion_tag"])
            clips = await self.rt.audio(segments)
            for seg, audio in zip(segments, clips, strict=True):
                self.sent += 1
                await self.emit("audio", id=self.serial, index=seg["seg_idx"], pcm=audio)
        except Exception:
            log.exception("Generation failed")
            if not self.ws.closed:
                await self.emit("notice", text="本轮生成失败，请重试或查看服务日志")
                await self.finish(True)

    async def frame(self, pcm):
        if len(pcm) != FRAME_BYTES:
            raise ValueError("Expected 80 ms PCM16")
        # During playback keep tentative overlap until S_ctrl distinguishes a
        # backchannel from a new request. Do not commit it to the next turn.
        state = 0
        if self.active:
            state = 2  # pre-audio / tool wait
            if self.sent:
                state = 3 if self.played >= self.total * 0.6 else 1
        dec = await self.rt.call("step", agent_state=state,
                                 pcm_i16_b64=base64.b64encode(pcm).decode("ascii"))
        if dec["ctrl_ms"]:
            await self.emit("control", ms=dec["ctrl_ms"], gain=dec["tts_gain"],
                            backchannel=dec["ignored_backchannel"])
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
            # A user continuing before the first audio cancels speculative output.
            if dec["triggered_barge_in"] or (not self.sent and self.voiced >= 2):
                overlap = self.frames
                await self.finish(True)
                self.frames = overlap
                await self.emit("listening")
            elif self.quiet >= 7 or len(self.frames) >= MAX_FRAMES:
                self.clear_input()
            return
        # A short pre-audio interruption may end before S_ctrl re-arms.
        if self.frames and (dec["triggered_turn_complete"] or self.quiet >= 26
                            or len(self.frames) >= MAX_FRAMES):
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
                if self.played == self.total:
                    await self.finish(False)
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
            await self.emit("ready", search=bool(self.rt.tools))
            async for msg in self.ws:
                if msg.type == WSMsgType.BINARY:
                    await self.frame(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    await self.command(json.loads(msg.data))
        finally:
            await self.cancel_job()
            await self.rt.call("reset")


def create_app(args):
    rt = Runtime(args)
    app = web.Application()
    app.cleanup_ctx.append(rt.lifespan)

    async def connect(request):
        origin = request.headers.get("Origin")
        if request.url.host not in {"127.0.0.1", "localhost", "::1"}:
            raise web.HTTPForbidden()
        if origin and urlsplit(origin).netloc != request.host:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=16384)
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

    async def index(request):
        return web.FileResponse(WEB / "index.html")

    app.router.add_get("/", index)
    app.router.add_get("/ws", connect)
    app.router.add_static("/static/", WEB)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--search", action="store_true", help="Allow model web_search requests")
    logging.basicConfig(level=logging.INFO)
    args = parser.parse_args()
    web.run_app(create_app(args), host="127.0.0.1", port=args.port)
