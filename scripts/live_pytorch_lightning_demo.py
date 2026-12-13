#!/usr/bin/env python3
"""
Live Browser Microphone WebRTC Full-Duplex Server
Powered by PyTorch `RWKV-Vibe/rwkv_lightning` (2.9B local / 7.2B plug-and-play) +
SenseVoice-12.5Hz Soft-Semantic Bridge + Async Live Web Search/Weather + Expressive Multi-Emotion ZipVoice TTS!

Usage:
  .venv-export/bin/python scripts/live_pytorch_lightning_demo.py --port 8765
  # On 4x4090 server with 7.2B (FP16 or GemLite):
  .venv-export/bin/python scripts/live_pytorch_lightning_demo.py \
      --model models/rwkv7-g1-7.2b.pth --quant fp16 --port 8765
"""
from __future__ import annotations

import argparse
import asyncio
import json
import struct
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Union

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_duplex.lightning_duplex_engine import PyTorchLightningDuplexEngine

HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>RWKV-Lightning PyTorch 全双工语音对话</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:24px; }
  .card { max-width:760px; margin:0 auto; background:#1e293b; border-radius:16px; padding:24px; box-shadow:0 12px 32px rgba(0,0,0,.35); }
  h2 { margin-top:0; color:#38bdf8; }
  .bar { display:flex; gap:12px; align-items:center; flex-wrap:wrap; margin-bottom:16px; }
  button { padding:10px 18px; border:none; border-radius:10px; font-size:15px; font-weight:600; cursor:pointer; }
  #btnStart { background:#22c55e; color:#052e16; }
  #btnStop { background:#ef4444; color:#fff; }
  #btnReset { background:#334155; color:#e2e8f0; }
  .pill { background:#0f172a; padding:6px 12px; border-radius:999px; font-size:13px; color:#94a3b8; }
  #log { background:#0b1220; border-radius:12px; padding:16px; height:360px; overflow-y:auto; font-size:15px; line-height:1.65; white-space:pre-wrap; }
</style>
</head>
<body>
<div class="card">
  <h2>RWKV-Lightning (PyTorch) 全双工实时语音对话</h2>
  <div class="bar">
    <button id="btnStart">开始麦克风对话</button>
    <button id="btnStop" disabled>停止</button>
    <button id="btnReset" disabled>重置记忆</button>
    <span class="pill" id="stWs">连接: 未连接</span>
    <span class="pill" id="stEng">引擎: 未就绪</span>
    <span class="pill" id="stMic">麦克风: 关闭</span>
    <span class="pill" id="emoPill">语气: neutral</span>
    <span class="pill" id="latPill">延迟: - ms</span>
  </div>
  <div id="log">点击「开始麦克风对话」即可实时说话（支持随时打断、160ms短附和、联网查实时天气/百科、多情绪语气切换）。\n</div>
</div>
<script>
let ws = null, ctx = null, micNode = null, stream = null, nextPlay = 0;
let activeSources = [];
let pendingSegments = [];
let activeTurnId = 0;
const logEl = document.getElementById('log');
const stWs = document.getElementById('stWs');
const stEng = document.getElementById('stEng');
const stMic = document.getElementById('stMic');
const emoEl = document.getElementById('emoPill');
const latEl = document.getElementById('latPill');
const btnStart = document.getElementById('btnStart');
const btnStop = document.getElementById('btnStop');
const btnReset = document.getElementById('btnReset');

function appendLog(s) { logEl.textContent += s; logEl.scrollTop = logEl.scrollHeight; }

function stopScheduledAudio() {
  for (const s of activeSources) {
    try { s.onended = null; s.stop(); s.disconnect(); } catch (e) {}
  }
  activeSources = [];
  pendingSegments = [];
  if (ctx) nextPlay = ctx.currentTime;
}

async function cleanupAudio() {
  stopScheduledAudio();
  if (micNode) { try { micNode.disconnect(); } catch (e) {} micNode = null; }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  if (ctx) { try { await ctx.close(); } catch (e) {} ctx = null; }
  stMic.textContent = '麦克风: 关闭';
}

function resampleTo16k(inBuf, inSr) {
  if (inSr === 16000) return inBuf;
  const ratio = inSr / 16000;
  const outLen = Math.floor(inBuf.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const p = i * ratio; const idx = Math.floor(p); const f = p - idx;
    out[i] = inBuf[idx] * (1 - f) + (inBuf[Math.min(idx + 1, inBuf.length - 1)] || 0) * f;
  }
  return out;
}

async function startMic() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    nextPlay = ctx.currentTime;
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    let fifo = new Float32Array(0);
    proc.onaudioprocess = (ev) => {
      if (!ws || ws.readyState !== 1) return;
      const pcm16 = resampleTo16k(ev.inputBuffer.getChannelData(0), ctx.sampleRate);
      const merged = new Float32Array(fifo.length + pcm16.length);
      merged.set(fifo, 0); merged.set(pcm16, fifo.length);
      let off = 0;
      while (off + 1280 <= merged.length) {
        const frame = merged.slice(off, off + 1280);
        ws.send(frame.buffer);
        off += 1280;
      }
      fifo = merged.slice(off);
    };
    src.connect(proc); proc.connect(ctx.destination);
    micNode = proc;
    stMic.textContent = '麦克风: 运行中';
  } catch (err) {
    stMic.textContent = '麦克风: 不可用';
    appendLog(`\n[错误] 无法开启麦克风: ${err}\n`);
    if (ws) ws.close();
  }
}

btnStart.onclick = async () => {
  btnStart.disabled = true; btnStop.disabled = false; btnReset.disabled = true;
  stWs.textContent = '连接: 连接中...';
  stEng.textContent = '引擎: 等待就绪...';
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/audio`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    stWs.textContent = '连接: 已连接';
  };
  ws.onmessage = async (ev) => {
    if (typeof ev.data === 'string') {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'ready') {
        stEng.textContent = '引擎: 就绪';
        btnReset.disabled = false;
        await startMic();
        return;
      }
      if (msg.type === 'busy') {
        stEng.textContent = '引擎: 已被占用';
        appendLog(`\n[提示] ${msg.message}\n`);
        return;
      }
      if (msg.type === 'reset_ok') {
        stopScheduledAudio();
        appendLog('\n--- 已重置对话记忆（服务端已确认）---\n');
        return;
      }
      if (msg.turn_id !== undefined) activeTurnId = msg.turn_id;
      if (Array.isArray(msg.play_segments) && msg.play_segments.length > 0) {
        for (const seg of msg.play_segments) pendingSegments.push(seg);
      }
      if (msg.text) appendLog(msg.text);
      if (msg.error) appendLog(`\n[错误] ${msg.error}（可直接重试）\n`);
      if (msg.emotion) emoEl.textContent = `语气: ${msg.emotion}`;
      if (msg.lat_ms !== undefined) latEl.textContent = `延迟: ${msg.lat_ms.toFixed(1)} ms`;
      if (msg.fade_out) stopScheduledAudio();
    } else if (ctx) {
      const f32 = new Float32Array(ev.data);
      let peak = 0;
      for (let i = 0; i < f32.length; i++) if (Math.abs(f32[i]) > peak) peak = Math.abs(f32[i]);
      if (peak < 1e-4) {
        // Silence frame: only confirm a segment if real audio frames were actually scheduled and finished!
        return;
      }
      const ab = ctx.createBuffer(1, f32.length, 24000);
      ab.copyToChannel(f32, 0);
      const bs = ctx.createBufferSource();
      bs.buffer = ab; bs.connect(ctx.destination);
      const now = ctx.currentTime;
      if (nextPlay < now) nextPlay = now + 0.02;
      activeSources.push(bs);
      // Confirm played ONLY when the final audio source in the queue finishes playing (never on silence or first 80ms frame!)
      bs.onended = () => {
        activeSources = activeSources.filter(x => x !== bs);
        if (activeSources.length === 0 && pendingSegments.length > 0 && ws && ws.readyState === 1) {
          const seg = pendingSegments.shift();
          ws.send(JSON.stringify({ cmd: 'played', turn_id: seg.turn_id, seg_idx: seg.seg_idx }));
        }
      };
      bs.start(nextPlay);
      nextPlay += ab.duration;
    }
  };
  ws.onclose = async () => {
    stWs.textContent = '连接: 已断开';
    stEng.textContent = '引擎: 未就绪';
    btnStart.disabled = false; btnStop.disabled = true; btnReset.disabled = true;
    await cleanupAudio();
  };
};

btnStop.onclick = async () => {
  if (ws) ws.close();
  await cleanupAudio();
};
btnReset.onclick = () => {
  if (ws && ws.readyState === 1) {
    stopScheduledAudio();
    ws.send(JSON.stringify({ cmd: 'reset' }));
  }
};
</script>
</body>
</html>
"""


def build_app(
    engine_or_factory: Union[PyTorchLightningDuplexEngine, Callable[[], Any]],
) -> FastAPI:
    app = FastAPI()
    is_factory = callable(engine_or_factory)
    single_owner_lock = threading.Lock()
    single_owner_busy = {"active": False}

    @app.get("/")
    async def index():
        return HTMLResponse(HTML_PAGE)

    @app.websocket("/ws/audio")
    async def ws_audio(ws: WebSocket):
        await ws.accept()
        loop = asyncio.get_running_loop()

        if is_factory:
            eng = await loop.run_in_executor(None, engine_or_factory)
        else:
            with single_owner_lock:
                if single_owner_busy["active"]:
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "busy",
                                "message": "当前已有活跃语音会话，请关闭另一标签页后再试",
                            },
                            ensure_ascii=False,
                        )
                    )
                    await ws.close(code=1013)
                    return
                single_owner_busy["active"] = True
            eng = engine_or_factory

        try:
            await loop.run_in_executor(None, eng.reset)
            await ws.send_text(json.dumps({"type": "ready"}, ensure_ascii=False))
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if "text" in msg and msg["text"]:
                    data = json.loads(msg["text"])
                    cmd = data.get("cmd")
                    if cmd == "reset":
                        await loop.run_in_executor(None, eng.reset)
                        await ws.send_text(json.dumps({"type": "reset_ok"}))
                    elif cmd == "played" and hasattr(eng, "confirm_played"):
                        eng.confirm_played(int(data.get("turn_id", -1)), int(data.get("seg_idx", -1)))
                elif "bytes" in msg and msg["bytes"]:
                    raw = msg["bytes"]
                    if len(raw) != 1280 * 4:
                        continue
                    pcm_in = np.frombuffer(raw, dtype=np.float32)
                    meta, pcm_out = await loop.run_in_executor(None, eng.step_frame_80ms, pcm_in)
                    if (
                        meta.get("text")
                        or meta.get("fade_out")
                        or meta.get("error")
                        or meta.get("play_segments")
                    ):
                        await ws.send_text(json.dumps(meta, ensure_ascii=False))
                    await ws.send_bytes(pcm_out.astype(np.float32, copy=False).tobytes())
        except WebSocketDisconnect:
            pass
        finally:
            if is_factory:
                if hasattr(eng, "close"):
                    await loop.run_in_executor(None, eng.close)
            else:
                with single_owner_lock:
                    single_owner_busy["active"] = False

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    default_dsh_model = ROOT / "models/rwkv7-g1m-2.9b-dsh-search-voice-v1-gemlite-int8.pth"
    fallback_model = ROOT / "models/rwkv7-g1m-2.9b-gemlite-int8.pth"
    ap.add_argument(
        "--model",
        default=str(default_dsh_model if default_dsh_model.exists() else fallback_model),
    )
    ap.add_argument("--quant", choices=["fp16", "gemlite"], default="gemlite")
    ap.add_argument("--tts-backend", choices=["qwen3_clone", "qwen3", "zipvoice"], default="qwen3_clone")
    ap.add_argument("--tts-speaker", default="Serena")
    ap.add_argument("--persona", choices=["march7th", "default"], default="march7th")
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument(
        "--rwkv-base-url",
        default="",
        help="Remote lossless BF16 rwkv_lighting_cuda URL (e.g. http://127.0.0.1:18430/v1 via SSH forward).",
    )
    ap.add_argument("--rwkv-api-key", default="")
    ap.add_argument(
        "--native-dsh-tools",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use 2.9B native DSH <tool_call> routing (zero regex router).",
    )
    args = ap.parse_args()

    eng = PyTorchLightningDuplexEngine(
        model_path=args.model,
        quant_mode=args.quant,
        tts_backend=args.tts_backend,
        tts_speaker=args.tts_speaker,
        persona=args.persona,
        enable_search=not args.no_search,
        native_dsh_tools=args.native_dsh_tools,
        rwkv_base_url=args.rwkv_base_url,
        rwkv_api_key=args.rwkv_api_key,
    )
    app = build_app(eng)
    uvicorn.run(app, host=args.host, port=args.port, ws="auto", log_level="info")


if __name__ == "__main__":
    main()
