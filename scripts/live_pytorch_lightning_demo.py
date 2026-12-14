#!/usr/bin/env python3
"""Single-session WebSocket microphone server for the V3 deployment."""
from __future__ import annotations

import argparse
import os
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_duplex.lightning_duplex_engine import PyTorchLightningDuplexEngine

HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>RWKV-Duplex V3 语音对话</title>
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
  <h2>RWKV-Duplex V3 实时语音对话</h2>
  <div class="bar">
    <button id="btnStart">开始麦克风对话</button>
    <button id="btnStop" disabled>停止</button>
    <button id="btnReset">重置记忆</button>
    <span class="pill" id="status">未连接</span>
    <span class="pill" id="emoPill">语气: neutral</span>
    <span class="pill" id="latPill">延迟: - ms</span>
  </div>
  <div id="log">点击「开始麦克风对话」并允许浏览器使用麦克风。\n</div>
</div>
<script>
let ws = null, ctx = null, micNode = null, stream = null, nextPlay = 0;
const playing = new Set();
function stopPlayback() {
  for (const source of playing) source.stop();
  playing.clear();
  nextPlay = ctx ? ctx.currentTime : 0;
}
function releaseAudio() {
  stopPlayback();
  if (micNode) micNode.disconnect();
  if (stream) stream.getTracks().forEach(t => t.stop());
  if (ctx) ctx.close();
  micNode = stream = ctx = null;
  document.getElementById('btnStart').disabled = false;
  document.getElementById('btnStop').disabled = true;
}
const logEl = document.getElementById('log');
const stEl = document.getElementById('status');
const emoEl = document.getElementById('emoPill');
const latEl = document.getElementById('latPill');

function appendLog(s) { logEl.textContent += s; logEl.scrollTop = logEl.scrollHeight; }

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

document.getElementById('btnStart').onclick = async () => {
  document.getElementById('btnStart').disabled = true;
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/audio`);
  ws.binaryType = 'arraybuffer';
  const socket = ws;
  ws.onopen = async () => {
    stEl.textContent = '已连接 · 全双工监听中';
    document.getElementById('btnStart').disabled = true;
    document.getElementById('btnStop').disabled = false;
    let input;
    try {
      input = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    } catch (error) {
      appendLog("麦克风不可用，请检查浏览器权限。");
      socket.close();
      return;
    }
    if (socket.readyState !== WebSocket.OPEN) {
      input.getTracks().forEach(t => t.stop());
      return;
    }
    stream = input;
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
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') {
      const msg = JSON.parse(ev.data);
      if (msg.text) appendLog(msg.text);
      if (msg.emotion) emoEl.textContent = `语气: ${msg.emotion}`;
      if (msg.lat_ms !== undefined) latEl.textContent = `延迟: ${msg.lat_ms.toFixed(1)} ms`;
      if (msg.fade_out) stopPlayback();
    } else if (ctx) {
      const f32 = new Float32Array(ev.data);
      let peak = 0;
      for (let i = 0; i < f32.length; i++) if (Math.abs(f32[i]) > peak) peak = Math.abs(f32[i]);
      if (peak < 1e-4) return;
      const ab = ctx.createBuffer(1, f32.length, 24000);
      ab.copyToChannel(f32, 0);
      const bs = ctx.createBufferSource();
      bs.buffer = ab; bs.connect(ctx.destination);
      const now = ctx.currentTime;
      if (nextPlay < now) nextPlay = now + 0.02;
      playing.add(bs);
      bs.onended = () => playing.delete(bs);
      bs.start(nextPlay);
      nextPlay += ab.duration;
    }
  };
  ws.onclose = () => {
    releaseAudio();
    stEl.textContent = '已断开';
  };
};

document.getElementById('btnStop').onclick = () => {
  stopPlayback();
  if (ws) ws.close();
};
document.getElementById('btnReset').onclick = () => {
  stopPlayback();
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ cmd: 'reset' }));
  appendLog('\\n--- 已重置对话记忆 ---\\n');
};
</script>
</body>
</html>
"""


def build_app(engine: PyTorchLightningDuplexEngine) -> FastAPI:
    app = FastAPI()
    busy = asyncio.Lock()

    @app.get("/")
    async def index():
        return HTMLResponse(HTML_PAGE)

    @app.websocket("/ws/audio")
    async def ws_audio(ws: WebSocket):
        if busy.locked():
            await ws.close(code=1013)
            return
        await busy.acquire()
        try:
            await ws.accept()
            await asyncio.to_thread(engine.reset)
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if "text" in msg and msg["text"]:
                    data = json.loads(msg["text"])
                    if data.get("cmd") == "reset":
                        await asyncio.to_thread(engine.reset)
                elif "bytes" in msg and msg["bytes"]:
                    raw = msg["bytes"]
                    if len(raw) != 1280 * 4:
                        continue
                    pcm_in = np.frombuffer(raw, dtype=np.float32)
                    meta, pcm_out = await asyncio.to_thread(engine.step_frame_80ms, pcm_in)
                    if meta["text"] or meta["fade_out"]:
                        await ws.send_text(json.dumps(meta, ensure_ascii=False))
                    await ws.send_bytes(pcm_out.astype(np.float32, copy=False).tobytes())
        except WebSocketDisconnect:
            pass
        finally:
            busy.release()

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18765)
    ap.add_argument("--rwkv-base-url", default="http://127.0.0.1:18430/v1")
    ap.add_argument("--no-search", action="store_true", default=os.environ.get("NO_SEARCH") == "1")
    args = ap.parse_args()
    eng = PyTorchLightningDuplexEngine(
        enable_search=not args.no_search, rwkv_base_url=args.rwkv_base_url,
    )
    try:
        uvicorn.run(build_app(eng), host=args.host, port=args.port)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
