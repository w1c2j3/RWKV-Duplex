"""FastAPI WebSocket server for the Pure-RWKV compatibility C++ duplex backend.

Kept in a dedicated module with module-level FastAPI imports so `WebSocket` is
always resolved as a real ASGI parameter (never treated as a query parameter
under PEP 563 deferred annotations).
"""

import asyncio
import json
from typing import Any, Callable, Sequence

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from pure_rwkv_v2.runtime.rdx_protocol import AsyncRdxEngineClient

PURE_WEB_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>Pure-RWKV 兼容 C++ 后端 · 12.5Hz 全双工实验台</title>
<style>
  body { font-family: system-ui, sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:24px; }
  .card { max-width:780px; margin:0 auto; background:#1e293b; border-radius:16px; padding:24px; }
  h2 { margin-top:0; color:#a78bfa; }
  .bar { display:flex; gap:10px; flex-wrap:wrap; margin-bottom:14px; align-items:center; }
  button { padding:10px 18px; border:none; border-radius:10px; font-weight:600; cursor:pointer; }
  #btnStart { background:#22c55e; color:#052e16; }
  #btnReset { background:#f59e0b; color:#1c1917; }
  #btnStop { background:#ef4444; color:#fff; }
  button:disabled { opacity:0.5; cursor:not-allowed; }
  .pill { background:#0f172a; padding:6px 12px; border-radius:999px; font-size:13px; color:#94a3b8; }
  #log { background:#020617; border-radius:10px; padding:14px; height:300px; overflow-y:auto; white-space:pre-wrap; font-size:14px; }
</style>
</head>
<body>
<div class="card">
  <h2>Pure-RWKV 兼容 C++ 后端 · 12.5Hz 全双工实验台（端口 18888）</h2>
  <div class="bar">
    <button id="btnStart">开启 80ms 全双工麦克风</button>
    <button id="btnReset" disabled>重置会话</button>
    <button id="btnStop" disabled>停止</button>
    <span class="pill" id="stWs">连接: 未连接</span>
    <span class="pill" id="stEng">引擎: 未就绪</span>
    <span class="pill" id="stMic">麦克风: 关闭</span>
  </div>
  <div class="bar">
    <span class="pill" id="backendInfo">后端: 兼容 C++ CLI (等待握手)</span>
  </div>
  <div id="log">提示：使用 RDX1/RDX2 二进制协议驱动兼容 C++ 后端。握手就绪后才开始推流。\n</div>
</div>
<script>
let ws=null, ctx=null, stream=null, proc=null, nextPlay=0, engineReady=false;
let activeSources=[];
const logEl=document.getElementById('log');
const stWs=document.getElementById('stWs');
const stEng=document.getElementById('stEng');
const stMic=document.getElementById('stMic');
const backendInfo=document.getElementById('backendInfo');
const btnStart=document.getElementById('btnStart');
const btnReset=document.getElementById('btnReset');
const btnStop=document.getElementById('btnStop');

function log(s){ logEl.textContent+=s; logEl.scrollTop=logEl.scrollHeight; }
function resample(buf, srIn, srOut){
  if(srIn===srOut) return buf;
  const r=srIn/srOut, n=Math.floor(buf.length/r), out=new Float32Array(n);
  for(let i=0;i<n;i++){ const p=i*r, k=Math.floor(p), f=p-k; out[i]=buf[k]*(1-f)+(buf[Math.min(k+1,buf.length-1)]||0)*f; }
  return out;
}
function stopScheduledAudio(){
  for(const s of activeSources){ try{ s.stop(); s.disconnect(); }catch(e){} }
  activeSources=[];
  if(ctx) nextPlay = ctx.currentTime;
}
async function cleanupAudio(){
  stopScheduledAudio();
  if(proc){ try{ proc.disconnect(); }catch(e){} proc=null; }
  if(stream){ stream.getTracks().forEach(t=>t.stop()); stream=null; }
  if(ctx){ try{ await ctx.close(); }catch(e){} ctx=null; }
  stMic.textContent='麦克风: 关闭';
}
async function startMic(){
  try{
    stream = await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true}});
    ctx = new (window.AudioContext||window.webkitAudioContext)();
    nextPlay = ctx.currentTime;
    const src = ctx.createMediaStreamSource(stream);
    proc = ctx.createScriptProcessor(4096, 1, 1);
    let fifo = new Float32Array(0);
    proc.onaudioprocess = (ev) => {
      if(!ws || ws.readyState!==1 || !engineReady) return;
      const pcm = resample(ev.inputBuffer.getChannelData(0), ctx.sampleRate, 16000);
      const m = new Float32Array(fifo.length+pcm.length); m.set(fifo,0); m.set(pcm,fifo.length);
      let off=0;
      while(off+1280<=m.length){ ws.send(m.slice(off,off+1280).buffer); off+=1280; }
      fifo = m.slice(off);
    };
    src.connect(proc); proc.connect(ctx.destination);
    stMic.textContent='麦克风: 运行中';
  }catch(err){
    stMic.textContent='麦克风: 不可用';
    log(`[错误] 无法开启麦克风: ${err}\\n`);
    if(ws) ws.close();
  }
}

btnStart.onclick = async () => {
  btnStart.disabled=true; btnStop.disabled=false; btnReset.disabled=true;
  stWs.textContent='连接: 连接中...';
  stEng.textContent='引擎: 启动中...';
  engineReady=false;
  const proto = location.protocol==='https:'?'wss':'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/pure_duplex`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    stWs.textContent='连接: 已连接';
  };
  ws.onmessage = async (ev) => {
    if(typeof ev.data==='string'){
      let msg=null;
      try{ msg=JSON.parse(ev.data); }catch(e){ log(ev.data); return; }
      if(msg.type==='ready'){
        engineReady=true;
        stEng.textContent=`引擎: 就绪 (${msg.protocol})`;
        backendInfo.textContent=`后端: ${msg.backend_label || '兼容 C++ CLI'}`;
        btnReset.disabled=false;
        log(`[系统] 引擎握手完成: ${msg.protocol} in=${msg.in_sr}Hz out=${msg.out_sr}Hz\\n`);
        await startMic();
      } else if(msg.type==='meta'){
        if(msg.fade_out) stopScheduledAudio();
        if(msg.text) log(msg.text);
      } else if(msg.type==='reset_ok'){
        stopScheduledAudio();
        log('\\n[系统] 会话已重置\\n');
      } else if(msg.type==='error'){
        log(`\\n[引擎错误] ${msg.message}\\n`);
        stEng.textContent='引擎: 异常退出';
      }
      return;
    }
    if(!ctx) return;
    const f32 = new Float32Array(ev.data);
    const ab = ctx.createBuffer(1, f32.length, 24000); ab.copyToChannel(f32, 0);
    const s = ctx.createBufferSource(); s.buffer=ab; s.connect(ctx.destination);
    const now = ctx.currentTime; if(nextPlay < now) nextPlay = now + 0.02;
    activeSources.push(s);
    s.onended = () => { activeSources = activeSources.filter(x=>x!==s); };
    s.start(nextPlay); nextPlay += ab.duration;
  };
  ws.onclose = async () => {
    engineReady=false;
    stWs.textContent='连接: 已断开';
    stEng.textContent='引擎: 未就绪';
    btnStart.disabled=false; btnStop.disabled=true; btnReset.disabled=true;
    await cleanupAudio();
  };
};
btnReset.onclick = () => {
  if(ws && ws.readyState===1){
    ws.send(JSON.stringify({cmd:'reset'}));
  }
};
btnStop.onclick = async () => {
  if(ws) ws.close();
  await cleanupAudio();
};
</script>
</body>
</html>
"""


def create_live_web_app(
    cmd_factory: Callable[[], Sequence[str]],
    *,
    backend_label: str = "Compat C++ CLI (duplex_s2s_cli)",
    startup_timeout: float = 60.0,
    step_timeout: float = 10.0,
) -> FastAPI:
    app = FastAPI(title="Pure-RWKV Compat C++ 12.5Hz Full-Duplex")

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(PURE_WEB_HTML)

    @app.websocket("/ws/pure_duplex")
    async def ws_pure(ws: WebSocket) -> None:
        await ws.accept()
        client = AsyncRdxEngineClient(
            cmd_factory(),
            startup_timeout=startup_timeout,
            step_timeout=step_timeout,
        )
        try:
            hs = await client.start()
            await ws.send_text(
                json.dumps(
                    {
                        "type": "ready",
                        "protocol": hs.magic.decode("ascii"),
                        "in_sr": hs.in_sr,
                        "out_sr": hs.out_sr,
                        "in_frame_samples": hs.in_frame_samples,
                        "out_frame_samples": hs.out_frame_samples,
                        "backend_label": backend_label,
                    },
                    ensure_ascii=False,
                )
            )
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("text"):
                    try:
                        req = json.loads(msg["text"])
                    except Exception:
                        continue
                    if req.get("cmd") == "reset":
                        await client.reset()
                        await ws.send_text(json.dumps({"type": "reset_ok"}))
                    continue
                raw = msg.get("bytes")
                if not raw:
                    continue
                if len(raw) != hs.in_frame_bytes:
                    continue
                meta, pcm_out = await client.step(raw)
                if meta["text"] or meta["fade_out"] or not meta["is_silent"] or meta["control"]:
                    await ws.send_text(json.dumps(meta, ensure_ascii=False))
                await ws.send_bytes(pcm_out)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await ws.send_text(
                    json.dumps(
                        {"type": "error", "message": str(exc)},
                        ensure_ascii=False,
                    )
                )
            except Exception:
                pass
        finally:
            await client.close()

    return app
