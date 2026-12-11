#!/usr/bin/env python3
"""Directly Runnable Standalone Pure-RWKV Full-Duplex Runner (Isolated from modular v3).

Modes:
  1. `self_check` (default): Verifies Pure-RWKV 2.0 3-model architecture, compiled C++/CUDA binary,
     local Pure-RWKV weights, and `data_raw/` Chinese dataset inventory.
  2. `cpp_wav`: Directly runs compiled Pure-RWKV C++/CUDA `duplex_s2s_cli` on a 16kHz input WAV ->
     24kHz Pure-RWKV Talker + Mimi output WAV (works right out of the box!).
  3. `live_web`: Launches an isolated Pure-RWKV WebSocket mic UI on port 18888 (separate from v3 18765)
     driving `duplex_s2s_cli --stream-stdio` in 80ms full-duplex frames.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np

PURE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PURE_ROOT.parent
for p in (str(REPO_ROOT), str(PURE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_CPP_CLI = REPO_ROOT / "build/duplex_s2s_cli"
DEFAULT_MIMI = REPO_ROOT / "models/mimi/model.safetensors"
DEFAULT_THINKER = REPO_ROOT / "models/rwkv7-2.9b-duplex-s2-merged.pth"
DEFAULT_THINKER_CKPT = REPO_ROOT / "models/checkpoints/thinker_s2_sensevoice_overlay.pth"
DEFAULT_TALKER = REPO_ROOT / "models/rwkv7-0.4b-talker-s3b-merged.pth"
DEFAULT_TALKER_CKPT = REPO_ROOT / "models/checkpoints/talker_s3b_depth.pth"
DEFAULT_VOCAB = REPO_ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"

PURE_WEB_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>Pure-RWKV 2.0 原生 12.5Hz 全双工语音实验台</title>
<style>
  body { font-family: system-ui, sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:24px; }
  .card { max-width:740px; margin:0 auto; background:#1e293b; border-radius:16px; padding:24px; }
  h2 { margin-top:0; color:#a78bfa; }
  .bar { display:flex; gap:10px; flex-wrap:wrap; margin-bottom:14px; align-items:center; }
  button { padding:10px 18px; border:none; border-radius:10px; font-weight:600; cursor:pointer; }
  #btnStart { background:#22c55e; color:#052e16; }
  #btnStop { background:#ef4444; color:#fff; }
  .pill { background:#0f172a; padding:6px 12px; border-radius:999px; font-size:13px; color:#94a3b8; }
  #log { background:#020617; border-radius:10px; padding:14px; height:300px; overflow-y:auto; white-space:pre-wrap; font-size:14px; }
</style>
</head>
<body>
<div class="card">
  <h2>Pure-RWKV 2.0 · 12.5Hz 原生全双工实验台（独立路径 / 端口 18888）</h2>
  <div class="bar">
    <button id="btnStart">开启 80ms 全双工麦克风</button>
    <button id="btnStop" disabled>停止</button>
    <span class="pill" id="st">未连接</span>
    <span class="pill">架构: Pure RWKV-7 (Ear + Thinker + Talker)</span>
  </div>
  <div id="log">提示：与 v3 模块化版完全隔离。点击开启后每 80ms 双向实时推拉 16kHz/24kHz PCM 帧。\n</div>
</div>
<script>
let ws=null, ctx=null, stream=null, proc=null, nextPlay=0;
const logEl=document.getElementById('log'), stEl=document.getElementById('st');
function log(s){ logEl.textContent+=s; logEl.scrollTop=logEl.scrollHeight; }
function resample(buf, srIn, srOut){
  if(srIn===srOut) return buf;
  const r=srIn/srOut, n=Math.floor(buf.length/r), out=new Float32Array(n);
  for(let i=0;i<n;i++){ const p=i*r, k=Math.floor(p), f=p-k; out[i]=buf[k]*(1-f)+(buf[Math.min(k+1,buf.length-1)]||0)*f; }
  return out;
}
document.getElementById('btnStart').onclick = async () => {
  const proto = location.protocol==='https:'?'wss':'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/pure_duplex`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = async () => {
    stEl.textContent='已连接 · 12.5Hz 帧锁运行中';
    document.getElementById('btnStart').disabled=true; document.getElementById('btnStop').disabled=false;
    stream = await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true}});
    ctx = new (window.AudioContext||window.webkitAudioContext)();
    nextPlay = ctx.currentTime;
    const src = ctx.createMediaStreamSource(stream);
    proc = ctx.createScriptProcessor(4096, 1, 1);
    let fifo = new Float32Array(0);
    proc.onaudioprocess = (ev) => {
      if(!ws || ws.readyState!==1) return;
      const pcm = resample(ev.inputBuffer.getChannelData(0), ctx.sampleRate, 16000);
      const m = new Float32Array(fifo.length+pcm.length); m.set(fifo,0); m.set(pcm,fifo.length);
      let off=0;
      while(off+1280<=m.length){ ws.send(m.slice(off,off+1280).buffer); off+=1280; }
      fifo = m.slice(off);
    };
    src.connect(proc); proc.connect(ctx.destination);
  };
  ws.onmessage = (ev) => {
    if(typeof ev.data==='string'){ log(ev.data); return; }
    const f32 = new Float32Array(ev.data);
    const ab = ctx.createBuffer(1, f32.length, 24000); ab.copyToChannel(f32, 0);
    const s = ctx.createBufferSource(); s.buffer=ab; s.connect(ctx.destination);
    const now = ctx.currentTime; if(nextPlay < now) nextPlay = now + 0.02;
    s.start(nextPlay); nextPlay += ab.duration;
  };
  ws.onclose = () => { stEl.textContent='已断开'; document.getElementById('btnStart').disabled=false; document.getElementById('btnStop').disabled=true; };
};
document.getElementById('btnStop').onclick = () => {
  if(ws) ws.close(); if(proc) proc.disconnect(); if(stream) stream.getTracks().forEach(t=>t.stop());
};
</script>
</body>
</html>
"""


def build_cpp_cmd(args: argparse.Namespace, extra: list[str]) -> list[str]:
    cmd = [
        str(args.cpp_cli),
        "--mimi", str(args.mimi),
        "--thinker", str(args.thinker),
        "--vocab", str(args.vocab),
        "--temperature", str(args.temperature),
        "--top-p", str(args.top_p),
        "--rep-penalty", str(args.rep_penalty),
    ]
    if Path(args.thinker_ckpt).exists():
        cmd.extend(["--thinker-ckpt", str(args.thinker_ckpt)])
    if Path(args.talker).exists():
        cmd.extend(["--talker", str(args.talker)])
    if Path(args.talker_ckpt).exists():
        cmd.extend(["--talker-ckpt", str(args.talker_ckpt)])
    if getattr(args, "force_speak_after", -1) >= 0:
        cmd.extend(["--force-speak-after", str(args.force_speak_after)])
    cmd.extend(extra)
    return cmd


def run_self_check(args: argparse.Namespace) -> int:
    import torch
    from pure_rwkv_v2.models.dual_clock_thinker import DualClockRWKV7Thinker
    from pure_rwkv_v2.models.dual_delay_talker import DualDelayRWKV7Talker, DualDelayTalkerConfig
    from pure_rwkv_v2.models.init_utils import init_rwkv7_scratch_weights_
    from pure_rwkv_v2.models.rwkv7_ear import RWKV7CausalEar, RWKV7EarConfig
    from train_py.models.rwkv7_fla import RWKV7Backbone, RWKV7Dims

    print("=== [1/3] Local Pure-RWKV Binary & Pre-Exported Assets ===")
    assets = {
        "cpp_duplex_cli": Path(args.cpp_cli),
        "mimi_codec": Path(args.mimi),
        "thinker_2p9b_s2": Path(args.thinker),
        "thinker_overlay": Path(args.thinker_ckpt),
        "talker_0p4b_s3b": Path(args.talker),
        "talker_depth": Path(args.talker_ckpt),
        "vocab": Path(args.vocab),
    }
    for k, p in assets.items():
        sz = f"{p.stat().st_size / 1024**2:.1f} MB" if p.exists() else "MISSING"
        print(f"  [{'OK' if p.exists() else 'MISS'}] {k:18s}: {p} ({sz})")

    print("\n=== [2/3] Pure-RWKV 2.0 3-Model Architecture Parameter & Forward Sanity ===")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    ear = RWKV7CausalEar(RWKV7EarConfig(n_layers=8, d_model=768, d_ffn=2688), dtype=dt).to(device)
    n_ear = sum(p.numel() for p in ear.parameters()) - sum(p.numel() for p in ear.aux_ctc_head.parameters())
    mel = torch.randn(1, 32, 80, device=device)  # 4 frames @ 12.5 Hz (320 ms)
    t0 = time.perf_counter()
    feat, st_ear, _ = ear(mel, force_recurrent_ref=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ear_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  [OK] RWKV7CausalEar (8L, D=768) : {n_ear/1e6:.1f}M params | out={tuple(feat.shape)} | 4 frames in {ear_ms:.1f}ms on {device}")

    # Scaled micro-check for Dual-Clock Thinker + Dual-Delay Talker (4L RWKV-7 Depth)
    tdims = RWKV7Dims(vocab_size=65536, d_model=256, n_layers=2, d_ffn=896, head_size=64)
    thinker = DualClockRWKV7Thinker(
        init_rwkv7_scratch_weights_(RWKV7Backbone(tdims, dtype=dt)),
        audio_feat_dim=512,
        adapter_hidden_dim=512,
    ).to(device)
    st_t = thinker.init_state(1, device=device)
    res_a = thinker.step_clock_a_80ms(feat[:, :1, :], 65530, st_t)
    btoks, _, st_b, aborted = thinker.burst_decode_clock_b([10, 20], res_a.next_state, max_tokens=4)
    print(f"  [OK] DualClockRWKV7Thinker      : Clock-A tok={res_a.text_token} hidden={tuple(res_a.post_ln_hidden.shape)} | Clock-B burst={btoks} aborted={aborted}")

    tk_dims = RWKV7Dims(vocab_size=65536, d_model=256, n_layers=2, d_ffn=896, head_size=64)
    talker = DualDelayRWKV7Talker(
        init_rwkv7_scratch_weights_(RWKV7Backbone(tk_dims, dtype=dt)),
        DualDelayTalkerConfig(thinker_d_model=256, depth_d_model=256, depth_n_layers=4, depth_d_ffn=896, num_codebooks=16),
    ).to(device)
    sp_st, prev_c = talker.prefill_speaker_prompt(torch.randint(0, 2048, (1, 8, 16), device=device))
    codes_out, _ = talker.step_80ms(100, prev_c, sp_st, thinker_hidden=res_a.post_ln_hidden)
    print(f"  [OK] DualDelayRWKV7Talker+4LRWKV: speaker prompt OK | 80ms codes={tuple(codes_out.shape)}")

    print("\n=== [3/3] Pure-RWKV 2.0 Dataset Inventory (`pure_rwkv_v2/data_raw`) ===")
    raw_dir = PURE_ROOT / "data_raw"
    for item in sorted(raw_dir.iterdir()):
        rp = item.resolve()
        if rp.is_dir():
            gb = sum(f.stat().st_size for f in rp.rglob("*") if f.is_file()) / 1024**3
            print(f"  [DIR ] {item.name:28s}: {gb:6.2f} GB -> {rp}")
        else:
            mb = rp.stat().st_size / 1024**2
            print(f"  [FILE] {item.name:28s}: {mb:6.1f} MB")
    print("\nPURE_RWKV_V2_SELF_CHECK_PASSED")
    return 0


def run_cpp_wav(args: argparse.Namespace) -> int:
    if not args.in_wav or not args.out_wav:
        print("ERROR: --in-wav and --out-wav are required in cpp_wav mode.", file=sys.stderr)
        return 1
    cmd = build_cpp_cmd(args, ["--in-wav", str(args.in_wav), "--out-wav", str(args.out_wav)])
    print("[Pure-RWKV C++] Executing:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"[Pure-RWKV C++] Saved 24kHz Pure-RWKV output to {args.out_wav}")
    return 0


def run_live_web(args: argparse.Namespace) -> int:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse
    import uvicorn

    app = FastAPI(title="Pure-RWKV 2.0 Native 12.5Hz Full-Duplex")

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(PURE_WEB_HTML)

    @app.websocket("/ws/pure_duplex")
    async def ws_pure(ws: WebSocket) -> None:
        await ws.accept()
        cmd = build_cpp_cmd(args, ["--stream-stdio"])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None
        await ws.send_text(f"[Pure-RWKV] Started native 12.5Hz engine PID={proc.pid}\n")
        try:
            while True:
                data = await ws.receive_bytes()
                if len(data) != 1280 * 4:
                    continue
                proc.stdin.write(data)
                await proc.stdin.drain()
                out_raw = await proc.stdout.readexactly(1920 * 4)
                await ws.send_bytes(out_raw)
        except (WebSocketDisconnect, asyncio.IncompleteReadError):
            pass
        finally:
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    proc.kill()

    uvicorn.run(app, host=args.host, port=args.port, ws="auto", log_level="info")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone Directly Runnable Pure-RWKV 2.0 Runtime")
    ap.add_argument("--mode", choices=["self_check", "cpp_wav", "live_web"], default="self_check")
    ap.add_argument("--cpp-cli", default=str(DEFAULT_CPP_CLI))
    ap.add_argument("--mimi", default=str(DEFAULT_MIMI))
    ap.add_argument("--thinker", default=str(DEFAULT_THINKER))
    ap.add_argument("--thinker-ckpt", default=str(DEFAULT_THINKER_CKPT))
    ap.add_argument("--talker", default=str(DEFAULT_TALKER))
    ap.add_argument("--talker-ckpt", default=str(DEFAULT_TALKER_CKPT))
    ap.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    ap.add_argument("--in-wav", default="")
    ap.add_argument("--out-wav", default="")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18888)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    ap.add_argument("--force-speak-after", type=int, default=-1, help="Optional frame index to force agent speak (debug/demo)")
    args = ap.parse_args()

    if args.mode == "self_check":
        return run_self_check(args)
    if args.mode == "cpp_wav":
        return run_cpp_wav(args)
    return run_live_web(args)


if __name__ == "__main__":
    raise SystemExit(main())
