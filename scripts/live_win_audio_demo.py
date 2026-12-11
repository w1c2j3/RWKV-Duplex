#!/usr/bin/env python3
"""
12.5 Hz Native Full-Duplex RWKV-SpeechChat Live Test Server (Windows Audio via Browser).

Bridges Windows Chrome/Edge (using the exact Windows default microphone & speaker
with hardware WebRTC AEC3) over WebSocket to `build/duplex_s2s_cli --stream-stdio`
running on WSL2 GPU.

Usage:
    python3 scripts/live_win_audio_demo.py --host 0.0.0.0 --port 8765
"""

import argparse
import asyncio
import json
import os
import struct
import subprocess
import sys
import threading
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent.parent

DEFAULT_MIMI = ROOT_DIR / "models/mimi/model.safetensors"
DEFAULT_SENSEVOICE_ENC = ROOT_DIR / "models/sensevoice_enc_12p5hz"
DEFAULT_HYBRID_THINKER = ROOT_DIR / "models/rwkv7-2.9b-duplex-s2-merged.pth"
DEFAULT_HYBRID_OVERLAY = ROOT_DIR / "models/checkpoints/thinker_s2_sensevoice_overlay.pth"
DEFAULT_THINKER = ROOT_DIR / "models/rwkv7-g1m-2.9b-20261130-ctx65536.pth"
DEFAULT_THINKER_CKPT = ROOT_DIR / "models/checkpoints/thinker_s2_clean_pure.pth"
DEFAULT_TALKER = ROOT_DIR / "models/rwkv7-g1d-0.4b-20260210-ctx8192.pth"
DEFAULT_TALKER_CKPT = ROOT_DIR / "models/checkpoints/talker_aplus_s3b_b.pth"
DEFAULT_ZIPVOICE_DIR = ROOT_DIR / "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
DEFAULT_KOKORO_DIR = ROOT_DIR / "models/kokoro-multi-lang-v1_1"
DEFAULT_VOCAB = ROOT_DIR / "src/rwkv/rwkv_vocab_v20230424.txt"
DEFAULT_BIN = ROOT_DIR / "build/duplex_s2s_cli"

CONTROL_NAMES = {
    65530: "<|duplex_sil|>",
    65531: "<|agent_bos|>",
    65532: "<|agent_eos|>",
    65533: "<|tool_pad|>",
    65534: "<|tool_bos|>",
    65535: "<|tool_eos|>",
}


def read_exact(stream, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        data = stream.read(n - got)
        if not data:
            raise EOFError(f"Engine stdout closed (expected {n} bytes, got {got})")
        chunks.append(data)
        got += len(data)
    return b"".join(chunks)


class DuplexStreamEngine:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.proc: Optional[subprocess.Popen] = None
        self.lock = threading.Lock()
        self.ready = False
        self.error: Optional[str] = None
        self.in_sr = 16000
        self.out_sr = 24000
        self.in_frame_samples = 1280
        self.out_frame_samples = 1920
        self.proto_v2 = False

    def start(self) -> None:
        if self.args.conv_mode:
            mdir = self.args.kokoro_dir
            if self.args.talker_backend == "kokoro" and "zipvoice" in str(mdir):
                mdir = str(DEFAULT_KOKORO_DIR)
            cmd = [
                str(self.args.bin),
                "--conv-mode",
                "--stream-v2",
                "--thinker", str(self.args.thinker),
                "--vocab", str(self.args.vocab),
                "--vad-model", str(self.args.vad_model),
                "--asr-dir", str(self.args.asr_dir),
                "--online-asr-dir", str(self.args.online_asr_dir),
                "--talker-kokoro", str(mdir),
                "--kokoro-sid", str(self.args.kokoro_sid),
                "--kokoro-speed", str(self.args.kokoro_speed),
                "--temperature", str(self.args.temperature),
                "--top-p", str(self.args.top_p),
                "--rep-penalty", str(self.args.rep_penalty),
                "--cmix-sparse", str(self.args.cmix_sparse),
            ]
            if self.args.system_prompt:
                cmd += ["--system-prompt", self.args.system_prompt]
        else:
            eff_thinker = str(self.args.thinker)
            eff_ckpt = str(self.args.thinker_ckpt)
            eff_sv = str(self.args.sensevoice_enc or "")
            if getattr(self.args, "hybrid_s2s", False):
                if not eff_sv and DEFAULT_SENSEVOICE_ENC.exists():
                    eff_sv = str(DEFAULT_SENSEVOICE_ENC)
                # Continuous Soft-Semantic Bridge uses pristine RWKV-7 2.9B directly without degraded overlay
                if eff_ckpt == str(DEFAULT_THINKER_CKPT):
                    eff_ckpt = ""
            cmd = [
                str(self.args.bin),
                "--stream-stdio",
                "--thinker", eff_thinker,
                "--vocab", str(self.args.vocab),
                "--temperature", str(self.args.temperature),
                "--top-p", str(self.args.top_p),
                "--rep-penalty", str(self.args.rep_penalty),
                "--cmix-sparse", str(self.args.cmix_sparse),
            ]
            if eff_sv and Path(eff_sv).exists():
                cmd += ["--sensevoice-enc", eff_sv]
            if not (eff_sv and self.args.talker_backend in ("zipvoice", "kokoro")):
                cmd += ["--mimi", str(self.args.mimi)]
            if eff_ckpt and Path(eff_ckpt).exists():
                cmd += ["--thinker-ckpt", eff_ckpt]
            if self.args.talker_backend in ("zipvoice", "kokoro"):
                mdir = self.args.kokoro_dir
                if self.args.talker_backend == "kokoro" and "zipvoice" in str(mdir):
                    mdir = str(DEFAULT_KOKORO_DIR)
                cmd += [
                    "--talker-kokoro", str(mdir),
                    "--kokoro-sid", str(self.args.kokoro_sid),
                    "--kokoro-speed", str(self.args.kokoro_speed),
                ]
            else:
                if self.args.talker and Path(self.args.talker).exists():
                    cmd += ["--talker", str(self.args.talker)]
                if self.args.talker_ckpt and Path(self.args.talker_ckpt).exists():
                    cmd += [
                        "--talker-ckpt", str(self.args.talker_ckpt),
                        "--talker-temp", str(self.args.talker_temp),
                        "--talker-top-k", str(self.args.talker_top_k),
                    ]
                    if self.args.talker_continuous:
                        cmd.append("--talker-continuous")
                    if self.args.talker_ignore_thinker_hidden:
                        cmd.append("--talker-ignore-thinker-hidden")

        print("[live_demo] Launching engine:", " ".join(cmd), file=sys.stderr, flush=True)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            bufsize=0,
        )
        hdr = read_exact(self.proc.stdout, 20)
        magic, in_sr, out_sr, in_f, out_f = struct.unpack("<4siiii", hdr)
        if magic not in (b"RDX1", b"RDX2"):
            raise RuntimeError(f"Unexpected engine handshake magic: {magic!r}")
        self.proto_v2 = (magic == b"RDX2")
        self.in_sr = in_sr
        self.out_sr = out_sr
        self.in_frame_samples = in_f
        self.out_frame_samples = out_f
        self.ready = True
        print(
            f"[live_demo] Engine READY: in={in_sr}Hz ({in_f} smp), out={out_sr}Hz ({out_f} smp)",
            file=sys.stderr,
            flush=True,
        )

    def step(self, pcm_f32_bytes: bytes) -> Tuple[dict, bytes]:
        expected = self.in_frame_samples * 4
        if len(pcm_f32_bytes) != expected:
            raise ValueError(f"Expected {expected} bytes PCM, got {len(pcm_f32_bytes)}")
        with self.lock:
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(b"\x01" + pcm_f32_bytes)
            self.proc.stdin.flush()
            hdr = read_exact(self.proc.stdout, 20)
            msg_type, is_silent, fade_out, user_state, tok_id, tool_tok, lat_ms, text_len = struct.unpack(
                "<BBBBiifI", hdr
            )
            if msg_type != 1:
                raise RuntimeError(f"Unexpected frame response type={msg_type}")
            text_bytes = read_exact(self.proc.stdout, text_len) if text_len > 0 else b""
            user_text = ""
            ttfa_ms = 0.0
            if self.proto_v2:
                user_len, ttfa_ms = struct.unpack("<If", read_exact(self.proc.stdout, 8))
                if user_len > 0:
                    user_text = read_exact(self.proc.stdout, user_len).decode("utf-8", errors="replace")
            pcm_out = read_exact(self.proc.stdout, self.out_frame_samples * 4)
            meta = {
                "type": "meta",
                "token_id": tok_id,
                "tool_token_id": tool_tok,
                "control": CONTROL_NAMES.get(tok_id, ""),
                "text": text_bytes.decode("utf-8", errors="replace"),
                "user_text": user_text,
                "user_final": (user_state == 2),
                "ttfa_ms": round(float(ttfa_ms), 1),
                "latency_ms": round(float(lat_ms), 2),
                "is_silent": bool(is_silent),
                "fade_out": bool(fade_out),
            }
            return meta, pcm_out

    def reset(self) -> None:
        with self.lock:
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(b"\x02")
            self.proc.stdin.flush()
            ack = read_exact(self.proc.stdout, 1)
            if ack != b"\x02":
                raise RuntimeError(f"Unexpected reset ack: {ack!r}")

    def set_params(self, temperature: float, top_p: float, rep_penalty: float) -> None:
        with self.lock:
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            payload = b"\x03" + struct.pack("<fff", float(temperature), float(top_p), float(rep_penalty))
            self.proc.stdin.write(payload)
            self.proc.stdin.flush()
            ack = read_exact(self.proc.stdout, 1)
            if ack != b"\x03":
                raise RuntimeError(f"Unexpected set_params ack: {ack!r}")

    def close(self) -> None:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    if self.proc.stdin:
                        self.proc.stdin.write(b"\x00")
                        self.proc.stdin.flush()
                    self.proc.wait(timeout=3)
                except Exception:
                    self.proc.kill()
            self.proc = None


def collect_sample_wavs() -> Dict[str, Path]:
    wavs: Dict[str, Path] = {}
    for folder in (
        ROOT_DIR / "models/demo_dataset",
        ROOT_DIR / "models/datasets/dc_val",
        ROOT_DIR / "models/datasets/gate_a",
        ROOT_DIR / "models/datasets",
    ):
        if folder.exists():
            for p in sorted(folder.glob("*.wav")):
                wavs[p.name] = p
    return wavs


def load_wav_16k_f32_frames(path: Path, frame_samples: int = 1280) -> List[bytes]:
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        n = w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"Only 16-bit PCM WAV supported for live feed, got width={sw}")
    total_int16 = len(raw) // 2
    ints = struct.unpack(f"<{total_int16}h", raw)
    if ch == 1:
        mono = [v / 32768.0 for v in ints]
    else:
        mono = [sum(ints[i : i + ch]) / (ch * 32768.0) for i in range(0, total_int16, ch)]

    if sr != 16000 and len(mono) > 1:
        ratio = sr / 16000.0
        out_len = max(1, int(len(mono) / ratio))
        resampled = []
        last = len(mono) - 1
        for i in range(out_len):
            pos = i * ratio
            idx = int(pos)
            frac = pos - idx
            a = mono[min(idx, last)]
            b = mono[min(idx + 1, last)]
            resampled.append(a + (b - a) * frac)
        mono = resampled

    rem = len(mono) % frame_samples
    if rem != 0:
        mono.extend([0.0] * (frame_samples - rem))

    frames = []
    for off in range(0, len(mono), frame_samples):
        frames.append(struct.pack(f"<{frame_samples}f", *mono[off : off + frame_samples]))
    return frames


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RWKV-SpeechChat 12.5Hz 全双工实时测试台</title>
<style>
  :root {
    --bg: #0b1020; --card: #121a2f; --border: #243152;
    --text: #e6ecf8; --muted: #8fa1c7; --accent: #4f8cff;
    --ok: #22c55e; --warn: #f59e0b; --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text); padding: 20px; line-height: 1.5;
  }
  .wrap { max-width: 1020px; margin: 0 auto; display: grid; gap: 16px; }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 14px; padding: 18px 20px;
  }
  h1 { margin: 0 0 6px; font-size: 20px; display: flex; align-items: center; gap: 10px; }
  h2 { margin: 0 0 12px; font-size: 15px; color: #c7d6f5; }
  .sub { color: var(--muted); font-size: 13px; margin: 0; }
  .badge {
    font-size: 12px; padding: 3px 10px; border-radius: 999px;
    background: #1d2948; color: #9ec0ff; font-weight: 600;
  }
  .badge.live { background: rgba(34,197,94,.18); color: #4ade80; }
  .badge.speak { background: rgba(79,140,255,.22); color: #7db0ff; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  select, input[type="range"] { width: 100%; }
  select {
    background: #0d1426; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 13px;
  }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  button {
    border: none; border-radius: 10px; padding: 10px 18px; font-size: 14px;
    font-weight: 600; cursor: pointer; transition: opacity .15s, transform .05s;
  }
  button:active { transform: translateY(1px); }
  button:disabled { opacity: .45; cursor: not-allowed; }
  .btn-primary { background: var(--accent); color: #fff; }
  .btn-danger { background: var(--danger); color: #fff; }
  .btn-ghost { background: #1d2846; color: var(--text); border: 1px solid var(--border); }
  .checks { display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px; color: #cbd5f0; }
  .checks label { display: inline-flex; align-items: center; gap: 6px; margin: 0; cursor: pointer; }
  .meter-box { margin-top: 8px; }
  .meter { height: 10px; background: #0c1222; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .meter-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #22c55e, #4f8cff); transition: width 60ms linear; }
  .meter-fill.out { background: linear-gradient(90deg, #38bdf8, #a855f7); }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
  .stat { background: #0d1426; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .stat .k { font-size: 11px; color: var(--muted); }
  .stat .v { font-size: 18px; font-weight: 700; margin-top: 2px; }
  .transcript {
    min-height: 92px; max-height: 200px; overflow-y: auto;
    background: #0b1120; border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; font-family: ui-monospace, Consolas, monospace; font-size: 14px;
    white-space: pre-wrap; word-break: break-word;
  }
  .ctrl-log {
    font-size: 12px; color: var(--muted); font-family: ui-monospace, Consolas, monospace;
    margin-top: 8px; min-height: 18px;
  }
  .wav-row {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    padding: 8px 0; border-bottom: 1px solid #1b2540; font-size: 13px;
  }
  .wav-row:last-child { border-bottom: none; }
  .wav-name { min-width: 240px; font-family: ui-monospace, Consolas, monospace; color: #c7d6f5; }
  audio { height: 32px; flex: 1; min-width: 220px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>
      RWKV-SpeechChat 12.5Hz 全双工实时测试台
      <span id="connBadge" class="badge">待连接</span>
      <span id="stateBadge" class="badge">IDLE</span>
    </h1>
    <p id="modelInfo" class="sub">正在查询后端模型状态...</p>
  </div>

  <div class="card">
    <h2>1. Windows 音频设备（默认与 Windows 系统当前输入/输出设备完全一致）</h2>
    <div class="grid2">
      <div>
        <label for="micSelect">输入设备（Windows 麦克风）</label>
        <select id="micSelect"><option value="default">Windows 系统默认输入设备 (Default)</option></select>
      </div>
      <div>
        <label for="spkSelect">输出设备（Windows 扬声器 / 耳机）</label>
        <select id="spkSelect"><option value="default">Windows 系统默认输出设备 (Default)</option></select>
      </div>
    </div>
    <div class="row" style="margin-top: 12px; justify-content: space-between;">
      <div class="checks">
        <label><input type="checkbox" id="chkAec" checked /> 硬件回声消除 (AEC3)</label>
        <label><input type="checkbox" id="chkNs" checked /> 降噪</label>
        <label><input type="checkbox" id="chkAgc" checked /> 自动增益</label>
      </div>
      <button class="btn-ghost" id="btnRefreshDev" type="button">刷新 Windows 设备列表</button>
    </div>
  </div>

  <div class="card">
    <h2>2. 实时全双工对话控制（16kHz 采集 → 80ms 帧 → 24kHz 实时播报）</h2>
    <div class="row">
      <button class="btn-primary" id="btnStart" type="button">开始实时对话</button>
      <button class="btn-danger" id="btnStop" type="button" disabled>停止</button>
      <button class="btn-ghost" id="btnReset" type="button" disabled>重置模型状态</button>
      <button class="btn-ghost" id="btnFeedVal" type="button" disabled>灌入中文验证音频测试</button>
    </div>

    <div class="grid2" style="margin-top: 14px;">
      <div class="meter-box">
        <label>麦克风输入电平 (16kHz)</label>
        <div class="meter"><div id="micBar" class="meter-fill"></div></div>
      </div>
      <div class="meter-box">
        <label>模型语音输出电平 (24kHz)</label>
        <div class="meter"><div id="outBar" class="meter-fill out"></div></div>
      </div>
    </div>

    <div class="grid2" style="margin-top: 14px;">
      <div>
        <label>Temperature: <strong id="tempVal">0.68</strong></label>
        <input id="tempRange" type="range" min="0" max="1.5" step="0.05" value="0.68" />
      </div>
      <div>
        <label>Top-P: <strong id="topPVal">0.88</strong> &nbsp;|&nbsp; Rep Penalty: <strong id="repVal">1.15</strong></label>
        <div class="row" style="flex-wrap: nowrap;">
          <input id="topPRange" type="range" min="0.1" max="1.0" step="0.05" value="0.88" />
          <input id="repRange" type="range" min="1.0" max="1.5" step="0.05" value="1.15" />
        </div>
      </div>
    </div>

    <div class="stats" style="margin-top: 14px;">
      <div class="stat"><div class="k">首声响应延迟 (TTFA)</div><div class="v" id="statTtfa" style="color:#4ade80;">-- ms</div></div>
      <div class="stat"><div class="k">本帧推理耗时 (预算 80ms)</div><div class="v" id="statLat">-- ms</div></div>
      <div class="stat"><div class="k">平均帧耗时</div><div class="v" id="statAvg">-- ms</div></div>
      <div class="stat"><div class="k">已处理帧数 (12.5Hz)</div><div class="v" id="statFrames">0</div></div>
    </div>
  </div>

  <div class="card">
    <h2>3. 实时多轮对话记录（SileroVAD + SenseVoice + 满血 RWKV-7 2.9B + 纳西妲极速首包 TTS）</h2>
    <div id="transcript" class="transcript" style="min-height:140px; max-height:280px;">点击「开始实时对话」后，直接用自然中文或英文提问即可多轮畅聊，说话中途也可随时插话打断...</div>
    <div id="ctrlLog" class="ctrl-log"></div>
  </div>

  <div class="card">
    <h2>4. 已有训练验证成果试听（离线 WAV 对比）</h2>
    <div id="wavList" class="sub">加载中...</div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
let ws = null;
let micCtx = null;
let micStream = null;
let micSource = null;
let micProc = null;
let outCtx = null;
let nextPlayTime = 0;
let resampleCarry = [];
let frameBuf = new Float32Array(1280);
let framePos = 0;
let inFlight = 0;
let pendingMeta = null;
let totalFrames = 0;
let latSum = 0;
let running = false;
let historyLines = [];
let livePartialUser = '';
let curAgentLine = '';

function renderDialogue() {
  const lines = [...historyLines];
  if (livePartialUser) lines.push(`👤 你 (听写中): ${livePartialUser} ...`);
  if (curAgentLine) lines.push(`🤖 纳西妲: ${curAgentLine}`);
  $('transcript').textContent = lines.join('\n');
  $('transcript').scrollTop = $('transcript').scrollHeight;
}

async function loadStatus() {
  const r = await fetch('/api/status');
  const d = await r.json();
  $('modelInfo').textContent =
    `引擎状态: ${d.ready ? 'GPU 已就绪' : '加载中'} | Thinker: ${d.thinker} (${d.thinker_ckpt}) | Talker: ${d.talker} (${d.talker_ckpt})`;

  const preferred = [
    'conv_demo_dialog_out.wav',
    'conv_test_multi_turn.wav',
    'nahida_aplus_general_tts.wav',
    'nahida_aplus_hello_tts.wav',
    'cn_user_12s_test.wav',
    'nahida_aplus_duplex12s_out.wav',
    'val2450_user.wav',
    'val2450_out_full_with_talker.wav',
  ];
  const wavs = d.wavs || [];
  const ordered = [
    ...preferred.filter(n => wavs.includes(n)),
    ...wavs.filter(n => !preferred.includes(n)).slice(0, 8),
  ];
  $('wavList').innerHTML = ordered.map(name => `
    <div class="wav-row">
      <span class="wav-name">${name}</span>
      <audio controls preload="none" src="/wav/${encodeURIComponent(name)}"></audio>
    </div>
  `).join('') || '暂无 WAV 文件';
}

async function refreshDevices() {
  try {
    // Request brief permission so Windows device labels become visible
    const tmp = await navigator.mediaDevices.getUserMedia({ audio: true });
    tmp.getTracks().forEach(t => t.stop());
  } catch (e) {
    console.warn('Mic permission check:', e);
  }
  const devs = await navigator.mediaDevices.enumerateDevices();
  const mics = devs.filter(d => d.kind === 'audioinput');
  const spks = devs.filter(d => d.kind === 'audiooutput');

  const curMic = $('micSelect').value || 'default';
  $('micSelect').innerHTML = '<option value="default">Windows 系统默认输入设备 (Default)</option>' +
    mics.filter(d => d.deviceId && d.deviceId !== 'default').map(d =>
      `<option value="${d.deviceId}">${d.label || ('麦克风 ' + d.deviceId.slice(0, 6))}</option>`
    ).join('');
  if ([...$('micSelect').options].some(o => o.value === curMic)) $('micSelect').value = curMic;

  const curSpk = $('spkSelect').value || 'default';
  $('spkSelect').innerHTML = '<option value="default">Windows 系统默认输出设备 (Default)</option>' +
    spks.filter(d => d.deviceId && d.deviceId !== 'default').map(d =>
      `<option value="${d.deviceId}">${d.label || ('输出设备 ' + d.deviceId.slice(0, 6))}</option>`
    ).join('');
  if ([...$('spkSelect').options].some(o => o.value === curSpk)) $('spkSelect').value = curSpk;
}

function rmsPercent(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
  const rms = Math.sqrt(s / Math.max(1, arr.length));
  return Math.min(100, Math.round(rms * 320));
}

function pushInputSamples(inputFloat32, srcSr) {
  if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
  $('micBar').style.width = rmsPercent(inputFloat32) + '%';

  // Linear resample srcSr -> 16000 Hz
  const ratio = srcSr / 16000.0;
  const combined = resampleCarry.length ? Float32Array.from([...resampleCarry, ...inputFloat32]) : inputFloat32;
  let pos = 0.0;
  while (pos + 1 < combined.length) {
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const sample = combined[idx] + (combined[idx + 1] - combined[idx]) * frac;
    frameBuf[framePos++] = sample;
    if (framePos === 1280) {
      if (inFlight < 4) {
        inFlight++;
        ws.send(frameBuf.buffer.slice(0));
      }
      framePos = 0;
    }
    pos += ratio;
  }
  const remIdx = Math.floor(pos);
  resampleCarry = remIdx < combined.length ? Array.from(combined.slice(remIdx)) : [];
}

function scheduleOutputPcm(pcmFloat32, isSilent) {
  if (!outCtx) return;
  $('outBar').style.width = rmsPercent(pcmFloat32) + '%';
  if (isSilent) return;
  const buf = outCtx.createBuffer(1, pcmFloat32.length, 24000);
  buf.getChannelData(0).set(pcmFloat32);
  const src = outCtx.createBufferSource();
  src.buffer = buf;
  src.connect(outCtx.destination);
  const now = outCtx.currentTime;
  if (nextPlayTime < now || nextPlayTime > now + 0.85) {
    nextPlayTime = now + 0.04;
  }
  src.start(nextPlayTime);
  nextPlayTime += buf.duration;
}

function sendParams() {
  $('tempVal').textContent = Number($('tempRange').value).toFixed(2);
  $('topPVal').textContent = Number($('topPRange').value).toFixed(2);
  $('repVal').textContent = Number($('repRange').value).toFixed(2);
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({
      type: 'params',
      temperature: Number($('tempRange').value),
      top_p: Number($('topPRange').value),
      rep_penalty: Number($('repRange').value),
    }));
  }
}

async function startLive() {
  if (running) return;
  $('btnStart').disabled = true;
  $('connBadge').textContent = '连接中...';

  const micId = $('micSelect').value;
  const audioConstraints = {
    echoCancellation: $('chkAec').checked,
    noiseSuppression: $('chkNs').checked,
    autoGainControl: $('chkAgc').checked,
    channelCount: 1,
  };
  if (micId && micId !== 'default') {
    audioConstraints.deviceId = { exact: micId };
  }

  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
  } catch (e) {
    alert('无法打开 Windows 麦克风：' + e.message);
    $('btnStart').disabled = false;
    $('connBadge').textContent = '麦克风失败';
    return;
  }

  micCtx = new AudioContext();
  outCtx = new AudioContext({ sampleRate: 24000 });
  const spkId = $('spkSelect').value;
  if (spkId && spkId !== 'default' && typeof outCtx.setSinkId === 'function') {
    try { await outCtx.setSinkId(spkId); } catch (e) { console.warn('setSinkId:', e); }
  }
  nextPlayTime = outCtx.currentTime + 0.05;

  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => {
    running = true;
    inFlight = 0;
    totalFrames = 0;
    latSum = 0;
    framePos = 0;
    resampleCarry = [];
    historyLines = [];
    livePartialUser = '';
    curAgentLine = '';
    $('transcript').textContent = '';
    $('connBadge').textContent = '实时全双工运行中';
    $('connBadge').className = 'badge live';
    $('btnStop').disabled = false;
    $('btnReset').disabled = false;
    $('btnFeedVal').disabled = false;
    sendParams();

    micSource = micCtx.createMediaStreamSource(micStream);
    micProc = micCtx.createScriptProcessor(1024, 1, 1);
    micProc.onaudioprocess = ev => {
      const ch0 = ev.inputBuffer.getChannelData(0);
      pushInputSamples(ch0, micCtx.sampleRate);
    };
    micSource.connect(micProc);
    micProc.connect(micCtx.destination);
  };

  ws.onmessage = ev => {
    if (typeof ev.data === 'string') {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'meta') {
        pendingMeta = msg;
        totalFrames++;
        latSum += msg.latency_ms;
        $('statLat').textContent = msg.latency_ms.toFixed(1) + ' ms';
        $('statAvg').textContent = (latSum / totalFrames).toFixed(1) + ' ms';
        $('statFrames').textContent = String(totalFrames);
        if (msg.ttfa_ms && msg.ttfa_ms > 0) {
          $('statTtfa').textContent = msg.ttfa_ms.toFixed(0) + ' ms';
        }
        if (msg.is_silent) {
          $('stateBadge').textContent = msg.fade_out ? 'BARGE-IN FADE' : 'LISTENING';
          $('stateBadge').className = 'badge';
        } else {
          $('stateBadge').textContent = 'SPEAKING';
          $('stateBadge').className = 'badge speak';
        }
        let dirty = false;
        if (msg.user_text) {
          if (msg.user_final) {
            if (curAgentLine) {
              historyLines.push(`🤖 纳西妲: ${curAgentLine}`);
              curAgentLine = '';
            }
            livePartialUser = '';
            historyLines.push(`👤 你: ${msg.user_text}`);
          } else {
            livePartialUser = msg.user_text;
          }
          dirty = true;
        }
        if (msg.text) {
          curAgentLine += msg.text;
          dirty = true;
        }
        if (msg.fade_out && curAgentLine) {
          if (msg.control === '<|agent_eos|>' && livePartialUser) {
            historyLines.push(`🤖 纳西妲: ${curAgentLine} [被打断]`);
          } else {
            historyLines.push(`🤖 纳西妲: ${curAgentLine}`);
          }
          curAgentLine = '';
          dirty = true;
        }
        if (dirty) renderDialogue();
        if (msg.control && msg.control !== '<|duplex_sil|>') {
          $('ctrlLog').textContent = `[帧 ${totalFrames}] 控制事件: ${msg.control}`;
        }
      } else if (msg.type === 'reset_ok') {
        historyLines = [];
        livePartialUser = '';
        curAgentLine = '';
        $('transcript').textContent = '';
        $('statTtfa').textContent = '-- ms';
        $('ctrlLog').textContent = '会话状态已重置';
        totalFrames = 0; latSum = 0;
      } else if (msg.type === 'feed_done') {
        $('ctrlLog').textContent = `验证音频灌入完成 (${msg.frames} 帧)`;
        $('btnFeedVal').disabled = false;
      }
    } else if (ev.data instanceof ArrayBuffer) {
      inFlight = Math.max(0, inFlight - 1);
      const pcm = new Float32Array(ev.data);
      const isSil = pendingMeta ? Boolean(pendingMeta.is_silent && !pendingMeta.fade_out) : false;
      scheduleOutputPcm(pcm, isSil);
    }
  };

  ws.onclose = () => stopLive();
  ws.onerror = err => console.error('WS error:', err);
}

function stopLive() {
  running = false;
  if (micProc) { try { micProc.disconnect(); } catch (_) {} micProc = null; }
  if (micSource) { try { micSource.disconnect(); } catch (_) {} micSource = null; }
  if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
  if (micCtx) { try { micCtx.close(); } catch (_) {} micCtx = null; }
  if (outCtx) { try { outCtx.close(); } catch (_) {} outCtx = null; }
  if (ws && ws.readyState === WebSocket.OPEN) { try { ws.close(); } catch (_) {} }
  ws = null;
  $('btnStart').disabled = false;
  $('btnStop').disabled = true;
  $('btnReset').disabled = true;
  $('btnFeedVal').disabled = true;
  $('connBadge').textContent = '已停止';
  $('connBadge').className = 'badge';
  $('stateBadge').textContent = 'IDLE';
  $('stateBadge').className = 'badge';
  $('micBar').style.width = '0%';
  $('outBar').style.width = '0%';
}

$('btnRefreshDev').onclick = refreshDevices;
$('btnStart').onclick = startLive;
$('btnStop').onclick = stopLive;
$('btnReset').onclick = () => { if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'reset' })); };
$('btnFeedVal').onclick = () => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    $('btnFeedVal').disabled = true;
    $('ctrlLog').textContent = '正在将真实中文测试语音实时流式灌入引擎...';
    ws.send(JSON.stringify({ type: 'feed_wav', name: 'conv_test_multi_turn.wav' }));
  }
};
$('tempRange').oninput = sendParams;
$('topPRange').oninput = sendParams;
$('repRange').oninput = sendParams;

loadStatus();
refreshDevices();
</script>
</body>
</html>
"""


def build_app(engine: DuplexStreamEngine):
    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    try:
                        await asyncio.to_thread(engine.start)
                        await send({"type": "lifespan.startup.complete"})
                    except Exception as exc:
                        engine.error = str(exc)
                        await send({"type": "lifespan.startup.failed", "message": str(exc)})
                        return
                elif msg["type"] == "lifespan.shutdown":
                    await asyncio.to_thread(engine.close)
                    await send({"type": "lifespan.shutdown.complete"})
                    return

        elif scope["type"] == "http":
            path = scope.get("path", "/")
            if path == "/":
                body = HTML_PAGE.encode("utf-8")
                await send({
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"text/html; charset=utf-8"),
                        (b"content-length", str(len(body)).encode()),
                    ],
                })
                await send({"type": "http.response.body", "body": body})
                return

            if path == "/api/status":
                wavs = list(collect_sample_wavs().keys())
                payload = json.dumps({
                    "ready": engine.ready,
                    "error": engine.error,
                    "thinker": Path(engine.args.thinker).name,
                    "thinker_ckpt": "native-g1-fast-chat" if engine.args.conv_mode else ("soft-semantic-sensevoice" if getattr(engine.args, "hybrid_s2s", False) or getattr(engine.args, "sensevoice_enc", "") else (Path(engine.args.thinker_ckpt).name if engine.args.thinker_ckpt else "none")),
                    "talker": "zipvoice-emilia-zh" if engine.args.talker_backend == "zipvoice" else ("kokoro-v1.1-zh" if engine.args.talker_backend == "kokoro" else (Path(engine.args.talker).name if engine.args.talker else "none")),
                    "talker_ckpt": "ref_nahida_24k" if engine.args.talker_backend == "zipvoice" else (f"sid={engine.args.kokoro_sid}" if engine.args.talker_backend == "kokoro" else (Path(engine.args.talker_ckpt).name if engine.args.talker_ckpt else "none")),
                    "wavs": wavs,
                }).encode("utf-8")
                await send({
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"application/json; charset=utf-8"),
                        (b"content-length", str(len(payload)).encode()),
                    ],
                })
                await send({"type": "http.response.body", "body": payload})
                return

            if path.startswith("/wav/"):
                name = path[len("/wav/"):]
                wav_map = collect_sample_wavs()
                if name in wav_map:
                    data = wav_map[name].read_bytes()
                    await send({
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"content-type", b"audio/wav"),
                            (b"content-length", str(len(data)).encode()),
                        ],
                    })
                    await send({"type": "http.response.body", "body": data})
                    return

            await send({"type": "http.response.start", "status": 404, "headers": [(b"content-type", b"text/plain")]})
            await send({"type": "http.response.body", "body": b"Not Found"})

        elif scope["type"] == "websocket":
            if scope.get("path") != "/ws":
                await send({"type": "websocket.close", "code": 1008})
                return
            await send({"type": "websocket.accept"})
            await asyncio.to_thread(engine.reset)
            try:
                while True:
                    event = await receive()
                    if event["type"] == "websocket.disconnect":
                        break
                    if event["type"] == "websocket.receive":
                        bdata = event.get("bytes")
                        tdata = event.get("text")
                        if bdata is not None:
                            meta, pcm_out = await asyncio.to_thread(engine.step, bdata)
                            await send({"type": "websocket.send", "text": json.dumps(meta)})
                            await send({"type": "websocket.send", "bytes": pcm_out})
                        elif tdata is not None:
                            cmd = json.loads(tdata)
                            ctype = cmd.get("type")
                            if ctype == "reset":
                                await asyncio.to_thread(engine.reset)
                                await send({"type": "websocket.send", "text": json.dumps({"type": "reset_ok"})})
                            elif ctype == "params":
                                await asyncio.to_thread(
                                    engine.set_params,
                                    cmd.get("temperature", 0.7),
                                    cmd.get("top_p", 0.9),
                                    cmd.get("rep_penalty", 1.15),
                                )
                            elif ctype == "feed_wav":
                                wav_map = collect_sample_wavs()
                                wname = cmd.get("name", "")
                                if wname in wav_map:
                                    await asyncio.to_thread(engine.reset)
                                    frames = await asyncio.to_thread(
                                        load_wav_16k_f32_frames, wav_map[wname], engine.in_frame_samples
                                    )
                                    for fbytes in frames:
                                        meta, pcm_out = await asyncio.to_thread(engine.step, fbytes)
                                        await send({"type": "websocket.send", "text": json.dumps(meta)})
                                        await send({"type": "websocket.send", "bytes": pcm_out})
                                        await asyncio.sleep(0.08)
                                    await send({
                                        "type": "websocket.send",
                                        "text": json.dumps({"type": "feed_done", "frames": len(frames)}),
                                    })
            except Exception as exc:
                print(f"[live_demo] WS session error: {exc}", file=sys.stderr, flush=True)
                try:
                    await send({"type": "websocket.close", "code": 1011})
                except Exception:
                    pass

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="RWKV-SpeechChat 12.5Hz Live Windows Audio Test Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--bin", default=str(DEFAULT_BIN))
    parser.add_argument("--conv-mode", action="store_true", default=True, help="Enable Route-1 Real Conversational Full-Duplex mode")
    parser.add_argument("--hybrid-s2s", action="store_true", default=False, help="Enable Hybrid SenseVoice-12.5Hz + RWKV-7 2.9B Full-Duplex + ZipVoice mode")
    parser.add_argument("--legacy-s2s", dest="conv_mode", action="store_false", help="Fallback to legacy Mimi+S2S checkpoint mode")
    parser.add_argument("--sensevoice-enc", default="", help="Optional SenseVoice 12.5Hz safetensors dir/file for native full-duplex mode")
    parser.add_argument("--vad-model", default=str(ROOT_DIR / "models/silero_vad/silero_vad.onnx"))
    parser.add_argument("--asr-dir", default=str(ROOT_DIR / "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"))
    parser.add_argument("--online-asr-dir", default=str(ROOT_DIR / "models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"))
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--mimi", default=str(DEFAULT_MIMI))
    parser.add_argument("--thinker", default=str(DEFAULT_THINKER))
    parser.add_argument("--thinker-ckpt", default=str(DEFAULT_THINKER_CKPT))
    parser.add_argument("--talker-backend", choices=["zipvoice", "kokoro", "rwkv"], default="zipvoice")
    parser.add_argument("--kokoro-dir", default=str(DEFAULT_ZIPVOICE_DIR))
    parser.add_argument("--kokoro-sid", type=int, default=47)
    parser.add_argument("--kokoro-speed", type=float, default=0.98)
    parser.add_argument("--talker", default=str(DEFAULT_TALKER))
    parser.add_argument("--talker-ckpt", default=str(DEFAULT_TALKER_CKPT))
    parser.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    parser.add_argument("--cmix-sparse", default="no-fc")
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-p", type=float, default=0.85)
    parser.add_argument("--rep-penalty", type=float, default=1.15)
    parser.add_argument("--talker-temp", type=float, default=0.0)
    parser.add_argument("--talker-top-k", type=int, default=1)
    parser.add_argument("--talker-continuous", action="store_true", default=True)
    parser.add_argument("--no-talker-continuous", dest="talker_continuous", action="store_false")
    parser.add_argument("--talker-ignore-thinker-hidden", action="store_true", default=True)
    parser.add_argument("--use-thinker-hidden", dest="talker_ignore_thinker_hidden", action="store_false")
    args = parser.parse_args()
    if args.hybrid_s2s:
        args.conv_mode = False

    engine = DuplexStreamEngine(args)
    app = build_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, ws="wsproto", log_level="info")


if __name__ == "__main__":
    main()
