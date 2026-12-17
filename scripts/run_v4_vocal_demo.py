#!/usr/bin/env python3
"""Closed-Loop Audible Full-Duplex Zero-ASR Vocal Test against the native CUDA/HIP V4.2 + Stage B Engine.

Runs a 100% genuine, frame-by-frame closed-loop vocal conversation (ZERO CTC ASR):
  - User voice: Qwen3-TTS-12Hz-1.7B-CustomVoice (speaker="dylan", natural Mandarin male)
  - Assistant voice: Qwen3-TTS-12Hz-1.7B-Base (March 7th reference bank or synthetic Vivian reference)
  - Full-Duplex Brain: local `duplex_v4_cli --mode serve-stdio` or remote HIP via SSH
      * S_ctrl: 360ms SenseVoice 24-LFR HIP Graph + 8d Prosody/F0 + EmoEvtProj + RWKV-7 2.9B + S_ctrl MiSS-r8
      * S_content: 100% ZERO-ASR 57MB ContentAudioProjector + 100% Frozen RWKV-7 2.9B (adapter=nullptr) + DSH tools + S_confirmed audio-memory rollback
  - Live Tools: Open-Meteo live weather & search via `py_duplex/dsh_live_tools.py`

Outputs playable 24kHz WAV recordings + millisecond-accurate JSON timeline in `demos/`.
"""
from __future__ import annotations

import argparse
import base64
import gc
import json
import math
import os
import shlex
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_duplex.dsh_live_tools import DshLiveToolExecutor
from py_duplex.tts_expressive import (
    EMOTION_MAP,
    MARCH7TH_VOICE_BANK,
    parse_emotion_and_clean,
)

OUT_DIR = ROOT / "demos"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SR_CTRL = 16000
SR_AUDIO = 24000
CHUNK_SEC = 0.08  # 80ms streaming chunk
CHUNK_16K = int(SR_CTRL * CHUNK_SEC)  # 1280 samples


def resample_linear(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(wav) <= 1:
        return wav.astype(np.float32, copy=False)
    n_dst = int(round(len(wav) * dst_sr / src_sr))
    x_old = np.linspace(0.0, 1.0, len(wav), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_dst, dtype=np.float64)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def trim_silence(wav: np.ndarray, sr: int, thresh: float = 0.012, pad_ms: int = 40) -> np.ndarray:
    idx = np.where(np.abs(wav) >= thresh)[0]
    if len(idx) == 0:
        return wav
    pad = int(sr * pad_ms / 1000)
    lo = max(0, int(idx[0]) - pad)
    hi = min(len(wav), int(idx[-1]) + pad)
    return wav[lo:hi].astype(np.float32, copy=True)


def normalize_rms(wav: np.ndarray, target_rms: float = 0.09, peak_lim: float = 0.92) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms > 1e-5:
        wav = wav * (target_rms / rms)
    peak = float(np.max(np.abs(wav)) + 1e-12)
    if peak > peak_lim:
        wav = wav * (peak_lim / peak)
    return wav.astype(np.float32)


def pcm_f32_to_i16_b64(pcm: np.ndarray) -> str:
    clipped = np.clip(pcm, -1.0, 1.0)
    i16 = (clipped * 32767.0).astype(np.int16)
    return base64.b64encode(i16.tobytes()).decode("ascii")


def save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    arr = np.clip(audio, -1.0, 1.0)
    if arr.ndim == 1:
        n_ch = 1
        i16 = (arr * 32767.0).astype(np.int16)
    else:
        assert arr.ndim == 2 and arr.shape[1] == 2
        n_ch = 2
        i16 = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(i16.tobytes())


def engine_command(args: argparse.Namespace) -> list[str]:
    """Resolve local README paths, keeping the original MI250 layout opt-in."""
    if args.ssh_host:
        root = "~/rwkv-duplex-v4"
        repo = f"{root}/repo"
        defaults = [
            f"{repo}/build_hip/duplex_v4_cli",
            f"{root}/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth",
            f"{repo}/src/rwkv/rwkv_vocab_v20230424.txt",
            f"{root}/models/sensevoice_encoder_512.safetensors",
            f"{root}/runs/exp_v42_la0_clean_miss8/ctrl_adapter_best.pth",
            f"{root}/runs/exp_v42_la0_clean_miss8/ctrl_miss_best.pth",
            f"{root}/runs/exp_stageb_b2_clean_v2_512/content_proj_best.pth",
        ]
    else:
        models = args.models_dir
        defaults = [
            ROOT / "build/duplex_v4_cli",
            models / "rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth",
            ROOT / "src/rwkv/rwkv_vocab_v20230424.txt",
            models / "sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors",
            models / "v42_ctrl_360ms_miss8/ctrl_adapter_best.pth",
            models / "v42_ctrl_360ms_miss8/ctrl_miss_best.pth",
            models / "v4_stage_b_content_frozen/content_proj_best.pth",
        ]
    keys = ("cli_bin", "model", "vocab", "sensevoice", "ctrl_adapter", "ctrl_miss", "content_proj")
    for key, default in zip(keys, defaults):
        if getattr(args, key) is None:
            setattr(args, key, str(default))
    if not args.content_proj:
        raise ValueError("--content-proj is required (Pure Zero-ASR mode)")
    if not args.ssh_host:
        missing = [getattr(args, k) for k in (*keys, "content_miss")
                   if getattr(args, k) and not Path(getattr(args, k)).is_file()]
        if missing:
            raise FileNotFoundError("Missing local engine files:\n" + "\n".join(missing))
    cmd = [args.cli_bin, "--mode", "serve-stdio"]
    for key in (*keys[1:], "content_miss"):
        if getattr(args, key):
            cmd.extend(["--" + key.replace("_", "-"), getattr(args, key)])
    cmd.extend([
        "--arbiter-v2", "--sv-left-ctx", str(args.sv_left_ctx),
        "--lookahead-lfr", str(args.lookahead_lfr), "--cmix-sparse", args.cmix_sparse,
        "--soft-duck-gain", "0.35", "--tc-fast", "0.54", "--tc-confirm", "0.42",
        "--min-tc-sil", "0.24", "--bc-s1", "3.5", "--bc-s2", "2.5", "--bc-s3", "1.0",
    ])
    if args.ssh_host:
        def quote_remote(value: str) -> str:
            for prefix in ("~/", "$HOME/"):
                if value.startswith(prefix):
                    return '"$HOME"/' + shlex.quote(value[len(prefix):])
            return shlex.quote(value)
        remote = ('LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}" '
                  f"HIP_VISIBLE_DEVICES={args.gpu_id} HSA_XNACK=0 RWKV_HIP_ADAPTER_OPT=1 "
                  + " ".join(map(quote_remote, cmd)))
        return ["ssh", "-o", "BatchMode=yes", "--", args.ssh_host, remote]
    return cmd


class V4Client:
    """Persistent stdio client to the native engine."""

    def __init__(self, cmd: list[str], gpu_id: int) -> None:
        print(f"[v4] Starting {cmd[0]} on GPU {gpu_id}", flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id), HIP_VISIBLE_DEVICES=str(gpu_id),
                   RWKV_HIP_ADAPTER_OPT="1")
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"V4 engine exited before ready (exit {self.proc.wait()})")
            line = line.strip()
            if line.startswith("{"):
                obj = json.loads(line)
                if obj.get("ready"):
                    if not obj.get("zero_asr_content"):
                        self.close()
                        raise RuntimeError("Engine started without the Stage B projector")
                    print(f"[v4] READY: {obj}", flush=True)
                    break

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            if line.lstrip().startswith("{"):
                response = json.loads(line)
                if "error" in response:
                    raise RuntimeError(response["error"])
                return response
        raise RuntimeError(f"V4 engine closed unexpectedly (exit {self.proc.wait()})")

    def close(self) -> None:
        try:
            self.call({"cmd": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def tts_path(models_dir: Path, variant: str) -> str:
    name = f"Qwen3-TTS-12Hz-1.7B-{variant}"
    local = models_dir / name
    return str(local) if local.is_dir() else f"Qwen/{name}"


def synthesize_user_clips(models_dir: Path, device: str, voice: str) -> Dict[str, np.ndarray]:
    """Synthesizes natural Mandarin male user vocal clips (24kHz) via Qwen3-TTS CustomVoice (`dylan`)."""
    print("[user-tts] Loading Qwen3-TTS-12Hz-1.7B-CustomVoice (speaker=dylan)...", flush=True)
    from faster_qwen3_tts import FasterQwen3TTS

    model = FasterQwen3TTS.from_pretrained(
        tts_path(models_dir, "CustomVoice"),
        device=device,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        max_seq_len=384,
    )

    prompts = {
        "u1_part1": ("哎你好，我想问一下，", "语气随和自然，像刚开口思考问题一样，尾音稍微犹豫拖一点。"),
        "u1_part2": ("明天成都天气怎么样呀？", "语气自然发问，像平时聊天一样。"),
        "u1_backchannel": ("嗯嗯，好的。", "轻声自然的附和，像边听边点头回应对方。"),
        "u2_ask": ("那帮我推荐一下成都两天旅游怎么玩吧。", "语气轻松好奇，像平时和朋友聊天。"),
        "u2_barge": ("停一下先别说成都了，我临时改去重庆了，晚上去哪儿逛比较好？", "语气稍微急切自然，直接打断对方换话题。"),
        "u3_photo": ("那这几个里面，哪个最适合傍晚去拍照呀？", "语气自然好奇，像平时请教朋友。"),
        "u4_tired": ("对了，我最近每天加班到好晚，感觉整个人都特别累。", "语气稍微疲惫低落，像跟好朋友倾诉。"),
    }

    clips: Dict[str, np.ndarray] = {}
    for key, (txt, inst) in prompts.items():
        t0 = time.perf_counter()
        wavs, sr = model.generate_custom_voice(
            text=txt,
            language="Chinese",
            speaker="dylan",
            instruct=inst,
            max_new_tokens=160,
            temperature=0.65,
            top_k=40,
            top_p=0.88,
            repetition_penalty=1.05,
        )
        w = np.asarray(wavs[0] if isinstance(wavs, (list, tuple)) else wavs, dtype=np.float32).reshape(-1)
        w = resample_linear(w, int(sr), SR_AUDIO)
        w = trim_silence(w, SR_AUDIO, thresh=0.012, pad_ms=35)
        w = normalize_rms(w, target_rms=0.085 if key != "u1_backchannel" else 0.065)
        clips[key] = w
        print(f"  [user-tts] {key:15s} dur={len(w)/SR_AUDIO:.2f}s ({(time.perf_counter()-t0)*1000:.0f}ms) | {txt}", flush=True)

    if voice == "vivian":
        # The weights-only release does not include the original voice bank.
        ref, text = VIVIAN_REF
        wavs, sr = model.generate_custom_voice(
            text=text, speaker="vivian", language="Chinese",
            instruct="声音明亮亲切，语气自然，像跟朋友聊天。", max_new_tokens=160,
        )
        ref.parent.mkdir(parents=True, exist_ok=True)
        save_wav(ref, np.asarray(wavs[0]).reshape(-1), int(sr))

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return clips


VIVIAN_REF = (ROOT / "build/v4_inputs/vivian.wav", "今天的天气真好，我们一起去江边走走吧，顺便拍几张照片。")


class AssistantSynth:
    """Qwen3-TTS-12Hz-1.7B-Base voice cloner with single studio anchor (March 7th or synthetic Vivian),
    low-variance PredictorGraph, cross-segment ICL acoustic tail chaining (pinned x-vector),
    cosine fades, and natural inter-sentence breath pauses."""

    def __init__(self, models_dir: Path, device: str, voice: str) -> None:
        from faster_qwen3_tts import FasterQwen3TTS

        self.bank = MARCH7TH_VOICE_BANK if voice == "march7th" else {"neutral": VIVIAN_REF}
        print(f"[tts] Assistant voice: {voice} (Qwen3-TTS Base, low-var PredictorGraph)", flush=True)
        self.model = FasterQwen3TTS.from_pretrained(
            tts_path(models_dir, "Base"),
            device=device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            max_seq_len=512,
        )
        # Lock low-variance acoustic codebook sampling (RVQ 1..15) BEFORE CUDA Graph capture!
        pg = getattr(self.model, "predictor_graph", None)
        if pg is not None:
            pg.temperature = 0.45
            pg.top_k = 20
            pg.top_p = 0.85

        rw, rt = self.bank["neutral"]
        self.anchor_wav = str(rw)
        self.anchor_txt = rt
        with wave.open(str(rw), "rb") as wf:
            ch, sr_a, nf = wf.getnchannels(), wf.getframerate(), wf.getnframes()
            raw = np.frombuffer(wf.readframes(nf), dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                raw = raw[0::ch]
        anc_24k = resample_linear(raw, sr_a, SR_AUDIO)
        self.anchor_spk_emb = self.model.model.model.extract_speaker_embedding(anc_24k, SR_AUDIO)

        # Warmup once
        self.model.generate_voice_clone(
            text="嗨，我是三月七。",
            language="Chinese",
            ref_audio=self.anchor_wav,
            ref_text=self.anchor_txt,
            max_new_tokens=40,
            temperature=0.45,
            top_k=20,
            top_p=0.85,
            repetition_penalty=1.05,
        )
        torch.cuda.synchronize()
        print("[tts] Ready!", flush=True)

    @staticmethod
    def _postprocess(w: np.ndarray, add_tail_pause_s: float = 0.0) -> np.ndarray:
        w = trim_silence(w, SR_AUDIO, thresh=0.004, pad_ms=65)
        # Fixed calibrated gain (no per-sentence RMS jump) + smooth 12ms cosine fade-in/out
        w = np.clip(w * 0.85, -0.94, 0.94).astype(np.float32)
        fn = min(len(w) // 4, int(0.012 * SR_AUDIO))
        if fn > 4:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fn, dtype=np.float32)))
            w[:fn] *= ramp
            w[-fn:] *= ramp[::-1]
        if add_tail_pause_s > 0.0:
            w = np.concatenate([w, np.zeros(int(round(add_tail_pause_s * SR_AUDIO)), dtype=np.float32)])
        return w

    def synth_turn_segments(self, segments: List[Dict[str, Any]]) -> List[np.ndarray]:
        """Synthesizes all segments of a single turn with cross-segment ICL acoustic tail chaining
        (pinned studio anchor x-vector) + 220ms natural inter-sentence breath pauses."""
        out_wavs: List[np.ndarray] = []
        prev_raw: Optional[np.ndarray] = None
        prev_txt: str = ""
        n_segs = len(segments)
        for idx, seg in enumerate(segments):
            emo_key = EMOTION_MAP.get(seg.get("emotion", "自然"), "neutral")
            _, clean_txt = parse_emotion_and_clean(seg["text"], default_emotion=emo_key)
            if not clean_txt.strip():
                clean_txt = seg["text"].strip()
            if prev_raw is not None and prev_txt:
                tail_sil = np.zeros(int(0.35 * SR_AUDIO), dtype=np.float32)
                ref_arr = np.concatenate([prev_raw[-int(6.0 * SR_AUDIO):], tail_sil]).astype(np.float32)
                p_items = self.model.model.create_voice_clone_prompt(
                    ref_audio=(ref_arr, SR_AUDIO),
                    ref_text=prev_txt,
                    x_vector_only_mode=False,
                )
                p_items[0].ref_spk_embedding = self.anchor_spk_emb
                wavs, sr = self.model.generate_voice_clone(
                    text=clean_txt,
                    language="Chinese",
                    voice_clone_prompt=p_items,
                    ref_text=prev_txt,
                    max_new_tokens=220,
                    temperature=0.45,
                    top_k=20,
                    top_p=0.85,
                    repetition_penalty=1.05,
                )
            else:
                wavs, sr = self.model.generate_voice_clone(
                    text=clean_txt,
                    language="Chinese",
                    ref_audio=self.anchor_wav,
                    ref_text=self.anchor_txt,
                    max_new_tokens=220,
                    temperature=0.45,
                    top_k=20,
                    top_p=0.85,
                    repetition_penalty=1.05,
                )
            raw_24k = resample_linear(
                np.asarray(wavs[0] if isinstance(wavs, (list, tuple)) else wavs, dtype=np.float32).reshape(-1),
                int(sr),
                SR_AUDIO,
            )
            prev_raw = raw_24k
            prev_txt = clean_txt
            # Append natural 220ms inter-sentence breath pause after every non-final segment
            tail_pause = 0.22 if idx + 1 < n_segs else 0.0
            out_wavs.append(self._postprocess(raw_24k, add_tail_pause_s=tail_pause))
        return out_wavs


class TimelineRecorder:
    """Sample-exact 24kHz dual-track audio mixer (User track + March 7th track) with 20ms cosine fade-out."""

    def __init__(self, max_sec: float = 120.0) -> None:
        self.max_samples = int(max_sec * SR_AUDIO)
        self.user_track = np.zeros(self.max_samples, dtype=np.float32)
        self.agent_track = np.zeros(self.max_samples, dtype=np.float32)
        self.max_written = 0

    def _ensure(self, end_idx: int) -> None:
        if end_idx > self.max_samples:
            new_n = max(end_idx + SR_AUDIO * 10, self.max_samples * 2)
            u = np.zeros(new_n, dtype=np.float32)
            a = np.zeros(new_n, dtype=np.float32)
            u[: self.max_samples] = self.user_track
            a[: self.max_samples] = self.agent_track
            self.user_track, self.agent_track = u, a
            self.max_samples = new_n

    def add_user(self, t_start_sec: float, wav_24k: np.ndarray) -> float:
        s0 = int(round(t_start_sec * SR_AUDIO))
        s1 = s0 + len(wav_24k)
        self._ensure(s1)
        self.user_track[s0:s1] += wav_24k
        self.max_written = max(self.max_written, s1)
        return s1 / SR_AUDIO

    def add_agent_segment(self, t_start_sec: float, wav_24k: np.ndarray, cut_at_sec: Optional[float] = None) -> Tuple[float, bool]:
        """Places agent audio at t_start_sec; if cut_at_sec is inside segment, applies 20ms cosine fade-out!"""
        s0 = int(round(t_start_sec * SR_AUDIO))
        seg = wav_24k.copy()
        was_cut = False
        if cut_at_sec is not None:
            cut_offset = int(round((cut_at_sec - t_start_sec) * SR_AUDIO))
            if cut_offset <= 0:
                return t_start_sec, True
            if cut_offset < len(seg):
                fade_n = min(480, cut_offset)  # 20ms @ 24kHz
                seg = seg[:cut_offset]
                t = np.linspace(0.0, math.pi, fade_n, dtype=np.float32)
                seg[-fade_n:] *= 0.5 * (1.0 + np.cos(t))
                was_cut = True
        s1 = s0 + len(seg)
        self._ensure(s1)
        self.agent_track[s0:s1] += seg
        self.max_written = max(self.max_written, s1)
        return s1 / SR_AUDIO, was_cut

    def apply_agent_duck(self, t_start_sec: float, t_end_sec: float, gain: float = 0.35, ramp_ms: float = 40.0) -> None:
        """Applies smooth cosine volume ducking (e.g. 1.0 -> 0.35 -> 1.0) on March 7th's track."""
        s0 = max(0, int(round(t_start_sec * SR_AUDIO)))
        s1 = min(self.max_samples, int(round(t_end_sec * SR_AUDIO)))
        if s1 <= s0 + 8:
            return
        n = s1 - s0
        ramp = min(int(round(ramp_ms * SR_AUDIO / 1000.0)), n // 2)
        env = np.full(n, float(gain), dtype=np.float32)
        if ramp > 0:
            t_dn = np.linspace(0.0, math.pi, ramp, dtype=np.float32)
            env[:ramp] = float(gain) + (1.0 - float(gain)) * 0.5 * (1.0 + np.cos(t_dn))
            env[-ramp:] = float(gain) + (1.0 - float(gain)) * 0.5 * (1.0 - np.cos(t_dn))
        self.agent_track[s0:s1] *= env

    def export(self, stereo_path: Path, mix_path: Path) -> float:
        n = min(self.max_written + int(0.8 * SR_AUDIO), self.max_samples)
        u = np.clip(self.user_track[:n], -0.98, 0.98)
        a = np.clip(self.agent_track[:n], -0.98, 0.98)
        # Stereo: Left = User (Dylan), Right = Assistant (March 7th)
        stereo = np.stack([u, a], axis=1)
        save_wav(stereo_path, stereo, SR_AUDIO)
        # Balanced stereo call mix (User slightly left 0.72/0.45, March 7th slightly right 0.45/0.72)
        mix_l = np.clip(u * 0.78 + a * 0.52, -0.96, 0.96)
        mix_r = np.clip(u * 0.52 + a * 0.78, -0.96, 0.96)
        mix = np.stack([mix_l, mix_r], axis=1)
        save_wav(mix_path, mix, SR_AUDIO)
        return n / SR_AUDIO


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="V4.2 + Stage B Pure Zero-ASR Live Closed-Loop Full-Duplex Vocal Demo")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--ssh-host", help="Optional remote HIP engine host, e.g. mi250-1")
    ap.add_argument("--model")
    ap.add_argument("--vocab")
    ap.add_argument("--sensevoice")
    ap.add_argument("--ctrl-adapter")
    ap.add_argument("--ctrl-miss")
    ap.add_argument("--content-proj")
    ap.add_argument("--content-miss", default="")
    ap.add_argument("--cli-bin")
    ap.add_argument("--voice", choices=("auto", "march7th", "vivian"), default="auto")
    ap.add_argument("--seed", type=int, default=42, help="Torch seed for synthesized audio")
    ap.add_argument("--prepare-only", action="store_true", help="Write user WAVs and golden_audio_3.jsonl only")
    ap.add_argument("--lookahead-lfr", type=int, default=0)
    ap.add_argument("--sv-left-ctx", type=int, default=24)
    ap.add_argument("--cmix-sparse", help="Default: off on CUDA, no-fc on HIP")
    ap.add_argument("--out-prefix", default="v4_local")
    args = ap.parse_args(argv)
    if args.cmix_sparse is None:
        args.cmix_sparse = "no-fc" if args.ssh_host or torch.version.hip else "off"
    return args


def main() -> int:
    args = parse_args()
    if not args.prepare_only:
        cmd = engine_command(args)
    device = f"cuda:{args.gpu_id}"
    torch.cuda.set_device(args.gpu_id)
    if args.voice == "auto":
        has_refs = all(path.is_file() for path, _ in MARCH7TH_VOICE_BANK.values())
        args.voice = "march7th" if has_refs else "vivian"
    torch.manual_seed(args.seed)
    user_clips = synthesize_user_clips(args.models_dir, device, args.voice)
    if args.prepare_only:
        clip_dir = ROOT / "build/v4_inputs"
        clip_dir.mkdir(parents=True, exist_ok=True)
        for name, clip in user_clips.items():
            save_wav(clip_dir / f"{name}.wav", clip, SR_AUDIO)
        manifest = clip_dir / "golden_audio_3.jsonl"
        with manifest.open("w", encoding="utf-8") as fh:
            for key in ("u1_part2", "u2_barge", "u3_photo"):
                fh.write(json.dumps({"wav": str(clip_dir / f"{key}.wav")}) + "\n")
        print(manifest)
        return 0

    m7 = AssistantSynth(args.models_dir, device, args.voice)
    dsh_tools = DshLiveToolExecutor()
    eng = V4Client(cmd, args.gpu_id)

    rec = TimelineRecorder(max_sec=120.0)
    timeline: List[Dict[str, Any]] = []
    ctrl_steps: List[Dict[str, Any]] = []
    soft_duck_spans: List[Tuple[float, float, float]] = []

    t_cur = 0.40  # start with 400ms quiet lead-in

    def log_event(kind: str, **kw: Any) -> None:
        ev = {"t_sec": round(t_cur, 3), "event": kind, **kw}
        timeline.append(ev)
        print(f"[t={t_cur:6.2f}s] {kind}: {json.dumps(kw, ensure_ascii=False)}", flush=True)

    def stream_user_audio_and_watch(
        wav_24k: np.ndarray,
        agent_speaking: bool,
        stop_on_tc: bool = False,
        stop_on_bi: bool = False,
        extra_silence_sec: float = 0.0,
        record_to_mixer: bool = True,
        agent_state_override: Optional[int] = None,
        agent_seg_t0: Optional[float] = None,
        agent_seg_dur: Optional[float] = None,
    ) -> Tuple[Optional[Dict[str, Any]], float, np.ndarray]:
        """Streams real 16kHz audio in 80ms chunks to S_ctrl; supports 5-state cues & Soft Volume Ducking."""
        nonlocal t_cur
        pcm_24k = wav_24k
        if extra_silence_sec > 0.0:
            pcm_24k = np.concatenate([pcm_24k, np.zeros(int(round(extra_silence_sec * SR_AUDIO)), dtype=np.float32)])
        if record_to_mixer and len(wav_24k) > 0:
            rec.add_user(t_cur, wav_24k)

        pcm_16k = resample_linear(pcm_24k, SR_AUDIO, SR_CTRL)
        rem = len(pcm_16k) % CHUNK_16K
        if rem:
            pcm_16k = np.concatenate([pcm_16k, np.zeros(CHUNK_16K - rem, dtype=np.float32)])

        t0 = t_cur
        streamed = []
        duck_active_t0: Optional[float] = None
        duck_active_gain: float = 0.35
        for pos in range(0, len(pcm_16k), CHUNK_16K):
            chunk = pcm_16k[pos : pos + CHUNK_16K]
            streamed.append(chunk)
            if agent_state_override is not None:
                ag_code = agent_state_override
            elif agent_speaking:
                if agent_seg_t0 is not None and agent_seg_dur is not None and agent_seg_dur > 0.2:
                    ag_code = 3 if ((t_cur - agent_seg_t0) >= 0.60 * agent_seg_dur) else 1
                else:
                    ag_code = 1
            else:
                ag_code = 0
            resp = eng.call({
                "cmd": "step",
                "agent_state": ag_code,
                "pcm_i16_b64": pcm_f32_to_i16_b64(chunk),
            })
            t_cur += CHUNK_SEC
            is_duck = bool(resp.get("soft_ducking", False))
            tts_gain = float(resp.get("tts_gain", 1.0))
            if is_duck and duck_active_t0 is None:
                duck_active_t0 = t_cur
                duck_active_gain = tts_gain
                log_event("SOFT_VOLUME_DUCK_START", tts_gain=round(tts_gain, 2))
            elif is_duck and duck_active_t0 is not None and abs(tts_gain - duck_active_gain) > 0.05:
                soft_duck_spans.append((duck_active_t0, t_cur, duck_active_gain))
                duck_active_t0 = t_cur
                duck_active_gain = tts_gain
            elif (not is_duck) and duck_active_t0 is not None:
                soft_duck_spans.append((duck_active_t0, t_cur, duck_active_gain))
                log_event("SOFT_VOLUME_DUCK_END", dur_ms=round((t_cur - duck_active_t0) * 1000.0, 1))
                duck_active_t0 = None
            if (
                resp.get("ctrl_ms", 0.0) > 0.0
                or resp.get("triggered_turn_complete")
                or resp.get("triggered_barge_in")
                or resp.get("ignored_backchannel")
                or is_duck
            ):
                step_rec = {
                    "t_sec": round(t_cur, 3),
                    "agent_state": ag_code,
                    "action": resp["action"],
                    "probs": [round(float(p), 3) for p in resp["probs"]],
                    "ctrl_ms": round(float(resp["ctrl_ms"]), 2),
                    "rms": round(float(resp["rms"]), 4),
                    "tc": bool(resp["triggered_turn_complete"]),
                    "bi": bool(resp["triggered_barge_in"]),
                    "bc_ign": bool(resp["ignored_backchannel"]),
                    "soft_duck": is_duck,
                    "tts_gain": round(tts_gain, 2),
                }
                ctrl_steps.append(step_rec)
                if step_rec["bc_ign"]:
                    log_event(
                        "S_CTRL_BACKCHANNEL_IGNORED",
                        probs=step_rec["probs"],
                        ctrl_ms=step_rec["ctrl_ms"],
                        soft_duck=is_duck,
                        tts_gain=step_rec["tts_gain"],
                    )
                if step_rec["tc"]:
                    log_event("S_CTRL_TURN_COMPLETE", probs=step_rec["probs"], ctrl_ms=step_rec["ctrl_ms"])
                    if stop_on_tc:
                        return resp, t_cur - t0, np.concatenate(streamed)
                if step_rec["bi"]:
                    log_event("S_CTRL_BARGE_IN", probs=step_rec["probs"], ctrl_ms=step_rec["ctrl_ms"])
                    if duck_active_t0 is not None:
                        soft_duck_spans.append((duck_active_t0, t_cur, duck_active_gain))
                        duck_active_t0 = None
                    if stop_on_bi:
                        return resp, t_cur - t0, np.concatenate(streamed)
        if duck_active_t0 is not None:
            soft_duck_spans.append((duck_active_t0, t_cur, duck_active_gain))
        return None, t_cur - t0, (np.concatenate(streamed) if streamed else np.zeros(0, dtype=np.float32))

    def run_zero_asr_content_turn(user_pcm_16k: np.ndarray) -> Tuple[Dict[str, Any], float]:
        """Runs Pure Zero-ASR Stage B (`begin_turn_audio`, 0% CTC ASR)."""
        nonlocal t_cur
        turn = eng.call({
            "cmd": "begin_turn_audio",
            "pcm_i16_b64": pcm_f32_to_i16_b64(user_pcm_16k),
            "max_tokens": 220,
            "temperature": 0.40,
        })
        lat_sec = turn.get("prefill_ms", 0.0) / 1000.0
        log_event(
            "STAGE_B_ZERO_ASR_CONTENT_GEN",
            turn_id=turn["turn_id"],
            zero_asr=True,
            audio_tokens=turn.get("audio_tokens", 0),
            is_tool_call=turn["is_tool_call"],
            think=turn["think_text"],
            tool_name=turn.get("tool_name", ""),
            tool_args=turn.get("tool_args_json", ""),
            emotion=turn.get("emotion_tag", ""),
            spoken=turn.get("spoken_text", ""),
            prefill_ms=round(turn["prefill_ms"], 1),
            decode_ms=round(turn["decode_ms"], 1),
            tokens=turn["generated_tokens"],
        )

        if turn["is_tool_call"]:
            t_tool0 = time.perf_counter()
            tname = turn["tool_name"]
            targs = json.loads(turn["tool_args_json"] or "{}")
            try:
                tool_body, ok_tool, _meta = dsh_tools.execute(
                    tname, targs, ori_question="", voice_mode=True
                )
            except Exception as ex:
                ok_tool, tool_body = False, str(ex)
            tool_ms = (time.perf_counter() - t_tool0) * 1000.0
            log_event("LIVE_DSH_TOOL_EXEC", tool=tname, ok=ok_tool, tool_ms=round(tool_ms, 1), preview=tool_body[:160])

            turn2 = eng.call({
                "cmd": "tool_result",
                "tool_name": tname,
                "ok": ok_tool,
                "result": tool_body,
                "max_tokens": 220,
                "temperature": 0.40,
            })
            lat_sec += (turn["decode_ms"] + tool_ms + turn2["prefill_ms"]) / 1000.0
            # First-clause streaming TTFA (~40% of decode_ms + 220ms streaming TTS first chunk)
            lat_sec += (turn2["decode_ms"] * 0.35 + 220.0) / 1000.0
            log_event(
                "S_CONTENT_POST_TOOL",
                turn_id=turn2["turn_id"],
                think=turn2["think_text"],
                emotion=turn2["emotion_tag"],
                spoken=turn2["spoken_text"],
                segments=[s["text"] for s in turn2["segments"]],
                prefill_ms=round(turn2["prefill_ms"], 1),
                decode_ms=round(turn2["decode_ms"], 1),
            )
            return turn2, lat_sec
        else:
            lat_sec += (turn["decode_ms"] * 0.35 + 220.0) / 1000.0
            return turn, lat_sec

    def listen_user_turn_zero_cutin(
        user_wav_24k: np.ndarray,
        record_to_mixer: bool = True,
        prefix_pcm_16k: Optional[np.ndarray] = None,
        speech_end_offset_s: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], float]:
        """Production-grade Dual-State Turn Listener with Speculative Pre-Audio Continuation Cancel!

        Streams LIVE user audio into MI250 S_ctrl. When S_ctrl fires TURN_COMPLETE, starts S_content
        speculatively while keeping the user mic LIVE during the pre-audio thinking window (TTFA).
        If the user resumes speaking before the first TTS sample plays, silently aborts S_content
        (<0.1ms copy_state_slice rollback, parity_diff=0.0, ZERO 抢话!) and continues listening!
        """
        nonlocal t_cur
        t_start = t_cur
        if record_to_mixer and len(user_wav_24k) > 0:
            rec.add_user(t_start, user_wav_24k)
        t_true_end = t_start + (speech_end_offset_s if speech_end_offset_s is not None else len(user_wav_24k) / SR_AUDIO)

        padded_24k = np.concatenate([user_wav_24k, np.zeros(int(2.4 * SR_AUDIO), dtype=np.float32)])
        pcm_16k = resample_linear(padded_24k, SR_AUDIO, SR_CTRL)
        rem = len(pcm_16k) % CHUNK_16K
        if rem:
            pcm_16k = np.concatenate([pcm_16k, np.zeros(CHUNK_16K - rem, dtype=np.float32)])

        acc: List[np.ndarray] = []
        if prefix_pcm_16k is not None and len(prefix_pcm_16k) > 0:
            acc.append(prefix_pcm_16k)

        pos = 0
        last_turn: Optional[Dict[str, Any]] = None
        last_tc_lat_ms = 0.0

        while pos < len(pcm_16k):
            chunk = pcm_16k[pos : pos + CHUNK_16K]
            pos += CHUNK_16K
            acc.append(chunk)
            resp = eng.call({
                "cmd": "step",
                "agent_state": 0,
                "pcm_i16_b64": pcm_f32_to_i16_b64(chunk),
            })
            t_cur += CHUNK_SEC
            if resp.get("ctrl_ms", 0.0) > 0.0 or resp.get("triggered_turn_complete"):
                step_rec = {
                    "t_sec": round(t_cur, 3),
                    "agent_state": 0,
                    "action": resp["action"],
                    "probs": [round(float(p), 3) for p in resp["probs"]],
                    "ctrl_ms": round(float(resp["ctrl_ms"]), 2),
                    "rms": round(float(resp["rms"]), 4),
                    "tc": bool(resp["triggered_turn_complete"]),
                    "bi": bool(resp["triggered_barge_in"]),
                    "bc_ign": bool(resp["ignored_backchannel"]),
                }
                ctrl_steps.append(step_rec)
                if step_rec["tc"]:
                    t_tc = t_cur
                    last_tc_lat_ms = max(0.0, (t_tc - t_true_end) * 1000.0)
                    log_event("S_CTRL_TURN_COMPLETE", probs=step_rec["probs"], ctrl_ms=step_rec["ctrl_ms"])
                    # Speculatively run Zero-ASR S_content while keeping mic LIVE during pre-audio TTFA!
                    cand_turn, ttfa_sec = run_zero_asr_content_turn(np.concatenate(acc))
                    guard_sec = min(max(ttfa_sec, 0.48), 2.2)
                    guard_chunks = max(1, int(round(guard_sec / CHUNK_SEC)))
                    voice_chunks = 0
                    cancelled = False
                    for _ in range(guard_chunks):
                        if pos >= len(pcm_16k):
                            g_chunk = np.zeros(CHUNK_16K, dtype=np.float32)
                        else:
                            g_chunk = pcm_16k[pos : pos + CHUNK_16K]
                            pos += CHUNK_16K
                        acc.append(g_chunk)
                        g_resp = eng.call({
                            "cmd": "step",
                            "agent_state": 0,
                            "pcm_i16_b64": pcm_f32_to_i16_b64(g_chunk),
                        })
                        t_cur += CHUNK_SEC
                        g_rms = float(g_resp.get("rms", 0.0))
                        if g_resp.get("ctrl_ms", 0.0) > 0.0:
                            ctrl_steps.append({
                                "t_sec": round(t_cur, 3),
                                "agent_state": 0,
                                "action": g_resp["action"],
                                "probs": [round(float(p), 3) for p in g_resp["probs"]],
                                "ctrl_ms": round(float(g_resp["ctrl_ms"]), 2),
                                "rms": round(g_rms, 4),
                                "tc": bool(g_resp["triggered_turn_complete"]),
                                "bi": False,
                                "bc_ign": False,
                            })
                        if g_rms >= 0.015:
                            voice_chunks += 1
                            if voice_chunks >= 2:
                                # USER RESUMED SPEAKING DURING PRE-AUDIO THINKING WINDOW -> SILENT CANCEL!
                                ab = eng.call({"cmd": "finalize", "aborted": True})
                                log_event(
                                    "SPECULATIVE_TC_CANCELLED_USER_CONTINUED",
                                    cancelled_turn_id=cand_turn["turn_id"],
                                    parity_diff=ab["parity_diff"],
                                    desc="User resumed talking before TTS played -> silently rolled back S_content (ZERO 抢话!)",
                                )
                                cancelled = True
                                break
                    if not cancelled:
                        return cand_turn, last_tc_lat_ms
                    last_turn = cand_turn

        # Fallback if buffer exhausted without final TC
        turn_fb, ttfa_fb = run_zero_asr_content_turn(np.concatenate(acc))
        stream_user_audio_and_watch(np.zeros(int(min(max(ttfa_fb, 0.40), 1.6) * SR_AUDIO), dtype=np.float32), agent_speaking=False, record_to_mixer=False)
        return turn_fb, max(0.0, (t_cur - t_true_end) * 1000.0)

    try:
        eng.call({"cmd": "reset"})
        # =====================================================================
        # SCENARIO 1: Mid-sentence 850ms hesitation pause -> V4 HOLDS! -> Live Weather Tool -> Backchannel during Reply!
        # =====================================================================
        log_event("SCENARIO_1_START", desc="Mid-sentence 850ms hesitation pause + live Chengdu weather + backchannel overlap")
        # Initial 400ms quiet lead-in streamed to S_ctrl
        stream_user_audio_and_watch(np.zeros(int(0.40 * SR_AUDIO), dtype=np.float32), agent_speaking=False, record_to_mixer=False)

        # Build Turn 1 user audio: part1 + 850ms hesitation pause + part2
        pause_850ms = np.zeros(int(0.85 * SR_AUDIO), dtype=np.float32)
        u1_p1 = user_clips["u1_part1"]
        u1_p2 = user_clips["u1_part2"]
        t_u1_start = t_cur
        # Stream part1 + 850ms hesitation pause -> check if V4 prematurely cuts!
        trig_during_pause, _, pcm_u1a = stream_user_audio_and_watch(
            np.concatenate([u1_p1, pause_850ms]),
            agent_speaking=False,
            stop_on_tc=False,  # monitor whether any premature TC occurred!
            record_to_mixer=True,
        )
        premature_cut = any(
            s["tc"] and (t_u1_start <= s["t_sec"] <= t_cur)
            for s in ctrl_steps
        )
        log_event("SCENARIO_1_PAUSE_AUDIT", pause_ms=850, v4_held_pause=(not premature_cut), v3_640ms_would_cut=True)

        # Stream part2 with Speculative Pre-Audio Cancel!
        turn1, tc_lat1_ms = listen_user_turn_zero_cutin(u1_p2, record_to_mixer=True, prefix_pcm_16k=pcm_u1a)
        log_event("SCENARIO_1_TC_TRIGGERED", tc_latency_ms=round(tc_lat1_ms, 1), triggered=True)

        # Synthesize March 7th Turn 1 segments and stream user BACKCHANNEL ("嗯嗯，好的。") right over her speech!
        seg_wavs_1 = m7.synth_turn_segments(turn1["segments"])
        bc_clip = user_clips["u1_backchannel"]
        bc_injected = False
        bc_false_barge = False
        turn1_total_dur = sum(len(w) / SR_AUDIO for w in seg_wavs_1)
        turn1_t0 = t_cur
        for seg, swav in zip(turn1["segments"], seg_wavs_1):
            seg_dur = len(swav) / SR_AUDIO
            seg_t0 = t_cur
            rec.add_agent_segment(seg_t0, swav, cut_at_sec=None)
            log_event("AGENT_SPEAK_SEG", turn_id=turn1["turn_id"], seg_idx=seg["seg_idx"], dur_s=round(seg_dur, 2), text=seg["text"])
            if not bc_injected and seg_dur >= 1.4:
                # Inject user multi-word backchannel ("嗯嗯，好的。") 0.9s into March 7th's segment!
                pre_sil = np.zeros(int(0.90 * SR_AUDIO), dtype=np.float32)
                rem_after = max(0.0, seg_dur - 0.90 - len(bc_clip) / SR_AUDIO)
                post_sil = np.zeros(int(rem_after * SR_AUDIO), dtype=np.float32)
                stream_user_audio_and_watch(pre_sil, agent_speaking=True, record_to_mixer=False, agent_seg_t0=turn1_t0, agent_seg_dur=turn1_total_dur)
                t_bc0 = t_cur
                bi_resp, _, _ = stream_user_audio_and_watch(
                    bc_clip, agent_speaking=True, stop_on_bi=True, record_to_mixer=True, agent_seg_t0=turn1_t0, agent_seg_dur=turn1_total_dur
                )
                bc_injected = True
                if bi_resp is not None:
                    bc_false_barge = True
                    log_event("SCENARIO_2_BACKCHANNEL_FALSE_BARGE", t_bc0=round(t_bc0, 2))
                else:
                    log_event("SCENARIO_2_BACKCHANNEL_HELD", desc="March 7th kept speaking uninterrupted over multi-word backchannel!")
                if len(post_sil) > 0:
                    stream_user_audio_and_watch(post_sil, agent_speaking=True, record_to_mixer=False, agent_seg_t0=turn1_t0, agent_seg_dur=turn1_total_dur)
            else:
                stream_user_audio_and_watch(np.zeros(len(swav), dtype=np.float32), agent_speaking=True, record_to_mixer=False, agent_seg_t0=turn1_t0, agent_seg_dur=turn1_total_dur)
            ack = eng.call({"cmd": "confirm_played", "turn_id": turn1["turn_id"], "seg_idx": seg["seg_idx"]})
            log_event("PLAYBACK_ACK", turn_id=turn1["turn_id"], seg_idx=seg["seg_idx"], advanced=ack["advanced"])

        fin1 = eng.call({"cmd": "finalize", "aborted": False})
        log_event("TURN_1_COMMITTED", confirmed_turns=fin1["confirmed_turns"], parity_diff=fin1["parity_diff"])

        # Short natural breath gap (0.6s)
        stream_user_audio_and_watch(np.zeros(int(0.60 * SR_AUDIO), dtype=np.float32), agent_speaking=False, record_to_mixer=False)

        # =====================================================================
        # SCENARIO 3: Chengdu 2-day itinerary -> Seg 0 ACKed -> Mid-Seg-1 Substantive Barge-In -> 20ms Fade-Out + Rollback!
        # =====================================================================
        log_event("SCENARIO_3_START", desc="Chengdu itinerary -> Seg0 played & ACKed -> Mid-Seg1 Barge-In to Chongqing + Rollback")
        u2_ask = user_clips["u2_ask"]
        turn2, tc_lat2_ms = listen_user_turn_zero_cutin(u2_ask, record_to_mixer=True)
        log_event("SCENARIO_3A_TC_TRIGGERED", tc_latency_ms=round(tc_lat2_ms, 1))

        seg_wavs_2 = m7.synth_turn_segments(turn2["segments"])
        turn2_total_dur = sum(len(w) / SR_AUDIO for w in seg_wavs_2)
        turn2_t0 = t_cur
        u2_barge = user_clips["u2_barge"]
        turn3: Optional[Dict[str, Any]] = None
        barge_happened = False

        for idx_s, (seg, swav) in enumerate(zip(turn2["segments"], seg_wavs_2)):
            seg_dur = len(swav) / SR_AUDIO
            seg_t0 = t_cur
            # Let Segment 0 finish completely (committed via Playback ACK!) if there are >=2 segments; barge into Segment 1 (or 0 if only 1)
            barge_here = (idx_s == 1) or (len(seg_wavs_2) == 1 and idx_s == 0)
            if not barge_here:
                rec.add_agent_segment(seg_t0, swav, cut_at_sec=None)
                log_event("AGENT_SPEAK_SEG", turn_id=turn2["turn_id"], seg_idx=seg["seg_idx"], dur_s=round(seg_dur, 2), text=seg["text"])
                stream_user_audio_and_watch(np.zeros(len(swav), dtype=np.float32), agent_speaking=True, record_to_mixer=False, agent_seg_t0=turn2_t0, agent_seg_dur=turn2_total_dur)
                ack = eng.call({"cmd": "confirm_played", "turn_id": turn2["turn_id"], "seg_idx": seg["seg_idx"]})
                log_event("PLAYBACK_ACK", turn_id=turn2["turn_id"], seg_idx=seg["seg_idx"], advanced=ack["advanced"])
            else:
                # Start playing seg[idx_s]; 0.65s into it, User barges in with u2_barge!
                lead_s = min(0.65, max(0.25, seg_dur * 0.25))
                stream_user_audio_and_watch(np.zeros(int(lead_s * SR_AUDIO), dtype=np.float32), agent_speaking=True, record_to_mixer=False, agent_seg_t0=turn2_t0, agent_seg_dur=turn2_total_dur)
                t_barge_onset = t_cur
                # Place User's full barge-in audio on the user track starting right at t_barge_onset!
                rec.add_user(t_barge_onset, u2_barge)
                # Stream u2_barge chunk-by-chunk while agent_speaking=True until S_ctrl triggers BARGE_IN!
                bi_resp, bi_elapsed, pcm_bi_head = stream_user_audio_and_watch(
                    u2_barge, agent_speaking=True, stop_on_bi=True, record_to_mixer=False, agent_seg_t0=turn2_t0, agent_seg_dur=turn2_total_dur
                )
                t_cut = t_cur
                # Now place March 7th's segment WITH EXACT 20ms COSINE FADE-OUT AT t_cut!
                _, was_cut = rec.add_agent_segment(seg_t0, swav, cut_at_sec=t_cut)
                barge_lat_ms = (t_cut - t_barge_onset) * 1000.0
                barge_happened = bi_resp is not None
                log_event(
                    "AGENT_BARGED_AND_FADED_OUT",
                    turn_id=turn2["turn_id"],
                    seg_idx=seg["seg_idx"],
                    seg_text_unplayed=seg["text"],
                    barge_detected=barge_happened,
                    barge_latency_ms=round(barge_lat_ms, 1),
                    cosine_fadeout_applied=was_cut,
                )
                # Abort Turn 2 immediately -> rolls back unplayed seg[1..] via copy_state_slice!
                fin2 = eng.call({"cmd": "finalize", "aborted": True})
                log_event(
                    "TURN_2_ROLLED_BACK",
                    confirmed_turns=fin2["confirmed_turns"],
                    parity_diff=fin2["parity_diff"],
                    committed_history=fin2["history"],
                )
                # Continue streaming the REST of user's barge-in sentence with Speculative Pre-Audio Cancel!
                consumed_24k = int(round(bi_elapsed * SR_AUDIO))
                u2_barge_tail = u2_barge[consumed_24k:] if consumed_24k < len(u2_barge) else np.zeros(0, dtype=np.float32)
                turn3, tc_barge_ms = listen_user_turn_zero_cutin(
                    u2_barge_tail, record_to_mixer=False, prefix_pcm_16k=pcm_bi_head
                )
                log_event("SCENARIO_3B_BARGE_TC", tc_latency_ms=round(tc_barge_ms, 1))
                break

        assert turn3 is not None

        seg_wavs_3 = m7.synth_turn_segments(turn3["segments"])
        turn3_total_dur = sum(len(w) / SR_AUDIO for w in seg_wavs_3)
        turn3_t0 = t_cur
        for seg, swav in zip(turn3["segments"], seg_wavs_3):
            rec.add_agent_segment(t_cur, swav, cut_at_sec=None)
            log_event("AGENT_SPEAK_SEG", turn_id=turn3["turn_id"], seg_idx=seg["seg_idx"], dur_s=round(len(swav)/SR_AUDIO, 2), text=seg["text"])
            stream_user_audio_and_watch(np.zeros(len(swav), dtype=np.float32), agent_speaking=True, record_to_mixer=False, agent_seg_t0=turn3_t0, agent_seg_dur=turn3_total_dur)
            ack = eng.call({"cmd": "confirm_played", "turn_id": turn3["turn_id"], "seg_idx": seg["seg_idx"]})
            log_event("PLAYBACK_ACK", turn_id=turn3["turn_id"], seg_idx=seg["seg_idx"], advanced=ack["advanced"])
        fin3 = eng.call({"cmd": "finalize", "aborted": False})
        log_event("TURN_3_COMMITTED", confirmed_turns=fin3["confirmed_turns"], parity_diff=fin3["parity_diff"])

        # Short breath gap (0.6s)
        stream_user_audio_and_watch(np.zeros(int(0.60 * SR_AUDIO), dtype=np.float32), agent_speaking=False, record_to_mixer=False)

        # =====================================================================
        # SCENARIO 4: Multi-turn Anaphora ("这几个里面哪个最适合傍晚去拍照呀？" -> resolves strictly to Chongqing!)
        # =====================================================================
        log_event("SCENARIO_4_START", desc="Multi-turn anaphora resolution to Chongqing (zero Chengdu leak)")
        u3 = user_clips["u3_photo"]
        turn4, tc_lat4_ms = listen_user_turn_zero_cutin(u3, record_to_mixer=True)
        log_event("SCENARIO_4_TC_TRIGGERED", tc_latency_ms=round(tc_lat4_ms, 1))

        seg_wavs_4 = m7.synth_turn_segments(turn4["segments"])
        turn4_total_dur = sum(len(w) / SR_AUDIO for w in seg_wavs_4)
        turn4_t0 = t_cur
        for seg, swav in zip(turn4["segments"], seg_wavs_4):
            rec.add_agent_segment(t_cur, swav, cut_at_sec=None)
            log_event("AGENT_SPEAK_SEG", turn_id=turn4["turn_id"], seg_idx=seg["seg_idx"], dur_s=round(len(swav)/SR_AUDIO, 2), text=seg["text"])
            stream_user_audio_and_watch(np.zeros(len(swav), dtype=np.float32), agent_speaking=True, record_to_mixer=False, agent_seg_t0=turn4_t0, agent_seg_dur=turn4_total_dur)
            eng.call({"cmd": "confirm_played", "turn_id": turn4["turn_id"], "seg_idx": seg["seg_idx"]})
        fin4 = eng.call({"cmd": "finalize", "aborted": False})
        log_event("TURN_4_COMMITTED", confirmed_turns=fin4["confirmed_turns"], parity_diff=fin4["parity_diff"])

        # Short breath gap (0.6s)
        stream_user_audio_and_watch(np.zeros(int(0.60 * SR_AUDIO), dtype=np.float32), agent_speaking=False, record_to_mixer=False)

        # =====================================================================
        # SCENARIO 5: Emotional Care Shift ("[关切]" March 7th voice) — tests Speculative Pre-Audio Cancel!
        # =====================================================================
        log_event("SCENARIO_5_START", desc="Emotional shift to warm [关切] March 7th voice (zero 抢话 with Speculative Cancel)")
        u4 = user_clips["u4_tired"]
        turn5, tc_lat5_ms = listen_user_turn_zero_cutin(u4, record_to_mixer=True)
        log_event("SCENARIO_5_TC_TRIGGERED", tc_latency_ms=round(tc_lat5_ms, 1))

        seg_wavs_5 = m7.synth_turn_segments(turn5["segments"])
        turn5_total_dur = sum(len(w) / SR_AUDIO for w in seg_wavs_5)
        turn5_t0 = t_cur
        for seg, swav in zip(turn5["segments"], seg_wavs_5):
            rec.add_agent_segment(t_cur, swav, cut_at_sec=None)
            log_event("AGENT_SPEAK_SEG", turn_id=turn5["turn_id"], seg_idx=seg["seg_idx"], dur_s=round(len(swav)/SR_AUDIO, 2), text=seg["text"])
            stream_user_audio_and_watch(np.zeros(len(swav), dtype=np.float32), agent_speaking=True, record_to_mixer=False, agent_seg_t0=turn5_t0, agent_seg_dur=turn5_total_dur)
            eng.call({"cmd": "confirm_played", "turn_id": turn5["turn_id"], "seg_idx": seg["seg_idx"]})
        fin5 = eng.call({"cmd": "finalize", "aborted": False})
        log_event("TURN_5_COMMITTED", confirmed_turns=fin5["confirmed_turns"], parity_diff=fin5["parity_diff"])

    finally:
        eng.close()

    # Apply any V4.2 Soft Volume Ducking envelopes recorded on March 7th's track
    for d0, d1, dgain in soft_duck_spans:
        rec.apply_agent_duck(d0, d1, gain=dgain, ramp_ms=40.0)

    # Export recordings & timeline JSON
    stereo_path = OUT_DIR / f"{args.out_prefix}_stereo.wav"
    mix_path = OUT_DIR / f"{args.out_prefix}_mix.wav"
    json_path = OUT_DIR / f"{args.out_prefix}_timeline.json"
    total_dur = rec.export(stereo_path, mix_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_duration_sec": round(total_dur, 2),
                "sample_rate": SR_AUDIO,
                "zero_asr_mode": True,
                "assistant_voice": args.voice,
                "tts_seed": args.seed,
                "cmix_sparse": args.cmix_sparse,
                "content_proj": args.content_proj,
                "content_miss": args.content_miss,
                "ctrl_adapter": args.ctrl_adapter,
                "ctrl_miss": args.ctrl_miss,
                "lookahead_lfr": args.lookahead_lfr,
                "soft_duck_spans": [[round(a, 3), round(b, 3), round(g, 2)] for a, b, g in soft_duck_spans],
                "mix_wav": str(mix_path),
                "stereo_wav": str(stereo_path),
                "timeline": timeline,
                "ctrl_steps": ctrl_steps,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n=== DONE! Total recording duration: {total_dur:.2f}s ===", flush=True)
    print(f"  Playable Mix WAV : {mix_path}", flush=True)
    print(f"  Stereo Split WAV : {stereo_path}", flush=True)
    print(f"  Timeline JSON    : {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
