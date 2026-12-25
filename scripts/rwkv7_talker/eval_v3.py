#!/usr/bin/env python3
"""Evaluate V3 RWKV-7 0.4B Foundation 12Hz Talker (Anime8 + Acoustic Forensics + Optional Zero-Shot)."""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("MIOPEN_FIND_MODE", "2")
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_talker import OOD_SENTENCES
from g2p_zh import text_to_phoneme_ids
from model import RWKV7Backbone, SPEAKER_IDS
from model_v3 import FoundationTalkerConfig, RWKV7FoundationTalker12Hz
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSSpeakerEncoderConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSSpeakerEncoder, mel_spectrogram
from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer


def acoustic_stats(wav: np.ndarray, sr: int = 24000) -> dict:
    hop = int(sr * 0.02)
    n = (len(wav) // hop) * hop
    if n < hop * 5:
        return {"pause_pct": 0.0, "dyn_db": 0.0, "hf_pct": 0.0}
    frames = wav[:n].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms)
    peak_db = float(np.percentile(rms_db, 95))
    pause_pct = float(np.mean(rms_db < peak_db - 25.0) * 100.0)
    dyn_db = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 20))
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(hop, 1.0 / sr)
    hf_pct = float(np.sum(spec[:, freqs > 4000]) / np.sum(spec) * 100.0)
    return {"pause_pct": round(pause_pct, 1), "dyn_db": round(dyn_db, 1), "hf_pct": round(hf_pct, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backbone-pth", default=os.path.expanduser("~/rwkv-talker-poc/models/rwkv7-g1d-0.4b-20260210-ctx8192.pth"))
    ap.add_argument("--qwen-dir", default=os.path.expanduser("~/rwkv-talker-poc/models/Qwen3-TTS-12Hz-0.6B-Anime8/best"))
    ap.add_argument("--ecapa-pt", default=os.path.expanduser("~/rwkv-talker-poc/data/anime8_curated/speaker_init_embeds.pt"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--use-anime-delta", action="store_true", help="Enable Stage-2 anime_spk_delta slots (1..8)")
    ap.add_argument("--temp-g0", type=float, default=0.65)
    ap.add_argument("--top-k-g0", type=int, default=30)
    ap.add_argument("--top-p-g0", type=float, default=0.90)
    ap.add_argument("--temp-rest", type=float, default=0.45)
    ap.add_argument("--top-k-rest", type=int, default=20)
    ap.add_argument("--top-p-rest", type=float, default=0.85)
    ap.add_argument("--cfg-scale", type=float, default=1.8)
    ap.add_argument("--rep-penalty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ref-wav", default="", help="Optional 24kHz ref WAV for zero-shot voice cloning test")
    ap.add_argument("--ecapa-model-pt", default=os.path.expanduser("~/rwkv-talker-poc/models/ecapa_speaker_encoder.pt"))
    args = ap.parse_args()

    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    raw_cfg = dict(ck["cfg"])
    if isinstance(raw_cfg.get("xattn_layers"), list):
        raw_cfg["xattn_layers"] = tuple(raw_cfg["xattn_layers"])
    raw_cfg["qwen_dir"] = args.qwen_dir
    cfg = FoundationTalkerConfig(**raw_cfg)

    bb = RWKV7Backbone.from_pretrained_pth(args.backbone_pth, with_lm_head=False)
    talker = RWKV7FoundationTalker12Hz(bb, cfg, qwen_dir=args.qwen_dir, load_pretrained_cp=False)
    talker.load_state_dict(ck["model"], strict=True)
    talker = talker.to(device=device, dtype=torch.bfloat16).eval()

    torch.cuda.synchronize(device)
    talker_vram_mb = torch.cuda.memory_allocated(device) / (1024 * 1024)
    print(f"[eval_v3] V3 Foundation Talker VRAM (bf16 raw): {talker_vram_mb:.1f} MiB (pruned={talker_vram_mb-128.0:.1f} MiB)", flush=True)

    tok = Qwen3TTSTokenizer.from_pretrained(str(Path(args.qwen_dir) / "speech_tokenizer"), device_map="cuda:0")
    raw_bank = torch.load(args.ecapa_pt, map_location="cpu", weights_only=False)
    ecapa_bank = {k: F.normalize(v["embed"].float(), dim=-1) for k, v in raw_bank.items()}

    # Warmup
    _ = talker.generate(ecapa_bank["march7th"], text_to_phoneme_ids("你好。"), max_frames=12, min_frames=6, cfg_scale=args.cfg_scale)
    torch.cuda.synchronize(device)

    results = []
    concat_wavs = []
    for idx, (spk, text) in enumerate(OOD_SENTENCES):
        torch.manual_seed(args.seed + idx)
        ph_ids = text_to_phoneme_ids(text)
        aid = (SPEAKER_IDS[spk] + 1) if args.use_anime_delta else 0
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        codes = talker.generate(
            ecapa_bank[spk],
            ph_ids,
            anime_spk_id=aid,
            max_frames=220,
            min_frames=8,
            temp_g0=args.temp_g0,
            top_k_g0=args.top_k_g0,
            top_p_g0=args.top_p_g0,
            temp_rest=args.temp_rest,
            top_k_rest=args.top_k_rest,
            top_p_rest=args.top_p_rest,
            rep_penalty=args.rep_penalty,
            cfg_scale=args.cfg_scale,
        )
        torch.cuda.synchronize(device)
        t_gen = time.perf_counter() - t0
        T = int(codes.shape[0])
        if T == 0:
            print(f"  [{idx}] {spk}: EMPTY!", flush=True)
            continue

        t1 = time.perf_counter()
        wavs, sr = tok.decode([{"audio_codes": codes.to(device)}])
        torch.cuda.synchronize(device)
        t_dec = time.perf_counter() - t1

        wav = np.asarray(wavs[0], dtype=np.float32)
        dur = len(wav) / float(sr)
        ac = acoustic_stats(wav, sr)
        wav_path = out_dir / f"{idx:02d}_{spk}.wav"
        sf.write(str(wav_path), wav, sr)
        concat_wavs.append(wav)
        concat_wavs.append(np.zeros(int(sr * 0.45), dtype=np.float32))

        row = {
            "idx": idx,
            "speaker": spk,
            "text": text,
            "frames": T,
            "dur_s": round(dur, 2),
            "gen_ms": round(t_gen * 1000, 1),
            "dec_ms": round(t_dec * 1000, 1),
            "pause_pct": ac["pause_pct"],
            "dyn_db": ac["dyn_db"],
            "hf_pct": ac["hf_pct"],
            "wav": str(wav_path),
        }
        results.append(row)
        print(
            f"  [{idx}] {spk:10s} T={T:3d} ({dur:.2f}s) pause={ac['pause_pct']:4.1f}% dyn={ac['dyn_db']:4.1f}dB "
            f"hf={ac['hf_pct']:4.1f}% dec={t_dec*1000:4.0f}ms | {text[:22]}",
            flush=True,
        )

    if concat_wavs:
        sf.write(str(out_dir / "all_8_voices_showcase.wav"), np.concatenate(concat_wavs), 24000)

    avg_pause = round(sum(r["pause_pct"] for r in results) / max(1, len(results)), 1)
    avg_dyn = round(sum(r["dyn_db"] for r in results) / max(1, len(results)), 1)
    summary = {
        "ckpt": args.ckpt,
        "cfg_scale": args.cfg_scale,
        "temp_g0": args.temp_g0,
        "temp_rest": args.temp_rest,
        "use_anime_delta": args.use_anime_delta,
        "talker_vram_mib": round(talker_vram_mb, 1),
        "avg_pause_pct": avg_pause,
        "avg_dyn_db": avg_dyn,
        "results": results,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[eval_v3] SUMMARY: avg_pause={avg_pause}% | avg_dyn={avg_dyn}dB | cfg={args.cfg_scale}", flush=True)


if __name__ == "__main__":
    main()
