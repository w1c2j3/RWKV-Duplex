#!/usr/bin/env python3
"""Local ECAPA speaker similarity & Top-1 identification evaluator.

Uses the exact Qwen3-TTS-12Hz-0.6B-Base ECAPA-TDNN speaker_encoder (1024-d)
against the Anime8 studio speaker centroids in speaker_init_embeds.pt.
"""
from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSSpeakerEncoderConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSSpeakerEncoder, mel_spectrogram

ROOT = Path(__file__).resolve().parents[2]


def load_wav_24k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch, sr, nf = wf.getnchannels(), wf.getframerate(), wf.getnframes()
        raw = np.frombuffer(wf.readframes(nf), dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            raw = raw[0::ch]
    if sr != 24000:
        n_out = int(round(len(raw) * 24000.0 / sr))
        x_old = np.linspace(0.0, 1.0, len(raw), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        raw = np.interp(x_new, x_old, raw).astype(np.float32)
    return raw


def load_speaker_encoder(base_dir: Path, device: torch.device) -> Qwen3TTSSpeakerEncoder:
    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    spk_cfg = Qwen3TTSSpeakerEncoderConfig(**cfg["speaker_encoder_config"])
    enc = Qwen3TTSSpeakerEncoder(spk_cfg)
    sd = {}
    with safe_open(str(base_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("speaker_encoder."):
                sd[k[len("speaker_encoder."):]] = f.get_tensor(k)
    missing, unexpected = enc.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    enc.to(device).float().eval()
    return enc


@torch.inference_mode()
def extract_embed(enc: Qwen3TTSSpeakerEncoder, wav_24k: np.ndarray, device: torch.device) -> torch.Tensor:
    mels = mel_spectrogram(
        torch.from_numpy(wav_24k).unsqueeze(0),
        n_fft=1024,
        num_mels=128,
        sampling_rate=24000,
        hop_size=256,
        win_size=1024,
        fmin=0,
        fmax=12000,
    ).transpose(1, 2).to(device=device, dtype=torch.float32)
    emb = enc(mels)[0].detach().cpu().float()
    return F.normalize(emb, dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", nargs="+", required=True, help="One or more eval directories with eval_summary.json")
    ap.add_argument("--base-dir", default=str(ROOT / "models/Qwen3-TTS-12Hz-0.6B-Base"))
    ap.add_argument("--centroids", default=str(ROOT / "models/datasets/anime8_curated/speaker_init_embeds.pt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    enc = load_speaker_encoder(Path(args.base_dir), device)
    raw_ref = torch.load(args.centroids, map_location="cpu", weights_only=False)
    speakers = sorted(raw_ref.keys())
    ref_embeds: Dict[str, torch.Tensor] = {
        spk: F.normalize(raw_ref[spk]["embed"].float(), dim=-1) for spk in speakers
    }

    for eval_dir_str in args.eval_dirs:
        eval_dir = Path(eval_dir_str)
        summary_p = eval_dir / "eval_summary.json"
        if not summary_p.is_file():
            print(f"[SKIP] Missing {summary_p}")
            continue
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
        sims: List[float] = []
        top1_hits = 0
        total = 0
        print(f"\n=== ECAPA Eval: {eval_dir.name} ===")
        for r in summary["results"]:
            wav_p = eval_dir / Path(r["wav"]).name
            if not wav_p.is_file():
                continue
            spk = r["speaker"]
            wav = load_wav_24k(wav_p)
            emb = extract_embed(enc, wav, device)
            scores = {s: float(torch.dot(emb, ref_embeds[s])) for s in speakers}
            pred = max(scores, key=scores.get)
            sim = scores[spk]
            hit = pred == spk
            sims.append(sim)
            top1_hits += int(hit)
            total += 1
            print(f"  [{spk:10s}] cos={sim:.4f} | top1={pred:10s} ({'OK' if hit else 'MISS'}) | best_cos={scores[pred]:.4f}")
        if total > 0:
            print(
                f"==> [{eval_dir.name}] ECAPA Mean Cos = {sum(sims)/total:.4f} | "
                f"Top-1 = {top1_hits}/{total} ({top1_hits/total*100:.1f}%)"
            )


if __name__ == "__main__":
    main()
