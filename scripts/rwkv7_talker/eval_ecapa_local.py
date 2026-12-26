#!/usr/bin/env python3
"""Local ECAPA speaker similarity, centered cosine & Top-1 margin evaluator.

Uses the exact Qwen3-TTS-12Hz-0.6B-Base ECAPA-TDNN speaker_encoder (1024-d)
against the Anime8 studio speaker centroids in speaker_init_embeds.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from scipy.signal import resample_poly

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None

from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSSpeakerEncoderConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSSpeakerEncoder, mel_spectrogram

ROOT = Path(__file__).resolve().parents[2]


def _read_wav_fallback(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        ch, sr, nf, sw = wf.getnchannels(), wf.getframerate(), wf.getnframes(), wf.getsampwidth()
        buf = wf.readframes(nf)
        if sw == 2:
            raw = np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            raw = np.frombuffer(buf, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sw == 3:
            b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 3)
            signed = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
            raw = signed.astype(np.float32) / 8388608.0
        elif sw == 1:
            raw = (np.frombuffer(buf, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        if ch > 1:
            raw = raw.reshape(-1, ch).mean(axis=1).astype(np.float32)
    return raw, sr


def load_wav_24k(path: Path) -> np.ndarray:
    if sf is not None:
        try:
            raw, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if raw.ndim > 1:
                raw = raw.mean(axis=1)
            raw = np.asarray(raw, dtype=np.float32)
        except Exception:
            raw, sr = _read_wav_fallback(path)
    else:
        raw, sr = _read_wav_fallback(path)

    if raw.size > 0 and int(sr) != 24000:
        g = math.gcd(24000, int(sr))
        raw = resample_poly(raw, 24000 // g, int(sr) // g).astype(np.float32)
    return raw


def load_speaker_encoder(base_dir: Path, ecapa_model_pt: str, device: torch.device) -> Qwen3TTSSpeakerEncoder:
    if ecapa_model_pt and Path(ecapa_model_pt).is_file():
        ck = torch.load(ecapa_model_pt, map_location="cpu", weights_only=False)
        spk_cfg = Qwen3TTSSpeakerEncoderConfig(**ck["config"])
        enc = Qwen3TTSSpeakerEncoder(spk_cfg)
        enc.load_state_dict(ck["state_dict"], strict=True)
        return enc.to(device).float().eval()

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
    ap.add_argument("--ecapa-model-pt", default=str(ROOT / "models/ecapa_speaker_encoder.pt"))
    ap.add_argument("--centroids", default=str(ROOT / "models/datasets/anime8_curated/speaker_init_embeds.pt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    enc = load_speaker_encoder(Path(args.base_dir), args.ecapa_model_pt, device)
    raw_ref = torch.load(args.centroids, map_location="cpu", weights_only=False)
    speakers = sorted(raw_ref.keys())
    ref_embeds: Dict[str, torch.Tensor] = {
        spk: F.normalize(raw_ref[spk]["embed"].float(), dim=-1) for spk in speakers
    }
    # Global speaker mean vector for centered cosine similarity (removes common-mode ECAPA cone anisotropy)
    global_mean = torch.stack([ref_embeds[s] for s in speakers], dim=0).mean(dim=0)
    centered_refs: Dict[str, torch.Tensor] = {
        spk: F.normalize(ref_embeds[spk] - global_mean, dim=-1) for spk in speakers
    }

    for eval_dir_str in args.eval_dirs:
        eval_dir = Path(eval_dir_str)
        summary_p = eval_dir / "eval_summary.json"
        if not summary_p.is_file():
            print(f"[SKIP] Missing {summary_p}")
            continue
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
        sims: List[float] = []
        centered_sims: List[float] = []
        margins: List[float] = []
        top1_hits = 0
        total = 0
        print(f"\n=== ECAPA Eval: {eval_dir.name} ===")
        for r in summary["results"]:
            spk = r["speaker"]
            wav_str = str(r.get("wav", "")).strip()
            wav_p = (eval_dir / Path(wav_str).name) if wav_str else None
            is_empty = (r.get("frames", 1) == 0) or (not wav_str) or (wav_p is None) or (not wav_p.is_file())
            if is_empty:
                sims.append(0.0)
                centered_sims.append(0.0)
                margins.append(0.0)
                total += 1
                print(
                    f"  [{spk:10s}] cos=0.0000 | centered=+0.0000 | margin=+0.0000 | top1={'<EMPTY>':10s} (MISS)"
                )
                continue

            wav = load_wav_24k(wav_p)
            if wav.size == 0:
                sims.append(0.0)
                centered_sims.append(0.0)
                margins.append(0.0)
                total += 1
                print(
                    f"  [{spk:10s}] cos=0.0000 | centered=+0.0000 | margin=+0.0000 | top1={'<EMPTY>':10s} (MISS)"
                )
                continue

            emb = extract_embed(enc, wav, device)
            c_emb = F.normalize(emb - global_mean, dim=-1)
            scores = {s: float(torch.dot(emb, ref_embeds[s])) for s in speakers}
            c_scores = {s: float(torch.dot(c_emb, centered_refs[s])) for s in speakers}
            pred = max(scores, key=scores.get)
            sim = scores.get(spk, 0.0)
            c_sim = c_scores.get(spk, 0.0)
            best_other = max((scores[s] for s in speakers if s != spk), default=0.0)
            margin = sim - best_other
            hit = pred == spk
            sims.append(sim)
            centered_sims.append(c_sim)
            margins.append(margin)
            top1_hits += int(hit)
            total += 1
            print(
                f"  [{spk:10s}] cos={sim:.4f} | centered={c_sim:+.4f} | margin={margin:+.4f} | "
                f"top1={pred:10s} ({'OK' if hit else 'MISS'}) | best_cos={scores[pred]:.4f}"
            )
        if total > 0:
            print(
                f"==> [{eval_dir.name}] ECAPA Mean Cos = {sum(sims)/total:.4f} | "
                f"Centered Cos = {sum(centered_sims)/total:+.4f} | "
                f"Mean Top-1 Margin = {sum(margins)/total:+.4f} | "
                f"Top-1 = {top1_hits}/{total} ({top1_hits/total*100:.1f}%)"
            )


if __name__ == "__main__":
    main()
