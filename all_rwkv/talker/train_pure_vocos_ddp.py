#!/usr/bin/env python3
"""4-GPU DDP Trainer for Phase-Coherent Pure RWKV-7 + ConvNeXt iSTFT 24kHz Vocoder (`Rwkv7VocosVocoder` V2).

Eliminates ALL vocoder phase-buzz (`93.75 Hz` hop=256 static-phase lock) and `2-12 kHz` random-phase hiss:
  1. Trains directly on **true uncompressed `24 kHz` studio PCM waveforms** (`anime8_curated/wavs/*.wav` +
     clean `LibriTTS-R` `24 kHz` WAVs, `SNR >= 34 dB`), plus FP32-decoded high-DNSMOS (`>= 3.48`) Mandarin
     Emilia clips — with `45%` CFM-exposure Mel perturbation so `PureVocos V2` actively denoises `MelFlow` Mels!
  2. Shift-equivariant Instantaneous-Frequency Integrator (`phase_mode="inst_freq"`) + explicit FP32 head.
  3. Complete Phase-Coherent Objective from Step 1:
     - 5-Scale Mel + Short-to-Long STFT Magnitude (`n_ffts = 128, 256, 512, 1024, 2048` covering `5.3 ms`
       glottal pulses and `11-12 kHz` Nyquist),
     - Multi-Resolution Power-Compressed Complex STFT `(Real, Imag)` Loss (`|S|^0.3 * e^{i phi}`),
     - Magnitude-Weighted Anti-Wrapping Instantaneous Frequency (`L_IAF`, `L_dphi`) & Group Delay (`L_GD`),
     - iSTFT Overlap-Add Complex Consistency (`|| STFT(iSTFT(comp)) - comp ||`).
  4. True 3-Channel Complex `MS-STFTD` (`weight 0.15`) + Expanded `MPD` (`periods 2,3,5,7,11,17,23`, `weight 1.0`)
     with Hinge GAN (`adv=1.0, fm=2.0` per-layer normalized), FP32 checkpoint export, and strict post-GAN
     `best.pt` selection gated by BOTH `val_mel_l1` and `val_93hz_mod_db`!
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import datetime
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import weight_norm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from all_rwkv.talker.pure_rwkv_vocoder import PeriodSubDiscriminator, _build_mel_fb
from all_rwkv.talker.pure_rwkv_vocos import PureVocosConfig, Rwkv7VocosVocoder
from all_rwkv.talker.train_pure_vocoder_ddp import OfflineCodecTeacher
from all_rwkv.talker.wkv7_cuda_talker import get_wkv7_cuda_ext


# ---------------------------------------------------------------------------
# 1. Phase-Aware 5-Scale Spectral + Anti-Wrapping IF/GD + Complex OLA Losses
# ---------------------------------------------------------------------------

def anti_wrap_l1(delta_rad: torch.Tensor) -> torch.Tensor:
    """Shift-invariant modulo-`2*pi` phase difference `|x - 2*pi * round(x / (2*pi))|` in FP32."""
    return torch.abs(delta_rad - (2.0 * math.pi) * torch.round(delta_rad / (2.0 * math.pi)))


def measure_93hz_hf_prominence_db(wav_24k: torch.Tensor) -> float:
    """Measures `93.75 Hz` (`hop=256` @ 24kHz) envelope modulation prominence above local floor in `>1.5 kHz`."""
    w = wav_24k.detach().float().view(-1)
    if w.numel() < 12000:
        return 0.0
    # High-pass via 1st difference (`> 1.5 kHz` emphasis) -> Hilbert/rectified envelope PSD
    hp = w[1:] - 0.95 * w[:-1]
    env = hp.abs()
    env = env - env.mean()
    n = int(env.numel())
    spec = torch.fft.rfft(env * torch.hann_window(n, device=env.device))
    psd = (spec.real.square() + spec.imag.square() + 1e-12)
    freqs = torch.fft.rfftfreq(n, d=1.0 / 24000.0).to(env.device)
    target_mask = (freqs >= 92.2) & (freqs <= 95.3)
    bg_mask = ((freqs >= 65.0) & (freqs < 88.0)) | ((freqs > 100.0) & (freqs <= 125.0))
    if not target_mask.any() or not bg_mask.any():
        return 0.0
    pk = psd[target_mask].max()
    bg = psd[bg_mask].median().clamp_min(1e-12)
    return float((10.0 * torch.log10((pk / bg).clamp_min(1e-6))).item())


class FiveScaleComplexMelLoss(nn.Module):
    """5-Scale (`128..2048`) Log-Mel + STFT Mag + Power-Compressed `(Real, Imag)` Complex STFT Loss."""

    def __init__(self, sample_rate: int = 24000) -> None:
        super().__init__()
        self.specs = (
            (128, 32, 128, 24),    # 5.3 ms sub-glottal-period envelope sharpness!
            (256, 64, 256, 40),    # 10.7 ms glottal pulse & hop=256 transition scale!
            (512, 128, 512, 64),
            (1024, 256, 1024, 100),
            (2048, 512, 2048, 128),
        )
        for idx, (n_fft, _, win, n_mels) in enumerate(self.specs):
            self.register_buffer(f"win_{idx}", torch.hann_window(win), persistent=False)
            self.register_buffer(f"mel_{idx}", _build_mel_fb(sample_rate, n_fft, n_mels), persistent=False)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(mel_loss, stft_mag_loss, complex_ri_loss)` strictly in FP32."""
        yh = y_hat.squeeze(1).float()
        yt = y.squeeze(1).float()
        mel_tot = torch.zeros((), device=yh.device, dtype=torch.float32)
        mag_tot = torch.zeros((), device=yh.device, dtype=torch.float32)
        cplx_tot = torch.zeros((), device=yh.device, dtype=torch.float32)

        for idx, (n_fft, hop, win_len, _) in enumerate(self.specs):
            w = getattr(self, f"win_{idx}")
            fb = getattr(self, f"mel_{idx}")
            pad = (n_fft - hop) // 2
            yh_p = F.pad(yh, (pad, pad), mode="reflect")
            yt_p = F.pad(yt, (pad, pad), mode="reflect")

            sh = torch.stft(yh_p, n_fft=n_fft, hop_length=hop, win_length=win_len, window=w, center=False, return_complex=True)
            st = torch.stft(yt_p, n_fft=n_fft, hop_length=hop, win_length=win_len, window=w, center=False, return_complex=True)

            mag_h = (sh.real.square() + sh.imag.square() + 1e-10).sqrt()
            mag_t = (st.real.square() + st.imag.square() + 1e-10).sqrt()

            sc = torch.linalg.norm(mag_t - mag_h, ord="fro", dim=(-2, -1)) / (
                torch.linalg.norm(mag_t, ord="fro", dim=(-2, -1)) + 1e-7
            )
            log_mag = F.l1_loss(torch.log(mag_h + 1e-5), torch.log(mag_t + 1e-5))
            mag_tot = mag_tot + sc.mean() + log_mag

            mel_h = torch.log(torch.matmul(fb, mag_h).clamp_min(1e-5))
            mel_t = torch.log(torch.matmul(fb, mag_t).clamp_min(1e-5))
            mel_tot = mel_tot + F.l1_loss(mel_h, mel_t)

            # Power-law compressed complex STFT `(S / |S|^0.7)` balances 4-12 kHz harmonics with low formants
            sh_c = sh * mag_h.clamp_min(1e-5).pow(-0.7)
            st_c = st * mag_t.clamp_min(1e-5).pow(-0.7)
            cplx_tot = cplx_tot + F.l1_loss(sh_c.real, st_c.real) + F.l1_loss(sh_c.imag, st_c.imag)

        n_s = float(len(self.specs))
        return mel_tot / n_s, mag_tot / n_s, cplx_tot / n_s


# ---------------------------------------------------------------------------
# 2. True 3-Channel Complex MS-STFTD (`0.15x`) + Expanded MPD (`1.0x`) Hinge-GAN
# ---------------------------------------------------------------------------

class ComplexSTFTSubDiscriminator(nn.Module):
    """True Phase-Sensitive 3-Channel (`[log_mag, mag^0.3*cos, mag^0.3*sin]`) 2D STFT Discriminator."""

    def __init__(self, n_fft: int, hop: int, win: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.register_buffer("window", torch.hann_window(win), persistent=False)
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(3, 32, kernel_size=(3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 64, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(64, 128, kernel_size=(3, 9), stride=(2, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(128, 128, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(128, 128, kernel_size=(3, 3), padding=(1, 1))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(128, 1, kernel_size=(3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap: List[torch.Tensor] = []
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.squeeze(1).float()
            pad = (self.n_fft - self.hop) // 2
            xf = F.pad(xf, (pad, pad), mode="reflect")
            sp = torch.stft(
                xf, n_fft=self.n_fft, hop_length=self.hop, win_length=self.win,
                window=self.window, center=False, return_complex=True,
            )
            mag = (sp.real.square() + sp.imag.square() + 1e-10).sqrt()
            log_m = torch.log(mag + 1e-5) * 0.2
            comp_c = sp * mag.clamp_min(1e-5).pow(-0.7)
            feat = torch.stack([log_m, comp_c.real, comp_c.imag], dim=1).transpose(2, 3)  # [B, 3, T, F]
        h = feat.to(self.conv_post.weight.dtype)
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.conv_post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class VocosV2MultiDiscriminator(nn.Module):
    """Expanded MPD (`periods 2,3,5,7,11,17,23`, weight `1.0`) + True Complex MRD (`128..2048`, weight `0.15`)."""

    def __init__(self, mrd_weight: float = 0.15) -> None:
        super().__init__()
        self.mpd = nn.ModuleList([PeriodSubDiscriminator(p) for p in (2, 3, 5, 7, 11, 17, 23)])
        self.mrd = nn.ModuleList([
            ComplexSTFTSubDiscriminator(2048, 512, 2048),
            ComplexSTFTSubDiscriminator(1024, 256, 1024),
            ComplexSTFTSubDiscriminator(512, 128, 512),
            ComplexSTFTSubDiscriminator(256, 64, 256),
            ComplexSTFTSubDiscriminator(128, 32, 128),
        ])
        self.sub_weights: List[float] = [1.0] * len(self.mpd) + [float(mrd_weight)] * len(self.mrd)

    def forward(
        self, y: torch.Tensor, y_hat: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[torch.Tensor]], List[List[torch.Tensor]], List[float]]:
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in [*self.mpd, *self.mrd]:
            yr, fr = d(y)
            yg, fg = d(y_hat)
            y_d_rs.append(yr)
            y_d_gs.append(yg)
            fmap_rs.append(fr)
            fmap_gs.append(fg)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs, self.sub_weights


def discriminator_hinge_loss(
    real_outs: List[torch.Tensor], fake_outs: List[torch.Tensor], weights: List[float]
) -> torch.Tensor:
    tot = torch.zeros((), device=real_outs[0].device, dtype=torch.float32)
    w_sum = max(1e-6, sum(weights))
    for dr, dg, w in zip(real_outs, fake_outs, weights):
        l_sub = torch.mean(F.relu(1.0 - dr.float())) + torch.mean(F.relu(1.0 + dg.float()))
        tot = tot + float(w) * l_sub
    return tot / w_sum


def generator_hinge_and_fm_loss(
    fake_outs: List[torch.Tensor],
    fmap_r: List[List[torch.Tensor]],
    fmap_g: List[List[torch.Tensor]],
    weights: List[float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = fake_outs[0].device
    adv_tot = torch.zeros((), device=dev, dtype=torch.float32)
    fm_tot = torch.zeros((), device=dev, dtype=torch.float32)
    w_sum = max(1e-6, sum(weights))
    for dg, fr_l, fg_l, w in zip(fake_outs, fmap_r, fmap_g, weights):
        adv_tot = adv_tot + float(w) * torch.mean(F.relu(1.0 - dg.float()))
        sub_fm = torch.zeros((), device=dev, dtype=torch.float32)
        for rl, gl in zip(fr_l, fg_l):
            sub_fm = sub_fm + F.l1_loss(gl.float(), rl.detach().float())
        fm_tot = fm_tot + float(w) * (sub_fm / max(1, len(fr_l)))
    return adv_tot / w_sum, (fm_tot / w_sum) * 2.0


# ---------------------------------------------------------------------------
# 3. Hybrid Raw-24kHz Studio PCM + High-SNR LibriTTS-R + FP32 Emilia Pool
# ---------------------------------------------------------------------------

def _norm_pcm_24k(wav_np: np.ndarray, target_rms: float = 0.10) -> Optional[torch.Tensor]:
    w = np.asarray(wav_np, dtype=np.float32).reshape(-1)
    if len(w) < 8000:
        return None
    # Active-frame RMS normalization so studio & audiobook domains match loudness (-20 dBFS)
    n_f = len(w) // 480
    if n_f < 4:
        return None
    f_rms = np.sqrt(np.mean(w[: n_f * 480].reshape(n_f, 480) ** 2, axis=1) + 1e-12)
    active = f_rms[f_rms > 0.008]
    if len(active) < 3:
        return None
    act_rms = float(np.sqrt(np.mean(active ** 2)))
    w = w * (target_rms / max(1e-4, act_rms))
    pk = float(np.max(np.abs(w)))
    if pk > 0.95:
        w = w * (0.95 / pk)
    return torch.from_numpy((w * 32767.0).clip(-32767, 32767).astype(np.int16))


class HybridRaw24kAndCodesPool:
    """In-memory Raw 24 kHz Studio (`anime8_curated`) + Raw 24 kHz `LibriTTS-R` + FP32 Emilia Codes Pool."""

    def __init__(self, crop_samples: int = 30720, crop_code_frames: int = 16) -> None:
        self.crop_samples = crop_samples
        self.crop_code_frames = crop_code_frames
        self.raw_studio: List[torch.Tensor] = []  # int16 24 kHz waveforms
        self.raw_en: List[torch.Tensor] = []      # int16 24 kHz clean LibriTTS-R waveforms
        self.emilia_codes: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.val_raw_named: List[Tuple[str, torch.Tensor]] = []

    def add_raw_anime8_dir(self, anime_dir: Path) -> int:
        wavs_root = anime_dir / "wavs"
        if not wavs_root.is_dir():
            return 0
        seen_spks = set()
        for spk_dir in sorted(wavs_root.iterdir()):
            if not spk_dir.is_dir():
                continue
            spk = spk_dir.name.lower()
            for wp in sorted(spk_dir.glob("*.wav")):
                w, sr = sf.read(str(wp), dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                if sr != 24000 or len(w) < 12000:
                    continue
                t16 = _norm_pcm_24k(w, target_rms=0.10)
                if t16 is None:
                    continue
                if spk not in seen_spks and len(t16) >= 48000:
                    self.val_raw_named.append((f"{spk}_raw24k", t16[: min(len(t16), 96000)].clone()))
                    seen_spks.add(spk)
                else:
                    self.raw_studio.append(t16)
        return len(self.raw_studio)

    def add_raw_libritts_parquets(self, parquet_dir: Path, max_clips: int = 5500) -> int:
        if not parquet_dir.is_dir():
            return 0
        try:
            import pyarrow.parquet as pq  # type: ignore
        except Exception:
            return 0
        pfiles = sorted(parquet_dir.glob("*.parquet"))
        for pf in pfiles:
            if len(self.raw_en) >= max_clips:
                break
            tbl = pq.read_table(str(pf), columns=["audio"])
            col = tbl.column("audio").to_pylist()
            for entry in col:
                if len(self.raw_en) >= max_clips:
                    break
                b = entry.get("bytes") if isinstance(entry, dict) else None
                if not b:
                    continue
                try:
                    w, sr = sf.read(io.BytesIO(b), dtype="float32")
                except Exception:
                    continue
                if w.ndim > 1:
                    w = w.mean(axis=1)
                if sr != 24000 or len(w) < 24000 or len(w) > 24000 * 12:
                    continue
                # Strict SNR >= 34 dB studio-clean filter (`p95 / p10 >= 50x`)
                n_f = len(w) // 480
                f_rms = np.sqrt(np.mean(w[: n_f * 480].reshape(n_f, 480) ** 2, axis=1) + 1e-12)
                p95 = float(np.percentile(f_rms, 95))
                p10 = float(np.percentile(f_rms, 10))
                if p95 < 0.03 or (p95 / max(1e-6, p10)) < 50.0:
                    continue
                t16 = _norm_pcm_24k(w, target_rms=0.10)
                if t16 is None:
                    continue
                if len(self.val_raw_named) < 12 and len(t16) >= 48000:
                    self.val_raw_named.append((f"libritts_en_{len(self.val_raw_named)}", t16[:84000].clone()))
                else:
                    self.raw_en.append(t16)
        return len(self.raw_en)

    def add_emilia_codes(self, emilia_dir: Path, min_dnsmos: float = 3.48) -> int:
        if not emilia_dir.is_dir():
            return 0
        tot = 0
        for sp in sorted(emilia_dir.glob("*.pt")):
            d = torch.load(str(sp), map_location="cpu", weights_only=False)
            cf = d["codes_flat"].to(torch.int16).contiguous()
            offs = d["code_offsets"].to(torch.int64).contiguous()
            mos = d.get("dnsmos")
            kept_chunks: List[torch.Tensor] = []
            new_offs = [0]
            n = int(offs.numel() - 1)
            for i in range(n):
                if mos is not None and float(mos[i].item()) < min_dnsmos:
                    continue
                c0, c1 = int(offs[i]), int(offs[i + 1])
                if (c1 - c0) < self.crop_code_frames:
                    continue
                piece = cf[c0:c1]
                kept_chunks.append(piece)
                new_offs.append(new_offs[-1] + int(piece.shape[0]))
            if kept_chunks:
                self.emilia_codes.append((torch.cat(kept_chunks, dim=0).contiguous(), torch.tensor(new_offs, dtype=torch.int64)))
                tot += len(kept_chunks)
        return tot

    def sample_waveforms(
        self,
        batch_size: int,
        rng: random.Random,
        device: torch.device,
        teacher: Optional[OfflineCodecTeacher],
    ) -> torch.Tensor:
        """Returns `[B, 1, crop_samples]` FP32 target waveforms (`75%` true raw 24kHz PCM + `25%` FP32 high-MOS Emilia)."""
        n_em = (batch_size // 4) if (self.emilia_codes and teacher is not None) else 0
        n_raw = batch_size - n_em
        raw_crops: List[torch.Tensor] = []

        for _ in range(n_raw):
            use_stu = (rng.random() < 0.62 and len(self.raw_studio) > 0) or (len(self.raw_en) == 0)
            pool_src = self.raw_studio if use_stu else self.raw_en
            clip = rng.choice(pool_src)
            L = int(clip.numel())
            if L >= self.crop_samples:
                st = rng.randint(0, L - self.crop_samples) if L > self.crop_samples else 0
                seg = clip[st : st + self.crop_samples].float() / 32768.0
            else:
                reps = (self.crop_samples + L - 1) // L
                seg = (clip.repeat(reps)[: self.crop_samples].float()) / 32768.0
            raw_crops.append(seg)

        out_parts: List[torch.Tensor] = []
        if raw_crops:
            out_parts.append(torch.stack(raw_crops, dim=0).unsqueeze(1).to(device=device, non_blocking=True))

        if n_em > 0 and teacher is not None:
            code_crops: List[torch.Tensor] = []
            cf_need = self.crop_code_frames
            while len(code_crops) < n_em:
                cf, offs = rng.choice(self.emilia_codes)
                idx = rng.randrange(int(offs.numel() - 1))
                c0, c1 = int(offs[idx]), int(offs[idx + 1])
                L_c = c1 - c0
                if L_c >= cf_need:
                    st = c0 + (rng.randint(0, L_c - cf_need) if L_c > cf_need else 0)
                    code_crops.append(cf[st : st + cf_need].long())
            c_b = torch.stack(code_crops, dim=0).to(device=device, non_blocking=True)
            y_em, _, _ = teacher.decode_targets(c_b)
            out_parts.append(y_em[:, :, : self.crop_samples].float())

        return torch.cat(out_parts, dim=0)


def perturb_mel_cfm_exposure(mel: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Perturbs `mel_in [B, 100, T]` on 45% of steps so `PureVocos V2` learns to denoise CFM residuals!"""
    if rng.random() >= 0.45:
        return mel
    out = mel
    if rng.random() < 0.75:
        alpha = rng.uniform(0.04, 0.14)
        p = F.pad(out, (1, 1), mode="replicate")
        out = (1.0 - 2.0 * alpha) * out + alpha * (p[:, :, :-2] + p[:, :, 2:])
    sigma = rng.uniform(0.01, 0.045)
    out = out + torch.randn_like(out) * sigma
    return out


def cosine_lr(step: int, total_steps: int, warmup: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = min(1.0, float(step - warmup) / float(max(1, total_steps - warmup)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anime-raw-dir", type=Path, required=True, help="Path to anime8_curated with raw 24kHz wavs/")
    ap.add_argument("--libritts-parquet-dir", type=Path, required=True, help="Path to libritts_r/clean parquets")
    ap.add_argument("--emilia-dir", type=Path, default=Path(""))
    ap.add_argument("--speech-tokenizer-dir", type=Path, default=Path(""))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--warmstart-v1", type=Path, default=None, help="Optional V1 checkpoint to warm-start backbone + log_mag")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--crop-frames", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--gan-start-step", type=int, default=800)
    ap.add_argument("--lr-g", type=float, default=2.0e-4)
    ap.add_argument("--lr-d", type=float, default=1.5e-4)
    ap.add_argument("--adv-weight", type=float, default=1.0)
    ap.add_argument("--fm-weight", type=float, default=1.0)
    ap.add_argument("--mrd-weight", type=float, default=0.15)
    ap.add_argument("--grad-clip", type=float, default=1.5)
    ap.add_argument("--warmup-steps", type=int, default=250)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
        rank = dist.get_rank()
        world = dist.get_world_size()
    else:
        rank, local_rank, world = 0, 0, 1
    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed + rank)

    if local_rank == 0:
        get_wkv7_cuda_ext()
    if ddp:
        dist.barrier()
    if local_rank != 0:
        get_wkv7_cuda_ext()
    if ddp:
        dist.barrier()

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "val_wavs").mkdir(parents=True, exist_ok=True)

    crop_samples = args.crop_frames * 1920
    pool = HybridRaw24kAndCodesPool(crop_samples=crop_samples, crop_code_frames=args.crop_frames)
    n_stu = pool.add_raw_anime8_dir(args.anime_raw_dir)
    n_en = pool.add_raw_libritts_parquets(args.libritts_parquet_dir, max_clips=5500)
    n_em = pool.add_emilia_codes(args.emilia_dir, min_dnsmos=3.48) if str(args.emilia_dir) else 0
    if rank == 0:
        print(
            f"[PureVocosV2 DDP] world={world} | raw24k_studio={n_stu}, raw24k_libritts={n_en}, fp32_emilia={n_em}, val={len(pool.val_raw_named)}",
            flush=True,
        )

    teacher: Optional[OfflineCodecTeacher] = None
    if n_em > 0 and args.speech_tokenizer_dir.is_dir():
        teacher = OfflineCodecTeacher(args.speech_tokenizer_dir, device=device)

    cfg = PureVocosConfig(phase_mode="inst_freq")
    voc = Rwkv7VocosVocoder(cfg).to(device=device)
    disc = VocosV2MultiDiscriminator(mrd_weight=args.mrd_weight).to(device=device)
    spec_loss_fn = FiveScaleComplexMelLoss(sample_rate=24000).to(device=device)

    start_step = 0
    best_score = 1e9
    if args.resume and args.resume.is_file():
        ck = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        voc.load_state_dict(ck["model"], strict=True)
        if "disc" in ck:
            disc.load_state_dict(ck["disc"], strict=False)
        start_step = int(ck.get("step", 0))
        best_score = float(ck.get("best_score", 1e9))
    elif args.warmstart_v1 and args.warmstart_v1.is_file():
        ck1 = torch.load(str(args.warmstart_v1), map_location="cpu", weights_only=False)
        sd1 = ck1["model"] if "model" in ck1 else ck1
        cur_sd = voc.state_dict()
        n_bins = cfg.n_fft // 2 + 1
        copied = 0
        for k, v in sd1.items():
            if k not in cur_sd:
                continue
            if cur_sd[k].shape == v.shape:
                cur_sd[k].copy_(v.float())
                copied += 1
            elif k == "istft_head.weight" and v.shape[0] == n_bins * 2 and cur_sd[k].shape[0] == n_bins * 3:
                cur_sd[k][:n_bins].copy_(v[:n_bins].float())
                copied += 1
            elif k == "istft_head.bias" and v.shape[0] == n_bins * 2 and cur_sd[k].shape[0] == n_bins * 3:
                cur_sd[k][:n_bins].copy_(v[:n_bins].float())
                copied += 1
        voc.load_state_dict(cur_sd, strict=True)
        if rank == 0:
            print(f"[PureVocosV2] Warm-started {copied} backbone + log_mag tensors from {args.warmstart_v1}!", flush=True)

    if rank == 0:
        n_p = sum(p.numel() for p in voc.parameters()) / 1e6
        print(f"[PureVocosV2] Student params = {n_p:.2f}M (`phase_mode=inst_freq`, FP32 head, 0 Attention!)", flush=True)

    # Exclude weight_norm `weight_g` and biases from AdamW weight decay on discriminator
    d_decay, d_nodecay = [], []
    for pn, p in disc.named_parameters():
        if pn.endswith("bias") or "weight_g" in pn:
            d_nodecay.append(p)
        else:
            d_decay.append(p)

    opt_g = torch.optim.AdamW(voc.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-2)
    opt_d = torch.optim.AdamW(
        [{"params": d_decay, "weight_decay": 1e-2}, {"params": d_nodecay, "weight_decay": 0.0}],
        lr=args.lr_d,
        betas=(0.8, 0.99),
    )

    voc_ddp = DDP(voc, device_ids=[local_rank], broadcast_buffers=False) if ddp else voc
    disc_ddp = DDP(disc, device_ids=[local_rank], broadcast_buffers=False) if ddp else disc
    raw_voc: Rwkv7VocosVocoder = voc_ddp.module if ddp else voc_ddp  # type: ignore[assignment]
    raw_disc: VocosV2MultiDiscriminator = disc_ddp.module if ddp else disc_ddp  # type: ignore[assignment]

    rng = random.Random(args.seed + rank * 10007 + start_step)
    t0 = time.time()
    hann_1024 = raw_voc.istft_window.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def evaluate(cur_step: int) -> Tuple[float, float, float]:
        raw_voc.eval()
        mels, cplxs, mod93s = [], [], []
        for idx, (tag, pcm_i16) in enumerate(pool.val_raw_named):
            y_gt = (pcm_i16.float().to(device=device) / 32768.0).view(1, 1, -1)
            mel_in, _ = raw_voc.mel_frontend.extract_mel_and_logmag(y_gt)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_hat = raw_voc(mel_in, target_wav_len=y_gt.shape[-1], return_spec=False)
            ml, _, cl = spec_loss_fn(y_hat.float(), y_gt.float())
            m93 = measure_93hz_hf_prominence_db(y_hat[0, 0])
            mels.append(float(ml.item()))
            cplxs.append(float(cl.item()))
            mod93s.append(m93)
            if rank == 0 and idx < 8:
                w_out = y_hat[0, 0].float()
                pk = w_out.abs().max()
                if pk > 0.98:
                    w_out = w_out * (0.98 / pk)
                sf.write(
                    str(args.out_dir / "val_wavs" / f"step{cur_step:06d}_{tag}.wav"),
                    w_out.cpu().numpy(),
                    24000,
                )
        raw_voc.train()
        return (
            sum(mels) / max(1, len(mels)),
            sum(cplxs) / max(1, len(cplxs)),
            sum(mod93s) / max(1, len(mod93s)),
        )

    for step in range(start_step + 1, args.max_steps + 1):
        mult = cosine_lr(step - 1, args.max_steps, args.warmup_steps)
        for pg in opt_g.param_groups:
            pg["lr"] = args.lr_g * mult
        for pg in opt_d.param_groups:
            pg["lr"] = args.lr_d * mult

        if step == args.gan_start_step:
            best_score = 1e9  # Never let pre-GAN checkpoints win `best.pt`!

        y_gt = pool.sample_waveforms(args.batch_size, rng, device, teacher)  # [B, 1, 30720] FP32
        with torch.no_grad():
            mel_clean, log_mag_gt = raw_voc.mel_frontend.extract_mel_and_logmag(y_gt)
            mel_in = perturb_mel_cfm_exposure(mel_clean, rng)
            stft_gt = torch.stft(
                y_gt.squeeze(1).float(),
                n_fft=1024, hop_length=256, win_length=1024,
                window=hann_1024, center=True, pad_mode="reflect", return_complex=True,
            )
            phi_gt = torch.angle(stft_gt)
            mag_gt = stft_gt.abs()
            w_phase = (mag_gt / (mag_gt.mean(dim=(1, 2), keepdim=True) + 1e-5)).clamp(0.05, 3.0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_hat, log_mag_hat, phi_hat, dphi_hat, comp_hat = voc_ddp(
                mel_in, target_wav_len=y_gt.shape[-1], return_details=True
            )

        use_gan = step >= args.gan_start_step
        loss_d_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                real_s, fake_s, _, _, sub_w = disc_ddp(y_gt, y_hat.detach())
                loss_d = discriminator_hinge_loss(real_s, fake_s, sub_w)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), args.grad_clip)
            opt_d.step()
            loss_d_val = float(loss_d.item())

        opt_g.zero_grad(set_to_none=True)
        loss_mel, loss_stft, loss_cplx = spec_loss_fn(y_hat.float(), y_gt.float())
        loss_mag = F.l1_loss(log_mag_hat.float(), log_mag_gt.float())

        # Anti-Wrapping Instantaneous Angular Frequency (`IAF`) + Direct `dphi` + Group Delay (`GD`)
        gt_dt = phi_gt[:, :, 1:] - phi_gt[:, :, :-1]
        hat_dt = phi_hat[:, :, 1:] - phi_hat[:, :, :-1]
        loss_iaf = (w_phase[:, :, 1:] * anti_wrap_l1(hat_dt - gt_dt)).mean()
        loss_dphi = (w_phase[:, :, 1:] * anti_wrap_l1(dphi_hat[:, :, 1:] - gt_dt)).mean()

        gt_df = phi_gt[:, 1:, :] - phi_gt[:, :-1, :]
        hat_df = phi_hat[:, 1:, :] - phi_hat[:, :-1, :]
        loss_gd = (w_phase[:, 1:, :] * anti_wrap_l1(hat_df - gt_df)).mean()
        loss_phase = loss_iaf + 0.5 * loss_dphi + 0.8 * loss_gd

        # Overlap-Add Realizability Consistency (`stft(y_hat)` vs `comp_hat`)
        stft_after = torch.stft(
            y_hat.squeeze(1).float(),
            n_fft=1024, hop_length=256, win_length=1024,
            window=hann_1024, center=True, pad_mode="reflect", return_complex=True,
        )
        c_aft = stft_after * stft_after.abs().clamp_min(1e-5).pow(-0.7)
        c_pre = comp_hat * comp_hat.abs().clamp_min(1e-5).pow(-0.7)
        loss_ola = F.l1_loss(c_aft.real, c_pre.real) + F.l1_loss(c_aft.imag, c_pre.imag)

        loss_g = (
            45.0 * loss_mel
            + 2.5 * loss_stft
            + 4.0 * loss_cplx
            + 2.5 * loss_phase
            + 2.0 * loss_ola
            + 1.0 * loss_mag
        )

        loss_adv_val, loss_fm_val = 0.0, 0.0
        if use_gan:
            raw_disc.requires_grad_(False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, fake_s_g, real_f_g, fake_f_g, sub_w_g = raw_disc(y_gt, y_hat)
                loss_adv, loss_fm = generator_hinge_and_fm_loss(fake_s_g, real_f_g, fake_f_g, sub_w_g)
            raw_disc.requires_grad_(True)
            loss_g = loss_g + args.adv_weight * loss_adv + args.fm_weight * loss_fm
            loss_adv_val = float(loss_adv.item())
            loss_fm_val = float(loss_fm.item())

        if not torch.isfinite(loss_g):
            opt_g.zero_grad(set_to_none=True)
            continue
        loss_g.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(voc.parameters(), args.grad_clip).item())
        opt_g.step()

        if rank == 0 and (step % args.log_every == 0 or step == 1):
            el = time.time() - t0
            it_s = (step - start_step) / max(1e-3, el)
            eta_m = (args.max_steps - step) / max(1e-3, it_s) / 60.0
            print(
                f"[PureVocosV2 {step:5d}/{args.max_steps}] "
                f"mel={loss_mel.item():.4f} cplx={loss_cplx.item():.4f} ph={loss_phase.item():.3f} ola={loss_ola.item():.3f} "
                f"d={loss_d_val:.3f} adv={loss_adv_val:.3f} fm={loss_fm_val:.3f} gnorm={gnorm:.2f} | {it_s:.2f} it/s ETA {eta_m:.1f}m",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.max_steps:
            val_mel, val_cplx, val_93db = evaluate(step)
            if rank == 0:
                # Composite quality score penalizing both Mel L1 and any 93.75 Hz modulation prominence > 6 dB
                score = val_mel + 0.20 * val_cplx + 0.015 * max(0.0, val_93db - 6.0)
                can_save_best = step >= (args.gan_start_step + min(args.val_every, 500))
                is_best = can_save_best and (score < best_score)
                if is_best:
                    best_score = score
                print(
                    f"  --> [VAL step {step}] mel={val_mel:.4f} cplx={val_cplx:.4f} mod93Hz={val_93db:.2f}dB "
                    f"score={score:.4f} (best={best_score:.4f}) {'*BEST*' if is_best else ''}",
                    flush=True,
                )
                # Export full FP32 weights (`0` BF16 phase head quantization!)
                pure_payload = {
                    "arch": "rwkv7_pure_vocos_24k_v2",
                    "step": step,
                    "val_mel_l1": val_mel,
                    "val_complex_l1": val_cplx,
                    "val_93hz_db": val_93db,
                    "best_score": best_score,
                    "cfg": asdict(cfg),
                    "model": {k: v.detach().cpu().float() for k, v in raw_voc.state_dict().items()},
                }
                torch.save(pure_payload, str(args.out_dir / "last_pure_vocos_24k.pt"))
                torch.save(
                    {**pure_payload, "disc": {k: v.detach().cpu() for k, v in raw_disc.state_dict().items()}},
                    str(args.out_dir / "train_state.pt"),
                )
                if is_best:
                    torch.save(pure_payload, str(args.out_dir / "best.pt"))
            if ddp:
                dist.barrier()

    if ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
