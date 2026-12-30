"""100% Pure RWKV-7 + Glottal-Phase-Locked (`HiFT-NSF`) Spectral iSTFT Vocoder (`Rwkv7VocosVocoder`, 24 kHz).

Zero Self-Attention, Zero Cross-Attention, Zero ConvTranspose1d Checkerboard Upsampling,
Zero Borrowed External Weights, Zero `qwen_tts`/`transformers` Imports:
  1. `MelFrontend24k` & `extract_f0_uv_energy_24k`: Exact `24,000 Hz` `100-bin` Slaney Log-Mel + FFT-NCCF
     `F0 / Voiced-Unvoiced / Log-Energy` extractor (`n_fft=1024, hop=256, win=1024`, `93.75 Hz` frame rate).
  2. `PureHnNsfSource24k` (`phase_mode="hift_nsf"` V3): Predicts continuous F0 + voicing from Mel via a
     2-layer Bidirectional `RWKV-7` pitch head, upsamples F0 to `24,000 Hz`, integrates **ONE single scalar
     fundamental phase** `Phi_0[n]` in FP64 (`0.000 rad` cross-harmonic phase dispersion forever, `0` 93.75 Hz
     hop-buzz!), and feeds the phase-locked glottal harmonic pulse spectrum into the `8L PureBiRWKV7 + ConvNeXt`
     complex vocal-tract transfer filter!
  3. Retains 100% backward compatibility with legacy `"inst_freq"` (V2) and `"direct"` (V1) checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from all_rwkv.talker.pure_rwkv_talker import PureRWKV7ChannelMix, PureRWKV7TimeMix
from all_rwkv.talker.pure_rwkv_vocoder import _build_mel_fb

MEL_MEAN: float = -5.5
MEL_STD: float = 3.5
F0_LOG_MEAN: float = 5.35   # ~210 Hz center in log-Hz
F0_LOG_STD: float = 0.45


def flip_valid_lengths(x: torch.Tensor, lengths: Optional[torch.Tensor]) -> torch.Tensor:
    """Reverses `0 .. lengths[b]-1` per batch item without leaking right-padding into backward RWKV state."""
    if lengths is None:
        return torch.flip(x, dims=[1])
    B, T, C = x.shape
    ar = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
    rev_idx = (lengths.unsqueeze(1) - 1 - ar).clamp(min=0, max=max(0, T - 1))
    valid = (ar < lengths.unsqueeze(1)).unsqueeze(-1)
    gathered = torch.gather(x, dim=1, index=rev_idx.unsqueeze(-1).expand(B, T, C))
    return torch.where(valid, gathered, torch.zeros_like(gathered))


@torch.no_grad()
def extract_f0_uv_energy_24k(
    wav_24k: torch.Tensor,
    sample_rate: int = 24000,
    n_fft: int = 1024,
    hop_length: int = 256,
    f0_min: float = 65.0,
    f0_max: float = 650.0,
    voicing_thresh: float = 0.34,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast GPU FFT-Autocorrelation (`NCCF`) F0 + UV + Log-Energy extractor aligned 1:1 with `MelFrontend24k`.

    `wav_24k`: `[B, N]` or `[B, 1, N]` -> `(f0_hz [B, T], uv_mask [B, T], log_energy [B, T])` in FP32.
    """
    y = wav_24k.squeeze(1).float() if wav_24k.ndim == 3 else wav_24k.float()
    if y.ndim == 1:
        y = y.unsqueeze(0)
    pad = n_fft // 2
    y_pad = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    frames = y_pad.unfold(dimension=-1, size=n_fft, step=hop_length)  # [B, T, 1024]
    B, T, W = frames.shape

    rms = frames.square().mean(dim=-1).clamp_min(1e-10).sqrt()
    log_energy = torch.log(rms).clamp(min=-11.5, max=1.0)

    # Zero-mean Hann-tapered frame autocorrelation via 2048-pt FFT (`0` circular wrap!)
    f_zm = frames - frames.mean(dim=-1, keepdim=True)
    win = torch.hann_window(W, device=y.device, dtype=torch.float32).view(1, 1, W)
    fw = f_zm * win
    sp = torch.fft.rfft(fw, n=W * 2, dim=-1)
    acf = torch.fft.irfft(sp.real.square() + sp.imag.square(), n=W * 2, dim=-1)[..., :W]
    r0 = acf[..., 0:1].clamp_min(1e-8)

    # Window autocorrelation bias correction so longer lags (low male F0 ~85-120 Hz) aren't penalized
    w_sp = torch.fft.rfft(win.view(W), n=W * 2)
    w_acf = (torch.fft.irfft(w_sp.real.square() + w_sp.imag.square(), n=W * 2)[:W] / float(W * 0.375)).clamp_min(0.18)
    nccf = (acf / r0) / (w_acf.view(1, 1, W) / w_acf[0])

    lag_min = max(8, int(sample_rate / f0_max))     # 36 (~666 Hz)
    lag_max = min(W - 4, int(sample_rate / f0_min)) # 369 (~65 Hz)
    search = nccf[..., lag_min : lag_max + 1]       # [B, T, L_lags]
    pk_val, pk_rel = search.max(dim=-1)             # [B, T]
    pk_lag = pk_rel + lag_min

    # Subharmonic / octave-doubling guard: require >= 0.93 * global_max so F1=2*F0 open vowels never lock onto 2*F0!
    s_prev = nccf[..., lag_min - 1 : lag_max]
    s_next = nccf[..., lag_min + 1 : lag_max + 2]
    is_local_max = (search >= s_prev) & (search >= s_next) & (search >= (pk_val.unsqueeze(-1) * 0.93)) & (search >= voicing_thresh)
    any_loc = is_local_max.any(dim=-1)
    first_rel = torch.argmax(is_local_max.to(torch.int32), dim=-1)
    best_rel = torch.where(any_loc, first_rel, pk_rel)
    best_lag = best_rel + lag_min
    best_val = torch.gather(nccf, -1, best_lag.unsqueeze(-1)).squeeze(-1)

    # Parabolic sub-sample lag refinement
    l_m1 = torch.gather(nccf, -1, (best_lag - 1).clamp(min=1).unsqueeze(-1)).squeeze(-1)
    l_0 = best_val
    l_p1 = torch.gather(nccf, -1, (best_lag + 1).clamp(max=W - 1).unsqueeze(-1)).squeeze(-1)
    denom = (l_m1 - 2.0 * l_0 + l_p1)
    delta = torch.where(denom.abs() > 1e-6, 0.5 * (l_m1 - l_p1) / denom, torch.zeros_like(denom)).clamp(-0.5, 0.5)
    refined_lag = best_lag.float() + delta

    uv = ((best_val >= voicing_thresh) & (rms >= 0.0045)).float()
    f0_raw = torch.where(uv > 0.5, float(sample_rate) / refined_lag.clamp_min(1.0), torch.zeros_like(refined_lag))

    # 3-frame median filter on voiced F0 to remove isolated 1-frame pitch glitches
    if T >= 3:
        f_pad = F.pad(f0_raw.unsqueeze(1), (1, 1), mode="replicate").squeeze(1)
        f_med = f_pad.unfold(-1, 3, 1).median(dim=-1).values
        f0_raw = torch.where((uv > 0.5) & (f_med >= f0_min), f_med, f0_raw)

    f0_hz = torch.where(uv > 0.5, f0_raw.clamp(min=f0_min, max=f0_max), torch.zeros_like(f0_raw))
    return f0_hz, uv, log_energy


class MelFrontend24k(nn.Module):
    """Pure-PyTorch 24 kHz 100-bin Log-Mel Extractor (`n_fft=1024, hop=256`, `center=True`)."""

    def __init__(
        self,
        sample_rate: int = 24000,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        n_mels: int = 100,
        fmin: float = 0.0,
        fmax: float = 12000.0,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.register_buffer("mel_fb", _build_mel_fb(sample_rate, n_fft, n_mels, fmin, fmax), persistent=False)

    @torch.no_grad()
    def extract_mel_and_logmag(self, wav_24k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`wav_24k`: `[B, N]` or `[B, 1, N]` -> `(mel_norm [B, 100, T], log_mag [B, 513, T])` in FP32."""
        y = wav_24k.squeeze(1).float() if wav_24k.ndim == 3 else wav_24k.float()
        win = self.window.to(device=y.device, dtype=torch.float32)
        fb = self.mel_fb.to(device=y.device, dtype=torch.float32)
        stft = torch.stft(
            y,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=win,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        mag = stft.abs()
        log_mag = torch.log(torch.clamp(mag, min=1e-5))
        mel = torch.matmul(fb, mag)
        log_mel = torch.log(torch.clamp(mel, min=1e-5))
        mel_norm = (log_mel - MEL_MEAN) / MEL_STD
        return mel_norm, log_mag

    def forward(self, wav_24k: torch.Tensor) -> torch.Tensor:
        mel_norm, _ = self.extract_mel_and_logmag(wav_24k)
        return mel_norm


class PureBiRWKV7SpectralBlock(nn.Module):
    """Bidirectional Pure RWKV-7 + ConvNeXt1d + RWKV-7 ChannelMix (`0` Attention layers)."""

    def __init__(self, layer_id: int, dim: int = 512, head_size: int = 64, conv_mult: int = 3) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.dim = dim
        self.ln1 = nn.LayerNorm(dim)
        self.att_fwd = PureRWKV7TimeMix(layer_id, dim, head_size=head_size)
        self.att_bwd = PureRWKV7TimeMix(layer_id, dim, head_size=head_size)

        # Vocos-style depthwise ConvNeXt sub-block for crisp local harmonic continuity
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.cn_norm = nn.LayerNorm(dim)
        self.cn_pw1 = nn.Linear(dim, dim * conv_mult)
        self.cn_pw2 = nn.Linear(dim * conv_mult, dim)
        self.cn_gamma = nn.Parameter(torch.full((dim,), 0.1))

        # Pure RWKV-7 ReLU^2 ChannelMix
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = PureRWKV7ChannelMix(layer_id, dim, dim * 3)

    def init_from_scratch(self, n_layers: int) -> None:
        self.att_fwd.init_from_scratch(n_layers)
        self.att_bwd.init_from_scratch(n_layers)
        self.ffn.init_from_scratch(n_layers)
        nn.init.normal_(self.dwconv.weight, 0.0, 0.02)
        nn.init.zeros_(self.dwconv.bias)
        nn.init.normal_(self.cn_pw1.weight, 0.0, 0.02)
        nn.init.zeros_(self.cn_pw1.bias)
        nn.init.normal_(self.cn_pw2.weight, 0.0, 0.01)
        nn.init.zeros_(self.cn_pw2.bias)

    def forward(
        self,
        x: torch.Tensor,
        v_fwd: Optional[torch.Tensor],
        v_bwd: Optional[torch.Tensor],
        lengths: Optional[torch.Tensor] = None,
        mask_bt1: Optional[torch.Tensor] = None,
        use_cuda_kernel: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mask_bt1 is not None:
            x = x * mask_bt1
        h = self.ln1(x)
        dx_f, v_fwd, _, _ = self.att_fwd(h, v_fwd, use_cuda_kernel=use_cuda_kernel)
        h_rev = flip_valid_lengths(h, lengths)
        dx_b_rev, v_bwd, _, _ = self.att_bwd(h_rev, v_bwd, use_cuda_kernel=use_cuda_kernel)
        dx_b = flip_valid_lengths(dx_b_rev, lengths)
        x = x + 0.5 * (dx_f + dx_b)
        if mask_bt1 is not None:
            x = x * mask_bt1

        # Local harmonic ConvNeXt residual
        y = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        y = self.cn_pw2(F.gelu(self.cn_pw1(self.cn_norm(y))))
        x = x + y * self.cn_gamma.to(y.dtype)
        if mask_bt1 is not None:
            x = x * mask_bt1

        # Pure RWKV-7 ReLU^2 ChannelMix
        df, _ = self.ffn(self.ln2(x))
        x = x + df
        if mask_bt1 is not None:
            x = x * mask_bt1
        return x, v_fwd, v_bwd


class PureHnNsfSource24k(nn.Module):
    """Single-Scalar Integrated 24 kHz Glottal Harmonic + Shaped Noise Source (`0.000 rad` cross-harmonic drift!)."""

    def __init__(
        self,
        sample_rate: int = 24000,
        n_harmonics: int = 64,
        sine_amp: float = 0.12,
        noise_std: float = 0.006,
        use_log_weights: bool = False,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_harmonics = n_harmonics
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.use_log_weights = use_log_weights
        h_idx = torch.arange(1, n_harmonics + 1, dtype=torch.float32).view(1, 1, n_harmonics)
        self.register_buffer("harm_mult", h_idx, persistent=False)
        if use_log_weights:
            # True log-space `-0.82 * log(h)` (~-5 dB/oct amplitude = -10 dB/oct Rosenberg glottal pulse rolloff)
            init_lw = -0.82 * torch.log(torch.arange(1, n_harmonics + 1, dtype=torch.float32))
            self.harm_weights = nn.Parameter(init_lw)
        else:
            init_w = (1.0 / torch.arange(1, n_harmonics + 1, dtype=torch.float32).pow(0.85))
            init_w = init_w / init_w.sum()
            self.harm_weights = nn.Parameter(init_w)

    def _gaussian_eval_noise(self, like_t: torch.Tensor) -> torch.Tensor:
        if self.training:
            return torch.randn_like(like_t)
        # True i.i.d. flat-spectrum white Gaussian noise via local seeded Generator (100% train==eval parity & deterministic!)
        gen = torch.Generator(device=like_t.device)
        gen.manual_seed(20261230)
        z = torch.randn((1, like_t.shape[-1]), generator=gen, device=like_t.device, dtype=torch.float32)
        return z.expand_as(like_t)

    def forward_dual(
        self, f0_cont_bt: torch.Tensor, uv_prob_bt: torch.Tensor, out_len: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Continuous-pitch full-band (`0–11.76 kHz`) dual glottal harmonic + Gaussian aspiration source (`0` UV cliff!)."""
        with torch.amp.autocast("cuda", enabled=False):
            f0_up = F.interpolate(
                f0_cont_bt.float().clamp(55.0, 720.0).unsqueeze(1),
                size=out_len,
                mode="linear",
                align_corners=True,
            ).squeeze(1)
            uv_up = F.interpolate(
                uv_prob_bt.float().unsqueeze(1), size=out_len, mode="linear", align_corners=True
            ).squeeze(1).clamp(0.0, 1.0)

            d_theta = (f0_up.double() / float(self.sample_rate)).clamp(min=0.0, max=0.45)
            phi_0 = (2.0 * math.pi * torch.remainder(torch.cumsum(d_theta, dim=-1), 1.0)).float()

            hm = self.harm_mult.to(device=phi_0.device, dtype=torch.float32)
            freq_h = f0_up.unsqueeze(-1) * hm
            # Smooth anti-aliasing cosine taper between `0.455 * sr` (`10.92 kHz`) and `0.490 * sr` (`11.76 kHz`)
            nyq_mask = ((0.490 * float(self.sample_rate) - freq_h) / (0.035 * float(self.sample_rate))).clamp(0.0, 1.0)
            harms = torch.cos(phi_0.unsqueeze(-1) * hm) * nyq_mask
            if self.use_log_weights:
                w_h = F.softmax(self.harm_weights.float(), dim=0).view(1, 1, -1)
            else:
                w_h = F.softplus(self.harm_weights.float()).view(1, 1, -1)
                w_h = w_h / w_h.sum().clamp_min(1e-6)
            harm_sig = (harms * w_h).sum(dim=-1) * (self.sine_amp * 3.6)

            noise = self._gaussian_eval_noise(harm_sig)
            e_harm = uv_up * harm_sig
            e_noise = (self.noise_std + (1.0 - 0.85 * uv_up) * (self.sine_amp * 0.24)) * noise
            return e_harm, e_noise

    def forward(self, f0_hz_bt: torch.Tensor, uv_prob_bt: torch.Tensor, out_len: int) -> torch.Tensor:
        """`f0_hz_bt`: `[B, T]`, `uv_prob_bt`: `[B, T]` -> `e_src [B, out_len]` in FP32."""
        if self.use_log_weights:
            eh, en = self.forward_dual(f0_hz_bt, uv_prob_bt, out_len=out_len)
            return eh + en
        with torch.amp.autocast("cuda", enabled=False):
            f0_up = F.interpolate(
                f0_hz_bt.float().unsqueeze(1), size=out_len, mode="linear", align_corners=True
            ).squeeze(1)
            uv_up = F.interpolate(
                uv_prob_bt.float().unsqueeze(1), size=out_len, mode="linear", align_corners=True
            ).squeeze(1).clamp(0.0, 1.0)

            d_theta = (f0_up.double() / float(self.sample_rate)).clamp(min=0.0, max=0.45)
            phi_0 = (2.0 * math.pi * torch.remainder(torch.cumsum(d_theta, dim=-1), 1.0)).float()

            hm = self.harm_mult.to(device=phi_0.device, dtype=torch.float32)
            nyq_mask = ((f0_up.unsqueeze(-1) * hm) < (0.485 * self.sample_rate)).float()
            phases = phi_0.unsqueeze(-1) * hm
            harms = torch.cos(phases) * nyq_mask
            w_h = F.softplus(self.harm_weights.float()).view(1, 1, -1)
            w_h = w_h / w_h.sum().clamp_min(1e-6)
            harm_sig = (harms * w_h).sum(dim=-1) * (self.sine_amp * 3.2)

            if self.training:
                noise = torch.randn_like(harm_sig)
            else:
                idx_n = torch.arange(out_len, device=harm_sig.device, dtype=torch.float64).unsqueeze(0)
                noise = torch.sin(idx_n * 12.9898 + 78.233).mul(43758.5453).frac().mul(2.0).sub(1.0).float().expand_as(harm_sig)

            e_src = uv_up * harm_sig + (self.noise_std + (1.0 - 0.82 * uv_up) * (self.sine_amp * 0.28)) * noise
            return e_src


@dataclass
class PureVocosConfig:
    sample_rate: int = 24000
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 100
    dim: int = 512
    n_layers: int = 8
    head_size: int = 64
    f0_dim: int = 256
    f0_layers: int = 2
    n_harmonics: int = 128
    phase_mode: str = "hift_nsf_v31"  # "hift_nsf_v31" (fullband mult+minphase) | "hift_nsf" | "inst_freq" | "direct"


class Rwkv7VocosVocoder(nn.Module):
    """100% Pure RWKV-7 + ConvNeXt iSTFT 24kHz Vocoder (`0` Attention, `0` ConvTranspose1d, `0` Borrowed Tensors)."""

    def __init__(self, cfg: PureVocosConfig = PureVocosConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        n_bins = cfg.n_fft // 2 + 1  # 513
        self.mel_frontend = MelFrontend24k(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            n_mels=cfg.n_mels,
        )

        is_hift = cfg.phase_mode in ("hift_nsf", "hift_nsf_v31")
        is_v31 = cfg.phase_mode == "hift_nsf_v31"
        if is_hift:
            self.f0_in = nn.Conv1d(cfg.n_mels, cfg.f0_dim, kernel_size=5, padding=2)
            self.f0_ln = nn.LayerNorm(cfg.f0_dim)
            self.f0_blocks = nn.ModuleList([
                PureBiRWKV7SpectralBlock(i, dim=cfg.f0_dim, head_size=cfg.head_size, conv_mult=2)
                for i in range(cfg.f0_layers)
            ])
            self.f0_head = nn.Linear(cfg.f0_dim, 2)  # [log_f0_norm, uv_logit]
            self.nsf_source = PureHnNsfSource24k(
                sample_rate=cfg.sample_rate,
                n_harmonics=cfg.n_harmonics,
                use_log_weights=is_v31,
            )
            self.src_spec_proj = nn.Conv1d(n_bins * 3, cfg.dim, kernel_size=1)

        self.in_conv = nn.Conv1d(cfg.n_mels, cfg.dim, kernel_size=7, padding=3)
        self.in_ln = nn.LayerNorm(cfg.dim)
        self.blocks = nn.ModuleList([
            PureBiRWKV7SpectralBlock(i, dim=cfg.dim, head_size=cfg.head_size)
            for i in range(cfg.n_layers)
        ])
        self.out_ln = nn.LayerNorm(cfg.dim)
        head_mult = 4 if is_v31 else (3 if cfg.phase_mode in ("hift_nsf", "inst_freq") else 2)
        self.istft_head = nn.Linear(cfg.dim, n_bins * head_mult)
        self.register_buffer("istft_window", torch.hann_window(cfg.win_length), persistent=False)
        omega_bin = (2.0 * math.pi * float(cfg.hop_length) / float(cfg.n_fft)) * torch.arange(
            n_bins, dtype=torch.float32
        ).view(1, n_bins, 1)
        self.register_buffer("omega_bin", omega_bin, persistent=False)
        lifter = torch.zeros(cfg.n_fft, dtype=torch.float32)
        lifter[0] = 1.0
        lifter[1 : cfg.n_fft // 2] = 2.0
        lifter[cfg.n_fft // 2] = 1.0
        self.register_buffer("min_phase_lifter", lifter.view(1, 1, cfg.n_fft), persistent=False)
        self.init_parameters()

    def init_parameters(self) -> None:
        nn.init.normal_(self.in_conv.weight, 0.0, 0.02)
        nn.init.zeros_(self.in_conv.bias)
        if self.cfg.phase_mode in ("hift_nsf", "hift_nsf_v31"):
            nn.init.normal_(self.f0_in.weight, 0.0, 0.02)
            nn.init.zeros_(self.f0_in.bias)
            for blk in self.f0_blocks:
                blk.init_from_scratch(self.cfg.f0_layers)
            nn.init.normal_(self.f0_head.weight, 0.0, 0.01)
            nn.init.zeros_(self.f0_head.bias)
            nn.init.normal_(self.src_spec_proj.weight, 0.0, 0.01)
            nn.init.zeros_(self.src_spec_proj.bias)
        for blk in self.blocks:
            blk.init_from_scratch(self.cfg.n_layers)
        nn.init.normal_(self.istft_head.weight, 0.0, 0.008)
        nn.init.zeros_(self.istft_head.bias)
        if self.cfg.phase_mode == "hift_nsf_v31":
            n_bins = self.cfg.n_fft // 2 + 1
            with torch.no_grad():
                self.istft_head.bias[:n_bins].fill_(1.10)
                self.istft_head.bias[n_bins : 2 * n_bins].fill_(-1.60)

    def predict_f0_uv(
        self,
        mel_norm: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        mask_bt1: Optional[torch.Tensor] = None,
        use_cuda_kernel: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predicts `(f0_hz [B, T], log_f0_norm [B, T], uv_logit [B, T])` from `mel_norm [B, 100, T]`."""
        h = self.f0_ln(self.f0_in(mel_norm).transpose(1, 2))
        vf: Optional[torch.Tensor] = None
        vb: Optional[torch.Tensor] = None
        for blk in self.f0_blocks:
            h, vf, vb = blk(h, vf, vb, lengths=lengths, mask_bt1=mask_bt1, use_cuda_kernel=use_cuda_kernel)
        with torch.amp.autocast("cuda", enabled=False):
            out = F.linear(h.float(), self.f0_head.weight.float(), self.f0_head.bias.float())
            log_f0_norm = out[..., 0].clamp(-4.0, 4.0)
            uv_logit = out[..., 1].clamp(-12.0, 12.0)
            f0_hz = torch.exp(log_f0_norm * F0_LOG_STD + F0_LOG_MEAN).clamp(55.0, 720.0)
            if not self.training and f0_hz.shape[-1] >= 5:
                uv_p = torch.sigmoid(uv_logit)
                f0_pad = F.pad(f0_hz.unsqueeze(1), (2, 2), mode="replicate").squeeze(1)
                f0_med5 = f0_pad.unfold(-1, 5, 1).median(dim=-1).values
                f0_hz = torch.where(uv_p >= 0.25, f0_med5, f0_hz)
                # Utterance-level voiced median F0 octave/subharmonic guard (prevents F0/2, F0/3 & 2*F0 pops!)
                for b_i in range(f0_hz.shape[0]):
                    vm = uv_p[b_i] >= 0.42
                    if int(vm.sum().item()) >= 6:
                        ref_f0 = float(f0_hz[b_i, vm].median().item())
                        fb = f0_hz[b_i]
                        # Fix subharmonic drops (e.g. 420 Hz -> 140 Hz or 210 Hz mid-vowel)
                        fb = torch.where((uv_p[b_i] >= 0.28) & (fb < ref_f0 * 0.42), fb * 3.0, fb)
                        fb = torch.where((uv_p[b_i] >= 0.28) & (fb < ref_f0 * 0.62), fb * 2.0, fb)
                        # Fix octave-up spikes (e.g. 108 Hz male baritone jumping to 350-460 Hz at plosives)
                        fb = torch.where((uv_p[b_i] >= 0.28) & (fb > ref_f0 * 2.45), fb / 3.0, fb)
                        fb = torch.where((uv_p[b_i] >= 0.28) & (fb > ref_f0 * 1.68), fb * 0.5, fb)
                        f0_hz[b_i] = fb.clamp(max(55.0, ref_f0 * 0.55), min(720.0, ref_f0 * 1.75))
                log_f0_norm = ((torch.log(f0_hz.clamp_min(55.0)) - F0_LOG_MEAN) / F0_LOG_STD).clamp(-4.0, 4.0)
            if mask_bt1 is not None:
                m2 = mask_bt1.squeeze(-1).float()
                f0_hz = f0_hz * m2
                log_f0_norm = log_f0_norm * m2
        return f0_hz, log_f0_norm, uv_logit

    def forward(
        self,
        mel_norm: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        target_wav_len: Optional[int] = None,
        f0_override_hz: Optional[torch.Tensor] = None,
        uv_override: Optional[torch.Tensor] = None,
        return_spec: bool = False,
        return_details: bool = False,
        use_cuda_kernel: bool = True,
    ):
        """`mel_norm`: `[B, 100, T]` -> `wav [B, 1, N]`."""
        B, _, T = mel_norm.shape
        mask_bt1: Optional[torch.Tensor] = None
        if lengths is not None:
            ar = torch.arange(T, device=mel_norm.device).unsqueeze(0)
            mask_bt1 = (ar < lengths.unsqueeze(1)).unsqueeze(-1).to(mel_norm.dtype)
            mel_norm = mel_norm * mask_bt1.transpose(1, 2)

        out_len = (
            target_wav_len
            if target_wav_len is not None
            else max(self.cfg.hop_length, (T - 1) * self.cfg.hop_length)
        )
        n_bins = self.cfg.n_fft // 2 + 1

        src_phase: Optional[torch.Tensor] = None
        stft_harm_v31: Optional[torch.Tensor] = None
        stft_noise_v31: Optional[torch.Tensor] = None
        log_f0_norm_pred: Optional[torch.Tensor] = None
        uv_logit_pred: Optional[torch.Tensor] = None
        src_cond_btd: Optional[torch.Tensor] = None

        if self.cfg.phase_mode == "hift_nsf_v31":
            f0_pred, log_f0_norm_pred, uv_logit_pred = self.predict_f0_uv(
                mel_norm, lengths=lengths, mask_bt1=mask_bt1, use_cuda_kernel=use_cuda_kernel
            )
            uv_mel = torch.sigmoid(uv_logit_pred)
            if f0_override_hz is not None:
                f0_ov = f0_override_hz.float()
                f0_cont = torch.where((f0_ov > 50.0) & (uv_mel > 0.20), f0_ov, f0_pred).clamp(55.0, 720.0)
            else:
                f0_cont = f0_pred.clamp(55.0, 720.0)
            uv_prob = uv_override.float().clamp(0.0, 1.0) if uv_override is not None else uv_mel

            with torch.amp.autocast("cuda", enabled=False):
                e_harm, e_noise = self.nsf_source.forward_dual(
                    f0_cont.detach(), uv_prob.detach(), out_len=out_len
                )
                win_f32 = self.istft_window.to(device=e_harm.device, dtype=torch.float32)
                stft_h = torch.stft(
                    e_harm,
                    n_fft=self.cfg.n_fft,
                    hop_length=self.cfg.hop_length,
                    win_length=self.cfg.win_length,
                    window=win_f32,
                    center=True,
                    pad_mode="reflect",
                    return_complex=True,
                )
                stft_n = torch.stft(
                    e_noise,
                    n_fft=self.cfg.n_fft,
                    hop_length=self.cfg.hop_length,
                    win_length=self.cfg.win_length,
                    window=win_f32,
                    center=True,
                    pad_mode="reflect",
                    return_complex=True,
                )
                if stft_h.shape[-1] > T:
                    stft_h = stft_h[..., :T]
                    stft_n = stft_n[..., :T]
                elif stft_h.shape[-1] < T:
                    pad_t = T - stft_h.shape[-1]
                    stft_h = F.pad(stft_h, (0, pad_t))
                    stft_n = F.pad(stft_n, (0, pad_t))
                stft_harm_v31 = stft_h
                stft_noise_v31 = stft_n

                stft_tot = stft_h + stft_n
                mag_src = stft_tot.abs().clamp_min(1e-4)
                cos_src = stft_tot.real / mag_src
                sin_src = stft_tot.imag / mag_src
                src_cat = torch.cat([torch.log(mag_src) * 0.25, cos_src, sin_src], dim=1)
            src_cond_btd = self.src_spec_proj(src_cat.to(self.src_spec_proj.weight.dtype)).transpose(1, 2)
        elif self.cfg.phase_mode == "hift_nsf":
            f0_pred, log_f0_norm_pred, uv_logit_pred = self.predict_f0_uv(
                mel_norm, lengths=lengths, mask_bt1=mask_bt1, use_cuda_kernel=use_cuda_kernel
            )
            f0_use = f0_override_hz.float() if f0_override_hz is not None else f0_pred
            uv_prob = uv_override.float() if uv_override is not None else torch.sigmoid(uv_logit_pred)
            f0_voiced = f0_use * (uv_prob >= 0.30).float()

            with torch.amp.autocast("cuda", enabled=False):
                e_src = self.nsf_source(f0_voiced.detach(), uv_prob.detach(), out_len=out_len)
                win_f32 = self.istft_window.to(device=e_src.device, dtype=torch.float32)
                stft_src = torch.stft(
                    e_src,
                    n_fft=self.cfg.n_fft,
                    hop_length=self.cfg.hop_length,
                    win_length=self.cfg.win_length,
                    window=win_f32,
                    center=True,
                    pad_mode="reflect",
                    return_complex=True,
                )
                if stft_src.shape[-1] > T:
                    stft_src = stft_src[..., :T]
                elif stft_src.shape[-1] < T:
                    stft_src = F.pad(stft_src, (0, T - stft_src.shape[-1]))

                mag_src = stft_src.abs().clamp_min(1e-4)
                cos_src = stft_src.real / mag_src
                sin_src = stft_src.imag / mag_src
                src_phase = torch.atan2(sin_src, cos_src)
                src_cat = torch.cat([torch.log(mag_src) * 0.25, cos_src, sin_src], dim=1)
            src_cond_btd = self.src_spec_proj(src_cat.to(self.src_spec_proj.weight.dtype)).transpose(1, 2)

        x = self.in_conv(mel_norm).transpose(1, 2)
        if src_cond_btd is not None:
            x = x + src_cond_btd
        x = self.in_ln(x)

        v_f: Optional[torch.Tensor] = None
        v_b: Optional[torch.Tensor] = None
        for blk in self.blocks:
            x, v_f, v_b = blk(x, v_f, v_b, lengths=lengths, mask_bt1=mask_bt1, use_cuda_kernel=use_cuda_kernel)

        with torch.amp.autocast("cuda", enabled=False):
            x_f32 = F.layer_norm(
                x.float(),
                (self.cfg.dim,),
                self.out_ln.weight.float(),
                self.out_ln.bias.float(),
                self.out_ln.eps,
            )
            spec_raw = F.linear(x_f32, self.istft_head.weight.float(), self.istft_head.bias.float())

            if (
                self.cfg.phase_mode == "hift_nsf_v31"
                and stft_harm_v31 is not None
                and stft_noise_v31 is not None
            ):
                log_env_v = spec_raw[..., :n_bins].clamp(min=-10.0, max=6.8).transpose(1, 2)  # [B, 513, T]
                log_mag_n = spec_raw[..., n_bins : 2 * n_bins].clamp(min=-12.0, max=4.8).transpose(1, 2)
                tr_re_r = spec_raw[..., 2 * n_bins : 3 * n_bins].transpose(1, 2)
                tr_im_r = spec_raw[..., 3 * n_bins :].transpose(1, 2)

                # Analytical 1024-pt Cepstral Hilbert Minimum-Phase Response (`0` pre-echo, `0` bathroom dispersion!)
                cep = torch.fft.irfft(log_env_v.transpose(1, 2), n=self.cfg.n_fft, dim=-1)
                cep_min = cep * self.min_phase_lifter.to(device=cep.device, dtype=torch.float32)
                phi_min = torch.fft.rfft(cep_min, n=self.cfg.n_fft, dim=-1).imag.transpose(1, 2)

                # Bounded residual vocal-tract all-pass correction (`|tract_ang| <= ~33 deg`, never scrambles harmonics!)
                re_v = 1.0 + 0.35 * torch.tanh(tr_re_r)
                im_v = 0.65 * torch.tanh(tr_im_r)
                tract_ang = torch.atan2(im_v, re_v)

                h_voiced = torch.polar(torch.exp(log_env_v), phi_min + tract_ang)
                h_unvoiced = torch.polar(torch.exp(log_mag_n), tract_ang)
                comp = stft_harm_v31 * h_voiced + stft_noise_v31 * h_unvoiced
                if not self.training:
                    # Phase-invariant Mel-band energy consistency projection: prevents multiplicative source-filter stress pops!
                    fb_f32 = self.mel_frontend.mel_fb.to(device=comp.device, dtype=torch.float32)  # [100, 513]
                    mel_cur = torch.matmul(fb_f32, comp.abs()).clamp_min(1e-5)
                    mel_tgt = torch.exp(mel_norm.float() * MEL_STD + MEL_MEAN).clamp_min(1e-5)
                    log_ratio = torch.log(mel_cur / mel_tgt)  # [B, 100, T]
                    lr_bt1m = log_ratio.transpose(1, 2).reshape(B * T, 1, self.cfg.n_mels)
                    lr_smooth = F.avg_pool1d(F.pad(lr_bt1m, (4, 4), mode="replicate"), kernel_size=9, stride=1)
                    lr_smooth = lr_smooth.view(B, T, self.cfg.n_mels).transpose(1, 2)
                    # Suppress > +1.0 dB (+0.115 Nats) sub-band overshoots while leaving phase angle 100% untouched
                    over_nats = F.relu(lr_smooth - 0.115)
                    gain_mel = torch.exp(-over_nats)  # [B, 100, T]
                    fb_t = fb_f32.transpose(0, 1)  # [513, 100]
                    fb_wsum = fb_t.sum(dim=-1, keepdim=True)
                    gain_513 = (torch.matmul(fb_t, gain_mel) + (fb_wsum <= 1e-6).float()) / fb_wsum.clamp_min(1e-6)
                    comp = comp * gain_513.clamp(0.20, 1.0)
                mag_tot = comp.abs().clamp_min(1e-5)
                log_mag = torch.log(mag_tot)
                phase_ang = torch.angle(comp)
                dphi = phase_ang[:, :, 1:] - phase_ang[:, :, :-1]
                dphi = F.pad(dphi, (1, 0))
            elif self.cfg.phase_mode == "hift_nsf" and src_phase is not None:
                log_mag_r = spec_raw[..., :n_bins]
                tr_re_r = spec_raw[..., n_bins : 2 * n_bins].transpose(1, 2)
                tr_im_r = spec_raw[..., 2 * n_bins :].transpose(1, 2)
                log_mag = log_mag_r.clamp(min=-12.0, max=4.6).transpose(1, 2)
                re_v = 1.0 + tr_re_r
                im_v = tr_im_r
                norm_v = (re_v.square() + im_v.square() + 1e-8).sqrt()
                tract_ang = torch.atan2(im_v / norm_v, re_v / norm_v)
                phase_ang = src_phase + tract_ang
                dphi = phase_ang[:, :, 1:] - phase_ang[:, :, :-1]
                dphi = F.pad(dphi, (1, 0))
                mag = torch.exp(log_mag)
                comp = torch.complex(mag * torch.cos(phase_ang), mag * torch.sin(phase_ang))
            elif self.cfg.phase_mode == "inst_freq":
                log_mag_r = spec_raw[..., :n_bins]
                if_r = spec_raw[..., n_bins : 2 * n_bins]
                gd_r = spec_raw[..., 2 * n_bins :]
                log_mag = log_mag_r.clamp(min=-12.0, max=4.6).transpose(1, 2)
                dphi = self.omega_bin.to(device=spec_raw.device, dtype=torch.float32) + math.pi * torch.tanh(
                    if_r.transpose(1, 2)
                )
                phi_cum = (
                    torch.remainder(torch.cumsum(dphi.double(), dim=-1) + math.pi, 2.0 * math.pi) - math.pi
                ).float()
                phi_gd = (0.5 * math.pi) * torch.sin(gd_r.transpose(1, 2))
                phase_ang = phi_cum + phi_gd
                mag = torch.exp(log_mag)
                comp = torch.complex(mag * torch.cos(phase_ang), mag * torch.sin(phase_ang))
            else:
                log_mag_r, phase_r = spec_raw[..., :n_bins], spec_raw[..., n_bins:]
                log_mag = log_mag_r.clamp(min=-12.0, max=4.6).transpose(1, 2)
                phase_ang = phase_r.transpose(1, 2)
                dphi = torch.zeros_like(phase_ang)
                mag = torch.exp(log_mag)
                comp = torch.complex(mag * torch.cos(phase_ang), mag * torch.sin(phase_ang))

            win = self.istft_window.to(device=comp.device, dtype=torch.float32)
            wav = torch.istft(
                comp,
                n_fft=self.cfg.n_fft,
                hop_length=self.cfg.hop_length,
                win_length=self.cfg.win_length,
                window=win,
                center=True,
                length=out_len,
            ).unsqueeze(1)

        if return_details:
            if self.cfg.phase_mode in ("hift_nsf", "hift_nsf_v31"):
                return wav, log_mag, phase_ang, log_f0_norm_pred, uv_logit_pred, comp
            return wav, log_mag, phase_ang, dphi, comp
        if return_spec:
            return wav, log_mag
        return wav

    @torch.no_grad()
    def decode_mel(self, mel_norm: torch.Tensor, f0_hz: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`mel_norm`: `[100, T]` or `[1, 100, T]` -> 1D float32 `24 kHz` waveform `[N]` with smooth headroom guard."""
        self.eval()
        if mel_norm.ndim == 2:
            mel_norm = mel_norm.unsqueeze(0)
        if mel_norm.shape[-1] <= 1:
            return torch.zeros((0,), device=mel_norm.device, dtype=torch.float32)
        p = self.in_conv.weight
        m = mel_norm.to(device=p.device, dtype=p.dtype)
        f0_in = f0_hz.to(device=p.device, dtype=torch.float32).view(1, -1) if f0_hz is not None else None
        # Never force binary `uv_override` from external text-only F0 (prevents mid-vowel aphonia dropouts!);
        # always trust Mel-conditioned `predict_f0_uv` for soft `uv_prob`.
        uv_in = None if self.cfg.phase_mode == "hift_nsf_v31" else ((f0_in > 45.0).float() if f0_in is not None else None)
        wav = self.forward(m, f0_override_hz=f0_in, uv_override=uv_in, return_spec=False)[0, 0].float()
        peak = wav.abs().max()
        if peak > 0.98:
            wav = wav * (0.98 / peak.clamp_min(1e-6))
        return wav

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Rwkv7VocosVocoder":
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd: Dict[str, torch.Tensor] = ck["model"] if "model" in ck else ck
        raw_cfg = dict(ck.get("cfg", {}))
        head_w = sd.get("istft_head.weight")
        n_fft = int(raw_cfg.get("n_fft", 1024))
        n_bins = n_fft // 2 + 1
        if head_w is not None and head_w.shape[0] == n_bins * 4:
            raw_cfg["phase_mode"] = "hift_nsf_v31"
        elif "f0_head.weight" in sd and raw_cfg.get("phase_mode") not in ("hift_nsf", "hift_nsf_v31"):
            raw_cfg["phase_mode"] = "hift_nsf"
        elif head_w is not None and "phase_mode" not in raw_cfg:
            raw_cfg["phase_mode"] = "inst_freq" if head_w.shape[0] == n_bins * 3 else "direct"
        hw = sd.get("nsf_source.harm_weights")
        if hw is not None and "n_harmonics" not in raw_cfg:
            raw_cfg["n_harmonics"] = int(hw.numel())
        valid_fields = set(PureVocosConfig.__dataclass_fields__.keys())
        cfg = PureVocosConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        voc = cls(cfg)
        voc.load_state_dict(sd, strict=True)
        voc = voc.to(device=device, dtype=dtype)
        voc.out_ln.float()
        voc.istft_head.float()
        if cfg.phase_mode in ("hift_nsf", "hift_nsf_v31"):
            voc.f0_head.float()
            voc.nsf_source.float()
        return voc.eval()
