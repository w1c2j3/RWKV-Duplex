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

    # Subharmonic / octave-doubling guard: prefer shortest strong local peak >= 0.86 * global_max
    # so high-pitched anime voices never lock onto `2 * T_0` (`F0 / 2`)!
    s_prev = nccf[..., lag_min - 1 : lag_max]
    s_next = nccf[..., lag_min + 1 : lag_max + 2]
    is_local_max = (search >= s_prev) & (search >= s_next) & (search >= (pk_val.unsqueeze(-1) * 0.86)) & (search >= voicing_thresh)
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
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_harmonics = n_harmonics
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        h_idx = torch.arange(1, n_harmonics + 1, dtype=torch.float32).view(1, 1, n_harmonics)
        self.register_buffer("harm_mult", h_idx, persistent=False)
        # Initialize with natural glottal Rosenberg-like `1 / h^0.85` rolloff for rich peaked glottal closures
        init_w = (1.0 / torch.arange(1, n_harmonics + 1, dtype=torch.float32).pow(0.85))
        init_w = init_w / init_w.sum()
        self.harm_weights = nn.Parameter(init_w)

    def forward(self, f0_hz_bt: torch.Tensor, uv_prob_bt: torch.Tensor, out_len: int) -> torch.Tensor:
        """`f0_hz_bt`: `[B, T]`, `uv_prob_bt`: `[B, T]` -> `e_src [B, out_len]` in FP32."""
        with torch.amp.autocast("cuda", enabled=False):
            B, T = f0_hz_bt.shape
            f0_up = F.interpolate(
                f0_hz_bt.float().unsqueeze(1), size=out_len, mode="linear", align_corners=True
            ).squeeze(1)  # [B, N]
            uv_up = F.interpolate(
                uv_prob_bt.float().unsqueeze(1), size=out_len, mode="linear", align_corners=True
            ).squeeze(1).clamp(0.0, 1.0)

            # Integrate ONE single fundamental phase scalar `Phi_0[n]` in FP64 (`0` cross-harmonic dispersion!)
            d_theta = (f0_up.double() / float(self.sample_rate)).clamp(min=0.0, max=0.45)
            phi_0 = (2.0 * math.pi * torch.remainder(torch.cumsum(d_theta, dim=-1), 1.0)).float()  # [B, N]

            hm = self.harm_mult.to(device=phi_0.device, dtype=torch.float32)  # [1, 1, H]
            nyq_mask = ((f0_up.unsqueeze(-1) * hm) < (0.485 * self.sample_rate)).float()
            phases = phi_0.unsqueeze(-1) * hm
            # Cosine phase alignment produces sharp glottal impulse peaks (`kurtosis > 4.4`) at every `Phi_0 == 0`!
            harms = torch.cos(phases) * nyq_mask
            w_h = F.softplus(self.harm_weights.float()).view(1, 1, -1)
            w_h = w_h / w_h.sum().clamp_min(1e-6)
            harm_sig = (harms * w_h).sum(dim=-1) * (self.sine_amp * 3.2)  # [B, N]

            if self.training:
                noise = torch.randn_like(harm_sig)
            else:
                # Stateless deterministic quasi-white noise in eval so WKV-7 CUDA/PyTorch parity is exact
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
    n_harmonics: int = 64
    phase_mode: str = "hift_nsf"  # "hift_nsf" (V3 glottal phase-locked) | "inst_freq" (V2) | "direct" (V1)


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

        if cfg.phase_mode == "hift_nsf":
            self.f0_in = nn.Conv1d(cfg.n_mels, cfg.f0_dim, kernel_size=5, padding=2)
            self.f0_ln = nn.LayerNorm(cfg.f0_dim)
            self.f0_blocks = nn.ModuleList([
                PureBiRWKV7SpectralBlock(i, dim=cfg.f0_dim, head_size=cfg.head_size, conv_mult=2)
                for i in range(cfg.f0_layers)
            ])
            self.f0_head = nn.Linear(cfg.f0_dim, 2)  # [log_f0_norm, uv_logit]
            self.nsf_source = PureHnNsfSource24k(
                sample_rate=cfg.sample_rate, n_harmonics=cfg.n_harmonics
            )
            self.src_spec_proj = nn.Conv1d(n_bins * 3, cfg.dim, kernel_size=1)

        self.in_conv = nn.Conv1d(cfg.n_mels, cfg.dim, kernel_size=7, padding=3)
        self.in_ln = nn.LayerNorm(cfg.dim)
        self.blocks = nn.ModuleList([
            PureBiRWKV7SpectralBlock(i, dim=cfg.dim, head_size=cfg.head_size)
            for i in range(cfg.n_layers)
        ])
        self.out_ln = nn.LayerNorm(cfg.dim)
        head_mult = 3 if cfg.phase_mode in ("hift_nsf", "inst_freq") else 2
        self.istft_head = nn.Linear(cfg.dim, n_bins * head_mult)
        self.register_buffer("istft_window", torch.hann_window(cfg.win_length), persistent=False)
        omega_bin = (2.0 * math.pi * float(cfg.hop_length) / float(cfg.n_fft)) * torch.arange(
            n_bins, dtype=torch.float32
        ).view(1, n_bins, 1)
        self.register_buffer("omega_bin", omega_bin, persistent=False)
        self.init_parameters()

    def init_parameters(self) -> None:
        nn.init.normal_(self.in_conv.weight, 0.0, 0.02)
        nn.init.zeros_(self.in_conv.bias)
        if self.cfg.phase_mode == "hift_nsf":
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
        log_f0_norm_pred: Optional[torch.Tensor] = None
        uv_logit_pred: Optional[torch.Tensor] = None
        src_cond_btd: Optional[torch.Tensor] = None

        if self.cfg.phase_mode == "hift_nsf":
            f0_pred, log_f0_norm_pred, uv_logit_pred = self.predict_f0_uv(
                mel_norm, lengths=lengths, mask_bt1=mask_bt1, use_cuda_kernel=use_cuda_kernel
            )
            f0_use = f0_override_hz.float() if f0_override_hz is not None else f0_pred
            uv_prob = uv_override.float() if uv_override is not None else torch.sigmoid(uv_logit_pred)
            f0_voiced = f0_use * (uv_prob >= 0.30).float()

            # Detach F0/UV entering sample-level `cumsum` phase integrator so STFT/GAN losses never
            # cause `O(N_samples)` phase-wrapping gradient explosion into `f0_head` (`f0_head` is supervised directly!).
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
                # Match exact frame count T
                if stft_src.shape[-1] > T:
                    stft_src = stft_src[..., :T]
                elif stft_src.shape[-1] < T:
                    stft_src = F.pad(stft_src, (0, T - stft_src.shape[-1]))

                mag_src = stft_src.abs().clamp_min(1e-4)
                cos_src = stft_src.real / mag_src
                sin_src = stft_src.imag / mag_src
                src_phase = torch.atan2(sin_src, cos_src)  # [B, 513, T]
                src_cat = torch.cat([torch.log(mag_src) * 0.25, cos_src, sin_src], dim=1)  # [B, 1539, T]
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

            if self.cfg.phase_mode == "hift_nsf" and src_phase is not None:
                log_mag_r = spec_raw[..., :n_bins]
                tr_re_r = spec_raw[..., n_bins : 2 * n_bins].transpose(1, 2)
                tr_im_r = spec_raw[..., 2 * n_bins :].transpose(1, 2)
                log_mag = log_mag_r.clamp(min=-12.0, max=4.6).transpose(1, 2)  # [B, 513, T]
                # Identity-anchored complex vocal-tract all-pass transfer `(1 + tr_re, tr_im)` around phase-locked glottal `src_phase`!
                re_v = 1.0 + tr_re_r
                im_v = tr_im_r
                norm_v = (re_v.square() + im_v.square() + 1e-8).sqrt()
                tract_ang = torch.atan2(im_v / norm_v, re_v / norm_v)
                phase_ang = src_phase + tract_ang
                dphi = phase_ang[:, :, 1:] - phase_ang[:, :, :-1]
                dphi = F.pad(dphi, (1, 0))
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
            if self.cfg.phase_mode == "hift_nsf":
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
        uv_in = (f0_in > 45.0).float() if f0_in is not None else None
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
        if "f0_head.weight" in sd:
            raw_cfg["phase_mode"] = "hift_nsf"
        elif head_w is not None and "phase_mode" not in raw_cfg:
            raw_cfg["phase_mode"] = "inst_freq" if head_w.shape[0] == n_bins * 3 else "direct"
        valid_fields = set(PureVocosConfig.__dataclass_fields__.keys())
        cfg = PureVocosConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        voc = cls(cfg)
        voc.load_state_dict(sd, strict=True)
        voc = voc.to(device=device, dtype=dtype)
        voc.out_ln.float()
        voc.istft_head.float()
        if cfg.phase_mode == "hift_nsf":
            voc.f0_head.float()
            voc.nsf_source.float()
        return voc.eval()
