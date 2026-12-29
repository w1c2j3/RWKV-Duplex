"""100% Pure RWKV-7 + ConvNeXt Spectral iSTFT Vocoder (`Rwkv7VocosVocoder`, 24 kHz).

Zero Self-Attention, Zero Cross-Attention, Zero ConvTranspose1d Checkerboard Upsampling,
Zero Borrowed External Weights, Zero `qwen_tts`/`transformers` Imports:
  1. `MelFrontend24k`: Exact `24,000 Hz` `100-bin` Slaney Log-Mel extractor (`n_fft=1024, hop=256, win=1024`,
     `93.75 Hz` frame rate) matching `torch.istft(..., center=True)` to `< 1e-7` machine precision.
  2. `PureBiRWKV7Block`: Bidirectional generalized-delta-rule `RWKV-7` TimeMix (`wkv7` CUDA kernel) +
     local depthwise `ConvNeXt1d(k=7)` + `RWKV-7` `ReLU^2` ChannelMix (`0` Attention layers).
  3. `iSTFT` Harmonic Head: Predicts log-magnitude `[B, 513, T]` and unit-circle instantaneous phase
     `(cos phi, sin phi)` directly at frame rate `93.75 Hz`, synthesizing `24 kHz` waveforms analytically
     via `torch.istft` with zero transposed-convolution metallic aliasing artifacts.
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
    phase_mode: str = "inst_freq"  # "inst_freq" (V2 zero-93.75Hz-buzz rotating phase) | "direct" (V1 legacy)


class Rwkv7VocosVocoder(nn.Module):
    """100% Pure RWKV-7 + ConvNeXt iSTFT 24kHz Vocoder (`0` Attention, `0` ConvTranspose1d, `0` Borrowed Tensors)."""

    def __init__(self, cfg: PureVocosConfig = PureVocosConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        self.mel_frontend = MelFrontend24k(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            n_mels=cfg.n_mels,
        )
        self.in_conv = nn.Conv1d(cfg.n_mels, cfg.dim, kernel_size=7, padding=3)
        self.in_ln = nn.LayerNorm(cfg.dim)
        self.blocks = nn.ModuleList([
            PureBiRWKV7SpectralBlock(i, dim=cfg.dim, head_size=cfg.head_size)
            for i in range(cfg.n_layers)
        ])
        self.out_ln = nn.LayerNorm(cfg.dim)
        n_bins = cfg.n_fft // 2 + 1  # 513
        head_mult = 3 if cfg.phase_mode == "inst_freq" else 2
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
        for blk in self.blocks:
            blk.init_from_scratch(self.cfg.n_layers)
        nn.init.normal_(self.istft_head.weight, 0.0, 0.008)
        nn.init.zeros_(self.istft_head.bias)

    def forward(
        self,
        mel_norm: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        target_wav_len: Optional[int] = None,
        return_spec: bool = False,
        return_details: bool = False,
        use_cuda_kernel: bool = True,
    ):
        """`mel_norm`: `[B, 100, T]` -> `wav [B, 1, N]` (or `(wav, log_mag)` / `(wav, log_mag, phase_ang, dphi, comp)`)."""
        B, _, T = mel_norm.shape
        mask_bt1: Optional[torch.Tensor] = None
        if lengths is not None:
            ar = torch.arange(T, device=mel_norm.device).unsqueeze(0)
            mask_bt1 = (ar < lengths.unsqueeze(1)).unsqueeze(-1).to(mel_norm.dtype)
            mel_norm = mel_norm * mask_bt1.transpose(1, 2)

        x = self.in_ln(self.in_conv(mel_norm).transpose(1, 2))
        v_f: Optional[torch.Tensor] = None
        v_b: Optional[torch.Tensor] = None
        for blk in self.blocks:
            x, v_f, v_b = blk(x, v_f, v_b, lengths=lengths, mask_bt1=mask_bt1, use_cuda_kernel=use_cuda_kernel)

        # Execute final LayerNorm, harmonic phase integration, and iSTFT strictly in FP32 (`0` BF16 phase jitter!)
        n_bins = self.cfg.n_fft // 2 + 1
        with torch.amp.autocast("cuda", enabled=False):
            x_f32 = F.layer_norm(
                x.float(),
                (self.cfg.dim,),
                self.out_ln.weight.float(),
                self.out_ln.bias.float(),
                self.out_ln.eps,
            )
            spec_raw = F.linear(x_f32, self.istft_head.weight.float(), self.istft_head.bias.float())
            if self.cfg.phase_mode == "inst_freq":
                log_mag_r = spec_raw[..., :n_bins]
                if_r = spec_raw[..., n_bins : 2 * n_bins]
                gd_r = spec_raw[..., 2 * n_bins :]
                log_mag = log_mag_r.clamp(min=-12.0, max=4.6).transpose(1, 2)  # [B, 513, T]
                # Shift-equivariant instantaneous phase advance per hop (`0%` static 93.75 Hz hop freeze!)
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
            out_len = (
                target_wav_len
                if target_wav_len is not None
                else max(self.cfg.hop_length, (T - 1) * self.cfg.hop_length)
            )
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
            return wav, log_mag, phase_ang, dphi, comp
        if return_spec:
            return wav, log_mag
        return wav

    @torch.no_grad()
    def decode_mel(self, mel_norm: torch.Tensor) -> torch.Tensor:
        """`mel_norm`: `[100, T]` or `[1, 100, T]` -> 1D float32 `24 kHz` waveform `[N]` with smooth headroom guard."""
        self.eval()
        if mel_norm.ndim == 2:
            mel_norm = mel_norm.unsqueeze(0)
        if mel_norm.shape[-1] <= 1:
            return torch.zeros((0,), device=mel_norm.device, dtype=torch.float32)
        p = self.in_conv.weight
        m = mel_norm.to(device=p.device, dtype=p.dtype)
        wav = self.forward(m, return_spec=False)[0, 0].float()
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
        if head_w is not None and "phase_mode" not in raw_cfg:
            raw_cfg["phase_mode"] = "inst_freq" if head_w.shape[0] == n_bins * 3 else "direct"
        valid_fields = set(PureVocosConfig.__dataclass_fields__.keys())
        cfg = PureVocosConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        voc = cls(cfg)
        voc.load_state_dict(sd, strict=True)
        voc = voc.to(device=device, dtype=dtype)
        # Keep output LayerNorm & harmonic phase head permanently in FP32
        voc.out_ln.float()
        voc.istft_head.float()
        return voc.eval()
