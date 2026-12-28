"""Exact Kaldi 80-bin Log-Mel + LFR(m=7, n=6) + CMVN frontend (`60 ms` = `16.67 Hz`).

Matches `cpp_v4/audio/sensevoice_hip.hip` (`extract_lfr_16k` & `push_pcm_incremental`,
lines 1240-1370) bit-for-bit:
  - 16 kHz mono PCM scaled by `32768.0`
  - 400-sample frame (25 ms), 160-sample hop (10 ms), per-frame DC mean removal
  - Streaming-continuous pre-emphasis `0.97` (`prev_sample = centered_prev[159]`, `0.0` at `m=0`)
  - 400-pt Povey window -> 512-pt real FFT power spectrum (`257` bins)
  - 80-bin Kaldi Mel filterbank (`[80, 257]`), `log(max(energy, 1.1920929e-7))`
  - `LFR(m=7, n=6)`: 3 left-padded copies of first Mel frame, stack 7 Mels every 6 frames -> `560`-dim
  - CMVN: `(raw_560 + cmvn_neg_mean) * cmvn_inv_std`
Every LFR frame `t in [0, T_lfr)` corresponds 1-to-1 with `SenseVoice-Small` acoustic frame `x[4 + t]`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000
FRAME_LEN = 400
FRAME_HOP = 160
FFT_LEN = 512
FFT_BINS = 257
NUM_MELS = 80
LFR_M = 7
LFR_N = 6
LFR_LEFT_PAD = 3
LFR_DIM = NUM_MELS * LFR_M  # 560
PREEMPH_COEFF = 0.97
LOG_EPS = 1.1920929e-7  # float32 FLT_EPSILON matching C++


def build_kaldi_povey_window(frame_len: int = FRAME_LEN) -> torch.Tensor:
    """Analytical Kaldi 400-pt Povey window: `(0.5 - 0.5 * cos(2*pi*n/(N-1))) ** 0.85`."""
    n = torch.arange(frame_len, dtype=torch.float64)
    win = (0.5 - 0.5 * torch.cos(2.0 * math.pi * n / float(frame_len - 1))).clamp_min(0.0).pow(0.85)
    return win.to(torch.float32)


def build_kaldi_mel_banks(
    num_bins: int = NUM_MELS,
    n_fft: int = FFT_LEN,
    sample_rate: int = SAMPLE_RATE,
    low_freq: float = 20.0,
    high_freq: float = 8000.0,
) -> torch.Tensor:
    """Analytical Kaldi HTK Mel triangular filterbank `[80, 257]` (`1127 * ln(1 + f / 700)`)."""
    def hz_to_mel(f: torch.Tensor | float) -> torch.Tensor:
        if not isinstance(f, torch.Tensor):
            f = torch.tensor(f, dtype=torch.float64)
        return 1127.0 * torch.log(1.0 + f / 700.0)

    fft_bin_width = float(sample_rate) / float(n_fft)
    mel_low = hz_to_mel(low_freq)
    mel_high = hz_to_mel(high_freq)
    mel_points = torch.linspace(float(mel_low), float(mel_high), num_bins + 2, dtype=torch.float64)

    freqs = torch.arange(n_fft // 2 + 1, dtype=torch.float64) * fft_bin_width
    fft_mels = hz_to_mel(freqs)  # [257]

    banks = torch.zeros(num_bins, n_fft // 2 + 1, dtype=torch.float64)
    for b in range(num_bins):
        left, center, right = mel_points[b], mel_points[b + 1], mel_points[b + 2]
        up = (fft_mels - left) / (center - left)
        down = (right - fft_mels) / (right - center)
        banks[b] = torch.minimum(up, down).clamp_min(0.0)
    # Kaldi zeroes Nyquist bin in filterbank loop (`i < num_fft_bins`, num_fft_bins = N/2 = 256)
    banks[:, -1] = 0.0
    return banks.to(torch.float32)


@dataclass
class StreamLfrState:
    """Incremental PCM -> LFR(7, 6) streaming state matching C++ `SenseVoiceHipEncoder::StreamLfrState`."""

    prev_sample: float = 0.0
    started: bool = False
    pcm_tail: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.float32))
    mel_queue: List[torch.Tensor] = field(default_factory=list)


class KaldiLfrFrontend(nn.Module):
    """Bit-exact PyTorch implementation of C++ `SenseVoiceHipEncoder::extract_lfr_16k`."""

    window: torch.Tensor
    mel_banks: torch.Tensor
    cmvn_neg_mean: torch.Tensor
    cmvn_inv_std: torch.Tensor

    def __init__(
        self,
        window: Optional[torch.Tensor] = None,
        mel_banks: Optional[torch.Tensor] = None,
        cmvn_neg_mean: Optional[torch.Tensor] = None,
        cmvn_inv_std: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        win = build_kaldi_povey_window() if window is None else window.detach().float().clone()
        banks = build_kaldi_mel_banks() if mel_banks is None else mel_banks.detach().float().clone()
        neg_mean = torch.zeros(LFR_DIM, dtype=torch.float32) if cmvn_neg_mean is None else cmvn_neg_mean.detach().float().clone()
        inv_std = torch.ones(LFR_DIM, dtype=torch.float32) if cmvn_inv_std is None else cmvn_inv_std.detach().float().clone()

        if win.shape != (FRAME_LEN,):
            raise ValueError(f"frontend.window expected ({FRAME_LEN},), got {tuple(win.shape)}")
        if banks.shape != (NUM_MELS, FFT_BINS):
            raise ValueError(f"frontend.mel_banks expected ({NUM_MELS}, {FFT_BINS}), got {tuple(banks.shape)}")
        if neg_mean.shape != (LFR_DIM,) or inv_std.shape != (LFR_DIM,):
            raise ValueError(f"frontend.cmvn_* expected ({LFR_DIM},), got {tuple(neg_mean.shape)} / {tuple(inv_std.shape)}")

        self.register_buffer("window", win, persistent=True)
        self.register_buffer("mel_banks", banks, persistent=True)
        self.register_buffer("cmvn_neg_mean", neg_mean, persistent=True)
        self.register_buffer("cmvn_inv_std", inv_std, persistent=True)

    @classmethod
    def from_safetensors(cls, st_path: str | Path) -> "KaldiLfrFrontend":
        """Load exact `frontend.{window,mel_banks,cmvn_neg_mean,cmvn_inv_std}` from SenseVoice or Ear safetensors."""
        p = Path(st_path)
        if p.is_dir():
            p = p / "sensevoice_encoder_512.safetensors"
        with safetensors.safe_open(str(p), framework="pt", device="cpu") as f:
            window = f.get_tensor("frontend.window").float()
            mel_banks = f.get_tensor("frontend.mel_banks").float()
            cmvn_neg_mean = f.get_tensor("frontend.cmvn_neg_mean").float()
            cmvn_inv_std = f.get_tensor("frontend.cmvn_inv_std").float()
        return cls(
            window=window,
            mel_banks=mel_banks,
            cmvn_neg_mean=cmvn_neg_mean,
            cmvn_inv_std=cmvn_inv_std,
        )

    def export_tensors(self) -> Dict[str, torch.Tensor]:
        return {
            "frontend.window": self.window.detach().cpu().to(torch.float32).contiguous(),
            "frontend.mel_banks": self.mel_banks.detach().cpu().to(torch.float32).contiguous(),
            "frontend.cmvn_neg_mean": self.cmvn_neg_mean.detach().cpu().to(torch.float32).contiguous(),
            "frontend.cmvn_inv_std": self.cmvn_inv_std.detach().cpu().to(torch.float32).contiguous(),
        }

    @staticmethod
    def num_lfr_frames(num_samples: int) -> int:
        if num_samples < FRAME_LEN:
            return 0
        n_mels = (num_samples - FRAME_LEN) // FRAME_HOP + 1
        padded_mels = n_mels + LFR_LEFT_PAD
        if padded_mels < LFR_M:
            return 0
        return (padded_mels - LFR_M) // LFR_N + 1

    def forward(
        self,
        pcm_16k: torch.Tensor,
        pcm_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute Kaldi LFR(7, 6) + CMVN features.

        Args:
            pcm_16k: `[N]` or `[B, N]` float waveform at 16 kHz in `[-1, 1]`.
            pcm_lengths: optional `[B]` valid sample counts.

        Returns:
            If 1D input and `pcm_lengths is None`: returns `(lfr_560 [T_lfr, 560], None)`.
            If 2D input `[B, N]`: returns `(lfr_560 [B, T_lfr, 560], lfr_lengths [B] or None)`.
        """
        squeeze_batch = pcm_16k.dim() == 1
        if squeeze_batch:
            pcm = pcm_16k.unsqueeze(0)
        elif pcm_16k.dim() == 2:
            pcm = pcm_16k
        else:
            raise ValueError(f"Expected 1D or 2D pcm_16k, got shape {tuple(pcm_16k.shape)}")

        B, N = pcm.shape
        device = pcm.device
        win = self.window.to(device=device, dtype=torch.float32)
        banks = self.mel_banks.to(device=device, dtype=torch.float32)
        neg_mean = self.cmvn_neg_mean.to(device=device, dtype=torch.float32)
        inv_std = self.cmvn_inv_std.to(device=device, dtype=torch.float32)

        lfr_lengths: Optional[torch.Tensor] = None
        if pcm_lengths is not None:
            lfr_lengths = torch.tensor(
                [self.num_lfr_frames(int(L)) for L in pcm_lengths.tolist()],
                dtype=torch.long,
                device=device,
            )

        if N < FRAME_LEN:
            empty = torch.zeros((B, 0, LFR_DIM), dtype=torch.float32, device=device)
            return (empty.squeeze(0), None) if squeeze_batch else (empty, lfr_lengths)

        # [B, n_frames, 400] scaled to int16 amplitude range + per-frame DC removal
        frames = pcm.to(torch.float32).unfold(-1, FRAME_LEN, FRAME_HOP) * 32768.0
        centered = frames - frames.mean(dim=-1, keepdim=True)

        # Exact C++ streaming pre-emphasis continuity: frame m sample 0 uses frame m-1 centered[159] (0.0 at m=0)
        first_prev = F.pad(centered[:, :-1, FRAME_HOP - 1], (1, 0), value=0.0).unsqueeze(-1)
        pre_prev = torch.cat([first_prev, centered[:, :, :-1]], dim=-1)
        windowed = (centered - PREEMPH_COEFF * pre_prev) * win

        # 512-pt real FFT -> 257-bin power spectrum
        spec = torch.fft.rfft(windowed, n=FFT_LEN, dim=-1)
        power = spec.real.square() + spec.imag.square()

        # 80-bin Log-Mel
        mel_energy = torch.matmul(power, banks.t())
        log_mel = torch.log(torch.clamp(mel_energy, min=LOG_EPS))

        # Left-pad 3 copies of first Mel frame -> LFR(m=7, n=6)
        pad3 = log_mel[:, 0:1, :].expand(B, LFR_LEFT_PAD, NUM_MELS)
        mels_padded = torch.cat([pad3, log_mel], dim=1)  # [B, n_frames + 3, 80]

        if mels_padded.shape[1] < LFR_M:
            empty = torch.zeros((B, 0, LFR_DIM), dtype=torch.float32, device=device)
            return (empty.squeeze(0), None) if squeeze_batch else (empty, lfr_lengths)

        # unfold dim=1 produces [B, T_lfr, 80, 7] -> transpose to [B, T_lfr, 7, 80] -> flatten to [B, T_lfr, 560]
        raw_560 = mels_padded.unfold(1, LFR_M, LFR_N).transpose(-1, -2).reshape(B, -1, LFR_DIM)
        lfr_560 = (raw_560 + neg_mean) * inv_std

        if lfr_lengths is not None:
            T_lfr = lfr_560.shape[1]
            mask = torch.arange(T_lfr, device=device).unsqueeze(0) < lfr_lengths.unsqueeze(1)
            lfr_560 = lfr_560 * mask.unsqueeze(-1).to(lfr_560.dtype)

        if squeeze_batch:
            return lfr_560.squeeze(0), None
        return lfr_560, lfr_lengths

    def extract_lfr(self, pcm_16k: torch.Tensor) -> torch.Tensor:
        """Convenience single-tensor `[N]` -> `[T_lfr, 560]` or `[B, N]` -> `[B, T_lfr, 560]`."""
        lfr, _ = self.forward(pcm_16k)
        return lfr

    def push_pcm_incremental(self, state: StreamLfrState, pcm_chunk_16k: torch.Tensor) -> torch.Tensor:
        """Stateful incremental PCM -> LFR(7, 6) matching `SenseVoiceHipEncoder::push_pcm_incremental`."""
        chunk = pcm_chunk_16k.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        if chunk.numel() == 0:
            return torch.zeros((0, LFR_DIM), dtype=torch.float32)

        state.pcm_tail = torch.cat([state.pcm_tail, chunk], dim=0) if state.pcm_tail.numel() > 0 else chunk
        win = self.window.detach().cpu().float()
        banks_t = self.mel_banks.detach().cpu().float().t()
        neg_mean = self.cmvn_neg_mean.detach().cpu().float()
        inv_std = self.cmvn_inv_std.detach().cpu().float()

        pos = 0
        total = int(state.pcm_tail.numel())
        while pos + FRAME_LEN <= total:
            src = state.pcm_tail[pos : pos + FRAME_LEN] * 32768.0
            centered = src - src.mean()
            pre = torch.empty_like(centered)
            pre[0] = centered[0] - PREEMPH_COEFF * state.prev_sample
            pre[1:] = centered[1:] - PREEMPH_COEFF * centered[:-1]
            state.prev_sample = float(centered[FRAME_HOP - 1].item())

            windowed = pre * win
            spec = torch.fft.rfft(windowed, n=FFT_LEN)
            power = spec.real.square() + spec.imag.square()
            mel = torch.log(torch.clamp(power @ banks_t, min=LOG_EPS))

            if not state.started:
                for _ in range(LFR_LEFT_PAD):
                    state.mel_queue.append(mel)
                state.started = True
            state.mel_queue.append(mel)
            pos += FRAME_HOP

        if pos > 0:
            state.pcm_tail = state.pcm_tail[pos:].clone()

        out_frames: List[torch.Tensor] = []
        consumed = 0
        while consumed + LFR_M <= len(state.mel_queue):
            raw_560 = torch.stack(state.mel_queue[consumed : consumed + LFR_M], dim=0).reshape(LFR_DIM)
            out_frames.append((raw_560 + neg_mean) * inv_std)
            consumed += LFR_N
        if consumed > 0:
            del state.mel_queue[:consumed]

        if not out_frames:
            return torch.zeros((0, LFR_DIM), dtype=torch.float32)
        return torch.stack(out_frames, dim=0)
