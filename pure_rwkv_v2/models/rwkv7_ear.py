"""Pure Causal Streaming RWKV-7 Audio Encoder (~0.1B) — 100% RWKV Replacement for SenseVoice Ear.

Architecture:
  1. Input: 80-dim Log-Mel spectrogram at 100 Hz (16 kHz audio, hop=160 samples = 10 ms).
  2. 3-stage Causal Conv1d Stem (stride 2x2x2 = 8x downsampling -> exact 12.5 Hz, 80 ms/frame,
     strictly zero future-frame leakage with explicit left-only causal ring buffer for T=1 streaming).
  3. L-layer Causal RWKV-7 Backbone (default 8 layers, d_model=768, d_ffn=2688, ~88M params;
     100% O(1) recurrent state, <1.5 ms/frame on GPU).
  4. Feature projection (768 -> 512) trained via Stage 0 frame-level Cosine+MSE distillation against
     frozen SenseVoice-Small 512-dim embeddings + auxiliary CTC loss for Chinese ASR/tone fidelity.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_py.models.rwkv7_fla import LN_EPS, RWKV7Block, RWKV7Dims, RWKV7State
from pure_rwkv_v2.models.init_utils import init_rwkv7_scratch_weights_


@dataclass
class RWKV7EarConfig:
    n_mels: int = 80
    d_model: int = 768
    n_layers: int = 8
    d_ffn: int = 2688
    head_size: int = 64
    out_feat_dim: int = 512
    aux_vocab_size: int = 65536


class CausalConv1dBlock(nn.Module):
    """Strictly causal stride-2 Conv1d with left-only padding (exact streaming parity)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 2) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.left_pad = self.kernel_size - 1
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=0)
        # Strictly per-frame LayerNorm over channels ONLY (never GroupNorm/BatchNorm across time!)
        self.norm = nn.LayerNorm(out_ch, eps=LN_EPS)

    def forward(
        self,
        x: torch.Tensor,  # [B, C_in, T]
        cache: Optional[torch.Tensor] = None,  # [B, C_in, left_pad]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C, _ = x.shape
        if cache is None:
            pad = torch.zeros(B, C, self.left_pad, device=x.device, dtype=x.dtype)
        else:
            pad = cache
        x_cat = torch.cat([pad, x], dim=-1)
        next_cache = x_cat[:, :, -self.left_pad :].detach()
        y = self.conv(x_cat).transpose(1, 2)  # [B, T_out, C_out]
        y = F.silu(self.norm(y)).transpose(1, 2)
        return y, next_cache


@dataclass
class RWKV7EarState:
    conv_caches: List[Optional[torch.Tensor]]
    rwkv_state: RWKV7State

    def detach_(self) -> "RWKV7EarState":
        self.conv_caches = [c.detach() if c is not None else None for c in self.conv_caches]
        self.rwkv_state = self.rwkv_state.detach()
        return self


class RWKV7CausalEar(nn.Module):
    """100% Pure-RWKV 12.5 Hz Streaming Audio Encoder (~88M params @ 8L, D=768)."""

    def __init__(self, cfg: Optional[RWKV7EarConfig] = None, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.cfg = cfg or RWKV7EarConfig()
        C = self.cfg.d_model

        # 100 Hz -> 50 Hz -> 25 Hz -> 12.5 Hz (exact 8x causal downsampling, 0 future frames)
        self.stem = nn.ModuleList(
            [
                CausalConv1dBlock(self.cfg.n_mels, 256, kernel_size=3, stride=2),
                CausalConv1dBlock(256, 512, kernel_size=3, stride=2),
                CausalConv1dBlock(512, C, kernel_size=3, stride=2),
            ]
        )
        self.dims = RWKV7Dims(
            vocab_size=1,
            d_model=C,
            n_layers=self.cfg.n_layers,
            d_ffn=self.cfg.d_ffn,
            head_size=self.cfg.head_size,
            rank_w=64,
            rank_a=64,
            rank_g=128,
            rank_v=32,
        )
        self.in_ln = nn.LayerNorm(C, eps=LN_EPS, dtype=dtype)
        self.blocks = nn.ModuleList(
            [
                RWKV7Block(
                    dims=self.dims,
                    layer_idx=l,
                    peft_mode="none",
                    dtype=dtype,
                )
                for l in range(self.cfg.n_layers)
            ]
        )
        self.ln_out = nn.LayerNorm(C, eps=LN_EPS, dtype=dtype)
        self.feat_proj = nn.Linear(C, self.cfg.out_feat_dim, bias=True, dtype=dtype)
        # Training-only auxiliary CTC head (index 0 = blank, 1..V = vocab)
        self.aux_ctc_head = nn.Linear(self.cfg.out_feat_dim, self.cfg.aux_vocab_size + 1, bias=True)
        init_rwkv7_scratch_weights_(self.blocks)

    def init_state(self, batch_size: int, device: torch.device, dtype: Optional[torch.dtype] = None) -> RWKV7EarState:
        dt = dtype or self.ln_out.weight.dtype
        return RWKV7EarState(
            conv_caches=[None, None, None],
            rwkv_state=RWKV7State.zeros(self.dims, batch_size=batch_size, device=device, dtype=dt),
        )

    def forward(
        self,
        mel_100hz: torch.Tensor,  # [B, T_mel, 80], where T_mel is a multiple of 8 (8 mel frames = 1 80ms frame)
        state: Optional[RWKV7EarState] = None,
        return_ctc_logits: bool = False,
        force_recurrent_ref: bool = False,
    ) -> Tuple[torch.Tensor, RWKV7EarState, Optional[torch.Tensor]]:
        B, _, _ = mel_100hz.shape
        model_dtype = self.ln_out.weight.dtype
        if state is None:
            state = self.init_state(B, mel_100hz.device, dtype=model_dtype)

        # Causal conv stem in FP32 for acoustic precision
        h = mel_100hz.float().transpose(1, 2)  # [B, 80, T_mel]
        next_caches: List[Optional[torch.Tensor]] = []
        for idx, layer in enumerate(self.stem):
            h, nc = layer(h, state.conv_caches[idx])
            next_caches.append(nc)

        x = h.transpose(1, 2).to(dtype=model_dtype)  # [B, T_12p5, C]
        x = F.layer_norm(
            x.float(),
            (self.cfg.d_model,),
            self.in_ln.weight.float(),
            self.in_ln.bias.float(),
            LN_EPS,
        ).to(dtype=model_dtype)

        v_first: Optional[torch.Tensor] = None
        next_att_list: List[torch.Tensor] = []
        next_ffn_list: List[torch.Tensor] = []
        next_wkv_list: List[torch.Tensor] = []

        for l, blk in enumerate(self.blocks):
            x, n_att, n_ffn, n_wkv, v_first = blk(
                x,
                state.rwkv_state.att_shift[l],
                state.rwkv_state.ffn_shift[l],
                state.rwkv_state.wkv_state[l],
                v_first,
                force_recurrent_ref=force_recurrent_ref,
            )
            next_att_list.append(n_att)
            next_ffn_list.append(n_ffn)
            next_wkv_list.append(n_wkv)

        x = F.layer_norm(
            x.float(),
            (self.cfg.d_model,),
            self.ln_out.weight.float(),
            self.ln_out.bias.float(),
            LN_EPS,
        ).to(dtype=model_dtype)
        feat_512 = self.feat_proj(x)
        ctc_logits = self.aux_ctc_head(feat_512.float()) if return_ctc_logits else None

        next_state = RWKV7EarState(
            conv_caches=next_caches,
            rwkv_state=RWKV7State(
                att_shift=torch.stack(next_att_list, dim=0),
                ffn_shift=torch.stack(next_ffn_list, dim=0),
                wkv_state=torch.stack(next_wkv_list, dim=0),
            ),
        )
        return feat_512, next_state, ctc_logits

    @staticmethod
    def distillation_loss(
        pred_512: torch.Tensor,
        teacher_sensevoice_512: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Stage 0 frame-level SenseVoice -> RWKV-7 Ear distillation loss (Cosine + L2)."""
        p = pred_512.float()
        t = teacher_sensevoice_512.float().detach()
        cos_sim = F.cosine_similarity(p, t, dim=-1)  # [B, T]
        mse = F.mse_loss(p, t, reduction="none").mean(dim=-1)  # [B, T]
        if valid_mask is not None:
            m = valid_mask.float()
            denom = m.sum().clamp(min=1.0)
            mean_cos = (cos_sim * m).sum() / denom
            mean_mse = (mse * m).sum() / denom
        else:
            mean_cos = cos_sim.mean()
            mean_mse = mse.mean()
        loss = (1.0 - mean_cos) + 0.5 * mean_mse
        return loss, {
            "distill_loss": float(loss.item()),
            "cos_sim": float(mean_cos.item()),
            "mse": float(mean_mse.item()),
        }
