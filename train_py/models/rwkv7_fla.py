"""Bit-exact BlinkDL RWKV-7 G1 PyTorch Backbone with FLA chunk_rwkv7, Stateful TBPTT & Mergeable LoRA/MiSS.

Matches `rwkv_lightning_cuda` (`cpp/src/lightning_thinker_engine.cu` & `rwkv_mimi_talker.cu`) bit-for-bit:
  1. Keeps `emb.weight` RAW (unfolded) and applies `blocks.0.ln0` explicitly after modality fusion.
  2. Uses exact RWKV-7 G1 decay (`rwkv7_statepassing_clampw.cu` lines 15, 33-36):
         log_w = -exp(-0.5) * sigmoid(raw_w)   <=>   w = exp(-0.6065306597126334 * sigmoid(raw_w))
     and `kk` normalization (`eps=1e-12`) + per-head `GroupNorm` (`num_groups=H, eps=64e-5`).
  3. Dispatches to `fla.ops.rwkv7.chunk_rwkv7` Triton chunkwise parallel kernel on CUDA (4x RTX 4090),
     with an exact FP32 recurrent fallback (`recurrent_rwkv7_exact`) for CPU parity tests and T=1 checks.
  4. Carries `RWKV7State(att_shift, ffn_shift, wkv_state)` across TBPTT windows with per-lane `reset_mask`
     so multi-minute multi-turn conversations maintain true long-horizon RWKV-7 memory.
  5. Supports mergeable LoRA / MiSS (`r=64, alpha=128`) on all 6 linear projections per block plus
     isolated trainable control token rows `[65530:65536]` on `emb` and `head`, exporting cleanly back to
     a 100% standard BF16 BlinkDL `.pth` file for zero-overhead C++ inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_fla_chunk_rwkv7 = None
_fla_import_attempted = False


def _get_fla_chunk_rwkv7():
    """Lazy-loads `fla.ops.rwkv7.chunk_rwkv7` after `os.fork()` so Pre-CUDA Zygote stays CUDA-uninitialized."""
    global _fla_chunk_rwkv7, _fla_import_attempted
    if not _fla_import_attempted:
        _fla_import_attempted = True
        try:
            from fla.ops.rwkv7 import chunk_rwkv7 as _fn

            _fla_chunk_rwkv7 = _fn
        except Exception:  # pragma: no cover - optional on non-CUDA verification hosts
            _fla_chunk_rwkv7 = None
    return _fla_chunk_rwkv7

HEAD_SIZE = 64
LN_EPS = 1.0e-5
GN_EPS = 64.0e-5

CONTROL_TOKEN_START = 65530
NUM_CONTROL_TOKENS = 6
VOCAB_SIZE_DEFAULT = 65536

TOKEN_DUPLEX_SIL = 65530
TOKEN_AGENT_BOS = 65531
TOKEN_AGENT_EOS = 65532
TOKEN_TOOL_PAD = 65533
TOKEN_TOOL_BOS = 65534
TOKEN_TOOL_EOS = 65535


@dataclass
class RWKV7Dims:
    vocab_size: int
    d_model: int
    n_layers: int
    d_ffn: int
    head_size: int = HEAD_SIZE
    rank_w: int = 64
    rank_a: int = 64
    rank_g: int = 128
    rank_v: int = 32

    @property
    def n_heads(self) -> int:
        return self.d_model // self.head_size


@dataclass
class RWKV7State:
    """Recurrent state carried across Stateful TBPTT windows `[B, T]`."""

    att_shift: torch.Tensor  # [L, B, C] (model dtype)
    ffn_shift: torch.Tensor  # [L, B, C] (model dtype)
    wkv_state: torch.Tensor  # [L, B, H, N, N] (always FP32!)

    @classmethod
    def zeros(
        cls,
        dims: RWKV7Dims,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "RWKV7State":
        return cls(
            att_shift=torch.zeros(dims.n_layers, batch_size, dims.d_model, device=device, dtype=dtype),
            ffn_shift=torch.zeros(dims.n_layers, batch_size, dims.d_model, device=device, dtype=dtype),
            wkv_state=torch.zeros(
                dims.n_layers,
                batch_size,
                dims.n_heads,
                dims.head_size,
                dims.head_size,
                device=device,
                dtype=torch.float32,
            ),
        )

    def detach(self) -> "RWKV7State":
        return RWKV7State(
            att_shift=self.att_shift.detach(),
            ffn_shift=self.ffn_shift.detach(),
            wkv_state=self.wkv_state.detach(),
        )

    def reset_lanes_(self, reset_mask: torch.Tensor) -> "RWKV7State":
        """Zeroes state ONLY for batch lanes where `reset_mask[b]` is True (`[B]` bool tensor)."""
        if reset_mask is None or not bool(reset_mask.any()):
            return self
        keep_3d = (~reset_mask).to(dtype=self.att_shift.dtype).view(1, -1, 1)
        keep_5d = (~reset_mask).to(dtype=torch.float32).view(1, -1, 1, 1, 1)
        self.att_shift = self.att_shift * keep_3d
        self.ffn_shift = self.ffn_shift * keep_3d
        self.wkv_state = self.wkv_state * keep_5d
        return self


def recurrent_rwkv7_exact(
    r: torch.Tensor,
    log_w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact FP32 step-by-step RWKV-7 generalized delta rule matching `rwkv_lightning_cuda`.

    Shapes:
      r, log_w, k, v, a, b: `[B, T, H, N]` (`N = 64`), where:
        - `a = -kk` (`neg_kk` in C++ `ops.cu`)
        - `b = kk * alpha` (`kka` in C++ `ops.cu`)
        - `log_w = -softplus(-raw_w) - 0.5` (`<= -0.5`)
      initial_state: `[B, H, N, N]` in FP32 (layout matching FLA `[B, H, K_dim, V_dim]` or C++ transposed).
        Here we use `S[b, h, k_idx, v_idx]` matching `fla.ops.rwkv7.chunk_rwkv7(..., head_first=False)`:
            S_t = S_{t-1} * exp(log_w_t)[:, None] + a_t[:, None] * (S_{t-1}^T @ a_hat)?
        Let's match the exact RWKV-7 matrix recurrence from BlinkDL & `fla.ops.rwkv7`:
            Let column state in C++ be `state_cpp[v_i, k_j]` where `y[v_i] = sum_j state_cpp[v_i, j] * r[j]`:
                sa[v_i] = sum_j state_cpp[v_i, j] * neg_kk[j]
                state_cpp[v_i, j] = state_cpp[v_i, j] * w[j] + sa[v_i] * kka[j] + v[v_i] * k[j]
            In FLA layout `S[k_j, v_i] = state_cpp[v_i, k_j]^T`:
                sa[v_i] = sum_j neg_kk[j] * S[j, v_i]      -> (a[:, :, :, None] * S).sum(dim=-2)
                S[j, v_i] = S[j, v_i] * w[j, None] + b[j, None] * sa[None, v_i] + k[j, None] * v[None, v_i]
                y[v_i] = sum_j r[j] * S[j, v_i]            -> (r[:, :, :, None] * S).sum(dim=-2)
    """
    B, T, H, N = r.shape
    orig_dtype = r.dtype
    rf = r.float()
    wf = torch.exp(log_w.float())
    kf = k.float()
    vf = v.float()
    af = a.float()
    bf = b.float()

    if initial_state is None:
        state = torch.zeros(B, H, N, N, device=r.device, dtype=torch.float32)
    else:
        state = initial_state.float().clone()

    outs: List[torch.Tensor] = []
    for t in range(T):
        rt = rf[:, t]  # [B, H, N]
        wt = wf[:, t]  # [B, H, N]
        kt = kf[:, t]  # [B, H, N]
        vt = vf[:, t]  # [B, H, N]
        at = af[:, t]  # [B, H, N] (-kk)
        bt = bf[:, t]  # [B, H, N] (kk * alpha)

        # sa: [B, H, N_v] = sum_{k} at[k] * state[k, v]
        sa = torch.einsum("bhk,bhkv->bhv", at, state)
        state = (
            state * wt.unsqueeze(-1)
            + torch.einsum("bhk,bhv->bhkv", bt, sa)
            + torch.einsum("bhk,bhv->bhkv", kt, vt)
        )
        yt = torch.einsum("bhk,bhkv->bhv", rt, state)
        outs.append(yt)

    out = torch.stack(outs, dim=1).to(dtype=orig_dtype)
    return out, (state if output_final_state else None)


def rwkv7_wkv_dispatch(
    r: torch.Tensor,
    log_w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    force_recurrent_ref: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Dispatches to Triton `fla.ops.rwkv7.chunk_rwkv7` on CUDA or exact FP32 recurrent fallback."""
    if (
        not force_recurrent_ref
        and r.is_cuda
        and r.dtype in (torch.bfloat16, torch.float16)
    ):
        fla_fn = _get_fla_chunk_rwkv7()
        if fla_fn is not None:
            out, final_state = fla_fn(
                r=r,
                w=log_w,
                k=k,
                v=v,
                a=a,
                b=b,
                scale=1.0,
                initial_state=initial_state,
                output_final_state=output_final_state,
            )
            return out, final_state
    return recurrent_rwkv7_exact(
        r=r,
        log_w=log_w,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state=initial_state,
        output_final_state=output_final_state,
    )


class MergeableLinear(nn.Module):
    """Linear projection without bias supporting frozen base + mergeable LoRA or MiSS adapter."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        peft_mode: str = "none",  # "none" | "lora" | "miss"
        rank: int = 64,
        alpha: float = 128.0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.peft_mode = peft_mode
        self.rank = rank
        self.alpha = alpha
        self.scale = (alpha / float(rank)) if rank > 0 else 1.0

        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))
        if peft_mode == "lora":
            self.weight.requires_grad_(False)
            self.lora_A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        elif peft_mode == "miss":
            # MiSS shard-sum adapter matching rwkv_lightning `miss_D [out, rank]`:
            # splits input x into `in // rank` blocks of size `rank`, sums them, and projects via `miss_D`.
            if in_features % rank != 0:
                raise ValueError(f"MiSS requires in_features ({in_features}) divisible by rank ({rank})")
            self.weight.requires_grad_(False)
            self.miss_D = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))
        elif peft_mode != "none":
            raise ValueError(f"Unknown peft_mode: {peft_mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight.to(dtype=x.dtype))
        if self.peft_mode == "lora":
            xa = F.linear(x, self.lora_A.to(dtype=x.dtype))
            y = y + F.linear(xa, self.lora_B.to(dtype=x.dtype)) * self.scale
        elif self.peft_mode == "miss":
            shards = x.view(*x.shape[:-1], self.in_features // self.rank, self.rank).sum(dim=-2)
            y = y + F.linear(shards, self.miss_D.to(dtype=x.dtype)) * self.scale
        return y

    @torch.no_grad()
    def merged_weight(self, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Folds LoRA or MiSS delta directly into `weight [out, in]` for zero-overhead C++ `.pth` export."""
        w = self.weight.detach().float()
        if self.peft_mode == "lora":
            delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scale
            w = w + delta
        elif self.peft_mode == "miss":
            # Repeating `miss_D [out, rank]` across `in // rank` blocks equals exact dense matrix equivalent!
            repeats = self.in_features // self.rank
            delta = self.miss_D.detach().float().repeat(1, repeats) * self.scale
            w = w + delta
        return w.to(dtype=out_dtype).contiguous()


class RWKV7TimeMix(nn.Module):
    """RWKV-7 G1 TimeMix (`att.*`) matching `block_forward.cu` and `ops.cu`."""

    def __init__(
        self,
        dims: RWKV7Dims,
        layer_idx: int,
        peft_mode: str = "none",
        peft_rank: int = 64,
        peft_alpha: float = 128.0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dims = dims
        self.layer_idx = layer_idx
        C = dims.d_model
        H = dims.n_heads
        N = dims.head_size

        self.x_r = nn.Parameter(torch.zeros(C, dtype=dtype))
        self.x_w = nn.Parameter(torch.zeros(C, dtype=dtype))
        self.x_k = nn.Parameter(torch.zeros(C, dtype=dtype))
        self.x_v = nn.Parameter(torch.zeros(C, dtype=dtype))
        self.x_a = nn.Parameter(torch.zeros(C, dtype=dtype))
        self.x_g = nn.Parameter(torch.zeros(C, dtype=dtype))

        self.w0 = nn.Parameter(torch.zeros(C, dtype=dtype))
        self.w1 = nn.Parameter(torch.zeros(C, dims.rank_w, dtype=dtype))
        self.w2 = nn.Parameter(torch.zeros(dims.rank_w, C, dtype=dtype))

        self.a0 = nn.Parameter(torch.zeros(C, dtype=dtype))
        self.a1 = nn.Parameter(torch.zeros(C, dims.rank_a, dtype=dtype))
        self.a2 = nn.Parameter(torch.zeros(dims.rank_a, C, dtype=dtype))

        if layer_idx > 0:
            self.v0 = nn.Parameter(torch.zeros(C, dtype=dtype))
            self.v1 = nn.Parameter(torch.zeros(C, dims.rank_v, dtype=dtype))
            self.v2 = nn.Parameter(torch.zeros(dims.rank_v, C, dtype=dtype))

        self.g1 = nn.Parameter(torch.zeros(C, dims.rank_g, dtype=dtype))
        self.g2 = nn.Parameter(torch.zeros(dims.rank_g, C, dtype=dtype))

        self.k_k = nn.Parameter(torch.ones(C, dtype=dtype))
        self.k_a = nn.Parameter(torch.ones(C, dtype=dtype))
        self.r_k = nn.Parameter(torch.zeros(H, N, dtype=dtype))

        self.receptance = MergeableLinear(C, C, peft_mode=peft_mode, rank=peft_rank, alpha=peft_alpha, dtype=dtype)
        self.key = MergeableLinear(C, C, peft_mode=peft_mode, rank=peft_rank, alpha=peft_alpha, dtype=dtype)
        self.value = MergeableLinear(C, C, peft_mode=peft_mode, rank=peft_rank, alpha=peft_alpha, dtype=dtype)
        self.output = MergeableLinear(C, C, peft_mode=peft_mode, rank=peft_rank, alpha=peft_alpha, dtype=dtype)

        self.ln_x = nn.GroupNorm(num_groups=H, num_channels=C, eps=GN_EPS, affine=True, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,  # [B, T, C] (already passed through ln1)
        prev_shift: torch.Tensor,  # [B, C]
        initial_wkv: torch.Tensor,  # [B, H, N, N] FP32
        v_first: Optional[torch.Tensor],
        force_recurrent_ref: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        H = self.dims.n_heads
        N = self.dims.head_size

        # Token-shift (`mix6` in C++ `ops.cu`)
        x_prev = torch.cat([prev_shift.unsqueeze(1), x[:, :-1, :]], dim=1)
        next_shift = x[:, -1, :]
        xx = x_prev - x

        xr = x + xx * self.x_r.to(x.dtype)
        xw = x + xx * self.x_w.to(x.dtype)
        xk = x + xx * self.x_k.to(x.dtype)
        xv = x + xx * self.x_v.to(x.dtype)
        xa = x + xx * self.x_a.to(x.dtype)
        xg = x + xx * self.x_g.to(x.dtype)

        r = self.receptance(xr)
        # C++ `block_forward.cu` lines 205-210: `w1` is `[C, rank_w]`, non-transposed matmul `xw @ w1`
        raw_w = self.w0.to(x.dtype) + (torch.tanh(xw @ self.w1.to(x.dtype)) @ self.w2.to(x.dtype))
        k = self.key(xk)
        v_base = self.value(xv)

        if self.layer_idx == 0:
            v_first = v_base
            v = v_base
        else:
            assert v_first is not None
            v_gate = torch.sigmoid(self.v0.to(x.dtype) + (xv @ self.v1.to(x.dtype)) @ self.v2.to(x.dtype))
            v = v_base + (v_first - v_base) * v_gate

        a = torch.sigmoid(self.a0.to(x.dtype) + (xa @ self.a1.to(x.dtype)) @ self.a2.to(x.dtype))
        g = torch.sigmoid(xg @ self.g1.to(x.dtype)) @ self.g2.to(x.dtype)

        # `kk` kernel in C++ `ops.cu` lines 183-198 (L2 norm per 64-dim head with clamp 1e-12)
        kk = (k * self.k_k.to(x.dtype)).view(B, T, H, N)
        kk_norm = F.normalize(kk.float(), p=2.0, dim=-1, eps=1e-12).to(x.dtype)
        k_mod = (k * (1.0 + (a - 1.0) * self.k_a.to(x.dtype))).view(B, T, H, N)

        neg_kk = -kk_norm
        kka = kk_norm * a.view(B, T, H, N)
        # Exact RWKV-7 G1 log-decay (`w = exp(-exp(-0.5) * sigmoid(raw_w))` => `log_w = -0.6065306597126334 * sigmoid(raw_w)`)
        log_w = (-0.6065306597126334 * torch.sigmoid(raw_w.float())).to(x.dtype).view(B, T, H, N)

        wkv_y, final_wkv = rwkv7_wkv_dispatch(
            r=r.view(B, T, H, N),
            log_w=log_w,
            k=k_mod,
            v=v.view(B, T, H, N),
            a=neg_kk,
            b=kka,
            initial_state=initial_wkv,
            output_final_state=True,
            force_recurrent_ref=force_recurrent_ref,
        )
        assert final_wkv is not None

        # `post` kernel in C++ `ops.cu` lines 199-229: GroupNorm(eps=64e-5) + (r * k_mod * r_k).sum(-1) * v
        gn = F.group_norm(
            wkv_y.reshape(B * T, C).float(),
            num_groups=H,
            weight=self.ln_x.weight.float(),
            bias=self.ln_x.bias.float(),
            eps=GN_EPS,
        ).to(x.dtype).view(B, T, C)

        rkv_bonus = (
            (r.view(B, T, H, N) * k_mod * self.r_k.to(x.dtype).view(1, 1, H, N)).sum(dim=-1, keepdim=True)
            * v.view(B, T, H, N)
        ).view(B, T, C)

        att_out = self.output((gn + rkv_bonus) * g)
        return att_out, next_shift, final_wkv, v_first


class RWKV7ChannelMix(nn.Module):
    """RWKV-7 G1 ChannelMix (`ffn.*`) with ReLU^2 activation."""

    def __init__(
        self,
        dims: RWKV7Dims,
        peft_mode: str = "none",
        peft_rank: int = 64,
        peft_alpha: float = 128.0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        C = dims.d_model
        F_dim = dims.d_ffn
        self.x_k = nn.Parameter(torch.zeros(C, dtype=dtype))
        self.key = MergeableLinear(C, F_dim, peft_mode=peft_mode, rank=peft_rank, alpha=peft_alpha, dtype=dtype)
        self.value = MergeableLinear(F_dim, C, peft_mode=peft_mode, rank=peft_rank, alpha=peft_alpha, dtype=dtype)

    def forward(self, x: torch.Tensor, prev_shift: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_prev = torch.cat([prev_shift.unsqueeze(1), x[:, :-1, :]], dim=1)
        next_shift = x[:, -1, :]
        xk = x + (x_prev - x) * self.x_k.to(x.dtype)
        hid = torch.relu(self.key(xk))
        out = self.value(hid * hid)
        return out, next_shift


class RWKV7Block(nn.Module):
    """Single RWKV-7 G1 block (`blocks.{l}`). Block 0 holds unfolded `ln0`."""

    def __init__(
        self,
        dims: RWKV7Dims,
        layer_idx: int,
        peft_mode: str = "none",
        peft_rank: int = 64,
        peft_alpha: float = 128.0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        if layer_idx == 0:
            self.ln0 = nn.LayerNorm(dims.d_model, eps=LN_EPS, dtype=dtype)
        self.ln1 = nn.LayerNorm(dims.d_model, eps=LN_EPS, dtype=dtype)
        self.ln2 = nn.LayerNorm(dims.d_model, eps=LN_EPS, dtype=dtype)
        self.att = RWKV7TimeMix(
            dims=dims,
            layer_idx=layer_idx,
            peft_mode=peft_mode,
            peft_rank=peft_rank,
            peft_alpha=peft_alpha,
            dtype=dtype,
        )
        self.ffn = RWKV7ChannelMix(
            dims=dims,
            peft_mode=peft_mode,
            peft_rank=peft_rank,
            peft_alpha=peft_alpha,
            dtype=dtype,
        )

    def forward(
        self,
        x: torch.Tensor,
        att_shift: torch.Tensor,
        ffn_shift: torch.Tensor,
        wkv_state: torch.Tensor,
        v_first: Optional[torch.Tensor],
        force_recurrent_ref: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ln1_x = F.layer_norm(x.float(), (x.shape[-1],), self.ln1.weight.float(), self.ln1.bias.float(), LN_EPS).to(
            x.dtype
        )
        att_out, next_att_shift, next_wkv, v_first = self.att(
            ln1_x, att_shift, wkv_state, v_first, force_recurrent_ref=force_recurrent_ref
        )
        x = x + att_out
        ln2_x = F.layer_norm(x.float(), (x.shape[-1],), self.ln2.weight.float(), self.ln2.bias.float(), LN_EPS).to(
            x.dtype
        )
        ffn_out, next_ffn_shift = self.ffn(ln2_x, ffn_shift)
        x = x + ffn_out
        return x, next_att_shift, next_ffn_shift, next_wkv, v_first


class RWKV7Backbone(nn.Module):
    """Complete BlinkDL RWKV-7 G1 Backbone supporting unfolded `ln0`, PEFT & full-param modes."""

    def __init__(
        self,
        dims: RWKV7Dims,
        peft_mode: str = "none",  # "none" (full-param) | "lora" | "miss"
        peft_rank: int = 64,
        peft_alpha: float = 128.0,
        train_control_tokens_only: bool = False,
        gradient_checkpointing: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dims = dims
        self.peft_mode = peft_mode
        self.peft_rank = peft_rank
        self.peft_alpha = peft_alpha
        self.train_control_tokens_only = train_control_tokens_only
        self.gradient_checkpointing = gradient_checkpointing

        self.emb = nn.Embedding(dims.vocab_size, dims.d_model, dtype=dtype)
        self.blocks = nn.ModuleList(
            [
                RWKV7Block(
                    dims=dims,
                    layer_idx=l,
                    peft_mode=peft_mode,
                    peft_rank=peft_rank,
                    peft_alpha=peft_alpha,
                    dtype=dtype,
                )
                for l in range(dims.n_layers)
            ]
        )
        self.ln_out = nn.LayerNorm(dims.d_model, eps=LN_EPS, dtype=dtype)
        self.head = nn.Linear(dims.d_model, dims.vocab_size, bias=False, dtype=dtype)
        self.register_buffer("homophonic_head_bias", None, persistent=False)
        self.is_zero_trust_morphed: bool = False

        # Isolated FP32 trainable control rows [65530:65536] when base vocab [0:65530] must remain pristine!
        if train_control_tokens_only:
            self.emb.weight.requires_grad_(False)
            self.head.weight.requires_grad_(False)
            self.emb_control = nn.Parameter(torch.zeros(NUM_CONTROL_TOKENS, dims.d_model, dtype=torch.float32))
            self.head_control = nn.Parameter(torch.zeros(NUM_CONTROL_TOKENS, dims.d_model, dtype=torch.float32))
        else:
            self.register_parameter("emb_control", None)
            self.register_parameter("head_control", None)

        if peft_mode in ("lora", "miss"):
            self._freeze_non_peft_parameters()

    def set_homophonic_head_bias_(self, bias: torch.Tensor) -> None:
        """Enables Zero-Trust Homophonic Split-Token Mode (`-ln m(v)` Softmax partition compensation)."""
        self.homophonic_head_bias = bias.detach().float().contiguous()
        self.is_zero_trust_morphed = True
        # In Zero-Trust Morphed mode, control clones are cryptographically scattered across all 65,536 rows
        # (with zero control-ID mask in VRAM!), so disable `[65530:65536]` special-casing and train emb/head uniformly.
        if self.emb_control is not None:
            self.register_parameter("emb_control", None)
            self.register_parameter("head_control", None)
            self.train_control_tokens_only = False
        self.emb.weight.requires_grad_(True)
        self.head.weight.requires_grad_(True)

    def _freeze_non_peft_parameters(self) -> None:
        for name, param in self.named_parameters():
            if any(k in name for k in ("lora_A", "lora_B", "miss_D", "emb_control", "head_control")):
                param.requires_grad_(True)
            elif self.is_zero_trust_morphed and name in ("emb.weight", "head.weight"):
                param.requires_grad_(True)
            else:
                param.requires_grad_(False)

    def init_control_tokens_from_base_(self) -> None:
        """Initializes `[65530:65536]` control token embeddings at exact base `emb.weight` RMS."""
        with torch.no_grad():
            base_slice = self.emb.weight[:CONTROL_TOKEN_START].float()
            emb_rms = base_slice.pow(2).mean().sqrt().clamp(min=1e-4).item()
            head_slice = self.head.weight[:CONTROL_TOKEN_START].float()
            head_rms = head_slice.pow(2).mean().sqrt().clamp(min=1e-4).item()

            gen = torch.Generator(device="cpu").manual_seed(20261207)
            ctrl_e = torch.randn(NUM_CONTROL_TOKENS, self.dims.d_model, generator=gen) * emb_rms
            ctrl_h = torch.randn(NUM_CONTROL_TOKENS, self.dims.d_model, generator=gen) * (head_rms * 0.5)

            if self.emb_control is not None and self.head_control is not None:
                self.emb_control.copy_(ctrl_e.to(self.emb_control.device))
                self.head_control.copy_(ctrl_h.to(self.head_control.device))
            else:
                self.emb.weight[CONTROL_TOKEN_START : CONTROL_TOKEN_START + NUM_CONTROL_TOKENS].copy_(
                    ctrl_e.to(device=self.emb.weight.device, dtype=self.emb.weight.dtype)
                )
                self.head.weight[CONTROL_TOKEN_START : CONTROL_TOKEN_START + NUM_CONTROL_TOKENS].copy_(
                    ctrl_h.to(device=self.head.weight.device, dtype=self.head.weight.dtype)
                )

    def lookup_raw_emb(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Looks up UNFOLDED `emb.weight` with live gradient flow on control tokens `>= 65530`."""
        base_out = F.embedding(token_ids, self.emb.weight)
        if self.emb_control is None:
            return base_out
        is_ctrl = token_ids >= CONTROL_TOKEN_START
        if not bool(is_ctrl.any()):
            return base_out
        ctrl_idx = (token_ids - CONTROL_TOKEN_START).clamp(min=0, max=NUM_CONTROL_TOKENS - 1)
        ctrl_out = F.embedding(ctrl_idx, self.emb_control.to(dtype=base_out.dtype))
        return torch.where(is_ctrl.unsqueeze(-1), ctrl_out, base_out)

    def apply_ln0(self, raw_u: torch.Tensor) -> torch.Tensor:
        """Applies `blocks.0.ln0` in FP32 and casts back to model dtype (matches `modality_fusion.cuh`)."""
        ln0 = self.blocks[0].ln0
        return F.layer_norm(
            raw_u.float(),
            (self.dims.d_model,),
            ln0.weight.float(),
            ln0.bias.float(),
            LN_EPS,
        ).to(dtype=raw_u.dtype)

    def compute_logits(self, post_ln_hidden: torch.Tensor) -> torch.Tensor:
        """Computes `[B, T, V]` logits from `post-ln_out` hidden states with control-row / homophonic bias."""
        base_logits = F.linear(post_ln_hidden, self.head.weight.to(dtype=post_ln_hidden.dtype))
        if self.head_control is not None:
            ctrl_logits = F.linear(post_ln_hidden, self.head_control.to(dtype=post_ln_hidden.dtype))
            base_logits = torch.cat([base_logits[..., :CONTROL_TOKEN_START], ctrl_logits], dim=-1)
        if self.homophonic_head_bias is not None:
            return base_logits.float() + self.homophonic_head_bias.to(device=base_logits.device)
        return base_logits

    def forward_from_x0(
        self,
        x0: torch.Tensor,  # [B, T, C] (already normalized by blocks.0.ln0!)
        state: Optional[RWKV7State] = None,
        force_recurrent_ref: bool = False,
    ) -> Tuple[torch.Tensor, RWKV7State]:
        """Runs blocks `0..L-1` + `ln_out` from post-`ln0` input `x0`.

        Returns:
          `post_ln_hidden`: `[B, T, C]` (`post-ln_out`, identical to C++ `d_hidden_out` / `d_talker_hidden`!)
          `next_state`: `RWKV7State` ready for the next TBPTT window.
        """
        B, _, _ = x0.shape
        if state is None:
            state = RWKV7State.zeros(self.dims, B, device=x0.device, dtype=x0.dtype)

        x = x0
        v_first: Optional[torch.Tensor] = None
        next_att_shifts: List[torch.Tensor] = []
        next_ffn_shifts: List[torch.Tensor] = []
        next_wkvs: List[torch.Tensor] = []

        for l, blk in enumerate(self.blocks):
            if self.gradient_checkpointing and self.training and l > 0:
                assert v_first is not None

                def _ckpt_fn(
                    x_in: torch.Tensor,
                    a_sh: torch.Tensor,
                    f_sh: torch.Tensor,
                    w_st: torch.Tensor,
                    vf_in: torch.Tensor,
                    _blk: RWKV7Block = blk,
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                    xo, nas, nfs, nws, _ = _blk(
                        x_in, a_sh, f_sh, w_st, vf_in, force_recurrent_ref=force_recurrent_ref
                    )
                    return xo, nas, nfs, nws

                x, nas, nfs, nws = torch.utils.checkpoint.checkpoint(
                    _ckpt_fn,
                    x,
                    state.att_shift[l],
                    state.ffn_shift[l],
                    state.wkv_state[l],
                    v_first,
                    use_reentrant=False,
                )
            else:
                x, nas, nfs, nws, v_first = blk(
                    x,
                    state.att_shift[l],
                    state.ffn_shift[l],
                    state.wkv_state[l],
                    v_first,
                    force_recurrent_ref=force_recurrent_ref,
                )
            next_att_shifts.append(nas)
            next_ffn_shifts.append(nfs)
            next_wkvs.append(nws)

        post_ln = F.layer_norm(
            x.float(),
            (self.dims.d_model,),
            self.ln_out.weight.float(),
            self.ln_out.bias.float(),
            LN_EPS,
        ).to(dtype=x.dtype)

        next_state = RWKV7State(
            att_shift=torch.stack(next_att_shifts, dim=0),
            ffn_shift=torch.stack(next_ffn_shifts, dim=0),
            wkv_state=torch.stack(next_wkvs, dim=0),
        )
        return post_ln, next_state

    def forward_tokens(
        self,
        token_ids: torch.Tensor,
        state: Optional[RWKV7State] = None,
        force_recurrent_ref: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, RWKV7State]:
        """Standard language-model forward (`emb_raw -> ln0 -> blocks -> ln_out -> head`)."""
        raw_u = self.lookup_raw_emb(token_ids)
        x0 = self.apply_ln0(raw_u)
        post_ln, next_state = self.forward_from_x0(x0, state=state, force_recurrent_ref=force_recurrent_ref)
        logits = self.compute_logits(post_ln)
        return logits, post_ln, next_state

    @staticmethod
    def infer_dims_from_state_dict(sd: Dict[str, torch.Tensor]) -> RWKV7Dims:
        emb = sd["emb.weight"]
        vocab_size, d_model = int(emb.shape[0]), int(emb.shape[1])
        d_ffn = int(sd["blocks.0.ffn.key.weight"].shape[0])
        n_layers = 0
        while f"blocks.{n_layers}.ln1.weight" in sd:
            n_layers += 1
        rank_w = int(sd["blocks.0.att.w1"].shape[1])
        rank_a = int(sd["blocks.0.att.a1"].shape[1])
        rank_g = int(sd["blocks.0.att.g1"].shape[1])
        rank_v = int(sd["blocks.1.att.v1"].shape[1]) if n_layers > 1 and "blocks.1.att.v1" in sd else 32
        return RWKV7Dims(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            d_ffn=d_ffn,
            head_size=HEAD_SIZE,
            rank_w=rank_w,
            rank_a=rank_a,
            rank_g=rank_g,
            rank_v=rank_v,
        )

    @classmethod
    def from_blinkdl_pth(
        cls,
        pth_path: str | Path,
        peft_mode: str = "none",
        peft_rank: int = 64,
        peft_alpha: float = 128.0,
        train_control_tokens_only: bool = False,
        gradient_checkpointing: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        map_location: str | torch.device = "cpu",
        oracle_client=None,
        expected_role_tag: str = "",
        allow_local_plain_pth: bool = True,
    ) -> "RWKV7Backbone":
        from train_py.data.vault_io import load_model_state_dict_zero_trust

        sd = load_model_state_dict_zero_trust(
            pth_path,
            oracle_client=oracle_client,
            expected_role_tag=expected_role_tag,
            allow_local_plain_pth=allow_local_plain_pth,
        )
        if map_location != "cpu":
            sd = {k: v.to(map_location) for k, v in sd.items()}
        return cls.from_blinkdl_state_dict(
            sd,
            peft_mode=peft_mode,
            peft_rank=peft_rank,
            peft_alpha=peft_alpha,
            train_control_tokens_only=train_control_tokens_only,
            gradient_checkpointing=gradient_checkpointing,
            dtype=dtype,
        )

    @classmethod
    def from_blinkdl_state_dict(
        cls,
        sd: Dict[str, torch.Tensor],
        peft_mode: str = "none",
        peft_rank: int = 64,
        peft_alpha: float = 128.0,
        train_control_tokens_only: bool = False,
        gradient_checkpointing: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "RWKV7Backbone":
        dims = cls.infer_dims_from_state_dict(sd)
        model = cls(
            dims=dims,
            peft_mode=peft_mode,
            peft_rank=peft_rank,
            peft_alpha=peft_alpha,
            train_control_tokens_only=train_control_tokens_only,
            gradient_checkpointing=gradient_checkpointing,
            dtype=dtype,
        )
        # BlinkDL `.pth` stores 1D vectors either as `[C]` or `[1, 1, C]`; some g1d/g1m releases also carry
        # unused `blocks.0.att.{v0,v1,v2}` dummy tensors — stash and round-trip them on export!
        cleaned: Dict[str, torch.Tensor] = {}
        extra_b0_v: Dict[str, torch.Tensor] = {}
        zt_head_bias: Optional[torch.Tensor] = None
        zt_init_overlay: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k == "zt.homophonic_head_bias":
                zt_head_bias = v.detach().float()
                continue
            if k.startswith("zt_init."):
                zt_init_overlay[k[len("zt_init.") :]] = v.detach()
                continue
            if k in ("blocks.0.att.v0", "blocks.0.att.v1", "blocks.0.att.v2"):
                extra_b0_v[k] = v.to(dtype=torch.bfloat16).contiguous()
                continue
            t = v.to(dtype=dtype)
            if k.endswith((".x_r", ".x_w", ".x_k", ".x_v", ".x_a", ".x_g", ".w0", ".a0", ".v0", ".k_k", ".k_a")):
                t = t.reshape(-1)
            elif k.endswith(".r_k"):
                t = t.reshape(dims.n_heads, dims.head_size)
            cleaned[k] = t

        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        allowed_missing_prefixes = ("lora_A", "lora_B", "miss_D", "emb_control", "head_control")
        bad_missing = [m for m in missing if not m.endswith(allowed_missing_prefixes)]
        if bad_missing or unexpected:
            raise RuntimeError(f"RWKV7Backbone state_dict mismatch: missing={bad_missing}, unexpected={unexpected}")
        model._extra_block0_v = extra_b0_v  # type: ignore[attr-defined]
        model._zt_init_overlay = zt_init_overlay  # type: ignore[attr-defined]
        if zt_head_bias is not None:
            model.set_homophonic_head_bias_(zt_head_bias)
        elif train_control_tokens_only or float(model.emb.weight[CONTROL_TOKEN_START:].float().abs().max().item()) < 1e-6:
            model.init_control_tokens_from_base_()
        return model

    @torch.no_grad()
    def export_merged_blinkdl_state_dict(self) -> Dict[str, torch.Tensor]:
        """Exports a 100% standard BF16 contiguous BlinkDL `.pth` state_dict for C++ `rwkv_lightning_cuda`.

        - Keeps `blocks.0.ln0.{weight,bias}` unfolded!
        - Folds all LoRA/MiSS weights directly into `att.{receptance,key,value,output}.weight`
          and `ffn.{key,value}.weight`.
        - Patches `emb_control` and `head_control` directly into rows `[65530:65536]` of `emb.weight`
          and `head.weight`.
        """
        out: Dict[str, torch.Tensor] = {}

        emb_w = self.emb.weight.detach().float().clone()
        head_w = self.head.weight.detach().float().clone()
        if self.emb_control is not None:
            emb_w[CONTROL_TOKEN_START : CONTROL_TOKEN_START + NUM_CONTROL_TOKENS] = self.emb_control.detach().float()
        if self.head_control is not None:
            head_w[CONTROL_TOKEN_START : CONTROL_TOKEN_START + NUM_CONTROL_TOKENS] = self.head_control.detach().float()

        out["emb.weight"] = emb_w.to(torch.bfloat16).contiguous()

        for l, blk in enumerate(self.blocks):
            p = f"blocks.{l}."
            if l == 0:
                out[p + "ln0.weight"] = blk.ln0.weight.detach().to(torch.bfloat16).contiguous()
                out[p + "ln0.bias"] = blk.ln0.bias.detach().to(torch.bfloat16).contiguous()
            out[p + "ln1.weight"] = blk.ln1.weight.detach().to(torch.bfloat16).contiguous()
            out[p + "ln1.bias"] = blk.ln1.bias.detach().to(torch.bfloat16).contiguous()
            out[p + "ln2.weight"] = blk.ln2.weight.detach().to(torch.bfloat16).contiguous()
            out[p + "ln2.bias"] = blk.ln2.bias.detach().to(torch.bfloat16).contiguous()

            att = blk.att
            for vec_name in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "w0", "a0", "k_k", "k_a"):
                out[p + f"att.{vec_name}"] = getattr(att, vec_name).detach().view(1, 1, -1).to(torch.bfloat16).contiguous()
            for mat_name in ("w1", "w2", "a1", "a2", "g1", "g2", "r_k"):
                out[p + f"att.{mat_name}"] = getattr(att, mat_name).detach().to(torch.bfloat16).contiguous()
            if l > 0:
                out[p + "att.v0"] = att.v0.detach().view(1, 1, -1).to(torch.bfloat16).contiguous()
                out[p + "att.v1"] = att.v1.detach().to(torch.bfloat16).contiguous()
                out[p + "att.v2"] = att.v2.detach().to(torch.bfloat16).contiguous()
            else:
                for b0_k, b0_t in getattr(self, "_extra_block0_v", {}).items():
                    out[b0_k] = b0_t.to(torch.bfloat16).contiguous()

            out[p + "att.receptance.weight"] = att.receptance.merged_weight(torch.bfloat16)
            out[p + "att.key.weight"] = att.key.merged_weight(torch.bfloat16)
            out[p + "att.value.weight"] = att.value.merged_weight(torch.bfloat16)
            out[p + "att.output.weight"] = att.output.merged_weight(torch.bfloat16)
            out[p + "att.ln_x.weight"] = att.ln_x.weight.detach().to(torch.bfloat16).contiguous()
            out[p + "att.ln_x.bias"] = att.ln_x.bias.detach().to(torch.bfloat16).contiguous()

            ffn = blk.ffn
            out[p + "ffn.x_k"] = ffn.x_k.detach().view(1, 1, -1).to(torch.bfloat16).contiguous()
            out[p + "ffn.key.weight"] = ffn.key.merged_weight(torch.bfloat16)
            out[p + "ffn.value.weight"] = ffn.value.merged_weight(torch.bfloat16)

        out["ln_out.weight"] = self.ln_out.weight.detach().to(torch.bfloat16).contiguous()
        out["ln_out.bias"] = self.ln_out.bias.detach().to(torch.bfloat16).contiguous()
        out["head.weight"] = head_w.to(torch.bfloat16).contiguous()
        return out
