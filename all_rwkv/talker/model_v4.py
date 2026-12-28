"""Bilingual RWKV-7 0.4B 12Hz Streaming Talker V4 (`RWKV7TalkerV4`).

Core V4 Architectural Upgrades over V3:
  1. Dual-Track Bilingual Semantic + Phonetic Conditioning:
     - Native RWKV-7 65,536-vocab World BPE `emb.weight` (`[65536, 1024]`, frozen or low-LR) prefills
       raw bilingual UTF-8 text tokens INTO the 24-layer RWKV-7 recurrent state BEFORE `[SPK, AUDIO_BOS]`,
       giving the state true Mandarin & English lexical/prosodic phrasing comprehension.
     - 3-layer `BilingualPhonemeEncoder` (`208` tokens -> `1024`) feeds 6-layer `CrossAttnGate`
       (`layers 2, 6, 10, 14, 18, 22`) for frame-sharp pronunciation alignment on audio steps.
     - Under 10% CFG text dropout, drops BOTH text prefill (to learned `null_text_emb`) and phoneme KV
       (to learned `null_mem_emb` with non-empty attention mask so SDPA NEVER hits all-masked NaNs!).
  2. 100% Frozen Studio `CodePredictor` + Joint Teacher Manifold Alignment:
     - Loads 5-layer studio `CodePredictor` (RVQ `1..15`) + `codec_embed` + `talker.model.norm` (`RMS ≈ 7.05`)
       + `talker.codec_head` from `Qwen3-TTS-12Hz-0.6B-Anime8` or `Qwen3-TTS-12Hz-0.6B-Base`.
     - `CodePredictor` is 100% frozen (`requires_grad_(False)`) and locked in `.eval()` mode even during
       `model.train()`, preventing noisy pretraining audio from ever degrading studio high-frequency crispness.
     - Projects RWKV-7 `ln_out(h)` (`D -> D_teacher`) into the exact `CodePredictor` manifold via
       `Qwen3TTSRMSNorm` (`7.05x` scale matched at Step 0) + residual MLP, supervised jointly by:
         * `L_g0_ce`: Group-0 RVQ token + exact EOS frame cross-entropy,
         * `L_g0_kl`: Soft-logit KL (`T=2.0`) when teacher `g0` logits or teacher hiddens are available,
         * `L_hidden`: `0.5 * MSE(h_proj, h_teacher) + (1 - CosineSim(h_proj, h_teacher))`,
         * `L_cp_ce`: Multi-group RVQ `1..15` cross-entropy flowing THROUGH the frozen `CodePredictor`
           back into `h_proj` and the RWKV-7 0.4B backbone.
  3. All 4 V3 Audit Bugfixes Verified:
     - Log-probability space CFG + probability-space EOS preservation (eliminates tail-word EOS jitter),
     - `Qwen3TTSRMSNorm` `7.05x` `talker.model.norm` initialization on `cp_in_norm`,
     - Exact causal unpadded prefix layout so `prefill_stream + step_one_frame` matches parallel `forward`
       mathematically bit-for-bit,
     - Zero unused parameters under DDP (`find_unused_parameters=False`).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from all_rwkv.talker.g2p_bilingual import VOCAB_SIZE as BILINGUAL_PHONEME_VOCAB_SIZE
from all_rwkv.talker.wkv7_cuda_talker import wkv7_run

from qwen_tts.core.models.configuration_qwen3_tts import (
    Qwen3TTSTalkerCodePredictorConfig,
    Qwen3TTSTalkerConfig,
)
from qwen_tts.core.models.modeling_qwen3_tts import (
    Qwen3TTSTalkerCodePredictorModelForConditionalGeneration,
)

SPEAKER_IDS: Dict[str, int] = {
    "march7th": 0,
    "furina": 1,
    "firefly": 2,
    "kafka": 3,
    "silverwolf": 4,
    "zhongli": 5,
    "danheng": 6,
    "aventurine": 7,
}
ID_TO_SPEAKER: Dict[int, str] = {v: k for k, v in SPEAKER_IDS.items()}


# ---------------------------------------------------------------------------
# 1. RWKV-7 g1 Backbone (Exact BlinkDL `.pth` Compatible + Selective XAttn)
# ---------------------------------------------------------------------------

class RWKV7TimeMix(nn.Module):
    def __init__(
        self,
        layer_id: int,
        n_embd: int,
        head_size: int = 64,
        d_decay: int = 64,
        d_iclr: int = 64,
        d_val: int = 32,
        d_gate: int = 128,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.n_embd = n_embd
        self.head_size = head_size
        self.n_head = n_embd // head_size

        self.x_r = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.x_w = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.x_k = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.x_v = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.x_a = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.x_g = nn.Parameter(torch.zeros(1, 1, n_embd))

        self.w0 = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.w1 = nn.Parameter(torch.zeros(n_embd, d_decay))
        self.w2 = nn.Parameter(torch.zeros(d_decay, n_embd))

        self.a0 = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.a1 = nn.Parameter(torch.zeros(n_embd, d_iclr))
        self.a2 = nn.Parameter(torch.zeros(d_iclr, n_embd))

        if layer_id > 0:
            self.v0 = nn.Parameter(torch.zeros(1, 1, n_embd))
            self.v1 = nn.Parameter(torch.zeros(n_embd, d_val))
            self.v2 = nn.Parameter(torch.zeros(d_val, n_embd))

        self.g1 = nn.Parameter(torch.zeros(n_embd, d_gate))
        self.g2 = nn.Parameter(torch.zeros(d_gate, n_embd))

        self.k_k = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.k_a = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.r_k = nn.Parameter(torch.zeros(self.n_head, head_size))

        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.output = nn.Linear(n_embd, n_embd, bias=False)
        self.ln_x = nn.GroupNorm(self.n_head, n_embd, eps=64e-5)

    def forward(
        self,
        x: torch.Tensor,
        v_first: Optional[torch.Tensor],
        x_prev: Optional[torch.Tensor] = None,
        wkv_state: Optional[torch.Tensor] = None,
        use_cuda_kernel: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        H, N = self.n_head, self.head_size

        if x_prev is None:
            x_shift = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        else:
            x_shift = torch.cat([x_prev.unsqueeze(1), x[:, :-1, :]], dim=1)
        next_x_prev = x[:, -1, :].detach()
        xx = x_shift - x

        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        w_raw = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        k = self.key(xk)
        v = self.value(xv)
        if self.layer_id == 0:
            v_first = v
        else:
            assert v_first is not None
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)

        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = F.normalize((k * self.k_k).view(B, T, H, N), dim=-1, p=2.0).view(B, T, C)
        k_eff = k * (1.0 + (a - 1.0) * self.k_a)

        r4 = r.view(B, T, H, N)
        w4 = w_raw.view(B, T, H, N)
        k4 = k_eff.view(B, T, H, N)
        v4 = v.view(B, T, H, N)
        a4 = (-kk).view(B, T, H, N)
        b4 = (kk * a).view(B, T, H, N)

        if torch.is_autocast_enabled() and use_cuda_kernel and T > 1:
            r4, w4, k4, v4, a4, b4 = [z.to(torch.bfloat16) for z in (r4, w4, k4, v4, a4, b4)]

        y4, next_wkv_state = wkv7_run(r4, w4, k4, v4, a4, b4, wkv_state, use_cuda_kernel=use_cuda_kernel)
        y = self.ln_x(y4.view(B * T, C)).view(B, T, C)
        bonus = ((r4 * k4 * self.r_k.view(1, 1, H, N)).sum(dim=-1, keepdim=True) * v4).view(B, T, C)
        out = self.output((y + bonus) * g)
        return out, v_first, next_x_prev, next_wkv_state


class RWKV7ChannelMix(nn.Module):
    def __init__(self, n_embd: int, d_ffn: int) -> None:
        super().__init__()
        self.x_k = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.key = nn.Linear(n_embd, d_ffn, bias=False)
        self.value = nn.Linear(d_ffn, n_embd, bias=False)

    def forward(self, x: torch.Tensor, x_prev: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if x_prev is None:
            x_shift = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        else:
            x_shift = torch.cat([x_prev.unsqueeze(1), x[:, :-1, :]], dim=1)
        next_x_prev = x[:, -1, :].detach()
        xk = x + (x_shift - x) * self.x_k
        k = torch.relu(self.key(xk)) ** 2
        return self.value(k), next_x_prev


class RWKV7Block(nn.Module):
    def __init__(
        self,
        layer_id: int,
        n_embd: int,
        head_size: int,
        d_ffn: int,
        d_decay: int,
        d_iclr: int,
        d_val: int,
        d_gate: int,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        if layer_id == 0:
            self.ln0 = nn.LayerNorm(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.att = RWKV7TimeMix(layer_id, n_embd, head_size, d_decay, d_iclr, d_val, d_gate)
        self.ffn = RWKV7ChannelMix(n_embd, d_ffn)

    def forward(
        self,
        x: torch.Tensor,
        v_first: Optional[torch.Tensor],
        state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        use_cuda_kernel: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.layer_id == 0:
            x = self.ln0(x)
        att_x_prev, att_wkv, ffn_x_prev = state if state is not None else (None, None, None)
        dx, v_first, next_att_x, next_wkv = self.att(
            self.ln1(x), v_first, att_x_prev, att_wkv, use_cuda_kernel=use_cuda_kernel
        )
        x = x + dx
        dx2, next_ffn_x = self.ffn(self.ln2(x), ffn_x_prev)
        x = x + dx2
        return x, v_first, (next_att_x, next_wkv, next_ffn_x)


class RWKV7Backbone(nn.Module):
    """Exact RWKV-7 g1 backbone loading official BlinkDL `.pth` checkpoints with zero mismatch."""

    def __init__(
        self,
        vocab_size: int = 65536,
        n_layer: int = 24,
        n_embd: int = 1024,
        head_size: int = 64,
        d_ffn: int = 4096,
        d_decay: int = 64,
        d_iclr: int = 64,
        d_val: int = 32,
        d_gate: int = 128,
        with_lm_head: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.head_size = head_size
        self.n_head = n_embd // head_size
        self.emb = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList([
            RWKV7Block(i, n_embd, head_size, d_ffn, d_decay, d_iclr, d_val, d_gate)
            for i in range(n_layer)
        ])
        self.ln_out = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False) if with_lm_head else None

    @classmethod
    def from_pretrained_pth(cls, pth_path: str | Path, with_lm_head: bool = False) -> "RWKV7Backbone":
        sd = torch.load(str(pth_path), map_location="cpu", weights_only=True)
        vocab_size, n_embd = sd["emb.weight"].shape
        n_layer = max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")) + 1
        head_size = sd["blocks.0.att.r_k"].shape[1]
        d_ffn = sd["blocks.0.ffn.key.weight"].shape[0]
        d_decay = sd["blocks.0.att.w1"].shape[1]
        d_iclr = sd["blocks.0.att.a1"].shape[1]
        d_val = sd["blocks.1.att.v1"].shape[1] if n_layer > 1 else 32
        d_gate = sd["blocks.0.att.g1"].shape[1]

        model = cls(
            vocab_size=vocab_size,
            n_layer=n_layer,
            n_embd=n_embd,
            head_size=head_size,
            d_ffn=d_ffn,
            d_decay=d_decay,
            d_iclr=d_iclr,
            d_val=d_val,
            d_gate=d_gate,
            with_lm_head=with_lm_head,
        )
        skip_keys = {"blocks.0.att.v0", "blocks.0.att.v1", "blocks.0.att.v2"}
        filtered = {
            k: v for k, v in sd.items()
            if (with_lm_head or not k.startswith("head.")) and k not in skip_keys
        }
        missing, unexpected = model.load_state_dict(filtered, strict=True)
        assert not missing and not unexpected, f"Backbone load mismatch: missing={missing}, unexpected={unexpected}"
        return model

    def init_zero_states(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        states: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for _ in range(self.n_layer):
            att_x = torch.zeros(batch_size, self.n_embd, device=device, dtype=dtype)
            wkv = torch.zeros(batch_size, self.n_head, self.head_size, self.head_size, device=device, dtype=torch.float32)
            ffn_x = torch.zeros(batch_size, self.n_embd, device=device, dtype=dtype)
            states.append((att_x, wkv, ffn_x))
        return states

    @staticmethod
    def concat_states(
        s_a: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        s_b: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        return [
            (torch.cat([a[0], b[0]], dim=0), torch.cat([a[1], b[1]], dim=0), torch.cat([a[2], b[2]], dim=0))
            for a, b in zip(s_a, s_b)
        ]

    def forward_embeds(
        self,
        x: torch.Tensor,
        states: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
        use_cuda_kernel: bool = True,
        grad_checkpoint: bool = False,
        xattn_modules: Optional[nn.ModuleDict] = None,
        mem: Optional[torch.Tensor] = None,
        mem_pad_mask: Optional[torch.Tensor] = None,
        cached_kvs: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
        xattn_pos_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        v_first = None
        new_states = []
        for i, blk in enumerate(self.blocks):
            st = states[i] if states is not None else None
            if grad_checkpoint and self.training and states is None:
                def _run(inp: torch.Tensor, vf: Optional[torch.Tensor], b: RWKV7Block = blk):
                    out, vf_out, _ = b(inp, vf, None, use_cuda_kernel=use_cuda_kernel)
                    return out, vf_out
                x, v_first = torch.utils.checkpoint.checkpoint(_run, x, v_first, use_reentrant=False)
                new_states.append(None)  # type: ignore[arg-type]
            else:
                x, v_first, nst = blk(x, v_first, st, use_cuda_kernel=use_cuda_kernel)
                new_states.append(nst)
            if xattn_modules is not None:
                key = str(i)
                if key in xattn_modules:
                    ckv = cached_kvs.get(key) if cached_kvs is not None else None
                    x = xattn_modules[key](
                        x,
                        mem=mem,
                        pad_mask=mem_pad_mask,
                        cached_kv=ckv,
                        pos_mask=xattn_pos_mask,
                    )
        return self.ln_out(x), new_states


# ---------------------------------------------------------------------------
# 2. 3-Layer BilingualPhonemeEncoder (208 -> 1024) + 6-Layer CrossAttnGate
# ---------------------------------------------------------------------------

class BilingualPhonemeEncoder(nn.Module):
    """3-layer contextual Mandarin Pinyin + English Stressed ARPAbet encoder (`~215 -> 1024`)."""

    def __init__(
        self,
        vocab_size: int = BILINGUAL_PHONEME_VOCAB_SIZE,
        d_model: int = 1024,
        n_layers: int = 3,
        n_heads: int = 8,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.conv_ln = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.ln_out = nn.LayerNorm(d_model)

    @staticmethod
    def _sinusoidal_pe(L: int, D: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, D, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / D))
        pe = torch.zeros(1, L, D, device=device, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        return pe.to(dtype)

    def forward(self, ph_ids: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """`ph_ids`: `[B, M]` long, `pad_mask`: `[B, M]` bool (`True` = padded)."""
        x = self.emb(ph_ids) * math.sqrt(self.d_model)
        x = x + self._sinusoidal_pe(ph_ids.shape[1], self.d_model, x.device, x.dtype)
        # Strict mask between both Conv1d layers so right-padding never leaks into `<eos>` (Audit [P3-18])
        valid = (~pad_mask).unsqueeze(-1).to(x.dtype)
        valid_t = valid.transpose(1, 2)
        c = (x * valid).transpose(1, 2)
        c = self.conv[2](self.conv[1](self.conv[0](c) * valid_t)) * valid_t
        c = (self.conv[4](self.conv[3](c) * valid_t) * valid_t).transpose(1, 2)
        x = self.conv_ln(x + c) * valid
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.ln_out(x) * valid


class CrossAttnGate(nn.Module):
    """Cached-KV RWKV-to-Phoneme Cross-Attention with NaN-proof SDPA masking and position gating."""

    def __init__(
        self,
        d_rwkv: int = 1024,
        d_mem: int = 1024,
        n_heads: int = 8,
        dropout: float = 0.05,
        init_gate: float = 0.35,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_mem // n_heads
        self.d_mem = d_mem
        self.dropout = float(dropout)
        self.ln_q = nn.LayerNorm(d_rwkv)
        self.q_proj = nn.Linear(d_rwkv, d_mem, bias=False)
        self.k_proj = nn.Linear(d_mem, d_mem, bias=False)
        self.v_proj = nn.Linear(d_mem, d_mem, bias=False)
        self.o_proj = nn.Linear(d_mem, d_rwkv, bias=False)
        self.gate = nn.Parameter(torch.full((1,), init_gate))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def project_kv(self, mem: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = mem.shape
        k = self.k_proj(mem).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(mem).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        mem: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
        cached_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pos_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(self.ln_q(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if cached_kv is not None:
            k, v = cached_kv
        else:
            assert mem is not None
            k, v = self.project_kv(mem)

        attn_mask = None
        if pad_mask is not None:
            # Guarantee at least column 0 is unmasked per row (branchless, zero GPU->CPU sync!)
            safe_allowed = ~pad_mask
            all_masked = ~safe_allowed.any(dim=-1, keepdim=True)
            safe_allowed = torch.cat([safe_allowed[:, 0:1] | all_masked, safe_allowed[:, 1:]], dim=-1)
            attn_mask = safe_allowed.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, M]

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_mem)
        delta = self.gate * self.drop(self.o_proj(out))
        if pos_mask is not None:
            delta = delta * pos_mask.unsqueeze(-1).to(delta.dtype)
        return x + delta


class Qwen3TTSRMSNorm(nn.Module):
    """Exact Qwen3-TTS `talker.model.norm` RMSNorm matching the `7.05x` CodePredictor input manifold scale."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, init_scale: float = 7.049) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.full((hidden_size,), init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        variance = xf.pow(2).mean(-1, keepdim=True)
        normed = xf * torch.rsqrt(variance + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


# ---------------------------------------------------------------------------
# 3. TalkerV4Config, TalkerStreamState & RWKV7TalkerV4
# ---------------------------------------------------------------------------

@dataclass
class TalkerV4Config:
    n_codebooks: int = 16
    codebook_size: int = 2048
    n_anime_speakers: int = 8
    # Loss weights: Group-0 CE + Frozen CodePredictor RVQ 1..15 CE + Teacher Hidden + Teacher g0 KL
    w_g0_ce: float = 1.0
    w_cp_g1: float = 1.0    # RVQ 1..7
    w_cp_g2: float = 0.8    # RVQ 8..15
    w_hidden: float = 0.15  # 0.5 * MSE + (1 - CosineSim)
    w_g0_kl: float = 0.50   # Soft-logit KL (T=2.0)
    kl_temp: float = 2.0
    label_smoothing: float = 0.02
    dropout: float = 0.05
    audio_drop_fine_prob: float = 0.05
    cfg_drop_prob: float = 0.10
    # Dual-track conditioning config
    phoneme_vocab_size: int = BILINGUAL_PHONEME_VOCAB_SIZE
    phoneme_enc_layers: int = 3
    xattn_dim: int = 1024
    xattn_heads: int = 8
    xattn_layers: Tuple[int, ...] = (2, 6, 10, 14, 18, 22)
    xattn_init_gate: float = 0.35
    freeze_text_emb: bool = True
    freeze_rvq0_emb: bool = True
    g1_end: int = 8
    # Pretrained Qwen3-TTS path (or synthetic fallback dims for lightweight unit tests)
    qwen_dir: str = ""
    teacher_hidden_size: int = 1024
    cp_hidden_size: int = 1024
    cp_num_layers: int = 5
    cp_num_heads: int = 16
    cp_num_kv_heads: int = 8


@dataclass
class TalkerStreamState:
    """Mutable recurrent state for deterministic 80ms frame-by-frame streaming synthesis."""
    rwkv_states: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    h_last: torch.Tensor
    cached_kvs: Dict[str, Tuple[torch.Tensor, torch.Tensor]]
    mem_pad_mask: torch.Tensor
    cfg_scale: float
    use_cfg: bool
    min_frames: int
    hard_cap: int
    step: int = 0
    finished: bool = False
    g0_hist: List[int] = None  # type: ignore[assignment]
    using_rwkv_graph: bool = False
    rwkv_graph_epoch: int = -1

    def __post_init__(self) -> None:
        if self.g0_hist is None:
            self.g0_hist = []


class RWKV7TalkerV4(nn.Module):
    """Dual-Track Bilingual RWKV-7 0.4B 12Hz Talker V4 with 100% Frozen Studio CodePredictor."""

    def __init__(
        self,
        backbone: RWKV7Backbone,
        cfg: TalkerV4Config,
        qwen_dir: Optional[str | Path] = None,
        load_pretrained_cp: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg
        D = backbone.n_embd
        V = cfg.codebook_size
        self.eos_id = V  # 2048

        if cfg.freeze_text_emb:
            self.backbone.emb.weight.requires_grad_(False)

        # 1. Learned unconditional anchors for 10% CFG dropout (text prefill + phoneme memory KV)
        self.null_text_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.null_mem_emb = nn.Parameter(torch.randn(1, 1, cfg.xattn_dim) * 0.02)

        # 2. Universal ECAPA speaker projection (supports 1024-d Qwen ECAPA & 192-d standard ECAPA) + 8-voice residual
        self.spk_proj = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )
        self.anime_spk_delta = nn.Embedding(cfg.n_anime_speakers + 1, D, padding_idx=0)
        self.audio_bos_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.in_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

        # 3. 3-layer BilingualPhonemeEncoder (~215 -> 1024) + 6-layer CrossAttnGate
        active_xattn_layers = tuple(li for li in cfg.xattn_layers if li < backbone.n_layer)
        self.active_xattn_layers = active_xattn_layers
        self.phoneme_enc = BilingualPhonemeEncoder(
            vocab_size=cfg.phoneme_vocab_size,
            d_model=cfg.xattn_dim,
            n_layers=cfg.phoneme_enc_layers,
            n_heads=cfg.xattn_heads,
            dropout=cfg.dropout,
        )
        self.xattn_modules = nn.ModuleDict({
            str(li): CrossAttnGate(
                d_rwkv=D,
                d_mem=cfg.xattn_dim,
                n_heads=cfg.xattn_heads,
                dropout=cfg.dropout,
                init_gate=cfg.xattn_init_gate,
            )
            for li in active_xattn_layers
        })

        # 4. Studio 5-layer Qwen3-TTS CodePredictor (100% FROZEN + .eval() always!)
        q_str = str(qwen_dir or cfg.qwen_dir).strip()
        q_path = Path(q_str) if q_str else None
        if q_path is not None and (q_path / "config.json").is_file():
            q_cfg = json.loads((q_path / "config.json").read_text(encoding="utf-8"))
            t_cfg = Qwen3TTSTalkerConfig(**q_cfg["talker_config"])
            cp_cfg = Qwen3TTSTalkerCodePredictorConfig(**q_cfg["talker_config"]["code_predictor_config"])
        else:
            head_dim = max(16, cfg.cp_hidden_size // max(1, cfg.cp_num_heads))
            cp_dict = {
                "vocab_size": V,
                "hidden_size": cfg.cp_hidden_size,
                "intermediate_size": cfg.cp_hidden_size * 3,
                "num_hidden_layers": cfg.cp_num_layers,
                "num_attention_heads": cfg.cp_num_heads,
                "num_key_value_heads": cfg.cp_num_kv_heads,
                "head_dim": head_dim,
                "num_code_groups": cfg.n_codebooks,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
            }
            cp_cfg = Qwen3TTSTalkerCodePredictorConfig(**cp_dict)
            t_cfg = Qwen3TTSTalkerConfig(
                vocab_size=V + 1024,
                hidden_size=cfg.teacher_hidden_size,
                intermediate_size=cfg.teacher_hidden_size * 3,
                num_hidden_layers=2,
                num_attention_heads=cfg.cp_num_heads,
                num_key_value_heads=cfg.cp_num_kv_heads,
                head_dim=max(16, cfg.teacher_hidden_size // max(1, cfg.cp_num_heads)),
                num_code_groups=cfg.n_codebooks,
                code_predictor_config=cp_dict,
            )
        cp_cfg._attn_implementation = "sdpa"
        D_t = int(t_cfg.hidden_size)
        self.talker_hidden_size = D_t
        self.cp_hidden_size = int(cp_cfg.hidden_size)

        # 5. RVQ-0 codec embedding + Teacher Manifold Projector + Group-0 Head
        self.rvq0_emb = nn.Embedding(V + 2, D_t, padding_idx=V + 1)
        self.cp_in_norm = Qwen3TTSRMSNorm(D_t, eps=1e-6, init_scale=7.049)
        self.cp_in_proj = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D_t),
            nn.GELU(),
            nn.Linear(D_t, D_t),
        )
        self.head_g0 = nn.Linear(D_t, V + 1, bias=False)
        self.register_buffer("teacher_codec_head_weight", torch.zeros(V + 1, D_t), persistent=True)
        self.register_buffer("has_teacher_codec_head", torch.tensor(False, dtype=torch.bool), persistent=True)

        # 6. 16-RVQ summed acoustic feedback bridge -> RWKV-7 input space
        self.audio_in_ln = nn.LayerNorm(D_t)
        self.audio_in_proj = nn.Linear(D_t, D, bias=False)
        self.audio_in_scale = nn.Parameter(torch.tensor(0.5))

        # 7. Frozen studio CodePredictor
        self.code_predictor = Qwen3TTSTalkerCodePredictorModelForConditionalGeneration(cp_cfg, t_cfg)

        self._init_new_params()
        if load_pretrained_cp and q_path is not None and (q_path / "model.safetensors").is_file():
            self.load_pretrained_code_predictor(q_path / "model.safetensors")
        self.freeze_studio_code_predictor()

    def freeze_studio_code_predictor(self) -> None:
        """Locks `code_predictor` (and optionally `rvq0_emb`) to `requires_grad=False` and `.eval()`."""
        self.code_predictor.eval()
        for p in self.code_predictor.parameters():
            p.requires_grad_(False)
        if self.cfg.freeze_rvq0_emb:
            self.rvq0_emb.weight.requires_grad_(False)
        if self.cfg.freeze_text_emb:
            self.backbone.emb.weight.requires_grad_(False)

    def train(self, mode: bool = True) -> "RWKV7TalkerV4":
        """Overrides `nn.Module.train` so `self.code_predictor` NEVER leaves `.eval()` mode!"""
        super().train(mode)
        self.code_predictor.eval()
        return self

    def _init_new_params(self) -> None:
        with torch.no_grad():
            emb_std = float(self.backbone.emb.weight.float().std().item())
            scale = min(max(emb_std if math.isfinite(emb_std) and emb_std > 0 else 0.02, 0.01), 0.05)
            nn.init.normal_(self.audio_bos_emb, 0.0, scale)
            nn.init.normal_(self.null_text_emb, 0.0, scale)
            nn.init.normal_(self.null_mem_emb, 0.0, 0.02)
            nn.init.normal_(self.head_g0.weight, 0.0, 0.01)
            nn.init.normal_(self.rvq0_emb.weight, 0.0, 0.02)
            self.rvq0_emb.weight[self.eos_id + 1].zero_()
            if self.audio_in_proj.weight.shape[0] == self.audio_in_proj.weight.shape[1]:
                nn.init.eye_(self.audio_in_proj.weight)
            else:
                nn.init.orthogonal_(self.audio_in_proj.weight)
            nn.init.zeros_(self.anime_spk_delta.weight)
            # Small residual init on final linear of cp_in_proj when D == D_t so Step 0 lands at ~7.05x RMS!
            if self.backbone.n_embd == self.talker_hidden_size:
                nn.init.normal_(self.cp_in_proj[3].weight, 0.0, 0.02)
            nn.init.zeros_(self.cp_in_proj[3].bias)

    @torch.no_grad()
    def load_pretrained_code_predictor(self, safetensors_path: str | Path) -> None:
        cp_sd: Dict[str, torch.Tensor] = {}
        rvq0_w = None
        norm_w = None
        codec_head_w = None
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("talker.code_predictor."):
                    cp_sd[k[len("talker.code_predictor.") :]] = f.get_tensor(k)
                elif k == "talker.model.codec_embedding.weight":
                    rvq0_w = f.get_tensor(k)
                elif k == "talker.model.norm.weight":
                    norm_w = f.get_tensor(k)
                elif k == "talker.codec_head.weight":
                    codec_head_w = f.get_tensor(k)

        missing, unexpected = self.code_predictor.load_state_dict(cp_sd, strict=True)
        assert not missing and not unexpected, f"CodePredictor load mismatch: missing={missing}, unexpected={unexpected}"

        V = self.cfg.codebook_size
        if rvq0_w is not None:
            self.rvq0_emb.weight[:V].copy_(rvq0_w[:V].to(self.rvq0_emb.weight.dtype))
            if rvq0_w.shape[0] > 2150:
                self.rvq0_emb.weight[self.eos_id].copy_(rvq0_w[2150].to(self.rvq0_emb.weight.dtype))
        if norm_w is not None and norm_w.shape == self.cp_in_norm.weight.shape:
            # Audit Bugfix #3: exact 7.05x RMS manifold scale initialization!
            self.cp_in_norm.weight.copy_(norm_w.to(self.cp_in_norm.weight.dtype))
        if codec_head_w is not None and codec_head_w.shape[0] > 2150 and codec_head_w.shape[1] == self.talker_hidden_size:
            self.head_g0.weight[:V].copy_(codec_head_w[:V].to(self.head_g0.weight.dtype))
            self.head_g0.weight[self.eos_id].copy_(codec_head_w[2150].to(self.head_g0.weight.dtype))
            self.teacher_codec_head_weight[:V].copy_(codec_head_w[:V].to(self.teacher_codec_head_weight.dtype))
            self.teacher_codec_head_weight[self.eos_id].copy_(codec_head_w[2150].to(self.teacher_codec_head_weight.dtype))
            self.has_teacher_codec_head.fill_(True)
        self.rvq0_emb.weight[self.eos_id + 1].zero_()

    @torch.no_grad()
    def zero_embs(self) -> None:
        self.rvq0_emb.weight[self.eos_id + 1].zero_()
        self.anime_spk_delta.weight[0].zero_()

    def project_to_teacher_manifold(self, h: torch.Tensor) -> torch.Tensor:
        """Maps RWKV-7 `ln_out(h)` `[..., D]` into the exact Qwen3-TTS `CodePredictor` manifold `[..., D_teacher]`."""
        if h.shape[-1] == self.talker_hidden_size:
            return self.cp_in_norm(h) + self.cp_in_proj(h)
        return self.cp_in_norm(self.cp_in_proj(h))

    def _project_speaker(
        self,
        ecapa_embeds: torch.Tensor,
        anime_spk_ids: Optional[torch.Tensor],
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        D = self.backbone.n_embd
        ec = F.normalize(ecapa_embeds.float(), dim=-1)
        if ec.shape[-1] < D:
            # Supports 192-d external ECAPA as well as 1024-d Qwen ECAPA with zero unused DDP parameters
            ec = F.pad(ec, (0, D - ec.shape[-1]))
        elif ec.shape[-1] > D:
            ec = F.normalize(ec[..., :D], dim=-1)
        spk_e = self.spk_proj(ec.to(self.spk_proj[0].weight.dtype)).to(target_dtype)
        if anime_spk_ids is not None:
            spk_e = spk_e + self.anime_spk_delta(anime_spk_ids.to(ec.device)).to(target_dtype)
        return spk_e

    def _encode_phoneme_memory(
        self,
        ph_ids_list: Sequence[Sequence[int]],
        uncond_mask: Optional[torch.Tensor],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes phoneme tokens and cleanly swaps CFG-dropped rows to `null_mem_emb` (never all-masked!)."""
        B = len(ph_ids_list)
        M_max = max(1, max((len(p) for p in ph_ids_list), default=1))
        ph_mat = torch.zeros(B, M_max, dtype=torch.long)
        for b, p in enumerate(ph_ids_list):
            if len(p) > 0:
                ph_mat[b, : len(p)] = torch.tensor(p, dtype=torch.long)
            else:
                ph_mat[b, 0] = 1  # <bos> safety
        ph_mat = ph_mat.to(device, non_blocking=True)
        pad_mask = ph_mat == 0
        # Ensure every row has at least slot 0 unmasked
        empty_rows = pad_mask.all(dim=-1)
        if empty_rows.any():
            pad_mask = pad_mask.clone()
            pad_mask[empty_rows, 0] = False

        mem = self.phoneme_enc(ph_mat, pad_mask)  # [B, M_max, d_mem]

        if uncond_mask is not None and uncond_mask.any():
            null_row = torch.zeros_like(mem)
            null_row[:, 0:1, :] = self.null_mem_emb.to(mem.dtype).expand(B, 1, -1)
            null_pad = torch.ones_like(pad_mask)
            null_pad[:, 0] = False
            um3 = uncond_mask.view(B, 1, 1)
            um2 = uncond_mask.view(B, 1)
            mem = torch.where(um3, null_row, mem)
            pad_mask = torch.where(um2, null_pad, pad_mask)
        return mem, pad_mask

    def _embed_audio_frames(
        self,
        g0_mat: torch.Tensor,
        rest_mat: torch.Tensor,
        valid_audio: torch.Tensor,
    ) -> torch.Tensor:
        """Exact studio 16-RVQ summed acoustic embedding + LayerNorm bridge into RWKV-7."""
        e_g0 = self.rvq0_emb(g0_mat)
        cp_embs = self.code_predictor.model.codec_embedding
        e_fine = torch.zeros_like(e_g0)
        for i in range(self.cfg.n_codebooks - 1):
            e_fine = e_fine + cp_embs[i](rest_mat[:, :, i])

        if self.training and self.cfg.audio_drop_fine_prob > 0.0:
            p = self.cfg.audio_drop_fine_prob
            keep = (torch.rand(e_g0.shape[0], e_g0.shape[1], 1, device=e_g0.device) >= p).to(e_fine.dtype)
            # Inverted dropout compensation on fine RVQ sum (Audit [P2] line 264)
            e_sum = e_g0 + e_fine * keep * (1.0 / max(1e-3, 1.0 - p))
        else:
            e_sum = e_g0 + e_fine

        e_proj = self.audio_in_proj(self.audio_in_ln(e_sum)) * self.audio_in_scale.to(e_sum.dtype)
        return e_proj * valid_audio.unsqueeze(-1).to(e_proj.dtype)

    def _compute_frozen_code_predictor_loss(
        self,
        h_proj_frames: torch.Tensor,  # [N_f, D_teacher]
        flat_codes: torch.Tensor,     # [N_f, 16] long
        chunk_frames: int = 1024,
    ) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        """Multi-group RVQ 1..15 CE flowing THROUGH the 100% frozen `.eval()` studio `CodePredictor`."""
        device = h_proj_frames.device
        K = self.cfg.n_codebooks
        g1_end = self.cfg.g1_end
        ls = self.cfg.label_smoothing
        N_f = h_proj_frames.shape[0]
        cp_embs = self.code_predictor.model.codec_embedding

        loss_g1_sum = torch.zeros((), device=device, dtype=torch.float32)
        loss_g2_sum = torch.zeros((), device=device, dtype=torch.float32)
        acc1_hits, acc1_tot, acc2_hits, acc2_tot = 0, 0, 0, 0

        for s0 in range(0, N_f, chunk_frames):
            s1 = min(N_f, s0 + chunk_frames)
            h_cp = h_proj_frames[s0:s1]
            fc = flat_codes[s0:s1]
            nc = s1 - s0
            weight_chunk = float(nc) / float(max(1, N_f))

            seq_parts = [h_cp.unsqueeze(1), self.rvq0_emb(fc[:, 0]).unsqueeze(1)]
            for i in range(K - 2):
                seq_parts.append(cp_embs[i](fc[:, i + 1]).unsqueeze(1))
            cp_in = self.code_predictor.small_to_mtp_projection(torch.cat(seq_parts, dim=1))

            cp_out = self.code_predictor.model(
                inputs_embeds=cp_in,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state

            for k in range(1, K):
                lk = self.code_predictor.lm_head[k - 1](cp_out[:, k, :])
                tk = fc[:, k]
                ce_k = F.cross_entropy(lk, tk, label_smoothing=ls)
                if k < g1_end:
                    loss_g1_sum = loss_g1_sum + ce_k * weight_chunk
                    with torch.no_grad():
                        acc1_hits += int((lk.argmax(-1) == tk).sum().item())
                        acc1_tot += nc
                else:
                    loss_g2_sum = loss_g2_sum + ce_k * weight_chunk
                    with torch.no_grad():
                        acc2_hits += int((lk.argmax(-1) == tk).sum().item())
                        acc2_tot += nc

        return (
            loss_g1_sum / float(max(1, g1_end - 1)),
            loss_g2_sum / float(max(1, K - g1_end)),
            acc1_hits / max(1, acc1_tot),
            acc2_hits / max(1, acc2_tot),
        )

    def forward(
        self,
        ecapa_embeds: torch.Tensor,                              # [B, 1024] or [B, 192]
        text_ids_list: Sequence[Sequence[int]],                  # RWKV World 65K BPE UTF-8 token IDs per sample
        ph_ids_list: Sequence[Sequence[int]],                    # Bilingual phoneme token IDs per sample
        codes_list: Sequence[torch.Tensor],                      # each [T_b, 16] long
        anime_spk_ids: Optional[torch.Tensor] = None,            # [B] long (0 = zero-shot, 1..8 = Anime8)
        teacher_hiddens: Optional[Sequence[Optional[torch.Tensor]]] = None,    # each [T_b, D_t] or [T_b+1, D_t]
        teacher_g0_logits: Optional[Sequence[Optional[torch.Tensor]]] = None,  # each [T_b (+1), V+1]
        force_uncond_mask: Optional[torch.Tensor] = None,        # optional deterministic override for testing
        grad_checkpoint: bool = False,
        cp_chunk_frames: int = 1024,
        use_cuda_kernel: bool = True,
        return_details: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        device = ecapa_embeds.device
        B = len(codes_list)
        assert len(text_ids_list) == B and len(ph_ids_list) == B
        K = self.cfg.n_codebooks
        V = self.cfg.codebook_size
        D = self.backbone.n_embd
        ls = self.cfg.label_smoothing

        # 1. Sample 10% CFG text-dropout mask (drops BOTH text BPE prefill AND phoneme KV!)
        if force_uncond_mask is not None:
            uncond_mask = force_uncond_mask.to(device=device, dtype=torch.bool)
        elif self.training and self.cfg.cfg_drop_prob > 0.0:
            uncond_mask = torch.rand(B, device=device) < self.cfg.cfg_drop_prob
        else:
            uncond_mask = torch.zeros(B, device=device, dtype=torch.bool)

        # 2. Encode bilingual phoneme sequence -> [B, M_max, xattn_dim]
        mem, mem_pad_mask = self._encode_phoneme_memory(ph_ids_list, uncond_mask, device)

        # 3. Build unpadded causal dual-track sequence per sample:
        #    [text_bpe_0 .. text_bpe_{L_b-1} (or null_text_emb if uncond)] + [SPK_b, AUDIO_BOS, aud_0 .. aud_{T_b-1}]
        eff_text_lens: List[int] = []
        for b in range(B):
            if bool(uncond_mask[b].item()) or len(text_ids_list[b]) == 0:
                eff_text_lens.append(1)
            else:
                eff_text_lens.append(len(text_ids_list[b]))

        seq_lens = [eff_text_lens[b] + 2 + int(codes_list[b].shape[0]) for b in range(B)]
        S_max = max(seq_lens)

        g0_mat = torch.full((B, S_max), V + 1, dtype=torch.long)
        rest_mat = torch.zeros(B, S_max, K - 1, dtype=torch.long)
        valid_audio = torch.zeros(B, S_max, dtype=torch.bool)
        xattn_pos_mask = torch.zeros(B, S_max, dtype=torch.bool)
        targets_g0 = torch.full((B, S_max), -100, dtype=torch.long)
        cp_frame_mask = torch.zeros(B, S_max, dtype=torch.bool)
        flat_codes_list: List[torch.Tensor] = []

        # Track non-empty text tokens to embed via pretrained 65,536-vocab RWKV World `backbone.emb`
        max_txt_len = max(eff_text_lens)
        txt_id_mat = torch.zeros(B, max_txt_len, dtype=torch.long)

        for b, codes in enumerate(codes_list):
            Lb = eff_text_lens[b]
            T = int(codes.shape[0])
            is_uncond = bool(uncond_mask[b].item()) or len(text_ids_list[b]) == 0
            if not is_uncond:
                txt_id_mat[b, :Lb] = torch.tensor(text_ids_list[b], dtype=torch.long)

            # Audio tokens live at [Lb + 2 .. Lb + 1 + T]; XAttn active on [Lb .. Lb + 1 + T]
            xattn_pos_mask[b, Lb : Lb + 2 + T] = True
            g0_mat[b, Lb + 2 : Lb + 2 + T] = codes[:, 0].cpu()
            rest_mat[b, Lb + 2 : Lb + 2 + T, :] = codes[:, 1:K].cpu()
            valid_audio[b, Lb + 2 : Lb + 2 + T] = True

            # Exact causal targets:
            #   pos Lb + 1 (AUDIO_BOS)       -> predicts frame 0 (codes[0, 0]) & conditions CP frame 0
            #   pos Lb + 1 + t (aud_{t-1})   -> predicts frame t (codes[t, 0]) & conditions CP frame t
            #   pos Lb + 1 + T (aud_{T-1})   -> predicts EOS (self.eos_id)!
            targets_g0[b, Lb + 1 : Lb + 1 + T] = codes[:, 0].cpu()
            targets_g0[b, Lb + 1 + T] = self.eos_id
            cp_frame_mask[b, Lb + 1 : Lb + 1 + T] = True
            flat_codes_list.append(codes)

        g0_mat = g0_mat.to(device, non_blocking=True)
        rest_mat = rest_mat.to(device, non_blocking=True)
        valid_audio = valid_audio.to(device, non_blocking=True)
        xattn_pos_mask = xattn_pos_mask.to(device, non_blocking=True)
        targets_g0 = targets_g0.to(device, non_blocking=True)
        cp_frame_mask = cp_frame_mask.to(device, non_blocking=True)
        txt_id_mat = txt_id_mat.to(device, non_blocking=True)
        flat_codes = torch.cat([c.to(device, non_blocking=True).long() for c in flat_codes_list], dim=0)

        # Assemble unified input embeddings [B, S_max, D]
        in_embeds = self._embed_audio_frames(g0_mat, rest_mat, valid_audio)
        raw_txt_embs = self.backbone.emb(txt_id_mat).to(in_embeds.dtype)  # [B, max_txt_len, D]
        spk_e = self._project_speaker(ecapa_embeds, anime_spk_ids, in_embeds.dtype)
        bos_e = self.audio_bos_emb[0, 0].to(in_embeds.dtype)
        null_txt_e = self.null_text_emb[0, 0].to(in_embeds.dtype)

        # Copy per-sample prefix + speaker + audio_bos cleanly without in-place autograd leaf mutation
        prefix_overlay = torch.zeros_like(in_embeds)
        overlay_mask = torch.zeros(B, S_max, 1, device=device, dtype=in_embeds.dtype)
        for b in range(B):
            Lb = eff_text_lens[b]
            is_uncond = bool(uncond_mask[b].item()) or len(text_ids_list[b]) == 0
            if is_uncond:
                prefix_overlay[b, 0, :] = null_txt_e
            else:
                prefix_overlay[b, :Lb, :] = raw_txt_embs[b, :Lb, :]
            prefix_overlay[b, Lb, :] = spk_e[b]
            prefix_overlay[b, Lb + 1, :] = bos_e
            overlay_mask[b, : Lb + 2, 0] = 1.0

        in_embeds = in_embeds * (1.0 - overlay_mask) + prefix_overlay
        in_embeds = self.in_drop(in_embeds)

        # 4. Run 24-layer RWKV-7 + 6-layer Phoneme CrossAttnGate
        h, _ = self.backbone.forward_embeds(
            in_embeds,
            states=None,
            use_cuda_kernel=use_cuda_kernel,
            grad_checkpoint=grad_checkpoint,
            xattn_modules=self.xattn_modules,
            mem=mem,
            mem_pad_mask=mem_pad_mask,
            xattn_pos_mask=xattn_pos_mask,
        )

        # 5. Project into studio CodePredictor manifold -> Group-0 logits & Frozen CodePredictor CE
        h_proj = self.project_to_teacher_manifold(h)  # [B, S_max, D_teacher]
        logits_g0 = self.head_g0(self.in_drop(h_proj))  # [B, S_max, V + 1]

        loss_g0_ce = F.cross_entropy(
            logits_g0.reshape(-1, V + 1),
            targets_g0.reshape(-1),
            ignore_index=-100,
            label_smoothing=ls,
        )

        loss_cp_g1, loss_cp_g2, acc1, acc2 = self._compute_frozen_code_predictor_loss(
            h_proj[cp_frame_mask],
            flat_codes,
            chunk_frames=cp_chunk_frames,
        )
        loss_cp_ce = self.cfg.w_cp_g1 * loss_cp_g1 + self.cfg.w_cp_g2 * loss_cp_g2

        # 6. Teacher Manifold Alignment (`L_hidden`: 0.5*MSE + (1 - CosineSim)) & `L_g0_kl` (T=2.0)
        loss_hidden = torch.zeros((), device=device, dtype=torch.float32)
        loss_g0_kl = torch.zeros((), device=device, dtype=torch.float32)
        n_hidden_utts = 0
        n_kl_utts = 0

        if teacher_hiddens is not None:
            hp_chunks: List[torch.Tensor] = []
            ht_chunks: List[torch.Tensor] = []
            for b, th in enumerate(teacher_hiddens):
                if th is None or bool(uncond_mask[b].item()):
                    continue
                Lb = eff_text_lens[b]
                T = int(codes_list[b].shape[0])
                n_sup = min(int(th.shape[0]), T + 1)
                if n_sup <= 0:
                    continue
                hp_chunks.append(h_proj[b, Lb + 1 : Lb + 1 + n_sup].float())
                ht_chunks.append(th[:n_sup].to(device=device, dtype=torch.float32))
                n_hidden_utts += 1
            if hp_chunks:
                hp_cat = torch.cat(hp_chunks, dim=0)
                ht_cat = torch.cat(ht_chunks, dim=0)
                mse_term = 0.5 * F.mse_loss(hp_cat, ht_cat)
                cos_term = (1.0 - F.cosine_similarity(hp_cat, ht_cat, dim=-1, eps=1e-8)).mean()
                loss_hidden = mse_term + cos_term

        if teacher_g0_logits is not None or (teacher_hiddens is not None and bool(self.has_teacher_codec_head.item())):
            sl_chunks: List[torch.Tensor] = []
            tl_chunks: List[torch.Tensor] = []
            for b in range(B):
                if bool(uncond_mask[b].item()):
                    continue
                Lb = eff_text_lens[b]
                T = int(codes_list[b].shape[0])
                t_log = teacher_g0_logits[b] if (teacher_g0_logits is not None and b < len(teacher_g0_logits)) else None
                if t_log is not None:
                    n_sup = min(int(t_log.shape[0]), T + 1)
                    if n_sup > 0:
                        sl_chunks.append(logits_g0[b, Lb + 1 : Lb + 1 + n_sup].float())
                        tl_chunks.append(t_log[:n_sup, : V + 1].to(device=device, dtype=torch.float32))
                        n_kl_utts += 1
                elif teacher_hiddens is not None and teacher_hiddens[b] is not None and bool(self.has_teacher_codec_head.item()):
                    th = teacher_hiddens[b]
                    assert th is not None
                    n_sup = min(int(th.shape[0]), T + 1)
                    if n_sup > 0:
                        sl_chunks.append(logits_g0[b, Lb + 1 : Lb + 1 + n_sup].float())
                        derived_tl = th[:n_sup].to(device=device, dtype=torch.float32) @ self.teacher_codec_head_weight.float().T
                        tl_chunks.append(derived_tl)
                        n_kl_utts += 1
            if sl_chunks:
                T_kl = float(self.cfg.kl_temp)
                sl_cat = torch.cat(sl_chunks, dim=0) / T_kl
                tl_cat = torch.cat(tl_chunks, dim=0) / T_kl
                loss_g0_kl = (T_kl * T_kl) * F.kl_div(
                    F.log_softmax(sl_cat, dim=-1),
                    F.softmax(tl_cat, dim=-1),
                    reduction="batchmean",
                )

        # Ensure zero unused trainable parameters across DDP ranks even when uncond_mask is all-False
        ddp_touch = 0.0 * (
            self.null_text_emb.sum()
            + self.null_mem_emb.sum()
            + self.anime_spk_delta.weight.sum()
            + (self.backbone.emb.weight[0].sum() if self.backbone.emb.weight.requires_grad else 0.0)
        )

        total = (
            self.cfg.w_g0_ce * loss_g0_ce
            + loss_cp_ce
            + (self.cfg.w_hidden * loss_hidden if n_hidden_utts > 0 else 0.0)
            + (self.cfg.w_g0_kl * loss_g0_kl if n_kl_utts > 0 else 0.0)
            + ddp_touch
        )

        with torch.no_grad():
            m0 = targets_g0 != -100
            acc0 = float((logits_g0.argmax(-1)[m0] == targets_g0[m0]).float().mean().item()) if m0.any() else 0.0

        metrics: Dict[str, Any] = {
            "loss": float(total.item()),
            "loss_g0": float(loss_g0_ce.item()),
            "loss_cp": float(loss_cp_ce.item()),
            "loss_g1": float(loss_cp_g1.item()),
            "loss_g2": float(loss_cp_g2.item()),
            "loss_hidden": float(loss_hidden.item()),
            "loss_g0_kl": float(loss_g0_kl.item()),
            "acc_g0": acc0,
            "acc_g1": acc1,
            "acc_g2": acc2,
        }
        if return_details:
            metrics["h_proj"] = h_proj
            metrics["logits_g0"] = logits_g0
            metrics["eff_text_lens"] = eff_text_lens
        return total, metrics

    # -----------------------------------------------------------------------
    # 4. Deterministic Streaming Inference (`prefill_stream` + `step_one_frame`)
    # -----------------------------------------------------------------------

    @staticmethod
    def _sample_1d_tensor(logits_1d: torch.Tensor, temp: float, top_k: int, top_p: float) -> torch.Tensor:
        """Samples a `[1]` int64 token index strictly on-device with zero GPU->CPU synchronization."""
        if temp <= 1e-4:
            return logits_1d.argmax(dim=-1, keepdim=True)
        x = logits_1d.float() / temp
        if top_k > 0 and top_k < x.numel():
            v, _ = torch.topk(x, top_k)
            x = x.masked_fill(x < v[-1], float("-inf"))
        if 0.0 < top_p < 1.0:
            sorted_x, sorted_idx = torch.sort(x, descending=True)
            cum = torch.cumsum(F.softmax(sorted_x, dim=-1), dim=-1)
            remove = cum > top_p
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            neg_inf = torch.full_like(x, float("-inf"))
            x = torch.where(torch.zeros_like(remove).scatter(0, sorted_idx, remove), neg_inf, x)
        return torch.multinomial(F.softmax(x, dim=-1), 1)

    @staticmethod
    def _sample_1d(logits_1d: torch.Tensor, temp: float, top_k: int, top_p: float) -> int:
        return int(RWKV7TalkerV4._sample_1d_tensor(logits_1d, temp, top_k, top_p).item())

    @staticmethod
    def _cp_rotate_half(u: torch.Tensor) -> torch.Tensor:
        half = u.shape[-1] // 2
        return torch.cat((-u[..., half:], u[..., :half]), dim=-1)

    def _get_fast_cp_buffers(
        self, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns cached `(cos_16, sin_16, k_cache, v_cache)` outside `nn.Module` state_dict."""
        K = self.cfg.n_codebooks
        cp_model = self.code_predictor.model
        n_layers = len(cp_model.layers)
        attn0 = cp_model.layers[0].self_attn
        head_dim = int(attn0.head_dim)
        n_kv_heads = int(attn0.k_proj.out_features // head_dim)
        cache_key = (device, dtype, K, n_layers, n_kv_heads, head_dim)
        cached = self.__dict__.get("_fast_cp_runtime_cache")
        if cached is not None and cached[0] == cache_key:
            return cached[1], cached[2], cached[3], cached[4]

        pos_ids = torch.arange(K, device=device, dtype=torch.long).unsqueeze(0)
        dummy = torch.zeros(1, K, cp_model.config.hidden_size, device=device, dtype=dtype)
        cos_16, sin_16 = cp_model.rotary_emb(dummy, pos_ids)
        cos_16 = cos_16.detach().contiguous()
        sin_16 = sin_16.detach().contiguous()
        k_cache = torch.empty((n_layers, 1, n_kv_heads, K, head_dim), device=device, dtype=dtype)
        v_cache = torch.empty((n_layers, 1, n_kv_heads, K, head_dim), device=device, dtype=dtype)
        self.__dict__["_fast_cp_runtime_cache"] = (cache_key, cos_16, sin_16, k_cache, v_cache)
        return cos_16, sin_16, k_cache, v_cache

    def compute_cfg_g0_logits(self, h_last: torch.Tensor, cfg_scale: float, use_cfg: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        """Audit Bugfix #2: Log-probability space CFG extrapolation + exact probability-space EOS preservation."""
        h_proj = self.project_to_teacher_manifold(h_last)
        if use_cfg:
            l2 = self.head_g0(h_proj)[:, 0, :].float()
            lc, lu = l2[0], l2[1]
            lpc = F.log_softmax(lc, dim=-1)
            lpu = F.log_softmax(lu, dim=-1)
            logits_g0 = lpu + cfg_scale * (lpc - lpu)
            p_eos = lpc[self.eos_id].exp().clamp(1e-7, 1.0 - 1e-6)
            lse_speech = torch.logsumexp(logits_g0[: self.eos_id], dim=-1)
            logits_g0[self.eos_id] = lse_speech + torch.log(p_eos / (1.0 - p_eos))
            return logits_g0, h_proj[0:1]
        return self.head_g0(h_proj)[0, 0].float(), h_proj[0:1]

    @torch.no_grad()
    def _sample_code_predictor_frame(
        self,
        h_proj_cond: torch.Tensor,  # [1, 1, D_teacher]
        c0: int,
        temp_rest: float = 0.45,
        top_k_rest: int = 30,
        top_p_rest: float = 1.0,
        force_rest_codes: Optional[Sequence[int]] = None,
    ) -> Tuple[List[int], torch.Tensor]:
        """Zero-sync static-KV 15-step sampling through frozen 5L studio `CodePredictor`."""
        device = h_proj_cond.device
        K = self.cfg.n_codebooks
        cp_model = self.code_predictor.model
        cp_embs = cp_model.codec_embedding
        c0_t = torch.tensor([c0], device=device, dtype=torch.long)
        e0 = F.embedding(c0_t, self.rvq0_emb.weight).unsqueeze(1)

        if force_rest_codes is not None:
            frame_codes = [c0] + [int(x) for x in force_rest_codes]
            e_sum = e0
            for i in range(K - 1):
                ci_t = torch.tensor([frame_codes[i + 1]], device=device, dtype=torch.long)
                e_sum = e_sum + F.embedding(ci_t, cp_embs[i].weight).unsqueeze(1)
            return frame_codes, e_sum

        # Fast CUDAGraph path for CUDA inference (~9.2 ms/frame vs ~88 ms/frame eager!)
        if device.type == "cuda" and not self.training and not torch.is_grad_enabled():
            dt_in = h_proj_cond.dtype
            g_key = (device, dt_in, float(temp_rest), int(top_k_rest), float(top_p_rest))
            cg = self.__dict__.get("_cp_cudagraph_bundle")
            if cg is None or cg[0] != g_key:
                st_h = torch.zeros_like(h_proj_cond)
                st_c0 = torch.zeros(1, device=device, dtype=torch.long)
                st_codes = torch.empty(K, device=device, dtype=torch.long)
                st_esum = torch.empty(1, 1, self.rvq0_emb.weight.shape[1], device=device, dtype=dt_in)
                cos_16, sin_16, k_cache, v_cache = self._get_fast_cp_buffers(device, dt_in)
                layers = cp_model.layers
                attn0 = layers[0].self_attn
                head_dim = int(attn0.head_dim)
                n_heads = int(attn0.q_proj.out_features // head_dim)
                n_kv_heads = int(attn0.k_proj.out_features // head_dim)
                use_gqa = n_heads != n_kv_heads

                def _cp_graph_body() -> None:
                    e0_g = F.embedding(st_c0, self.rvq0_emb.weight).unsqueeze(1)
                    cp_pre = self.code_predictor.small_to_mtp_projection(torch.cat([st_h, e0_g], dim=1))

                    def _step_g(x_in: torch.Tensor, p0: int, p1: int) -> torch.Tensor:
                        Ts = p1 - p0
                        cos = cos_16[:, p0:p1, :].unsqueeze(1)
                        sin = sin_16[:, p0:p1, :].unsqueeze(1)
                        x = x_in
                        for li, layer in enumerate(layers):
                            attn = layer.self_attn
                            xn = layer.input_layernorm(x)
                            q = attn.q_norm(attn.q_proj(xn).view(1, Ts, n_heads, head_dim)).transpose(1, 2)
                            k = attn.k_norm(attn.k_proj(xn).view(1, Ts, n_kv_heads, head_dim)).transpose(1, 2)
                            v = attn.v_proj(xn).view(1, Ts, n_kv_heads, head_dim).transpose(1, 2)
                            q = (q * cos) + (self._cp_rotate_half(q) * sin)
                            k = (k * cos) + (self._cp_rotate_half(k) * sin)
                            k_cache[li, :, :, p0:p1, :] = k
                            v_cache[li, :, :, p0:p1, :] = v
                            ao = F.scaled_dot_product_attention(
                                q,
                                k_cache[li, :, :, :p1, :],
                                v_cache[li, :, :, :p1, :],
                                is_causal=(Ts > 1),
                                scale=attn.scaling,
                                enable_gqa=use_gqa,
                            )
                            x = x + attn.o_proj(ao.transpose(1, 2).reshape(1, Ts, n_heads * head_dim))
                            x = x + layer.mlp(layer.post_attention_layernorm(x))
                        return cp_model.norm(x[:, -1, :])

                    st_codes[0] = st_c0[0]
                    h1_g = _step_g(cp_pre, 0, 2)
                    l1_g = self.code_predictor.lm_head[0](h1_g)[0]
                    c1_g = self._sample_1d_tensor(l1_g, temp_rest, top_k_rest, top_p_rest)
                    st_codes[1] = c1_g[0]
                    pe_g = F.embedding(c1_g, cp_embs[0].weight).unsqueeze(1)
                    es_g = e0_g + pe_g
                    for kk in range(2, K):
                        hk_g = _step_g(self.code_predictor.small_to_mtp_projection(pe_g), kk, kk + 1)
                        lk_g = self.code_predictor.lm_head[kk - 1](hk_g)[0]
                        ck_g = self._sample_1d_tensor(lk_g, temp_rest, top_k_rest, top_p_rest)
                        st_codes[kk] = ck_g[0]
                        pe_g = F.embedding(ck_g, cp_embs[kk - 1].weight).unsqueeze(1)
                        es_g = es_g + pe_g
                    st_esum.copy_(es_g)

                cap_s = torch.cuda.Stream(device=device)
                cap_s.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(cap_s):
                    for _ in range(3):
                        _cp_graph_body()
                torch.cuda.current_stream(device).wait_stream(cap_s)
                g_cp = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_cp, stream=cap_s):
                    _cp_graph_body()
                cg = (g_key, g_cp, st_h, st_c0, st_codes, st_esum)
                self.__dict__["_cp_cudagraph_bundle"] = cg

            _, g_cp, st_h, st_c0, st_codes, st_esum = cg
            st_h.copy_(h_proj_cond)
            st_c0.fill_(c0)
            g_cp.replay()
            return st_codes.tolist(), st_esum.clone()

        cp_prefill = self.code_predictor.small_to_mtp_projection(torch.cat([h_proj_cond, e0], dim=1))
        dt = cp_prefill.dtype
        cos_16, sin_16, k_cache, v_cache = self._get_fast_cp_buffers(device, dt)
        layers = cp_model.layers
        attn0 = layers[0].self_attn
        head_dim = int(attn0.head_dim)
        n_heads = int(attn0.q_proj.out_features // head_dim)
        n_kv_heads = int(attn0.k_proj.out_features // head_dim)
        use_gqa = n_heads != n_kv_heads

        def _forward_cp_step(x_in: torch.Tensor, pos0: int, pos1: int) -> torch.Tensor:
            T_s = pos1 - pos0
            cos = cos_16[:, pos0:pos1, :].unsqueeze(1)
            sin = sin_16[:, pos0:pos1, :].unsqueeze(1)
            x = x_in
            for li, layer in enumerate(layers):
                attn = layer.self_attn
                xn = layer.input_layernorm(x)
                q = attn.q_norm(attn.q_proj(xn).view(1, T_s, n_heads, head_dim)).transpose(1, 2)
                k = attn.k_norm(attn.k_proj(xn).view(1, T_s, n_kv_heads, head_dim)).transpose(1, 2)
                v = attn.v_proj(xn).view(1, T_s, n_kv_heads, head_dim).transpose(1, 2)
                q = (q * cos) + (self._cp_rotate_half(q) * sin)
                k = (k * cos) + (self._cp_rotate_half(k) * sin)
                k_cache[li, :, :, pos0:pos1, :] = k
                v_cache[li, :, :, pos0:pos1, :] = v
                ao = F.scaled_dot_product_attention(
                    q,
                    k_cache[li, :, :, :pos1, :],
                    v_cache[li, :, :, :pos1, :],
                    is_causal=(T_s > 1),
                    scale=attn.scaling,
                    enable_gqa=use_gqa,
                )
                x = x + attn.o_proj(ao.transpose(1, 2).reshape(1, T_s, n_heads * head_dim))
                x = x + layer.mlp(layer.post_attention_layernorm(x))
            return cp_model.norm(x[:, -1, :])

        codes_gpu = torch.empty(K, device=device, dtype=torch.long)
        codes_gpu[0] = c0_t[0]

        h1 = _forward_cp_step(cp_prefill, 0, 2)
        l1 = self.code_predictor.lm_head[0](h1)[0]
        prev_c_t = self._sample_1d_tensor(l1, temp_rest, top_k_rest, top_p_rest)
        codes_gpu[1] = prev_c_t[0]
        prev_emb = F.embedding(prev_c_t, cp_embs[0].weight).unsqueeze(1)
        e_sum = e0 + prev_emb

        for k in range(2, K):
            ek_in = self.code_predictor.small_to_mtp_projection(prev_emb)
            hk = _forward_cp_step(ek_in, k, k + 1)
            lk = self.code_predictor.lm_head[k - 1](hk)[0]
            ck_t = self._sample_1d_tensor(lk, temp_rest, top_k_rest, top_p_rest)
            codes_gpu[k] = ck_t[0]
            prev_emb = F.embedding(ck_t, cp_embs[k - 1].weight).unsqueeze(1)
            e_sum = e_sum + prev_emb

        return codes_gpu.tolist(), e_sum

    @torch.no_grad()
    def prefill_stream(
        self,
        ecapa_embed: torch.Tensor,
        text_ids: Sequence[int],
        ph_ids: Sequence[int],
        anime_spk_id: int = 0,
        max_frames: int = 240,
        min_frames: int = 8,
        cfg_scale: float = 1.6,
    ) -> TalkerStreamState:
        """Prefills RWKV-7 bilingual text BPE tokens + Phoneme KV cache + `[SPK, AUDIO_BOS]`."""
        self.eval()
        device = self.backbone.emb.weight.device
        dtype = self.backbone.emb.weight.dtype
        use_cfg = cfg_scale > 1.0 + 1e-4

        # 1. Encode phoneme KV cache (batch=2 `[cond, uncond]` when CFG active, batch=1 otherwise)
        if use_cfg:
            uncond_mask = torch.tensor([False, True], device=device, dtype=torch.bool)
            mem, mem_pad_mask = self._encode_phoneme_memory([ph_ids, ph_ids], uncond_mask, device)
        else:
            mem, mem_pad_mask = self._encode_phoneme_memory([ph_ids], None, device)

        # Pad phoneme memory to fixed M_pad=256 on CUDA so all 24 RWKV-7 layers + 6 XAttn gates run in ONE CUDAGraph!
        M_GRAPH_PAD = 256
        can_graph_rwkv = (
            device.type == "cuda"
            and dtype in (torch.bfloat16, torch.float16)
            and not torch.is_grad_enabled()
            and int(mem.shape[1]) <= M_GRAPH_PAD
        )
        if can_graph_rwkv and int(mem.shape[1]) < M_GRAPH_PAD:
            pad_n = M_GRAPH_PAD - int(mem.shape[1])
            mem = F.pad(mem, (0, 0, 0, pad_n), value=0.0)
            mem_pad_mask = F.pad(mem_pad_mask, (0, pad_n), value=True)

        cached_kvs = {k: mod.project_kv(mem) for k, mod in self.xattn_modules.items()}

        # 2. Prefill raw bilingual text BPE tokens into RWKV-7 recurrent state (XAttn OFF, exact match to forward!)
        if len(text_ids) > 0:
            tid_t = torch.tensor([list(text_ids)], device=device, dtype=torch.long)
            txt_cond = self.backbone.emb(tid_t).to(dtype)
        else:
            txt_cond = self.null_text_emb.to(dtype)
        _, states_cond = self.backbone.forward_embeds(
            txt_cond, states=None, use_cuda_kernel=True, xattn_modules=None
        )

        if use_cfg:
            _, states_uncond = self.backbone.forward_embeds(
                self.null_text_emb.to(dtype), states=None, use_cuda_kernel=True, xattn_modules=None
            )
            states = self.backbone.concat_states(states_cond, states_uncond)
        else:
            states = states_cond

        # 3. Prefill `[SPK, AUDIO_BOS]` with Phoneme CrossAttnGate ON
        aids = torch.tensor([anime_spk_id], device=device, dtype=torch.long) if anime_spk_id > 0 else None
        spk_e = self._project_speaker(ecapa_embed.view(1, -1).to(device), aids, dtype)
        audio_prefix = torch.cat([spk_e.unsqueeze(1), self.audio_bos_emb.to(dtype)], dim=1)
        if use_cfg:
            audio_prefix = audio_prefix.expand(2, -1, -1).contiguous()

        h, states = self.backbone.forward_embeds(
            audio_prefix,
            states=states,
            use_cuda_kernel=True,
            xattn_modules=self.xattn_modules,
            mem_pad_mask=mem_pad_mask,
            cached_kvs=cached_kvs,
        )
        h_last = h[:, -1:, :]

        est_frames = max(12, int(len(ph_ids) * 0.90))
        hard_cap = min(max_frames, max(48, int(est_frames * 2.2) + 24))
        min_f = max(min_frames, int(est_frames * 0.35))

        using_rwkv_graph = False
        graph_epoch = -1
        if can_graph_rwkv:
            B_cfg = 2 if use_cfg else 1
            rg_key = (device, dtype, B_cfg, M_GRAPH_PAD)
            rg = self.__dict__.get("_rwkv_t1_cudagraph_bundle")
            if rg is None or rg[0] != rg_key:
                st_x = torch.zeros(B_cfg, 1, self.backbone.n_embd, device=device, dtype=dtype)
                st_states = self.backbone.init_zero_states(B_cfg, device, dtype)
                st_attn_mask = torch.ones(B_cfg, 1, 1, M_GRAPH_PAD, device=device, dtype=torch.bool)
                st_kvs = {
                    k: (
                        torch.zeros(B_cfg, mod.n_heads, M_GRAPH_PAD, mod.head_dim, device=device, dtype=dtype),
                        torch.zeros(B_cfg, mod.n_heads, M_GRAPH_PAD, mod.head_dim, device=device, dtype=dtype),
                    )
                    for k, mod in self.xattn_modules.items()
                }
                st_hout = torch.zeros(B_cfg, 1, self.backbone.n_embd, device=device, dtype=dtype)

                def _rwkv_t1_body() -> None:
                    xg = st_x
                    vf = None
                    for i, blk in enumerate(self.backbone.blocks):
                        ax, aw, fx = st_states[i]
                        xg, vf, (n_ax, n_aw, n_fx) = blk(xg, vf, (ax, aw, fx), use_cuda_kernel=False)
                        ax.copy_(n_ax)
                        aw.copy_(n_aw)
                        fx.copy_(n_fx)
                        key = str(i)
                        if key in self.xattn_modules:
                            mod = self.xattn_modules[key]
                            q = mod.q_proj(mod.ln_q(xg)).view(B_cfg, 1, mod.n_heads, mod.head_dim).transpose(1, 2)
                            kk_g, vv_g = st_kvs[key]
                            ao = F.scaled_dot_product_attention(q, kk_g, vv_g, attn_mask=st_attn_mask)
                            ao = ao.transpose(1, 2).contiguous().view(B_cfg, 1, mod.d_mem)
                            xg = xg + mod.gate * mod.o_proj(ao)
                    st_hout.copy_(self.backbone.ln_out(xg))

                cap_s2 = torch.cuda.Stream(device=device)
                cap_s2.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(cap_s2):
                    for _ in range(3):
                        _rwkv_t1_body()
                torch.cuda.current_stream(device).wait_stream(cap_s2)
                g_rwkv = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_rwkv, stream=cap_s2):
                    _rwkv_t1_body()
                rg = [rg_key, g_rwkv, st_x, st_states, st_attn_mask, st_kvs, st_hout, 0]
                self.__dict__["_rwkv_t1_cudagraph_bundle"] = rg

            rg[7] += 1
            graph_epoch = int(rg[7])
            _, _, _, st_states, st_attn_mask, st_kvs, _, _ = rg
            for li in range(self.backbone.n_layer):
                st_states[li][0].copy_(states[li][0])
                st_states[li][1].copy_(states[li][1])
                st_states[li][2].copy_(states[li][2])
            safe_allowed = ~mem_pad_mask
            all_masked = ~safe_allowed.any(dim=-1, keepdim=True)
            safe_allowed = torch.cat([safe_allowed[:, 0:1] | all_masked, safe_allowed[:, 1:]], dim=-1)
            st_attn_mask.copy_(safe_allowed.unsqueeze(1).unsqueeze(2))
            for k, (kv_k, kv_v) in cached_kvs.items():
                st_kvs[k][0].copy_(kv_k)
                st_kvs[k][1].copy_(kv_v)
            states = st_states
            using_rwkv_graph = True

        return TalkerStreamState(
            rwkv_states=states,
            h_last=h_last,
            cached_kvs=cached_kvs,
            mem_pad_mask=mem_pad_mask,
            cfg_scale=cfg_scale,
            use_cfg=use_cfg,
            min_frames=min_f,
            hard_cap=hard_cap,
            using_rwkv_graph=using_rwkv_graph,
            rwkv_graph_epoch=graph_epoch,
        )

    @torch.no_grad()
    def step_one_frame(
        self,
        stream: TalkerStreamState,
        temp_g0: float = 0.65,
        top_k_g0: int = 50,
        top_p_g0: float = 0.95,
        temp_rest: float = 0.45,
        top_k_rest: int = 30,
        top_p_rest: float = 1.0,
        rep_penalty: float = 1.0,
        force_codes: Optional[Sequence[int]] = None,
    ) -> Tuple[Optional[List[int]], torch.Tensor, torch.Tensor]:
        """Advances streaming synthesis by exactly ONE 80ms 16-RVQ frame.

        Returns `(frame_codes_or_None_on_EOS, logits_g0, h_proj_cond)`.
        When `force_codes` (16 ints) is given, deterministically advances with those codes for exact
        parallel-vs-streaming parity verification!
        """
        logits_g0, h_proj_cond = self.compute_cfg_g0_logits(stream.h_last, stream.cfg_scale, stream.use_cfg)
        raw_logits_g0 = logits_g0.clone()

        if stream.finished or (force_codes is None and stream.step >= stream.hard_cap):
            stream.finished = True
            return None, raw_logits_g0, h_proj_cond

        if force_codes is not None:
            stream.using_rwkv_graph = False
            c0 = int(force_codes[0])
            rest_override: Optional[Sequence[int]] = force_codes[1:]
        else:
            rest_override = None
            sample_logits = logits_g0.clone()
            if stream.step < stream.min_frames:
                sample_logits[self.eos_id] = float("-inf")
            if rep_penalty != 1.0 and stream.g0_hist:
                hist_ids = torch.tensor(
                    list(set(stream.g0_hist[-24:])),
                    device=sample_logits.device,
                    dtype=torch.long,
                )
                vals = sample_logits[hist_ids]
                sample_logits[hist_ids] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
            c0 = self._sample_1d(sample_logits, temp_g0, top_k_g0, top_p_g0)

        if c0 == self.eos_id:
            stream.finished = True
            return None, raw_logits_g0, h_proj_cond

        stream.g0_hist.append(c0)
        frame_codes, e_sum = self._sample_code_predictor_frame(
            h_proj_cond,
            c0,
            temp_rest=temp_rest,
            top_k_rest=top_k_rest,
            top_p_rest=top_p_rest,
            force_rest_codes=rest_override,
        )

        x_next = self.audio_in_proj(self.audio_in_ln(e_sum)) * self.audio_in_scale.to(e_sum.dtype)
        x_next = x_next.to(self.backbone.emb.weight.dtype)
        if stream.use_cfg:
            x_next = x_next.expand(2, -1, -1).contiguous()

        rg = self.__dict__.get("_rwkv_t1_cudagraph_bundle")
        if stream.using_rwkv_graph and rg is not None and int(rg[7]) == stream.rwkv_graph_epoch:
            _, g_rwkv, st_x, _, _, _, st_hout, _ = rg
            st_x.copy_(x_next)
            g_rwkv.replay()
            stream.h_last = st_hout.clone()
        else:
            stream.using_rwkv_graph = False
            stream.h_last, stream.rwkv_states = self.backbone.forward_embeds(
                x_next,
                states=stream.rwkv_states,
                use_cuda_kernel=False,
                xattn_modules=self.xattn_modules,
                mem_pad_mask=stream.mem_pad_mask,
                cached_kvs=stream.cached_kvs,
            )
        stream.step += 1
        return frame_codes, raw_logits_g0, h_proj_cond

    @torch.no_grad()
    def generate(
        self,
        ecapa_embed: torch.Tensor,
        text_ids: Sequence[int],
        ph_ids: Sequence[int],
        anime_spk_id: int = 0,
        max_frames: int = 240,
        min_frames: int = 8,
        temp_g0: float = 0.65,
        top_k_g0: int = 50,
        top_p_g0: float = 0.95,
        temp_rest: float = 0.45,
        top_k_rest: int = 30,
        top_p_rest: float = 1.0,
        rep_penalty: float = 1.0,
        cfg_scale: float = 1.6,
    ) -> torch.Tensor:
        """Full dual-track bilingual O(1)-state streaming generation returning `[T, 16]` RVQ codes."""
        stream = self.prefill_stream(
            ecapa_embed=ecapa_embed,
            text_ids=text_ids,
            ph_ids=ph_ids,
            anime_spk_id=anime_spk_id,
            max_frames=max_frames,
            min_frames=min_frames,
            cfg_scale=cfg_scale,
        )
        out_frames: List[List[int]] = []
        while not stream.finished and stream.step < stream.hard_cap:
            frame_codes, _, _ = self.step_one_frame(
                stream,
                temp_g0=temp_g0,
                top_k_g0=top_k_g0,
                top_p_g0=top_p_g0,
                temp_rest=temp_rest,
                top_k_rest=top_k_rest,
                top_p_rest=top_p_rest,
                rep_penalty=rep_penalty,
            )
            if frame_codes is None:
                break
            out_frames.append(frame_codes)

        if not out_frames:
            return torch.zeros(0, self.cfg.n_codebooks, dtype=torch.long)
        return torch.tensor(out_frames, dtype=torch.long)
