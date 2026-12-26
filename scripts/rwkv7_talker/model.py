"""RWKV-7 0.4B 12Hz Multi-Channel Talker (borrowing RWKVTTS XY-LM delay pattern & zero-pad isolation).

Key architectural choices:
  1. Exact pretrained RWKV-7 g1d backbone (`rwkv7-g1d-0.4b-20260210-ctx8192.pth`, 24L, D=1024, H=16, N=64),
     using the exact same `rwkv_vocab_v20230424.txt` tokenizer as our 1.5B Puff Thinker.
  2. Two clean RVQ decoding heads sharing the exact same backbone & data format:
     - `delay3` (RWKVTTS XY-LM adapted for low-latency 12Hz 16-RVQ):
         Group 0 (RVQ-0 + EOS) at delay 0
         Group 1 (RVQ-1..7)    at delay 1 (+80 ms)
         Group 2 (RVQ-8..15)   at delay 2 (+160 ms)
       -> Single RWKV-7 step per 80 ms frame (zero serial 15-step CodePredictor!).
       -> Includes XY-LM `zero_embs()` padding isolation + EOS Flushing countdown + weighted RVQ CE loss.
     - `depth_rwkv` (0-frame extra delay, 100% pure RWKV-7):
         Main RWKV-7 0.4B predicts RVQ-0; tiny 2-layer RWKV-7 Depth Head (D=512, H=8)
         auto-regressively predicts RVQ-1..15 inside the same 80 ms frame.
  3. Built-in 8-speaker slots (`march7th`..`aventurine`) initialized from 1024-dim ECAPA mean vectors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from g2p_zh import VOCAB_SIZE as PINYIN_VOCAB_SIZE
from wkv7_hip_op import wkv7_run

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
ID_TO_SPEAKER = {v: k for k, v in SPEAKER_IDS.items()}


class RWKV7TimeMix(nn.Module):
    def __init__(self, layer_id: int, n_embd: int, head_size: int = 64, d_decay: int = 64, d_iclr: int = 64, d_val: int = 32, d_gate: int = 128) -> None:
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
        use_hip: bool = True,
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

        if torch.is_autocast_enabled() and use_hip and T > 1:
            r4, w4, k4, v4, a4, b4 = [z.to(torch.bfloat16) for z in (r4, w4, k4, v4, a4, b4)]

        y4, next_wkv_state = wkv7_run(r4, w4, k4, v4, a4, b4, wkv_state, use_hip=use_hip)
        y = y4.view(B * T, C)
        y = self.ln_x(y).view(B, T, C)

        # Residual r_k bonus term (exact RWKV-7 formulation)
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
    def __init__(self, layer_id: int, n_embd: int, head_size: int, d_ffn: int, d_decay: int, d_iclr: int, d_val: int, d_gate: int) -> None:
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
        use_hip: bool = True,
    ):
        if self.layer_id == 0:
            x = self.ln0(x)
        att_x_prev, att_wkv, ffn_x_prev = state if state is not None else (None, None, None)
        dx, v_first, next_att_x, next_wkv = self.att(self.ln1(x), v_first, att_x_prev, att_wkv, use_hip=use_hip)
        x = x + dx
        dx2, next_ffn_x = self.ffn(self.ln2(x), ffn_x_prev)
        x = x + dx2
        return x, v_first, (next_att_x, next_wkv, next_ffn_x)


class PinyinEncoder(nn.Module):
    """Compact contextual Pinyin phoneme encoder (~3.5M params, ~0.2ms/sentence)."""

    def __init__(self, vocab_size: int = PINYIN_VOCAB_SIZE, d_model: int = 512, n_layers: int = 2, n_heads: int = 8, dropout: float = 0.1) -> None:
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
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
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
        """ph_ids: [B, M] long, pad_mask: [B, M] bool (True = padded)."""
        x = self.emb(ph_ids) * math.sqrt(self.d_model)
        x = x + self._sinusoidal_pe(ph_ids.shape[1], self.d_model, x.device, x.dtype)
        # Zero padded positions before and between Conv1d layers so right-padding never leaks into <eos>
        valid = (~pad_mask).unsqueeze(-1).to(x.dtype)
        valid_t = valid.transpose(1, 2)
        c = (x * valid).transpose(1, 2)
        c = self.conv[2](self.conv[1](self.conv[0](c))) * valid_t
        c = (self.conv[4](self.conv[3](c)) * valid_t).transpose(1, 2)
        x = self.conv_ln(x + c) * valid
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.ln_out(x) * valid


class SyllableEncoder(nn.Module):
    """Atomic compositional Chinese Syllable encoder (~3.5M params, 3x shorter memory than flat phonemes).

    Each character slot is a triple [ini_or_tok_id, fin_id, tone_id] over the disjoint Pinyin vocab
    (padding_idx=0). Sums Initial + Final + Tone into ONE atomic vector so Cross-Attention never splits
    consonant, vowel, and tone across separate memory slots!
    """

    def __init__(self, vocab_size: int = PINYIN_VOCAB_SIZE, d_model: int = 512, n_layers: int = 2, n_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.emb_ln = nn.LayerNorm(d_model)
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
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, triples: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """triples: [B, M, 3] long, pad_mask: [B, M] bool (True = padded)."""
        valid = (~pad_mask).unsqueeze(-1).to(self.emb.weight.dtype)
        valid_t = valid.transpose(1, 2)
        e_sum = self.emb(triples[..., 0]) + self.emb(triples[..., 1]) + self.emb(triples[..., 2])
        x = (self.emb_ln(e_sum) + PinyinEncoder._sinusoidal_pe(triples.shape[1], self.d_model, e_sum.device, e_sum.dtype)) * valid
        c = (x * valid).transpose(1, 2)
        c = self.conv[2](self.conv[1](self.conv[0](c))) * valid_t
        c = (self.conv[4](self.conv[3](c)) * valid_t).transpose(1, 2)
        x = self.conv_ln(x + c) * valid
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.ln_out(x) * valid


class CrossAttnGate(nn.Module):
    """Lightweight RWKV-to-Phoneme/Syllable Cross-Attention (~2.1M params/layer, <0.02ms/step with cached KV)."""

    def __init__(self, d_rwkv: int = 1024, d_mem: int = 512, n_heads: int = 8, dropout: float = 0.1, init_gate: float = 0.25) -> None:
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
        return_attn: bool = False,
        uncond_mask: Optional[torch.Tensor] = None,
    ):
        B, T, _ = x.shape
        q = self.q_proj(self.ln_q(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, Dh]
        k, v = cached_kv if cached_kv is not None else self.project_kv(mem)
        if return_attn:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.head_dim ** -0.5)
            if pad_mask is not None:
                scores = scores.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), -1e9)
            attn = F.softmax(scores, dim=-1)  # [B, H, T, M] fp32
            attn_d = F.dropout(attn, p=self.dropout, training=self.training)
            out = torch.matmul(attn_d.to(v.dtype), v)
            out = out.transpose(1, 2).contiguous().view(B, T, self.d_mem)
            delta = self.gate * self.drop(self.o_proj(out))
            if uncond_mask is not None:
                delta = delta * (~uncond_mask).view(B, 1, 1).to(delta.dtype)
            return x + delta, attn
        attn_mask = None
        if pad_mask is not None:
            # SDPA boolean mask: True = allowed, False = masked out
            attn_mask = (~pad_mask).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, M]
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_mem)
        delta = self.gate * self.drop(self.o_proj(out))
        if uncond_mask is not None:
            delta = delta * (~uncond_mask).view(B, 1, 1).to(delta.dtype)
        return x + delta


class RWKV7Backbone(nn.Module):
    """Exact RWKV-7 g1 backbone loading official BlinkDL `.pth` checkpoints with zero mismatch."""

    def __init__(
        self,
        vocab_size: int,
        n_layer: int,
        n_embd: int,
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
        assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"
        return model

    def forward_embeds(
        self,
        x: torch.Tensor,
        states: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
        use_hip: bool = True,
        grad_checkpoint: bool = False,
        xattn_modules: Optional[nn.ModuleDict] = None,
        mem: Optional[torch.Tensor] = None,
        mem_pad_mask: Optional[torch.Tensor] = None,
        cached_kvs: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
        attn_out: Optional[List[torch.Tensor]] = None,
        uncond_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        v_first = None
        new_states = []
        for i, blk in enumerate(self.blocks):
            st = states[i] if states is not None else None
            if grad_checkpoint and self.training and states is None:
                def _run(inp, vf, b=blk):
                    out, vf_out, _ = b(inp, vf, None, use_hip=use_hip)
                    return out, vf_out
                x, v_first = torch.utils.checkpoint.checkpoint(_run, x, v_first, use_reentrant=False)
                new_states.append(None)
            else:
                x, v_first, nst = blk(x, v_first, st, use_hip=use_hip)
                new_states.append(nst)
            if xattn_modules is not None:
                key = str(i)
                if key in xattn_modules:
                    ckv = cached_kvs.get(key) if cached_kvs is not None else None
                    if attn_out is not None:
                        x, aw = xattn_modules[key](
                            x, mem=mem, pad_mask=mem_pad_mask, cached_kv=ckv, return_attn=True, uncond_mask=uncond_mask
                        )
                        attn_out.append(aw)
                    else:
                        x = xattn_modules[key](
                            x, mem=mem, pad_mask=mem_pad_mask, cached_kv=ckv, uncond_mask=uncond_mask
                        )
        return self.ln_out(x), new_states


@dataclass
class TalkerConfig:
    arch_mode: str = "pinyin_xattn_depth_rwkv"  # "delay3" | "depth_rwkv" | "dual_depth_rwkv" | "pinyin_xattn_depth_rwkv" | "pinyin_pure_rwkv"
    n_codebooks: int = 16
    codebook_size: int = 2048
    n_speakers: int = 8
    # Loss weights (fixing XY-LM equal-weight pitfall): prioritize semantic RVQ-0!
    w_g0: float = 1.0
    w_g1: float = 0.45   # averaged over RVQ 1..7
    w_g2: float = 0.20   # averaged over RVQ 8..15
    label_smoothing: float = 0.05
    dropout: float = 0.10
    # Structured audio-input dropout during training (kills unconditional audio LM shortcut!)
    audio_drop_all_prob: float = 0.25
    audio_drop_fine_prob: float = 0.30
    audio_emb_scale: float = 0.25
    # Dual-stream pacing (used for dual_depth_rwkv & pinyin_pure_rwkv)
    dual_lookahead: int = 12
    dual_pace: int = 1
    # Cross-attention settings (used for pinyin_xattn_depth_rwkv & syllable_xattn_depth_rwkv)
    pinyin_vocab_size: int = PINYIN_VOCAB_SIZE
    xattn_dim: int = 512
    xattn_layers: Tuple[int, ...] = (3, 9, 15, 21)
    xattn_init_gate: float = 0.25
    # Guided diagonal attention loss (Tachibana DC-TTS) for syllable_xattn_depth_rwkv
    w_guide: float = 0.0
    guided_heads: int = 4
    guide_sigma: float = 0.22
    # Classifier-Free Guidance (CFG) text-conditioning drop probability during training
    cfg_drop_prob: float = 0.0
    # Delay-3 group boundaries
    g1_end: int = 8      # RVQ 1..7 -> delay 1; RVQ 8..15 -> delay 2
    # Depth RWKV head settings (used for depth_rwkv, dual_depth_rwkv, pinyin_xattn_depth_rwkv, pinyin_pure_rwkv)
    depth_layers: int = 2
    depth_dim: int = 512


class RWKV7Talker12Hz(nn.Module):
    """RWKV-7 0.4B 12Hz 16-RVQ Multi-Speaker Streaming Talker."""

    def __init__(self, backbone: RWKV7Backbone, cfg: TalkerConfig) -> None:
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg
        D = backbone.n_embd
        V = cfg.codebook_size  # 2048

        self.eos_id = V          # 2048 (only in RVQ-0)
        self.pad_g0 = V + 1      # 2049 (zeroed pad embedding)
        self.pad_other = V       # 2048 (zeroed pad embedding for RVQ 1..15)

        # Built-in speaker slots + AUDIO_BOS + TEXT_EOS + TEXT_MARKER control tokens
        self.spk_emb = nn.Embedding(cfg.n_speakers, D)
        self.audio_bos_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.text_eos_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.text_marker_emb = nn.Parameter(torch.zeros(1, 1, D))
        self.in_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

        # Multi-channel RVQ embeddings (with XY-LM padding_idx zeroing!)
        self.rvq_embs = nn.ModuleList()
        self.rvq_embs.append(nn.Embedding(V + 2, D, padding_idx=self.pad_g0))
        for _ in range(1, cfg.n_codebooks):
            self.rvq_embs.append(nn.Embedding(V + 1, D, padding_idx=self.pad_other))

        # Output head for RVQ-0 (0..2047 + EOS=2048)
        self.head_g0 = nn.Linear(D, V + 1, bias=False)

        if cfg.arch_mode == "delay3":
            # Single fused linear projection for RVQ 1..15 -> [B, T, 15 * 2048]
            self.head_rest = nn.Linear(D, (cfg.n_codebooks - 1) * V, bias=False)
            self.depth_in_proj = None
            self.depth_blocks = None
            self.depth_ln_out = None
            self.depth_step_emb = None
            self.depth_heads = None
            self.depth_drop = nn.Identity()
        elif cfg.arch_mode in ("depth_rwkv", "dual_depth_rwkv", "pinyin_xattn_depth_rwkv", "syllable_xattn_depth_rwkv", "pinyin_pure_rwkv"):
            # Tiny 2-layer pure RWKV-7 Depth Head running 16 intra-frame steps (0ms extra frame delay!)
            Dd = cfg.depth_dim
            self.head_rest = None
            self.depth_in_proj = nn.Linear(D, Dd, bias=False)
            self.depth_code_embs = nn.ModuleList([nn.Embedding(V, Dd) for _ in range(cfg.n_codebooks - 1)])
            self.depth_step_emb = nn.Embedding(cfg.n_codebooks, Dd)
            self.depth_blocks = nn.ModuleList([
                RWKV7Block(i, Dd, head_size=64, d_ffn=Dd * 3, d_decay=32, d_iclr=32, d_val=32, d_gate=64)
                for i in range(cfg.depth_layers)
            ])
            self.depth_ln_out = nn.LayerNorm(Dd)
            self.depth_heads = nn.ModuleList([nn.Linear(Dd, V, bias=False) for _ in range(cfg.n_codebooks - 1)])
            self.depth_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()
        else:
            raise ValueError(f"Unknown arch_mode: {cfg.arch_mode}")

        # Phoneme / Syllable modules
        if cfg.arch_mode == "pinyin_xattn_depth_rwkv":
            self.pinyin_enc = PinyinEncoder(cfg.pinyin_vocab_size, cfg.xattn_dim, n_layers=2, n_heads=8, dropout=cfg.dropout)
            self.xattn_modules = nn.ModuleDict({
                str(li): CrossAttnGate(D, cfg.xattn_dim, n_heads=8, dropout=cfg.dropout, init_gate=cfg.xattn_init_gate)
                for li in cfg.xattn_layers
            })
            self.pinyin_emb = None
        elif cfg.arch_mode == "syllable_xattn_depth_rwkv":
            self.pinyin_enc = SyllableEncoder(cfg.pinyin_vocab_size, cfg.xattn_dim, n_layers=2, n_heads=8, dropout=cfg.dropout)
            self.xattn_modules = nn.ModuleDict({
                str(li): CrossAttnGate(D, cfg.xattn_dim, n_heads=8, dropout=cfg.dropout, init_gate=cfg.xattn_init_gate)
                for li in cfg.xattn_layers
            })
            self.pinyin_emb = None
        elif cfg.arch_mode == "pinyin_pure_rwkv":
            self.pinyin_enc = None
            self.xattn_modules = None
            self.pinyin_emb = nn.Embedding(cfg.pinyin_vocab_size, D, padding_idx=0)
        else:
            self.pinyin_enc = None
            self.xattn_modules = None
            self.pinyin_emb = None

        self._init_new_params()
        self.zero_embs()

    def _init_new_params(self) -> None:
        with torch.no_grad():
            emb_std = float(self.backbone.emb.weight.float().std().item())
            scale = min(max(emb_std, 0.01), 0.05)
            nn.init.normal_(self.spk_emb.weight, 0.0, scale)
            nn.init.normal_(self.audio_bos_emb, 0.0, scale)
            nn.init.normal_(self.text_eos_emb, 0.0, scale)
            self.text_marker_emb.zero_()
            for emb in self.rvq_embs:
                nn.init.normal_(emb.weight, 0.0, scale / 4.0)
            nn.init.normal_(self.head_g0.weight, 0.0, 0.02)
            if self.head_rest is not None:
                nn.init.normal_(self.head_rest.weight, 0.0, 0.02)
            if self.depth_blocks is not None:
                for p in self.depth_blocks.parameters():
                    if p.dim() >= 2:
                        nn.init.normal_(p, 0.0, 0.02)
                for h in self.depth_heads:
                    nn.init.normal_(h.weight, 0.0, 0.02)
                for e in self.depth_code_embs:
                    nn.init.normal_(e.weight, 0.0, 0.02)
                nn.init.normal_(self.depth_step_emb.weight, 0.0, 0.02)

    @torch.no_grad()
    def init_speakers_from_ecapa(self, ecapa_pt: str | Path) -> None:
        """Initialize speaker slots [0..7] from 1024-dim mean ECAPA vectors matched to emb norm."""
        data = torch.load(str(ecapa_pt), map_location="cpu", weights_only=False)
        target_norm = float(self.backbone.emb.weight.float().norm(dim=-1).mean().item())
        for spk_name, sid in SPEAKER_IDS.items():
            if spk_name in data:
                vec = data[spk_name]["embed"].float()
                if vec.numel() == self.spk_emb.weight.shape[1]:
                    vec = vec * (target_norm / (vec.norm() + 1e-8))
                    self.spk_emb.weight[sid].copy_(vec.to(self.spk_emb.weight.dtype))

    @torch.no_grad()
    def zero_embs(self) -> None:
        """XY-LM pad-isolation safeguard: keep pad embeddings strictly 0 so WKV state is never polluted."""
        self.rvq_embs[0].weight[self.pad_g0].zero_()
        for k in range(1, self.cfg.n_codebooks):
            self.rvq_embs[k].weight[self.pad_other].zero_()

    def build_delay3_tensors(
        self,
        spk_ids: torch.Tensor,       # [B]
        text_ids_list: List[List[int]],
        codes_list: List[torch.Tensor],  # each [T_i, 16] long
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Builds exact zero-shift input embeddings [B, L, D], targets [B, L, 16], and valid_mask [B, L, 16].

        Sequence layout for utterance with text len M and audio len T (total L = 1 + M + 1 + T + 1):
          pos 0           : [SPK]
          pos 1..M        : text_ids
          pos M+1         : [AUDIO_BOS]                    -> targets: g0=c0[0],    g1=IGN,      g2=IGN
          pos M+2         : c0[0]                          -> targets: g0=c0[1],    g1=c1..7[0], g2=IGN
          pos M+3         : c0[1] + c1..7[0]               -> targets: g0=c0[2],    g1=c1..7[1], g2=c8..15[0]
          ...
          pos M+1+T       : c0[T-1] + c1..7[T-2] + c8..15[T-3] -> targets: g0=EOS,  g1=c1..7[T-1], g2=c8..15[T-2]
          pos M+2+T (fl1) : EOS + c1..7[T-1] + c8..15[T-2]     -> targets: g0=IGN,  g1=IGN,      g2=c8..15[T-1]
        """
        B = len(text_ids_list)
        K = self.cfg.n_codebooks
        g1_end = self.cfg.g1_end
        lens = [1 + len(txt) + 1 + int(c.shape[0]) + 1 for txt, c in zip(text_ids_list, codes_list)]
        L_max = max(lens)
        D = self.backbone.n_embd

        # Vectorized CPU index assembly -> single H2D copy + 16 batched embedding lookups (zero per-sample GPU loop)
        txt_ids_mat = torch.zeros(B, L_max, dtype=torch.long)
        txt_mask = torch.zeros(B, L_max, dtype=torch.bool)
        bos_pos = torch.empty(B, dtype=torch.long)
        g0_mat = torch.full((B, L_max), self.pad_g0, dtype=torch.long)
        rest_mat = torch.full((B, L_max, K - 1), self.pad_other, dtype=torch.long)
        targets = torch.full((B, L_max, K), -100, dtype=torch.long)

        for b in range(B):
            txt = text_ids_list[b]
            codes = codes_list[b]  # CPU [T, 16] long
            M = len(txt)
            T = int(codes.shape[0])
            p_bos = 1 + M
            bos_pos[b] = p_bos

            if M > 0:
                txt_ids_mat[b, 1 : 1 + M] = torch.tensor(txt, dtype=torch.long)
                txt_mask[b, 1 : 1 + M] = True

            # Inputs
            g0_mat[b, p_bos + 1 : p_bos + T + 1] = codes[:, 0]
            g0_mat[b, p_bos + T + 1] = self.eos_id
            rest_mat[b, p_bos + 2 : p_bos + T + 2, : g1_end - 1] = codes[:, 1:g1_end]
            if T > 1:
                rest_mat[b, p_bos + 3 : p_bos + T + 2, g1_end - 1 :] = codes[:-1, g1_end:K]

            # Targets
            targets[b, p_bos : p_bos + T, 0] = codes[:, 0]
            targets[b, p_bos + T, 0] = self.eos_id
            targets[b, p_bos + 1 : p_bos + T + 1, 1:g1_end] = codes[:, 1:g1_end]
            targets[b, p_bos + 2 : p_bos + T + 2, g1_end:K] = codes[:, g1_end:K]

        txt_ids_mat = txt_ids_mat.to(device, non_blocking=True)
        txt_mask = txt_mask.to(device, non_blocking=True)
        bos_pos = bos_pos.to(device, non_blocking=True)
        g0_mat = g0_mat.to(device, non_blocking=True)
        rest_mat = rest_mat.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # Build batched embeddings
        in_embeds = self.backbone.emb(txt_ids_mat) * txt_mask.unsqueeze(-1)
        b_idx = torch.arange(B, device=device)
        in_embeds[b_idx, 0] = self.spk_emb(spk_ids.to(device))
        in_embeds[b_idx, bos_pos] = self.audio_bos_emb[0, 0].to(in_embeds.dtype)
        in_embeds = in_embeds + self.rvq_embs[0](g0_mat)
        for k in range(1, K):
            in_embeds = in_embeds + self.rvq_embs[k](rest_mat[:, :, k - 1])

        return in_embeds, targets, torch.tensor(lens, dtype=torch.long, device=device)

    def forward_delay3_loss(
        self,
        spk_ids: torch.Tensor,
        text_ids_list: List[List[int]],
        codes_list: List[torch.Tensor],
        use_hip: bool = True,
        grad_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = spk_ids.device
        in_embeds, targets, _ = self.build_delay3_tensors(spk_ids, text_ids_list, codes_list, device)
        h, _ = self.backbone.forward_embeds(in_embeds, states=None, use_hip=use_hip, grad_checkpoint=grad_checkpoint)

        B, L, _ = h.shape
        V = self.cfg.codebook_size
        K = self.cfg.n_codebooks
        g1_end = self.cfg.g1_end
        ls = self.cfg.label_smoothing

        # Group 0 (RVQ-0 + EOS)
        logits_g0 = self.head_g0(h)  # [B, L, V+1]
        loss_g0 = F.cross_entropy(logits_g0.reshape(-1, V + 1), targets[:, :, 0].reshape(-1), ignore_index=-100, label_smoothing=ls)

        # Groups 1 & 2 via single fused projection
        logits_rest = self.head_rest(h).view(B, L, K - 1, V)
        # Group 1: channels 1..g1_end-1 -> indices 0..g1_end-2
        n_g1 = g1_end - 1
        loss_g1 = F.cross_entropy(
            logits_rest[:, :, :n_g1, :].reshape(-1, V),
            targets[:, :, 1:g1_end].reshape(-1),
            ignore_index=-100,
            label_smoothing=ls,
        )
        # Group 2: channels g1_end..K-1 -> indices n_g1..K-2
        loss_g2 = F.cross_entropy(
            logits_rest[:, :, n_g1:, :].reshape(-1, V),
            targets[:, :, g1_end:K].reshape(-1),
            ignore_index=-100,
            label_smoothing=ls,
        )

        total = self.cfg.w_g0 * loss_g0 + self.cfg.w_g1 * loss_g1 + self.cfg.w_g2 * loss_g2

        with torch.no_grad():
            m0 = targets[:, :, 0] != -100
            acc0 = (logits_g0.argmax(-1)[m0] == targets[:, :, 0][m0]).float().mean().item() if m0.any() else 0.0
            m1 = targets[:, :, 1:g1_end] != -100
            acc1 = (logits_rest[:, :, :n_g1, :].argmax(-1)[m1] == targets[:, :, 1:g1_end][m1]).float().mean().item() if m1.any() else 0.0
            m2 = targets[:, :, g1_end:K] != -100
            acc2 = (logits_rest[:, :, n_g1:, :].argmax(-1)[m2] == targets[:, :, g1_end:K][m2]).float().mean().item() if m2.any() else 0.0

        metrics = {
            "loss": float(total.item()),
            "loss_g0": float(loss_g0.item()),
            "loss_g1": float(loss_g1.item()),
            "loss_g2": float(loss_g2.item()),
            "acc_g0": acc0,
            "acc_g1": acc1,
            "acc_g2": acc2,
        }
        return total, metrics

    def forward_depth_rwkv_loss(
        self,
        spk_ids: torch.Tensor,
        text_ids_list: List[List[int]],
        codes_list: List[torch.Tensor],
        use_hip: bool = True,
        grad_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """0-frame delay pure RWKV-7 Talker + 2-layer pure RWKV-7 Depth Head loss."""
        device = spk_ids.device
        B = len(text_ids_list)
        K = self.cfg.n_codebooks
        V = self.cfg.codebook_size
        g1_end = self.cfg.g1_end
        ls = self.cfg.label_smoothing

        # Sequence length per sample: 1 ([SPK]) + M (text) + 1 ([AUDIO_BOS]) + T (audio frames)
        lens = [1 + len(txt) + 1 + int(c.shape[0]) for txt, c in zip(text_ids_list, codes_list)]
        L_max = max(lens)

        txt_ids_mat = torch.zeros(B, L_max, dtype=torch.long)
        txt_mask = torch.zeros(B, L_max, dtype=torch.bool)
        bos_pos = torch.empty(B, dtype=torch.long)
        g0_mat = torch.full((B, L_max), self.pad_g0, dtype=torch.long)
        rest_mat = torch.full((B, L_max, K - 1), self.pad_other, dtype=torch.long)
        targets_g0 = torch.full((B, L_max), -100, dtype=torch.long)
        frame_mask = torch.zeros(B, L_max, dtype=torch.bool)
        flat_codes_list: List[torch.Tensor] = []

        for b in range(B):
            txt = text_ids_list[b]
            codes = codes_list[b]  # CPU [T, 16]
            M = len(txt)
            T = int(codes.shape[0])
            p_bos = 1 + M
            bos_pos[b] = p_bos

            if M > 0:
                txt_ids_mat[b, 1 : 1 + M] = torch.tensor(txt, dtype=torch.long)
                txt_mask[b, 1 : 1 + M] = True

            # At pos p_bos+1..p_bos+T-1 feed frame 0..T-2 (all 16 codebooks summed); pos p_bos+T feeds frame T-1 -> predicts EOS
            g0_mat[b, p_bos + 1 : p_bos + T + 1] = codes[:, 0]
            rest_mat[b, p_bos + 1 : p_bos + T + 1, :] = codes[:, 1:K]

            # Targets for g0: pos p_bos..p_bos+T-1 -> c0[0..T-1]; pos p_bos+T -> EOS
            targets_g0[b, p_bos : p_bos + T] = codes[:, 0]
            targets_g0[b, p_bos + T] = self.eos_id
            frame_mask[b, p_bos : p_bos + T] = True
            flat_codes_list.append(codes)

        txt_ids_mat = txt_ids_mat.to(device, non_blocking=True)
        txt_mask = txt_mask.to(device, non_blocking=True)
        bos_pos = bos_pos.to(device, non_blocking=True)
        g0_mat = g0_mat.to(device, non_blocking=True)
        rest_mat = rest_mat.to(device, non_blocking=True)
        targets_g0 = targets_g0.to(device, non_blocking=True)
        frame_mask = frame_mask.to(device, non_blocking=True)
        flat_codes = torch.cat(flat_codes_list, dim=0).to(device, non_blocking=True)  # [N_frames, 16]

        in_embeds = self.backbone.emb(txt_ids_mat) * txt_mask.unsqueeze(-1)
        b_idx = torch.arange(B, device=device)
        in_embeds[b_idx, 0] = self.spk_emb(spk_ids.to(device))
        in_embeds[b_idx, bos_pos] = self.audio_bos_emb[0, 0].to(in_embeds.dtype)
        in_embeds = in_embeds + self.rvq_embs[0](g0_mat)
        for k in range(1, K):
            in_embeds = in_embeds + self.rvq_embs[k](rest_mat[:, :, k - 1])

        h, _ = self.backbone.forward_embeds(in_embeds, states=None, use_hip=use_hip, grad_checkpoint=grad_checkpoint)
        logits_g0 = self.head_g0(h)  # [B, L, V+1]
        loss_g0 = F.cross_entropy(logits_g0.reshape(-1, V + 1), targets_g0.reshape(-1), ignore_index=-100, label_smoothing=ls)

        # Intra-frame 2-layer pure RWKV-7 Depth Head over all N_frames simultaneously:
        #   step 0: depth_in_proj(h_frame)
        #   step 1: emb(c_0) -> output predicts c_1
        #   ...
        #   step 15: emb(c_14) -> output predicts c_15
        h_frames = h[frame_mask]  # [N_frames, D]
        N_f = h_frames.shape[0]
        step_ids = torch.arange(K, device=device)
        d_steps = [self.depth_in_proj(h_frames)]
        for k in range(K - 1):
            d_steps.append(self.depth_code_embs[k](flat_codes[:, k]))
        dx = torch.stack(d_steps, dim=1) + self.depth_step_emb(step_ids).unsqueeze(0)  # [N_f, 16, Dd]

        vf = None
        for blk in self.depth_blocks:
            dx, vf, _ = blk(dx, vf, None, use_hip=use_hip)
        dx = self.depth_ln_out(dx)  # [N_f, 16, Dd]

        loss_g1_sum = torch.zeros((), device=device, dtype=torch.float32)
        loss_g2_sum = torch.zeros((), device=device, dtype=torch.float32)
        acc1_hits, acc1_tot, acc2_hits, acc2_tot = 0, 0, 0, 0
        for k in range(1, K):
            # dx[:, k, :] saw h_frame + c_0..c_{k-1} -> predicts c_k!
            lk = self.depth_heads[k - 1](dx[:, k, :])  # [N_f, V]
            tk = flat_codes[:, k]
            ce_k = F.cross_entropy(lk, tk, label_smoothing=ls)
            if k < g1_end:
                loss_g1_sum = loss_g1_sum + ce_k
                with torch.no_grad():
                    acc1_hits += int((lk.argmax(-1) == tk).sum().item())
                    acc1_tot += N_f
            else:
                loss_g2_sum = loss_g2_sum + ce_k
                with torch.no_grad():
                    acc2_hits += int((lk.argmax(-1) == tk).sum().item())
                    acc2_tot += N_f

        loss_g1 = loss_g1_sum / float(g1_end - 1)
        loss_g2 = loss_g2_sum / float(K - g1_end)
        total = self.cfg.w_g0 * loss_g0 + self.cfg.w_g1 * loss_g1 + self.cfg.w_g2 * loss_g2

        with torch.no_grad():
            m0 = targets_g0 != -100
            acc0 = (logits_g0.argmax(-1)[m0] == targets_g0[m0]).float().mean().item() if m0.any() else 0.0

        metrics = {
            "loss": float(total.item()),
            "loss_g0": float(loss_g0.item()),
            "loss_g1": float(loss_g1.item()),
            "loss_g2": float(loss_g2.item()),
            "acc_g0": acc0,
            "acc_g1": acc1_hits / max(1, acc1_tot),
            "acc_g2": acc2_hits / max(1, acc2_tot),
        }
        return total, metrics

    def forward_dual_depth_rwkv_loss(
        self,
        spk_ids: torch.Tensor,
        text_ids_list: List[List[int]],
        codes_list: List[torch.Tensor],
        use_hip: bool = True,
        grad_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Dual-stream paced text + 0-frame delay pure RWKV-7 Depth Head loss.

        Sequence layout for text length M, audio frames T, lookahead K_pre (default 6), pace P (default 2):
          Prefix:
            pos 0                  : [SPK]
            pos 1..n_pre           : text[0..n_pre-1]   where n_pre = min(M, K_pre)
            pos n_pre+1            : [TEXT_EOS] (ONLY if M <= K_pre), else skipped
            pos p_bos              : [AUDIO_BOS]        -> predicts frame 0
          Audio stream (pos p_bos + 1 + t for t = 0..T-1, input carries frame[t] -> predicts frame[t+1] / EOS):
            If M > K_pre:
              rem = text[K_pre:] (len R = M - K_pre).
              For i = 0..R-1: at audio index t = i * pace (clamped < T): add emb(rem[i]) + text_marker_emb!
              At audio index t_eos = min(R * pace, T - 1): add text_eos_emb!
              (Wait: if R * pace == T, text_eos_emb lands on frame T-1? Better: clamp i*pace to T-1 so every
               character is always seen before EOS; in 97%+ utterances T >= R*pace + 10 anyway!)
        """
        device = spk_ids.device
        B = len(text_ids_list)
        K = self.cfg.n_codebooks
        V = self.cfg.codebook_size
        g1_end = self.cfg.g1_end
        ls = self.cfg.label_smoothing
        K_pre = self.cfg.dual_lookahead
        pace = self.cfg.dual_pace

        # Compute sequence lengths
        prefix_lens = []
        total_lens = []
        for txt, c in zip(text_ids_list, codes_list):
            M = len(txt)
            n_pre = min(M, K_pre)
            # [SPK] + text[0..n_pre-1] + (optional [TEXT_EOS] if all text fit in prefix) + [AUDIO_BOS]
            p_len = 1 + n_pre + (1 if M <= K_pre else 0) + 1
            prefix_lens.append(p_len)
            total_lens.append(p_len + int(c.shape[0]))
        L_max = max(total_lens)

        txt_ids_mat = torch.zeros(B, L_max, dtype=torch.long)
        txt_mask = torch.zeros(B, L_max, dtype=torch.bool)
        txt_marker_mask = torch.zeros(B, L_max, dtype=torch.bool)
        text_eos_mask = torch.zeros(B, L_max, dtype=torch.bool)
        bos_pos = torch.empty(B, dtype=torch.long)
        g0_mat = torch.full((B, L_max), self.pad_g0, dtype=torch.long)
        rest_mat = torch.full((B, L_max, K - 1), self.pad_other, dtype=torch.long)
        targets_g0 = torch.full((B, L_max), -100, dtype=torch.long)
        frame_mask = torch.zeros(B, L_max, dtype=torch.bool)
        flat_codes_list: List[torch.Tensor] = []

        for b in range(B):
            txt = text_ids_list[b]
            codes = codes_list[b]  # CPU [T, 16]
            M = len(txt)
            T = int(codes.shape[0])
            n_pre = min(M, K_pre)
            p_len = prefix_lens[b]
            p_bos = p_len - 1
            bos_pos[b] = p_bos

            if n_pre > 0:
                txt_ids_mat[b, 1 : 1 + n_pre] = torch.tensor(txt[:n_pre], dtype=torch.long)
                txt_mask[b, 1 : 1 + n_pre] = True
            if M <= K_pre:
                text_eos_mask[b, 1 + n_pre] = True
            else:
                rem = txt[K_pre:]
                R = len(rem)
                # Place rem[i] at audio frame pos p_bos + 1 + t (t = i * pace), and TEXT_EOS at t = R * pace
                # Note: if an unusually fast utterance has T <= R * pace, dynamically compress pace for that sample
                # so every text token is placed cleanly inside [0..T-1] without dropping characters.
                if R * pace < T:
                    for i, tid in enumerate(rem):
                        pos = p_bos + 1 + i * pace
                        txt_ids_mat[b, pos] = tid
                        txt_mask[b, pos] = True
                        txt_marker_mask[b, pos] = True
                    text_eos_mask[b, p_bos + 1 + R * pace] = True
                else:
                    # Fallback dense 1-per-frame placement for unusually fast speech
                    for i, tid in enumerate(rem):
                        if i < T:
                            pos = p_bos + 1 + i
                            txt_ids_mat[b, pos] = tid
                            txt_mask[b, pos] = True
                            txt_marker_mask[b, pos] = True
                    text_eos_mask[b, p_bos + T] = True

            # Audio frames at p_bos + 1 .. p_bos + T
            g0_mat[b, p_bos + 1 : p_bos + T + 1] = codes[:, 0]
            rest_mat[b, p_bos + 1 : p_bos + T + 1, :] = codes[:, 1:K]

            targets_g0[b, p_bos : p_bos + T] = codes[:, 0]
            targets_g0[b, p_bos + T] = self.eos_id
            frame_mask[b, p_bos : p_bos + T] = True
            flat_codes_list.append(codes)

        txt_ids_mat = txt_ids_mat.to(device, non_blocking=True)
        txt_mask = txt_mask.to(device, non_blocking=True)
        txt_marker_mask = txt_marker_mask.to(device, non_blocking=True)
        text_eos_mask = text_eos_mask.to(device, non_blocking=True)
        bos_pos = bos_pos.to(device, non_blocking=True)
        g0_mat = g0_mat.to(device, non_blocking=True)
        rest_mat = rest_mat.to(device, non_blocking=True)
        targets_g0 = targets_g0.to(device, non_blocking=True)
        frame_mask = frame_mask.to(device, non_blocking=True)
        flat_codes = torch.cat(flat_codes_list, dim=0).to(device, non_blocking=True)

        in_embeds = self.backbone.emb(txt_ids_mat) * txt_mask.unsqueeze(-1)
        in_embeds = in_embeds + self.text_marker_emb.to(in_embeds.dtype) * txt_marker_mask.unsqueeze(-1)
        in_embeds = in_embeds + self.text_eos_emb.to(in_embeds.dtype) * text_eos_mask.unsqueeze(-1)
        b_idx = torch.arange(B, device=device)
        in_embeds[b_idx, 0] = self.spk_emb(spk_ids.to(device))
        in_embeds[b_idx, bos_pos] = self.audio_bos_emb[0, 0].to(in_embeds.dtype)
        in_embeds = in_embeds + self.rvq_embs[0](g0_mat)
        for k in range(1, K):
            in_embeds = in_embeds + self.rvq_embs[k](rest_mat[:, :, k - 1])
        in_embeds = self.in_drop(in_embeds)

        h, _ = self.backbone.forward_embeds(in_embeds, states=None, use_hip=use_hip, grad_checkpoint=grad_checkpoint)
        logits_g0 = self.head_g0(self.in_drop(h))
        loss_g0 = F.cross_entropy(logits_g0.reshape(-1, V + 1), targets_g0.reshape(-1), ignore_index=-100, label_smoothing=ls)

        h_frames = h[frame_mask]
        N_f = h_frames.shape[0]
        step_ids = torch.arange(K, device=device)
        d_steps = [self.depth_in_proj(h_frames)]
        for k in range(K - 1):
            d_steps.append(self.depth_code_embs[k](flat_codes[:, k]))
        dx = self.depth_drop(torch.stack(d_steps, dim=1) + self.depth_step_emb(step_ids).unsqueeze(0))

        vf = None
        for blk in self.depth_blocks:
            dx, vf, _ = blk(dx, vf, None, use_hip=use_hip)
        dx = self.depth_drop(self.depth_ln_out(dx))

        loss_g1_sum = torch.zeros((), device=device, dtype=torch.float32)
        loss_g2_sum = torch.zeros((), device=device, dtype=torch.float32)
        acc1_hits, acc1_tot, acc2_hits, acc2_tot = 0, 0, 0, 0
        for k in range(1, K):
            lk = self.depth_heads[k - 1](dx[:, k, :])
            tk = flat_codes[:, k]
            ce_k = F.cross_entropy(lk, tk, label_smoothing=ls)
            if k < g1_end:
                loss_g1_sum = loss_g1_sum + ce_k
                with torch.no_grad():
                    acc1_hits += int((lk.argmax(-1) == tk).sum().item())
                    acc1_tot += N_f
            else:
                loss_g2_sum = loss_g2_sum + ce_k
                with torch.no_grad():
                    acc2_hits += int((lk.argmax(-1) == tk).sum().item())
                    acc2_tot += N_f

        loss_g1 = loss_g1_sum / float(g1_end - 1)
        loss_g2 = loss_g2_sum / float(K - g1_end)
        total = self.cfg.w_g0 * loss_g0 + self.cfg.w_g1 * loss_g1 + self.cfg.w_g2 * loss_g2

        with torch.no_grad():
            m0 = targets_g0 != -100
            acc0 = (logits_g0.argmax(-1)[m0] == targets_g0[m0]).float().mean().item() if m0.any() else 0.0

        return total, {
            "loss": float(total.item()),
            "loss_g0": float(loss_g0.item()),
            "loss_g1": float(loss_g1.item()),
            "loss_g2": float(loss_g2.item()),
            "acc_g0": acc0,
            "acc_g1": acc1_hits / max(1, acc1_tot),
            "acc_g2": acc2_hits / max(1, acc2_tot),
        }

    def _apply_audio_input_dropout(self, e_g0: torch.Tensor, e_fine: torch.Tensor) -> torch.Tensor:
        """Structured frame-level audio input dropout (with Inverted Dropout scaling) to prevent audio LM shortcut."""
        scale = self.cfg.audio_emb_scale
        if not self.training or (self.cfg.audio_drop_all_prob <= 0.0 and self.cfg.audio_drop_fine_prob <= 0.0):
            return (e_g0 + e_fine) * scale
        B, L, _ = e_g0.shape
        device = e_g0.device
        u = torch.rand(B, L, 1, device=device)
        keep_prob_all = 1.0 - self.cfg.audio_drop_all_prob
        keep_prob_fine = 1.0 - (self.cfg.audio_drop_all_prob + self.cfg.audio_drop_fine_prob)
        keep_all = (u >= self.cfg.audio_drop_all_prob).to(e_g0.dtype) * (1.0 / max(1e-3, keep_prob_all))
        keep_fine = (u >= (self.cfg.audio_drop_all_prob + self.cfg.audio_drop_fine_prob)).to(e_g0.dtype) * (1.0 / max(1e-3, keep_prob_fine))
        return (e_g0 * keep_all + e_fine * keep_fine) * scale

    def _compute_depth_loss(
        self,
        h_frames: torch.Tensor,
        flat_codes: torch.Tensor,
        use_hip: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        device = h_frames.device
        K = self.cfg.n_codebooks
        g1_end = self.cfg.g1_end
        ls = self.cfg.label_smoothing
        N_f = h_frames.shape[0]
        step_ids = torch.arange(K, device=device)
        d_steps = [self.depth_in_proj(h_frames)]
        for k in range(K - 1):
            d_steps.append(self.depth_code_embs[k](flat_codes[:, k]))
        dx = self.depth_drop(torch.stack(d_steps, dim=1) + self.depth_step_emb(step_ids).unsqueeze(0))

        vf = None
        for blk in self.depth_blocks:
            dx, vf, _ = blk(dx, vf, None, use_hip=use_hip)
        dx = self.depth_drop(self.depth_ln_out(dx))

        loss_g1_sum = torch.zeros((), device=device, dtype=torch.float32)
        loss_g2_sum = torch.zeros((), device=device, dtype=torch.float32)
        acc1_hits, acc1_tot, acc2_hits, acc2_tot = 0, 0, 0, 0
        for k in range(1, K):
            lk = self.depth_heads[k - 1](dx[:, k, :])
            tk = flat_codes[:, k]
            ce_k = F.cross_entropy(lk, tk, label_smoothing=ls)
            if k < g1_end:
                loss_g1_sum = loss_g1_sum + ce_k
                with torch.no_grad():
                    acc1_hits += int((lk.argmax(-1) == tk).sum().item())
                    acc1_tot += N_f
            else:
                loss_g2_sum = loss_g2_sum + ce_k
                with torch.no_grad():
                    acc2_hits += int((lk.argmax(-1) == tk).sum().item())
                    acc2_tot += N_f
        return (
            loss_g1_sum / float(g1_end - 1),
            loss_g2_sum / float(K - g1_end),
            acc1_hits / max(1, acc1_tot),
            acc2_hits / max(1, acc2_tot),
        )

    def forward_pinyin_xattn_loss(
        self,
        spk_ids: torch.Tensor,
        ph_ids_list: List[List[int]],
        codes_list: List[torch.Tensor],
        use_hip: bool = True,
        grad_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """RWKV-7 0.4B (O(1) audio state) + 4-layer Pinyin Cross-Attention + 2-layer RWKV-7 Depth Head."""
        device = spk_ids.device
        B = len(ph_ids_list)
        K = self.cfg.n_codebooks
        V = self.cfg.codebook_size
        ls = self.cfg.label_smoothing

        # 1. Encode Pinyin phonemes [B, M_max]
        M_max = max(len(p) for p in ph_ids_list)
        ph_mat = torch.zeros(B, M_max, dtype=torch.long)
        for b, p in enumerate(ph_ids_list):
            ph_mat[b, : len(p)] = torch.tensor(p, dtype=torch.long)
        ph_mat = ph_mat.to(device, non_blocking=True)
        mem_pad_mask = ph_mat == 0
        mem = self.pinyin_enc(ph_mat, mem_pad_mask)  # [B, M_max, d_mem]

        # 2. Compact audio-only RWKV sequence: [SPK], [AUDIO_BOS], frame[0..T-1] (len = T + 2)
        T_max = max(int(c.shape[0]) for c in codes_list)
        L_max = T_max + 2
        g0_mat = torch.full((B, L_max), self.pad_g0, dtype=torch.long)
        rest_mat = torch.full((B, L_max, K - 1), self.pad_other, dtype=torch.long)
        targets_g0 = torch.full((B, L_max), -100, dtype=torch.long)
        frame_mask = torch.zeros(B, L_max, dtype=torch.bool)
        flat_codes_list: List[torch.Tensor] = []

        for b, codes in enumerate(codes_list):
            T = int(codes.shape[0])
            # pos 0 = SPK, pos 1 = AUDIO_BOS -> predicts frame 0
            # pos 2..T+1 = frame[0..T-1] -> predicts frame[1..T-1], EOS
            g0_mat[b, 2 : 2 + T] = codes[:, 0]
            rest_mat[b, 2 : 2 + T, :] = codes[:, 1:K]
            targets_g0[b, 1 : 1 + T] = codes[:, 0]
            targets_g0[b, 1 + T] = self.eos_id
            frame_mask[b, 1 : 1 + T] = True
            flat_codes_list.append(codes)

        g0_mat = g0_mat.to(device, non_blocking=True)
        rest_mat = rest_mat.to(device, non_blocking=True)
        targets_g0 = targets_g0.to(device, non_blocking=True)
        frame_mask = frame_mask.to(device, non_blocking=True)
        flat_codes = torch.cat(flat_codes_list, dim=0).to(device, non_blocking=True)

        D = self.backbone.n_embd
        dtype = self.backbone.emb.weight.dtype
        e_g0 = self.rvq_embs[0](g0_mat)
        e_fine = torch.zeros_like(e_g0)
        for k in range(1, K):
            e_fine = e_fine + self.rvq_embs[k](rest_mat[:, :, k - 1])
        in_embeds = self._apply_audio_input_dropout(e_g0, e_fine)
        in_embeds[:, 0, :] = self.spk_emb(spk_ids.to(device)).to(in_embeds.dtype)
        in_embeds[:, 1, :] = self.audio_bos_emb[0, 0].to(in_embeds.dtype)
        in_embeds = self.in_drop(in_embeds)

        uncond_mask = None
        if self.training and self.cfg.cfg_drop_prob > 0.0:
            uncond_mask = torch.rand(B, device=device) < self.cfg.cfg_drop_prob

        h, _ = self.backbone.forward_embeds(
            in_embeds,
            states=None,
            use_hip=use_hip,
            grad_checkpoint=grad_checkpoint,
            xattn_modules=self.xattn_modules,
            mem=mem,
            mem_pad_mask=mem_pad_mask,
            uncond_mask=uncond_mask,
        )
        logits_g0 = self.head_g0(self.in_drop(h))
        loss_g0 = F.cross_entropy(logits_g0.reshape(-1, V + 1), targets_g0.reshape(-1), ignore_index=-100, label_smoothing=ls)
        loss_g1, loss_g2, acc1, acc2 = self._compute_depth_loss(h[frame_mask], flat_codes, use_hip=use_hip)
        total = self.cfg.w_g0 * loss_g0 + self.cfg.w_g1 * loss_g1 + self.cfg.w_g2 * loss_g2

        with torch.no_grad():
            m0 = targets_g0 != -100
            acc0 = (logits_g0.argmax(-1)[m0] == targets_g0[m0]).float().mean().item() if m0.any() else 0.0

        return total, {
            "loss": float(total.item()),
            "loss_g0": float(loss_g0.item()),
            "loss_g1": float(loss_g1.item()),
            "loss_g2": float(loss_g2.item()),
            "acc_g0": acc0,
            "acc_g1": acc1,
            "acc_g2": acc2,
        }

    def forward_pinyin_pure_rwkv_loss(
        self,
        spk_ids: torch.Tensor,
        ph_ids_list: List[List[int]],
        codes_list: List[torch.Tensor],
        use_hip: bool = True,
        grad_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """100% Zero-Attention Pure RWKV-7 control using Pinyin phonemes + scaled dual-stream + audio dropout."""
        device = spk_ids.device
        B = len(ph_ids_list)
        K = self.cfg.n_codebooks
        V = self.cfg.codebook_size
        ls = self.cfg.label_smoothing
        K_pre = self.cfg.dual_lookahead  # e.g. 12 phonemes (~4 chars)
        pace = self.cfg.dual_pace        # e.g. 1 (3 phonemes/char vs 2.7 frames/char -> ~1 phoneme/frame!)

        prefix_lens, total_lens = [], []
        for p, c in zip(ph_ids_list, codes_list):
            M = len(p)
            n_pre = min(M, K_pre)
            p_len = 1 + n_pre + (1 if M <= K_pre else 0) + 1
            prefix_lens.append(p_len)
            total_lens.append(p_len + int(c.shape[0]))
        L_max = max(total_lens)

        ph_mat = torch.zeros(B, L_max, dtype=torch.long)
        ph_mask = torch.zeros(B, L_max, dtype=torch.bool)
        text_eos_mask = torch.zeros(B, L_max, dtype=torch.bool)
        bos_pos = torch.empty(B, dtype=torch.long)
        g0_mat = torch.full((B, L_max), self.pad_g0, dtype=torch.long)
        rest_mat = torch.full((B, L_max, K - 1), self.pad_other, dtype=torch.long)
        targets_g0 = torch.full((B, L_max), -100, dtype=torch.long)
        frame_mask = torch.zeros(B, L_max, dtype=torch.bool)
        flat_codes_list: List[torch.Tensor] = []

        for b in range(B):
            p = ph_ids_list[b]
            codes = codes_list[b]
            M = len(p)
            T = int(codes.shape[0])
            n_pre = min(M, K_pre)
            p_bos = prefix_lens[b] - 1
            bos_pos[b] = p_bos

            if n_pre > 0:
                ph_mat[b, 1 : 1 + n_pre] = torch.tensor(p[:n_pre], dtype=torch.long)
                ph_mask[b, 1 : 1 + n_pre] = True
            if M <= K_pre:
                text_eos_mask[b, 1 + n_pre] = True
            else:
                rem = p[K_pre:]
                R = len(rem)
                # Distribute remaining phonemes linearly across first 80% of frames (or pace=1)
                for i, pid in enumerate(rem):
                    t_idx = min(T - 1, i * pace)
                    pos = p_bos + 1 + t_idx
                    ph_mat[b, pos] = pid
                    ph_mask[b, pos] = True
                text_eos_mask[b, p_bos + 1 + min(T - 1, R * pace)] = True

            g0_mat[b, p_bos + 1 : p_bos + T + 1] = codes[:, 0]
            rest_mat[b, p_bos + 1 : p_bos + T + 1, :] = codes[:, 1:K]
            targets_g0[b, p_bos : p_bos + T] = codes[:, 0]
            targets_g0[b, p_bos + T] = self.eos_id
            frame_mask[b, p_bos : p_bos + T] = True
            flat_codes_list.append(codes)

        ph_mat = ph_mat.to(device, non_blocking=True)
        ph_mask = ph_mask.to(device, non_blocking=True)
        text_eos_mask = text_eos_mask.to(device, non_blocking=True)
        bos_pos = bos_pos.to(device, non_blocking=True)
        g0_mat = g0_mat.to(device, non_blocking=True)
        rest_mat = rest_mat.to(device, non_blocking=True)
        targets_g0 = targets_g0.to(device, non_blocking=True)
        frame_mask = frame_mask.to(device, non_blocking=True)
        flat_codes = torch.cat(flat_codes_list, dim=0).to(device, non_blocking=True)

        e_g0 = self.rvq_embs[0](g0_mat)
        e_fine = torch.zeros_like(e_g0)
        for k in range(1, K):
            e_fine = e_fine + self.rvq_embs[k](rest_mat[:, :, k - 1])
        audio_e = self._apply_audio_input_dropout(e_g0, e_fine)

        # Boost phoneme embedding scale so audio never drowns out phonemes!
        in_embeds = audio_e + (self.pinyin_emb(ph_mat) * 2.0) * ph_mask.unsqueeze(-1)
        in_embeds = in_embeds + self.text_eos_emb.to(in_embeds.dtype) * text_eos_mask.unsqueeze(-1)
        b_idx = torch.arange(B, device=device)
        in_embeds[b_idx, 0] = self.spk_emb(spk_ids.to(device)).to(in_embeds.dtype)
        in_embeds[b_idx, bos_pos] = self.audio_bos_emb[0, 0].to(in_embeds.dtype)
        in_embeds = self.in_drop(in_embeds)

        h, _ = self.backbone.forward_embeds(in_embeds, states=None, use_hip=use_hip, grad_checkpoint=grad_checkpoint)
        logits_g0 = self.head_g0(self.in_drop(h))
        loss_g0 = F.cross_entropy(logits_g0.reshape(-1, V + 1), targets_g0.reshape(-1), ignore_index=-100, label_smoothing=ls)
        loss_g1, loss_g2, acc1, acc2 = self._compute_depth_loss(h[frame_mask], flat_codes, use_hip=use_hip)
        total = self.cfg.w_g0 * loss_g0 + self.cfg.w_g1 * loss_g1 + self.cfg.w_g2 * loss_g2

        with torch.no_grad():
            m0 = targets_g0 != -100
            acc0 = (logits_g0.argmax(-1)[m0] == targets_g0[m0]).float().mean().item() if m0.any() else 0.0

        return total, {
            "loss": float(total.item()),
            "loss_g0": float(loss_g0.item()),
            "loss_g1": float(loss_g1.item()),
            "loss_g2": float(loss_g2.item()),
            "acc_g0": acc0,
            "acc_g1": acc1,
            "acc_g2": acc2,
        }

    def forward_syllable_xattn_loss(
        self,
        spk_ids: torch.Tensor,
        syl_triples_list: List[List[List[int]]],
        codes_list: List[torch.Tensor],
        use_hip: bool = True,
        grad_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """RWKV-7 0.4B + Atomic Syllable Cross-Attention (6L) + Guided Diagonal Alignment + RWKV-7 Depth Head."""
        device = spk_ids.device
        B = len(syl_triples_list)
        K = self.cfg.n_codebooks
        V = self.cfg.codebook_size
        ls = self.cfg.label_smoothing

        # 1. Encode atomic syllable triples [B, M_max, 3]
        M_max = max(len(s) for s in syl_triples_list)
        syl_mat = torch.zeros(B, M_max, 3, dtype=torch.long)
        m_lens: List[int] = []
        for b, s in enumerate(syl_triples_list):
            m_lens.append(len(s))
            syl_mat[b, : len(s), :] = torch.tensor(s, dtype=torch.long)
        syl_mat = syl_mat.to(device, non_blocking=True)
        mem_pad_mask = syl_mat[..., 0] == 0
        mem = self.pinyin_enc(syl_mat, mem_pad_mask)  # [B, M_max, d_mem]

        # 2. Compact audio-only RWKV sequence: [SPK], [AUDIO_BOS], frame[0..T-1] (len = T + 2)
        T_max = max(int(c.shape[0]) for c in codes_list)
        L_max = T_max + 2
        g0_mat = torch.full((B, L_max), self.pad_g0, dtype=torch.long)
        rest_mat = torch.full((B, L_max, K - 1), self.pad_other, dtype=torch.long)
        targets_g0 = torch.full((B, L_max), -100, dtype=torch.long)
        frame_mask = torch.zeros(B, L_max, dtype=torch.bool)
        flat_codes_list: List[torch.Tensor] = []
        t_lens: List[int] = []

        for b, codes in enumerate(codes_list):
            T = int(codes.shape[0])
            t_lens.append(T)
            g0_mat[b, 2 : 2 + T] = codes[:, 0]
            rest_mat[b, 2 : 2 + T, :] = codes[:, 1:K]
            targets_g0[b, 1 : 1 + T] = codes[:, 0]
            targets_g0[b, 1 + T] = self.eos_id
            frame_mask[b, 1 : 1 + T] = True
            flat_codes_list.append(codes)

        g0_mat = g0_mat.to(device, non_blocking=True)
        rest_mat = rest_mat.to(device, non_blocking=True)
        targets_g0 = targets_g0.to(device, non_blocking=True)
        frame_mask = frame_mask.to(device, non_blocking=True)
        flat_codes = torch.cat(flat_codes_list, dim=0).to(device, non_blocking=True)

        e_g0 = self.rvq_embs[0](g0_mat)
        e_fine = torch.zeros_like(e_g0)
        for k in range(1, K):
            e_fine = e_fine + self.rvq_embs[k](rest_mat[:, :, k - 1])
        in_embeds = self._apply_audio_input_dropout(e_g0, e_fine)
        in_embeds[:, 0, :] = self.spk_emb(spk_ids.to(device)).to(in_embeds.dtype)
        in_embeds[:, 1, :] = self.audio_bos_emb[0, 0].to(in_embeds.dtype)
        in_embeds = self.in_drop(in_embeds)

        uncond_mask = None
        if self.training and self.cfg.cfg_drop_prob > 0.0:
            uncond_mask = torch.rand(B, device=device) < self.cfg.cfg_drop_prob

        want_guide = self.cfg.w_guide > 0.0
        attn_list: Optional[List[torch.Tensor]] = [] if want_guide else None
        h, _ = self.backbone.forward_embeds(
            in_embeds,
            states=None,
            use_hip=use_hip,
            grad_checkpoint=grad_checkpoint,
            xattn_modules=self.xattn_modules,
            mem=mem,
            mem_pad_mask=mem_pad_mask,
            attn_out=attn_list,
            uncond_mask=uncond_mask,
        )
        logits_g0 = self.head_g0(self.in_drop(h))
        loss_g0 = F.cross_entropy(logits_g0.reshape(-1, V + 1), targets_g0.reshape(-1), ignore_index=-100, label_smoothing=ls)
        loss_g1, loss_g2, acc1, acc2 = self._compute_depth_loss(h[frame_mask], flat_codes, use_hip=use_hip)

        # Guided diagonal attention loss (only on first `guided_heads` heads; other heads stay free for global prosody!)
        loss_guide = torch.zeros((), device=device, dtype=torch.float32)
        if want_guide and attn_list:
            sigma = self.cfg.guide_sigma
            gh = self.cfg.guided_heads
            W = torch.zeros(B, L_max, M_max, device=device, dtype=torch.float32)
            valid_q = 0
            for b in range(B):
                if uncond_mask is not None and bool(uncond_mask[b].item()):
                    continue
                Tb, Mb = t_lens[b], m_lens[b]
                if Tb > 0 and Mb > 0:
                    t_grid = torch.arange(Tb, device=device, dtype=torch.float32) / float(Tb)
                    m_grid = torch.arange(Mb, device=device, dtype=torch.float32) / float(Mb)
                    diff = t_grid[:, None] - m_grid[None, :]
                    W[b, 1 : 1 + Tb, :Mb] = 1.0 - torch.exp(-(diff * diff) / (2.0 * sigma * sigma))
                    valid_q += Tb
            denom = float(max(1, valid_q * gh))
            W_exp = W.unsqueeze(1)  # [B, 1, L, M]
            for aw in attn_list:
                loss_guide = loss_guide + (aw[:, :gh, :, :] * W_exp).sum() / denom
            loss_guide = loss_guide / float(len(attn_list))

        total = self.cfg.w_g0 * loss_g0 + self.cfg.w_g1 * loss_g1 + self.cfg.w_g2 * loss_g2 + self.cfg.w_guide * loss_guide

        with torch.no_grad():
            m0 = targets_g0 != -100
            acc0 = (logits_g0.argmax(-1)[m0] == targets_g0[m0]).float().mean().item() if m0.any() else 0.0

        return total, {
            "loss": float(total.item()),
            "loss_g0": float(loss_g0.item()),
            "loss_g1": float(loss_g1.item()),
            "loss_g2": float(loss_g2.item()),
            "loss_guide": float(loss_guide.item()),
            "acc_g0": acc0,
            "acc_g1": acc1,
            "acc_g2": acc2,
        }

    def forward(
        self,
        spk_ids: torch.Tensor,
        text_ids_list: List[Any],
        codes_list: List[torch.Tensor],
        grad_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if self.cfg.arch_mode == "syllable_xattn_depth_rwkv":
            return self.forward_syllable_xattn_loss(
                spk_ids, text_ids_list, codes_list, use_hip=True, grad_checkpoint=grad_checkpoint
            )
        if self.cfg.arch_mode == "pinyin_xattn_depth_rwkv":
            return self.forward_pinyin_xattn_loss(
                spk_ids, text_ids_list, codes_list, use_hip=True, grad_checkpoint=grad_checkpoint
            )
        if self.cfg.arch_mode == "pinyin_pure_rwkv":
            return self.forward_pinyin_pure_rwkv_loss(
                spk_ids, text_ids_list, codes_list, use_hip=True, grad_checkpoint=grad_checkpoint
            )
        if self.cfg.arch_mode == "dual_depth_rwkv":
            return self.forward_dual_depth_rwkv_loss(
                spk_ids, text_ids_list, codes_list, use_hip=True, grad_checkpoint=grad_checkpoint
            )
        if self.cfg.arch_mode == "depth_rwkv":
            return self.forward_depth_rwkv_loss(
                spk_ids, text_ids_list, codes_list, use_hip=True, grad_checkpoint=grad_checkpoint
            )
        return self.forward_delay3_loss(
            spk_ids, text_ids_list, codes_list, use_hip=True, grad_checkpoint=grad_checkpoint
        )

    @torch.no_grad()
    def generate_delay3(
        self,
        speaker_id: int,
        text_ids: List[int],
        max_frames: int = 200,
        min_frames: int = 6,
        temp_g0: float = 0.70,
        top_k_g0: int = 30,
        top_p_g0: float = 0.90,
        temp_rest: float = 0.45,
        top_k_rest: int = 20,
        top_p_rest: float = 0.85,
        rep_penalty: float = 1.05,
    ) -> torch.Tensor:
        """Exact O(1)-state streaming generation with XY-LM Flushing countdown -> returns [T, 16] codes."""
        self.eval()
        device = self.backbone.emb.weight.device
        dtype = self.backbone.emb.weight.dtype
        K = self.cfg.n_codebooks
        V = self.cfg.codebook_size
        g1_end = self.cfg.g1_end

        def _sample(logits_1d: torch.Tensor, temp: float, top_k: int, top_p: float) -> int:
            if temp <= 1e-4:
                return int(logits_1d.argmax().item())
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
                x[sorted_idx[remove]] = float("-inf")
            probs = F.softmax(x, dim=-1)
            return int(torch.multinomial(probs, 1).item())

        # 1. Prefill prefix: [SPK] + text_ids + [AUDIO_BOS]
        spk_e = self.spk_emb(torch.tensor([speaker_id], dtype=torch.long, device=device)).unsqueeze(1)  # [1,1,D]
        parts = [spk_e]
        if text_ids:
            t_ten = torch.tensor([text_ids], dtype=torch.long, device=device)
            parts.append(self.backbone.emb(t_ten))
        parts.append(self.audio_bos_emb.to(dtype=dtype))
        prefix = torch.cat(parts, dim=1)  # [1, P, D]

        h, states = self.backbone.forward_embeds(prefix, states=None, use_hip=False)
        h_last = h[:, -1:, :]  # predicts g0[0]

        g0_hist: List[int] = []
        g1_hist: List[List[int]] = []  # each len 7 (RVQ 1..7)
        g2_hist: List[List[int]] = []  # each len 8 (RVQ 8..15)

        eos_seen = False
        flush_left = -1  # when EOS triggers at frame T, need 1 flush step for g2[T-1]

        for step in range(max_frames + 2):
            logits_g0 = self.head_g0(h_last)[0, 0]  # [V+1]
            logits_rest = self.head_rest(h_last)[0, 0].view(K - 1, V)  # [15, V]

            # Sample Group 1 for frame (step - 1) if step >= 1 and not past T
            if step >= 1 and (not eos_seen or len(g1_hist) < len(g0_hist)):
                c1_7 = [
                    _sample(logits_rest[k - 1], temp_rest, top_k_rest, top_p_rest)
                    for k in range(1, g1_end)
                ]
                g1_hist.append(c1_7)

            # Sample Group 2 for frame (step - 2) if step >= 2 and len(g2_hist) < len(g0_hist)
            if step >= 2 and len(g2_hist) < len(g0_hist):
                c8_15 = [
                    _sample(logits_rest[k - 1], temp_rest, top_k_rest, top_p_rest)
                    for k in range(g1_end, K)
                ]
                g2_hist.append(c8_15)

            if eos_seen:
                # We just finished flushing g2[T-1]!
                break

            # Sample Group 0 for frame `step`
            if step < min_frames:
                logits_g0 = logits_g0.clone()
                logits_g0[self.eos_id] = float("-inf")
            if rep_penalty != 1.0 and g0_hist:
                logits_g0 = logits_g0.clone()
                for prev_tok in set(g0_hist[-24:]):
                    if logits_g0[prev_tok] > 0:
                        logits_g0[prev_tok] /= rep_penalty
                    else:
                        logits_g0[prev_tok] *= rep_penalty
            c0 = _sample(logits_g0, temp_g0, top_k_g0, top_p_g0)

            if c0 == self.eos_id or step >= max_frames:
                eos_seen = True
                # If T == 0, nothing to flush
                if len(g0_hist) == 0:
                    break
                # Run 1 final flushing step (input: EOS + g1[T-1] + g2[T-2]) to predict g2[T-1]
                x_next = self.rvq_embs[0](torch.tensor([[self.eos_id]], device=device))
                for k in range(1, g1_end):
                    x_next = x_next + self.rvq_embs[k](torch.tensor([[g1_hist[-1][k - 1]]], device=device))
                if len(g2_hist) >= 1:
                    for k in range(g1_end, K):
                        x_next = x_next + self.rvq_embs[k](torch.tensor([[g2_hist[-1][k - g1_end]]], device=device))
                h_last, states = self.backbone.forward_embeds(x_next, states=states, use_hip=False)
                # Loop continues 1 more iteration to read g2[T-1] and then breaks
                continue

            g0_hist.append(c0)

            # Build next input embedding: g0[step] + g1[step-1] + g2[step-2]
            x_next = self.rvq_embs[0](torch.tensor([[c0]], device=device))
            if len(g1_hist) >= 1:
                for k in range(1, g1_end):
                    x_next = x_next + self.rvq_embs[k](torch.tensor([[g1_hist[-1][k - 1]]], device=device))
            if len(g2_hist) >= 1:
                for k in range(g1_end, K):
                    x_next = x_next + self.rvq_embs[k](torch.tensor([[g2_hist[-1][k - g1_end]]], device=device))
            h_last, states = self.backbone.forward_embeds(x_next, states=states, use_hip=False)

        T_out = min(len(g0_hist), len(g1_hist), len(g2_hist))
        if T_out == 0:
            return torch.zeros(0, K, dtype=torch.long)
        rows = []
        for t in range(T_out):
            rows.append([g0_hist[t]] + g1_hist[t] + g2_hist[t])
        return torch.tensor(rows, dtype=torch.long)

    @torch.no_grad()
    def generate_depth_rwkv(
        self,
        speaker_id: int,
        text_ids: List[int],
        max_frames: int = 200,
        min_frames: int = 6,
        temp_g0: float = 0.70,
        top_k_g0: int = 30,
        top_p_g0: float = 0.90,
        temp_rest: float = 0.45,
        top_k_rest: int = 20,
        top_p_rest: float = 0.85,
        rep_penalty: float = 1.05,
    ) -> torch.Tensor:
        """0-frame extra delay pure RWKV-7 streaming generation -> returns [T, 16] codes."""
        self.eval()
        device = self.backbone.emb.weight.device
        dtype = self.backbone.emb.weight.dtype
        K = self.cfg.n_codebooks

        def _sample(logits_1d: torch.Tensor, temp: float, top_k: int, top_p: float) -> int:
            if temp <= 1e-4:
                return int(logits_1d.argmax().item())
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
                x[sorted_idx[remove]] = float("-inf")
            return int(torch.multinomial(F.softmax(x, dim=-1), 1).item())

        spk_e = self.spk_emb(torch.tensor([speaker_id], dtype=torch.long, device=device)).unsqueeze(1)
        parts = [spk_e]
        if text_ids:
            parts.append(self.backbone.emb(torch.tensor([text_ids], dtype=torch.long, device=device)))
        parts.append(self.audio_bos_emb.to(dtype=dtype))
        prefix = torch.cat(parts, dim=1)

        h, states = self.backbone.forward_embeds(prefix, states=None, use_hip=False)
        h_last = h[:, -1:, :]  # [1, 1, D]

        out_frames: List[List[int]] = []
        g0_hist: List[int] = []
        step_embs = self.depth_step_emb(torch.arange(K, device=device))  # [16, Dd]

        for step in range(max_frames):
            logits_g0 = self.head_g0(h_last)[0, 0]
            if step < min_frames:
                logits_g0 = logits_g0.clone()
                logits_g0[self.eos_id] = float("-inf")
            if rep_penalty != 1.0 and g0_hist:
                logits_g0 = logits_g0.clone()
                for prev_tok in set(g0_hist[-24:]):
                    if logits_g0[prev_tok] > 0:
                        logits_g0[prev_tok] /= rep_penalty
                    else:
                        logits_g0[prev_tok] *= rep_penalty
            c0 = _sample(logits_g0, temp_g0, top_k_g0, top_p_g0)
            if c0 == self.eos_id:
                break
            g0_hist.append(c0)

            # Intra-frame 2-layer RWKV-7 Depth Head: step 0 = h_last, steps 1..15 = c_0..c_14 -> predict c_1..c_15
            d_states = [None] * len(self.depth_blocks)
            dx = (self.depth_in_proj(h_last) + step_embs[0].view(1, 1, -1))
            vf = None
            for li, blk in enumerate(self.depth_blocks):
                dx, vf, d_states[li] = blk(dx, vf, d_states[li], use_hip=False)

            frame_codes = [c0]
            prev_c = c0
            for k in range(1, K):
                dx = self.depth_code_embs[k - 1](torch.tensor([[prev_c]], device=device)) + step_embs[k].view(1, 1, -1)
                vf = None
                for li, blk in enumerate(self.depth_blocks):
                    dx, vf, d_states[li] = blk(dx, vf, d_states[li], use_hip=False)
                lk = self.depth_heads[k - 1](self.depth_ln_out(dx))[0, 0]
                ck = _sample(lk, temp_rest, top_k_rest, top_p_rest)
                frame_codes.append(ck)
                prev_c = ck

            out_frames.append(frame_codes)

            # Feed complete frame (all 16 RVQ embeddings summed) back into main RWKV-7 0.4B
            x_next = self.rvq_embs[0](torch.tensor([[frame_codes[0]]], device=device))
            for k in range(1, K):
                x_next = x_next + self.rvq_embs[k](torch.tensor([[frame_codes[k]]], device=device))
            h_last, states = self.backbone.forward_embeds(x_next, states=states, use_hip=False)

        if not out_frames:
            return torch.zeros(0, K, dtype=torch.long)
        return torch.tensor(out_frames, dtype=torch.long)

    @torch.no_grad()
    def generate_dual_depth_rwkv(
        self,
        speaker_id: int,
        text_ids: List[int],
        max_frames: int = 220,
        min_frames: int = 6,
        temp_g0: float = 0.65,
        top_k_g0: int = 30,
        top_p_g0: float = 0.90,
        temp_rest: float = 0.40,
        top_k_rest: int = 20,
        top_p_rest: float = 0.85,
        rep_penalty: float = 1.05,
    ) -> torch.Tensor:
        """True incremental dual-stream paced 0-delay pure RWKV-7 generation."""
        self.eval()
        device = self.backbone.emb.weight.device
        dtype = self.backbone.emb.weight.dtype
        K = self.cfg.n_codebooks
        K_pre = self.cfg.dual_lookahead
        pace = self.cfg.dual_pace

        def _sample(logits_1d: torch.Tensor, temp: float, top_k: int, top_p: float) -> int:
            if temp <= 1e-4:
                return int(logits_1d.argmax().item())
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
                x[sorted_idx[remove]] = float("-inf")
            return int(torch.multinomial(F.softmax(x, dim=-1), 1).item())

        M = len(text_ids)
        n_pre = min(M, K_pre)
        rem = text_ids[K_pre:] if M > K_pre else []
        R = len(rem)

        # Prefix: [SPK] + text[0..n_pre-1] + (TEXT_EOS if M <= K_pre) + [AUDIO_BOS]
        parts = [self.spk_emb(torch.tensor([speaker_id], dtype=torch.long, device=device)).unsqueeze(1)]
        if n_pre > 0:
            parts.append(self.backbone.emb(torch.tensor([text_ids[:n_pre]], dtype=torch.long, device=device)))
        if M <= K_pre:
            parts.append(self.text_eos_emb.to(dtype=dtype))
        parts.append(self.audio_bos_emb.to(dtype=dtype))
        prefix = torch.cat(parts, dim=1)

        h, states = self.backbone.forward_embeds(prefix, states=None, use_hip=False)
        h_last = h[:, -1:, :]

        # Earliest step where audio EOS is allowed: strictly AFTER TEXT_EOS has entered state!
        text_eos_frame = -1 if M <= K_pre else (R * pace)
        eos_allowed_step = max(min_frames, text_eos_frame + 4)
        hard_cap = min(max_frames, max(eos_allowed_step + 48, int(M * 4.2) + 24))

        out_frames: List[List[int]] = []
        g0_hist: List[int] = []
        step_embs = self.depth_step_emb(torch.arange(K, device=device))

        for step in range(hard_cap):
            logits_g0 = self.head_g0(h_last)[0, 0]
            if step < eos_allowed_step:
                logits_g0 = logits_g0.clone()
                logits_g0[self.eos_id] = float("-inf")
            if rep_penalty != 1.0 and g0_hist:
                logits_g0 = logits_g0.clone()
                for prev_tok in set(g0_hist[-24:]):
                    if logits_g0[prev_tok] > 0:
                        logits_g0[prev_tok] /= rep_penalty
                    else:
                        logits_g0[prev_tok] *= rep_penalty
            c0 = _sample(logits_g0, temp_g0, top_k_g0, top_p_g0)
            if c0 == self.eos_id:
                break
            g0_hist.append(c0)

            # Intra-frame 2-layer RWKV-7 Depth Head
            d_states = [None] * len(self.depth_blocks)
            dx = self.depth_in_proj(h_last) + step_embs[0].view(1, 1, -1)
            vf = None
            for li, blk in enumerate(self.depth_blocks):
                dx, vf, d_states[li] = blk(dx, vf, d_states[li], use_hip=False)

            frame_codes = [c0]
            prev_c = c0
            for k in range(1, K):
                dx = self.depth_code_embs[k - 1](torch.tensor([[prev_c]], device=device)) + step_embs[k].view(1, 1, -1)
                vf = None
                for li, blk in enumerate(self.depth_blocks):
                    dx, vf, d_states[li] = blk(dx, vf, d_states[li], use_hip=False)
                lk = self.depth_heads[k - 1](self.depth_ln_out(dx))[0, 0]
                ck = _sample(lk, temp_rest, top_k_rest, top_p_rest)
                frame_codes.append(ck)
                prev_c = ck

            out_frames.append(frame_codes)

            # Build next step input: sum of 16 RVQ embeddings + scheduled dual-stream text token / TEXT_EOS
            x_next = self.rvq_embs[0](torch.tensor([[frame_codes[0]]], device=device))
            for k in range(1, K):
                x_next = x_next + self.rvq_embs[k](torch.tensor([[frame_codes[k]]], device=device))

            if M > K_pre:
                if step % pace == 0:
                    idx = step // pace
                    if idx < R:
                        tid = torch.tensor([[rem[idx]]], dtype=torch.long, device=device)
                        x_next = x_next + self.backbone.emb(tid) + self.text_marker_emb.to(dtype=dtype)
                    elif idx == R:
                        x_next = x_next + self.text_eos_emb.to(dtype=dtype)

            h_last, states = self.backbone.forward_embeds(x_next, states=states, use_hip=False)

        if not out_frames:
            return torch.zeros(0, K, dtype=torch.long)
        return torch.tensor(out_frames, dtype=torch.long)

    @torch.no_grad()
    def _depth_sample_frame(
        self,
        h_last: torch.Tensor,
        c0: int,
        step_embs: torch.Tensor,
        temp_rest: float,
        top_k_rest: int,
        top_p_rest: float,
        sample_fn,
    ) -> List[int]:
        device = h_last.device
        K = self.cfg.n_codebooks
        d_states = [None] * len(self.depth_blocks)
        dx = self.depth_in_proj(h_last) + step_embs[0].view(1, 1, -1)
        vf = None
        for li, blk in enumerate(self.depth_blocks):
            dx, vf, d_states[li] = blk(dx, vf, d_states[li], use_hip=False)
        frame_codes = [c0]
        prev_c = c0
        for k in range(1, K):
            dx = self.depth_code_embs[k - 1](torch.tensor([[prev_c]], device=device)) + step_embs[k].view(1, 1, -1)
            vf = None
            for li, blk in enumerate(self.depth_blocks):
                dx, vf, d_states[li] = blk(dx, vf, d_states[li], use_hip=False)
            lk = self.depth_heads[k - 1](self.depth_ln_out(dx))[0, 0]
            ck = sample_fn(lk, temp_rest, top_k_rest, top_p_rest)
            frame_codes.append(ck)
            prev_c = ck
        return frame_codes

    @staticmethod
    def _sample_1d(logits_1d: torch.Tensor, temp: float, top_k: int, top_p: float) -> int:
        if temp <= 1e-4:
            return int(logits_1d.argmax().item())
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
            x[sorted_idx[remove]] = float("-inf")
        return int(torch.multinomial(F.softmax(x, dim=-1), 1).item())

    @torch.no_grad()
    def generate_pinyin_xattn(
        self,
        speaker_id: int,
        ph_ids: List[int],
        max_frames: int = 220,
        min_frames: int = 6,
        temp_g0: float = 0.35,
        top_k_g0: int = 25,
        top_p_g0: float = 0.88,
        temp_rest: float = 0.25,
        top_k_rest: int = 20,
        top_p_rest: float = 0.85,
        rep_penalty: float = 1.05,
        cfg_scale: float = 1.0,
    ) -> torch.Tensor:
        """O(1)-audio-state RWKV-7 + cached Pinyin Cross-Attention streaming generation (with optional batched CFG)."""
        self.eval()
        device = self.backbone.emb.weight.device
        dtype = self.backbone.emb.weight.dtype
        K = self.cfg.n_codebooks
        use_cfg = cfg_scale > 1.0 + 1e-4

        ph_t = torch.tensor([ph_ids], dtype=torch.long, device=device)
        mem_pad_mask = ph_t == 0
        mem = self.pinyin_enc(ph_t, mem_pad_mask)
        # Precompute K, V ONCE per sentence for all cross-attention layers (~80 KB total!)
        if use_cfg:
            mem2 = mem.expand(2, -1, -1).contiguous()
            pm2 = mem_pad_mask.expand(2, -1).contiguous()
            cached_kvs = {k: mod.project_kv(mem2) for k, mod in self.xattn_modules.items()}
            uncond_mask = torch.tensor([False, True], dtype=torch.bool, device=device)
        else:
            pm2 = mem_pad_mask
            cached_kvs = {k: mod.project_kv(mem) for k, mod in self.xattn_modules.items()}
            uncond_mask = None

        prefix = torch.cat([
            self.spk_emb(torch.tensor([speaker_id], dtype=torch.long, device=device)).unsqueeze(1).to(dtype),
            self.audio_bos_emb.to(dtype),
        ], dim=1)
        if use_cfg:
            prefix = prefix.expand(2, -1, -1).contiguous()
        h, states = self.backbone.forward_embeds(
            prefix, states=None, use_hip=False,
            xattn_modules=self.xattn_modules, mem_pad_mask=pm2, cached_kvs=cached_kvs, uncond_mask=uncond_mask,
        )
        h_last = h[:, -1:, :]

        # ~3 phonemes per Chinese char -> ~0.9 frames per phoneme
        est_frames = max(12, int(len(ph_ids) * 0.95))
        hard_cap = min(max_frames, max(40, int(est_frames * 1.8) + 20))
        min_f = max(min_frames, int(est_frames * 0.45))

        out_frames: List[List[int]] = []
        g0_hist: List[int] = []
        step_embs = self.depth_step_emb(torch.arange(K, device=device))

        for step in range(hard_cap):
            if use_cfg:
                l2 = self.head_g0(h_last)[:, 0, :].float()  # [2, V+1]
                lc, lu = l2[0], l2[1]
                lpc = F.log_softmax(lc, dim=-1)
                lpu = F.log_softmax(lu, dim=-1)
                logits_g0 = lpu + cfg_scale * (lpc - lpu)
                p_eos = lpc[self.eos_id].exp().clamp(1e-7, 1.0 - 1e-6)
                lse_speech = torch.logsumexp(logits_g0[: self.eos_id], dim=-1)
                logits_g0[self.eos_id] = lse_speech + torch.log(p_eos / (1.0 - p_eos))
                h_cond = h_last[0:1]
            else:
                logits_g0 = self.head_g0(h_last)[0, 0].float()
                h_cond = h_last
            if step < min_f:
                logits_g0 = logits_g0.clone()
                logits_g0[self.eos_id] = float("-inf")
            if rep_penalty != 1.0 and g0_hist:
                logits_g0 = logits_g0.clone()
                for prev_tok in set(g0_hist[-24:]):
                    if logits_g0[prev_tok] > 0:
                        logits_g0[prev_tok] /= rep_penalty
                    else:
                        logits_g0[prev_tok] *= rep_penalty
            c0 = self._sample_1d(logits_g0, temp_g0, top_k_g0, top_p_g0)
            if c0 == self.eos_id:
                break
            g0_hist.append(c0)

            frame_codes = self._depth_sample_frame(
                h_cond, c0, step_embs, temp_rest, top_k_rest, top_p_rest, self._sample_1d
            )
            out_frames.append(frame_codes)

            x_next = self.rvq_embs[0](torch.tensor([[frame_codes[0]]], device=device))
            for k in range(1, K):
                x_next = x_next + self.rvq_embs[k](torch.tensor([[frame_codes[k]]], device=device))
            x_next = x_next * self.cfg.audio_emb_scale
            if use_cfg:
                x_next = x_next.expand(2, -1, -1).contiguous()
            h_last, states = self.backbone.forward_embeds(
                x_next, states=states, use_hip=False,
                xattn_modules=self.xattn_modules, mem_pad_mask=pm2, cached_kvs=cached_kvs, uncond_mask=uncond_mask,
            )

        if not out_frames:
            return torch.zeros(0, K, dtype=torch.long)
        return torch.tensor(out_frames, dtype=torch.long)

    @torch.no_grad()
    def generate_pinyin_pure_rwkv(
        self,
        speaker_id: int,
        ph_ids: List[int],
        max_frames: int = 220,
        min_frames: int = 6,
        temp_g0: float = 0.60,
        top_k_g0: int = 25,
        top_p_g0: float = 0.88,
        temp_rest: float = 0.40,
        top_k_rest: int = 20,
        top_p_rest: float = 0.85,
        rep_penalty: float = 1.05,
    ) -> torch.Tensor:
        """100% Zero-Attention Pure RWKV-7 Pinyin generation."""
        self.eval()
        device = self.backbone.emb.weight.device
        dtype = self.backbone.emb.weight.dtype
        K = self.cfg.n_codebooks
        K_pre = self.cfg.dual_lookahead
        pace = self.cfg.dual_pace

        M = len(ph_ids)
        n_pre = min(M, K_pre)
        rem = ph_ids[K_pre:] if M > K_pre else []
        R = len(rem)

        parts = [self.spk_emb(torch.tensor([speaker_id], dtype=torch.long, device=device)).unsqueeze(1).to(dtype)]
        if n_pre > 0:
            parts.append(self.pinyin_emb(torch.tensor([ph_ids[:n_pre]], dtype=torch.long, device=device)).to(dtype) * 2.0)
        if M <= K_pre:
            parts.append(self.text_eos_emb.to(dtype))
        parts.append(self.audio_bos_emb.to(dtype))
        prefix = torch.cat(parts, dim=1)

        h, states = self.backbone.forward_embeds(prefix, states=None, use_hip=False)
        h_last = h[:, -1:, :]

        text_eos_frame = -1 if M <= K_pre else (R * pace)
        eos_allowed_step = max(min_frames, text_eos_frame + 4)
        hard_cap = min(max_frames, max(eos_allowed_step + 48, int(M * 1.6) + 24))

        out_frames: List[List[int]] = []
        g0_hist: List[int] = []
        step_embs = self.depth_step_emb(torch.arange(K, device=device))

        for step in range(hard_cap):
            logits_g0 = self.head_g0(h_last)[0, 0]
            if step < eos_allowed_step:
                logits_g0 = logits_g0.clone()
                logits_g0[self.eos_id] = float("-inf")
            if rep_penalty != 1.0 and g0_hist:
                logits_g0 = logits_g0.clone()
                for prev_tok in set(g0_hist[-24:]):
                    if logits_g0[prev_tok] > 0:
                        logits_g0[prev_tok] /= rep_penalty
                    else:
                        logits_g0[prev_tok] *= rep_penalty
            c0 = self._sample_1d(logits_g0, temp_g0, top_k_g0, top_p_g0)
            if c0 == self.eos_id:
                break
            g0_hist.append(c0)

            frame_codes = self._depth_sample_frame(
                h_last, c0, step_embs, temp_rest, top_k_rest, top_p_rest, self._sample_1d
            )
            out_frames.append(frame_codes)

            x_next = self.rvq_embs[0](torch.tensor([[frame_codes[0]]], device=device))
            for k in range(1, K):
                x_next = x_next + self.rvq_embs[k](torch.tensor([[frame_codes[k]]], device=device))
            x_next = x_next * self.cfg.audio_emb_scale
            if M > K_pre and step % pace == 0:
                idx = step // pace
                if idx < R:
                    x_next = x_next + self.pinyin_emb(torch.tensor([[rem[idx]]], dtype=torch.long, device=device)).to(dtype) * 2.0
                elif idx == R:
                    x_next = x_next + self.text_eos_emb.to(dtype)
            h_last, states = self.backbone.forward_embeds(x_next, states=states, use_hip=False)

        if not out_frames:
            return torch.zeros(0, K, dtype=torch.long)
        return torch.tensor(out_frames, dtype=torch.long)

    @torch.no_grad()
    def generate_syllable_xattn(
        self,
        speaker_id: int,
        syl_triples: List[List[int]],
        max_frames: int = 220,
        min_frames: int = 6,
        temp_g0: float = 0.35,
        top_k_g0: int = 25,
        top_p_g0: float = 0.88,
        temp_rest: float = 0.25,
        top_k_rest: int = 20,
        top_p_rest: float = 0.85,
        rep_penalty: float = 1.05,
        cfg_scale: float = 1.0,
    ) -> torch.Tensor:
        """O(1)-audio-state RWKV-7 + Atomic Syllable Cached-KV Cross-Attention streaming generation."""
        self.eval()
        device = self.backbone.emb.weight.device
        dtype = self.backbone.emb.weight.dtype
        K = self.cfg.n_codebooks
        use_cfg = cfg_scale > 1.0 + 1e-4

        syl_t = torch.tensor([syl_triples], dtype=torch.long, device=device)  # [1, M, 3]
        mem_pad_mask = syl_t[..., 0] == 0
        mem = self.pinyin_enc(syl_t, mem_pad_mask)
        if use_cfg:
            mem2 = mem.expand(2, -1, -1).contiguous()
            pm2 = mem_pad_mask.expand(2, -1).contiguous()
            cached_kvs = {k: mod.project_kv(mem2) for k, mod in self.xattn_modules.items()}
            uncond_mask = torch.tensor([False, True], dtype=torch.bool, device=device)
        else:
            pm2 = mem_pad_mask
            cached_kvs = {k: mod.project_kv(mem) for k, mod in self.xattn_modules.items()}
            uncond_mask = None

        prefix = torch.cat([
            self.spk_emb(torch.tensor([speaker_id], dtype=torch.long, device=device)).unsqueeze(1).to(dtype),
            self.audio_bos_emb.to(dtype),
        ], dim=1)
        if use_cfg:
            prefix = prefix.expand(2, -1, -1).contiguous()
        h, states = self.backbone.forward_embeds(
            prefix, states=None, use_hip=False,
            xattn_modules=self.xattn_modules, mem_pad_mask=pm2, cached_kvs=cached_kvs, uncond_mask=uncond_mask,
        )
        h_last = h[:, -1:, :]

        # ~2.65 12Hz frames per Chinese syllable slot
        est_frames = max(12, int(len(syl_triples) * 2.65))
        hard_cap = min(max_frames, max(40, int(est_frames * 1.8) + 20))
        min_f = max(min_frames, int(est_frames * 0.45))

        out_frames: List[List[int]] = []
        g0_hist: List[int] = []
        step_embs = self.depth_step_emb(torch.arange(K, device=device))

        for step in range(hard_cap):
            if use_cfg:
                l2 = self.head_g0(h_last)[:, 0, :].float()
                lc, lu = l2[0], l2[1]
                lpc = F.log_softmax(lc, dim=-1)
                lpu = F.log_softmax(lu, dim=-1)
                logits_g0 = lpu + cfg_scale * (lpc - lpu)
                p_eos = lpc[self.eos_id].exp().clamp(1e-7, 1.0 - 1e-6)
                lse_speech = torch.logsumexp(logits_g0[: self.eos_id], dim=-1)
                logits_g0[self.eos_id] = lse_speech + torch.log(p_eos / (1.0 - p_eos))
                h_cond = h_last[0:1]
            else:
                logits_g0 = self.head_g0(h_last)[0, 0].float()
                h_cond = h_last
            if step < min_f:
                logits_g0 = logits_g0.clone()
                logits_g0[self.eos_id] = float("-inf")
            if rep_penalty != 1.0 and g0_hist:
                logits_g0 = logits_g0.clone()
                for prev_tok in set(g0_hist[-24:]):
                    if logits_g0[prev_tok] > 0:
                        logits_g0[prev_tok] /= rep_penalty
                    else:
                        logits_g0[prev_tok] *= rep_penalty
            c0 = self._sample_1d(logits_g0, temp_g0, top_k_g0, top_p_g0)
            if c0 == self.eos_id:
                break
            g0_hist.append(c0)

            frame_codes = self._depth_sample_frame(
                h_cond, c0, step_embs, temp_rest, top_k_rest, top_p_rest, self._sample_1d
            )
            out_frames.append(frame_codes)

            x_next = self.rvq_embs[0](torch.tensor([[frame_codes[0]]], device=device))
            for k in range(1, K):
                x_next = x_next + self.rvq_embs[k](torch.tensor([[frame_codes[k]]], device=device))
            x_next = x_next * self.cfg.audio_emb_scale
            if use_cfg:
                x_next = x_next.expand(2, -1, -1).contiguous()
            h_last, states = self.backbone.forward_embeds(
                x_next, states=states, use_hip=False,
                xattn_modules=self.xattn_modules, mem_pad_mask=pm2, cached_kvs=cached_kvs, uncond_mask=uncond_mask,
            )

        if not out_frames:
            return torch.zeros(0, K, dtype=torch.long)
        return torch.tensor(out_frames, dtype=torch.long)

    @torch.no_grad()
    def generate(self, *args, **kwargs) -> torch.Tensor:
        if self.cfg.arch_mode == "syllable_xattn_depth_rwkv":
            return self.generate_syllable_xattn(*args, **kwargs)
        if self.cfg.arch_mode == "pinyin_xattn_depth_rwkv":
            return self.generate_pinyin_xattn(*args, **kwargs)
        if self.cfg.arch_mode == "pinyin_pure_rwkv":
            return self.generate_pinyin_pure_rwkv(*args, **kwargs)
        if self.cfg.arch_mode == "dual_depth_rwkv":
            return self.generate_dual_depth_rwkv(*args, **kwargs)
        if self.cfg.arch_mode == "depth_rwkv":
            return self.generate_depth_rwkv(*args, **kwargs)
        return self.generate_delay3(*args, **kwargs)
