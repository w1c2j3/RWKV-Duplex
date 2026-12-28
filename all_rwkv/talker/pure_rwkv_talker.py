"""100% Pure RWKV-7 Bilingual 12.5Hz Streaming Talker V5 (`Rwkv7PureTalkerV5`).

Zero Self-Attention, Zero Cross-Attention, Zero Borrowed External Weights, Zero `qwen_tts`/`transformers` Imports:
  1. `PureRWKV7Backbone` (24L, 1024D, warm-started from official `BlinkDL/rwkv7-g1d-0.4b`):
     - Pure causal generalized-delta-rule RWKV-7 recurrence (`[H, 64, 64]` FP32 matrix state).
  2. `PureRwkvPhonemeEncoder` (4L Pure RWKV-7 + masked Conv1d, `0` Transformer layers):
     - Encodes Mandarin Pinyin + English Stressed ARPAbet phonemes, then prefills
       `[TextBPE_0..L-1, <PH_SEP>, PhonemeRWKV_0..M-1, SPK, AUDIO_BOS]` directly into the 24-layer
       RWKV-7 recurrent state (`O(1)` state size during audio generation, `0` KV-cache / `0` CrossAttnGate).
  3. `PureRwkv7DepthPredictor` (6L Pure RWKV-7, 512D, `0` Transformer layers, initialized 100% from scratch):
     - Replaces the borrowed 5-layer Transformer `CodePredictor`. At each `12.5 Hz` frame `t`, steps 16
       causal RWKV-7 depth positions `[h_t, c_0, c_1, ..., c_14]` to predict fine RVQ codebooks `1..15`.
  4. Dual-`CUDAGraph` Streaming Inference (`prefill_stream` + `step_one_frame`):
     - Exact mathematical equivalence between parallel `forward` and frame-by-frame `step_one_frame`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from all_rwkv.talker.g2p_bilingual import VOCAB_SIZE as BILINGUAL_PHONEME_VOCAB_SIZE
from all_rwkv.talker.wkv7_cuda_talker import wkv7_run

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
# 1. Standalone Pure RWKV-7 g1 Building Blocks (Zero External Dependencies)
# ---------------------------------------------------------------------------

class PureRWKV7TimeMix(nn.Module):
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

    def init_from_scratch(self, n_layer: int) -> None:
        with torch.no_grad():
            ratio_0_to_1 = self.layer_id / max(1, n_layer - 1)
            ratio_1_to_almost0 = 1.0 - (self.layer_id / max(1, n_layer))
            ddd = torch.linspace(0.0, 1.0, self.n_embd).view(1, 1, self.n_embd)
            self.x_r.copy_(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
            self.x_w.copy_(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_k.copy_(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_v.copy_(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_a.copy_(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_g.copy_(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))

            decay_speed = torch.linspace(0.0, 1.0, self.n_embd).view(1, 1, self.n_embd)
            self.w0.copy_(-6.0 + 5.0 * torch.pow(decay_speed, 0.7 + 1.3 * ratio_0_to_1))
            nn.init.zeros_(self.w1)
            nn.init.orthogonal_(self.w2, gain=0.1)

            nn.init.zeros_(self.a0)
            nn.init.zeros_(self.a1)
            nn.init.orthogonal_(self.a2, gain=0.1)

            if self.layer_id > 0:
                self.v0.fill_(1.0)
                nn.init.zeros_(self.v1)
                nn.init.orthogonal_(self.v2, gain=0.1)

            nn.init.zeros_(self.g1)
            nn.init.orthogonal_(self.g2, gain=0.1)
            self.k_k.fill_(0.85)
            self.k_a.fill_(1.0)
            nn.init.zeros_(self.r_k)

            scale = 0.5 / math.sqrt(self.n_embd)
            nn.init.uniform_(self.receptance.weight, -scale, scale)
            nn.init.uniform_(self.key.weight, -scale, scale)
            nn.init.uniform_(self.value.weight, -scale, scale)
            nn.init.zeros_(self.output.weight)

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
            xx = torch.cat([torch.zeros(B, 1, C, device=x.device, dtype=x.dtype), x[:, :-1, :]], dim=1) - x
        else:
            xx = torch.cat([x_prev.unsqueeze(1), x[:, :-1, :]], dim=1) - x
        next_x_prev = x[:, -1, :]

        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        w = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        k = self.key(xk)
        v = self.value(xv)

        if self.layer_id == 0:
            v_first = v
        else:
            assert v_first is not None
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)

        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = k * self.k_k
        kk = F.normalize(kk.view(B, T, H, N), dim=-1, p=2.0).view(B, T, C)
        k = k * (1.0 + (a - 1.0) * self.k_a)

        r4 = r.view(B, T, H, N)
        w4 = w.view(B, T, H, N)
        k4 = k.view(B, T, H, N)
        v4 = v.view(B, T, H, N)
        a4 = (-kk).view(B, T, H, N)
        b4 = (kk * a).view(B, T, H, N)

        if torch.is_autocast_enabled() and use_cuda_kernel and T > 1:
            ac_dt = torch.get_autocast_gpu_dtype()
            r4, w4, k4, v4, a4, b4 = [z.to(ac_dt) for z in (r4, w4, k4, v4, a4, b4)]

        y, next_state = wkv7_run(
            r4,
            w4,
            k4,
            v4,
            a4,
            b4,
            s0=wkv_state,
            use_cuda_kernel=use_cuda_kernel,
        )

        y_flat = self.ln_x(y.reshape(B * T, C)).view(B, T, C)
        rk_bonus = ((r4 * k4 * self.r_k.view(1, 1, H, N).to(r4.dtype)).sum(dim=-1, keepdim=True) * v4).view(B, T, C)
        out = self.output(((y_flat + rk_bonus) * g).to(self.output.weight.dtype))
        return out, v_first, next_x_prev, next_state


class PureRWKV7ChannelMix(nn.Module):
    def __init__(self, layer_id: int, n_embd: int, d_ffn: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.n_embd = n_embd
        self.x_k = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.key = nn.Linear(n_embd, d_ffn, bias=False)
        self.value = nn.Linear(d_ffn, n_embd, bias=False)

    def init_from_scratch(self, n_layer: int) -> None:
        with torch.no_grad():
            ratio_1_to_almost0 = 1.0 - (self.layer_id / max(1, n_layer))
            ddd = torch.linspace(0.0, 1.0, self.n_embd).view(1, 1, self.n_embd)
            self.x_k.copy_(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            scale = 0.5 / math.sqrt(self.n_embd)
            nn.init.uniform_(self.key.weight, -scale, scale)
            nn.init.zeros_(self.value.weight)

    def forward(
        self,
        x: torch.Tensor,
        x_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        if x_prev is None:
            xx = torch.cat([torch.zeros(B, 1, C, device=x.device, dtype=x.dtype), x[:, :-1, :]], dim=1) - x
        else:
            xx = torch.cat([x_prev.unsqueeze(1), x[:, :-1, :]], dim=1) - x
        next_x_prev = x[:, -1, :]
        k = torch.relu(self.key(x + xx * self.x_k)).square()
        return self.value(k), next_x_prev


class PureRWKV7Block(nn.Module):
    def __init__(
        self,
        layer_id: int,
        n_embd: int,
        head_size: int,
        d_ffn: int,
        d_decay: int = 64,
        d_iclr: int = 64,
        d_val: int = 32,
        d_gate: int = 128,
        with_ln0: bool = True,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.ln0 = nn.LayerNorm(n_embd) if (layer_id == 0 and with_ln0) else None
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.att = PureRWKV7TimeMix(layer_id, n_embd, head_size, d_decay, d_iclr, d_val, d_gate)
        self.ffn = PureRWKV7ChannelMix(layer_id, n_embd, d_ffn)

    def init_from_scratch(self, n_layer: int) -> None:
        self.att.init_from_scratch(n_layer)
        self.ffn.init_from_scratch(n_layer)

    def forward(
        self,
        x: torch.Tensor,
        v_first: Optional[torch.Tensor],
        state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        use_cuda_kernel: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.ln0 is not None:
            x = self.ln0(x)
        att_prev = state[0] if state is not None else None
        wkv_st = state[1] if state is not None else None
        ffn_prev = state[2] if state is not None else None

        dx, v_first, next_att_prev, next_wkv = self.att(
            self.ln1(x), v_first, att_prev, wkv_st, use_cuda_kernel=use_cuda_kernel
        )
        x = x + dx
        df, next_ffn_prev = self.ffn(self.ln2(x), ffn_prev)
        x = x + df
        return x, v_first, (next_att_prev, next_wkv, next_ffn_prev)


class PureRWKV7Backbone(nn.Module):
    """100% Pure RWKV-7 Stack (`0` Self-Attention, `0` Cross-Attention)."""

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
        with_emb: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.head_size = head_size
        self.n_head = n_embd // head_size
        self.d_ffn = d_ffn
        self.d_decay = d_decay
        self.d_iclr = d_iclr
        self.d_val = d_val
        self.d_gate = d_gate

        self.emb = nn.Embedding(vocab_size, n_embd) if with_emb else None
        self.blocks = nn.ModuleList([
            PureRWKV7Block(i, n_embd, head_size, d_ffn, d_decay, d_iclr, d_val, d_gate)
            for i in range(n_layer)
        ])
        self.ln_out = nn.LayerNorm(n_embd)

    def init_from_scratch(self) -> None:
        if self.emb is not None:
            nn.init.normal_(self.emb.weight, 0.0, 0.02)
        for blk in self.blocks:
            blk.init_from_scratch(self.n_layer)

    @classmethod
    def from_pretrained_pth(cls, pth_path: str | Path, with_emb: bool = True) -> "PureRWKV7Backbone":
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
            with_emb=with_emb,
        )
        skip_keys = {"blocks.0.att.v0", "blocks.0.att.v1", "blocks.0.att.v2"}
        filtered = {
            k: v
            for k, v in sd.items()
            if not k.startswith("head.") and k not in skip_keys and (with_emb or k != "emb.weight")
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
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        v_first = None
        new_states = []
        for i, blk in enumerate(self.blocks):
            st = states[i] if states is not None else None
            if grad_checkpoint and self.training and states is None:
                def _run(inp: torch.Tensor, vf: Optional[torch.Tensor], b: PureRWKV7Block = blk):
                    out, vf_out, _ = b(inp, vf, None, use_cuda_kernel=use_cuda_kernel)
                    return out, vf_out

                x, v_first = torch.utils.checkpoint.checkpoint(_run, x, v_first, use_reentrant=False)
                new_states.append(None)  # type: ignore[arg-type]
            else:
                x, v_first, nst = blk(x, v_first, st, use_cuda_kernel=use_cuda_kernel)
                new_states.append(nst)
        return self.ln_out(x), new_states


# ---------------------------------------------------------------------------
# 2. Pure RWKV-7 Phoneme Encoder & Pure Depth-RWKV-7 Multi-Codebook Predictor
# ---------------------------------------------------------------------------

class PureRwkvPhonemeEncoder(nn.Module):
    """Attention-free Mandarin Pinyin + English ARPAbet Phoneme Encoder (Masked Conv1d + 4L Pure RWKV-7)."""

    def __init__(
        self,
        vocab_size: int = BILINGUAL_PHONEME_VOCAB_SIZE,
        d_model: int = 1024,
        n_layers: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.conv_ln = nn.LayerNorm(d_model)

        d_sub = max(32, d_model // 16)
        self.blocks = nn.ModuleList([
            PureRWKV7Block(
                i,
                n_embd=d_model,
                head_size=64,
                d_ffn=d_model * 2,
                d_decay=d_sub,
                d_iclr=d_sub,
                d_val=max(32, d_sub // 2),
                d_gate=max(64, d_sub * 2),
            )
            for i in range(n_layers)
        ])
        for blk in self.blocks:
            blk.init_from_scratch(n_layers)
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, ph_ids: torch.Tensor, valid_mask: torch.Tensor, use_cuda_kernel: bool = True) -> torch.Tensor:
        """`ph_ids`: `[B, M]` long, `valid_mask`: `[B, M]` bool (`True` = valid phoneme)."""
        v = valid_mask.unsqueeze(-1).to(self.emb.weight.dtype)
        vt = v.transpose(1, 2)
        x = self.emb(ph_ids) * v
        c = F.gelu(self.conv1(x.transpose(1, 2)) * vt)
        c = self.drop(c) * vt
        c = F.gelu(self.conv2(c) * vt).transpose(1, 2)
        x = self.conv_ln(x + c) * v

        v_first = None
        for blk in self.blocks:
            x, v_first, _ = blk(x, v_first, None, use_cuda_kernel=use_cuda_kernel)
            x = x * v
        return self.ln_out(x) * v


class PureRwkv7DepthPredictor(nn.Module):
    """100% From-Scratch Pure RWKV-7 Fine-Codebook Predictor (RVQ `1..15`, `0` Transformer Layers).

    At each `12.5 Hz` frame `t`, processes a 16-step causal depth sequence:
      `pos 0`:  `proj_h(h_t)  + depth_pos[0]`
      `pos 1`:  `proj_c(e_0)  + depth_pos[1]` -> `heads[0]`  predicts `c_1`
      ...
      `pos 15`: `proj_c(e_14) + depth_pos[15]` -> `heads[14]` predicts `c_15`
    """

    def __init__(
        self,
        d_in: int = 1024,
        d_depth: int = 512,
        n_layers: int = 6,
        n_codebooks: int = 16,
        codebook_size: int = 2048,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_depth = d_depth
        self.n_layers = n_layers
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size

        self.proj_h = nn.Linear(d_in, d_depth)
        self.proj_c = nn.ModuleList([nn.Linear(d_in, d_depth, bias=False) for _ in range(n_codebooks - 1)])
        self.depth_pos = nn.Parameter(torch.randn(1, n_codebooks, d_depth) * 0.02)

        self.blocks = nn.ModuleList([
            PureRWKV7Block(
                i,
                n_embd=d_depth,
                head_size=64,
                d_ffn=d_depth * 3,
                d_decay=64,
                d_iclr=64,
                d_val=32,
                d_gate=128,
            )
            for i in range(n_layers)
        ])
        self.ln_out = nn.LayerNorm(d_depth)
        self.heads = nn.ModuleList([
            nn.Linear(d_depth, codebook_size, bias=False) for _ in range(n_codebooks - 1)
        ])
        self.init_from_scratch()

    def init_from_scratch(self) -> None:
        for blk in self.blocks:
            blk.init_from_scratch(self.n_layers)
        with torch.no_grad():
            nn.init.orthogonal_(self.proj_h.weight, gain=0.5)
            nn.init.zeros_(self.proj_h.bias)
            for pc in self.proj_c:
                nn.init.orthogonal_(pc.weight, gain=0.5)
            for hd in self.heads:
                nn.init.normal_(hd.weight, 0.0, 0.02)

    def forward_sequence(
        self,
        h_frames: torch.Tensor,            # [N_f, d_in]
        code_embs_0_to_14: List[torch.Tensor],  # 15 tensors each [N_f, d_in]
        use_cuda_kernel: bool = True,
    ) -> torch.Tensor:
        """Parallel training forward over `N_f` frames -> `h_depth [N_f, 16, d_depth]`."""
        parts = [self.proj_h(h_frames).unsqueeze(1)]
        for i in range(self.n_codebooks - 1):
            parts.append(self.proj_c[i](code_embs_0_to_14[i]).unsqueeze(1))
        x = torch.cat(parts, dim=1) + self.depth_pos.to(h_frames.dtype)  # [N_f, 16, d_depth]

        v_first = None
        for blk in self.blocks:
            x, v_first, _ = blk(x, v_first, None, use_cuda_kernel=use_cuda_kernel)
        return self.ln_out(x)

    def step_depth_token(
        self,
        x_step: torch.Tensor,  # [1, 1, d_depth]
        states: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        use_cuda_kernel: bool = True,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        v_first = None
        new_states = []
        x = x_step
        for i, blk in enumerate(self.blocks):
            x, v_first, nst = blk(x, v_first, states[i], use_cuda_kernel=use_cuda_kernel)
            new_states.append(nst)
        return self.ln_out(x), new_states

    def init_zero_states(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        n_head = self.d_depth // 64
        return [
            (
                torch.zeros(batch_size, self.d_depth, device=device, dtype=dtype),
                torch.zeros(batch_size, n_head, 64, 64, device=device, dtype=torch.float32),
                torch.zeros(batch_size, self.d_depth, device=device, dtype=dtype),
            )
            for _ in range(self.n_layers)
        ]


# ---------------------------------------------------------------------------
# 3. Config, Stream State & `Rwkv7PureTalkerV5`
# ---------------------------------------------------------------------------

@dataclass
class PureTalkerV5Config:
    n_codebooks: int = 16
    codebook_size: int = 2048
    n_anime_speakers: int = 8
    phoneme_vocab_size: int = BILINGUAL_PHONEME_VOCAB_SIZE
    phoneme_enc_layers: int = 4
    depth_hidden_size: int = 512
    depth_num_layers: int = 6
    freeze_text_emb: bool = False
    g1_end: int = 8
    # Training loss weights
    w_g0_ce: float = 1.0
    w_depth_g1: float = 1.2   # RVQ 1..7
    w_depth_g2: float = 0.9   # RVQ 8..15
    w_hidden: float = 0.20    # Auxiliary teacher latent alignment (via training-only head)
    w_g0_kl: float = 0.50     # Teacher g0 soft-logit KL
    w_depth_kl: float = 0.40  # Teacher depth RVQ 1..15 soft-logit KL
    kl_temp: float = 2.0
    label_smoothing: float = 0.02
    dropout: float = 0.04
    audio_drop_fine_prob: float = 0.05
    cfg_drop_prob: float = 0.10


@dataclass
class PureTalkerStreamState:
    rwkv_states: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    h_last: torch.Tensor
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


class PureRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class Rwkv7PureTalkerV5(nn.Module):
    """100% Pure RWKV-7 Bilingual 12.5Hz Streaming Talker (`0` Attention Layers, `0` Borrowed Tensors)."""

    def __init__(self, backbone: PureRWKV7Backbone, cfg: PureTalkerV5Config) -> None:
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg
        D = backbone.n_embd
        V = cfg.codebook_size
        K = cfg.n_codebooks
        self.eos_id = V  # 2048

        if cfg.freeze_text_emb and self.backbone.emb is not None:
            self.backbone.emb.weight.requires_grad_(False)

        # 1. Special boundary & unconditional CFG tokens
        self.null_prefix_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.ph_sep_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.audio_bos_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.in_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

        # 2. Speaker conditioning (1024-d / 192-d ECAPA + 8-character residual)
        self.spk_proj = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )
        self.anime_spk_delta = nn.Embedding(cfg.n_anime_speakers + 1, D, padding_idx=0)

        # 3. Pure RWKV-7 Phoneme Encoder (`0` Transformer layers)
        self.phoneme_enc = PureRwkvPhonemeEncoder(
            vocab_size=cfg.phoneme_vocab_size,
            d_model=D,
            n_layers=cfg.phoneme_enc_layers,
            dropout=cfg.dropout,
        )

        # 4. All 16 From-Scratch RVQ Codebook Embeddings + Acoustic Feedback Bridge
        self.rvq_embs = nn.ModuleList([
            nn.Embedding(V + (2 if k == 0 else 1), D, padding_idx=(V + 1 if k == 0 else V))
            for k in range(K)
        ])
        self.audio_in_ln = nn.LayerNorm(D)
        self.audio_in_proj = nn.Linear(D, D, bias=False)
        self.audio_in_scale = nn.Parameter(torch.tensor(0.5))

        # 5. Pure RWKV-7 Acoustic Latent Head & Group-0 Token Head
        self.out_norm = PureRMSNorm(D)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.head_g0 = nn.Linear(D, V + 1, bias=False)

        # 6. 100% From-Scratch Pure Depth-RWKV-7 Predictor (RVQ 1..15)
        self.depth_predictor = PureRwkv7DepthPredictor(
            d_in=D,
            d_depth=cfg.depth_hidden_size,
            n_layers=cfg.depth_num_layers,
            n_codebooks=K,
            codebook_size=V,
        )

        self._init_new_params()
        self._rwkv_graph_epoch_ctr = 0

    def _init_new_params(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.null_prefix_emb, 0.0, 0.02)
            nn.init.normal_(self.ph_sep_emb, 0.0, 0.02)
            nn.init.normal_(self.audio_bos_emb, 0.0, 0.02)
            nn.init.zeros_(self.anime_spk_delta.weight)
            for k, emb in enumerate(self.rvq_embs):
                nn.init.normal_(emb.weight, 0.0, 0.02)
                pad_i = self.eos_id + 1 if k == 0 else self.cfg.codebook_size
                emb.weight[pad_i].zero_()
            nn.init.eye_(self.audio_in_proj.weight)
            nn.init.normal_(self.out_proj[3].weight, 0.0, 0.02)
            nn.init.zeros_(self.out_proj[3].bias)
            nn.init.normal_(self.head_g0.weight, 0.0, 0.02)

    @torch.no_grad()
    def zero_pad_embs(self) -> None:
        self.anime_spk_delta.weight[0].zero_()
        for k, emb in enumerate(self.rvq_embs):
            pad_i = self.eos_id + 1 if k == 0 else self.cfg.codebook_size
            emb.weight[pad_i].zero_()

    def project_acoustic_hidden(self, h: torch.Tensor) -> torch.Tensor:
        return self.out_norm(h) + self.out_proj(h)

    def _project_speaker(
        self,
        ecapa_embeds: torch.Tensor,
        anime_spk_ids: Optional[torch.Tensor],
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        D = self.backbone.n_embd
        ec = F.normalize(ecapa_embeds.float(), dim=-1)
        if ec.shape[-1] < D:
            ec = F.pad(ec, (0, D - ec.shape[-1]))
        elif ec.shape[-1] > D:
            ec = F.normalize(ec[..., :D], dim=-1)
        spk_e = self.spk_proj(ec.to(self.spk_proj[0].weight.dtype)).to(target_dtype)
        if anime_spk_ids is not None:
            spk_e = spk_e + self.anime_spk_delta(anime_spk_ids.to(ec.device)).to(target_dtype)
        return spk_e

    def _embed_audio_frames(
        self,
        g0_mat: torch.Tensor,    # [B, S]
        rest_mat: torch.Tensor,  # [B, S, 15]
        valid_audio: torch.Tensor,
    ) -> torch.Tensor:
        e_g0 = self.rvq_embs[0](g0_mat)
        e_fine = torch.zeros_like(e_g0)
        for i in range(self.cfg.n_codebooks - 1):
            e_fine = e_fine + self.rvq_embs[i + 1](rest_mat[:, :, i])

        if self.training and self.cfg.audio_drop_fine_prob > 0.0:
            p = self.cfg.audio_drop_fine_prob
            keep = (torch.rand(e_g0.shape[0], e_g0.shape[1], 1, device=e_g0.device) >= p).to(e_fine.dtype)
            e_sum = e_g0 + e_fine * keep * (1.0 / max(1e-3, 1.0 - p))
        else:
            e_sum = e_g0 + e_fine

        e_proj = self.audio_in_proj(self.audio_in_ln(e_sum)) * self.audio_in_scale.to(e_sum.dtype)
        return e_proj * valid_audio.unsqueeze(-1).to(e_proj.dtype)

    def _compute_depth_loss(
        self,
        h_frames: torch.Tensor,                              # [N_f, D]
        flat_codes: torch.Tensor,                            # [N_f, 16] long
        teacher_depth_logits: Optional[torch.Tensor] = None, # optional [N_f, 15, V] from offline teacher
        teacher_depth_mask: Optional[torch.Tensor] = None,   # optional [N_f] bool mask where teacher logits exist
        chunk_frames: int = 256,
        grad_checkpoint: bool = False,
        use_cuda_kernel: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        device = h_frames.device
        K = self.cfg.n_codebooks
        V = self.cfg.codebook_size
        g1_end = self.cfg.g1_end
        ls = self.cfg.label_smoothing
        T_kl = float(self.cfg.kl_temp)
        N_f = h_frames.shape[0]
        N_kl_tot = int(teacher_depth_mask.sum().item()) if teacher_depth_mask is not None else (N_f if teacher_depth_logits is not None else 0)

        loss_g1_sum = torch.zeros((), device=device, dtype=torch.float32)
        loss_g2_sum = torch.zeros((), device=device, dtype=torch.float32)
        loss_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        acc1_hits, acc1_tot, acc2_hits, acc2_tot = 0, 0, 0, 0

        for s0 in range(0, N_f, chunk_frames):
            s1 = min(N_f, s0 + chunk_frames)
            hf = h_frames[s0:s1]
            fc = flat_codes[s0:s1]
            nc = s1 - s0
            w_c = float(nc) / float(max(1, N_f))
            t_dl = teacher_depth_logits[s0:s1] if teacher_depth_logits is not None else None
            t_dm = teacher_depth_mask[s0:s1] if teacher_depth_mask is not None else None
            has_kl_c = (t_dl is not None) and (t_dm is None or bool(t_dm.any().item()))
            n_kl_c = int(t_dm.sum().item()) if (t_dm is not None) else nc

            def _run_depth_chunk(
                hf_in: torch.Tensor,
                fc_in: torch.Tensor = fc,
                tdl_in: Optional[torch.Tensor] = t_dl,
                tdm_in: Optional[torch.Tensor] = t_dm,
                do_kl: bool = has_kl_c,
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                c_embs = [self.rvq_embs[i](fc_in[:, i]) for i in range(K - 1)]
                h_depth = self.depth_predictor.forward_sequence(hf_in, c_embs, use_cuda_kernel=use_cuda_kernel)
                g1_c = torch.zeros((), device=device, dtype=torch.float32)
                g2_c = torch.zeros((), device=device, dtype=torch.float32)
                kl_c = torch.zeros((), device=device, dtype=torch.float32)
                h1_c = torch.zeros((), device=device, dtype=torch.long)
                h2_c = torch.zeros((), device=device, dtype=torch.long)
                for k in range(1, K):
                    lk = self.depth_predictor.heads[k - 1](h_depth[:, k, :])
                    tk = fc_in[:, k]
                    ce_k = F.cross_entropy(lk, tk, label_smoothing=ls)
                    if k < g1_end:
                        g1_c = g1_c + ce_k
                        with torch.no_grad():
                            h1_c = h1_c + (lk.detach().argmax(-1) == tk).sum()
                    else:
                        g2_c = g2_c + ce_k
                        with torch.no_grad():
                            h2_c = h2_c + (lk.detach().argmax(-1) == tk).sum()
                    if do_kl and tdl_in is not None:
                        tl_k = (tdl_in[tdm_in, k - 1, :V] if tdm_in is not None else tdl_in[:, k - 1, :V]).float() / T_kl
                        sl_k = (lk[tdm_in] if tdm_in is not None else lk).float() / T_kl
                        kl_c = kl_c + (T_kl * T_kl) * F.kl_div(
                            F.log_softmax(sl_k, dim=-1),
                            F.softmax(tl_k, dim=-1),
                            reduction="batchmean",
                        )
                return g1_c, g2_c, kl_c, h1_c, h2_c

            if grad_checkpoint and self.training:
                g1_c, g2_c, kl_chunk, h1_t, h2_t = torch.utils.checkpoint.checkpoint(
                    _run_depth_chunk, hf, use_reentrant=False
                )
            else:
                g1_c, g2_c, kl_chunk, h1_t, h2_t = _run_depth_chunk(hf)

            loss_g1_sum = loss_g1_sum + g1_c * w_c
            loss_g2_sum = loss_g2_sum + g2_c * w_c
            acc1_hits += int(h1_t.item())
            acc1_tot += nc * max(0, g1_end - 1)
            acc2_hits += int(h2_t.item())
            acc2_tot += nc * max(0, K - g1_end)

            if has_kl_c and N_kl_tot > 0:
                loss_kl_sum = loss_kl_sum + (kl_chunk / float(K - 1)) * (float(n_kl_c) / float(N_kl_tot))

        return (
            loss_g1_sum / float(max(1, g1_end - 1)),
            loss_g2_sum / float(max(1, K - g1_end)),
            loss_kl_sum,
            acc1_hits / max(1, acc1_tot),
            acc2_hits / max(1, acc2_tot),
        )

    def forward(
        self,
        ecapa_embeds: torch.Tensor,
        text_ids_list: Sequence[Sequence[int]],
        ph_ids_list: Sequence[Sequence[int]],
        codes_list: Sequence[torch.Tensor],
        anime_spk_ids: Optional[torch.Tensor] = None,
        teacher_hiddens: Optional[Sequence[Optional[torch.Tensor]]] = None,
        teacher_g0_logits: Optional[Sequence[Optional[torch.Tensor]]] = None,
        teacher_depth_logits_fn: Optional[Any] = None,
        force_uncond_mask: Optional[torch.Tensor] = None,
        grad_checkpoint: bool = False,
        depth_grad_checkpoint: Optional[bool] = None,
        cp_chunk_frames: int = 256,
        use_cuda_kernel: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Parallel causal training forward:
        Sequence layout per sample `b`:
          - Conditional:   `[TextBPE_0..Lt-1, <PH_SEP>, Phoneme_0..Lp-1, SPK_b, AUDIO_BOS, Aud_0..T-1]`
          - Unconditional: `[NULL_PREFIX, SPK_b, AUDIO_BOS, Aud_0..T-1]`
        """
        device = ecapa_embeds.device
        B = len(codes_list)
        K = self.cfg.n_codebooks
        V = self.cfg.codebook_size
        ls = self.cfg.label_smoothing

        if force_uncond_mask is not None:
            uncond_mask = force_uncond_mask.to(device=device, dtype=torch.bool)
        elif self.training and self.cfg.cfg_drop_prob > 0.0:
            uncond_mask = torch.rand(B, device=device) < self.cfg.cfg_drop_prob
        else:
            uncond_mask = torch.zeros(B, device=device, dtype=torch.bool)

        # 1. Encode phoneme sequences via 4-layer Pure RWKV-7 Phoneme Encoder
        M_max = max(1, max((len(p) for p in ph_ids_list), default=1))
        ph_mat = torch.zeros(B, M_max, dtype=torch.long)
        ph_valid = torch.zeros(B, M_max, dtype=torch.bool)
        for b, p in enumerate(ph_ids_list):
            if len(p) > 0:
                ph_mat[b, : len(p)] = torch.tensor(p, dtype=torch.long)
                ph_valid[b, : len(p)] = True
            else:
                ph_mat[b, 0] = 1
                ph_valid[b, 0] = True
        ph_mat = ph_mat.to(device, non_blocking=True)
        ph_valid = ph_valid.to(device, non_blocking=True)
        ph_embs = self.phoneme_enc(ph_mat, ph_valid, use_cuda_kernel=use_cuda_kernel)  # [B, M_max, D]

        # 2. Compute prefix lengths before `[SPK, AUDIO_BOS]`
        prefix_lens: List[int] = []
        txt_lens: List[int] = []
        ph_lens: List[int] = []
        for b in range(B):
            lt = len(text_ids_list[b])
            lp = max(1, len(ph_ids_list[b]))
            txt_lens.append(max(1, lt))
            ph_lens.append(lp)
            if bool(uncond_mask[b].item()) or lt == 0:
                prefix_lens.append(1)  # [NULL_PREFIX]
            else:
                prefix_lens.append(lt + 1 + lp)  # [Text_0..lt-1, <PH_SEP>, Ph_0..lp-1]

        seq_lens = [prefix_lens[b] + 2 + int(codes_list[b].shape[0]) for b in range(B)]
        S_max = max(seq_lens)

        g0_mat = torch.full((B, S_max), V + 1, dtype=torch.long)
        rest_mat = torch.full((B, S_max, K - 1), V, dtype=torch.long)
        valid_audio = torch.zeros(B, S_max, dtype=torch.bool)
        targets_g0 = torch.full((B, S_max), -100, dtype=torch.long)
        depth_frame_mask = torch.zeros(B, S_max, dtype=torch.bool)
        flat_codes_list: List[torch.Tensor] = []

        max_txt = max(txt_lens)
        txt_id_mat = torch.zeros(B, max_txt, dtype=torch.long)

        for b, codes in enumerate(codes_list):
            Lpfx = prefix_lens[b]
            T = int(codes.shape[0])
            is_uncond = bool(uncond_mask[b].item()) or len(text_ids_list[b]) == 0
            if not is_uncond:
                lt = len(text_ids_list[b])
                txt_id_mat[b, :lt] = torch.tensor(text_ids_list[b], dtype=torch.long)

            g0_mat[b, Lpfx + 2 : Lpfx + 2 + T] = codes[:, 0].cpu()
            rest_mat[b, Lpfx + 2 : Lpfx + 2 + T, :] = codes[:, 1:K].cpu()
            valid_audio[b, Lpfx + 2 : Lpfx + 2 + T] = True

            targets_g0[b, Lpfx + 1 : Lpfx + 1 + T] = codes[:, 0].cpu()
            targets_g0[b, Lpfx + 1 + T] = self.eos_id
            depth_frame_mask[b, Lpfx + 1 : Lpfx + 1 + T] = True
            flat_codes_list.append(codes)

        g0_mat = g0_mat.to(device, non_blocking=True)
        rest_mat = rest_mat.to(device, non_blocking=True)
        valid_audio = valid_audio.to(device, non_blocking=True)
        targets_g0 = targets_g0.to(device, non_blocking=True)
        depth_frame_mask = depth_frame_mask.to(device, non_blocking=True)
        txt_id_mat = txt_id_mat.to(device, non_blocking=True)
        flat_codes = torch.cat([c.to(device, non_blocking=True).long() for c in flat_codes_list], dim=0)

        in_embeds = self._embed_audio_frames(g0_mat, rest_mat, valid_audio)
        assert self.backbone.emb is not None
        raw_txt_embs = self.backbone.emb(txt_id_mat).to(in_embeds.dtype)
        ph_embs = ph_embs.to(in_embeds.dtype)
        spk_e = self._project_speaker(ecapa_embeds, anime_spk_ids, in_embeds.dtype)
        sep_e = self.ph_sep_emb[0, 0].to(in_embeds.dtype)
        bos_e = self.audio_bos_emb[0, 0].to(in_embeds.dtype)
        null_e = self.null_prefix_emb[0, 0].to(in_embeds.dtype)

        prefix_overlay = torch.zeros_like(in_embeds)
        overlay_mask = torch.zeros(B, S_max, 1, device=device, dtype=in_embeds.dtype)
        for b in range(B):
            Lpfx = prefix_lens[b]
            is_uncond = bool(uncond_mask[b].item()) or len(text_ids_list[b]) == 0
            if is_uncond:
                prefix_overlay[b, 0, :] = null_e
            else:
                lt = len(text_ids_list[b])
                lp = ph_lens[b]
                prefix_overlay[b, :lt, :] = raw_txt_embs[b, :lt, :]
                prefix_overlay[b, lt, :] = sep_e
                prefix_overlay[b, lt + 1 : lt + 1 + lp, :] = ph_embs[b, :lp, :]
            prefix_overlay[b, Lpfx, :] = spk_e[b]
            prefix_overlay[b, Lpfx + 1, :] = bos_e
            overlay_mask[b, : Lpfx + 2, 0] = 1.0

        in_embeds = self.in_drop(in_embeds * (1.0 - overlay_mask) + prefix_overlay)

        # 3. 24-layer Pure RWKV-7 Temporal Backbone (`0` CrossAttn!)
        h, _ = self.backbone.forward_embeds(
            in_embeds,
            states=None,
            use_cuda_kernel=use_cuda_kernel,
            grad_checkpoint=grad_checkpoint,
        )
        h_ac = self.project_acoustic_hidden(h)  # [B, S_max, D]
        logits_g0 = self.head_g0(self.in_drop(h_ac))  # [B, S_max, V + 1]

        loss_g0_ce = F.cross_entropy(
            logits_g0.reshape(-1, V + 1),
            targets_g0.reshape(-1),
            ignore_index=-100,
            label_smoothing=ls,
        )

        # 4. Pure Depth-RWKV-7 Loss (+ optional offline teacher depth soft-logit KL!)
        h_depth_in = h_ac[depth_frame_mask]
        t_depth_res = teacher_depth_logits_fn(flat_codes) if teacher_depth_logits_fn is not None else None
        if isinstance(t_depth_res, tuple):
            t_depth_logits, t_depth_mask = t_depth_res
        else:
            t_depth_logits, t_depth_mask = t_depth_res, None
        use_depth_ckpt = grad_checkpoint if depth_grad_checkpoint is None else depth_grad_checkpoint
        loss_g1, loss_g2, loss_depth_kl, acc1, acc2 = self._compute_depth_loss(
            h_depth_in,
            flat_codes,
            teacher_depth_logits=t_depth_logits,
            teacher_depth_mask=t_depth_mask,
            chunk_frames=cp_chunk_frames,
            grad_checkpoint=use_depth_ckpt,
            use_cuda_kernel=use_cuda_kernel,
        )
        loss_depth_ce = self.cfg.w_depth_g1 * loss_g1 + self.cfg.w_depth_g2 * loss_g2

        # 5. Optional Teacher Hidden Cosine Alignment & g0 Soft-Logit KL
        loss_hidden = torch.zeros((), device=device, dtype=torch.float32)
        loss_g0_kl = torch.zeros((), device=device, dtype=torch.float32)
        n_hid, n_kl = 0, 0

        if teacher_hiddens is not None:
            hp_c, ht_c = [], []
            for b, th in enumerate(teacher_hiddens):
                if th is None or bool(uncond_mask[b].item()):
                    continue
                Lpfx = prefix_lens[b]
                T = int(codes_list[b].shape[0])
                n_s = min(int(th.shape[0]), T + 1)
                if n_s > 0 and th.shape[-1] == h_ac.shape[-1]:
                    hp_c.append(h_ac[b, Lpfx + 1 : Lpfx + 1 + n_s].float())
                    ht_c.append(th[:n_s].to(device=device, dtype=torch.float32))
                    n_hid += 1
            if hp_c:
                hp_cat = torch.cat(hp_c, dim=0)
                ht_cat = torch.cat(ht_c, dim=0)
                # Scale-invariant cosine alignment (no borrowed RMS scale needed!)
                loss_hidden = (1.0 - F.cosine_similarity(hp_cat, ht_cat, dim=-1, eps=1e-8)).mean()

        if teacher_g0_logits is not None:
            sl_c, tl_c = [], []
            for b, t_log in enumerate(teacher_g0_logits):
                if t_log is None or bool(uncond_mask[b].item()):
                    continue
                Lpfx = prefix_lens[b]
                T = int(codes_list[b].shape[0])
                n_s = min(int(t_log.shape[0]), T + 1)
                if n_s > 0:
                    sl_c.append(logits_g0[b, Lpfx + 1 : Lpfx + 1 + n_s].float())
                    tl_c.append(t_log[:n_s, : V + 1].to(device=device, dtype=torch.float32))
                    n_kl += 1
            if sl_c:
                T_kl = float(self.cfg.kl_temp)
                sl_cat = torch.cat(sl_c, dim=0) / T_kl
                tl_cat = torch.cat(tl_c, dim=0) / T_kl
                loss_g0_kl = (T_kl * T_kl) * F.kl_div(
                    F.log_softmax(sl_cat, dim=-1),
                    F.softmax(tl_cat, dim=-1),
                    reduction="batchmean",
                )

        ddp_touch = 0.0 * (
            self.null_prefix_emb.sum()
            + self.ph_sep_emb.sum()
            + self.anime_spk_delta.weight.sum()
            + ph_embs.sum()
            + (self.backbone.emb.weight[0].sum() if (self.backbone.emb is not None and self.backbone.emb.weight.requires_grad) else 0.0)
        )

        total = (
            self.cfg.w_g0_ce * loss_g0_ce
            + loss_depth_ce
            + (self.cfg.w_depth_kl * loss_depth_kl if t_depth_logits is not None else 0.0)
            + (self.cfg.w_hidden * loss_hidden if n_hid > 0 else 0.0)
            + (self.cfg.w_g0_kl * loss_g0_kl if n_kl > 0 else 0.0)
            + ddp_touch
        )

        with torch.no_grad():
            m0 = targets_g0 != -100
            acc0 = float((logits_g0.argmax(-1)[m0] == targets_g0[m0]).float().mean().item()) if m0.any() else 0.0

        return total, {
            "loss": float(total.item()),
            "loss_g0": float(loss_g0_ce.item()),
            "loss_depth": float(loss_depth_ce.item()),
            "loss_g1": float(loss_g1.item()),
            "loss_g2": float(loss_g2.item()),
            "loss_depth_kl": float(loss_depth_kl.item()),
            "loss_hidden": float(loss_hidden.item()),
            "loss_g0_kl": float(loss_g0_kl.item()),
            "acc_g0": acc0,
            "acc_g1": acc1,
            "acc_g2": acc2,
        }

    # -----------------------------------------------------------------------
    # 4. Dual-CUDAGraph Streaming Synthesis (`prefill_stream` + `step_one_frame`)
    # -----------------------------------------------------------------------

    @staticmethod
    def _sample_1d_tensor(logits_1d: torch.Tensor, temp: float, top_k: int, top_p: float) -> torch.Tensor:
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
        return int(Rwkv7PureTalkerV5._sample_1d_tensor(logits_1d, temp, top_k, top_p).item())

    def compute_cfg_g0_logits(self, h_last: torch.Tensor, cfg_scale: float, use_cfg: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        h_ac = self.project_acoustic_hidden(h_last)
        if use_cfg:
            l2 = self.head_g0(h_ac)[:, 0, :].float()
            lc, lu = l2[0], l2[1]
            lpc = F.log_softmax(lc, dim=-1)
            lpu = F.log_softmax(lu, dim=-1)
            logits_g0 = lpu + cfg_scale * (lpc - lpu)
            p_eos = lpc[self.eos_id].exp().clamp(1e-7, 1.0 - 1e-6)
            lse_speech = torch.logsumexp(logits_g0[: self.eos_id], dim=-1)
            logits_g0[self.eos_id] = lse_speech + torch.log(p_eos / (1.0 - p_eos))
            return logits_g0, h_ac[0:1]
        return self.head_g0(h_ac)[0, 0].float(), h_ac[0:1]

    def _run_depth_autoregressive_15(
        self,
        h_ac_1: torch.Tensor,  # [1, 1, D]
        c0_1: torch.Tensor,    # [1] long
        temp_rest: float,
        top_k_rest: int,
        top_p_rest: float,
        use_cuda_kernel: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure RWKV-7 16-step depth rollout on device (`[16]` codes + `[1, 1, D]` summed RVQ embedding)."""
        dp = self.depth_predictor
        dt = h_ac_1.dtype
        device = h_ac_1.device
        K = self.cfg.n_codebooks

        st = dp.init_zero_states(1, device, dt)
        # Step 0: h_t
        x0 = dp.proj_h(h_ac_1[:, 0, :]).unsqueeze(1) + dp.depth_pos[:, 0:1, :].to(dt)
        _, st = dp.step_depth_token(x0, st, use_cuda_kernel=use_cuda_kernel)

        e0 = F.embedding(c0_1, self.rvq_embs[0].weight)  # [1, D]
        e_sum = e0
        codes_out = [c0_1]
        cur_emb = e0

        for k in range(1, K):
            xk = dp.proj_c[k - 1](cur_emb).unsqueeze(1) + dp.depth_pos[:, k : k + 1, :].to(dt)
            hk, st = dp.step_depth_token(xk, st, use_cuda_kernel=use_cuda_kernel)
            lk = dp.heads[k - 1](hk[0, 0])
            ck = self._sample_1d_tensor(lk, temp_rest, top_k_rest, top_p_rest)  # [1]
            codes_out.append(ck)
            if k < K - 1:
                cur_emb = F.embedding(ck, self.rvq_embs[k].weight)
                e_sum = e_sum + cur_emb
            else:
                e_sum = e_sum + F.embedding(ck, self.rvq_embs[k].weight)

        return torch.cat(codes_out, dim=0), e_sum.unsqueeze(1)

    @torch.no_grad()
    def _sample_depth_frame(
        self,
        h_ac_1: torch.Tensor,
        c0: int,
        temp_rest: float = 0.45,
        top_k_rest: int = 25,
        top_p_rest: float = 0.95,
        force_rest_codes: Optional[Sequence[int]] = None,
        use_cuda_kernel: bool = True,
    ) -> Tuple[List[int], torch.Tensor]:
        device = h_ac_1.device
        K = self.cfg.n_codebooks
        c0_t = torch.tensor([c0], device=device, dtype=torch.long)

        if force_rest_codes is not None:
            frame_codes = [c0] + [int(x) for x in force_rest_codes]
            e_sum = F.embedding(c0_t, self.rvq_embs[0].weight).unsqueeze(1)
            for i in range(1, K):
                ci_t = torch.tensor([frame_codes[i]], device=device, dtype=torch.long)
                e_sum = e_sum + F.embedding(ci_t, self.rvq_embs[i].weight).unsqueeze(1)
            return frame_codes, e_sum

        # Fast CUDAGraph capture for 6-layer Pure Depth-RWKV-7 (~0.7 ms/frame!)
        if device.type == "cuda" and use_cuda_kernel and not self.training:
            dt = h_ac_1.dtype
            g_key = (device, dt, float(temp_rest), int(top_k_rest), float(top_p_rest))
            g_bank = self.__dict__.setdefault("_depth_cudagraph_bank", {})
            entry = g_bank.get(g_key)
            if entry is None:
                st_h = torch.empty((1, 1, self.backbone.n_embd), device=device, dtype=dt)
                st_c0 = torch.zeros((1,), device=device, dtype=torch.long)
                st_h.copy_(h_ac_1)
                st_c0.fill_(c0)

                s = torch.cuda.Stream(device=device)
                s.wait_stream(torch.cuda.current_stream(device=device))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        self._run_depth_autoregressive_15(st_h, st_c0, temp_rest, top_k_rest, top_p_rest, True)
                torch.cuda.current_stream(device=device).wait_stream(s)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    out_codes, out_esum = self._run_depth_autoregressive_15(
                        st_h, st_c0, temp_rest, top_k_rest, top_p_rest, True
                    )
                torch.cuda.current_stream(device=device).wait_stream(s)
                entry = (g, st_h, st_c0, out_codes, out_esum)
                g_bank[g_key] = entry

            g, st_h, st_c0, out_codes, out_esum = entry
            st_h.copy_(h_ac_1)
            st_c0.fill_(c0)
            g.replay()
            return out_codes.tolist(), out_esum.clone()

        codes_t, e_sum = self._run_depth_autoregressive_15(
            h_ac_1, c0_t, temp_rest, top_k_rest, top_p_rest, use_cuda_kernel
        )
        return codes_t.tolist(), e_sum

    def _get_rwkv_step_cudagraph(self, B_eff: int, device: torch.device, dtype: torch.dtype):
        g_key = (device, dtype, B_eff)
        g_bank = self.__dict__.setdefault("_rwkv_step_cudagraph_bank", {})
        entry = g_bank.get(g_key)
        if entry is not None:
            return entry

        D = self.backbone.n_embd
        st_in = torch.zeros((B_eff, 1, D), device=device, dtype=dtype)
        st_states = self.backbone.init_zero_states(B_eff, device, dtype)

        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(s):
            for _ in range(3):
                h_tmp, nxt_tmp = self.backbone.forward_embeds(st_in, states=st_states, use_cuda_kernel=True)
                for (ax, ws, fx), (nax, nws, nfx) in zip(st_states, nxt_tmp):
                    ax.copy_(nax)
                    ws.copy_(nws)
                    fx.copy_(nfx)
        torch.cuda.current_stream(device=device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            st_out, nxt_g = self.backbone.forward_embeds(st_in, states=st_states, use_cuda_kernel=True)
            for (ax, ws, fx), (nax, nws, nfx) in zip(st_states, nxt_g):
                ax.copy_(nax)
                ws.copy_(nws)
                fx.copy_(nfx)
        torch.cuda.current_stream(device=device).wait_stream(s)
        entry = (g, st_in, st_states, st_out)
        g_bank[g_key] = entry
        return entry

    @torch.no_grad()
    def prefill_stream(
        self,
        ecapa_embed: torch.Tensor,
        text_ids: Sequence[int],
        ph_ids: Sequence[int],
        anime_spk_id: int = 0,
        max_frames: int = 300,
        min_frames: int = 6,
        cfg_scale: float = 1.5,
        use_cuda_kernel: bool = True,
    ) -> PureTalkerStreamState:
        self.eval()
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        use_cfg = cfg_scale > 1.0 + 1e-5 and len(text_ids) > 0

        ec = ecapa_embed.to(device)
        if ec.ndim == 1:
            ec = ec.unsqueeze(0)
        aid = torch.tensor([anime_spk_id], device=device, dtype=torch.long)
        spk_e = self._project_speaker(ec, aid, dtype)[0]  # [D]
        sep_e = self.ph_sep_emb[0, 0].to(dtype)
        bos_e = self.audio_bos_emb[0, 0].to(dtype)
        null_e = self.null_prefix_emb[0, 0].to(dtype)

        lp = max(1, len(ph_ids))
        ph_t = torch.tensor([list(ph_ids) if len(ph_ids) > 0 else [1]], device=device, dtype=torch.long)
        ph_v = torch.ones((1, lp), device=device, dtype=torch.bool)
        ph_e = self.phoneme_enc(ph_t, ph_v, use_cuda_kernel=use_cuda_kernel)[0].to(dtype)  # [lp, D]

        assert self.backbone.emb is not None
        if len(text_ids) > 0:
            t_t = torch.tensor(list(text_ids), device=device, dtype=torch.long)
            txt_e = self.backbone.emb(t_t).to(dtype)  # [lt, D]
            cond_seq = torch.cat([txt_e, sep_e.unsqueeze(0), ph_e, spk_e.unsqueeze(0), bos_e.unsqueeze(0)], dim=0).unsqueeze(0)
        else:
            cond_seq = torch.cat([null_e.unsqueeze(0), spk_e.unsqueeze(0), bos_e.unsqueeze(0)], dim=0).unsqueeze(0)

        h_c, st_c = self.backbone.forward_embeds(cond_seq, states=None, use_cuda_kernel=use_cuda_kernel)

        if use_cfg:
            uncond_seq = torch.cat([null_e.unsqueeze(0), spk_e.unsqueeze(0), bos_e.unsqueeze(0)], dim=0).unsqueeze(0)
            h_u, st_u = self.backbone.forward_embeds(uncond_seq, states=None, use_cuda_kernel=use_cuda_kernel)
            states = PureRWKV7Backbone.concat_states(st_c, st_u)
            h_last = torch.cat([h_c[:, -1:, :], h_u[:, -1:, :]], dim=0)
        else:
            states = st_c
            h_last = h_c[:, -1:, :]

        using_graph = False
        graph_ep = -1
        if device.type == "cuda" and use_cuda_kernel:
            B_eff = 2 if use_cfg else 1
            _, _, st_states, _ = self._get_rwkv_step_cudagraph(B_eff, device, dtype)
            for (ax, ws, fx), (sax, sws, sfx) in zip(st_states, states):
                ax.copy_(sax)
                ws.copy_(sws)
                fx.copy_(sfx)
            self._rwkv_graph_epoch_ctr += 1
            graph_ep = self._rwkv_graph_epoch_ctr
            states = st_states
            using_graph = True

        # Adaptive hard cap scaled to spoken phoneme budget (prevents runaway babbling!)
        hard_cap = min(max_frames, max(min_frames + 16, int(lp * 4.5 + 24)))
        return PureTalkerStreamState(
            rwkv_states=states,
            h_last=h_last,
            cfg_scale=cfg_scale,
            use_cfg=use_cfg,
            min_frames=min_frames,
            hard_cap=hard_cap,
            using_rwkv_graph=using_graph,
            rwkv_graph_epoch=graph_ep,
        )

    @torch.no_grad()
    def step_one_frame(
        self,
        stream: PureTalkerStreamState,
        temp_g0: float = 0.62,
        top_k_g0: int = 40,
        top_p_g0: float = 0.92,
        temp_rest: float = 0.45,
        top_k_rest: int = 25,
        top_p_rest: float = 0.95,
        rep_penalty: float = 1.03,
        force_codes: Optional[Sequence[int]] = None,
        use_cuda_kernel: bool = True,
    ) -> Optional[List[int]]:
        if stream.finished or stream.step >= stream.hard_cap:
            stream.finished = True
            return None

        logits_g0, h_ac_1 = self.compute_cfg_g0_logits(stream.h_last, stream.cfg_scale, stream.use_cfg)
        if stream.step < stream.min_frames and force_codes is None:
            logits_g0 = logits_g0.clone()
            logits_g0[self.eos_id] = float("-inf")

        if rep_penalty > 1.0 and stream.g0_hist and force_codes is None:
            logits_g0 = logits_g0.clone()
            for tok in set(stream.g0_hist[-12:]):
                val = logits_g0[tok]
                logits_g0[tok] = val / rep_penalty if val > 0 else val * rep_penalty

        c0 = int(force_codes[0]) if force_codes is not None else self._sample_1d(logits_g0, temp_g0, top_k_g0, top_p_g0)
        if c0 == self.eos_id:
            stream.finished = True
            return None

        stream.g0_hist.append(c0)
        frame_codes, e_sum = self._sample_depth_frame(
            h_ac_1,
            c0,
            temp_rest=temp_rest,
            top_k_rest=top_k_rest,
            top_p_rest=top_p_rest,
            force_rest_codes=force_codes[1:] if force_codes is not None else None,
            use_cuda_kernel=use_cuda_kernel,
        )

        e_next = self.audio_in_proj(self.audio_in_ln(e_sum)) * self.audio_in_scale.to(e_sum.dtype)
        if stream.use_cfg:
            e_next = e_next.expand(2, -1, -1).contiguous()

        if stream.using_rwkv_graph and stream.rwkv_graph_epoch == self._rwkv_graph_epoch_ctr:
            B_eff = 2 if stream.use_cfg else 1
            g, st_in, _, st_out = self._get_rwkv_step_cudagraph(B_eff, e_next.device, e_next.dtype)
            st_in.copy_(e_next)
            g.replay()
            stream.h_last = st_out.clone()
        else:
            stream.h_last, stream.rwkv_states = self.backbone.forward_embeds(
                e_next, states=stream.rwkv_states, use_cuda_kernel=use_cuda_kernel
            )
        stream.step += 1
        return frame_codes

    @torch.no_grad()
    def generate(
        self,
        ecapa_embed: torch.Tensor,
        text_ids: Sequence[int],
        ph_ids: Sequence[int],
        anime_spk_id: int = 0,
        max_frames: int = 300,
        min_frames: int = 6,
        temp_g0: float = 0.62,
        top_k_g0: int = 40,
        top_p_g0: float = 0.92,
        temp_rest: float = 0.45,
        top_k_rest: int = 25,
        top_p_rest: float = 0.95,
        rep_penalty: float = 1.03,
        cfg_scale: float = 1.5,
        use_cuda_kernel: bool = True,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        st = self.prefill_stream(
            ecapa_embed=ecapa_embed,
            text_ids=text_ids,
            ph_ids=ph_ids,
            anime_spk_id=anime_spk_id,
            max_frames=max_frames,
            min_frames=min_frames,
            cfg_scale=cfg_scale,
            use_cuda_kernel=use_cuda_kernel,
        )
        out: List[List[int]] = []
        while not st.finished:
            fr = self.step_one_frame(
                st,
                temp_g0=temp_g0,
                top_k_g0=top_k_g0,
                top_p_g0=top_p_g0,
                temp_rest=temp_rest,
                top_k_rest=top_k_rest,
                top_p_rest=top_p_rest,
                rep_penalty=rep_penalty,
                use_cuda_kernel=use_cuda_kernel,
            )
            if fr is None:
                break
            out.append(fr)
        if not out:
            return torch.zeros((0, self.cfg.n_codebooks), dtype=torch.long, device=device)
        return torch.tensor(out, dtype=torch.long, device=device)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        backbone_pth: Optional[str | Path] = None,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Rwkv7PureTalkerV5":
        """Self-contained checkpoint loader (`0` external `.pth`, `0` `qwen_tts`/`transformers` imports)."""
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd: Dict[str, torch.Tensor] = ck["model"] if "model" in ck else ck
        raw_cfg = dict(ck.get("cfg", {}))
        valid_fields = set(PureTalkerV5Config.__dataclass_fields__.keys())
        cfg = PureTalkerV5Config(**{k: v for k, v in raw_cfg.items() if k in valid_fields})

        if "backbone.emb.weight" in sd:
            vocab_size, n_embd = sd["backbone.emb.weight"].shape
            n_layer = max(int(k.split(".")[2]) for k in sd if k.startswith("backbone.blocks.")) + 1
            head_size = sd["backbone.blocks.0.att.r_k"].shape[1]
            d_ffn = sd["backbone.blocks.0.ffn.key.weight"].shape[0]
            d_decay = sd["backbone.blocks.0.att.w1"].shape[1]
            d_iclr = sd["backbone.blocks.0.att.a1"].shape[1]
            d_val = sd["backbone.blocks.1.att.v1"].shape[1] if n_layer > 1 else 32
            d_gate = sd["backbone.blocks.0.att.g1"].shape[1]
            backbone = PureRWKV7Backbone(
                vocab_size=vocab_size,
                n_layer=n_layer,
                n_embd=n_embd,
                head_size=head_size,
                d_ffn=d_ffn,
                d_decay=d_decay,
                d_iclr=d_iclr,
                d_val=d_val,
                d_gate=d_gate,
                with_emb=True,
            )
        else:
            assert backbone_pth is not None, "backbone.emb.weight missing in checkpoint and backbone_pth not provided"
            backbone = PureRWKV7Backbone.from_pretrained_pth(backbone_pth, with_emb=True)

        model = cls(backbone, cfg)
        model.load_state_dict(sd, strict=True)
        return model.to(device=device, dtype=dtype).eval()

    @torch.no_grad()
    def generate_codes(
        self,
        text: str,
        ecapa_embed: torch.Tensor,
        speaker: str = "march7th",
        max_new_frames: int = 240,
        min_frames: int = 6,
        cfg_scale: float = 1.5,
    ) -> torch.Tensor:
        from all_rwkv.talker.g2p_bilingual import text_to_phoneme_ids
        from all_rwkv.talker.tokenizer import get_world_tokenizer

        tids = get_world_tokenizer().encode(text)[:160]
        pids = text_to_phoneme_ids(text)
        aid = SPEAKER_IDS.get(speaker.strip().lower(), 0) + 1
        return self.generate(
            ecapa_embed=ecapa_embed,
            text_ids=tids,
            ph_ids=pids,
            anime_spk_id=aid,
            max_frames=max_new_frames,
            min_frames=min_frames,
            cfg_scale=cfg_scale,
        )
