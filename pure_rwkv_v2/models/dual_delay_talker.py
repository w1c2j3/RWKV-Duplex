"""Pure-RWKV 2.0 Dual-Delay Talker + 4-Layer RWKV-7 Depth Head (~0.5B total, 0 Transformer, 0 SwiGLU).

Upgrades over legacy `train_py/models/talker_depth.py`:
  1. True 4-Layer RWKV-7 Depth Head (`RWKV7DepthHead`): replaces SwiGLU MLP stack with 4 real
     `RWKV7Block` layers operating across the intra-frame codebook axis `q=0..Q-1` (100% Pure-RWKV!).
  2. Dual-Delay Pattern (Moshi / Qwen3-TTS style):
       - `acoustic_delay_frames = 2` (160 ms text lookahead -> dramatically cleaner Chinese tones & phrasing!)
       - `semantic_lead_frames = 1` (`q=0` semantic/prosody codebook leads acoustic `q=1..Q-1` by 1 frame!)
  3. Flexible Chinese 12.5 Hz Codec Support: `num_codebooks = 16` (Qwen3-TTS-12Hz speech_tokenizer)
     or `8` (Mimi).
  4. Zero-Shot 3-Second Speaker State Prompting (`prefill_speaker_prompt`): locks March 7th timbre
     directly in initial `RWKV7State` so Stage 3A absorbs multi-speaker naturalness while inference
     stays rock-solid on one signature voice!
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_py.models.rwkv7_fla import LN_EPS, RWKV7Backbone, RWKV7Block, RWKV7Dims, RWKV7State
from pure_rwkv_v2.models.init_utils import init_rwkv7_scratch_weights_


@dataclass
class DualDelayTalkerConfig:
    thinker_d_model: int = 2560
    depth_d_model: int = 768
    depth_n_layers: int = 4
    depth_d_ffn: int = 2688
    depth_head_size: int = 64
    num_codebooks: int = 16         # 16 for Qwen3-TTS-12Hz Chinese Codec; 8 for Mimi
    codebook_size: int = 2048
    acoustic_delay_frames: int = 2  # 160 ms text lookahead
    semantic_lead_frames: int = 1   # q=0 precedes q=1..Q-1 by 1 frame
    text_scale: float = 1.0
    acoustic_scale: float = 1.0
    scheduled_sampling_prob: float = 0.15


def apply_dual_delay_targets(
    raw_codes: torch.Tensor,  # [B, T, Q] (-1 on silent frames)
    acoustic_delay_frames: int = 2,
    semantic_lead_frames: int = 1,
    carry_raw_codes: Optional[torch.Tensor] = None,  # [B, K, Q] trailing raw frames from previous TBPTT chunk
) -> torch.Tensor:
    """Applies Moshi/Qwen3-style Dual-Delay shift to target RVQ matrix `[B, T, Q]`.

    At frame `t`:
      - Codebook `q = 0` predicts raw audio frame `t - acoustic_delay_frames`
      - Codebooks `q = 1..Q-1` predict raw audio frame `t - acoustic_delay_frames - semantic_lead_frames`
    Positions before frame 0 are masked with `-1` (ignored in CE loss).
    When `carry_raw_codes` is provided across TBPTT windows, boundary targets are preserved
    bit-identically to shifting the full unchunked session!
    """
    B, T, Q = raw_codes.shape
    d0 = max(0, int(acoustic_delay_frames))
    d1 = max(0, d0 + int(semantic_lead_frames))
    if carry_raw_codes is not None and carry_raw_codes.shape[1] > 0:
        K = carry_raw_codes.shape[1]
        full = torch.cat([carry_raw_codes.to(device=raw_codes.device, dtype=raw_codes.dtype), raw_codes], dim=1)
        full_shifted = apply_dual_delay_targets(
            full,
            acoustic_delay_frames=d0,
            semantic_lead_frames=semantic_lead_frames,
            carry_raw_codes=None,
        )
        return full_shifted[:, K:, :]

    shifted = torch.full_like(raw_codes, -1)
    if d0 < T:
        shifted[:, d0:, 0] = raw_codes[:, : T - d0, 0]
    if Q > 1:
        if d1 < T:
            shifted[:, d1:, 1:] = raw_codes[:, : T - d1, 1:]
    return shifted


class DualDelayCodebookAligner:
    """Streaming de-interleaver aligning Dual-Delay Talker outputs back to codec frame order.

    Generation order at step `t`:
      - `q0` is from raw acoustic frame `t - d0`
      - `q1..Q-1` are from raw acoustic frame `t - (d0 + lead)`
    `push(gen_codes)` buffers `q0` for `lead` steps and emits complete aligned `[..., Q]`
    frames starting at step `t = d0 + lead`. Call `reset()` on barge-in or turn reset.
    """

    def __init__(self, acoustic_delay_frames: int = 2, semantic_lead_frames: int = 1) -> None:
        self.d0 = max(0, int(acoustic_delay_frames))
        self.lead = max(0, int(semantic_lead_frames))
        self.d1 = self.d0 + self.lead
        self._step = 0
        self._q0_fifo: Deque[torch.Tensor] = deque()

    @property
    def num_tail_flush_steps(self) -> int:
        return self.d1

    def reset(self) -> None:
        self._step = 0
        self._q0_fifo.clear()

    def push(self, gen_codes: torch.Tensor) -> Optional[torch.Tensor]:
        """Consumes one generation-order `[..., Q]` tensor; returns aligned acoustic frame or `None`."""
        t = self._step
        self._step += 1
        if t < self.d0:
            return None
        if self.lead == 0:
            return gen_codes.clone()
        self._q0_fifo.append(gen_codes[..., 0].clone())
        if t < self.d1:
            return None
        q0_aligned = self._q0_fifo.popleft()
        aligned = gen_codes.clone()
        aligned[..., 0] = q0_aligned
        return aligned


class RWKV7DepthHead(nn.Module):
    """4-Layer Pure RWKV-7 Depth Autoregressive Head over intra-frame codebooks `q = 0..Q-1`."""

    def __init__(
        self,
        talker_d_model: int,
        depth_d_model: int = 768,
        depth_n_layers: int = 4,
        depth_d_ffn: int = 2688,
        depth_head_size: int = 64,
        num_codebooks: int = 16,
        codebook_size: int = 2048,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_codebooks = int(num_codebooks)
        self.codebook_size = int(codebook_size)
        self.depth_d_model = int(depth_d_model)
        self.dims = RWKV7Dims(
            vocab_size=codebook_size,
            d_model=depth_d_model,
            n_layers=depth_n_layers,
            d_ffn=depth_d_ffn,
            head_size=depth_head_size,
            rank_w=64,
            rank_a=64,
            rank_g=128,
            rank_v=32,
        )
        self.in_proj = nn.Linear(talker_d_model, depth_d_model, bias=True, dtype=dtype)
        self.in_ln = nn.LayerNorm(depth_d_model, eps=LN_EPS, dtype=dtype)
        self.blocks = nn.ModuleList(
            [
                RWKV7Block(dims=self.dims, layer_idx=l, peft_mode="none", dtype=dtype)
                for l in range(depth_n_layers)
            ]
        )
        self.ln_out = nn.LayerNorm(depth_d_model, eps=LN_EPS, dtype=dtype)
        # Codebook-conditioned token embeddings for depth input steps q=1..Q-1
        self.code_emb = nn.Parameter(
            torch.randn(num_codebooks, codebook_size, depth_d_model, dtype=dtype) * 0.04
        )
        self.heads = nn.ModuleList(
            [nn.Linear(depth_d_model, codebook_size, bias=False, dtype=dtype) for _ in range(num_codebooks)]
        )
        init_rwkv7_scratch_weights_(self.blocks)

    def _run_depth_sequence(
        self,
        seq_in: torch.Tensor,  # [N, Q, D_depth]
        force_recurrent_ref: bool = True,
    ) -> torch.Tensor:
        N = seq_in.shape[0]
        dt = self.ln_out.weight.dtype
        x = F.layer_norm(
            seq_in.float(),
            (self.depth_d_model,),
            self.in_ln.weight.float(),
            self.in_ln.bias.float(),
            LN_EPS,
        ).to(dtype=dt)
        st = RWKV7State.zeros(self.dims, batch_size=N, device=seq_in.device, dtype=dt)
        v_first: Optional[torch.Tensor] = None
        for l, blk in enumerate(self.blocks):
            x, _, _, _, v_first = blk(
                x,
                st.att_shift[l],
                st.ffn_shift[l],
                st.wkv_state[l],
                v_first,
                force_recurrent_ref=force_recurrent_ref,
            )
        x = F.layer_norm(
            x.float(),
            (self.depth_d_model,),
            self.ln_out.weight.float(),
            self.ln_out.bias.float(),
            LN_EPS,
        ).to(dtype=dt)
        return x  # [N, Q, D_depth]

    def forward_train(
        self,
        h_talker_active: torch.Tensor,  # [N, D_talker]
        target_codes: torch.Tensor,  # [N, Q] (-1 ignored per codebook)
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Parallel teacher-forced forward pass across `q=0..Q-1` using 4L RWKV-7 Depth."""
        N, Q = target_codes.shape
        dt = self.ln_out.weight.dtype
        h0 = self.in_proj(h_talker_active.to(dtype=dt))  # [N, D_depth]

        steps = [h0]
        for q in range(Q - 1):
            prev_c = target_codes[:, q].clamp(min=0, max=self.codebook_size - 1)
            emb_q = F.embedding(prev_c, self.code_emb[q])
            steps.append(h0 + emb_q)
        seq_in = torch.stack(steps, dim=1)  # [N, Q, D_depth]
        h_out = self._run_depth_sequence(seq_in, force_recurrent_ref=True)

        logits_list = [self.heads[q](h_out[:, q, :]) for q in range(Q)]
        return logits_list, h_out

    @torch.no_grad()
    def sample_frame(
        self,
        h_talker_frame: torch.Tensor,  # [B, D_talker]
        temperature: float = 0.8,
        top_k: int = 250,
    ) -> torch.Tensor:
        """Autoregressively samples all `Q` RVQ codes for one 80 ms frame using O(1) RWKV-7 Depth state."""
        B = h_talker_frame.shape[0]
        dt = self.ln_out.weight.dtype
        h0 = self.in_proj(h_talker_frame.to(dtype=dt))  # [B, D_depth]
        st = RWKV7State.zeros(self.dims, batch_size=B, device=h_talker_frame.device, dtype=dt)

        codes_out: List[torch.Tensor] = []
        cur_in = h0
        for q in range(self.num_codebooks):
            x = F.layer_norm(
                cur_in.unsqueeze(1).float(),
                (self.depth_d_model,),
                self.in_ln.weight.float(),
                self.in_ln.bias.float(),
                LN_EPS,
            ).to(dtype=dt)
            v_first: Optional[torch.Tensor] = None
            n_att, n_ffn, n_wkv = [], [], []
            for l, blk in enumerate(self.blocks):
                x, a, f, w, v_first = blk(
                    x,
                    st.att_shift[l],
                    st.ffn_shift[l],
                    st.wkv_state[l],
                    v_first,
                    force_recurrent_ref=True,
                )
                n_att.append(a)
                n_ffn.append(f)
                n_wkv.append(w)
            st = RWKV7State(
                att_shift=torch.stack(n_att, dim=0),
                ffn_shift=torch.stack(n_ffn, dim=0),
                wkv_state=torch.stack(n_wkv, dim=0),
            )
            h_q = F.layer_norm(
                x[:, 0, :].float(),
                (self.depth_d_model,),
                self.ln_out.weight.float(),
                self.ln_out.bias.float(),
                LN_EPS,
            ).to(dtype=dt)
            lg = torch.nan_to_num(self.heads[q](h_q).float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            if temperature <= 1e-3:
                c_q = torch.argmax(lg, dim=-1)
            else:
                lg = lg - lg.max(dim=-1, keepdim=True).values
                if 0 < top_k < lg.shape[-1]:
                    topv, topi = torch.topk(lg, top_k, dim=-1)
                    probs = F.softmax(topv / float(temperature), dim=-1)
                    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=1e-8)
                    idx = torch.multinomial(probs, 1).squeeze(-1)
                    c_q = topi.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
                else:
                    probs = F.softmax(lg / float(temperature), dim=-1)
                    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=1e-8)
                    c_q = torch.multinomial(probs, 1).squeeze(-1)
            codes_out.append(c_q)
            if q + 1 < self.num_codebooks:
                cur_in = h0 + F.embedding(c_q, self.code_emb[q])
        return torch.stack(codes_out, dim=-1)  # [B, Q]


class DualDelayRWKV7Talker(nn.Module):
    """Full-Param RWKV-7 Talker (~0.4B) + 4L RWKV-7 Depth Head (~0.1B) = 100% Pure-RWKV Speech Synthesizer."""

    def __init__(
        self,
        backbone: RWKV7Backbone,
        cfg: Optional[DualDelayTalkerConfig] = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg or DualDelayTalkerConfig()
        D_t = backbone.dims.d_model
        Q = self.cfg.num_codebooks
        K = self.cfg.codebook_size
        dt = backbone.emb.weight.dtype

        with torch.no_grad():
            ef = backbone.emb.weight.float()
            emb_rms = (ef - ef.mean(dim=-1, keepdim=True)).pow(2).mean().sqrt().clamp(min=1e-4).item()

        # Zero-init ControlNet-style projection from Stage-2 Thinker `post-ln_out` hidden state
        self.proj = nn.Linear(self.cfg.thinker_d_model, D_t, bias=True, dtype=dt)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

        self.acoustic_emb = nn.Parameter(
            (torch.randn(Q, K, D_t) * (emb_rms / math.sqrt(float(Q)))).to(dtype=dt)
        )
        self.depth = RWKV7DepthHead(
            talker_d_model=D_t,
            depth_d_model=self.cfg.depth_d_model,
            depth_n_layers=self.cfg.depth_n_layers,
            depth_d_ffn=self.cfg.depth_d_ffn,
            depth_head_size=self.cfg.depth_head_size,
            num_codebooks=Q,
            codebook_size=K,
            dtype=dt,
        )

    def _sum_acoustic_emb(self, prev_codes: torch.Tensor) -> torch.Tensor:
        B, T, Q = prev_codes.shape
        safe = prev_codes.clamp(min=0, max=self.cfg.codebook_size - 1)
        acc = torch.zeros(B, T, self.backbone.dims.d_model, device=prev_codes.device, dtype=torch.float32)
        for q in range(Q):
            acc = acc + F.embedding(safe[:, :, q], self.acoustic_emb[q].float())
        return acc

    @torch.no_grad()
    def prefill_speaker_prompt(
        self,
        ref_codes: torch.Tensor,  # [1, T_ref, Q] (e.g. 3 seconds = 37 frames of March 7th studio RVQ codes)
        silent_token_id: int = 65530,
    ) -> Tuple[RWKV7State, torch.Tensor]:
        """Locks zero-shot target timbre (March 7th) directly into initial RWKV-7 Talker state!"""
        B, T_ref, Q = ref_codes.shape
        dev = ref_codes.device
        dt = self.backbone.emb.weight.dtype
        tok = torch.full((B, T_ref), silent_token_id, dtype=torch.long, device=dev)
        u = self.cfg.text_scale * self.backbone.lookup_raw_emb(tok).float() + self.cfg.acoustic_scale * self._sum_acoustic_emb(ref_codes)
        x0 = self.backbone.apply_ln0(u.to(dtype=dt))
        _, speaker_state = self.backbone.forward_from_x0(x0, state=None, force_recurrent_ref=True)
        return speaker_state, ref_codes[:, -1, :].clone()

    def forward(
        self,
        text_tokens: torch.Tensor,  # [B, T]
        raw_target_codes: torch.Tensor,  # [B, T, Q] (-1 on silent frames)
        thinker_hidden: Optional[torch.Tensor] = None,  # [B, T, D_thinker]
        state: Optional[RWKV7State] = None,
        initial_prev_codes: Optional[torch.Tensor] = None,
        carry_raw_codes: Optional[torch.Tensor] = None,
        targets_pre_shifted: bool = False,
        force_recurrent_ref: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float], RWKV7State]:
        """Stage 3A/3B training pass with Dual-Delay shifting (supports cross-window carry) + 15% scheduled sampling."""
        B, T, Q = raw_target_codes.shape
        dt = self.backbone.emb.weight.dtype
        dev = raw_target_codes.device

        if targets_pre_shifted:
            targets = raw_target_codes
        else:
            targets = apply_dual_delay_targets(
                raw_target_codes,
                acoustic_delay_frames=self.cfg.acoustic_delay_frames,
                semantic_lead_frames=self.cfg.semantic_lead_frames,
                carry_raw_codes=carry_raw_codes,
            )
        clean_t = torch.where(targets >= 0, targets, torch.zeros_like(targets))
        init_prev = (
            torch.zeros(B, 1, Q, dtype=torch.long, device=dev)
            if initial_prev_codes is None
            else initial_prev_codes.clamp(min=0, max=self.cfg.codebook_size - 1).unsqueeze(1)
        )
        prev_codes = torch.cat([init_prev, clean_t[:, :-1, :]], dim=1)

        if self.training and self.cfg.scheduled_sampling_prob > 0.0 and Q > 1:
            perturb = (torch.rand(B, T, Q - 1, device=dev) < self.cfg.scheduled_sampling_prob)
            rand_c = torch.randint(0, self.cfg.codebook_size, (B, T, Q - 1), device=dev)
            prev_codes = prev_codes.clone()
            prev_codes[:, :, 1:] = torch.where(perturb, rand_c, prev_codes[:, :, 1:])

        u = (
            self.cfg.text_scale * self.backbone.lookup_raw_emb(text_tokens).float()
            + self.cfg.acoustic_scale * self._sum_acoustic_emb(prev_codes)
        )
        if thinker_hidden is not None:
            u = u + self.proj(thinker_hidden.to(dtype=dt)).float()
        x0 = self.backbone.apply_ln0(u.to(dtype=dt))
        h_talker, next_state = self.backbone.forward_from_x0(x0, state=state, force_recurrent_ref=force_recurrent_ref)

        active = (targets >= 0).any(dim=-1)  # [B, T]
        if not bool(active.any()):
            zero = h_talker.sum() * 0.0
            return zero, {"rvq_loss": 0.0, "q0_acc": 0.0}, next_state

        h_act = h_talker[active]  # [N_act, D_t]
        t_act = targets[active]   # [N_act, Q]
        logits_list, _ = self.depth.forward_train(h_act, t_act)

        total_loss = torch.zeros((), device=dev, dtype=torch.float32)
        w_sum = 0.0
        q0_acc = 0.0
        for q in range(Q):
            wq = 2.0 if q == 0 else (1.2 if q <= 3 else 0.85)
            valid_q = t_act[:, q] >= 0
            if not bool(valid_q.any()):
                continue
            lq = F.cross_entropy(logits_list[q][valid_q].float(), t_act[valid_q, q])
            total_loss = total_loss + wq * lq
            w_sum += wq
            if q == 0:
                q0_acc = float((logits_list[0][valid_q].argmax(dim=-1) == t_act[valid_q, 0]).float().mean().item())
        total_loss = total_loss / max(1e-6, w_sum)
        return total_loss, {"rvq_loss": float(total_loss.item()), "q0_acc": q0_acc}, next_state

    @torch.no_grad()
    def step_80ms(
        self,
        text_token: int,
        prev_codes: torch.Tensor,  # [1, Q]
        state: RWKV7State,
        thinker_hidden: Optional[torch.Tensor] = None,  # [1, 1, D_thinker]
        temperature: float = 0.8,
        top_k: int = 250,
    ) -> Tuple[torch.Tensor, RWKV7State]:
        """Single 80 ms real-time synthesis step returning `[1, Q]` RVQ codes + updated `RWKV7State`."""
        dev = prev_codes.device
        dt = self.backbone.emb.weight.dtype
        tok = torch.tensor([[text_token]], dtype=torch.long, device=dev)
        u = (
            self.cfg.text_scale * self.backbone.lookup_raw_emb(tok).float()
            + self.cfg.acoustic_scale * self._sum_acoustic_emb(prev_codes.unsqueeze(1))
        )
        if thinker_hidden is not None:
            u = u + self.proj(thinker_hidden.to(dtype=dt)).float()
        x0 = self.backbone.apply_ln0(u.to(dtype=dt))
        h_talker, next_state = self.backbone.forward_from_x0(x0, state=state, force_recurrent_ref=True)
        codes = self.depth.sample_frame(h_talker[:, 0, :], temperature=temperature, top_k=top_k)
        return codes, next_state
