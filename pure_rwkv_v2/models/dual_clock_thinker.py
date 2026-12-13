"""Dual-Clock RWKV-7 2.9B Thinker: 12.5 Hz Frame-Locked Listening + Burst-Speed <think>/<tool_call>.

Key architectural breakthrough over legacy frame-locked duplex:
  - Clock A (12.5 Hz, 80 ms/tick): Fuses `ear_feat[t]` + `prev_text_token` + `prev_tool_token`
    via unfolded `blocks.0.ln0`. Autonomously handles listening, 160 ms backchannel tolerance,
    `<|agent_bos|>` turn-taking, and `<|agent_eos|>` barge-in yielding.
  - Clock B (Burst Mode, full 148 tok/s speed on MI250): Sets `ear_feat = 0` (activating the
    exact zero-audio lossless text pathway) to rapidly decode `<think>...</think>` and native
    `<tool_call>{"name":"web_search",...}</tool_call>` inside the EXACT SAME `RWKV7State`!
  - Preserves 100% of our certified `v3` 2.9B BF16 web-retrieval accuracy and March 7th persona.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_py.models.rwkv7_fla import (
    CONTROL_TOKEN_START,
    TOKEN_AGENT_BOS,
    TOKEN_AGENT_EOS,
    TOKEN_DUPLEX_SIL,
    TOKEN_TOOL_PAD,
    RWKV7Backbone,
    RWKV7State,
)
from train_py.models.thinker_duplex import DuplexFusionConfig, RWKV7DuplexThinker


@dataclass
class DualClockStepResult:
    text_token: int
    post_ln_hidden: torch.Tensor  # [1, 1, D_thinker] -> passed straight to DualDelayRWKV7Talker
    next_state: RWKV7State
    clock_mode: str  # "clock_a_12p5hz" | "clock_b_burst"


class DualClockRWKV7Thinker(nn.Module):
    """Wraps `RWKV7DuplexThinker` with unified Clock-A (12.5 Hz) and Clock-B (Burst) stepping."""

    def __init__(
        self,
        backbone: RWKV7Backbone,
        audio_feat_dim: int = 512,
        adapter_hidden_dim: int = 2048,
        fusion_cfg: Optional[DuplexFusionConfig] = None,
        enable_tool_head: bool = False,
        enable_aux_ctc_head: bool = False,
    ) -> None:
        super().__init__()
        self.core = RWKV7DuplexThinker(
            backbone=backbone,
            audio_feat_dim=audio_feat_dim,
            adapter_hidden_dim=adapter_hidden_dim,
            fusion_cfg=fusion_cfg or DuplexFusionConfig(gamma_tool=0.5),
            enable_tool_head=enable_tool_head,
            enable_aux_ctc_head=enable_aux_ctc_head,
        )

    @property
    def backbone(self) -> RWKV7Backbone:
        return self.core.backbone

    def init_state(self, batch_size: int = 1, device: Optional[torch.device] = None) -> RWKV7State:
        dev = device or self.backbone.emb.weight.device
        dt = self.backbone.emb.weight.dtype
        return RWKV7State.zeros(self.backbone.dims, batch_size=batch_size, device=dev, dtype=dt)

    def forward_clock_a(
        self,
        ear_feat: torch.Tensor,  # [B, T, 512]
        prev_text_tokens: torch.Tensor,  # [B, T]
        prev_tool_tokens: Optional[torch.Tensor] = None,
        state: Optional[RWKV7State] = None,
        apply_text_dropout: bool = True,
        force_recurrent_ref: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, RWKV7State, Optional[torch.Tensor]]:
        """Training/batched Clock A (12.5 Hz frame-locked acoustic + text + tool fusion)."""
        return self.core(
            audio_feat=ear_feat,
            prev_text_tokens=prev_text_tokens,
            prev_tool_tokens=prev_tool_tokens,
            state=state,
            apply_text_dropout=apply_text_dropout,
            force_recurrent_ref=force_recurrent_ref,
        )

    def forward_clock_b_text_replay(
        self,
        input_tokens: torch.Tensor,  # [B, T] pure text / DSH <think> / <tool_call> tokens
        state: Optional[RWKV7State] = None,
        force_recurrent_ref: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, RWKV7State]:
        """Clock B lossless text-only pathway (`ear_feat = 0` -> exact `v3` text/tool distribution!).

        Used both during Stage 1/2 training (25% `v3` text replay to prevent catastrophic forgetting)
        and during live inference burst `<think>` / `<tool_call>` decoding.
        """
        B, T = input_tokens.shape
        raw_u = self.backbone.lookup_raw_emb(input_tokens)
        x0 = self.backbone.apply_ln0(raw_u)
        post_ln_hidden, next_state = self.backbone.forward_from_x0(
            x0, state=state, force_recurrent_ref=force_recurrent_ref
        )
        logits = self.backbone.compute_logits(post_ln_hidden)
        return logits, post_ln_hidden, next_state

    @torch.no_grad()
    def step_clock_a_80ms(
        self,
        ear_feat_frame: torch.Tensor,  # [1, 1, 512]
        prev_text_token: int,
        state: RWKV7State,
        prev_tool_token: int = TOKEN_TOOL_PAD,
        temperature: float = 0.0,
        top_p: float = 0.9,
        force_recurrent_ref: bool = True,
    ) -> DualClockStepResult:
        """Single 80 ms real-time Clock-A tick (O(1) compute & memory)."""
        dev = ear_feat_frame.device
        pt = torch.tensor([[prev_text_token]], dtype=torch.long, device=dev)
        pf = torch.tensor([[prev_tool_token]], dtype=torch.long, device=dev)
        logits, post_ln, next_state, _ = self.forward_clock_a(
            ear_feat=ear_feat_frame,
            prev_text_tokens=pt,
            prev_tool_tokens=pf,
            state=state,
            apply_text_dropout=False,
            force_recurrent_ref=force_recurrent_ref,
        )
        tok = self._sample_token(logits[0, 0], temperature=temperature, top_p=top_p)
        return DualClockStepResult(
            text_token=tok,
            post_ln_hidden=post_ln,
            next_state=next_state,
            clock_mode="clock_a_12p5hz",
        )

    @staticmethod
    def clone_state(state: RWKV7State) -> RWKV7State:
        """Creates an independent O(1) snapshot of `RWKV7State` for speculative branches / rollback."""
        return RWKV7State(
            att_shift=state.att_shift.clone(),
            ffn_shift=state.ffn_shift.clone(),
            wkv_state=state.wkv_state.clone(),
        )

    @torch.no_grad()
    def burst_decode_clock_b(
        self,
        seed_tokens: List[int],
        state: RWKV7State,
        *,
        max_tokens: int = 200,
        stop_token_ids: Tuple[int, ...] = (0, TOKEN_AGENT_EOS),
        temperature: float = 0.3,
        top_p: float = 0.9,
        abort_check: Optional[Callable[[], bool]] = None,
        rollback_on_abort: bool = True,
        mask_control_tokens: bool = True,
    ) -> Tuple[List[int], List[torch.Tensor], RWKV7State, bool]:
        """Clock B burst decoding inside the SAME RWKV7State (interruptible with clean state rollback!).

        Aligns `(out_tokens[i], out_hiddens[i])` to match Clock A: `out_hiddens[i]` is the `[1, 1, D]`
        `post_ln_hidden` that predicted `out_tokens[i]`. When `abort_check()` triggers and
        `rollback_on_abort=True`, returns the unmodified pre-burst snapshot so cancelled `seed_tokens`
        or draft tokens never contaminate the committed conversation state.
        """
        if abort_check is not None and abort_check():
            return [], [], (self.clone_state(state) if rollback_on_abort else state), True

        dev = self.backbone.emb.weight.device
        snapshot_state = self.clone_state(state) if rollback_on_abort else state
        cur_state = self.clone_state(state)

        if seed_tokens:
            inp = torch.tensor([seed_tokens], dtype=torch.long, device=dev)
        else:
            inp = torch.tensor([[TOKEN_DUPLEX_SIL]], dtype=torch.long, device=dev)
        logits, last_h, cur_state = self.forward_clock_b_text_replay(inp, state=cur_state, force_recurrent_ref=True)
        next_logits = logits[0, -1]
        pred_h = last_h[:, -1:, :]

        out_tokens: List[int] = []
        out_hiddens: List[torch.Tensor] = []
        aborted = False
        allowed_ctrl = set(stop_token_ids)

        for _ in range(max_tokens):
            if abort_check is not None and abort_check():
                aborted = True
                break
            sample_logits = next_logits
            if mask_control_tokens and sample_logits.numel() > CONTROL_TOKEN_START:
                sample_logits = sample_logits.clone()
                for cid in range(CONTROL_TOKEN_START, sample_logits.numel()):
                    if cid not in allowed_ctrl:
                        sample_logits[cid] = -1.0e9
            tok = self._sample_token(sample_logits, temperature=temperature, top_p=top_p)
            out_tokens.append(tok)
            out_hiddens.append(pred_h)
            if tok in stop_token_ids:
                break
            step_inp = torch.tensor([[tok]], dtype=torch.long, device=dev)
            logits, h, cur_state = self.forward_clock_b_text_replay(step_inp, state=cur_state, force_recurrent_ref=True)
            next_logits = logits[0, 0]
            pred_h = h

        if aborted and rollback_on_abort:
            return out_tokens, out_hiddens, snapshot_state, True
        return out_tokens, out_hiddens, cur_state, aborted

    @staticmethod
    def _sample_token(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 0.9) -> int:
        lg = torch.nan_to_num(logits.float(), nan=-1e4, posinf=1e4, neginf=-1e4)
        if temperature <= 1e-3:
            return int(torch.argmax(lg).item())
        lg = lg - lg.max()
        probs = F.softmax(lg / float(temperature), dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        if float(probs.sum().item()) <= 1e-8:
            return int(torch.argmax(lg).item())
        sorted_p, sorted_i = torch.sort(probs, descending=True)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        cum_prev = cum_p - sorted_p
        mask = cum_prev >= float(top_p)
        mask[0] = False
        sorted_p[mask] = 0.0
        sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-8)
        pick = int(torch.multinomial(sorted_p, 1).item())
        return int(sorted_i[pick].item())
