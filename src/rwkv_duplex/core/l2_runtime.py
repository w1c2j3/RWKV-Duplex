"""Phase 2 L2 Native Full-Duplex Time-Slice Engine for rwkv_lightning_cuda.

Executes the exact 360ms interleaved audio/control/text loop trained in Stage 2.1-2.3:
    <|a_start|> [a0, a1, a2] <|a_end|> -> read logits(65532, 65533, 65534)
    -> step control token -> optionally emit assistant reply tokens until EOT / INTERRUPTED / slice budget.

Matches `train_l2.py` pre-ln0 embedding injection bit-for-bit using
`RWKVBackend.lookup_raw_embeds_f16` + `RWKVBackend.forward_embeds_f16(..., apply_ln0=True)`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from rwkv_duplex.config import SamplingConfig
from rwkv_duplex.core.arbitrator import Phase2ControlTokenArbitrator
from rwkv_duplex.core.rwkv_backend import RWKVBackend
from rwkv_duplex.perception.audio_encoder import ContinuousAudioFrontend
from rwkv_duplex.protocol.timeslice import ControlToken, ControlTokenId


@dataclass(frozen=True)
class L2SliceDecision:
    slice_index: int
    control_token: ControlToken
    control_id: int
    control_probs: dict[str, float]
    emitted_text: str
    emitted_token_ids: list[int]
    turn_ended: bool
    interrupted: bool
    frontend_ms: float
    rwkv_step_ms: float


class L2TimeSliceEngine:
    """Native L2 single-backbone full-duplex engine over `RWKVBackend`."""

    def __init__(
        self,
        backend: RWKVBackend,
        frontend: ContinuousAudioFrontend,
        *,
        sampling: SamplingConfig | None = None,
        response_threshold: float = 0.45,
        max_tokens_per_slice: int = 8,
        interrupt_prob_threshold: float = 0.35,
    ) -> None:
        self._backend = backend
        self._frontend = frontend
        self._sampling = sampling or SamplingConfig(
            temperature=0.6,
            top_k=20,
            top_p=0.5,
            alpha_presence=0.2,
            alpha_frequency=0.1,
            stop_tokens=[int(ControlTokenId.EOT)],
        )
        self._max_tokens_per_slice = max_tokens_per_slice
        self._interrupt_prob_threshold = float(interrupt_prob_threshold)
        self._arbitrator = Phase2ControlTokenArbitrator(
            incomplete_id=int(ControlTokenId.INCOMPLETE),
            ignore_id=int(ControlTokenId.IGNORE),
            response_id=int(ControlTokenId.RESPONSE),
            response_threshold=response_threshold,
        )

        # Pre-cache raw (pre-ln0) boundary embeddings for <|a_start|> and <|a_end|>
        bounds = self._backend.lookup_raw_embeds_f16(
            [int(ControlTokenId.AUDIO_START), int(ControlTokenId.AUDIO_END)]
        )
        self._a_start_emb = bounds[0:1].copy()  # [1, C] FP16
        self._a_end_emb = bounds[1:2].copy()    # [1, C] FP16

        self._slice_index = 0
        self._assistant_speaking = False
        self._pending_utf8_ids: list[int] = []

    @property
    def assistant_speaking(self) -> bool:
        return self._assistant_speaking

    def reset(self, state: Any) -> None:
        self._frontend.reset()
        self._backend.reset_state(state)
        self._slice_index = 0
        self._assistant_speaking = False
        self._pending_utf8_ids.clear()

    def step_timeslice(
        self,
        state: Any,
        pcm_16k_f32: np.ndarray,
        *,
        force_control_id: int | None = None,
        allow_new_response: bool = True,
    ) -> L2SliceDecision:
        """Process one 360ms 16kHz audio slice synchronously on GPU state."""
        t_fe0 = time.perf_counter()
        audio_embeds = self._frontend.encode_timeslice_f16(pcm_16k_f32)  # [3, C] FP16
        fe_ms = (time.perf_counter() - t_fe0) * 1000.0

        t_rw0 = time.perf_counter()
        slice_embeds = np.concatenate(
            [self._a_start_emb, audio_embeds, self._a_end_emb], axis=0
        )  # [5, C] FP16
        self._backend.forward_embeds_f16(state, slice_embeds, apply_ln0=True)

        # Evaluate native control-token distribution directly from RWKV-7 logits
        ctrl_ids = self._arbitrator.control_token_ids
        ctrl_logits = self._backend.get_token_logits_f32(state, ctrl_ids)
        shifted = ctrl_logits.astype(np.float64) - np.max(ctrl_logits)
        probs = np.exp(shifted)
        probs /= np.sum(probs)
        prob_map = {
            "incomplete": round(float(probs[0]), 4),
            "ignore": round(float(probs[1]), 4),
            "response": round(float(probs[2]), 4),
        }

        if force_control_id is not None:
            ctrl_id = int(force_control_id)
            if ctrl_id == int(ControlTokenId.RESPONSE):
                ctrl_tok = ControlToken.RESPONSE
            elif ctrl_id == int(ControlTokenId.IGNORE):
                ctrl_tok = ControlToken.IGNORE
            else:
                ctrl_tok = ControlToken.INCOMPLETE
        else:
            ctrl_tok, _conf = self._arbitrator.evaluate_logits(ctrl_logits)
            if (
                not allow_new_response
                and not self._assistant_speaking
                and ctrl_tok == ControlToken.RESPONSE
            ):
                ctrl_tok = ControlToken.IGNORE
            ctrl_id = int(
                {
                    ControlToken.INCOMPLETE: ControlTokenId.INCOMPLETE,
                    ControlToken.IGNORE: ControlTokenId.IGNORE,
                    ControlToken.RESPONSE: ControlTokenId.RESPONSE,
                }[ctrl_tok]
            )

        # Feed chosen control token into RWKV-7 recurrent state
        self._backend.forward_decode(state, ctrl_id)

        emitted_ids: list[int] = []
        emitted_chunks: list[str] = []
        turn_ended = False
        interrupted = False

        should_emit = (ctrl_tok == ControlToken.RESPONSE) or (
            self._assistant_speaking and ctrl_tok == ControlToken.IGNORE
        )
        if ctrl_tok == ControlToken.RESPONSE and not self._assistant_speaking:
            self._assistant_speaking = True
            self._backend.reset_sampler(state)
            self._pending_utf8_ids.clear()
        elif ctrl_tok == ControlToken.INCOMPLETE and self._assistant_speaking:
            # User took the floor mid-turn
            self._assistant_speaking = False
            interrupted = True
            turn_ended = True
            self._pending_utf8_ids.clear()

        stop_ids = {
            int(ControlTokenId.EOT),
            int(ControlTokenId.INTERRUPTED),
            int(ControlTokenId.AUDIO_START),
            int(ControlTokenId.AUDIO_END),
            int(ControlTokenId.INCOMPLETE),
            int(ControlTokenId.IGNORE),
            int(ControlTokenId.RESPONSE),
        }

        if should_emit:
            for _ in range(self._max_tokens_per_slice):
                tok = self._backend.sample(state, self._sampling)
                if tok == int(ControlTokenId.EOT):
                    self._backend.forward_decode(state, tok)
                    self._assistant_speaking = False
                    turn_ended = True
                    self._pending_utf8_ids.clear()
                    break
                if tok == int(ControlTokenId.INTERRUPTED):
                    # Guard against slice-boundary <|interrupted|> prior drift when user is silent:
                    # only abort the turn when user-speech probability actually indicates barge-in.
                    if prob_map["incomplete"] >= self._interrupt_prob_threshold:
                        self._backend.forward_decode(state, tok)
                        self._assistant_speaking = False
                        interrupted = True
                        turn_ended = True
                        self._pending_utf8_ids.clear()
                    break
                if tok in stop_ids:
                    # Model wants to advance directly to the next 360ms audio slice
                    break

                self._backend.forward_decode(state, tok)
                emitted_ids.append(tok)
                self._pending_utf8_ids.append(tok)
                decoded = self._backend.decode(self._pending_utf8_ids)
                if "\ufffd" in decoded and len(self._pending_utf8_ids) < 6:
                    continue
                self._pending_utf8_ids.clear()
                emitted_chunks.append(decoded)

        rw_ms = (time.perf_counter() - t_rw0) * 1000.0
        idx = self._slice_index
        self._slice_index += 1
        return L2SliceDecision(
            slice_index=idx,
            control_token=ctrl_tok,
            control_id=ctrl_id,
            control_probs=prob_map,
            emitted_text="".join(emitted_chunks),
            emitted_token_ids=emitted_ids,
            turn_ended=turn_ended,
            interrupted=interrupted,
            frontend_ms=round(fe_ms, 2),
            rwkv_step_ms=round(rw_ms, 2),
        )

    def step_control_only(
        self,
        state: Any,
        pcm_16k_f32: np.ndarray,
        *,
        assistant_speaking: bool = False,
        allow_new_response: bool = True,
    ) -> L2SliceDecision:
        """Run native L2 360ms control-token arbitration without sampling text tokens.

        Used by Hybrid L2 mode: the dedicated 10.8 MB `_l2_ctrl_state` performs native
        end-to-end turn-taking & barge-in decisions (`<|incomplete|>`, `<|ignore|>`,
        `<|response|>`) while the main 2.9B chat state handles rich multi-turn dialogue
        and `StateRingBuffer` playback-PTS rollback.
        """
        t_fe0 = time.perf_counter()
        audio_embeds = self._frontend.encode_timeslice_f16(pcm_16k_f32)  # [3, C] FP16
        fe_ms = (time.perf_counter() - t_fe0) * 1000.0

        t_rw0 = time.perf_counter()
        slice_embeds = np.concatenate(
            [self._a_start_emb, audio_embeds, self._a_end_emb], axis=0
        )  # [5, C] FP16
        self._backend.forward_embeds_f16(state, slice_embeds, apply_ln0=True)

        ctrl_ids = self._arbitrator.control_token_ids
        ctrl_logits = self._backend.get_token_logits_f32(state, ctrl_ids)
        shifted = ctrl_logits.astype(np.float64) - np.max(ctrl_logits)
        probs = np.exp(shifted)
        probs /= np.sum(probs)
        prob_map = {
            "incomplete": round(float(probs[0]), 4),
            "ignore": round(float(probs[1]), 4),
            "response": round(float(probs[2]), 4),
        }

        ctrl_tok, _conf = self._arbitrator.evaluate_logits(ctrl_logits)
        if (
            not allow_new_response
            and not assistant_speaking
            and ctrl_tok == ControlToken.RESPONSE
        ):
            ctrl_tok = ControlToken.IGNORE
        ctrl_id = int(
            {
                ControlToken.INCOMPLETE: ControlTokenId.INCOMPLETE,
                ControlToken.IGNORE: ControlTokenId.IGNORE,
                ControlToken.RESPONSE: ControlTokenId.RESPONSE,
            }[ctrl_tok]
        )
        self._backend.forward_decode(state, ctrl_id)
        rw_ms = (time.perf_counter() - t_rw0) * 1000.0

        interrupted = bool(assistant_speaking and ctrl_tok == ControlToken.INCOMPLETE)
        idx = self._slice_index
        self._slice_index += 1
        return L2SliceDecision(
            slice_index=idx,
            control_token=ctrl_tok,
            control_id=ctrl_id,
            control_probs=prob_map,
            emitted_text="",
            emitted_token_ids=[],
            turn_ended=False,
            interrupted=interrupted,
            frontend_ms=round(fe_ms, 2),
            rwkv_step_ms=round(rw_ms, 2),
        )
