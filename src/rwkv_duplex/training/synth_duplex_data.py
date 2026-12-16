"""Phase 2 full-duplex interleaved training sample generator.

Uses the exact same `Phase2TimeSliceFormatter` as the online inference engine to
guarantee 100% train/inference format consistency across all 4 interaction types:
normal turn-taking, barge-in interruption, backchannel overlap, and noise ignore.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from rwkv_duplex.protocol.timeslice import (
    ControlToken,
    Phase2TimeSliceFormatter,
    SENSEVOICE_TIMESLICE,
    TimeSliceSpec,
)


@dataclass(frozen=True)
class DuplexTrainingSample:
    scenario: Literal["normal", "barge_in", "backchannel", "noise"]
    sequence_text: str
    timeslice_ms: int
    tokens_per_slice: int
    idle_slice_indices: list[int]


def build_duplex_training_sample(
    scenario: Literal["normal", "barge_in", "backchannel", "noise"],
    user_slices: int,
    assistant_reply: str,
    *,
    spec: TimeSliceSpec = SENSEVOICE_TIMESLICE,
    cut_char_index: int | None = None,
    followup_reply: str = "",
) -> DuplexTrainingSample:
    fmt = Phase2TimeSliceFormatter(spec)
    parts: list[str] = []
    idle_indices: list[int] = []

    if scenario == "normal":
        for _ in range(max(1, user_slices - 1)):
            parts.append(fmt.format_listen_slice())
        parts.append(fmt.format_response_trigger(assistant_reply, interrupted=False))

    elif scenario == "backchannel":
        cut = cut_char_index if cut_char_index is not None else max(1, len(assistant_reply) // 2)
        first_half = assistant_reply[:cut]
        second_half = assistant_reply[cut:]
        parts.append(fmt.format_listen_slice())
        parts.append(
            f"{ControlToken.AUDIO_START.value}<AUDIO_TOKENS>{ControlToken.AUDIO_END.value}"
            f"{ControlToken.RESPONSE.value}{first_half}"
        )
        idle_indices.append(len(parts))
        parts.append(fmt.format_ignore_slice())
        parts.append(f"{second_half}{ControlToken.EOT.value}")

    elif scenario == "barge_in":
        cut = cut_char_index if cut_char_index is not None else max(1, len(assistant_reply) // 3)
        heard_prefix = assistant_reply[:cut]
        parts.append(fmt.format_listen_slice())
        parts.append(fmt.format_response_trigger(heard_prefix, interrupted=True))
        parts.append(fmt.format_listen_slice())
        parts.append(
            fmt.format_response_trigger(
                followup_reply or "好的，马上按你说的调整。", interrupted=False
            )
        )

    elif scenario == "noise":
        for i in range(max(1, user_slices)):
            idle_indices.append(i)
            parts.append(fmt.format_ignore_slice())

    return DuplexTrainingSample(
        scenario=scenario,
        sequence_text="".join(parts),
        timeslice_ms=spec.timeslice_ms,
        tokens_per_slice=spec.audio_tokens_per_slice,
        idle_slice_indices=idle_indices,
    )
