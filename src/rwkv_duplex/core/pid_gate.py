"""PID (Placeholder Idling Decay) Silence State Freeze Gate with Pre-Roll buffer.

Protects RWKV-7 recurrent memory S_t from being washed out by repeated silence
placeholder steps (Architecture Section 3.2). During pure silence, `should_step_rwkv`
is strictly False so S_t = S_{t-1} with zero decay steps executed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from rwkv_duplex.config import PIDGateConfig


@dataclass(frozen=True)
class PIDGateDecision:
    frozen: bool
    just_unfroze: bool
    should_step_rwkv: bool
    silence_ms: float
    skipped_silence_frames: int
    pre_roll_pcm: np.ndarray | None = None


class PIDSilenceGate:
    """Hard silence gate that freezes RWKV-7 state during silence while keeping pre-roll audio."""

    def __init__(
        self,
        config: PIDGateConfig,
        frame_ms: float = 20.0,
    ) -> None:
        self._config = config
        self._frame_ms = float(frame_ms)
        self._enabled = config.enabled
        self._pre_roll_frames = max(1, int(round(config.pre_roll_ms / self._frame_ms)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=self._pre_roll_frames)
        self._silence_ms = 0.0
        self._frozen = True
        self._skipped_frames = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = bool(value)
        if not self._enabled:
            self._frozen = False

    @property
    def frozen(self) -> bool:
        return self._frozen and self._enabled

    @property
    def silence_ms(self) -> float:
        return self._silence_ms

    @property
    def skipped_silence_frames(self) -> int:
        return self._skipped_frames

    def reset(self) -> None:
        self._pre_roll.clear()
        self._silence_ms = 0.0
        self._frozen = self._enabled
        self._skipped_frames = 0

    def update(
        self,
        pcm_f32: np.ndarray,
        is_speech: bool,
        *,
        assistant_speaking: bool = False,
    ) -> PIDGateDecision:
        """Process one incoming 20ms frame and decide whether RWKV should advance."""
        if not self._enabled:
            self._silence_ms = 0.0 if is_speech else self._silence_ms + self._frame_ms
            return PIDGateDecision(
                frozen=False,
                just_unfroze=False,
                should_step_rwkv=True,
                silence_ms=self._silence_ms,
                skipped_silence_frames=self._skipped_frames,
                pre_roll_pcm=None,
            )

        if is_speech:
            self._silence_ms = 0.0
            if self._frozen:
                self._frozen = False
                pre_roll = (
                    np.concatenate(list(self._pre_roll))
                    if self._pre_roll
                    else np.empty((0,), dtype=np.float32)
                )
                self._pre_roll.clear()
                return PIDGateDecision(
                    frozen=False,
                    just_unfroze=True,
                    should_step_rwkv=True,
                    silence_ms=0.0,
                    skipped_silence_frames=self._skipped_frames,
                    pre_roll_pcm=pre_roll,
                )
            return PIDGateDecision(
                frozen=False,
                just_unfroze=False,
                should_step_rwkv=True,
                silence_ms=0.0,
                skipped_silence_frames=self._skipped_frames,
                pre_roll_pcm=None,
            )

        # Silence frame
        self._silence_ms += self._frame_ms
        self._pre_roll.append(pcm_f32.copy())

        if not assistant_speaking and self._silence_ms >= self._config.silence_freeze_ms:
            self._frozen = True

        if self._frozen and not assistant_speaking:
            self._skipped_frames += 1
            return PIDGateDecision(
                frozen=True,
                just_unfroze=False,
                should_step_rwkv=False,
                silence_ms=self._silence_ms,
                skipped_silence_frames=self._skipped_frames,
                pre_roll_pcm=None,
            )

        return PIDGateDecision(
            frozen=False,
            just_unfroze=False,
            should_step_rwkv=True,
            silence_ms=self._silence_ms,
            skipped_silence_frames=self._skipped_frames,
            pre_roll_pcm=None,
        )
