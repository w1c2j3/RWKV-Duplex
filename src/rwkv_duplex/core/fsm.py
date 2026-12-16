"""Full-Duplex Turn-Taking Finite State Machine."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable


class DuplexState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    SPEAKING = "SPEAKING"
    ARBITRATING = "ARBITRATING"
    ROLLING_BACK = "ROLLING_BACK"


@dataclass(frozen=True)
class TransitionRecord:
    prev_state: DuplexState
    new_state: DuplexState
    reason: str
    ts_ms: float


class TurnTakingFSM:
    """Explicit Turn-Taking FSM for full-duplex speech orchestration."""

    def __init__(
        self,
        on_transition: Callable[[TransitionRecord], None] | None = None,
    ) -> None:
        self._state = DuplexState.IDLE
        self._on_transition = on_transition
        self._history: list[TransitionRecord] = []

    @property
    def state(self) -> DuplexState:
        return self._state

    @property
    def history(self) -> list[TransitionRecord]:
        return self._history

    def transition(self, new_state: DuplexState, reason: str) -> TransitionRecord | None:
        if new_state == self._state:
            return None
        rec = TransitionRecord(
            prev_state=self._state,
            new_state=new_state,
            reason=reason,
            ts_ms=time.perf_counter() * 1000.0,
        )
        self._state = new_state
        self._history.append(rec)
        if len(self._history) > 200:
            self._history = self._history[-100:]
        if self._on_transition is not None:
            self._on_transition(rec)
        return rec

    def reset(self) -> None:
        self.transition(DuplexState.IDLE, "session_reset")
