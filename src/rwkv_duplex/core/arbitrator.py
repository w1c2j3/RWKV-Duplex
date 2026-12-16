"""Turn-taking arbitrator distinguishing Barge-in, Backchannel, and Noise.

Supports:
- Phase 1: Acoustic debounce + lexicon/semantic arbitration (fast <200ms decision).
- Phase 2: Native RWKV-7 control token logits arbitration (<|incomplete|>, <|ignore|>, <|response|>).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

import numpy as np

from rwkv_duplex.config import TurnTakingConfig
from rwkv_duplex.protocol.timeslice import ControlToken


class ArbitrationVerdict(str, Enum):
    CONTINUE_WAIT = "CONTINUE_WAIT"  # Not enough evidence yet
    BACKCHANNEL = "BACKCHANNEL"      # Short acknowledgement ("嗯", "对", "ok") -> ignore & keep speaking
    BARGE_IN = "BARGE_IN"            # True interruption -> cancel TTS & rollback RWKV state
    NOISE = "NOISE"                  # False VAD trigger / echo residual -> ignore


@dataclass(frozen=True)
class ArbitrationResult:
    verdict: ArbitrationVerdict
    reason: str
    confidence: float = 1.0


_BACKCHANNEL_SET = {
    "嗯", "嗯嗯", "嗯哼", "哦", "哦哦", "喔", "啊", "对", "对对", "对的",
    "是", "是的", "好", "好的", "行", "明白", "了解", "知道了", "没错",
    "可以", "原来如此", "这样啊", "有道理",
    "uh", "uh-huh", "uh huh", "mm", "mhm", "hmm", "yeah", "yep", "yes",
    "ok", "okay", "right", "sure", "got it", "i see",
}

_BARGE_IN_KEYWORDS = (
    "等等", "等一下", "停", "停一下", "别说了", "先别", "不对", "不是",
    "换个", "不用", "打住", "暂停", "我问", "我想", "你等等", "其实",
    "wait", "stop", "hold on", "no", "actually", "pause", "excuse me",
)

_PUNCT_RE = re.compile(r"[\s，。！？、,.!?;；:~～]+")
_SPLIT_RE = re.compile(r"[\s，。！？、,.!?;；:~～]+")


def _normalize_text(text: str) -> str:
    return _PUNCT_RE.sub("", text.strip().lower())


def _is_backchannel(text: str) -> bool:
    norm = _normalize_text(text)
    if not norm:
        return False
    if norm in _BACKCHANNEL_SET:
        return True
    parts = [p for p in _SPLIT_RE.split(text.strip().lower()) if p]
    return bool(parts) and len(norm) <= 6 and all(p in _BACKCHANNEL_SET for p in parts)


class Phase1Arbitrator:
    """Fast two-stage Phase 1 arbitrator for overlapping speech during assistant playback."""

    def __init__(self, config: TurnTakingConfig) -> None:
        self._cfg = config

    def evaluate_overlap(
        self,
        speech_duration_ms: float,
        trailing_silence_ms: float,
        partial_asr_text: str,
    ) -> ArbitrationResult:
        """Decide whether overlapping user audio is Barge-in, Backchannel, or Noise."""
        norm = _normalize_text(partial_asr_text)

        # 1. Explicit interruption keywords trigger immediate barge-in
        if norm and any(kw in norm for kw in _BARGE_IN_KEYWORDS):
            return ArbitrationResult(
                verdict=ArbitrationVerdict.BARGE_IN,
                reason=f"explicit_barge_in_keyword:{norm}",
                confidence=0.98,
            )

        # 2. If user stopped speaking shortly after a brief utterance, classify it
        if trailing_silence_ms >= 140.0:
            if not norm and speech_duration_ms < self._cfg.barge_in_min_speech_ms:
                return ArbitrationResult(
                    verdict=ArbitrationVerdict.NOISE,
                    reason=f"brief_non_speech:{speech_duration_ms:.0f}ms",
                    confidence=0.9,
                )
            if _is_backchannel(partial_asr_text):
                return ArbitrationResult(
                    verdict=ArbitrationVerdict.BACKCHANNEL,
                    reason=f"backchannel_lexicon:{norm}",
                    confidence=0.95,
                )
            if len(norm) >= 3 or speech_duration_ms >= self._cfg.barge_in_confirm_ms:
                return ArbitrationResult(
                    verdict=ArbitrationVerdict.BARGE_IN,
                    reason=f"substantive_utterance:{norm or 'audio'}",
                    confidence=0.9,
                )
            if not norm:
                return ArbitrationResult(
                    verdict=ArbitrationVerdict.NOISE,
                    reason="empty_asr_after_short_vad",
                    confidence=0.8,
                )

        # 3. Still speaking continuously beyond confirm threshold -> barge-in
        if speech_duration_ms >= self._cfg.barge_in_confirm_ms:
            if _is_backchannel(partial_asr_text) and speech_duration_ms < self._cfg.barge_in_confirm_ms + 200:
                return ArbitrationResult(
                    verdict=ArbitrationVerdict.CONTINUE_WAIT,
                    reason=f"possible_long_backchannel:{norm}",
                    confidence=0.6,
                )
            return ArbitrationResult(
                verdict=ArbitrationVerdict.BARGE_IN,
                reason=f"sustained_overlap:{speech_duration_ms:.0f}ms:{norm}",
                confidence=0.92,
            )

        # 4. Multi-word partial transcript already clearly substantive
        if len(norm) >= 4 and not _is_backchannel(partial_asr_text):
            return ArbitrationResult(
                verdict=ArbitrationVerdict.BARGE_IN,
                reason=f"multi_char_overlap:{norm}",
                confidence=0.93,
            )

        return ArbitrationResult(
            verdict=ArbitrationVerdict.CONTINUE_WAIT,
            reason=f"collecting:{speech_duration_ms:.0f}ms",
            confidence=0.5,
        )


class Phase2ControlTokenArbitrator:
    """Native L2 arbitrator driven directly by RWKV-7 control-token logits."""

    def __init__(
        self,
        incomplete_id: int,
        ignore_id: int,
        response_id: int,
        response_threshold: float = 0.55,
    ) -> None:
        self._ids = [incomplete_id, ignore_id, response_id]
        self._response_threshold = response_threshold

    @property
    def control_token_ids(self) -> list[int]:
        return list(self._ids)

    def evaluate_logits(self, token_logits: np.ndarray) -> tuple[ControlToken, float]:
        shifted = token_logits.astype(np.float64) - np.max(token_logits)
        probs = np.exp(shifted)
        probs /= np.sum(probs)
        p_inc, p_ign, p_res = float(probs[0]), float(probs[1]), float(probs[2])
        if p_res >= self._response_threshold and p_res >= max(p_inc, p_ign):
            return ControlToken.RESPONSE, p_res
        if p_ign >= p_inc:
            return ControlToken.IGNORE, p_ign
        return ControlToken.INCOMPLETE, p_inc
