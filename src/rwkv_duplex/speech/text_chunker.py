"""Low-latency streaming text chunker for TTS dispatch & rollback anchoring.

Uses an aggressive first-chunk policy (4-8 chars at first clause boundary) to
minimize TTFA, then sentence/clause boundaries (12-24 chars) for smooth prosody.
"""

from __future__ import annotations

import re

_STRONG_BREAKS = set("。！？!?；;\n")
_SOFT_BREAKS = set("，,、：:")
_STRIP_MARKDOWN_RE = re.compile(r"[*`#_~]+")
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_ROLE_MARKER_RE = re.compile(r"\n+\s*(?:User|Assistant|System)\s*:?.*$", re.DOTALL)
_PARTIAL_ROLE_SUFFIX_RE = re.compile(
    r"\n+(?:U(?:s(?:e(?:r:?)?)?)?|A(?:s(?:s(?:i(?:s(?:t(?:a(?:n(?:t:?)?)?)?)?)?)?)?)?|S(?:y(?:s(?:t(?:e(?:m:?)?)?)?)?)?)?$"
)


def sanitize_spoken_text(text: str) -> str:
    text = _THINK_TAG_RE.sub("", text)
    text = _STRIP_MARKDOWN_RE.sub("", text)
    return text.replace("\r", "")


def has_speakable_content(text: str) -> bool:
    """Return True if text contains at least one letter, digit, or CJK character."""
    return any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in text)


class StreamingTextChunker:
    """Buffers streaming LLM token deltas and emits TTS-ready spoken clauses."""

    def __init__(
        self,
        first_chunk_min_chars: int = 4,
        first_chunk_max_chars: int = 10,
        next_chunk_min_chars: int = 10,
        next_chunk_max_chars: int = 26,
    ) -> None:
        self._first_min = first_chunk_min_chars
        self._first_max = first_chunk_max_chars
        self._next_min = next_chunk_min_chars
        self._next_max = next_chunk_max_chars
        self._buf = ""
        self._emitted_first = False
        self._in_think_block = False

    def reset(self) -> None:
        self._buf = ""
        self._emitted_first = False
        self._in_think_block = False

    def strip_role_markers(self) -> None:
        """Remove any trailing '\\nUser...' / '\\nAssistant...' role-turn suffix from buffer."""
        self._buf = _ROLE_MARKER_RE.sub("", self._buf)
        self._buf = _PARTIAL_ROLE_SUFFIX_RE.sub("", self._buf)

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta

        # Suppress any accidental <think>...</think> block in G1 models
        while True:
            if not self._in_think_block:
                idx = self._buf.find("<think>")
                if idx != -1:
                    self._buf = self._buf[:idx] + self._buf[idx + len("<think>") :]
                    self._in_think_block = True
                    continue
            else:
                end_idx = self._buf.find("</think>")
                if end_idx != -1:
                    self._buf = self._buf[end_idx + len("</think>") :]
                    self._in_think_block = False
                    continue
                # Still inside think block: suppress output
                return []
            break

        # Strip lone closing </think> or leading '>' left by ThinkType::Fast prefix
        self._buf = self._buf.replace("</think>", "")
        if not self._emitted_first:
            self._buf = self._buf.lstrip("> \n\t")

        # Never split inside a trailing "\nUser:" / "\nAssistant:" prefix
        safe_end = len(self._buf)
        m_partial = _PARTIAL_ROLE_SUFFIX_RE.search(self._buf)
        if m_partial is not None:
            safe_end = m_partial.start()

        chunks: list[str] = []
        while True:
            min_len = self._first_min if not self._emitted_first else self._next_min
            max_len = self._first_max if not self._emitted_first else self._next_max
            split_idx = self._find_split(self._buf[:safe_end], min_len, max_len)
            if split_idx is None:
                break
            piece = sanitize_spoken_text(self._buf[:split_idx]).strip()
            self._buf = self._buf[split_idx:].lstrip()
            safe_end = len(self._buf)
            m_partial = _PARTIAL_ROLE_SUFFIX_RE.search(self._buf)
            if m_partial is not None:
                safe_end = m_partial.start()
            if piece and has_speakable_content(piece):
                chunks.append(piece)
                self._emitted_first = True
        return chunks

    def flush(self) -> str:
        if self._in_think_block:
            self._buf = ""
            self._in_think_block = False
            return ""
        self.strip_role_markers()
        piece = sanitize_spoken_text(self._buf).strip()
        self._buf = ""
        if piece and has_speakable_content(piece):
            self._emitted_first = True
            return piece
        return ""

    @staticmethod
    def _find_split(buf: str, min_len: int, max_len: int) -> int | None:
        if len(buf) < min_len:
            return None
        # Prefer strong punctuation anywhere >= min_len
        for i, ch in enumerate(buf):
            if i + 1 >= min_len and ch in _STRONG_BREAKS:
                return i + 1
        # Soft punctuation once past min_len
        for i, ch in enumerate(buf):
            if i + 1 >= min_len and ch in _SOFT_BREAKS:
                return i + 1
        # Force split at max_len on whitespace or directly for CJK
        if len(buf) >= max_len:
            space_idx = buf.rfind(" ", min_len, max_len)
            if space_idx != -1:
                return space_idx + 1
            return max_len
        return None
