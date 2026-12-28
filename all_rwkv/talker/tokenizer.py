"""Pure-Python RWKV World Trie Tokenizer matching `rwkv_vocab_v20230424.txt` (65,536 vocab) bit-for-bit."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOCAB_CANDIDATES = (
    ROOT / "src/rwkv/rwkv_vocab_v20230424.txt",
    ROOT / "rwkv-lightning-v1.8.20/assets/rwkv_vocab_v20230424.txt",
)


def resolve_rwkv_vocab_path(vocab_path: Optional[str | Path] = None) -> Path:
    if vocab_path:
        p = Path(vocab_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"RWKV World vocab file not found: {p}")
    for cand in DEFAULT_VOCAB_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate rwkv_vocab_v20230424.txt in {DEFAULT_VOCAB_CANDIDATES}")


class RWKVWorldTokenizer:
    """Exact greedy longest-match byte-level Trie tokenizer for RWKV-7 World vocab (65,536 tokens)."""

    def __init__(self, vocab_path: Optional[str | Path] = None) -> None:
        resolved = resolve_rwkv_vocab_path(vocab_path)
        self.vocab_path = resolved
        self.idx2token: Dict[int, bytes] = {0: b""}
        self.token2idx: Dict[bytes, int] = {}
        self.root: Dict[int, dict] = {}
        for line in resolved.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            idx_str, rest = line.split(" ", 1)
            idx = int(idx_str)
            tok_repr, byte_len_str = rest.rsplit(" ", 1)
            tok_val = ast.literal_eval(tok_repr)
            raw = tok_val.encode("utf-8") if isinstance(tok_val, str) else bytes(tok_val)
            if len(raw) != int(byte_len_str):
                raise ValueError(f"Vocab byte length mismatch at id={idx}: {len(raw)} != {byte_len_str}")
            self.idx2token[idx] = raw
            self.token2idx[raw] = idx
            node = self.root
            for b in raw:
                nxt = node.get(b)
                if nxt is None:
                    nxt = {}
                    node[b] = nxt
                node = nxt
            node[-1] = idx

    def encode_bytes(self, data: bytes) -> List[int]:
        ids: List[int] = []
        n = len(data)
        i = 0
        root = self.root
        while i < n:
            node = root
            best_idx = -1
            best_end = i
            j = i
            while j < n:
                nxt = node.get(data[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                if -1 in node:
                    best_idx = node[-1]
                    best_end = j
            if best_idx < 0:
                raise ValueError(f"Cannot tokenize byte 0x{data[i]:02x} at byte offset {i}")
            ids.append(best_idx)
            i = best_end
        return ids

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        return self.encode_bytes(text.encode("utf-8"))

    def decode_bytes(self, ids: List[int]) -> bytes:
        return b"".join(self.idx2token.get(i, b"") for i in ids if i > 0)

    def decode(self, ids: List[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")


_GLOBAL_TOKENIZER: Optional[RWKVWorldTokenizer] = None


def get_world_tokenizer(vocab_path: Optional[str | Path] = None) -> RWKVWorldTokenizer:
    global _GLOBAL_TOKENIZER
    if vocab_path is not None:
        return RWKVWorldTokenizer(vocab_path)
    if _GLOBAL_TOKENIZER is None:
        _GLOBAL_TOKENIZER = RWKVWorldTokenizer(None)
    return _GLOBAL_TOKENIZER
