"""Pure-Python RWKV World Trie Tokenizer matching `rwkv_vocab_v20230424.txt` exactly."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List


class RWKVWorldTokenizer:
    """Exact greedy longest-match byte-level Trie tokenizer for RWKV-7 World vocab (65536)."""

    def __init__(self, vocab_path: str | Path) -> None:
        self.idx2token: Dict[int, bytes] = {}
        self.token2idx: Dict[bytes, int] = {}
        self.root: Dict[int, dict] = {}
        vocab_path = Path(vocab_path)
        for line in vocab_path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            idx_str, rest = line.split(" ", 1)
            idx = int(idx_str)
            tok_repr, byte_len_str = rest.rsplit(" ", 1)
            tok_val = eval(tok_repr)  # safe: trusted official rwkv_vocab_v20230424.txt
            raw = tok_val.encode("utf-8") if isinstance(tok_val, str) else bytes(tok_val)
            assert len(raw) == int(byte_len_str), f"Length mismatch at id={idx}"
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
                raise ValueError(f"Cannot tokenize byte {data[i]} at pos {i}")
            ids.append(best_idx)
            i = best_end
        return ids

    def encode(self, text: str) -> List[int]:
        return self.encode_bytes(text.encode("utf-8"))

    def decode_bytes(self, ids: List[int]) -> bytes:
        return b"".join(self.idx2token[i] for i in ids if i in self.idx2token)

    def decode(self, ids: List[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")
