"""Tokenizer for mapping CTC candidates to RWKV World IDs."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List


class RWKVWorldTrieTokenizer:
    """Pure-Python RWKV World (`rwkv_vocab_v20230424.txt`) greedy longest-match UTF-8 tokenizer.

    Preserves 100% of Chinese & English punctuation (`，。？！、；：“”‘’,.?!`) — NEVER strips punctuation!
    """

    def __init__(self, vocab_path: str | Path) -> None:
        self.byte_to_ids: Dict[bytes, int] = {}
        self.id_to_bytes: Dict[int, bytes] = {}
        self._max_len = 1
        with open(vocab_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                sp1 = line.find(" ")
                sp2 = line.rfind(" ")
                idx = int(line[:sp1])
                lit = line[sp1 + 1 : sp2]
                val = ast.literal_eval(lit)  # RWKV official vocab literal format (`'...'` or `b'...'`)
                raw = val.encode("utf-8") if isinstance(val, str) else bytes(val)
                self.byte_to_ids[raw] = idx
                self.id_to_bytes[idx] = raw
                if len(raw) > self._max_len:
                    self._max_len = len(raw)

    def encode(self, text: str) -> List[int]:
        data = text.encode("utf-8")
        n = len(data)
        pos = 0
        out: List[int] = []
        while pos < n:
            matched_id = -1
            matched_len = 0
            hi = min(n - pos, self._max_len)
            for L in range(hi, 0, -1):
                cand = data[pos : pos + L]
                tid = self.byte_to_ids.get(cand)
                if tid is not None:
                    matched_id = tid
                    matched_len = L
                    break
            if matched_id < 0:
                # Single raw byte fallback (tokens 1..256 in RWKV World vocab)
                matched_id = self.byte_to_ids.get(data[pos : pos + 1], data[pos] + 1)
                matched_len = 1
            out.append(matched_id)
            pos += matched_len
        return out
