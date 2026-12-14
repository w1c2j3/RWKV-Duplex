"""Strict Zero-Trust Encrypted Dataset (`RWKVDPE2`-Only) & DDP-Synchronized Stateful TBPTT Streamer.

Security Guarantees:
  1. Enforces `RWKVDPE2` + `EphemeralOracleClient` (`--oracle-fd`) exclusively — unencrypted `.duplex`
     and legacy `RWKVDPE1` server-DEK shards are strictly rejected on the training server.
  2. Batched ephemeral per-record HKDF subkey prefetching (`1` SSH pipe RPC prefetches `16` upcoming
     lane records into mutable `bytearray`s, wiped via `OPENSSL_cleanse` right after record decryption).
  3. Deterministic Cross-Rank DDP Step Synchronization (`wrap_for_ddp_sync=True`) and zero hardcoded
     `65530` silence padding leaks.
"""

from __future__ import annotations

import glob
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np

from train_py.crypto.rwkvdpe2_vault import (
    ENC_SHARD_V2_MAGIC,
    EphemeralOracleClient,
    RandomAccessShardReaderV2,
)
from train_py.data.vault_io import DuplexRecord


def resolve_shard_paths(patterns: Sequence[str] | str, allow_local_plain: bool = False) -> List[Path]:
    if isinstance(patterns, str):
        patterns = [p.strip() for p in patterns.split(",") if p.strip()]
    out: List[Path] = []
    for pat in patterns:
        p = Path(pat)
        if p.is_dir():
            matches = sorted(p.glob("*.duplex.enc"))
            if not matches and allow_local_plain:
                matches = sorted(p.glob("*.duplex"))
            out.extend(matches)
        elif any(ch in pat for ch in "*?[]"):
            out.extend(Path(m) for m in sorted(glob.glob(pat)))
        elif p.exists():
            out.append(p)
    if not out:
        raise FileNotFoundError(f"No .duplex.enc shards matched: {patterns}")
    return out


def _open_strict_dpe2_reader(path: Path, oracle_client: EphemeralOracleClient) -> RandomAccessShardReaderV2:
    if oracle_client is None:
        raise RuntimeError(f"Strict Zero-Trust Mode requires --oracle-fd (EphemeralOracleClient) to read {path}")
    fd = os.open(str(path), os.O_RDONLY)
    try:
        magic = os.pread(fd, 8, 0)
    finally:
        os.close(fd)
    if magic != ENC_SHARD_V2_MAGIC:
        raise RuntimeError(
            f"SECURITY POLICY VIOLATION: Refusing non-RWKVDPE2 shard {path} (magic={magic!r}) on server! "
            "Only Zero-Trust RWKVDPE2 shards encrypted locally via `pack_local_zerotrust.py` are allowed."
        )
    return RandomAccessShardReaderV2(path, oracle_client=oracle_client)


class MultiShardVaultPool:
    """Random-access pool across Zero-Trust `RWKVDPE2` `.duplex.enc` shards in `/dev/shm`."""

    def __init__(
        self,
        shard_paths: Sequence[str | Path],
        oracle_client: EphemeralOracleClient,
    ) -> None:
        if oracle_client is None:
            raise ValueError("MultiShardVaultPool requires an active EphemeralOracleClient (--oracle-fd)")
        self.paths = [Path(p) for p in shard_paths]
        self._oracle = oracle_client
        self.readers: List[RandomAccessShardReaderV2] = [
            _open_strict_dpe2_reader(p, oracle_client=oracle_client) for p in self.paths
        ]
        self.audio_feat_dim = self.readers[0].audio_feat_dim if self.readers else 512
        self.mimi_num_codebooks = self.readers[0].mimi_num_codebooks if self.readers else 8

        self._global_map: List[Tuple[int, int]] = []
        for r_idx, reader in enumerate(self.readers):
            for s_idx in range(len(reader)):
                self._global_map.append((r_idx, s_idx))

    def __len__(self) -> int:
        return len(self._global_map)

    def prefetch_batch_keys(self, global_indices: Sequence[int]) -> None:
        if not global_indices:
            return
        reqs: List[Tuple[bytes, bytes, int]] = []
        targets: List[Tuple[RandomAccessShardReaderV2, int]] = []
        for g_idx in global_indices:
            r_idx, s_idx = self._global_map[g_idx]
            rdr = self.readers[r_idx]
            reqs.append((rdr.key_digest, rdr.shard_uuid, s_idx))
            targets.append((rdr, s_idx))
        keys = self._oracle.fetch_record_keys(reqs)
        for (rdr, s_idx), (rk, rn) in zip(targets, keys):
            rdr.store_prefetched_key(s_idx, rk, rn)

    def get_record(self, global_idx: int) -> DuplexRecord:
        r_idx, s_idx = self._global_map[global_idx]
        return self.readers[r_idx].read_record(s_idx)

    def close(self) -> None:
        for r in self.readers:
            r.close()


@dataclass
class TBPTTWindowBatchNP:
    """NumPy representation of one `[B, T_win]` stateful TBPTT batch."""

    audio_feat: np.ndarray  # [B, T_win, F] float16
    prev_text_tokens: np.ndarray  # [B, T_win] int64
    target_text_tokens: np.ndarray  # [B, T_win] int64 (-100 for padded tail)
    text_loss_weights: np.ndarray  # [B, T_win] float32
    lane_reset_mask: np.ndarray  # [B] bool
    primary_epoch_done: bool = False
    mimi_codes: Optional[np.ndarray] = None  # [B, T_win, 8] int64 (-1 on silent/padded frames)
    thinker_hidden: Optional[np.ndarray] = None  # [B, T_win, D_th] float16 (Stage 3B)


class StatefulConversationStreamer:
    """Streams `[B, T_win]` TBPTT windows across DDP ranks with wrap-around synchronization (0 NCCL timeouts!)."""

    def __init__(
        self,
        pool: MultiShardVaultPool,
        batch_size: int,
        tbptt_window: int = 256,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        seed: int = 2026,
        need_mimi: bool = False,
        need_thinker_hidden: bool = False,
        thinker_d_model: int = 2560,
        wrap_for_ddp_sync: bool = False,
        prefetch_chunk: int = 16,
    ) -> None:
        self.pool = pool
        self.batch_size = int(batch_size)
        self.tbptt_window = int(tbptt_window)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.shuffle = shuffle
        self.seed = seed
        self.need_mimi = need_mimi
        self.need_thinker_hidden = need_thinker_hidden
        self.thinker_d_model = thinker_d_model
        self.wrap_for_ddp_sync = wrap_for_ddp_sync
        self.prefetch_chunk = max(4, int(prefetch_chunk))

    def _rank_indices_for_epoch(self, epoch: int) -> List[int]:
        total = len(self.pool)
        indices = list(range(total))
        if self.shuffle:
            rng = random.Random(self.seed + epoch * 7919)
            rng.shuffle(indices)
        rem = len(indices) % self.world_size
        if rem != 0:
            indices.extend(indices[: self.world_size - rem])
        return indices[self.rank :: self.world_size]

    def iter_epoch_windows(self, epoch: int = 0) -> Iterator[TBPTTWindowBatchNP]:
        indices = self._rank_indices_for_epoch(epoch)
        n_primary = len(indices)
        if n_primary == 0:
            return

        queue_pos = 0
        prefetched_until = 0
        B = self.batch_size
        W = self.tbptt_window
        F_dim = self.pool.audio_feat_dim
        Q = self.pool.mimi_num_codebooks

        active_recs: List[Optional[DuplexRecord]] = [None] * B
        active_is_primary: List[bool] = [False] * B
        cursors: List[int] = [0] * B
        pending_reset: List[bool] = [True] * B

        def _ensure_prefetched(cur_pos: int) -> None:
            nonlocal prefetched_until
            if cur_pos < prefetched_until:
                return
            end_pos = cur_pos + self.prefetch_chunk
            batch_g = [
                indices[p % n_primary]
                for p in range(cur_pos, end_pos)
                if (p < n_primary or self.wrap_for_ddp_sync)
            ]
            self.pool.prefetch_batch_keys(batch_g)
            prefetched_until = end_pos

        def _pull_next(lane: int) -> bool:
            nonlocal queue_pos
            if queue_pos >= n_primary and not self.wrap_for_ddp_sync:
                active_recs[lane] = None
                active_is_primary[lane] = False
                return False
            _ensure_prefetched(queue_pos)
            is_prim = queue_pos < n_primary
            g_idx = indices[queue_pos % n_primary]
            queue_pos += 1
            active_recs[lane] = self.pool.get_record(g_idx)
            active_is_primary[lane] = is_prim
            cursors[lane] = 0
            pending_reset[lane] = True
            return True

        for b in range(B):
            _pull_next(b)

        while any(rec is not None for rec in active_recs):
            audio_b = np.zeros((B, W, F_dim), dtype=np.float16)
            prev_txt_b = np.zeros((B, W), dtype=np.int64)
            tgt_txt_b = np.full((B, W), -100, dtype=np.int64)
            w_txt_b = np.zeros((B, W), dtype=np.float32)
            reset_b = np.zeros((B,), dtype=bool)
            mimi_b = np.full((B, W, Q), -1, dtype=np.int64) if self.need_mimi else None
            th_hid_b = (
                np.zeros((B, W, self.thinker_d_model), dtype=np.float16) if self.need_thinker_hidden else None
            )

            for b in range(B):
                if active_recs[b] is None:
                    if not _pull_next(b):
                        reset_b[b] = True
                        continue

                rec = active_recs[b]
                assert rec is not None
                reset_b[b] = pending_reset[b]
                pending_reset[b] = False

                start = cursors[b]
                end = min(rec.num_frames, start + W)
                n = end - start

                if rec.audio_feat_fp16 is not None:
                    audio_b[b, :n] = rec.audio_feat_fp16[start:end]
                prev_txt_b[b, :n] = rec.prev_text_tokens[start:end]
                if n < W and n > 0:
                    prev_txt_b[b, n:] = rec.prev_text_tokens[end - 1]
                tgt_txt_b[b, :n] = rec.target_text_tokens[start:end]
                w_txt_b[b, :n] = rec.text_loss_weights[start:end]

                if mimi_b is not None and rec.mimi_codes is not None:
                    mimi_b[b, :n] = rec.mimi_codes[start:end]
                if th_hid_b is not None and rec.thinker_hidden_fp16 is not None:
                    th_hid_b[b, :n] = rec.thinker_hidden_fp16[start:end]

                cursors[b] = end
                if cursors[b] >= rec.num_frames:
                    _pull_next(b)

            prim_done = (queue_pos >= n_primary) and not any(active_is_primary)
            yield TBPTTWindowBatchNP(
                audio_feat=audio_b,
                prev_text_tokens=prev_txt_b,
                target_text_tokens=tgt_txt_b,
                text_loss_weights=w_txt_b,
                lane_reset_mask=reset_b,
                primary_epoch_done=prim_done,
                mimi_codes=mimi_b,
                thinker_hidden=th_hid_b,
            )
