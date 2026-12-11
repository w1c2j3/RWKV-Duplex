#!/usr/bin/env python3
"""Pack Maximum Real Chinese Speech Data into Strict Zero-Trust Vault v3 (`RWKVDPE2`) Shards.

Security Guarantees (100% LOCAL Trusted Workstation Only):
  - Reads local `hybrid_thinker_cache_v4_la4.npz` (6,146 real `la=4` SenseVoice timelines across S1/S1.5/S2)
    AND extracts additional real Mandarin utterances from `models/datasets/cn_large/{magicdata_ramc,aishell}`
    using the exact `la=4` (240ms) `zh(3)` GPU SenseVoice encoder.
  - Applies full Zero-Trust Vault v3 4-Space Morphing (`GL(512)` audio + `147,456` Dirichlet homophonic
    vocab + `S_2048^8` Mimi + 96-bit random sample IDs + continuous loss-weight micro-jitter) using local
    `~/.duplex_keys/zero_trust_morph.key`.
  - Encrypts directly into `RWKVDPE2` `.dpe2.duplex.enc` shards pinned to `~/.duplex_keys/public.pem`
    with ZERO plaintext shards written to disk.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from train_py.crypto.pack_local_zerotrust import morph_single_record
from train_py.crypto.rwkvdpe2_vault import DirectEncryptedShardWriterV2
from train_py.crypto.zero_trust_morph import (
    AudioFeatureMorpher,
    MimiCodebookMorpher,
    RWKV7GaugeAndVocabMorpher,
    generate_or_load_master_morph_secret,
)
from train_py.data.pack_sensevoice_mimi_shm import (
    RWKVWorldTrieTokenizer,
    build_frame_weights,
    pace_agent_tokens_to_frames,
)
from train_py.data.vault_io import (
    FLAG_HAS_AUDIO_FEAT,
    DuplexRecord,
    harden_process_memory,
    pubkey_spki_sha256,
)
from train_py.models.rwkv7_fla import TOKEN_DUPLEX_SIL
from train_py.run_local_hybrid_thinker import (
    UtteranceItem,
    extract_all_sensevoice_features_gpu,
    load_aishell_from_tar_in_ram,
    load_ramc_from_tar_in_ram,
)


def _unpack_npz_split(z, prefix: str) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    lengths = z[f"{prefix}_lengths"]
    feats = z[f"{prefix}_feats"]
    prev = z[f"{prefix}_prev"]
    tgt = z[f"{prefix}_tgt"]
    w = z[f"{prefix}_w"]
    out = []
    pos = 0
    for L in lengths.tolist():
        L = int(L)
        out.append((feats[pos : pos + L], prev[pos : pos + L], tgt[pos : pos + L], w[pos : pos + L]))
        pos += L
    return out


def _build_s1_timeline_from_item(
    it: UtteranceItem,
    tokenizer: RWKVWorldTrieTokenizer,
    sil_steady: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    assert it.sv_feats_with_tail is not None
    toks = tokenizer.encode(it.text.strip())
    u_frames = it.num_speech_frames
    lag = 4  # 320ms monotonic causal ASR lag matching 240ms SenseVoice lookahead
    paced = pace_agent_tokens_to_frames(toks, max(len(toks) + 2, u_frames), tokenizer.id_to_bytes)
    total_frames = max(u_frames + lag + 4, lag + len(paced) + 4)

    feats = it.sv_feats_with_tail
    if feats.shape[0] < total_frames:
        pad = np.repeat(sil_steady, total_frames - feats.shape[0], axis=0)
        feats = np.concatenate([feats, pad], axis=0)
    else:
        feats = feats[:total_frames]

    tgt = np.full(total_frames, TOKEN_DUPLEX_SIL, dtype=np.int32)
    end_idx = min(total_frames, lag + len(paced))
    tgt[lag:end_idx] = np.asarray(paced[: end_idx - lag], dtype=np.int32)
    prev = np.concatenate([[TOKEN_DUPLEX_SIL], tgt[:-1]]).astype(np.int32)
    w = build_frame_weights(tgt)
    return feats.astype(np.float16, copy=False), prev, tgt, w


def _write_morphed_split(
    split_name: str,
    records: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    out_dir: Path,
    pubkey_pem: str,
    pin_fp: str,
    audio_m: AudioFeatureMorpher,
    mimi_m: MimiCodebookMorpher,
    vocab_m: RWKV7GaugeAndVocabMorpher,
    samples_per_shard: int = 1024,
) -> Tuple[int, int]:
    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(split_dir, 0o700)

    total_bytes = 0
    shard_idx = 0
    t0 = time.time()
    for start in range(0, len(records), samples_per_shard):
        batch = records[start : start + samples_per_shard]
        sp = split_dir / f"{split_name}_{shard_idx:04d}.dpe2.duplex.enc"
        with DirectEncryptedShardWriterV2(
            sp,
            pubkey_pem=pubkey_pem,
            audio_feat_dim=512,
            mimi_num_codebooks=8,
            expected_pubkey_sha256=pin_fp,
        ) as writer:
            for i, (feats, prev, tgt, w) in enumerate(batch):
                T = int(len(tgt))
                rec = DuplexRecord(
                    sample_id=f"{split_name}_{start + i}",
                    num_frames=T,
                    audio_feat_dim=512,
                    mimi_num_codebooks=8,
                    flags=FLAG_HAS_AUDIO_FEAT,
                    audio_feat_fp16=np.ascontiguousarray(feats[:T], dtype=np.float16),
                    prev_text_tokens=np.ascontiguousarray(prev[:T], dtype=np.int32),
                    target_text_tokens=np.ascontiguousarray(tgt[:T], dtype=np.int32),
                    text_loss_weights=np.ascontiguousarray(w[:T], dtype=np.float32),
                    mimi_codes=None,
                )
                writer.write_record(morph_single_record(rec, audio_m, mimi_m, vocab_m))
        os.chmod(sp, 0o600)
        total_bytes += sp.stat().st_size
        shard_idx += 1

    print(
        f"[pack-zt-v3] {split_name:10s}: {len(records):5d} records -> {shard_idx} shards "
        f"({total_bytes / 1024**2:6.1f} MiB) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return len(records), total_bytes


def main() -> None:
    p = argparse.ArgumentParser(description="Pack Maximum Real Chinese Speech Data into ZT_V3 RWKVDPE2 Shards")
    p.add_argument("--cache-npz", default="models/datasets/hybrid_thinker_cache_v4_la4.npz")
    p.add_argument("--out-dir", default="models/zt_morphed_v3/real_shards")
    p.add_argument("--morph-key", default=os.path.expanduser("~/.duplex_keys/zero_trust_morph.key"))
    p.add_argument("--pubkey", default=os.path.expanduser("~/.duplex_keys/public.pem"))
    p.add_argument("--vocab", default="src/rwkv/rwkv_vocab_v20230424.txt")
    p.add_argument("--sv-dir", default="models/sensevoice_enc_12p5hz")
    p.add_argument("--extra-ramc", type=int, default=3500, help="Additional fresh MagicData-RAMC train utterances")
    p.add_argument("--extra-aishell", type=int, default=3500, help="Additional fresh AISHELL-1 train utterances")
    p.add_argument("--samples-per-shard", type=int, default=1024)
    args = p.parse_args()

    harden_process_memory()
    t_all = time.time()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    print(f"[pack-zt-v3] Loading cached real la=4 timelines from {args.cache_npz}...", flush=True)
    z = np.load(args.cache_npz)
    s1_tr = _unpack_npz_split(z, "s1_tr")
    s1_va = _unpack_npz_split(z, "s1_va")
    s15_tr = _unpack_npz_split(z, "s15_tr")
    s15_va = _unpack_npz_split(z, "s15_va")
    s2_tr = _unpack_npz_split(z, "s2_tr")
    s2_va = _unpack_npz_split(z, "s2_va")
    print(
        f"[pack-zt-v3] Loaded base cache: S1={len(s1_tr)}/{len(s1_va)}, "
        f"S1.5={len(s15_tr)}/{len(s15_va)}, S2={len(s2_tr)}/{len(s2_va)}",
        flush=True,
    )

    # Extract additional real Mandarin utterances from cn_large (MagicData-RAMC train + AISHELL train shards 1..3)
    extra_items: List[UtteranceItem] = []
    if args.extra_ramc > 0:
        ramc_train = Path("models/datasets/cn_large/magicdata_ramc/train.tar.gz")
        if ramc_train.exists():
            # Skip first 2000 (which overlap hybrid_thinker_cache_v4) by sampling deeper into train.tar.gz!
            items_r, _ = load_ramc_from_tar_in_ram(ramc_train, "train_extra", max_utts=args.extra_ramc + 2200)
            extra_items.extend(items_r[2200 : 2200 + args.extra_ramc])
            print(f"[pack-zt-v3] Selected {len(extra_items)} non-overlapping extra MagicData-RAMC utterances", flush=True)

    if args.extra_aishell > 0:
        aishell_dir = Path("models/datasets/cn_large/aishell")
        rem = args.extra_aishell
        for idx in (1, 2, 3, 4):
            if rem <= 0:
                break
            jg = aishell_dir / f"aishell_cuts_train.{idx:08d}.jsonl.gz"
            tg = aishell_dir / f"aishell_cuts_train.{idx:08d}.tar.gz"
            got = load_aishell_from_tar_in_ram(jg, tg, max_utts=rem)
            extra_items.extend(got)
            rem -= len(got)

    if extra_items:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        tokenizer = RWKVWorldTrieTokenizer(args.vocab)
        sil_steady = extract_all_sensevoice_features_gpu(extra_items, sv_dir=args.sv_dir, device=device)
        extra_s1 = [_build_s1_timeline_from_item(it, tokenizer, sil_steady) for it in extra_items]
        # Free raw items immediately
        extra_items.clear()
        s1_tr.extend(extra_s1)
        rng = random.Random(20261208)
        rng.shuffle(s1_tr)
        print(f"[pack-zt-v3] Expanded S1 train to {len(s1_tr)} real Mandarin utterances!", flush=True)

    secret = generate_or_load_master_morph_secret(args.morph_key)
    pin_fp = pubkey_spki_sha256(args.pubkey)
    audio_m = AudioFeatureMorpher(secret)
    mimi_m = MimiCodebookMorpher(secret)
    vocab_m = RWKV7GaugeAndVocabMorpher(secret)

    splits: Dict[str, Sequence] = {
        "s1_train": s1_tr,
        "s1_val": s1_va,
        "s1_5_train": s15_tr,
        "s1_5_val": s15_va,
        "s2_train": s2_tr,
        "s2_val": s2_va,
    }
    grand_recs = 0
    grand_bytes = 0
    for name, recs in splits.items():
        nr, nb = _write_morphed_split(
            split_name=name,
            records=recs,
            out_dir=out_dir,
            pubkey_pem=args.pubkey,
            pin_fp=pin_fp,
            audio_m=audio_m,
            mimi_m=mimi_m,
            vocab_m=vocab_m,
            samples_per_shard=args.samples_per_shard,
        )
        grand_recs += nr
        grand_bytes += nb

    print(
        f"[pack-zt-v3] COMPLETE! Total={grand_recs} morphed RWKVDPE2 records, "
        f"{grand_bytes / 1024**2:.1f} MiB in {time.time() - t_all:.1f}s "
        f"(pubkey_spki={pin_fp[:16]}...)",
        flush=True,
    )

    # Local cryptographic sanity verification: unwrap every packed RWKVDPE2 header with local private.pem
    priv_p = Path(args.pubkey).with_name("private.pem")
    if priv_p.is_file():
        import struct
        from train_py.crypto.rwkvdpe2_vault import LocalKeyOracle
        blobs = []
        for sp in sorted(out_dir.rglob("*.dpe2.duplex.enc")):
            with open(sp, "rb") as f:
                assert f.read(8) == b"RWKVDPE2", f"Bad magic in {sp}"
                f.seek(20)
                (wlen,) = struct.unpack("<I", f.read(4))
                f.seek(64)
                blobs.append(("shard", f.read(wlen)))
        oracle = LocalKeyOracle(str(priv_p))
        n_s, n_c = oracle.preload_wrapped_blobs(blobs)
        oracle.close()
        assert n_s == len(blobs) and n_c == 0
        print(f"[pack-zt-v3] CRYPTO VERIFY PASS: All {n_s} RWKVDPE2 shards unwrapped cleanly with local private.pem!", flush=True)


if __name__ == "__main__":
    main()
