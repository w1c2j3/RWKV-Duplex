#!/usr/bin/env python3
"""4-GPU Parallel SenseVoice 12.5Hz 512d Feature + SmoothConv 2ch Timeline Extractor.

Run with `torchrun --nproc_per_node=4 pure_rwkv_v2/data/extract_smoothconv_features_ddp.py ...`
to saturate all 4 GPUs and pack echo-free 12.5Hz stereo full-duplex shards (`train` 95% / `val` 5%).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "pure_rwkv_v2")):
    if p not in sys.path:
        sys.path.insert(0, p)

from pure_rwkv_v2.data.pack_smoothconv_timeline import (
    FRAME_SAMPLES_16K,
    build_duplex_timeline_from_instances,
    load_stereo_wav_16k,
)
from train_py.models.rwkv7_fla import TOKEN_AGENT_BOS, TOKEN_AGENT_EOS
from train_py.models.sensevoice_encoder import CausalSenseVoice12p5HzExtractor
from train_py.run_local_hybrid_thinker import RWKVWorldTrieTokenizer


def _flush_shard(
    out_dir: Path,
    split: str,
    rank: int,
    shard_idx: int,
    lengths: List[int],
    feats: List[np.ndarray],
    prevs: List[np.ndarray],
    tgts: List[np.ndarray],
    weights: List[np.ndarray],
    actions: List[np.ndarray],
    uacts: List[np.ndarray],
) -> None:
    if not lengths:
        return
    p = out_dir / split / f"shard_r{rank}_{shard_idx:04d}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        p,
        lengths=np.asarray(lengths, dtype=np.int32),
        feats=np.concatenate(feats, axis=0).astype(np.float16, copy=False),
        prev_tokens=np.concatenate(prevs, axis=0).astype(np.int32, copy=False),
        target_tokens=np.concatenate(tgts, axis=0).astype(np.int32, copy=False),
        weights=np.concatenate(weights, axis=0).astype(np.float32, copy=False),
        actions=np.concatenate(actions, axis=0).astype(np.int8, copy=False),
        user_active=np.concatenate(uacts, axis=0).astype(np.bool_, copy=False),
    )


@torch.no_grad()
def extract_split(
    files: List[Path],
    split: str,
    sv: CausalSenseVoice12p5HzExtractor,
    tok: RWKVWorldTrieTokenizer,
    out_dir: Path,
    device: torch.device,
    rank: int,
    world_size: int,
    swap_channels: bool,
    shard_timelines: int,
) -> None:
    my_files = files[rank::world_size]
    t0 = time.time()
    shard_idx = 0
    done_timelines = 0
    done_frames = 0

    lengths: List[int] = []
    feats_buf: List[np.ndarray] = []
    prev_buf: List[np.ndarray] = []
    tgt_buf: List[np.ndarray] = []
    w_buf: List[np.ndarray] = []
    act_buf: List[np.ndarray] = []
    uact_buf: List[np.ndarray] = []

    for fi, jf in enumerate(my_files):
        wf = jf.with_suffix(".wav")
        if not wf.exists():
            continue
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            insts = data.get("instances") or []
            if not insts:
                continue
            c0, c1 = load_stereo_wav_16k(wf)
        except Exception as exc:
            print(f"[r{rank}] skip {jf.name}: {exc}", flush=True)
            continue

        n_samples = min(len(c0), len(c1))
        n_frames = n_samples // FRAME_SAMPLES_16K
        if n_frames < 12:
            continue
        use_samples = n_frames * FRAME_SAMPLES_16K
        c0 = c0[:use_samples]
        c1 = c1[:use_samples]

        # Extract SenseVoice 12.5Hz 512d FP16 features for needed user channels in one GPU batch
        if swap_channels:
            wav_t = torch.from_numpy(np.stack([c0, c1], axis=0)).to(device=device, dtype=torch.float32)
            v_lens = torch.tensor([use_samples, use_samples], dtype=torch.long, device=device)
            f_both = sv.extract_batch_16k(wav_t, valid_samples=v_lens).cpu().numpy()  # [2, T, 512] fp16
            ch_feats = {0: f_both[0, :n_frames], 1: f_both[1, :n_frames]}
            pairs = [(0, 1), (1, 0)]
        else:
            wav_t = torch.from_numpy(c0[None, :]).to(device=device, dtype=torch.float32)
            v_lens = torch.tensor([use_samples], dtype=torch.long, device=device)
            f0 = sv.extract_batch_16k(wav_t, valid_samples=v_lens)[0, :n_frames].cpu().numpy()
            ch_feats = {0: f0}
            pairs = [(0, 1)]

        for u_ch, a_ch in pairs:
            feat = ch_feats[u_ch]
            eff_frames = min(n_frames, int(feat.shape[0]))
            if eff_frames < 12:
                continue
            tl = build_duplex_timeline_from_instances(
                insts, eff_frames, tok, user_channel=u_ch, agent_channel=a_ch
            )
            if tl["stats"]["turns"] == 0:
                continue
            tgt = tl["target_tokens"]
            if int((tgt == TOKEN_AGENT_BOS).sum()) != int((tgt == TOKEN_AGENT_EOS).sum()):
                continue
            lengths.append(eff_frames)
            feats_buf.append(feat[:eff_frames])
            prev_buf.append(tl["prev_tokens"])
            tgt_buf.append(tgt)
            w_buf.append(tl["weights"])
            act_buf.append(tl["actions"])
            uact_buf.append(tl["user_active"])
            done_timelines += 1
            done_frames += eff_frames

            if len(lengths) >= shard_timelines:
                _flush_shard(
                    out_dir, split, rank, shard_idx,
                    lengths, feats_buf, prev_buf, tgt_buf, w_buf, act_buf, uact_buf,
                )
                shard_idx += 1
                lengths.clear()
                feats_buf.clear()
                prev_buf.clear()
                tgt_buf.clear()
                w_buf.clear()
                act_buf.clear()
                uact_buf.clear()

        if (fi + 1) % 40 == 0 or (fi + 1) == len(my_files):
            dt = max(1e-3, time.time() - t0)
            hrs = done_frames * 0.08 / 3600.0
            print(
                f"[extract:{split} r{rank}/{world_size}] {fi + 1}/{len(my_files)} files | "
                f"{done_timelines} timelines ({hrs:.2f}h) in {dt:.1f}s",
                flush=True,
            )

    _flush_shard(
        out_dir, split, rank, shard_idx,
        lengths, feats_buf, prev_buf, tgt_buf, w_buf, act_buf, uact_buf,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="4-GPU SenseVoice 512d SmoothConv 2ch Feature Extractor")
    ap.add_argument("--smoothconv-dir", default=str(REPO_ROOT / "pure_rwkv_v2/data_raw/smoothconv_2ch_130h"))
    ap.add_argument("--sv-safetensors", default=str(REPO_ROOT / "models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors"))
    ap.add_argument("--vocab", default=str(REPO_ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "pure_rwkv_v2/data_packed/smoothconv_sv512"))
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--swap-channels", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--shard-timelines", type=int, default=64)
    ap.add_argument("--max-files", type=int, default=0, help="0 = all files")
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    sc_dir = Path(args.smoothconv_dir)
    all_jsons = sorted(sc_dir.rglob("*.json"))
    if args.max_files > 0:
        all_jsons = all_jsons[: args.max_files]
    if not all_jsons:
        print(f"ERROR: No JSON files found under {sc_dir}", file=sys.stderr)
        return 1

    # Deterministic file-level train/val split (zero session leakage!)
    rng = np.random.default_rng(20261212)
    perm = rng.permutation(len(all_jsons))
    n_val = max(4, int(round(len(all_jsons) * args.val_ratio)))
    val_files = [all_jsons[i] for i in perm[:n_val]]
    train_files = [all_jsons[i] for i in perm[n_val:]]

    if rank == 0:
        print(
            f"[extract] SmoothConv files: train={len(train_files)}, val={len(val_files)} | "
            f"swap_channels={args.swap_channels} | world_size={world_size} | out={args.out_dir}",
            flush=True,
        )

    sv = CausalSenseVoice12p5HzExtractor(model_id_or_dir=args.sv_safetensors, device=device)
    tok = RWKVWorldTrieTokenizer(args.vocab)
    out_dir = Path(args.out_dir)

    extract_split(
        val_files, "val", sv, tok, out_dir, device, rank, world_size, args.swap_channels, args.shard_timelines
    )
    extract_split(
        train_files, "train", sv, tok, out_dir, device, rank, world_size, args.swap_channels, args.shard_timelines
    )
    if rank == 0:
        print("SMOOTHCONV_FEATURE_EXTRACTION_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
