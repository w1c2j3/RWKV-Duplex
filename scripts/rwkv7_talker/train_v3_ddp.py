#!/usr/bin/env python3
"""8-GPU MI250 XGMI DDP Full-Parameter Trainer for V3 RWKV-7 0.4B Foundation 12Hz Talker.

Implements the latest rwkv_lightning_cuda full-parameter training recipe:
  - Muon (5-step Quintic Newton-Schulz orthogonalized Nesterov momentum) on 2D hidden matrices
    + Decoupled AdamW on 1D/norms/embeddings/pretrained CodePredictor (with 2x LR on att.w0).
  - WSD 1-sqrt LR schedule (linear warmup -> constant stable plateau -> 1 - sqrt(prog) cooldown),
    saving a clean `stable_end.pt` checkpoint before cooldown for continual data scaling.
  - Spike Guard (separate optimizer_step vs global_step, rolling median + abs-max threshold)
    so bad clips never corrupt Muon/AdamW moments or advance schedules.
  - Rank-sharded compact packed Emilia-ZH `.pt` shard loading (<2 GiB total host RAM across 8 ranks).
  - Direct GPU-by-GPU weight loading to stay safely below mi250-1's 62 GiB host RAM ceiling.
"""
from __future__ import annotations

import os
from pathlib import Path
# Isolate Inductor & Triton caches per LOCAL_RANK BEFORE importing torch (ROCm 7.1 safety)
_lr_env = os.environ.get("LOCAL_RANK", "0")
_repo_root_early = Path(__file__).resolve().parents[2]
_cache_root = os.environ.get("RWKV_TALKER_CACHE_ROOT", str(_repo_root_early / ".cache" / "rwkv_talker_compile"))
os.makedirs(f"{_cache_root}/inductor_r{_lr_env}", exist_ok=True)
os.makedirs(f"{_cache_root}/triton_r{_lr_env}", exist_ok=True)
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_cache_root}/inductor_r{_lr_env}"
os.environ["TRITON_CACHE_DIR"] = f"{_cache_root}/triton_r{_lr_env}"
os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "0"

import argparse
import datetime
import gc
import glob
import json
import math
import random
import statistics
import sys
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from g2p_zh import text_to_phoneme_ids
from model import RWKV7Backbone, SPEAKER_IDS
from model_v3 import FoundationTalkerConfig, RWKV7FoundationTalker12Hz
from wkv7_hip_op import get_wkv7_hip_ext


# ---------------------------------------------------------------------------
# Muon Optimizer (5-step Quintic Newton-Schulz Orthogonalized Momentum)
# ---------------------------------------------------------------------------

@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    Gf = G.float()
    X = (Gf / (Gf.norm() + 1e-12)).bfloat16()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Orthogonalized Nesterov Momentum for 2D hidden matrices with aspect-ratio RMS scaling."""

    def __init__(self, param_groups: List[Dict[str, Any]], momentum: float = 0.95, ns_steps: int = 5) -> None:
        defaults = dict(lr=1e-3, weight_decay=0.02, momentum=momentum, ns_steps=ns_steps, qkv_split=False)
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            beta = group["momentum"]
            ns_steps = group["ns_steps"]
            qkv_split = bool(group.get("qkv_split", False))
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(beta).add_(g)
                g_eff = g.add(buf, alpha=beta)  # Nesterov lookahead
                if qkv_split and g_eff.ndim == 2 and g_eff.shape[0] == 3 * g_eff.shape[1]:
                    # Orthogonalize concatenated Q, K, V [D, D] subspaces individually!
                    u = torch.cat(
                        [zeropower_via_newtonschulz5(sl, steps=ns_steps) for sl in g_eff.chunk(3, dim=0)],
                        dim=0,
                    )
                    scale = 1.0
                else:
                    u = zeropower_via_newtonschulz5(g_eff, steps=ns_steps)
                    # Aspect-ratio RMS scaling matching AdamW update norm
                    scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr * scale)


# ---------------------------------------------------------------------------
# Lightning WSD 1-sqrt LR Schedule
# ---------------------------------------------------------------------------

def wsd_1sqrt_scale(
    opt_step: int,
    total_steps: int,
    warmup_steps: int,
    decay_start_step: int,
    min_ratio: float = 0.05,
) -> float:
    if opt_step < warmup_steps:
        return float(opt_step + 1) / float(max(1, warmup_steps))
    if opt_step < decay_start_step:
        return 1.0
    decay_len = max(1, total_steps - decay_start_step)
    prog = min(1.0, float(opt_step - decay_start_step) / float(decay_len))
    return min_ratio + (1.0 - min_ratio) * (1.0 - math.sqrt(prog))


# ---------------------------------------------------------------------------
# Rank-Sharded Emilia-ZH + Anime8 Packed Dataset Loader
# ---------------------------------------------------------------------------

def load_ecapa_bank(ecapa_pt: str) -> Dict[str, torch.Tensor]:
    raw = torch.load(ecapa_pt, map_location="cpu", weights_only=False)
    return {k: F.normalize(v["embed"].float(), dim=-1).to(torch.float16) for k, v in raw.items()}


def load_anime_jsonl(
    path: str,
    ecapa_bank: Dict[str, torch.Tensor],
    repeat: int = 1,
    use_anime_delta: bool = True,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    p = Path(path)
    if not p.is_file():
        return rows
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            spk = r.get("speaker", "")
            if spk not in SPEAKER_IDS or spk not in ecapa_bank:
                continue
            codes = r.get("audio_codes")
            txt = r.get("text", "").strip()
            if not codes or not txt or len(codes) < 8 or len(codes) > 240:
                continue
            ph = text_to_phoneme_ids(txt)
            if len(ph) < 4 or len(ph) > 360:
                continue
            rows.append({
                "ecapa": ecapa_bank[spk],
                "anime_spk_id": (SPEAKER_IDS[spk] + 1) if use_anime_delta else 0,
                "ph_ids": ph,
                "codes": torch.tensor(codes, dtype=torch.int16),
                "seq_len": len(codes) + 2,
            })
    out: List[Dict[str, Any]] = []
    for _ in range(repeat):
        out.extend(rows)
    return out


class RankShardedDataset:
    """Compact memory-mapped-style in-RAM container holding only this rank's shards (~200-400MB/rank)."""

    def __init__(self) -> None:
        self.ecapa_list: List[torch.Tensor] = []     # [N_i, 1024] fp16
        self.codes_list: List[torch.Tensor] = []     # [sum_T_i, 16] int16
        self.offsets_list: List[torch.Tensor] = []   # [N_i + 1] int64
        self.ph_list: List[List[int]] = []
        self.anime_ids: List[int] = []
        self.index: List[Tuple[int, int]] = []       # global_i -> (chunk_id, local_i)
        self.seq_lens: List[int] = []
        self.repeated_sources: List[Tuple[List[Dict[str, Any]], int]] = []
        self.total_hours: float = 0.0

    def add_emilia_shards(
        self,
        shard_paths: List[str],
        rank: int,
        world_size: int,
        val_holdout_per_shard: int = 8,
    ) -> List[Dict[str, Any]]:
        """Loads Emilia shards distributed evenly across ranks (each sample owned by exactly 1 rank)."""
        val_samples: List[Dict[str, Any]] = []
        for sp in shard_paths:
            d = torch.load(sp, map_location="cpu", weights_only=False)
            n = int(d["n_utts"])
            texts = d["texts"]
            ecapa = d["ecapa"]
            codes_flat = d["codes_flat"]
            offsets = d["code_offsets"]
            self.total_hours += float(d["total_sec"]) / 3600.0

            # Deterministic small Emilia val holdout (first `val_holdout_per_shard` clips, rank 0 only)
            hold = min(val_holdout_per_shard, max(0, n // 200))
            if rank == 0:
                for i in range(hold):
                    c0, c1 = int(offsets[i]), int(offsets[i + 1])
                    if c1 - c0 < 10 or c1 - c0 > 240:
                        continue
                    ph = text_to_phoneme_ids(texts[i])
                    if len(ph) < 4 or len(ph) > 360:
                        continue
                    val_samples.append({
                        "ecapa": ecapa[i].clone(),
                        "anime_spk_id": 0,
                        "ph_ids": ph,
                        "codes": codes_flat[c0:c1].clone(),
                        "seq_len": (c1 - c0) + 2,
                    })

            # Partition remaining clips across ranks -> zero RAM duplication!
            keep_indices: List[int] = []
            keep_phs: List[List[int]] = []
            for i in range(hold + rank, n, world_size):
                c0, c1 = int(offsets[i]), int(offsets[i + 1])
                if c1 - c0 < 10 or c1 - c0 > 240:
                    continue
                ph = text_to_phoneme_ids(texts[i])
                if len(ph) < 4 or len(ph) > 360:
                    continue
                keep_indices.append(i)
                keep_phs.append(ph)

            if keep_indices:
                chunk_id = len(self.ecapa_list)
                idx_t = torch.tensor(keep_indices, dtype=torch.long)
                sub_ec = ecapa[idx_t].contiguous()
                sub_codes = []
                sub_offs = [0]
                for li, gi in enumerate(keep_indices):
                    c0, c1 = int(offsets[gi]), int(offsets[gi + 1])
                    sub_codes.append(codes_flat[c0:c1])
                    sub_offs.append(sub_offs[-1] + (c1 - c0))
                    self.ph_list.append(keep_phs[li])
                    self.anime_ids.append(0)
                    self.index.append((chunk_id, li))
                    self.seq_lens.append((c1 - c0) + 2)
                self.ecapa_list.append(sub_ec)
                self.codes_list.append(torch.cat(sub_codes, dim=0).contiguous())
                self.offsets_list.append(torch.tensor(sub_offs, dtype=torch.int64))
            del d
        return val_samples

    def add_list_samples(self, items: List[Dict[str, Any]], rank: int, world_size: int) -> None:
        mine = items[rank::world_size]
        if not mine:
            return
        chunk_id = len(self.ecapa_list)
        sub_ec = torch.stack([x["ecapa"].to(torch.float16) for x in mine], dim=0).contiguous()
        sub_codes = []
        sub_offs = [0]
        for li, x in enumerate(mine):
            c = x["codes"].to(torch.int16)
            sub_codes.append(c)
            sub_offs.append(sub_offs[-1] + int(c.shape[0]))
            self.ph_list.append(x["ph_ids"])
            self.anime_ids.append(int(x["anime_spk_id"]))
            self.index.append((chunk_id, li))
            self.seq_lens.append(int(c.shape[0]) + 2)
        self.ecapa_list.append(sub_ec)
        self.codes_list.append(torch.cat(sub_codes, dim=0).contiguous())
        self.offsets_list.append(torch.tensor(sub_offs, dtype=torch.int64))

    def add_repeated_source(self, single_copy_rows: List[Dict[str, Any]], repeat: int = 1) -> None:
        """Registers single-copy rows to be deterministically shuffled & sharded per epoch BEFORE repeating."""
        if single_copy_rows and repeat > 0:
            self.repeated_sources.append((single_copy_rows, int(repeat)))

    def epoch_len(self, rank: int, world_size: int) -> int:
        n = len(self.index)
        for rows, rep in self.repeated_sources:
            n += len(rows[rank::world_size]) * rep
        return n

    def __len__(self) -> int:
        return len(self.index) + sum(len(rows) * rep for rows, rep in self.repeated_sources)

    def get_batch(self, indices: List[Any]) -> Tuple[torch.Tensor, List[List[int]], List[torch.Tensor], torch.Tensor]:
        ecs = []
        phs = []
        codes = []
        aids = []
        for entry in indices:
            if isinstance(entry, dict):
                ecs.append(entry["ecapa"].to(torch.float16))
                phs.append(entry["ph_ids"])
                codes.append(entry["codes"].long())
                aids.append(int(entry["anime_spk_id"]))
            else:
                gi = int(entry)
                cid, li = self.index[gi]
                ecs.append(self.ecapa_list[cid][li])
                phs.append(self.ph_list[gi])
                offs = self.offsets_list[cid]
                codes.append(self.codes_list[cid][int(offs[li]) : int(offs[li + 1])].long())
                aids.append(self.anime_ids[gi])
        return torch.stack(ecs, dim=0), phs, codes, torch.tensor(aids, dtype=torch.long)

    def make_length_bucketed_batches(
        self,
        batch_size: int,
        seed: int,
        ep: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> List[List[Any]]:
        """[P1-4] Shards single-copy sources across rank::world_size with deterministic seed+ep shuffle BEFORE
        repeating, and distributes copies across R_max disjoint passes so repeats never pack into the same microbatch.
        """
        r_max = max([1] + [rep for rows, rep in self.repeated_sources if rows])
        passes: List[List[Tuple[int, int, Any]]] = [[] for _ in range(r_max)]  # (uid, seq_len, ref)

        rng_local = random.Random(seed + ep * 131 + rank * 7919)
        em_idx = list(range(len(self.index)))
        rng_local.shuffle(em_idx)
        for pos, gi in enumerate(em_idx):
            passes[pos % r_max].append((gi, self.seq_lens[gi], gi))

        next_uid = len(self.index) + 1
        for src_i, (rows, rep) in enumerate(self.repeated_sources):
            # Identical cross-rank shuffle per epoch -> disjoint rank::world_size single-copy shard!
            rng_global = random.Random(seed + ep * 1009 + src_i * 7919)
            perm = list(range(len(rows)))
            rng_global.shuffle(perm)
            my_unique = [rows[i] for i in perm[rank::world_size]]
            for u_order, row in enumerate(my_unique):
                uid = next_uid
                next_uid += 1
                slen = int(row["seq_len"])
                for rep_i in range(rep):
                    passes[(u_order + rep_i) % r_max].append((uid, slen, row))

        pool_sz = batch_size * 32
        batches: List[List[Any]] = []
        carry: List[Tuple[int, int, Any]] = []

        for pass_entries in passes:
            if not pass_entries:
                continue
            rng_local.shuffle(pass_entries)
            usable_p = (len(pass_entries) // batch_size) * batch_size
            pass_batches: List[List[Any]] = []
            for p0 in range(0, usable_p, pool_sz):
                chunk = pass_entries[p0 : min(usable_p, p0 + pool_sz)]
                chunk.sort(key=lambda t: t[1])
                for b0 in range(0, len(chunk), batch_size):
                    b = chunk[b0 : b0 + batch_size]
                    if len(b) == batch_size:
                        pass_batches.append([t[2] for t in b])
            rng_local.shuffle(pass_batches)
            batches.extend(pass_batches)
            if usable_p < len(pass_entries):
                carry.extend(pass_entries[usable_p:])

        carry.sort(key=lambda t: t[1])
        while len(carry) >= batch_size:
            b_refs: List[Any] = []
            seen_uids = set()
            rem: List[Tuple[int, int, Any]] = []
            for entry in carry:
                if len(b_refs) < batch_size and entry[0] not in seen_uids:
                    b_refs.append(entry[2])
                    seen_uids.add(entry[0])
                else:
                    rem.append(entry)
            while len(b_refs) < batch_size and rem:
                b_refs.append(rem.pop(0)[2])
            batches.append(b_refs)
            carry = rem

        return batches


@torch.no_grad()
def evaluate_samples(
    model: RWKV7FoundationTalker12Hz,
    samples: List[Dict[str, Any]],
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    sums = {"loss": 0.0, "loss_g0": 0.0, "loss_g1": 0.0, "loss_g2": 0.0, "acc_g0": 0.0, "acc_g1": 0.0, "acc_g2": 0.0}
    wrong_g0 = 0.0
    n_b = 0
    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        ec = torch.stack([x["ecapa"].to(torch.float32) for x in batch], dim=0).to(device)
        phs = [x["ph_ids"] for x in batch]
        codes = [x["codes"].long() for x in batch]
        aids = torch.tensor([x["anime_spk_id"] for x in batch], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, m = model(ec, phs, codes, anime_spk_ids=aids, grad_checkpoint=False)
            phs_w = phs[1:] + phs[:1] if len(phs) > 1 else phs
            _, mw = model(ec, phs_w, codes, anime_spk_ids=aids, grad_checkpoint=False)
        for k in sums:
            sums[k] += m[k]
        wrong_g0 += mw["loss_g0"]
        n_b += 1
    out = {k: v / max(1, n_b) for k, v in sums.items()}
    out["text_gain"] = (wrong_g0 / max(1, n_b)) - out["loss_g0"]
    model.train()
    return out


def build_optimizers(
    model: RWKV7FoundationTalker12Hz,
    args: argparse.Namespace,
) -> Tuple[Optional[Muon], torch.optim.AdamW]:
    no_wd_ids = set()
    for mod in model.modules():
        if isinstance(mod, (nn.Embedding, nn.LayerNorm, nn.GroupNorm)) or mod.__class__.__name__.endswith("Norm"):
            for p in mod.parameters(recurse=False):
                no_wd_ids.add(id(p))

    muon_bb, muon_new, muon_new_qkv = [], [], []
    adam_w0, adam_bb_wd, adam_bb_1d, adam_new_wd, adam_new_nowd, adam_cp_wd, adam_cp_nowd = (
        [], [], [], [], [], [], []
    )

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # Unused 65K text vocab table in backbone: freeze to save optimizer memory & compute!
        if name == "backbone.emb.weight":
            p.requires_grad_(False)
            continue
        lname = name.lower()
        is_no_wd = (
            id(p) in no_wd_ids
            or p.squeeze().ndim < 2
            or lname.endswith(".bias")
            or lname.endswith(".att.r_k")
            or "embedding" in lname
            or "norm" in lname
        )
        if name.startswith("code_predictor."):
            if not is_no_wd:
                adam_cp_wd.append(p)
            else:
                adam_cp_nowd.append(p)
        elif name.startswith("backbone."):
            if name.endswith(".att.w0"):
                adam_w0.append(p)
            elif is_no_wd or ".ln" in lname:
                adam_bb_1d.append(p)
            elif args.opt_mode == "muon_adamw" and p.ndim == 2 and min(p.shape) >= 32:
                muon_bb.append(p)
            elif p.squeeze().ndim >= 2:
                adam_bb_wd.append(p)
            else:
                adam_bb_1d.append(p)
        else:
            is_emb_or_delta = ("emb" in lname or "anime_spk_delta" in lname or is_no_wd or ".ln" in lname)
            is_head_g0 = ("head_g0" in lname)
            is_concat_qkv = (p.ndim == 2 and p.shape[0] == 3 * p.shape[1] and "in_proj_weight" in lname)
            if is_emb_or_delta:
                adam_new_nowd.append(p)
            elif args.opt_mode == "muon_adamw" and is_concat_qkv:
                muon_new_qkv.append(p)
            elif args.opt_mode == "muon_adamw" and p.ndim == 2 and min(p.shape) >= 32 and not is_head_g0:
                muon_new.append(p)
            elif p.squeeze().ndim >= 2:
                adam_new_wd.append(p)
            else:
                adam_new_nowd.append(p)

    opt_muon = None
    if muon_bb or muon_new or muon_new_qkv:
        mg = []
        if muon_bb:
            mg.append({"params": muon_bb, "lr": args.lr_muon_bb, "base_lr": args.lr_muon_bb, "weight_decay": args.weight_decay})
        if muon_new:
            mg.append({"params": muon_new, "lr": args.lr_muon_new, "base_lr": args.lr_muon_new, "weight_decay": args.weight_decay})
        if muon_new_qkv:
            mg.append({"params": muon_new_qkv, "lr": args.lr_muon_new, "base_lr": args.lr_muon_new, "weight_decay": args.weight_decay, "qkv_split": True})
        opt_muon = Muon(mg, momentum=0.95, ns_steps=5)

    ag = [
        {"params": adam_w0, "lr": args.lr_adam_bb * 2.0, "base_lr": args.lr_adam_bb * 2.0, "weight_decay": 0.0},
        {"params": adam_bb_wd, "lr": args.lr_adam_bb, "base_lr": args.lr_adam_bb, "weight_decay": args.weight_decay},
        {"params": adam_bb_1d, "lr": args.lr_adam_bb, "base_lr": args.lr_adam_bb, "weight_decay": 0.0},
        {"params": adam_new_wd, "lr": args.lr_adam_new, "base_lr": args.lr_adam_new, "weight_decay": args.weight_decay},
        {"params": adam_new_nowd, "lr": args.lr_adam_new, "base_lr": args.lr_adam_new, "weight_decay": 0.0},
        {"params": adam_cp_wd, "lr": args.lr_cp, "base_lr": args.lr_cp, "weight_decay": args.weight_decay * 0.5},
        {"params": adam_cp_nowd, "lr": args.lr_cp, "base_lr": args.lr_cp, "weight_decay": 0.0},
    ]
    ag = [g for g in ag if g["params"]]
    opt_adam = torch.optim.AdamW(ag, betas=(0.9, 0.95), eps=1e-8)
    return opt_muon, opt_adam


def save_ckpt(
    raw_model: RWKV7FoundationTalker12Hz,
    cfg: FoundationTalkerConfig,
    path: Path,
    meta: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in raw_model.state_dict().items()}
    torch.save({"cfg": cfg.__dict__, "meta": meta, "model": sd}, tmp)
    del sd
    gc.collect()
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone-pth", default=str(ROOT / "models/rwkv7-g1d-0.4b-20260210-ctx8192.pth"))
    ap.add_argument("--qwen-dir", default=str(ROOT / "models/Qwen3-TTS-12Hz-0.6B-Anime8/best"))
    ap.add_argument("--ecapa-pt", default=str(ROOT / "models/datasets/anime8_curated/speaker_init_embeds.pt"))
    ap.add_argument("--emilia-dir", default="")
    ap.add_argument("--max-emilia-shards", type=int, default=0)
    ap.add_argument("--anime-train", default="")
    ap.add_argument("--anime-repeat", type=int, default=1)
    ap.add_argument("--anime-spk-drop", type=float, default=0.20, help="Prob of zeroing anime_spk_id in Stage 2 to retain zero-shot ECAPA capability")
    ap.add_argument("--distill-train", default="")
    ap.add_argument("--distill-repeat", type=int, default=1)
    ap.add_argument("--anime-val", default=str(ROOT / "models/datasets/anime8_curated/val_codes.jsonl"))
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--opt-mode", default="muon_adamw", choices=["muon_adamw", "adamw"])
    ap.add_argument("--lr-muon-bb", type=float, default=6.0e-4)
    ap.add_argument("--lr-muon-new", type=float, default=1.2e-3)
    ap.add_argument("--lr-adam-bb", type=float, default=1.5e-4)
    ap.add_argument("--lr-adam-new", type=float, default=4.0e-4)
    ap.add_argument("--lr-cp", type=float, default=8.0e-5)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--warmup-ratio", type=float, default=0.04)
    ap.add_argument("--stable-ratio", type=float, default=0.71)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--grad-spike-factor", type=float, default=5.0)
    ap.add_argument("--grad-spike-abs-max", type=float, default=300.0)
    ap.add_argument("--cfg-drop", type=float, default=0.10)
    ap.add_argument("--audio-drop-fine", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--w-g0", type=float, default=1.0)
    ap.add_argument("--w-g1", type=float, default=1.0)
    ap.add_argument("--w-g2", type=float, default=0.8)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--cp-chunk-frames", type=int, default=768)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl", device_id=device, timeout=datetime.timedelta(minutes=30))

    def log0(msg: str) -> None:
        if rank == 0:
            print(msg, flush=True)

    # Load HIP WKV7 extension 1 rank at a time to avoid ninja build race; fall back cleanly on non-ROCm GPUs
    for r in range(world_size):
        if rank == r:
            ext = get_wkv7_hip_ext()
            if ext is None and rank == 0:
                print(
                    "[WARN] HIP WKV7 extension unavailable on this GPU/platform; falling back to exact FP32 wkv7_ref.",
                    flush=True,
                )
        if world_size > 1:
            dist.barrier()

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    # Load datasets (rank-sharded to keep host CPU RAM tiny; single-copy list sources sharded per-epoch BEFORE repeat!)
    ecapa_bank = load_ecapa_bank(args.ecapa_pt)
    ds = RankShardedDataset()
    emilia_val: List[Dict[str, Any]] = []
    if args.emilia_dir and Path(args.emilia_dir).is_dir():
        shard_paths = sorted(glob.glob(str(Path(args.emilia_dir) / "shard_*.pt")))
        if args.max_emilia_shards > 0:
            shard_paths = shard_paths[: args.max_emilia_shards]
        log0(f"[data] Loading {len(shard_paths)} Emilia-ZH shards (rank-sharded across {world_size} GPUs)...")
        emilia_val = ds.add_emilia_shards(shard_paths, rank, world_size, val_holdout_per_shard=6)
    if args.anime_train:
        a_rows = load_anime_jsonl(args.anime_train, ecapa_bank, repeat=1, use_anime_delta=True)
        ds.add_repeated_source(a_rows, repeat=args.anime_repeat)
    if args.distill_train:
        d_rows = load_anime_jsonl(args.distill_train, ecapa_bank, repeat=1, use_anime_delta=True)
        ds.add_repeated_source(d_rows, repeat=args.distill_repeat)

    anime_val = load_anime_jsonl(args.anime_val, ecapa_bank, repeat=1, use_anime_delta=True) if rank == 0 else []
    # Synchronize exact batch count per epoch across all ranks so DDP never deadlocks on uneven shards!
    my_ep_len = ds.epoch_len(rank, world_size)
    my_n = torch.tensor([my_ep_len], dtype=torch.long, device=device)
    if world_size > 1:
        dist.all_reduce(my_n, op=dist.ReduceOp.MIN)
    min_n_per_rank = int(my_n.item())
    log0(
        f"[data] Ready: emilia_total≈{ds.total_hours:.1f}h | rank0_utts={my_ep_len:,} (min_per_rank={min_n_per_rank:,}) | "
        f"anime_val={len(anime_val)} | emilia_val={len(emilia_val)}"
    )

    cfg = FoundationTalkerConfig(
        w_g0=args.w_g0,
        w_g1=args.w_g1,
        w_g2=args.w_g2,
        dropout=args.dropout,
        audio_drop_all_prob=0.0,
        audio_drop_fine_prob=args.audio_drop_fine,
        cfg_drop_prob=args.cfg_drop,
        qwen_dir=args.qwen_dir,
    )

    # Load model 1 rank at a time directly to GPU to stay safely below 62 GiB host RAM!
    raw_model: Optional[RWKV7FoundationTalker12Hz] = None
    for load_r in range(world_size):
        if rank == load_r:
            bb = RWKV7Backbone.from_pretrained_pth(args.backbone_pth, with_lm_head=False)
            raw_model = RWKV7FoundationTalker12Hz(
                bb, cfg, qwen_dir=args.qwen_dir, load_pretrained_cp=(not bool(args.init_ckpt))
            )
            if args.init_ckpt and Path(args.init_ckpt).is_file():
                ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
                raw_model.load_state_dict(ck["model"], strict=True)
                del ck
                log0(f"[init] Resumed weights from {args.init_ckpt}")
            raw_model = raw_model.to(device=device, dtype=torch.float32)
            raw_model.zero_embs()
            gc.collect()
            torch.cuda.empty_cache()
        if world_size > 1:
            dist.barrier()
    assert raw_model is not None

    opt_muon, opt_adam = build_optimizers(raw_model, args)
    if rank == 0:
        n_tot = sum(p.numel() for p in raw_model.parameters() if p.requires_grad) / 1e6
        n_m = sum(p.numel() for g in opt_muon.param_groups for p in g["params"]) / 1e6 if opt_muon else 0.0
        n_a = sum(p.numel() for g in opt_adam.param_groups for p in g["params"]) / 1e6
        log0(f"[model] V3 Foundation Talker trainable={n_tot:.1f}M (Muon={n_m:.1f}M, AdamW={n_a:.1f}M) | world_size={world_size}")

    model: nn.Module = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else raw_model

    batches_per_ep = max(1, min_n_per_rank // args.batch_size)
    steps_per_ep = max(1, math.ceil(batches_per_ep / args.grad_accum))
    total_steps = steps_per_ep * args.epochs
    if total_steps > 2:
        warmup_floor = min(20, max(1, total_steps // 10))
        warmup_steps = min(max(1, total_steps - 2), max(warmup_floor, int(total_steps * args.warmup_ratio)))
        min_decay_steps = max(1, int(total_steps * max(0.10, 1.0 - args.warmup_ratio - args.stable_ratio)))
        decay_start_step = warmup_steps + int(total_steps * args.stable_ratio)
        decay_start_step = max(warmup_steps, min(decay_start_step, max(1, total_steps - min_decay_steps)))
    else:
        warmup_steps = max(0, total_steps - 1)
        decay_start_step = warmup_steps
    log0(
        f"[sched] WSD 1-sqrt: total_opt_steps={total_steps:,} (batches/ep={batches_per_ep}, global_bs={args.batch_size*args.grad_accum*world_size}) | "
        f"warmup={warmup_steps} | stable_end={decay_start_step} | eval_every={args.eval_every}"
    )

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train_config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))

    global_step = 0
    optimizer_step = 0
    spike_skips = 0
    gnorm_hist: deque = deque(maxlen=32)
    best_val = 1e9
    stable_saved = False
    t_start = time.perf_counter()

    def _run_eval_and_save(tag: str) -> None:
        nonlocal best_val
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            av = evaluate_samples(raw_model, anime_val, batch_size=max(4, args.batch_size), device=device)
            ev_str = ""
            if emilia_val:
                ev = evaluate_samples(raw_model, emilia_val, batch_size=max(4, args.batch_size), device=device)
                ev_str = f" | emilia_val=(loss={ev['loss']:.3f} g0={ev['loss_g0']:.3f} g1={ev['loss_g1']:.3f} g2={ev['loss_g2']:.3f} tg={ev['text_gain']:+.2f})"
            log0(
                f"==> [VAL {tag} opt={optimizer_step}] anime=(loss={av['loss']:.4f} "
                f"g0={av['loss_g0']:.3f} g1={av['loss_g1']:.3f} g2={av['loss_g2']:.3f} "
                f"acc=({av['acc_g0']:.3f}/{av['acc_g1']:.3f}/{av['acc_g2']:.3f}) tg={av['text_gain']:+.3f})"
                f"{ev_str} peak={peak_gb:.1f}GiB elapsed={(time.perf_counter()-t_start)/60:.1f}m"
            )
            meta = {"tag": tag, "opt_step": optimizer_step, "global_step": global_step, "anime_val": av}
            save_ckpt(raw_model, cfg, out_dir / "last.pt", meta)
            if av["loss"] < best_val:
                best_val = av["loss"]
                save_ckpt(raw_model, cfg, out_dir / "best.pt", meta)
                log0(f"    [SAVED best.pt] best_anime_val={best_val:.4f}")
        if world_size > 1:
            dist.barrier()

    for ep in range(1, args.epochs + 1):
        model.train()
        batches = ds.make_length_bucketed_batches(
            args.batch_size, seed=args.seed, ep=ep, rank=rank, world_size=world_size
        )
        batches = batches[:batches_per_ep]
        ep_t0 = time.perf_counter()
        acc = {"loss": 0.0, "loss_g0": 0.0, "loss_g1": 0.0, "loss_g2": 0.0, "acc_g0": 0.0, "acc_g1": 0.0, "acc_g2": 0.0}
        n_acc = 0

        if opt_muon:
            opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)

        for bi, batch_idx in enumerate(batches):
            ec, phs, codes, aids = ds.get_batch(batch_idx)
            ec = ec.to(device, non_blocking=True)
            aids = aids.to(device, non_blocking=True)
            if args.anime_spk_drop > 0.0:
                drop_m = (aids > 0) & (torch.rand(aids.shape, device=device) < args.anime_spk_drop)
                aids = aids.masked_fill(drop_m, 0)

            win_start = (bi // args.grad_accum) * args.grad_accum
            actual_accum = min(args.grad_accum, len(batches) - win_start)
            is_sync = ((bi + 1) % args.grad_accum == 0) or (bi + 1 == len(batches))
            ctx = model.no_sync() if (world_size > 1 and not is_sync) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, m = model(
                        ec, phs, codes,
                        anime_spk_ids=aids,
                        grad_checkpoint=args.grad_ckpt,
                        cp_chunk_frames=args.cp_chunk_frames,
                    )
                (loss / actual_accum).backward()

            for k in acc:
                acc[k] += m[k]
            n_acc += 1

            if is_sync:
                global_step += 1
                trainable_params = [p for p in raw_model.parameters() if p.requires_grad and p.grad is not None]
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())

                # Spike Guard (sync skip decision across all ranks; only active against extreme outliers!)
                med = statistics.median(gnorm_hist) if len(gnorm_hist) >= 16 else 0.0
                is_spike = (not math.isfinite(gnorm)) or (optimizer_step >= 20 and gnorm > args.grad_spike_abs_max)
                if med > 0.0 and gnorm > args.grad_spike_factor * med and gnorm > 15.0:
                    is_spike = True
                if world_size > 1:
                    flag = torch.tensor([1 if is_spike else 0], dtype=torch.int32, device=device)
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                    is_spike = bool(flag.item() > 0)

                if is_spike:
                    spike_skips += 1
                    log0(f"  [SPIKE GUARD] skipped global_step={global_step} gnorm={gnorm:.2f} (med={med:.2f}, total_skips={spike_skips})")
                else:
                    scale = wsd_1sqrt_scale(optimizer_step, total_steps, warmup_steps, decay_start_step, args.min_lr_ratio)
                    if opt_muon:
                        for g in opt_muon.param_groups:
                            g["lr"] = g["base_lr"] * scale
                        opt_muon.step()
                    for g in opt_adam.param_groups:
                        g["lr"] = g["base_lr"] * scale
                    opt_adam.step()
                    raw_model.zero_embs()
                    gnorm_hist.append(gnorm)
                    optimizer_step += 1

                    # Save pre-decay stable plateau checkpoint once!
                    if (not stable_saved) and optimizer_step >= decay_start_step and decay_start_step < total_steps:
                        stable_saved = True
                        if rank == 0:
                            save_ckpt(raw_model, cfg, out_dir / "stable_end.pt", {"opt_step": optimizer_step})
                            log0(f"    [SAVED stable_end.pt] opt_step={optimizer_step}")

                if opt_muon:
                    opt_muon.zero_grad(set_to_none=True)
                opt_adam.zero_grad(set_to_none=True)

                if rank == 0 and (optimizer_step % args.log_every == 0 or bi + 1 == len(batches)):
                    lr_m = opt_muon.param_groups[0]["lr"] if opt_muon else opt_adam.param_groups[0]["lr"]
                    lr_cp_now = opt_adam.param_groups[-1]["lr"]
                    log0(
                        f"[ep {ep:02d}/{args.epochs} opt {optimizer_step:05d}/{total_steps}] "
                        f"loss={acc['loss']/n_acc:.3f} (g0={acc['loss_g0']/n_acc:.3f} g1={acc['loss_g1']/n_acc:.3f} g2={acc['loss_g2']/n_acc:.3f}) "
                        f"acc=({acc['acc_g0']/n_acc:.3f}/{acc['acc_g1']/n_acc:.3f}/{acc['acc_g2']/n_acc:.3f}) "
                        f"gn={gnorm:.2f} lr={lr_m:.2e}(cp={lr_cp_now:.1e}) dt={time.perf_counter()-ep_t0:.0f}s"
                    )
                    acc = {k: 0.0 for k in acc}
                    n_acc = 0

                if args.eval_every > 0 and optimizer_step > 0 and optimizer_step % args.eval_every == 0:
                    _run_eval_and_save(f"ep{ep}_s{optimizer_step}")

        _run_eval_and_save(f"ep{ep}_end")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
