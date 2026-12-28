#!/usr/bin/env python3
"""4-GPU Blackwell DDP BF16 Trainer for Bilingual RWKV-7 0.4B 12Hz Talker V4.

Supports both V4 training stages seamlessly:
  - Stage 1 (Bilingual Foundation):
      `emilia_12hz` (Mandarin `.pt` shards) + `libritts_12hz` (English `.pt` shards),
      training Dual-Track RWKV-7 0.4B (65K World BPE text prefill + 3L BilingualPhonemeEncoder
      + 6L CrossAttnGate) against the 100% FROZEN `.eval()` studio `CodePredictor` (`L_g0_ce + L_cp_ce`).
  - Stage 2 (Bilingual 8-Character Studio Distillation):
      `anime8` ZH (`train_codes.jsonl`) + `anime8_en_cs` EN/Code-Switch teacher hidden+codes (`.pt` shards)
      + 20% bilingual foundation replay (`--foundation-replay-ratio 0.20`), supervised jointly by
      `L_g0_ce + L_cp_ce + L_hidden (0.5*MSE + 1-CosineSim) + L_g0_kl (T=2.0)`.

Fixes all V3 audit findings:
  1. Proper PyTorch `Dataset` + `DistributedSampler` (`sampler.set_epoch(ep)` every epoch!) with
     intra-pool length bucketing and single-copy pre-repeat shuffling across disjoint passes.
  2. Fixes `--opt-mode adamw` 2D backbone weight-decay routing bug, zeros weight-decay on all 1D/Norm/Emb,
     excludes frozen `CodePredictor` (141.6M) from optimizer states, and applies FP32 pre-norm in Muon.
  3. Compiles NVIDIA CUDA `wkv7_cuda_talker` (`sm_89` / `sm_120`) 1 rank at a time with `dist.barrier()`.
  4. Preserves zero-shot ECAPA capability during Stage 2 via `--anime-spk-drop 0.20`.
"""
from __future__ import annotations

import os
from pathlib import Path

# Isolate Inductor/Triton caches per LOCAL_RANK before importing torch
_lr_env = os.environ.get("LOCAL_RANK", "0")
_repo_root_early = Path(__file__).resolve().parents[2]
_cache_root = os.environ.get("RWKV_TALKER_CACHE_ROOT", str(_repo_root_early / ".cache" / "rwkv_talker_v4_compile"))
os.makedirs(f"{_cache_root}/inductor_r{_lr_env}", exist_ok=True)
os.makedirs(f"{_cache_root}/triton_r{_lr_env}", exist_ok=True)
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_cache_root}/inductor_r{_lr_env}")
os.environ.setdefault("TRITON_CACHE_DIR", f"{_cache_root}/triton_r{_lr_env}")

import argparse
from collections import deque
import datetime
import gc
import glob
import json
import math
import random
import statistics
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DistributedSampler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from all_rwkv.talker.g2p_bilingual import text_to_phoneme_ids
from all_rwkv.talker.model_v4 import RWKV7Backbone, RWKV7TalkerV4, SPEAKER_IDS, TalkerV4Config
from all_rwkv.talker.tokenizer import RWKVWorldTokenizer, get_world_tokenizer
from all_rwkv.talker.wkv7_cuda_talker import get_wkv7_cuda_ext


# ---------------------------------------------------------------------------
# 1. Muon + Decoupled AdamW + WSD 1-sqrt Schedule (Audit Fixes Applied)
# ---------------------------------------------------------------------------

@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    # Audit [P3-17]: complete FP32 division + clamp before BF16 cast so small norms never underflow!
    Gf = G.float()
    gnorm = Gf.norm().clamp_min(1e-7)
    X = (Gf / gnorm).to(torch.bfloat16)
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
                g_eff = g.add(buf, alpha=beta)
                if qkv_split and g_eff.ndim == 2 and g_eff.shape[0] == 3 * g_eff.shape[1]:
                    u = torch.cat(
                        [zeropower_via_newtonschulz5(sl, steps=ns_steps) for sl in g_eff.chunk(3, dim=0)],
                        dim=0,
                    )
                    scale = 1.0
                else:
                    u = zeropower_via_newtonschulz5(g_eff, steps=ns_steps)
                    scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr * scale)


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


def build_optimizers(
    model: RWKV7TalkerV4,
    args: argparse.Namespace,
) -> Tuple[Optional[Muon], torch.optim.AdamW]:
    """Builds Muon + Decoupled AdamW with frozen `CodePredictor` excluded & Audit #4 AdamW WD fixed."""
    model.freeze_studio_code_predictor()

    no_wd_ids = set()
    for mod in model.modules():
        if isinstance(mod, (nn.Embedding, nn.LayerNorm, nn.GroupNorm)) or mod.__class__.__name__.endswith("Norm"):
            for p in mod.parameters(recurse=False):
                no_wd_ids.add(id(p))

    muon_bb: List[nn.Parameter] = []
    muon_new: List[nn.Parameter] = []
    muon_new_qkv: List[nn.Parameter] = []
    adam_w0: List[nn.Parameter] = []
    adam_bb_wd: List[nn.Parameter] = []
    adam_bb_1d: List[nn.Parameter] = []
    adam_text_emb: List[nn.Parameter] = []
    adam_new_wd: List[nn.Parameter] = []
    adam_new_nowd: List[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert not name.startswith("code_predictor."), f"Frozen CodePredictor leaked trainable param: {name}"
        if name == "backbone.emb.weight":
            adam_text_emb.append(p)
            continue

        lname = name.lower()
        is_no_wd = (
            id(p) in no_wd_ids
            or p.squeeze().ndim < 2
            or lname.endswith(".bias")
            or lname.endswith(".att.r_k")
            or "emb" in lname
            or "norm" in lname
            or "anime_spk_delta" in lname
            or "gate" in lname
            or "scale" in lname
        )
        if name.startswith("backbone."):
            if name.endswith(".att.w0"):
                adam_w0.append(p)
            elif is_no_wd or ".ln" in lname:
                adam_bb_1d.append(p)
            elif args.opt_mode == "muon_adamw" and p.ndim == 2 and min(p.shape) >= 32:
                muon_bb.append(p)
            elif p.squeeze().ndim >= 2:
                # Audit Bugfix #4: 2D backbone matrices properly receive weight_decay under `--opt-mode adamw`!
                adam_bb_wd.append(p)
            else:
                adam_bb_1d.append(p)
        else:
            is_head_g0 = "head_g0" in lname
            is_concat_qkv = p.ndim == 2 and p.shape[0] == 3 * p.shape[1] and "in_proj_weight" in lname
            if is_no_wd or ".ln" in lname:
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
        {"params": adam_text_emb, "lr": args.lr_text_emb, "base_lr": args.lr_text_emb, "weight_decay": 0.0},
        {"params": adam_new_wd, "lr": args.lr_adam_new, "base_lr": args.lr_adam_new, "weight_decay": args.weight_decay},
        {"params": adam_new_nowd, "lr": args.lr_adam_new, "base_lr": args.lr_adam_new, "weight_decay": 0.0},
    ]
    ag = [g for g in ag if g["params"]]
    opt_adam = torch.optim.AdamW(ag, betas=(0.9, 0.95), eps=1e-8)
    return opt_muon, opt_adam


# ---------------------------------------------------------------------------
# 2. Bilingual Packed Dataset + `DistributedSampler.set_epoch` Length Bucketing
# ---------------------------------------------------------------------------

def load_ecapa_bank(ecapa_pt: str | Path) -> Dict[str, torch.Tensor]:
    p = Path(ecapa_pt)
    if not p.is_file():
        return {}
    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    out: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        emb = v["embed"] if isinstance(v, dict) else v
        out[k] = F.normalize(emb.float(), dim=-1).to(torch.float16)
    return out


class BilingualTalkerDataset(Dataset):
    """Unified bilingual dataset indexing Foundation `.pt` shards (`emilia_12hz` + `libritts_12hz`),
    Studio `anime8` JSONL, and `anime8_en_cs` teacher hidden+code `.pt` shards.
    """

    def __init__(self, world_tok: RWKVWorldTokenizer) -> None:
        self.world_tok = world_tok
        self.ecapa_chunks: List[torch.Tensor] = []
        self.codes_chunks: List[torch.Tensor] = []
        self.offsets_chunks: List[torch.Tensor] = []
        self.hidden_chunks: List[Optional[torch.Tensor]] = []
        self.text_ids: List[List[int]] = []
        self.ph_ids: List[List[int]] = []
        self.anime_ids: List[int] = []
        self.seq_lens: List[int] = []
        self.locs: List[Tuple[int, int]] = []  # item_idx -> (chunk_id, local_idx)
        self.total_hours: float = 0.0

    def __len__(self) -> int:
        return len(self.locs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        cid, li = self.locs[idx]
        offs = self.offsets_chunks[cid]
        c0, c1 = int(offs[li]), int(offs[li + 1])
        h_chunk = self.hidden_chunks[cid]
        th = h_chunk[c0:c1] if h_chunk is not None else None
        return {
            "ecapa": self.ecapa_chunks[cid][li],
            "text_ids": self.text_ids[idx],
            "ph_ids": self.ph_ids[idx],
            "codes": self.codes_chunks[cid][c0:c1].long(),
            "anime_spk_id": self.anime_ids[idx],
            "teacher_hidden": th,
            "seq_len": self.seq_lens[idx],
        }

    def add_packed_pt_shards(
        self,
        shard_paths: Sequence[str | Path],
        is_anime_teacher: bool = False,
        val_holdout_per_shard: int = 4,
        subsample_ratio: float = 1.0,
        seed: int = 42,
    ) -> List[Dict[str, Any]]:
        """Loads `emilia_12hz`, `libritts_12hz`, or `anime8_en_cs` packed `.pt` shards."""
        val_samples: List[Dict[str, Any]] = []
        rng = random.Random(seed)

        for sp in shard_paths:
            d = torch.load(str(sp), map_location="cpu", weights_only=False)
            n = int(d["n_utts"])
            texts = d["texts"]
            spks = d.get("speakers", [""] * n)
            ecapa = d["ecapa"]
            codes_flat = d["codes_flat"]
            offsets = d["code_offsets"]
            th_flat: Optional[torch.Tensor] = d.get("teacher_hidden_flat")

            hold = min(val_holdout_per_shard, max(0, n // 50))
            for i in range(hold):
                c0, c1 = int(offsets[i]), int(offsets[i + 1])
                if c1 - c0 < 8 or c1 - c0 > 240:
                    continue
                txt = str(texts[i]).strip()
                tids = self.world_tok.encode(txt)[:160]
                pids = text_to_phoneme_ids(txt)
                if len(tids) == 0 or len(pids) < 4 or len(pids) > 400:
                    continue
                aid = (SPEAKER_IDS[spks[i]] + 1) if (is_anime_teacher and spks[i] in SPEAKER_IDS) else 0
                val_samples.append({
                    "ecapa": ecapa[i].clone(),
                    "text_ids": tids,
                    "ph_ids": pids,
                    "codes": codes_flat[c0:c1].clone().long(),
                    "anime_spk_id": aid,
                    "teacher_hidden": th_flat[c0:c1].clone() if th_flat is not None else None,
                    "seq_len": len(tids) + 2 + (c1 - c0),
                })

            cand_indices = list(range(hold, n))
            if 0.0 < subsample_ratio < 1.0:
                rng.shuffle(cand_indices)
                cand_indices = sorted(cand_indices[: max(1, int(len(cand_indices) * subsample_ratio))])

            keep_idx: List[int] = []
            keep_tids: List[List[int]] = []
            keep_pids: List[List[int]] = []
            keep_aids: List[int] = []

            for i in cand_indices:
                c0, c1 = int(offsets[i]), int(offsets[i + 1])
                if c1 - c0 < 8 or c1 - c0 > 240:
                    continue
                txt = str(texts[i]).strip()
                tids = self.world_tok.encode(txt)[:160]
                pids = text_to_phoneme_ids(txt)
                if len(tids) == 0 or len(pids) < 4 or len(pids) > 400:
                    continue
                keep_idx.append(i)
                keep_tids.append(tids)
                keep_pids.append(pids)
                keep_aids.append((SPEAKER_IDS[spks[i]] + 1) if (is_anime_teacher and spks[i] in SPEAKER_IDS) else 0)

            if keep_idx:
                cid = len(self.ecapa_chunks)
                idx_t = torch.tensor(keep_idx, dtype=torch.long)
                sub_ec = ecapa[idx_t].to(torch.float16).contiguous()
                sub_codes: List[torch.Tensor] = []
                sub_hids: List[torch.Tensor] = []
                sub_offs = [0]
                kept_frames = 0
                for li, gi in enumerate(keep_idx):
                    c0, c1 = int(offsets[gi]), int(offsets[gi + 1])
                    T = c1 - c0
                    kept_frames += T
                    sub_codes.append(codes_flat[c0:c1].to(torch.int16))
                    if th_flat is not None:
                        sub_hids.append(th_flat[c0:c1].to(torch.bfloat16))
                    sub_offs.append(sub_offs[-1] + T)
                    self.text_ids.append(keep_tids[li])
                    self.ph_ids.append(keep_pids[li])
                    self.anime_ids.append(keep_aids[li])
                    self.seq_lens.append(len(keep_tids[li]) + 2 + T)
                    self.locs.append((cid, li))

                self.ecapa_chunks.append(sub_ec)
                self.codes_chunks.append(torch.cat(sub_codes, dim=0).contiguous())
                self.offsets_chunks.append(torch.tensor(sub_offs, dtype=torch.int64))
                self.hidden_chunks.append(torch.cat(sub_hids, dim=0).contiguous() if sub_hids else None)
                self.total_hours += (kept_frames / 12.5) / 3600.0
            del d
        return val_samples

    def add_anime_jsonl(
        self,
        jsonl_path: str | Path,
        ecapa_bank: Dict[str, torch.Tensor],
        use_anime_delta: bool = True,
    ) -> int:
        p = Path(jsonl_path)
        if not p.is_file():
            return 0
        ec_list: List[torch.Tensor] = []
        c_list: List[torch.Tensor] = []
        offs = [0]
        tids_list: List[List[int]] = []
        pids_list: List[List[int]] = []
        aids_list: List[int] = []
        kept_frames = 0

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
                txt = str(r.get("text", "")).strip()
                if not codes or not txt or len(codes) < 8 or len(codes) > 240:
                    continue
                tids = self.world_tok.encode(txt)[:160]
                pids = text_to_phoneme_ids(txt)
                if len(tids) == 0 or len(pids) < 4 or len(pids) > 400:
                    continue
                c_t = torch.tensor(codes, dtype=torch.int16)
                T = int(c_t.shape[0])
                ec_list.append(ecapa_bank[spk])
                c_list.append(c_t)
                offs.append(offs[-1] + T)
                tids_list.append(tids)
                pids_list.append(pids)
                aids_list.append((SPEAKER_IDS[spk] + 1) if use_anime_delta else 0)
                kept_frames += T

        if not ec_list:
            return 0
        cid = len(self.ecapa_chunks)
        for li in range(len(ec_list)):
            T = offs[li + 1] - offs[li]
            self.text_ids.append(tids_list[li])
            self.ph_ids.append(pids_list[li])
            self.anime_ids.append(aids_list[li])
            self.seq_lens.append(len(tids_list[li]) + 2 + T)
            self.locs.append((cid, li))
        self.ecapa_chunks.append(torch.stack(ec_list, dim=0).contiguous())
        self.codes_chunks.append(torch.cat(c_list, dim=0).contiguous())
        self.offsets_chunks.append(torch.tensor(offs, dtype=torch.int64))
        self.hidden_chunks.append(None)
        self.total_hours += (kept_frames / 12.5) / 3600.0
        return len(ec_list)


class DistributedLengthBucketBatchSampler:
    """Wraps PyTorch `DistributedSampler` (`set_epoch(ep)` enforced!) with disjoint-pass repeats & length bucketing."""

    def __init__(
        self,
        dataset: BilingualTalkerDataset,
        batch_size: int,
        num_replicas: int,
        rank: int,
        seed: int = 42,
        repeats_per_epoch: int = 1,
        pool_mult: int = 32,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.repeats_per_epoch = max(1, int(repeats_per_epoch))
        self.pool_size = batch_size * pool_mult
        self.seed = seed
        self.epoch = 0
        self.dist_sampler: DistributedSampler = DistributedSampler(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=True,
        )

    def set_epoch(self, epoch: int) -> None:
        """Proper DDP epoch re-seeding (`DistributedSampler.set_epoch`) so every epoch gets fresh cross-rank sharding!"""
        self.epoch = int(epoch)
        self.dist_sampler.set_epoch(self.epoch)

    def __len__(self) -> int:
        per_pass = len(self.dist_sampler) // self.batch_size
        return max(1, per_pass * self.repeats_per_epoch)

    def __iter__(self) -> Iterator[List[int]]:
        all_batches: List[List[int]] = []
        # Run `repeats_per_epoch` disjoint passes with distinct `set_epoch` seeds so a sample never collides with itself!
        for rep_i in range(self.repeats_per_epoch):
            self.dist_sampler.set_epoch(self.epoch * 997 + rep_i)
            indices = list(iter(self.dist_sampler))
            usable = (len(indices) // self.batch_size) * self.batch_size
            indices = indices[:usable]
            pass_batches: List[List[int]] = []
            for p0 in range(0, usable, self.pool_size):
                pool = indices[p0 : min(usable, p0 + self.pool_size)]
                pool.sort(key=lambda idx: self.dataset.seq_lens[idx])
                for b0 in range(0, len(pool), self.batch_size):
                    b = pool[b0 : b0 + self.batch_size]
                    if len(b) == self.batch_size:
                        pass_batches.append(b)
            rng = random.Random(self.seed + self.epoch * 131 + rep_i * 7919 + self.dist_sampler.rank)
            rng.shuffle(pass_batches)
            all_batches.extend(pass_batches)
        return iter(all_batches)


def collate_talker_v4(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "ecapa": torch.stack([x["ecapa"].to(torch.float32) for x in items], dim=0),
        "text_ids": [x["text_ids"] for x in items],
        "ph_ids": [x["ph_ids"] for x in items],
        "codes": [x["codes"].long() for x in items],
        "anime_spk_ids": torch.tensor([int(x["anime_spk_id"]) for x in items], dtype=torch.long),
        "teacher_hiddens": [x["teacher_hidden"] for x in items],
    }


# ---------------------------------------------------------------------------
# 3. Validation & Checkpointing
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_samples(
    model: RWKV7TalkerV4,
    samples: Sequence[Dict[str, Any]],
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    if not samples:
        return {"loss": 0.0, "loss_g0": 0.0, "loss_cp": 0.0, "loss_hidden": 0.0, "loss_g0_kl": 0.0, "acc_g0": 0.0, "text_gain": 0.0}
    model.eval()
    keys = ("loss", "loss_g0", "loss_cp", "loss_hidden", "loss_g0_kl", "acc_g0", "acc_g1", "acc_g2")
    sums = {k: 0.0 for k in keys}
    wrong_g0 = 0.0
    n_b = 0

    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        col = collate_talker_v4(batch)
        ec = col["ecapa"].to(device)
        aids = col["anime_spk_ids"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, m = model(
                ec,
                col["text_ids"],
                col["ph_ids"],
                col["codes"],
                anime_spk_ids=aids,
                teacher_hiddens=col["teacher_hiddens"],
            )
            tids_w = col["text_ids"][1:] + col["text_ids"][:1] if len(batch) > 1 else col["text_ids"]
            pids_w = col["ph_ids"][1:] + col["ph_ids"][:1] if len(batch) > 1 else col["ph_ids"]
            _, mw = model(ec, tids_w, pids_w, col["codes"], anime_spk_ids=aids)
        for k in keys:
            sums[k] += float(m[k])
        wrong_g0 += float(mw["loss_g0"])
        n_b += 1

    out = {k: v / max(1, n_b) for k, v in sums.items()}
    out["text_gain"] = (wrong_g0 / max(1, n_b)) - out["loss_g0"]
    model.train()
    return out


def save_ckpt(
    raw_model: RWKV7TalkerV4,
    cfg: TalkerV4Config,
    path: Path,
    meta: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclude frozen CodePredictor from lightweight delta checkpoint OR save full self-contained BF16 state_dict
    sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in raw_model.state_dict().items()}
    torch.save({"cfg": cfg.__dict__, "meta": meta, "model": sd}, path)
    del sd
    gc.collect()


# ---------------------------------------------------------------------------
# 4. Main 4-GPU DDP Training Loop
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    nas_default = Path(os.environ.get("ALL_RWKV_DATA_ROOT", "./data/rwkv_speech_all_rwkv"))
    bb_default = (
        nas_default / "models/rwkv7-g1d-0.4b-20260210-ctx8192.pth"
        if (nas_default / "models/rwkv7-g1d-0.4b-20260210-ctx8192.pth").is_file()
        else ROOT / "models/rwkv7-g1d-0.4b-20260210-ctx8192.pth"
    )
    qwen_default = (
        nas_default / "models/duplex_opensource/Qwen3-TTS-12Hz-0.6B-Anime8/best"
        if (nas_default / "models/duplex_opensource/Qwen3-TTS-12Hz-0.6B-Anime8/best").is_dir()
        else ROOT / "models/Qwen3-TTS-12Hz-0.6B-Anime8/best"
    )

    ap = argparse.ArgumentParser(description="4-GPU Blackwell DDP Trainer for Bilingual RWKV7TalkerV4")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--backbone-pth", default=str(bb_default))
    ap.add_argument("--qwen-dir", default=str(qwen_default))
    ap.add_argument("--vocab-path", default="")
    ap.add_argument("--ecapa-pt", default=str(ROOT / "models/datasets/anime8_curated/speaker_init_embeds.pt"))
    # Stage 1 Foundation dirs (ZH + EN)
    ap.add_argument("--emilia-dir", default="")
    ap.add_argument("--libritts-dir", default="")
    ap.add_argument("--max-foundation-shards", type=int, default=0)
    # Stage 2 Studio Anime8 ZH + EN/Code-Switch teacher shards + 20% Foundation Replay
    ap.add_argument("--anime-zh-train", default="")
    ap.add_argument("--anime-zh-val", default=str(ROOT / "models/datasets/anime8_curated/val_codes.jsonl"))
    ap.add_argument("--anime-en-cs-dir", default="")
    ap.add_argument("--anime-repeats", type=int, default=4)
    ap.add_argument("--foundation-replay-ratio", type=float, default=0.20)
    ap.add_argument("--anime-spk-drop", type=float, default=0.20)
    # Init & Output
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--out-dir", required=True)
    # Optimization & Schedule
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--opt-mode", choices=["muon_adamw", "adamw"], default="muon_adamw")
    ap.add_argument("--unfreeze-text-emb", action="store_true", help="Fine-tune 65K RWKV World text emb at low LR")
    ap.add_argument("--lr-muon-bb", type=float, default=5.0e-4)
    ap.add_argument("--lr-muon-new", type=float, default=1.0e-3)
    ap.add_argument("--lr-adam-bb", type=float, default=1.5e-4)
    ap.add_argument("--lr-adam-new", type=float, default=3.5e-4)
    ap.add_argument("--lr-text-emb", type=float, default=2.0e-5)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--stable-ratio", type=float, default=0.70)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--grad-spike-factor", type=float, default=5.0)
    ap.add_argument("--grad-spike-abs-max", type=float, default=300.0)
    # Loss & Regularization
    ap.add_argument("--cfg-drop", type=float, default=0.10)
    ap.add_argument("--audio-drop-fine", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--w-g0-ce", type=float, default=1.0)
    ap.add_argument("--w-cp-g1", type=float, default=1.0)
    ap.add_argument("--w-cp-g2", type=float, default=0.8)
    ap.add_argument("--w-hidden", type=float, default=0.15)
    ap.add_argument("--w-g0-kl", type=float, default=0.50)
    ap.add_argument("--kl-temp", type=float, default=2.0)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--cp-chunk-frames", type=int, default=768)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl" if device.type == "cuda" else "gloo",
            timeout=datetime.timedelta(minutes=45),
        )

    def log0(msg: str) -> None:
        if rank == 0:
            print(msg, flush=True)

    # Compile CUDA WKV-7 extension on rank 0 first, then load cached .so on ranks 1..3
    if device.type == "cuda":
        for r in range(world_size):
            if rank == r:
                ext = get_wkv7_cuda_ext()
                if rank == 0:
                    log0(f"[wkv7] CUDA WKV-7 kernel ready={ext is not None} on {torch.cuda.get_device_name(device)}")
            if world_size > 1:
                dist.barrier()

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    world_tok = get_world_tokenizer(args.vocab_path or None)
    ecapa_bank = load_ecapa_bank(args.ecapa_pt)

    ds = BilingualTalkerDataset(world_tok)
    val_pool: List[Dict[str, Any]] = []

    foundation_sub = args.foundation_replay_ratio if args.stage == 2 else 1.0
    for tag, fdir in (("Emilia-ZH", args.emilia_dir), ("LibriTTS-EN", args.libritts_dir)):
        if fdir and Path(fdir).is_dir():
            shards = sorted(glob.glob(str(Path(fdir) / "shard_*.pt")))
            if args.max_foundation_shards > 0:
                shards = shards[: args.max_foundation_shards]
            if shards and foundation_sub > 0.0:
                log0(f"[data] Loading {len(shards)} {tag} shards (ratio={foundation_sub:.2f})...")
                val_pool.extend(
                    ds.add_packed_pt_shards(
                        shards, is_anime_teacher=False, val_holdout_per_shard=4, subsample_ratio=foundation_sub, seed=args.seed
                    )
                )

    if args.anime_zh_train and Path(args.anime_zh_train).is_file():
        n_azh = ds.add_anime_jsonl(args.anime_zh_train, ecapa_bank, use_anime_delta=True)
        log0(f"[data] Loaded {n_azh} Studio Anime8-ZH utterances")

    if args.anime_en_cs_dir and Path(args.anime_en_cs_dir).is_dir():
        t_shards = sorted(glob.glob(str(Path(args.anime_en_cs_dir) / "shard_*.pt")))
        if t_shards:
            log0(f"[data] Loading {len(t_shards)} Anime8 EN/Code-Switch teacher hidden+code shards...")
            val_pool.extend(
                ds.add_packed_pt_shards(
                    t_shards, is_anime_teacher=True, val_holdout_per_shard=6, subsample_ratio=1.0, seed=args.seed
                )
            )

    if rank == 0 and args.anime_zh_val and Path(args.anime_zh_val).is_file():
        val_ds = BilingualTalkerDataset(world_tok)
        val_ds.add_anime_jsonl(args.anime_zh_val, ecapa_bank, use_anime_delta=True)
        for vi in range(len(val_ds)):
            val_pool.append(val_ds[vi])

    if len(ds) < args.batch_size * world_size:
        raise RuntimeError(f"Dataset size ({len(ds)}) smaller than global microbatch ({args.batch_size * world_size})")

    repeats = args.anime_repeats if args.stage == 2 else 1
    batch_sampler = DistributedLengthBucketBatchSampler(
        ds,
        batch_size=args.batch_size,
        num_replicas=world_size,
        rank=rank,
        seed=args.seed,
        repeats_per_epoch=repeats,
    )
    log0(
        f"[data] Ready stage={args.stage}: total_unique={len(ds):,} ({ds.total_hours:.2f}h) | "
        f"batches/ep/rank={len(batch_sampler):,} | val={len(val_pool)}"
    )

    cfg = TalkerV4Config(
        w_g0_ce=args.w_g0_ce,
        w_cp_g1=args.w_cp_g1,
        w_cp_g2=args.w_cp_g2,
        w_hidden=args.w_hidden,
        w_g0_kl=args.w_g0_kl,
        kl_temp=args.kl_temp,
        dropout=args.dropout,
        audio_drop_fine_prob=args.audio_drop_fine,
        cfg_drop_prob=args.cfg_drop,
        freeze_text_emb=(not args.unfreeze_text_emb),
        freeze_rvq0_emb=True,
        qwen_dir=args.qwen_dir,
    )

    # Sequential rank-by-rank GPU model initialization to keep host RAM spike minimal
    raw_model: Optional[RWKV7TalkerV4] = None
    for lr_i in range(world_size):
        if rank == lr_i:
            bb = RWKV7Backbone.from_pretrained_pth(args.backbone_pth, with_lm_head=False)
            raw_model = RWKV7TalkerV4(
                bb, cfg, qwen_dir=args.qwen_dir, load_pretrained_cp=(not bool(args.init_ckpt))
            )
            if args.init_ckpt and Path(args.init_ckpt).is_file():
                ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
                raw_model.load_state_dict(ck["model"], strict=False)
                del ck
                log0(f"[init] Loaded V4 checkpoint from {args.init_ckpt}")
            raw_model = raw_model.to(device=device, dtype=torch.float32)
            raw_model.freeze_studio_code_predictor()
            raw_model.zero_embs()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if world_size > 1:
            dist.barrier()
    assert raw_model is not None

    opt_muon, opt_adam = build_optimizers(raw_model, args)
    if rank == 0:
        n_tr = sum(p.numel() for p in raw_model.parameters() if p.requires_grad) / 1e6
        n_frz = sum(p.numel() for p in raw_model.parameters() if not p.requires_grad) / 1e6
        n_m = sum(p.numel() for g in opt_muon.param_groups for p in g["params"]) / 1e6 if opt_muon else 0.0
        n_a = sum(p.numel() for g in opt_adam.param_groups for p in g["params"]) / 1e6
        log0(
            f"[model] RWKV7TalkerV4 trainable={n_tr:.1f}M (Muon={n_m:.1f}M, AdamW={n_a:.1f}M) | "
            f"frozen={n_frz:.1f}M (CodePredictor+65K emb) | world_size={world_size}"
        )

    model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False)
        if (world_size > 1 and device.type == "cuda")
        else raw_model
    )

    batches_per_ep = len(batch_sampler)
    steps_per_ep = max(1, math.ceil(batches_per_ep / args.grad_accum))
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(1, min(total_steps // 2, int(total_steps * args.warmup_ratio)))
    min_decay = max(1, int(total_steps * max(0.12, 1.0 - args.warmup_ratio - args.stable_ratio)))
    decay_start_step = max(warmup_steps, min(warmup_steps + int(total_steps * args.stable_ratio), max(1, total_steps - min_decay)))

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train_v4_config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")

    global_step = 0
    optimizer_step = 0
    spike_skips = 0
    gnorm_hist: deque = deque(maxlen=32)
    best_val = 1e9
    stable_saved = False
    t_start = time.perf_counter()

    def _eval_and_checkpoint(tag: str) -> None:
        nonlocal best_val
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            vm = evaluate_samples(raw_model, val_pool, batch_size=max(4, args.batch_size), device=device)
            log0(
                f"==> [VAL {tag} opt={optimizer_step}/{total_steps}] loss={vm['loss']:.4f} "
                f"(g0={vm['loss_g0']:.3f} cp={vm['loss_cp']:.3f} hid={vm['loss_hidden']:.3f} kl={vm['loss_g0_kl']:.3f}) "
                f"acc0={vm['acc_g0']:.3f} tg={vm['text_gain']:+.3f} peak={peak_gb:.2f}GiB"
            )
            meta = {"tag": tag, "opt_step": optimizer_step, "global_step": global_step, "val": vm}
            save_ckpt(raw_model, cfg, out_dir / "last.pt", meta)
            if vm["loss"] < best_val:
                best_val = vm["loss"]
                save_ckpt(raw_model, cfg, out_dir / "best.pt", meta)
                log0(f"    [SAVED best.pt] best_val={best_val:.4f}")
        if world_size > 1:
            dist.barrier()

    for ep in range(1, args.epochs + 1):
        # Proper DDP epoch shuffle via DistributedSampler.set_epoch(ep)
        batch_sampler.set_epoch(ep)
        model.train()
        assert not raw_model.code_predictor.training, "Frozen studio CodePredictor must remain in .eval()!"

        if opt_muon:
            opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)

        acc = {"loss": 0.0, "loss_g0": 0.0, "loss_cp": 0.0, "loss_hidden": 0.0, "loss_g0_kl": 0.0, "acc_g0": 0.0}
        n_acc = 0
        ep_t0 = time.perf_counter()

        epoch_batches = list(iter(batch_sampler))
        for bi, batch_indices in enumerate(epoch_batches):
            items = [ds[idx] for idx in batch_indices]
            col = collate_talker_v4(items)
            ec = col["ecapa"].to(device, non_blocking=True)
            aids = col["anime_spk_ids"].to(device, non_blocking=True)
            if args.anime_spk_drop > 0.0:
                drop_m = (aids > 0) & (torch.rand(aids.shape, device=device) < args.anime_spk_drop)
                aids = aids.masked_fill(drop_m, 0)

            win_start = (bi // args.grad_accum) * args.grad_accum
            actual_accum = min(args.grad_accum, len(epoch_batches) - win_start)
            is_sync = ((bi + 1) % args.grad_accum == 0) or (bi + 1 == len(epoch_batches))
            sync_ctx = model.no_sync() if (world_size > 1 and isinstance(model, DDP) and not is_sync) else torch.enable_grad()

            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss, m = model(
                        ec,
                        col["text_ids"],
                        col["ph_ids"],
                        col["codes"],
                        anime_spk_ids=aids,
                        teacher_hiddens=col["teacher_hiddens"],
                        grad_checkpoint=args.grad_ckpt,
                        cp_chunk_frames=args.cp_chunk_frames,
                    )
                (loss / float(actual_accum)).backward()

            for k in acc:
                acc[k] += float(m[k])
            n_acc += 1

            if is_sync:
                global_step += 1
                trainable_params = [p for p in raw_model.parameters() if p.requires_grad and p.grad is not None]
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())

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
                    log0(f"  [SPIKE GUARD] skipped step={global_step} gnorm={gnorm:.2f} (med={med:.2f})")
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

                    if not stable_saved and optimizer_step == decay_start_step and rank == 0:
                        save_ckpt(raw_model, cfg, out_dir / "stable_end.pt", {"opt_step": optimizer_step})
                        stable_saved = True

                if opt_muon:
                    opt_muon.zero_grad(set_to_none=True)
                opt_adam.zero_grad(set_to_none=True)

                if optimizer_step > 0 and optimizer_step % args.log_every == 0:
                    d_n = max(1, n_acc)
                    lr_now = opt_adam.param_groups[0]["lr"]
                    log0(
                        f"[ep {ep}/{args.epochs} opt {optimizer_step}/{total_steps}] "
                        f"loss={acc['loss']/d_n:.4f} g0={acc['loss_g0']/d_n:.3f} cp={acc['loss_cp']/d_n:.3f} "
                        f"hid={acc['loss_hidden']/d_n:.3f} kl={acc['loss_g0_kl']/d_n:.3f} "
                        f"acc0={acc['acc_g0']/d_n:.3f} gn={gnorm:.2f} lr={lr_now:.2e} "
                        f"({(bi+1)/(time.perf_counter()-ep_t0):.1f} it/s)"
                    )
                    acc = {k: 0.0 for k in acc}
                    n_acc = 0

                if args.eval_every > 0 and optimizer_step > 0 and optimizer_step % args.eval_every == 0:
                    _eval_and_checkpoint(f"ep{ep}_s{optimizer_step}")

        _eval_and_checkpoint(f"ep{ep}_end")

    log0(f"[DONE] Training finished in {(time.perf_counter()-t_start)/60.0:.1f}m -> {out_dir}")
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
