"""Zero-dependency Optimizer (`Muon` + `WSD 1-sqrt`) and Bilingual `12.5 Hz` Dataset Helpers for Pure RWKV-7 Talker V5.

Strictly free of `qwen_tts`, `transformers`, or `model_v4` imports so `Rwkv7PureTalkerV5` can be trained
100% from scratch even in environments where external TTS packages are not installed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DistributedSampler

from all_rwkv.talker.g2p_bilingual import text_to_phoneme_ids
from all_rwkv.talker.pure_rwkv_talker import SPEAKER_IDS
from all_rwkv.talker.tokenizer import RWKVWorldTokenizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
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
        defaults = dict(lr=1e-3, weight_decay=0.02, momentum=momentum, ns_steps=ns_steps)
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            beta = group["momentum"]
            ns_steps = group["ns_steps"]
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
    """Unified bilingual `12.5 Hz` `16`-codebook dataset (`emilia_12hz`, `libritts_12hz`, `anime8`)."""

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
        self.locs: List[Tuple[int, int]] = []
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
                    "seq_len": len(tids) + 1 + len(pids) + 2 + (c1 - c0),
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
                    self.seq_lens.append(len(keep_tids[li]) + 1 + len(keep_pids[li]) + 2 + T)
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
            self.seq_lens.append(len(tids_list[li]) + 1 + len(pids_list[li]) + 2 + T)
            self.locs.append((cid, li))
        self.ecapa_chunks.append(torch.stack(ec_list, dim=0).contiguous())
        self.codes_chunks.append(torch.cat(c_list, dim=0).contiguous())
        self.offsets_chunks.append(torch.tensor(offs, dtype=torch.int64))
        self.hidden_chunks.append(None)
        self.total_hours += (kept_frames / 12.5) / 3600.0
        return len(ec_list)


class DistributedLengthBucketBatchSampler:
    """Wraps PyTorch `DistributedSampler` with disjoint-pass repeats & intra-pool length bucketing."""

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
        self.epoch = int(epoch)
        self.dist_sampler.set_epoch(self.epoch)

    def __len__(self) -> int:
        per_pass = len(self.dist_sampler) // self.batch_size
        return max(1, per_pass * self.repeats_per_epoch)

    def __iter__(self) -> Iterator[List[int]]:
        all_batches: List[List[int]] = []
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
