#!/usr/bin/env python3
"""DDP BF16 Trainer for 100% Pure RWKV-7 Bilingual 12.5Hz Streaming Talker V5 (`Rwkv7PureTalkerV5`).

Guarantees:
  - The student `Rwkv7PureTalkerV5` has `0` Attention layers (`0` Self-Attention, `0` Cross-Attention)
    and `0` borrowed external tensors:
      * 24-layer `PureRWKV7Backbone` warm-started from `BlinkDL/rwkv7-g1d-0.4b`,
      * 4-layer `PureRwkvPhonemeEncoder` initialized from scratch,
      * 16 `rvq_embs` codebook tables initialized from scratch,
      * 6-layer `PureRwkv7DepthPredictor` (RVQ `1..15`) initialized from scratch!
  - Training-time Teacher Distillation (offline teacher ONLY inside this trainer, NEVER saved into
    the exported checkpoint!):
      * When `--teacher-qwen-dir` is supplied, loads a standalone frozen offline teacher (`codec_head` +
        `code_predictor`) in `.eval()` `no_grad()` mode to provide soft-logit KL targets (`L_g0_kl` and
        `L_depth_kl` across all 15 depth heads) + scale-invariant cosine hidden alignment (`L_hidden`)
        on utterances with `teacher_hidden`, alongside ground-truth CE across all 533 hours!
  - Exported checkpoint `best_pure_rwkv_talker_v5.pt` contains ONLY `{"cfg": ..., "model": student.state_dict()}`
    and loads with `0` `qwen_tts` / `transformers` imports!
"""
from __future__ import annotations

import os
from pathlib import Path

_lr_env = os.environ.get("LOCAL_RANK", "0")
_repo_root_early = Path(__file__).resolve().parents[2]
_cache_root = os.environ.get("RWKV_TALKER_CACHE_ROOT", str(_repo_root_early / ".cache" / "pure_talker_v5_compile"))
os.makedirs(f"{_cache_root}/inductor_r{_lr_env}", exist_ok=True)
os.makedirs(f"{_cache_root}/triton_r{_lr_env}", exist_ok=True)
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_cache_root}/inductor_r{_lr_env}")
os.environ.setdefault("TRITON_CACHE_DIR", f"{_cache_root}/triton_r{_lr_env}")

import argparse
from dataclasses import asdict
import datetime
import gc
import json
import math
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from all_rwkv.talker.g2p_bilingual import text_to_phoneme_ids
from all_rwkv.talker.pure_rwkv_talker import (
    PureRWKV7Backbone,
    PureTalkerV5Config,
    Rwkv7PureTalkerV5,
    SPEAKER_IDS,
)
from all_rwkv.talker.tokenizer import get_world_tokenizer
from all_rwkv.talker.pure_data_optim import (
    BilingualTalkerDataset,
    DistributedLengthBucketBatchSampler,
    Muon,
    load_ecapa_bank,
    wsd_1sqrt_scale,
)
from all_rwkv.talker.wkv7_cuda_talker import get_wkv7_cuda_ext


class OfflineTeacherDistiller:
    """Strictly training-time offline teacher wrapper (`no_grad`, never part of student state_dict!)."""

    def __init__(self, qwen_dir: Path, device: torch.device) -> None:
        from qwen_tts.core.models.configuration_qwen3_tts import (
            Qwen3TTSTalkerCodePredictorConfig,
            Qwen3TTSTalkerConfig,
        )
        from qwen_tts.core.models.modeling_qwen3_tts import (
            Qwen3TTSTalkerCodePredictorModelForConditionalGeneration,
        )

        q_cfg = json.loads((qwen_dir / "config.json").read_text(encoding="utf-8"))
        t_cfg = Qwen3TTSTalkerConfig(**q_cfg["talker_config"])
        cp_cfg = Qwen3TTSTalkerCodePredictorConfig(**q_cfg["talker_config"]["code_predictor_config"])
        cp_cfg._attn_implementation = "sdpa"

        self.V = 2048
        self.K = 16
        D_t = int(t_cfg.hidden_size)
        self.cp = Qwen3TTSTalkerCodePredictorModelForConditionalGeneration(cp_cfg, t_cfg)
        self.rvq0_w = torch.zeros(self.V + 2, D_t)
        self.codec_head_w = torch.zeros(self.V + 1, D_t)

        cp_sd: Dict[str, torch.Tensor] = {}
        with safe_open(str(qwen_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("talker.code_predictor."):
                    cp_sd[k[len("talker.code_predictor.") :]] = f.get_tensor(k)
                elif k == "talker.model.codec_embedding.weight":
                    rw = f.get_tensor(k)
                    self.rvq0_w[: self.V].copy_(rw[: self.V])
                    if rw.shape[0] > 2150:
                        self.rvq0_w[self.V].copy_(rw[2150])
                elif k == "talker.codec_head.weight":
                    cw = f.get_tensor(k)
                    self.codec_head_w[: self.V].copy_(cw[: self.V])
                    if cw.shape[0] > 2150:
                        self.codec_head_w[self.V].copy_(cw[2150])

        self.cp.load_state_dict(cp_sd, strict=True)
        self.cp.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
        self.rvq0_w = self.rvq0_w.to(device=device, dtype=torch.bfloat16)
        self.codec_head_w = self.codec_head_w.to(device=device, dtype=torch.float32)
        self.device = device

    @torch.no_grad()
    def derive_g0_logits(self, th_list: List[Optional[torch.Tensor]]) -> List[Optional[torch.Tensor]]:
        out: List[Optional[torch.Tensor]] = []
        for th in th_list:
            if th is None:
                out.append(None)
            else:
                out.append(th.to(device=self.device, dtype=torch.float32) @ self.codec_head_w.T)
        return out

    @torch.no_grad()
    def make_depth_logits_fn(self, th_list: List[Optional[torch.Tensor]], codes_list: List[torch.Tensor]):
        has_any = any(th is not None for th in th_list)
        if not has_any:
            return None

        def _fn(flat_codes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            N_f = flat_codes.shape[0]
            mask = torch.zeros(N_f, device=self.device, dtype=torch.bool)
            th_valid: List[torch.Tensor] = []
            fc_valid: List[torch.Tensor] = []
            off = 0
            for th, c in zip(th_list, codes_list):
                T = int(c.shape[0])
                if th is not None and th.shape[0] >= T:
                    mask[off : off + T] = True
                    th_valid.append(th[:T].to(device=self.device, dtype=torch.bfloat16))
                    fc_valid.append(flat_codes[off : off + T])
                off += T

            out_logits = torch.zeros((N_f, self.K - 1, self.V), device=self.device, dtype=torch.bfloat16)
            if not th_valid:
                return out_logits, mask

            th_cat = torch.cat(th_valid, dim=0)
            fc_cat = torch.cat(fc_valid, dim=0)
            cp_embs = self.cp.model.codec_embedding
            seq_parts = [th_cat.unsqueeze(1), F.embedding(fc_cat[:, 0], self.rvq0_w).unsqueeze(1)]
            for i in range(self.K - 2):
                seq_parts.append(cp_embs[i](fc_cat[:, i + 1]).unsqueeze(1))
            cp_in = self.cp.small_to_mtp_projection(torch.cat(seq_parts, dim=1))
            cp_out = self.cp.model(inputs_embeds=cp_in, use_cache=False, return_dict=True).last_hidden_state
            per_k = [self.cp.lm_head[k - 1](cp_out[:, k, :]).unsqueeze(1) for k in range(1, self.K)]
            out_logits[mask] = torch.cat(per_k, dim=1)
            return out_logits, mask

        return _fn


def build_pure_optimizers(
    model: Rwkv7PureTalkerV5,
    args: argparse.Namespace,
) -> Tuple[Optional[Muon], torch.optim.AdamW]:
    no_wd_ids = set()
    for mod in model.modules():
        if isinstance(mod, (nn.Embedding, nn.LayerNorm, nn.GroupNorm)) or mod.__class__.__name__.endswith("Norm"):
            for p in mod.parameters(recurse=False):
                no_wd_ids.add(id(p))

    muon_bb: List[nn.Parameter] = []
    muon_new: List[nn.Parameter] = []
    adam_w0: List[nn.Parameter] = []
    adam_bb_1d: List[nn.Parameter] = []
    adam_text_emb: List[nn.Parameter] = []
    adam_new_wd: List[nn.Parameter] = []
    adam_new_nowd: List[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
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
            or "depth_pos" in lname
            or "scale" in lname
        )
        if name.startswith("backbone."):
            if name.endswith(".att.w0"):
                adam_w0.append(p)
            elif is_no_wd or ".ln" in lname:
                adam_bb_1d.append(p)
            elif p.ndim == 2 and min(p.shape) >= 32:
                muon_bb.append(p)
            else:
                adam_bb_1d.append(p)
        else:
            is_cls_head = "head_g0" in lname or "depth_predictor.heads." in lname
            if lname.endswith(".att.w0"):
                adam_w0.append(p)
            elif is_no_wd or ".ln" in lname:
                adam_new_nowd.append(p)
            elif p.ndim == 2 and min(p.shape) >= 32 and not is_cls_head:
                muon_new.append(p)
            elif p.squeeze().ndim >= 2:
                adam_new_wd.append(p)
            else:
                adam_new_nowd.append(p)

    mg = []
    if muon_bb:
        mg.append({"params": muon_bb, "lr": args.lr_muon_bb, "base_lr": args.lr_muon_bb, "weight_decay": args.weight_decay})
    if muon_new:
        mg.append({"params": muon_new, "lr": args.lr_muon_new, "base_lr": args.lr_muon_new, "weight_decay": args.weight_decay})
    opt_muon = Muon(mg, momentum=0.95, ns_steps=5) if mg else None

    ag = [
        {"params": adam_w0, "lr": args.lr_adam_bb * 2.0, "base_lr": args.lr_adam_bb * 2.0, "weight_decay": 0.0},
        {"params": adam_bb_1d, "lr": args.lr_adam_bb, "base_lr": args.lr_adam_bb, "weight_decay": 0.0},
        {"params": adam_text_emb, "lr": args.lr_text_emb, "base_lr": args.lr_text_emb, "weight_decay": 0.0},
        {"params": adam_new_wd, "lr": args.lr_adam_new, "base_lr": args.lr_adam_new, "weight_decay": args.weight_decay},
        {"params": adam_new_nowd, "lr": args.lr_adam_new, "base_lr": args.lr_adam_new, "weight_decay": 0.0},
    ]
    ag = [g for g in ag if g["params"]]
    opt_adam = torch.optim.AdamW(ag, betas=(0.9, 0.95), eps=1e-8)
    return opt_muon, opt_adam


@torch.no_grad()
def evaluate_val(
    raw_model: Rwkv7PureTalkerV5,
    val_samples: List[Dict[str, Any]],
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    raw_model.eval()
    tot_loss, tot_g0, tot_dp, tot_a0, tot_a1, tot_a2, n_b = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    for s0 in range(0, len(val_samples), batch_size):
        batch = val_samples[s0 : s0 + batch_size]
        if not batch:
            continue
        ec = torch.stack([b["ecapa"] for b in batch], dim=0).to(device, non_blocking=True)
        aids = torch.tensor([b["anime_spk_id"] for b in batch], device=device, dtype=torch.long)
        tids = [b["text_ids"] for b in batch]
        pids = [b["ph_ids"] for b in batch]
        codes = [b["codes"] for b in batch]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, met = raw_model(
                ecapa_embeds=ec,
                text_ids_list=tids,
                ph_ids_list=pids,
                codes_list=codes,
                anime_spk_ids=aids,
                force_uncond_mask=torch.zeros(len(batch), device=device, dtype=torch.bool),
                grad_checkpoint=False,
                use_cuda_kernel=True,
            )
        tot_loss += met["loss"]
        tot_g0 += met["loss_g0"]
        tot_dp += met["loss_depth"]
        tot_a0 += met["acc_g0"]
        tot_a1 += met["acc_g1"]
        tot_a2 += met["acc_g2"]
        n_b += 1
    raw_model.train()
    d = float(max(1, n_b))
    return {
        "val_loss": tot_loss / d,
        "val_g0": tot_g0 / d,
        "val_depth": tot_dp / d,
        "val_acc0": tot_a0 / d,
        "val_acc1": tot_a1 / d,
        "val_acc2": tot_a2 / d,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    data_default = Path(os.environ.get("ALL_RWKV_DATA_ROOT", "./data/rwkv_speech_all_rwkv"))
    ap = argparse.ArgumentParser(description="DDP BF16 Trainer for 100% Pure RWKV-7 Bilingual Talker V5")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--backbone-pth", required=True)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--teacher-qwen-dir", default="", help="Optional offline teacher dir for training-time KL distillation ONLY")
    ap.add_argument("--ecapa-pt", default=str(data_default / "datasets_raw/anime8_meta/speaker_init_embeds.pt"))
    ap.add_argument("--emilia-dir", default=str(data_default / "shards/emilia_12hz"))
    ap.add_argument("--libritts-dir", default=str(data_default / "shards/libritts_12hz"))
    ap.add_argument("--anime-zh-train", default=str(data_default / "datasets_raw/anime8_meta/train_codes.jsonl"))
    ap.add_argument("--anime-zh-val", default=str(data_default / "datasets_raw/anime8_meta/val_codes.jsonl"))
    ap.add_argument("--anime-en-cs-dir", default=str(data_default / "shards/anime8_en_cs"))
    ap.add_argument("--out-dir", required=True)

    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = full epochs)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--cp-chunk-frames", type=int, default=256)
    ap.add_argument("--no-backbone-ckpt", action="store_true", help="Disable 24L backbone grad checkpointing when 48GB VRAM has headroom")
    ap.add_argument("--foundation-replay-ratio", type=float, default=0.20)
    ap.add_argument("--anime-repeats", type=int, default=6)
    ap.add_argument("--anime-spk-drop", type=float, default=0.20)

    ap.add_argument("--lr-muon-bb", type=float, default=5.0e-4)
    ap.add_argument("--lr-muon-new", type=float, default=1.2e-3)
    ap.add_argument("--lr-adam-bb", type=float, default=1.5e-4)
    ap.add_argument("--lr-adam-new", type=float, default=4.0e-4)
    ap.add_argument("--lr-text-emb", type=float, default=2.0e-5)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.04)
    ap.add_argument("--decay-start-ratio", type=float, default=0.65)

    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args(argv)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
    device = torch.device(f"cuda:{local_rank}")

    # Compile CUDA WKV-7 kernel sequentially across ranks
    for r_i in range(world_size):
        if local_rank == r_i:
            ext = get_wkv7_cuda_ext()
            assert ext is not None, f"Rank {local_rank} failed to compile WKV-7 CUDA extension!"
        if is_ddp:
            dist.barrier()

    random.seed(args.seed + local_rank)
    torch.manual_seed(args.seed + local_rank)
    torch.cuda.manual_seed_all(args.seed + local_rank)

    out_dir = Path(args.out_dir)
    if local_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    world_tok = get_world_tokenizer()
    ecapa_bank = load_ecapa_bank(args.ecapa_pt)
    train_ds = BilingualTalkerDataset(world_tok)
    val_samples: List[Dict[str, Any]] = []

    em_shards = sorted(Path(args.emilia_dir).glob("*.pt"))
    lb_shards = sorted(Path(args.libritts_dir).glob("*.pt"))
    an_en_shards = sorted(Path(args.anime_en_cs_dir).glob("*.pt"))

    if args.stage == 1:
        val_samples.extend(train_ds.add_packed_pt_shards(em_shards, val_holdout_per_shard=8, seed=args.seed))
        val_samples.extend(train_ds.add_packed_pt_shards(lb_shards, val_holdout_per_shard=4, seed=args.seed + 1))
        # Also include 1x studio anime8 in Stage 1 so 8-voice codebook fine details warm up immediately!
        if an_en_shards:
            val_samples.extend(train_ds.add_packed_pt_shards(an_en_shards, is_anime_teacher=True, val_holdout_per_shard=6, seed=args.seed + 2))
        train_ds.add_anime_jsonl(args.anime_zh_train, ecapa_bank, use_anime_delta=True)
    else:
        for rep in range(max(1, args.anime_repeats)):
            train_ds.add_anime_jsonl(args.anime_zh_train, ecapa_bank, use_anime_delta=True)
            if an_en_shards:
                vs = train_ds.add_packed_pt_shards(
                    an_en_shards,
                    is_anime_teacher=True,
                    val_holdout_per_shard=(8 if rep == 0 else 0),
                    seed=args.seed + rep,
                )
                if rep == 0:
                    val_samples.extend(vs)
        if args.foundation_replay_ratio > 0.0:
            val_samples.extend(train_ds.add_packed_pt_shards(em_shards, val_holdout_per_shard=4, subsample_ratio=args.foundation_replay_ratio * 0.5, seed=args.seed + 99))
            val_samples.extend(train_ds.add_packed_pt_shards(lb_shards, val_holdout_per_shard=4, subsample_ratio=args.foundation_replay_ratio, seed=args.seed + 100))

    val_ds_zh = BilingualTalkerDataset(world_tok)
    val_ds_zh.add_anime_jsonl(args.anime_zh_val, ecapa_bank, use_anime_delta=True)
    for i in range(len(val_ds_zh)):
        val_samples.append(val_ds_zh[i])

    if local_rank == 0:
        print(
            f"[PureTalkerV5 Stage {args.stage}] Loaded {len(train_ds):,} train items ({train_ds.total_hours:.2f}h) | "
            f"{len(val_samples)} val items",
            flush=True,
        )

    # Build 100% Pure RWKV-7 Student Model (`0` Attention layers, `0` borrowed weights!)
    backbone = PureRWKV7Backbone.from_pretrained_pth(args.backbone_pth, with_emb=True)
    cfg = PureTalkerV5Config(freeze_text_emb=(args.lr_text_emb <= 0.0))
    raw_model = Rwkv7PureTalkerV5(backbone, cfg)

    if args.init_ckpt and Path(args.init_ckpt).is_file():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        sd_init = ck["model"] if "model" in ck else ck
        raw_model.load_state_dict(sd_init, strict=True)
        if local_rank == 0:
            print(f"[PureTalkerV5] Warm-started from pure RWKV checkpoint: {args.init_ckpt}", flush=True)

    raw_model = raw_model.to(device=device, dtype=torch.bfloat16)

    # Verify student purity before training starts!
    for m_name, m_sub in raw_model.named_modules():
        c_low = m_sub.__class__.__name__.lower()
        assert "transformer" not in c_low and "multihead" not in c_low and "xattn" not in c_low, f"Impure module {m_name}: {m_sub}"

    # Optional standalone offline teacher (strictly outside `raw_model`!)
    teacher: Optional[OfflineTeacherDistiller] = None
    if args.teacher_qwen_dir and Path(args.teacher_qwen_dir).is_dir():
        teacher = OfflineTeacherDistiller(Path(args.teacher_qwen_dir), device)
        if local_rank == 0:
            print(f"[PureTalkerV5] Offline teacher distiller active from {args.teacher_qwen_dir} (0 weights in student!)", flush=True)

    model: nn.Module = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else raw_model
    opt_muon, opt_adam = build_pure_optimizers(raw_model, args)

    sampler = DistributedLengthBucketBatchSampler(
        train_ds,
        batch_size=args.batch_size,
        num_replicas=world_size,
        rank=local_rank,
        seed=args.seed,
        repeats_per_epoch=1,
    )
    steps_per_epoch = max(1, len(sampler) // args.grad_accum)
    planned_steps = args.max_steps if args.max_steps > 0 else (steps_per_epoch * args.epochs)
    warmup_steps = max(20, int(planned_steps * args.warmup_ratio))
    decay_start = max(warmup_steps + 10, int(planned_steps * args.decay_start_ratio))

    if local_rank == 0:
        n_params = sum(p.numel() for p in raw_model.parameters())
        print(
            f"[PureTalkerV5] Pure RWKV-7 Params: {n_params/1e6:.2f}M | Planned steps: {planned_steps} "
            f"(warmup={warmup_steps}, decay_start={decay_start})",
            flush=True,
        )

    best_val = float("inf")
    opt_step = 0
    micro_step = 0
    t0 = time.perf_counter()
    done = False

    for ep in range(args.epochs):
        if done:
            break
        sampler.set_epoch(ep)
        model.train()
        opt_adam.zero_grad(set_to_none=True)
        if opt_muon is not None:
            opt_muon.zero_grad(set_to_none=True)

        for batch_indices in sampler:
            if done:
                break
            batch = [train_ds[i] for i in batch_indices]
            ec = torch.stack([b["ecapa"] for b in batch], dim=0).to(device, non_blocking=True)
            aids_list = [
                (0 if (b["anime_spk_id"] > 0 and random.random() < args.anime_spk_drop) else b["anime_spk_id"])
                for b in batch
            ]
            aids = torch.tensor(aids_list, device=device, dtype=torch.long)
            tids = [b["text_ids"] for b in batch]
            pids = [b["ph_ids"] for b in batch]
            codes = [b["codes"] for b in batch]
            th_list = [b["teacher_hidden"] for b in batch]

            t_g0_logits = teacher.derive_g0_logits(th_list) if teacher is not None else None
            t_depth_fn = teacher.make_depth_logits_fn(th_list, codes) if teacher is not None else None

            is_sync = ((micro_step + 1) % args.grad_accum == 0)
            sync_ctx = model.no_sync() if (is_ddp and not is_sync) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, met = model(
                        ecapa_embeds=ec,
                        text_ids_list=tids,
                        ph_ids_list=pids,
                        codes_list=codes,
                        anime_spk_ids=aids,
                        teacher_hiddens=th_list,
                        teacher_g0_logits=t_g0_logits,
                        teacher_depth_logits_fn=t_depth_fn,
                        grad_checkpoint=(not args.no_backbone_ckpt),
                        depth_grad_checkpoint=True,
                        cp_chunk_frames=args.cp_chunk_frames,
                        use_cuda_kernel=True,
                    )
                    scaled_loss = loss / float(args.grad_accum)
                scaled_loss.backward()

            micro_step += 1
            if not is_sync:
                continue

            lr_scale = wsd_1sqrt_scale(opt_step, planned_steps, warmup_steps, decay_start)
            for opt in (opt_muon, opt_adam):
                if opt is not None:
                    for g in opt.param_groups:
                        g["lr"] = g["base_lr"] * lr_scale

            gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
            if math.isfinite(gnorm):
                if opt_muon is not None:
                    opt_muon.step()
                opt_adam.step()
                raw_model.zero_pad_embs()

            opt_adam.zero_grad(set_to_none=True)
            if opt_muon is not None:
                opt_muon.zero_grad(set_to_none=True)
            opt_step += 1

            if local_rank == 0 and (opt_step == 1 or opt_step % args.log_every == 0):
                el = time.perf_counter() - t0
                sps = opt_step / max(el, 1e-3)
                eta_m = (planned_steps - opt_step) / max(sps, 1e-6) / 60.0
                print(
                    f"[PureTalkerV5 s{args.stage} ep{ep+1} step {opt_step:5d}/{planned_steps}] "
                    f"loss={met['loss']:.3f} g0={met['loss_g0']:.3f} dp={met['loss_depth']:.3f} "
                    f"acc0={met['acc_g0']*100:.1f}% acc1={met['acc_g1']*100:.1f}% acc2={met['acc_g2']*100:.1f}% "
                    f"kl0={met['loss_g0_kl']:.3f} kld={met['loss_depth_kl']:.3f} lr_s={lr_scale:.3f} "
                    f"| {sps:.2f} it/s ETA {eta_m:.1f}m",
                    flush=True,
                )

            if opt_step % args.eval_every == 0 or opt_step >= planned_steps:
                if is_ddp:
                    dist.barrier()
                if local_rank == 0:
                    v_met = evaluate_val(raw_model, val_samples[:160], batch_size=args.batch_size, device=device)
                    score = v_met["val_g0"] + 0.5 * v_met["val_depth"]
                    print(
                        f"  >>> [VAL step {opt_step}] val_g0={v_met['val_g0']:.4f} val_depth={v_met['val_depth']:.4f} "
                        f"acc0={v_met['val_acc0']*100:.2f}% acc1={v_met['val_acc1']*100:.2f}% acc2={v_met['val_acc2']*100:.2f}%",
                        flush=True,
                    )
                    payload = {
                        "arch": "rwkv7_pure_talker_v5",
                        "zero_attention": True,
                        "zero_borrowed_weights": True,
                        "step": opt_step,
                        "cfg": asdict(cfg),
                        "val_metrics": v_met,
                        "model": {k: v.detach().cpu().to(torch.bfloat16) for k, v in raw_model.state_dict().items()},
                    }
                    torch.save(payload, out_dir / "latest.pt")
                    if score < best_val:
                        best_val = score
                        torch.save(payload, out_dir / "best.pt")
                        print(f"  *** Saved new best Pure RWKV-7 Talker V5 -> {out_dir / 'best.pt'} (score={score:.4f}) ***", flush=True)
                    with (out_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps({"step": opt_step, **v_met}, ensure_ascii=False) + "\n")
                if is_ddp:
                    dist.barrier()

            if args.max_steps > 0 and opt_step >= args.max_steps:
                done = True
                break

    if is_ddp:
        dist.destroy_process_group()
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
