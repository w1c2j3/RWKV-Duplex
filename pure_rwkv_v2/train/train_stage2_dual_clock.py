#!/usr/bin/env python3
"""4-GPU DDP BF16 Stage 2 Dual-Clock RWKV-7 2.9B Thinker Trainer.

Features:
  - Uses `RWKV7Backbone.from_blinkdl_pth(..., train_control_tokens_only=True, gradient_checkpointing=True)`
    and `thinker.core.set_stage_trainable_params("s2")`.
  - Single-forward DDP combining Clock-A (SmoothConv 2ch stateful TBPTT + 6-class turn-action head)
    and optional Clock-B (`train_v3_zh.jsonl.gz` context-prefilled `train=True` + `end_target` replay)
    in ONE DDP forward pass per micro-batch (zero double-ready DDP errors!).
  - Synchronizes epoch step count across all ranks via `all_reduce(has_next, MIN)` so no rank ever
    stalls at `dist.barrier()`.
  - Enforces fixed Stage 2 evaluation gate (`evaluate_audio_ablation` 1-to-1 ±2-frame BOS/EOS recall,
    false-speak rate, zero-audio & shuffle-audio ablation) and separates resumable vs promoted checkpoints.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "pure_rwkv_v2")):
    if p not in sys.path:
        sys.path.insert(0, p)

from pure_rwkv_v2.models.dual_clock_thinker import DualClockRWKV7Thinker
from train_py.models.rwkv7_fla import (
    CONTROL_TOKEN_START,
    TOKEN_DUPLEX_SIL,
    RWKV7Backbone,
    RWKV7State,
)
from train_py.models.thinker_duplex import DuplexFusionConfig
from train_py.run_local_hybrid_thinker import RWKVWorldTrieTokenizer
from train_py.train_thinker import all_reduce_sum, check_stage_gate


def setup_ddp() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            return rank, local_rank, world_size, torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="gloo")
        return rank, local_rank, world_size, torch.device("cpu")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, dev


class ShardedSmoothConvDataset:
    """Memory-efficient sharded loader for SmoothConv 12.5Hz FP16 feature + timeline `.npz` shards."""

    def __init__(self, shard_dir: Path, rank: int, world_size: int) -> None:
        all_shards = sorted(shard_dir.glob("*.npz"))
        if not all_shards:
            raise FileNotFoundError(f"No .npz shards found in {shard_dir}")
        if len(all_shards) < world_size:
            raise ValueError(f"{shard_dir}: {len(all_shards)} shards for {world_size} ranks. Use smaller shards or fewer ranks.")
        self.shards = all_shards[rank::world_size]
        self.rank = rank

    def iter_stateful_batches(
        self,
        batch_size: int,
        tbptt_win: int,
        seed: int,
        shuffle: bool = True,
    ):
        rng = random.Random(seed + self.rank * 1009)
        shard_order = list(self.shards)
        if shuffle:
            rng.shuffle(shard_order)

        def _timeline_gen():
            for sp in shard_order:
                z = np.load(sp, allow_pickle=False)
                lens = z["lengths"]
                feats = z["feats"]
                prevs = z["prev_tokens"]
                tgts = z["target_tokens"]
                ws = z["weights"]
                acts = z["actions"]
                offs = np.concatenate([[0], np.cumsum(lens)])
                idxs = list(range(len(lens)))
                if shuffle:
                    rng.shuffle(idxs)
                for i in idxs:
                    a, b = int(offs[i]), int(offs[i + 1])
                    if b - a < 12:
                        continue
                    yield (feats[a:b], prevs[a:b], tgts[a:b], ws[a:b], acts[a:b])

        gen = _timeline_gen()
        lanes: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [None] * batch_size
        pos = [0] * batch_size
        exhausted = False

        while True:
            reset_mask = np.zeros((batch_size,), dtype=bool)
            b_feat = np.zeros((batch_size, tbptt_win, 512), dtype=np.float16)
            b_prev = np.full((batch_size, tbptt_win), TOKEN_DUPLEX_SIL, dtype=np.int64)
            b_tgt = np.full((batch_size, tbptt_win), -100, dtype=np.int64)
            b_w = np.zeros((batch_size, tbptt_win), dtype=np.float32)
            b_act = np.full((batch_size, tbptt_win), -100, dtype=np.int64)
            active = 0

            for b in range(batch_size):
                if lanes[b] is None or pos[b] >= len(lanes[b][2]):
                    if exhausted:
                        lanes[b] = None
                        continue
                    try:
                        lanes[b] = next(gen)
                        pos[b] = 0
                        reset_mask[b] = True
                    except StopIteration:
                        exhausted = True
                        lanes[b] = None
                        continue
                f, pr, tg, ww, ac = lanes[b]  # type: ignore[misc]
                p0 = pos[b]
                p1 = min(len(tg), p0 + tbptt_win)
                L = p1 - p0
                b_feat[b, :L] = f[p0:p1]
                b_prev[b, :L] = pr[p0:p1]
                b_tgt[b, :L] = tg[p0:p1]
                b_w[b, :L] = ww[p0:p1]
                b_act[b, :L] = ac[p0:p1]
                pos[b] = p1
                active += 1

            if active == 0:
                break
            yield reset_mask, b_feat, b_prev, b_tgt, b_w, b_act


def load_v3_text_replay_samples(
    jsonl_gz: Path,
    tok: RWKVWorldTrieTokenizer,
    train_win: int = 256,
    max_prefix_tokens: int = 1024,
    max_rows: int = 4000,
) -> List[Tuple[List[int], List[int], List[int]]]:
    """Loads `train_v3_zh.jsonl.gz` honoring `train` and `end_target` fields.

    Returns a list of `(prefix_ids, win_input_ids, win_target_ids)` where:
      - `prefix_ids` is the preceding context before the trainable window (prefilled via RWKV state).
      - `win_input_ids` / `win_target_ids` have identical length <= `train_win`, with `-100` on
        all `train=False` positions and real targets (including `end_target`) strictly on `train=True`
        segments! Every returned sample is guaranteed to have >= 1 trainable target token.
    """
    samples: List[Tuple[List[int], List[int], List[int]]] = []
    if not jsonl_gz.exists():
        return samples
    with gzip.open(jsonl_gz, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_rows > 0 and idx >= max_rows:
                break
            row = json.loads(line)
            segs = row.get("segments") or []
            full_inp: List[int] = []
            full_tgt: List[int] = []
            for s in segs:
                if not isinstance(s, dict):
                    continue
                txt = str(s.get("text") or "")
                if not txt or txt == "<EOD>":
                    continue
                ids = [t for t in tok.encode(txt) if 0 < t < CONTROL_TOKEN_START]
                if not ids:
                    continue
                is_train = bool(s.get("train", False))
                end_t = s.get("end_target", None)
                start_idx = len(full_inp)
                full_inp.extend(ids)
                # Default: shift-by-1 target is initialized to -100; filled below for train=True
                full_tgt.extend([-100] * len(ids))
                if is_train:
                    # Predict each token in this segment from the preceding token
                    for k in range(len(ids)):
                        pos = start_idx + k
                        if pos > 0:
                            full_tgt[pos - 1] = ids[k]
                    if end_t is not None and 0 <= int(end_t) < CONTROL_TOKEN_START:
                        full_tgt[start_idx + len(ids) - 1] = int(end_t)

            # Locate the first trainable target position
            first_tr = next((i for i, t in enumerate(full_tgt) if t != -100), -1)
            if first_tr < 0:
                continue
            # Keep a small context lead inside the gradient window, prefill earlier context in RWKV state
            win_start = max(0, first_tr - 16)
            win_end = min(len(full_inp), win_start + train_win)
            prefix_start = max(0, win_start - max_prefix_tokens)
            prefix_ids = full_inp[prefix_start:win_start]
            win_inp = full_inp[win_start:win_end]
            win_tgt = full_tgt[win_start:win_end]
            if any(t != -100 for t in win_tgt) and len(win_inp) >= 4:
                samples.append((prefix_ids, win_inp, win_tgt))
    return samples


class Stage2DualClockModule(nn.Module):
    """Single-forward DDP wrapper combining Clock-A duplex + optional Clock-B text replay."""

    def __init__(self, thinker: DualClockRWKV7Thinker) -> None:
        super().__init__()
        self.thinker = thinker
        d = thinker.backbone.dims.d_model
        dt = thinker.backbone.emb.weight.dtype
        self.turn_action_head = nn.Linear(d, 6, bias=True, dtype=dt)
        nn.init.normal_(self.turn_action_head.weight, std=0.02)
        nn.init.zeros_(self.turn_action_head.bias)

    def forward(
        self,
        ear_feat: torch.Tensor,
        prev_text_tokens: torch.Tensor,
        target_text_tokens: torch.Tensor,
        sample_loss_weights: Optional[torch.Tensor] = None,
        target_actions: Optional[torch.Tensor] = None,
        state: Optional[RWKV7State] = None,
        replay_prefix_ids: Optional[torch.Tensor] = None,
        replay_inp_ids: Optional[torch.Tensor] = None,
        replay_tgt_ids: Optional[torch.Tensor] = None,
        replay_weight: float = 0.25,
    ) -> Tuple[torch.Tensor, Dict[str, float], RWKV7State]:
        # 1. Clock A: 12.5 Hz frame-locked duplex + 6-class turn-taking action head
        text_logits, post_ln, next_state, _ = self.thinker.forward_clock_a(
            ear_feat=ear_feat,
            prev_text_tokens=prev_text_tokens,
            prev_tool_tokens=None,
            state=state,
            apply_text_dropout=True,
            force_recurrent_ref=False,
        )
        ce_loss, metrics = self.thinker.core.compute_weighted_loss(
            text_logits, target_text_tokens, sample_loss_weights=sample_loss_weights
        )
        act_loss = torch.zeros((), device=ce_loss.device, dtype=torch.float32)
        if target_actions is not None and bool((target_actions != -100).any()):
            act_logits = self.turn_action_head(post_ln).float()
            act_loss = F.cross_entropy(
                act_logits.reshape(-1, 6),
                target_actions.reshape(-1),
                ignore_index=-100,
            )
        total = ce_loss + 0.15 * act_loss

        # 2. Optional Clock B: lossless zero-audio text replay inside the SAME DDP forward!
        replay_ce_val = 0.0
        if replay_inp_ids is not None and replay_tgt_ids is not None:
            replay_state: Optional[RWKV7State] = None
            if replay_prefix_ids is not None and replay_prefix_ids.shape[1] > 0:
                with torch.no_grad():
                    _, _, replay_state = self.thinker.forward_clock_b_text_replay(
                        replay_prefix_ids, state=None, force_recurrent_ref=False
                    )
                    replay_state = replay_state.detach()
            r_logits, _, _ = self.thinker.forward_clock_b_text_replay(
                replay_inp_ids, state=replay_state, force_recurrent_ref=False
            )
            r_loss = F.cross_entropy(
                r_logits.reshape(-1, r_logits.shape[-1]).float(),
                replay_tgt_ids.reshape(-1),
                ignore_index=-100,
            )
            if torch.isfinite(r_loss):
                total = total + float(replay_weight) * r_loss
                replay_ce_val = float(r_loss.item())

        out_m = {
            "ce_loss": float(ce_loss.item()),
            "speech_ce": float(metrics["speech_token_loss"].item()),
            "action_ce": float(act_loss.item()),
            "replay_ce": replay_ce_val,
        }
        return total, out_m, next_state


def save_stage2_ckpt(
    raw_mod: Stage2DualClockModule,
    out_path: Path,
    epoch: int,
    step: int,
    metrics: Dict[str, float],
    gate_passed: bool,
) -> None:
    trainable = {n for n, p in raw_mod.named_parameters() if p.requires_grad}
    sd = {
        k: v.detach().cpu()
        for k, v in raw_mod.state_dict().items()
        if (
            k in trainable
            or "audio_adapter" in k
            or "fusion_scalars" in k
            or "turn_action_head" in k
            or any(tag in k for tag in ("lora_A", "lora_B", "miss_D", "emb_control", "head_control"))
        )
    }
    bb = raw_mod.thinker.backbone
    # Prefer actual trained `emb_control` / `head_control` parameters when `train_control_tokens_only=True`
    if getattr(bb, "emb_control", None) is not None:
        sd["duplex.emb_control"] = bb.emb_control.detach().float().cpu()
    else:
        sd["duplex.emb_control"] = bb.emb.weight[CONTROL_TOKEN_START:].detach().float().cpu()
    if getattr(bb, "head_control", None) is not None:
        sd["duplex.head_control"] = bb.head_control.detach().float().cpu()
    else:
        sd["duplex.head_control"] = bb.head.weight[CONTROL_TOKEN_START:].detach().float().cpu()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    projection = bb.blocks[0].att.key
    torch.save(
        {
            "peft": {
                "peft_mode": projection.peft_mode,
                "peft_rank": projection.rank,
                "peft_alpha": projection.alpha,
            },
            "format": "pure_rwkv_v2_stage2_dual_clock",
            "epoch": epoch,
            "global_step": step,
            "gate_passed": gate_passed,
            "metrics": metrics,
            "state_dict": sd,
        },
        out_path,
    )


def _collate_replay_batch(
    samples: List[Tuple[List[int], List[int], List[int]]],
    rng: random.Random,
    batch_size: int,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    # Zero is a real token. Group by prefix length so padding never alters recurrent state.
    first = rng.choice(samples)
    max_pref = len(first[0])
    pool = [sample for sample in samples if len(sample[0]) == max_pref]
    chosen = [first] + [rng.choice(pool) for _ in range(batch_size - 1)]
    max_win = max(len(inp) for _, inp, _ in chosen)

    pref_t: Optional[torch.Tensor] = None
    if max_pref > 0:
        pref_t = torch.zeros((batch_size, max_pref), dtype=torch.long, device=device)
        for bi, (p, _, _) in enumerate(chosen):
            if p:
                # Right-align prefix so the final prefix token immediately precedes win_inp[0]
                pref_t[bi, max_pref - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)

    inp_t = torch.zeros((batch_size, max_win), dtype=torch.long, device=device)
    tgt_t = torch.full((batch_size, max_win), -100, dtype=torch.long, device=device)
    for bi, (_, wi, wt) in enumerate(chosen):
        ll = len(wi)
        inp_t[bi, :ll] = torch.tensor(wi, dtype=torch.long, device=device)
        tgt_t[bi, :ll] = torch.tensor(wt, dtype=torch.long, device=device)
    return pref_t, inp_t, tgt_t


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="4-GPU DDP Stage 2 Dual-Clock RWKV-7 2.9B Thinker Trainer")
    ap.add_argument("--base-pth", default=str(REPO_ROOT / "models/rwkv7-g1m-2.9b-20261130-ctx65536.pth"))
    ap.add_argument("--train-dir", default=str(REPO_ROOT / "pure_rwkv_v2/data_packed/smoothconv_sv512/train"))
    ap.add_argument("--val-dir", default=str(REPO_ROOT / "pure_rwkv_v2/data_packed/smoothconv_sv512/val"))
    ap.add_argument("--replay-jsonl-gz", default=str(REPO_ROOT / "dataset_v3/train_v3_zh.jsonl.gz"))
    ap.add_argument("--vocab", default=str(REPO_ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs/stage2_dual_clock_2p9b"))
    ap.add_argument("--peft-mode", choices=["lora", "miss"], default="lora")
    ap.add_argument("--peft-rank", type=int, default=64)
    ap.add_argument("--peft-alpha", type=float, default=128.0)
    ap.add_argument("--batch-size", type=int, default=16, help="Per-GPU stateful TBPTT batch size")
    ap.add_argument("--tbptt-win", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr-adapter", type=float, default=2.5e-4)
    ap.add_argument("--lr-peft", type=float, default=1.0e-4)
    ap.add_argument(
        "--replay-every",
        type=int,
        default=4,
        help="Include Clock-B text replay every N steps (25%% when N=4)",
    )
    ap.add_argument("--val-max-windows", type=int, default=24)
    ap.add_argument("--log-every", type=int, default=10)
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()

    rank, local_rank, world_size, device = setup_ddp()
    is_rocm = bool(getattr(torch.version, "hip", None))
    if device.type == "cuda":
        if is_rocm:
            os.environ.setdefault("HSA_XNACK", "0")
            os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
        else:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    t_init = time.time()
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    backbone = RWKV7Backbone.from_blinkdl_pth(
        args.base_pth,
        peft_mode=args.peft_mode,
        peft_rank=args.peft_rank,
        peft_alpha=args.peft_alpha,
        dtype=model_dtype,
        map_location="cpu",
        train_control_tokens_only=True,
        gradient_checkpointing=(device.type == "cuda"),
    )

    thinker = DualClockRWKV7Thinker(
        backbone=backbone,
        audio_feat_dim=512,
        adapter_hidden_dim=2048,
        fusion_cfg=DuplexFusionConfig(alpha_audio=1.0, beta_text=1.0, gamma_tool=0.5, text_dropout_prob=0.15),
    )
    thinker.core.set_stage_trainable_params("s2")
    raw_mod = Stage2DualClockModule(thinker).to(device)
    ddp_mod: nn.Module = (
        DDP(
            raw_mod,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
        if world_size > 1
        else raw_mod
    )

    adapter_params: List[nn.Parameter] = []
    peft_params: List[nn.Parameter] = []
    for n, p in raw_mod.named_parameters():
        if not p.requires_grad:
            continue
        if "audio_adapter" in n or "turn_action_head" in n or "emb_control" in n or "head_control" in n:
            adapter_params.append(p)
        else:
            peft_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": args.lr_adapter, "weight_decay": 0.01},
            {"params": peft_params, "lr": args.lr_peft, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    train_ds = ShardedSmoothConvDataset(Path(args.train_dir), rank=rank, world_size=world_size)
    val_ds = ShardedSmoothConvDataset(Path(args.val_dir), rank=rank, world_size=world_size)
    tok = RWKVWorldTrieTokenizer(args.vocab)
    replay_samples = load_v3_text_replay_samples(
        Path(args.replay_jsonl_gz), tok, train_win=args.tbptt_win, max_prefix_tokens=1024
    )
    replay_rng = random.Random(20261212 + rank)

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        n_train = sum(p.numel() for p in raw_mod.parameters() if p.requires_grad)
        print(
            f"[Stage2-DualClock] Ready in {time.time() - t_init:.1f}s | "
            f"Backend={'ROCm/HIP' if is_rocm else ('CUDA' if device.type == 'cuda' else 'CPU')} | "
            f"GPUs={world_size} | B/gpu={args.batch_size} T={args.tbptt_win} | trainable={n_train/1e6:.2f}M | "
            f"train_shards={len(train_ds.shards)} val_shards={len(val_ds.shards)} replay_samples={len(replay_samples)}",
            flush=True,
        )

    global_step = 0
    best_resumable_score = -1e9
    best_promoted_score = -1e9
    any_gate_passed = False

    for epoch in range(1, args.epochs + 1):
        ddp_mod.train()
        state = RWKV7State.zeros(
            raw_mod.thinker.backbone.dims, args.batch_size, device=device, dtype=model_dtype
        )
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        t_ep = time.time()
        step_in_ep = 0

        batch_iter = iter(
            train_ds.iter_stateful_batches(args.batch_size, args.tbptt_win, seed=epoch * 100, shuffle=True)
        )
        while True:
            try:
                batch = next(batch_iter)
                has_batch = 1
            except StopIteration:
                batch = None
                has_batch = 0

            # Synchronize step count across all DDP ranks so no rank enters barrier() early!
            if world_size > 1:
                flag = torch.tensor([has_batch], dtype=torch.int32, device=device)
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                if int(flag.item()) == 0:
                    break
            elif has_batch == 0:
                break

            assert batch is not None
            reset_mask, b_feat, b_prev, b_tgt, b_w, b_act = batch
            state.reset_lanes_(torch.from_numpy(reset_mask).to(device=device))
            a_t = torch.from_numpy(b_feat).to(device=device, dtype=model_dtype)
            p_t = torch.from_numpy(b_prev).to(device=device, dtype=torch.long)
            t_t = torch.from_numpy(b_tgt).to(device=device, dtype=torch.long)
            w_t = torch.from_numpy(b_w).to(device=device, dtype=torch.float32)
            ac_t = torch.from_numpy(b_act).to(device=device, dtype=torch.long)

            pref_t: Optional[torch.Tensor] = None
            rinp_t: Optional[torch.Tensor] = None
            rtgt_t: Optional[torch.Tensor] = None
            if replay_samples and args.replay_every > 0 and (step_in_ep % args.replay_every == 0):
                pref_t, rinp_t, rtgt_t = _collate_replay_batch(
                    replay_samples, replay_rng, min(4, args.batch_size), device
                )

            # Single DDP forward combining Clock A + optional Clock B replay!
            loss, m, next_state = ddp_mod(
                ear_feat=a_t,
                prev_text_tokens=p_t,
                target_text_tokens=t_t,
                sample_loss_weights=w_t,
                target_actions=ac_t,
                state=state,
                replay_prefix_ids=pref_t,
                replay_inp_ids=rinp_t,
                replay_tgt_ids=rtgt_t,
                replay_weight=0.25,
            )
            state = next_state.detach()

            (loss / float(args.grad_accum)).backward()
            accum += 1
            step_in_ep += 1

            if accum >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in raw_mod.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1

                if rank == 0 and global_step % args.log_every == 0:
                    dt = max(1e-3, time.time() - t_ep)
                    toks_s = (step_in_ep * args.batch_size * args.tbptt_win * world_size) / dt
                    print(
                        f"[S2 Ep {epoch}/{args.epochs} | Step {global_step}] "
                        f"ce={m['ce_loss']:.4f} sp_ce={m['speech_ce']:.4f} act_ce={m['action_ce']:.4f} "
                        f"rep_ce={m['replay_ce']:.3f} | {toks_s/1000:.1f}k fr/s | {dt:.1f}s",
                        flush=True,
                    )

        if accum > 0:
            # The last group may have fewer microbatches than grad_accum.
            for param in raw_mod.parameters():
                if param.grad is not None:
                    param.grad.mul_(args.grad_accum / accum)
            torch.nn.utils.clip_grad_norm_(
                [p for p in raw_mod.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        if world_size > 1:
            dist.barrier()

        # Validation with fixed 1-to-1 ±2-frame BOS/EOS recall & audio ablation!
        raw_mod.eval()
        val_B = min(8, args.batch_size)
        val_state = RWKV7State.zeros(
            raw_mod.thinker.backbone.dims, val_B, device=device, dtype=model_dtype
        )
        agg: Dict[str, float] = {}
        n_val = 0
        for v_idx, (rmask, vf, vp, vt, vw, _va) in enumerate(
            val_ds.iter_stateful_batches(val_B, args.tbptt_win, seed=42, shuffle=False)
        ):
            if v_idx >= args.val_max_windows:
                break
            val_state.reset_lanes_(torch.from_numpy(rmask).to(device=device))
            a_v = torch.from_numpy(vf).to(device=device, dtype=model_dtype)
            p_v = torch.from_numpy(vp).to(device=device, dtype=torch.long)
            t_v = torch.from_numpy(vt).to(device=device, dtype=torch.long)
            w_v = torch.from_numpy(vw).to(device=device, dtype=torch.float32)

            ab = raw_mod.thinker.core.evaluate_audio_ablation(
                a_v, p_v, t_v, state=val_state, sample_loss_weights=w_v
            )
            with torch.no_grad():
                _, _, val_state, _ = raw_mod.thinker.forward_clock_a(
                    a_v, p_v, state=val_state, apply_text_dropout=False
                )
                val_state = val_state.detach()

            for k, v in ab.items():
                agg[k] = agg.get(k, 0.0) + v
            n_val += 1

        count_keys = {
            "bos_tp", "bos_gt", "bos_pred",
            "eos_tp", "eos_gt", "eos_pred",
            "sil_false_speak", "sil_total",
        }
        # Every rank must reduce the same keys in the same order, even with no local windows.
        mean_keys = {
            "speech_loss_real",
            "speech_loss_zero_audio",
            "delta_loss_zero_nats",
            "delta_loss_shuffle_nats",
            "is_boundary_proxy",
        }
        windows = all_reduce_sum(float(n_val), device, world_size)
        if not windows:
            raise RuntimeError("No validation windows in the supplied shards")
        final_metrics: Dict[str, float] = {}
        for k in sorted(count_keys | mean_keys):
            total = all_reduce_sum(agg.get(k, 0.0), device, world_size)
            final_metrics[k] = total if k in count_keys else total / windows

        bos_gt = final_metrics.get("bos_gt", 0.0)
        bos_tp = final_metrics.get("bos_tp", 0.0)
        bos_pred = final_metrics.get("bos_pred", 0.0)
        eos_gt = final_metrics.get("eos_gt", 0.0)
        eos_tp = final_metrics.get("eos_tp", 0.0)
        eos_pred = final_metrics.get("eos_pred", 0.0)
        sil_tot = final_metrics.get("sil_total", 0.0)
        sil_fp = final_metrics.get("sil_false_speak", 0.0)

        final_metrics["bos_recall_pm160ms"] = (bos_tp / bos_gt) if bos_gt > 0 else float("nan")
        final_metrics["bos_precision_pm160ms"] = (bos_tp / bos_pred) if bos_pred > 0 else 0.0
        final_metrics["eos_recall_pm160ms"] = (eos_tp / eos_gt) if eos_gt > 0 else float("nan")
        final_metrics["eos_precision_pm160ms"] = (eos_tp / eos_pred) if eos_pred > 0 else 0.0
        final_metrics["false_speak_on_sil_rate"] = (sil_fp / sil_tot) if sil_tot > 0 else float("nan")

        gate_ok, gate_msg = check_stage_gate("s2", final_metrics)
        if gate_ok:
            any_gate_passed = True

        if rank == 0:
            print(f"[VAL Ep {epoch}] {'PASS' if gate_ok else 'HOLD'} | {gate_msg}", flush=True)
            print(
                f"[VAL Ep {epoch}] BOS_prec={final_metrics['bos_precision_pm160ms']:.3f} "
                f"EOS_prec={final_metrics['eos_precision_pm160ms']:.3f} "
                f"delta_shuf={final_metrics.get('delta_loss_shuffle_nats', 0.0):.3f} "
                f"speech_loss={final_metrics.get('speech_loss_real', 0.0):.3f}",
                flush=True,
            )
            save_stage2_ckpt(raw_mod, out_dir / "stage2_latest.pth", epoch, global_step, final_metrics, gate_ok)
            score = final_metrics.get("delta_loss_zero_nats", 0.0) - final_metrics.get("speech_loss_real", 0.0)
            if score > best_resumable_score:
                best_resumable_score = score
                save_stage2_ckpt(raw_mod, out_dir / "stage2_best_resumable.pth", epoch, global_step, final_metrics, gate_ok)
            if gate_ok and score > best_promoted_score:
                best_promoted_score = score
                save_stage2_ckpt(raw_mod, out_dir / "stage2_best_promoted.pth", epoch, global_step, final_metrics, True)
            (out_dir / "stage2_gate.json").write_text(
                json.dumps(
                    {
                        "stage": "s2",
                        "epoch": epoch,
                        "global_step": global_step,
                        "any_gate_passed": any_gate_passed,
                        "last_gate_passed": gate_ok,
                        "last_gate_msg": gate_msg,
                        "metrics": {k: (v if math.isfinite(v) else None) for k, v in final_metrics.items()},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    if world_size > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
