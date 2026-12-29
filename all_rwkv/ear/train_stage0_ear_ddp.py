"""Stage 0 Bilingual RWKV-7 Causal Ear 4-GPU DDP Online Distillation Trainer (`train_stage0_ear_ddp.py`).

Trains `RwkvCausalEar` (`rwkv7_causal_ear_v1`, 12-layer RWKV-7 0.1B warm-start) against frozen
multilingual `SenseVoiceTeacher` (`<|auto|>` prefix) in BF16 via `torchrun` DDP:
  - Frame-level 1-to-1 `acoustic_512` alignment (Smooth-L1 + Cosine similarity)
  - Causal-ramped `prefix_1024` emotion (`[:512]`) + acoustic event (`[512:]`) distillation
  - Chunked FP32 temperature-scaled (`T=2.0`) 25,055-vocab multilingual CTC KL-divergence
  - Periodic validation across held-out English (`en`), Chinese (`zh`), and ASCEND Code-Switching (`cs`)
    logging `acoustic_cos_sim`, `prefix_cos_sim`, `ctc_token_agreement`, and auto-exporting
    `rwkv7_ear_bilingual.safetensors`.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from .bilingual_audio_dataset import (
    collate_lfr_batch,
    create_ear_train_dataloader,
    discover_bilingual_shards,
    load_heldout_validation_splits,
)
from .export_ear_safetensors import export_ear_to_safetensors
from .model import EarConfig, RwkvCausalEar
from .sensevoice_teacher import SenseVoiceTeacher
from .wkv7_cuda import get_wkv7_cuda_error, get_wkv7_cuda_ext, has_wkv7_cuda


def setup_ddp() -> Tuple[bool, int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        return True, rank, local_rank, world_size, torch.device("cuda", local_rank)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    return False, 0, 0, 1, device


def cleanup_ddp(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


def _levenshtein_int(a: List[int], b: List[int]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def compute_ear_distillation_loss(
    ear: nn.Module,
    ear_ac: torch.Tensor,          # [B, T, 512]
    ear_pref: torch.Tensor,        # [B, T, 1024]
    sv_ac: torch.Tensor,           # [B, T, 512]
    sv_pref: torch.Tensor,         # [B, 1024]
    sv_ctc_logits: torch.Tensor,   # [B, T, 25055]
    lengths: torch.Tensor,         # [B]
    ctc_temp: float = 1.0,
    w_acoustic: float = 1.0,
    w_prefix: float = 0.5,
    w_ctc: float = 0.4,
    w_ctc_seq: float = 1.5,
    causal_lag: int = 3,
    nonblank_weight: float = 8.0,
    ctc_chunk_frames: int = 512,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute causal-lagged acoustic + causal-ramped prefix + alignment-free CTC + sharp CTC KL loss."""
    raw_ear: RwkvCausalEar = ear.module if hasattr(ear, "module") else ear  # type: ignore[assignment]
    device = ear_ac.device
    B, T, _ = ear_ac.shape
    lens = lengths.to(device=device, dtype=torch.long).clamp(min=1, max=T)

    t_idx = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
    valid_mask = t_idx < lens.unsqueeze(1)               # [B, T] bool
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        zero = ear_ac.sum() * 0.0
        return zero, {
            "loss_total": 0.0,
            "loss_ac": 0.0,
            "loss_pref": 0.0,
            "loss_ctc": 0.0,
            "loss_ctc_seq": 0.0,
            "acoustic_cos_sim": 0.0,
            "prefix_cos_sim": 0.0,
            "ctc_token_agreement": 0.0,
        }

    # 1. Causal-lagged Acoustic 512-dim distillation (`ear_ac[t + lag]` <-> bidirectional `sv_ac[t]`)
    lag = max(0, int(causal_lag))
    if lag > 0 and T > lag:
        lag_lens = (lens - lag).clamp_min(0)
        t_lag = torch.arange(T - lag, device=device).unsqueeze(0)
        lag_mask = t_lag < lag_lens.unsqueeze(1)
        if bool(lag_mask.any()):
            ea_v = ear_ac[:, lag:, :][lag_mask].to(torch.float32)
            sa_v = sv_ac[:, : T - lag, :][lag_mask].to(torch.float32)
            sv_logits_v = sv_ctc_logits[:, : T - lag, :][lag_mask]
        else:
            ea_v = ear_ac[valid_mask].to(torch.float32)
            sa_v = sv_ac[valid_mask].to(torch.float32)
            sv_logits_v = sv_ctc_logits[valid_mask]
    else:
        ea_v = ear_ac[valid_mask].to(torch.float32)
        sa_v = sv_ac[valid_mask].to(torch.float32)
        sv_logits_v = sv_ctc_logits[valid_mask]

    n_ac_valid = int(ea_v.shape[0])
    ac_l1 = F.smooth_l1_loss(ea_v, sa_v, beta=0.5)
    ac_cos = F.cosine_similarity(ea_v, sa_v, dim=-1, eps=1e-8)
    loss_ac = ac_l1 + (1.0 - ac_cos.mean())

    # 2. Prefix 1024-dim ([emotion_512, event_512]) causal-ramped distillation
    ramp = (0.25 + 0.75 * (t_idx.to(torch.float32) + 1.0) / lens.unsqueeze(1).to(torch.float32))
    w_t = ramp[valid_mask]  # [N_valid]
    w_t = w_t / w_t.sum().clamp_min(1e-8)

    ep_v = ear_pref[valid_mask].to(torch.float32)  # [N_valid, 1024]
    sp_exp = sv_pref.to(torch.float32).unsqueeze(1).expand(B, T, -1)[valid_mask]  # [N_valid, 1024]

    pref_l1_per = F.smooth_l1_loss(ep_v, sp_exp, beta=0.5, reduction="none").mean(dim=-1)
    emo_cos = F.cosine_similarity(ep_v[:, :512], sp_exp[:, :512], dim=-1, eps=1e-8)
    evt_cos = F.cosine_similarity(ep_v[:, 512:], sp_exp[:, 512:], dim=-1, eps=1e-8)
    pref_cos_per = 0.5 * (emo_cos + evt_cos)
    loss_pref = (w_t * (pref_l1_per + (1.0 - pref_cos_per))).sum()

    # 3. Causal-lagged Sharp Multilingual 25,055-vocab CTC KL-Divergence (T = 1.0, active spikes weighted)
    loss_ctc = ear_ac.new_zeros((), dtype=torch.float32)
    loss_ctc_seq = ear_ac.new_zeros((), dtype=torch.float32)
    agree_cnt = 0
    if raw_ear.aux_ctc_head is not None and (w_ctc > 0.0 or w_ctc_seq > 0.0):
        ctc_w = raw_ear.aux_ctc_head.weight
        ctc_b = raw_ear.aux_ctc_head.bias

        if w_ctc > 0.0 and n_ac_valid > 0:
            inv_T = 1.0 / float(ctc_temp)
            T_sq = float(ctc_temp * ctc_temp)
            kl_num = ear_ac.new_zeros((), dtype=torch.float32)
            kl_den = 0.0
            for s in range(0, n_ac_valid, ctc_chunk_frames):
                e = min(n_ac_valid, s + ctc_chunk_frames)
                ac_chunk = ea_v[s:e].to(ctc_w.dtype)
                st_logits = F.linear(ac_chunk, ctc_w, ctc_b).to(torch.float32)
                te_logits = sv_logits_v[s:e].to(torch.float32)

                with torch.no_grad():
                    te_ids = te_logits.argmax(dim=-1)
                    st_ids = st_logits.argmax(dim=-1)
                    agree_cnt += int((st_ids == te_ids).sum().item())
                    frame_w = torch.where(te_ids != 0, float(nonblank_weight), 1.0)
                    p_te = F.softmax(te_logits * inv_T, dim=-1)

                log_p_st = F.log_softmax(st_logits * inv_T, dim=-1)
                kl_per = F.kl_div(log_p_st, p_te, reduction="none").sum(dim=-1) * T_sq
                kl_num = kl_num + (kl_per * frame_w).sum()
                kl_den += float(frame_w.sum().item())

            loss_ctc = kl_num / max(1.0, kl_den)

        # 4. Alignment-Free Multilingual Sequence CTCLoss through frozen SenseVoice CTC head!
        # Lets causal RWKV-7 emit every BPE subword/syllable at its true causal completion point!
        if w_ctc_seq > 0.0:
            with torch.no_grad():
                seqs = SenseVoiceTeacher.collapse_ctc_ids(sv_ctc_logits, lens)
                keep_b: List[int] = []
                flat_tgts: List[int] = []
                tgt_lens_list: List[int] = []
                in_lens_list: List[int] = []
                lens_cpu = lens.detach().cpu().tolist()
                for b_i, seq in enumerate(seqs):
                    L_b = int(lens_cpu[b_i])
                    if len(seq) >= 1 and (2 * len(seq) + 1) <= L_b:
                        keep_b.append(b_i)
                        flat_tgts.extend(seq)
                        tgt_lens_list.append(len(seq))
                        in_lens_list.append(L_b)
            if keep_b:
                ac_sub = ear_ac[keep_b].to(ctc_w.dtype)  # [B_k, T, 512]
                full_logits = F.linear(ac_sub, ctc_w, ctc_b).to(torch.float32)
                log_probs_t = F.log_softmax(full_logits, dim=-1).transpose(0, 1).contiguous()  # [T, B_k, V]
                targets_1d = torch.tensor(flat_tgts, dtype=torch.long, device=device)
                in_lens_t = torch.tensor(in_lens_list, dtype=torch.long, device=device)
                tgt_lens_t = torch.tensor(tgt_lens_list, dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    ctc_sum = F.ctc_loss(
                        log_probs_t,
                        targets_1d,
                        in_lens_t,
                        tgt_lens_t,
                        blank=0,
                        reduction="sum",
                        zero_infinity=True,
                    )
                    loss_ctc_seq = ctc_sum / in_lens_t.sum().to(torch.float32).clamp_min(1.0)

    total = w_acoustic * loss_ac + w_prefix * loss_pref + w_ctc * loss_ctc + w_ctc_seq * loss_ctc_seq

    with torch.no_grad():
        # Final-frame prefix cosine similarity per utterance
        last_idx = (lens - 1).clamp_min(0)
        b_arange = torch.arange(B, device=device)
        ep_last = ear_pref[b_arange, last_idx].to(torch.float32)
        sp_f = sv_pref.to(torch.float32)
        last_pref_cos = 0.5 * (
            F.cosine_similarity(ep_last[:, :512], sp_f[:, :512], dim=-1, eps=1e-8).mean().item()
            + F.cosine_similarity(ep_last[:, 512:], sp_f[:, 512:], dim=-1, eps=1e-8).mean().item()
        )

    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_ac": float(loss_ac.detach().item()),
        "loss_pref": float(loss_pref.detach().item()),
        "loss_ctc": float(loss_ctc.detach().item()),
        "loss_ctc_seq": float(loss_ctc_seq.detach().item()),
        "acoustic_cos_sim": float(ac_cos.detach().mean().item()),
        "prefix_cos_sim": float(last_pref_cos),
        "ctc_token_agreement": float(agree_cnt / max(1, n_ac_valid)),
    }
    return total, metrics


@torch.no_grad()
def evaluate_validation_splits(
    ear: nn.Module,
    teacher: SenseVoiceTeacher,
    val_splits: Dict[str, List[Dict[str, Any]]],
    device: torch.device,
    batch_size: int = 8,
    rank: int = 0,
    world_size: int = 1,
    is_ddp: bool = False,
    causal_lag: int = 2,
) -> Dict[str, Dict[str, float]]:
    """Run distributed held-out validation across clean (`en`, `zh`, `cs`) and noisy-overlap (`*_noisy`) splits."""
    raw_ear: RwkvCausalEar = ear.module if hasattr(ear, "module") else ear  # type: ignore[assignment]
    was_training = raw_ear.training
    raw_ear.eval()

    results: Dict[str, Dict[str, float]] = {}
    active_splits: List[str] = []

    for split_name, items in val_splits.items():
        if not items:
            continue
        active_splits.append(split_name)
        my_items = items[rank::world_size]

        # [ac_cos_sum, n_frames, pref_cos_sum, n_utts, ctc_agree_sum, ctc_nb_agree, ctc_nb_tot, seq_edits, seq_ref_toks]
        stats = torch.zeros(9, dtype=torch.float64, device=device)

        for s in range(0, len(my_items), batch_size):
            batch = collate_lfr_batch(my_items[s : s + batch_size])
            lfr = batch["lfr_560"].to(device=device, non_blocking=True)
            lfr_clean = batch["lfr_clean_560"].to(device=device, non_blocking=True)
            lens = batch["lengths"].to(device=device, non_blocking=True)
            B, T, _ = lfr.shape
            if B == 0 or T == 0:
                continue

            sv_ac, sv_pref, sv_ctc = teacher(lfr_clean, lfr_lengths=lens)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if raw_ear.aux_ctc_head is not None:
                    ear_ac, ear_pref, ear_ctc = raw_ear(lfr, return_ctc=True)
                else:
                    ear_ac, ear_pref = raw_ear(lfr, return_ctc=False)
                    ear_ctc = None

            lag = min(max(0, int(causal_lag)), max(0, T - 1))
            if lag > 0:
                lag_lens = (lens - lag).clamp_min(0)
                valid_mask = torch.arange(T - lag, device=device).unsqueeze(0) < lag_lens.unsqueeze(1)
                ea_eval = ear_ac[:, lag:, :]
                sa_eval = sv_ac[:, : T - lag, :]
                ec_eval = ear_ctc[:, lag:, :] if ear_ctc is not None else None
                sc_eval = sv_ctc[:, : T - lag, :]
            else:
                valid_mask = torch.arange(T, device=device).unsqueeze(0) < lens.unsqueeze(1)
                ea_eval, sa_eval, ec_eval, sc_eval = ear_ac, sv_ac, ear_ctc, sv_ctc

            n_f = int(valid_mask.sum().item())
            if n_f > 0:
                ac_cos = F.cosine_similarity(
                    ea_eval[valid_mask].float(), sa_eval[valid_mask].float(), dim=-1, eps=1e-8
                )
                stats[0] += float(ac_cos.sum().item())
                stats[1] += float(n_f)

                if ec_eval is not None:
                    st_ids = ec_eval[valid_mask].argmax(dim=-1)
                    te_ids = sc_eval[valid_mask].argmax(dim=-1)
                    stats[4] += float((st_ids == te_ids).sum().item())
                    nb_mask = te_ids != 0
                    nb_tot = int(nb_mask.sum().item())
                    if nb_tot > 0:
                        stats[5] += float((st_ids[nb_mask] == te_ids[nb_mask]).sum().item())
                        stats[6] += float(nb_tot)

            if ear_ctc is not None:
                te_seqs = SenseVoiceTeacher.collapse_ctc_ids(sv_ctc, lens)
                st_seqs = SenseVoiceTeacher.collapse_ctc_ids(ear_ctc, lens)
                for ts, ss in zip(te_seqs, st_seqs):
                    if ts:
                        stats[7] += float(_levenshtein_int(ts, ss))
                        stats[8] += float(len(ts))

            last_idx = (lens - 1).clamp_min(0)
            b_idx = torch.arange(B, device=device)
            ep_last = ear_pref[b_idx, last_idx].float()
            sp_f = sv_pref.float()
            p_cos = 0.5 * (
                F.cosine_similarity(ep_last[:, :512], sp_f[:, :512], dim=-1, eps=1e-8)
                + F.cosine_similarity(ep_last[:, 512:], sp_f[:, 512:], dim=-1, eps=1e-8)
            )
            stats[2] += float(p_cos.sum().item())
            stats[3] += float(B)

        if is_ddp and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        n_frames = max(1.0, float(stats[1].item()))
        n_utts = max(1.0, float(stats[3].item()))
        nb_tot = max(1.0, float(stats[6].item()))
        seq_ref = max(1.0, float(stats[8].item()))
        ctc_seq_acc = max(0.0, 1.0 - float(stats[7].item()) / seq_ref) if stats[8].item() > 0 else 0.0
        results[split_name] = {
            "acoustic_cos_sim": float(stats[0].item() / n_frames),
            "prefix_cos_sim": float(stats[2].item() / n_utts),
            "ctc_token_agreement": float(stats[4].item() / n_frames),
            "ctc_nonblank_agreement": float(stats[5].item() / nb_tot) if stats[6].item() > 0 else 0.0,
            "ctc_seq_acc": ctc_seq_acc,
            "num_utts": float(stats[3].item()),
            "num_frames": float(stats[1].item()),
        }

    if active_splits:
        results["macro_avg"] = {
            "acoustic_cos_sim": sum(results[k]["acoustic_cos_sim"] for k in active_splits) / len(active_splits),
            "prefix_cos_sim": sum(results[k]["prefix_cos_sim"] for k in active_splits) / len(active_splits),
            "ctc_token_agreement": sum(results[k]["ctc_token_agreement"] for k in active_splits) / len(active_splits),
            "ctc_nonblank_agreement": sum(results[k]["ctc_nonblank_agreement"] for k in active_splits) / len(active_splits),
            "ctc_seq_acc": sum(results[k]["ctc_seq_acc"] for k in active_splits) / len(active_splits),
        }

    if was_training:
        raw_ear.train()
    return results


def build_optimizer(
    ear: RwkvCausalEar,
    lr: float,
    weight_decay: float,
    head_lr_mult: float = 2.0,
) -> torch.optim.AdamW:
    """Build AdamW separating decayed 2D weights, non-decayed 1D norms/RWKV shifts, and new stem/head params."""
    backbone_decay: List[nn.Parameter] = []
    backbone_nodecay: List[nn.Parameter] = []
    new_decay: List[nn.Parameter] = []
    new_nodecay: List[nn.Parameter] = []

    for name, p in ear.named_parameters():
        if not p.requires_grad:
            continue
        is_new = name.startswith(("stem.", "head_acoustic.", "head_prefix."))
        use_wd = p.dim() >= 2 and not any(k in name for k in ("ln0", "ln1", "ln2", "ln_x", "ln_out", "r_k"))
        if is_new:
            (new_decay if use_wd else new_nodecay).append(p)
        else:
            (backbone_decay if use_wd else backbone_nodecay).append(p)

    groups = [
        {"params": backbone_decay, "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay},
        {"params": backbone_nodecay, "lr": lr, "lr_mult": 1.0, "weight_decay": 0.0},
        {"params": new_decay, "lr": lr * head_lr_mult, "lr_mult": head_lr_mult, "weight_decay": weight_decay},
        {"params": new_nodecay, "lr": lr * head_lr_mult, "lr_mult": head_lr_mult, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.98), eps=1e-8)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return base_lr * min_lr_ratio
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 0 Bilingual RWKV-7 Causal Ear 4-GPU DDP Trainer")
    ap.add_argument("--data-root", type=str, required=True, help="Root of downloaded bilingual datasets")
    ap.add_argument(
        "--rwkv7-pth",
        type=str,
        default="models/rwkv7-g1d-0.1b-20260129-ctx8192.pth",
        help="Path to pretrained RWKV-7 0.1B checkpoint for 12-layer warm-start",
    )
    ap.add_argument(
        "--sensevoice-safetensors",
        type=str,
        default="models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors",
        help="Path to SenseVoice encoder 512 safetensors",
    )
    ap.add_argument(
        "--sensevoice-small-pt",
        type=str,
        default="",
        help="Optional path to FunAudioLLM/SenseVoiceSmall/model.pt for <|auto|> language-neutral prefix",
    )
    ap.add_argument("--out-dir", type=str, default="checkpoints/stage0_ear_bilingual", help="Output checkpoint dir")
    ap.add_argument("--export-name", type=str, default="rwkv7_ear_bilingual.safetensors")
    ap.add_argument("--resume", type=str, default="", help="Optional .pt or .safetensors checkpoint to resume")
    ap.add_argument(
        "--vocoder-wav-dirs",
        type=str,
        default="",
        help="Optional comma-separated directories of neural-vocoder .wav files for vocoder-aware distillation",
    )

    ap.add_argument("--batch-size", type=int, default=8, help="Per-GPU batch size")
    ap.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation micro-steps")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader CPU workers per GPU")
    ap.add_argument("--max-steps", type=int, default=20000, help="Total optimizer update steps")
    ap.add_argument("--warmup-steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head-lr-mult", type=float, default=2.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)

    ap.add_argument("--min-dur", type=float, default=0.6)
    ap.add_argument("--max-dur", type=float, default=12.0)
    ap.add_argument("--ctc-temp", type=float, default=1.0)
    ap.add_argument("--w-acoustic", type=float, default=1.0)
    ap.add_argument("--w-prefix", type=float, default=0.5)
    ap.add_argument("--w-ctc", type=float, default=0.4)
    ap.add_argument("--w-ctc-seq", type=float, default=1.5)
    ap.add_argument("--causal-lag", type=int, default=3)
    ap.add_argument("--nonblank-weight", type=float, default=8.0)
    ap.add_argument("--reset-schedule", action="store_true", help="Load weights from --resume but start a fresh LR schedule from step 0")
    ap.add_argument("--train-ctc-head", action="store_true", help="Unfreeze aux_ctc_head (default: frozen to SenseVoice CTC space)")
    ap.add_argument("--grad-checkpoint", action="store_true")

    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--val-samples-per-split", type=int, default=96)
    ap.add_argument("--seed", type=int, default=2026)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    is_ddp, rank, local_rank, world_size, device = setup_ddp()
    torch.manual_seed(args.seed + rank)

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-compile JIT CUDA WKV-7 kernel on local_rank 0 first so sibling ranks load cached .so cleanly
    if device.type == "cuda":
        if local_rank == 0:
            get_wkv7_cuda_ext()
        if is_ddp:
            dist.barrier()
        if local_rank != 0:
            get_wkv7_cuda_ext()
        if rank == 0:
            print(
                f"[stage0_ear] CUDA WKV-7 kernel ready={has_wkv7_cuda()} "
                f"(world_size={world_size}, device={torch.cuda.get_device_name(device)})",
                flush=True,
            )
            if not has_wkv7_cuda():
                print(f"[stage0_ear] WARNING: fallback WKV-7 active ({get_wkv7_cuda_error()})", flush=True)

    # Auto-detect SenseVoiceSmall/model.pt next to --data-root/../models/SenseVoiceSmall/model.pt if not passed
    sv_pt: Optional[Path] = Path(args.sensevoice_small_pt) if args.sensevoice_small_pt else None
    if sv_pt is None or not sv_pt.exists():
        cand = Path(args.data_root).resolve().parent / "models" / "SenseVoiceSmall" / "model.pt"
        if cand.is_file():
            sv_pt = cand

    teacher = SenseVoiceTeacher(
        safetensors_path=args.sensevoice_safetensors,
        sensevoice_small_pt_path=sv_pt,
        device=device,
        dtype=torch.bfloat16,
    )
    if rank == 0:
        print(
            f"[stage0_ear] Loaded SenseVoiceTeacher (auto_lang_prefix={teacher.used_auto_lang_prefix}, "
            f"xscale={teacher.xscale:.4f})",
            flush=True,
        )

    # Build & warm-start RwkvCausalEar (auto-detects 0.1B 12L-768D or 0.4B 24L-1024D from --rwkv7-pth!)
    ear_cfg = EarConfig.from_rwkv7_pth(args.rwkv7_pth, with_ctc_head=True)
    ear = RwkvCausalEar(ear_cfg, frontend=teacher.frontend)
    warm_stats = ear.warm_start_from_rwkv7_pth(
        args.rwkv7_pth,
        sensevoice_safetensors_path=args.sensevoice_safetensors,
    )
    if not args.train_ctc_head and ear.aux_ctc_head is not None:
        ear.aux_ctc_head.requires_grad_(False)
    ear.to(device)

    if rank == 0:
        n_trainable = sum(p.numel() for p in ear.parameters() if p.requires_grad)
        print(
            f"[stage0_ear] Warm-started RwkvCausalEar from {args.rwkv7_pth} ({warm_stats}) | "
            f"trainable_params={n_trainable / 1e6:.2f}M",
            flush=True,
        )

    optimizer = build_optimizer(
        ear,
        lr=args.lr,
        weight_decay=args.weight_decay,
        head_lr_mult=args.head_lr_mult,
    )

    start_step = 0
    best_score = -1e9
    if args.resume and Path(args.resume).is_file():
        res_path = Path(args.resume)
        if res_path.suffix == ".safetensors":
            import safetensors.torch

            raw_sd = safetensors.torch.load_file(str(res_path))
            ckpt = None
        else:
            ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
            raw_sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        clean_sd: Dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            nk = k[7:] if k.startswith("module.") else k
            if nk == "ear.arch_version":
                continue
            if nk == "ctc.weight":
                nk = "aux_ctc_head.weight"
            elif nk == "ctc.bias":
                nk = "aux_ctc_head.bias"
            clean_sd[nk] = v
        ear.load_state_dict(clean_sd, strict=False)
        if not args.reset_schedule and isinstance(ckpt, dict):
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt.get("step", 0))
            best_score = float(ckpt.get("best_score", -1e9))
        if rank == 0:
            print(
                f"[stage0_ear] Resumed weights from {args.resume} (reset_schedule={args.reset_schedule}, "
                f"start_step={start_step}, best_score={best_score:.4f})",
                flush=True,
            )

    ddp_ear: nn.Module = (
        DDP(ear, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if is_ddp and device.type == "cuda"
        else ear
    )

    # Dataset discovery + held-out EN/ZH/CS validation splits
    extra_vocoder_dirs = [p.strip() for p in args.vocoder_wav_dirs.split(",") if p.strip()]
    train_shards, val_shard_map = discover_bilingual_shards(args.data_root, extra_wav_dirs=extra_vocoder_dirs)
    if not train_shards:
        raise RuntimeError(f"No audio shards discovered under --data-root={args.data_root}")

    val_splits = load_heldout_validation_splits(
        val_shard_map,
        frontend=teacher.frontend,
        max_samples_per_split=args.val_samples_per_split,
        min_duration_sec=args.min_dur,
        max_duration_sec=args.max_dur,
    )
    if rank == 0:
        by_src: Dict[str, int] = {}
        for s in train_shards:
            by_src[f"{s.source}({s.lang})"] = by_src.get(f"{s.source}({s.lang})", 0) + 1
        val_cnts = {k: len(v) for k, v in val_splits.items()}
        print(f"[stage0_ear] Train shards: {by_src} | Held-out val utterances: {val_cnts}", flush=True)

    _, train_loader = create_ear_train_dataloader(
        train_shards=train_shards,
        frontend=teacher.frontend,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        rank=rank,
        world_size=world_size,
        min_duration_sec=args.min_dur,
        max_duration_sec=args.max_dur,
        augment=True,
        seed=args.seed,
    )
    train_iter = iter(train_loader)

    metrics_log_path = out_dir / "train_metrics.jsonl"
    ddp_ear.train()
    t0 = time.time()
    running: Dict[str, float] = {}
    running_n = 0

    for step in range(start_step, args.max_steps):
        cur_lr = cosine_lr(step, args.max_steps, args.warmup_steps, args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

        optimizer.zero_grad(set_to_none=True)

        for micro in range(args.grad_accum):
            batch = next(train_iter)
            lfr = batch["lfr_560"].to(device=device, non_blocking=True)
            lfr_clean = batch["lfr_clean_560"].to(device=device, non_blocking=True)
            lens = batch["lengths"].to(device=device, non_blocking=True)

            # Clean-Teacher / Noisy-Overlap-Student Denoising Distillation!
            with torch.no_grad():
                sv_ac, sv_pref, sv_ctc = teacher(lfr_clean, lfr_lengths=lens)

            sync_ctx = (
                ddp_ear.no_sync()  # type: ignore[operator]
                if (is_ddp and hasattr(ddp_ear, "no_sync") and micro + 1 < args.grad_accum)
                else torch.enable_grad()
            )
            with sync_ctx:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ear_ac, ear_pref = ddp_ear(
                        lfr,
                        return_ctc=False,
                        grad_checkpoint=args.grad_checkpoint,
                    )
                    loss, step_m = compute_ear_distillation_loss(
                        ddp_ear,
                        ear_ac=ear_ac,
                        ear_pref=ear_pref,
                        sv_ac=sv_ac,
                        sv_pref=sv_pref,
                        sv_ctc_logits=sv_ctc,
                        lengths=lens,
                        ctc_temp=args.ctc_temp,
                        w_acoustic=args.w_acoustic,
                        w_prefix=args.w_prefix,
                        w_ctc=args.w_ctc,
                        w_ctc_seq=args.w_ctc_seq,
                        causal_lag=args.causal_lag,
                        nonblank_weight=args.nonblank_weight,
                    )
                    scaled_loss = loss / float(args.grad_accum)
                scaled_loss.backward()

            for mk, mv in step_m.items():
                running[mk] = running.get(mk, 0.0) + mv
            running_n += 1

        grad_norm = float(torch.nn.utils.clip_grad_norm_(ear.parameters(), args.grad_clip).item())
        optimizer.step()

        done_step = step + 1
        if rank == 0 and (done_step % args.log_every == 0 or done_step == 1):
            avg_m = {k: v / max(1, running_n) for k, v in running.items()}
            el = max(1e-3, time.time() - t0)
            steps_per_s = float(done_step - start_step) / el
            print(
                f"[step {done_step:05d}/{args.max_steps}] "
                f"loss={avg_m['loss_total']:.4f} (ac={avg_m['loss_ac']:.4f}, pref={avg_m['loss_pref']:.4f}, "
                f"ctc_kl={avg_m['loss_ctc']:.4f}, ctc_seq={avg_m.get('loss_ctc_seq', 0.0):.4f}) | "
                f"ac_cos={avg_m['acoustic_cos_sim']:.4f} pref_cos={avg_m['prefix_cos_sim']:.4f} "
                f"ctc_agr={avg_m['ctc_token_agreement']:.4f} | lr={cur_lr:.2e} gnorm={grad_norm:.2f} ({steps_per_s:.2f} it/s)",
                flush=True,
            )
            with open(metrics_log_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"type": "train", "step": done_step, "lr": cur_lr, "grad_norm": grad_norm, **avg_m}) + "\n")
            running.clear()
            running_n = 0

        if done_step % args.val_every == 0 or done_step == args.max_steps:
            val_res = evaluate_validation_splits(
                ddp_ear,
                teacher=teacher,
                val_splits=val_splits,
                device=device,
                batch_size=args.batch_size,
                rank=rank,
                world_size=world_size,
                is_ddp=is_ddp,
                causal_lag=args.causal_lag,
            )
            if rank == 0:
                macro = val_res.get("macro_avg", {})
                score = (
                    0.35 * macro.get("acoustic_cos_sim", 0.0)
                    + 0.15 * macro.get("prefix_cos_sim", 0.0)
                    + 0.50 * macro.get("ctc_seq_acc", 0.0)
                )
                parts = []
                for sp in ("en", "zh", "cs", "en_noisy", "zh_noisy", "cs_noisy", "macro_avg"):
                    if sp in val_res:
                        r = val_res[sp]
                        parts.append(
                            f"{sp}: ac_cos={r['acoustic_cos_sim']:.4f}, "
                            f"pref_cos={r['prefix_cos_sim']:.4f}, "
                            f"nb_agr={r.get('ctc_nonblank_agreement', 0.0):.4f}, "
                            f"seq_acc={r.get('ctc_seq_acc', 0.0):.4f}"
                        )
                print(f"[VAL step {done_step:05d}] " + " || ".join(parts), flush=True)
                with open(metrics_log_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"type": "val", "step": done_step, "score": score, "splits": val_res}) + "\n")

                # Always auto-export latest safetensors, and update best safetensors on improvement
                latest_st = out_dir / args.export_name
                export_ear_to_safetensors(
                    ear,
                    latest_st,
                    include_ctc=True,
                    metadata={"step": str(done_step), "score": f"{score:.6f}"},
                )
                if score > best_score:
                    best_score = score
                    best_st = out_dir / f"best_{args.export_name}"
                    export_ear_to_safetensors(
                        ear,
                        best_st,
                        include_ctc=True,
                        metadata={"step": str(done_step), "best_score": f"{best_score:.6f}"},
                    )
                    torch.save(
                        {
                            "step": done_step,
                            "best_score": best_score,
                            "model": ear.state_dict(),
                            "args": vars(args),
                        },
                        out_dir / "best_ear_ckpt.pt",
                    )
                    print(f"[VAL step {done_step:05d}] New best score={best_score:.4f} -> exported {best_st}", flush=True)

        if rank == 0 and (done_step % args.save_every == 0 or done_step == args.max_steps):
            torch.save(
                {
                    "step": done_step,
                    "best_score": best_score,
                    "model": ear.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "args": vars(args),
                },
                out_dir / "latest_ear_ckpt.pt",
            )

    cleanup_ddp(is_ddp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
