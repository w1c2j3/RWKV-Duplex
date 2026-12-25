#!/usr/bin/env python3
"""8-GPU DDP BF16 Trainer for RWKV-7 0.4B 12Hz Multi-Channel Talker on MI250 ROCm."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from g2p_zh import text_to_phoneme_ids, text_to_syllable_triples
from model import RWKV7Backbone, RWKV7Talker12Hz, SPEAKER_IDS, TalkerConfig
from tokenizer import RWKVWorldTokenizer
from wkv7_hip_op import get_wkv7_hip_ext, wkv7_ref, wkv7_run


def run_self_test(backbone_pth: str, vocab_path: str, device: str = "cuda:0") -> None:
    """Strictly verifies (1) MI250 HIP WKV7 forward+backward parity vs FP32 ref, (2) pretrained RWKV-7 0.4B logits."""
    print("[self-test] 1. Compiling & verifying MI250 HIP WKV7 forward + backward parity...", flush=True)
    ext = get_wkv7_hip_ext()
    assert ext is not None, "Failed to build/load wkv7_mi250_ext!"

    torch.manual_seed(42)
    B, T, H, N = 2, 16, 4, 64
    r = torch.randn(B, T, H, N, device=device, dtype=torch.bfloat16) * 0.5
    w = torch.randn(B, T, H, N, device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, T, H, N, device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, T, H, N, device=device, dtype=torch.bfloat16) * 0.5
    kk = torch.nn.functional.normalize(torch.randn(B, T, H, N, device=device, dtype=torch.float32), dim=-1)
    iclr = torch.sigmoid(torch.randn(B, T, H, N, device=device, dtype=torch.float32))
    a = (-kk).to(torch.bfloat16)
    b = (kk * iclr).to(torch.bfloat16)
    s0 = torch.randn(B, H, N, N, device=device, dtype=torch.float32) * 0.1

    t_hip = [x.clone().detach().requires_grad_(True) for x in (r, w, k, v, a, b, s0)]
    t_ref = [x.clone().detach().requires_grad_(True) for x in (r, w, k, v, a, b, s0)]

    y_hip, sT_hip = wkv7_run(*t_hip, use_hip=True)
    y_ref, sT_ref = wkv7_ref(*t_ref)

    fwd_diff = (y_hip.float() - y_ref.float()).abs().max().item()
    st_diff = (sT_hip - sT_ref).abs().max().item()

    dy = torch.randn_like(y_hip)
    (y_hip.float() * dy.float()).sum().backward()
    (y_ref.float() * dy.float()).sum().backward()
    grad_diffs = [
        (th.grad.float() - tr.grad.float()).abs().max().item()
        for th, tr in zip(t_hip, t_ref)
    ]
    print(
        f"[self-test] WKV7 HIP vs Ref: fwd_max_diff={fwd_diff:.6f}, sT_diff={st_diff:.6f}, "
        f"bwd_max_diffs={[round(d, 5) for d in grad_diffs]}",
        flush=True,
    )
    assert fwd_diff < 2e-2 and st_diff < 1e-4 and max(grad_diffs) < 3e-2, "WKV7 HIP parity check failed!"

    print("[self-test] 2. Verifying exact pretrained RWKV-7 0.4B text prediction...", flush=True)
    tok = RWKVWorldTokenizer(vocab_path)
    bb = RWKV7Backbone.from_pretrained_pth(backbone_pth, with_lm_head=True).to(device=device, dtype=torch.bfloat16)
    bb.eval()
    prompt = "The capital of France is"
    ids = tok.encode(prompt)
    with torch.no_grad():
        x = bb.emb(torch.tensor([ids], dtype=torch.long, device=device))
        h_hip, _ = bb.forward_embeds(x, use_hip=True)
        h_ref, _ = bb.forward_embeds(x, use_hip=False)
        logits_hip = bb.head(h_hip)[0, -1].float()
        logits_ref = bb.head(h_ref)[0, -1].float()
        top5 = torch.topk(logits_hip, 5).indices.tolist()
        top5_toks = [tok.decode([i]) for i in top5]
        l_diff = (logits_hip - logits_ref).abs().max().item()
    print(f"[self-test] Prompt='{prompt}' -> top5={top5_toks} | hip_vs_ref_logit_diff={l_diff:.5f}", flush=True)
    assert any("Paris" in t for t in top5_toks), f"Pretrained RWKV-7 backbone mismatch! Got {top5_toks}"
    print("[self-test] ALL_CHECKS_PASSED!", flush=True)


def load_samples(paths: List[Tuple[str, int]], tok: RWKVWorldTokenizer, text_mode: str = "raw") -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for path_str, repeat in paths:
        p = Path(path_str)
        if not p.is_file():
            continue
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                spk = r.get("speaker", "")
                if spk not in SPEAKER_IDS:
                    continue
                codes = r.get("audio_codes")
                txt = r.get("text", "").strip()
                if not codes or not txt or len(codes) < 6 or len(codes) > 240:
                    continue
                if text_mode == "syllable":
                    tids = text_to_syllable_triples(txt)
                    max_t = 128
                elif text_mode == "pinyin":
                    tids = text_to_phoneme_ids(txt)
                    max_t = 320
                else:
                    tids = tok.encode(txt)
                    max_t = 128
                if len(tids) == 0 or len(tids) > max_t:
                    continue
                rows.append({
                    "spk_id": SPEAKER_IDS[spk],
                    "text_ids": tids,
                    "codes": torch.tensor(codes, dtype=torch.int16),
                    "seq_len": 2 + len(codes) + (0 if text_mode in ("pinyin", "syllable") else len(tids) + 1),
                })
        for _ in range(repeat):
            samples.extend(rows)
    return samples


def make_length_bucketed_batches(
    samples: List[Dict[str, Any]],
    batch_size: int,
    seed: int,
    rank: int,
    world: int,
) -> List[List[Dict[str, Any]]]:
    """Sorts within local pools of 32*batch_size to minimize padding while preserving randomness."""
    rng = random.Random(seed)
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    # Trim evenly across ranks
    usable = (len(idx) // (world * batch_size)) * (world * batch_size)
    idx = idx[:usable]
    my_idx = idx[rank::world]
    pool_sz = batch_size * 32
    batches: List[List[Dict[str, Any]]] = []
    for p0 in range(0, len(my_idx), pool_sz):
        chunk = my_idx[p0 : p0 + pool_sz]
        chunk.sort(key=lambda i: samples[i]["seq_len"])
        for b0 in range(0, len(chunk), batch_size):
            b = chunk[b0 : b0 + batch_size]
            if len(b) == batch_size:
                batches.append([samples[i] for i in b])
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def evaluate(
    model: RWKV7Talker12Hz,
    val_samples: List[Dict[str, Any]],
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    sums = {"loss": 0.0, "loss_g0": 0.0, "loss_g1": 0.0, "loss_g2": 0.0, "loss_guide": 0.0, "acc_g0": 0.0, "acc_g1": 0.0, "acc_g2": 0.0}
    wrong_g0 = 0.0
    n_b = 0
    for i in range(0, len(val_samples), batch_size):
        batch = val_samples[i : i + batch_size]
        spk = torch.tensor([x["spk_id"] for x in batch], dtype=torch.long, device=device)
        tids = [x["text_ids"] for x in batch]
        codes = [x["codes"].long() for x in batch]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, m = model(spk, tids, codes, False)
            tids_w = tids[1:] + tids[:1] if len(tids) > 1 else tids
            _, mw = model(spk, tids_w, codes, False)
        for k in sums:
            sums[k] += m.get(k, 0.0)
        wrong_g0 += mw["loss_g0"]
        n_b += 1
    out = {k: v / max(1, n_b) for k, v in sums.items()}
    out["text_gain"] = (wrong_g0 / max(1, n_b)) - out["loss_g0"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--backbone-pth", default=os.path.expanduser("~/rwkv-talker-poc/models/rwkv7-g1d-0.4b-20260210-ctx8192.pth"))
    ap.add_argument("--vocab", default=os.path.expanduser("~/rwkv-duplex-v4/repo_v2/src/rwkv/rwkv_vocab_v20230424.txt"))
    ap.add_argument("--ecapa-pt", default=os.path.expanduser("~/rwkv-talker-poc/data/anime8_curated/speaker_init_embeds.pt"))
    ap.add_argument("--real-train", default=os.path.expanduser("~/rwkv-talker-poc/data/anime8_curated/train_codes.jsonl"))
    ap.add_argument("--real-val", default=os.path.expanduser("~/rwkv-talker-poc/data/anime8_curated/val_codes.jsonl"))
    ap.add_argument("--distill-train", default="")
    ap.add_argument("--real-repeat", type=int, default=3)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/rwkv-talker-poc/runs/talker_0p4b_delay3"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr-backbone", type=float, default=1.5e-4)
    ap.add_argument("--lr-heads", type=float, default=4.0e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--w-g0", type=float, default=1.0)
    ap.add_argument("--w-g1", type=float, default=0.45)
    ap.add_argument("--w-g2", type=float, default=0.20)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument(
        "--arch-mode",
        default="pinyin_xattn_depth_rwkv",
        choices=["delay3", "depth_rwkv", "dual_depth_rwkv", "pinyin_xattn_depth_rwkv", "syllable_xattn_depth_rwkv", "pinyin_pure_rwkv"],
    )
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--audio-drop-all", type=float, default=0.25)
    ap.add_argument("--audio-drop-fine", type=float, default=0.30)
    ap.add_argument("--dual-lookahead", type=int, default=12)
    ap.add_argument("--dual-pace", type=int, default=1)
    ap.add_argument("--xattn-layers", default="", help="Comma-separated layer ids, e.g. 2,6,10,14,18,22")
    ap.add_argument("--xattn-init-gate", type=float, default=0.25)
    ap.add_argument("--w-guide", type=float, default=0.0)
    ap.add_argument("--guide-sigma", type=float, default=0.22)
    ap.add_argument("--cfg-drop", type=float, default=0.0)
    ap.add_argument("--dist-backend", default="gloo", choices=["gloo", "nccl"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.backbone_pth, args.vocab, "cuda:0")
        return

    # Distributed init (works cleanly for both single-GPU and torchrun 8-GPU DDP)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend=args.dist_backend)
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # Pre-compile HIP extension on rank 0 before barrier so no race condition!
    if rank == 0:
        ext = get_wkv7_hip_ext()
        print(f"[train] HIP WKV7 ext loaded: {ext is not None} | world_size={world_size}", flush=True)
    if world_size > 1:
        dist.barrier()
        if rank != 0:
            get_wkv7_hip_ext()

    torch.manual_seed(args.seed + rank)
    tok = RWKVWorldTokenizer(args.vocab)

    sources: List[Tuple[str, int]] = []
    if args.distill_train and Path(args.distill_train).is_file():
        sources.append((args.distill_train, 1))
    if args.real_train and Path(args.real_train).is_file():
        sources.append((args.real_train, args.real_repeat))

    if args.arch_mode == "syllable_xattn_depth_rwkv":
        text_mode = "syllable"
    elif args.arch_mode in ("pinyin_xattn_depth_rwkv", "pinyin_pure_rwkv"):
        text_mode = "pinyin"
    else:
        text_mode = "raw"
    train_samples = load_samples(sources, tok, text_mode=text_mode)
    val_samples = load_samples([(args.real_val, 1)], tok, text_mode=text_mode)
    if rank == 0:
        print(
            f"[data] text_mode={text_mode} train_samples={len(train_samples)} (real_repeat={args.real_repeat}), "
            f"val_samples={len(val_samples)}",
            flush=True,
        )

    if args.xattn_layers:
        xattn_layers = tuple(int(x.strip()) for x in args.xattn_layers.split(",") if x.strip())
    elif args.arch_mode == "syllable_xattn_depth_rwkv":
        xattn_layers = (2, 6, 10, 14, 18, 22)
    else:
        xattn_layers = (3, 9, 15, 21)

    cfg = TalkerConfig(
        arch_mode=args.arch_mode,
        w_g0=args.w_g0,
        w_g1=args.w_g1,
        w_g2=args.w_g2,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        audio_drop_all_prob=args.audio_drop_all,
        audio_drop_fine_prob=args.audio_drop_fine,
        dual_lookahead=args.dual_lookahead,
        dual_pace=args.dual_pace,
        xattn_layers=xattn_layers,
        xattn_init_gate=args.xattn_init_gate,
        w_guide=args.w_guide,
        guide_sigma=args.guide_sigma,
        cfg_drop_prob=args.cfg_drop,
    )
    bb = RWKV7Backbone.from_pretrained_pth(args.backbone_pth, with_lm_head=False)
    raw_model = RWKV7Talker12Hz(bb, cfg)
    if args.init_ckpt and Path(args.init_ckpt).is_file():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["model"], strict=True)
        if rank == 0:
            print(f"[init] Resumed from {args.init_ckpt}", flush=True)
    elif args.ecapa_pt and Path(args.ecapa_pt).is_file():
        raw_model.init_speakers_from_ecapa(args.ecapa_pt)
        if rank == 0:
            print(f"[init] Initialized 8 speaker slots from ECAPA {args.ecapa_pt}", flush=True)

    # Keep FP32 master weights + BF16 autocast for exact optimizer updates at full MI250 matrix-core speed
    raw_model = raw_model.to(device=device, dtype=torch.float32)
    raw_model.zero_embs()

    if rank == 0:
        n_tot = sum(p.numel() for p in raw_model.parameters()) / 1e6
        n_bb = sum(p.numel() for p in raw_model.backbone.parameters()) / 1e6
        print(f"[model] RWKV7Talker12Hz ({cfg.arch_mode}): total={n_tot:.1f}M params (backbone={n_bb:.1f}M)", flush=True)

    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else raw_model

    bb_params, head_params = [], []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            bb_params.append(p)
        else:
            head_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.lr_backbone, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.lr_heads, "weight_decay": args.weight_decay},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    sample_batches = make_length_bucketed_batches(train_samples, args.batch_size, args.seed, rank, world_size)
    steps_per_epoch = max(1, len(sample_batches) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(10, int(total_steps * args.warmup_ratio))

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train_config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))

    global_step = 0
    best_val = 1e9
    best_g0 = 1e9
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        batches = make_length_bucketed_batches(train_samples, args.batch_size, args.seed + ep * 131, rank, world_size)
        ep_t0 = time.perf_counter()
        acc = {"loss": 0.0, "loss_g0": 0.0, "loss_g1": 0.0, "loss_g2": 0.0, "loss_guide": 0.0, "acc_g0": 0.0, "acc_g1": 0.0, "acc_g2": 0.0}
        opt.zero_grad(set_to_none=True)

        for bi, batch in enumerate(batches):
            spk = torch.tensor([x["spk_id"] for x in batch], dtype=torch.long, device=device)
            tids = [x["text_ids"] for x in batch]
            codes = [x["codes"].long() for x in batch]

            is_sync = ((bi + 1) % args.grad_accum == 0) or (bi + 1 == len(batches))
            ctx = model.no_sync() if (world_size > 1 and not is_sync) else torch.enable_grad()
            with ctx:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, m = model(spk, tids, codes, args.grad_ckpt)
                (loss / args.grad_accum).backward()

            for k in acc:
                acc[k] += m.get(k, 0.0)

            if is_sync:
                scale = lr_scale(global_step)
                opt.param_groups[0]["lr"] = args.lr_backbone * scale
                opt.param_groups[1]["lr"] = args.lr_heads * scale
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                raw_model.zero_embs()
                global_step += 1

            if rank == 0 and ((bi + 1) % max(1, len(batches) // 5) == 0 or bi + 1 == len(batches)):
                n_seen = bi + 1
                g_str = f" guide={acc['loss_guide']/n_seen:.3f}" if cfg.w_guide > 0 else ""
                print(
                    f"[ep {ep:02d}/{args.epochs} step {global_step:05d}] "
                    f"loss={acc['loss']/n_seen:.3f} (g0={acc['loss_g0']/n_seen:.3f} g1={acc['loss_g1']/n_seen:.3f} g2={acc['loss_g2']/n_seen:.3f}{g_str}) "
                    f"acc=(g0={acc['acc_g0']/n_seen:.3f} g1={acc['acc_g1']/n_seen:.3f} g2={acc['acc_g2']/n_seen:.3f}) "
                    f"lr={opt.param_groups[0]['lr']:.2e} dt={time.perf_counter()-ep_t0:.1f}s",
                    flush=True,
                )

        # Validation on rank 0
        if rank == 0:
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            val_m = evaluate(raw_model, val_samples, batch_size=max(4, args.batch_size), device=device)
            g_vstr = f" guide={val_m.get('loss_guide', 0.0):.4f}" if cfg.w_guide > 0 else ""
            print(
                f"==> [VAL ep {ep:02d}] loss={val_m['loss']:.4f} "
                f"(g0={val_m['loss_g0']:.4f} g1={val_m['loss_g1']:.4f} g2={val_m['loss_g2']:.4f}{g_vstr}) "
                f"acc=(g0={val_m['acc_g0']:.3f} g1={val_m['acc_g1']:.3f} g2={val_m['acc_g2']:.3f}) "
                f"text_gain={val_m['text_gain']:+.3f} peak_vram={peak_gb:.2f}GiB elapsed={(time.perf_counter()-t_start)/60:.1f}m",
                flush=True,
            )
            ckpt = {
                "epoch": ep,
                "global_step": global_step,
                "cfg": cfg.__dict__,
                "val": val_m,
                "model": {k: v.detach().to(torch.bfloat16).cpu() for k, v in raw_model.state_dict().items()},
            }
            torch.save(ckpt, out_dir / "last.pt")
            if val_m["loss"] < best_val:
                best_val = val_m["loss"]
                torch.save(ckpt, out_dir / "best.pt")
                print(f"    [SAVED best.pt] best_val={best_val:.4f}", flush=True)
            if val_m["loss_g0"] < best_g0:
                best_g0 = val_m["loss_g0"]
                torch.save(ckpt, out_dir / "best_g0.pt")
                print(f"    [SAVED best_g0.pt] best_g0={best_g0:.4f}", flush=True)
        if world_size > 1:
            dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
