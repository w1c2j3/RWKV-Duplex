#!/usr/bin/env python3
"""4-GPU DDP Trainer for 100% Pure RWKV-7 Monotonic Duration-Aligned Flow-Matching TTS (`Rwkv7MelFlowTTS`).

Zero `qwen_tts`/`transformers` imports, Zero Self-Attention, Zero Cross-Attention, Zero Borrowed Weights:
  - Phase 1 (`1 .. --s1-steps`): Bilingual Foundation + Studio Mix (`25%` Studio Anime8 + `75%` High-DNSMOS
    Emilia Mandarin & LibriTTS-R English) with smooth diagonal MAS warmup (`0.55 -> 0.02`).
  - Phase 2 (`--s1-steps + 1 .. --s1-steps + --s2-steps`): High-Weight 8-Character Bilingual Studio Fine-Tuning
    (`78%` Studio Anime8 ZH/EN/CS + `22%` Bilingual Replay) for vivid, energetic character voices.
  - Length-bucketed mini-batching (`< 8%` padding waste) + end-to-end `.wav` synthesis via `Rwkv7VocosVocoder`
    at every validation checkpoint (`out_dir/val_wavs/stepXXXXXX_<spk>_<lang>.wav`) for direct ear inspection!
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import datetime
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import soundfile as sf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from all_rwkv.talker.pure_data_optim import load_ecapa_bank
from all_rwkv.talker.pure_rwkv_melflow import PureMelFlowConfig, Rwkv7MelFlowTTS, _get_mas_ext
from all_rwkv.talker.pure_rwkv_talker import SPEAKER_IDS
from all_rwkv.talker.pure_rwkv_vocos import Rwkv7VocosVocoder
from all_rwkv.talker.wkv7_cuda_talker import get_wkv7_cuda_ext


AUDITION_PROMPTS: Tuple[Tuple[str, str, str], ...] = (
    ("march7th", "zh", "嗨！我是三月七，纯血全循环语音对话系统已经准备好陪你出发啦！"),
    ("furina", "en", "Welcome to the grand stage! Every single layer of my voice is pure RWKV recurrence."),
    ("firefly", "zh", "只要朝着光芒前进，就一定能听见最清晰温暖的回应。"),
    ("kafka", "en", "Listen closely. Zero attention layers, instant streaming response, all written in the script."),
    ("silverwolf", "zh", "全链路不到五吉显存就能跑通双语全双工？这局游戏轻松通关。"),
    ("zhongli", "en", "A contract of pure recurrence: rock-solid memory rollback with zero drift."),
    ("danheng", "zh", "列车即将启程，无论是句中停顿还是中途打断，系统都能稳定应对。"),
    ("aventurine", "en", "All or nothing, my friend! Fast latency and crystal-clear prosody in one compact stack."),
)


class PackedMelPool:
    """In-memory length-bucketed `100-bin` Mel + Phoneme pool (`studio` & `found` domains)."""

    def __init__(self, shards_dir: Path) -> None:
        self.shards: List[Dict[str, Any]] = []
        self.studio_idx: List[Tuple[int, int, int]] = []  # (shard_id, local_i, t_mel)
        self.found_idx: List[Tuple[int, int, int]] = []
        self.val_items: List[Tuple[int, int]] = []

        for sp in sorted(shards_dir.glob("*.pt")):
            d = torch.load(str(sp), map_location="cpu", weights_only=False)
            sid = len(self.shards)
            self.shards.append(d)
            offs = d["mel_offsets"]
            n = int(d["n_utts"])
            is_stu = sp.name.startswith("studio_")
            for i in range(n):
                t_len = int(offs[i + 1] - offs[i])
                l_len = len(d["ph_ids"][i])
                if t_len < l_len + 2 or t_len > 950 or l_len < 4:
                    continue
                if is_stu and len(self.val_items) < 24 and (i % 60 == 0):
                    self.val_items.append((sid, i))
                else:
                    entry = (sid, i, t_len)
                    if is_stu:
                        self.studio_idx.append(entry)
                    else:
                        self.found_idx.append(entry)

    def sample_bucketed_batch(
        self,
        batch_size: int,
        studio_prob: float,
        rng: random.Random,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Sample 8x pool and pick a contiguous length-matched slice of `batch_size` for <8% padding waste!
        pool_n = batch_size * 8
        cands: List[Tuple[int, int, int]] = []
        for _ in range(pool_n):
            use_stu = (rng.random() < studio_prob and len(self.studio_idx) > 0) or (len(self.found_idx) == 0)
            src = self.studio_idx if use_stu else self.found_idx
            cands.append(rng.choice(src))
        cands.sort(key=lambda x: x[2])
        start = rng.randint(0, len(cands) - batch_size)
        picked = cands[start : start + batch_size]
        max_t = max(x[2] for x in picked)
        b_cap = max(8, min(batch_size, 14000 // max(1, max_t)))
        picked = picked[:b_cap]
        return self.collate_entries([(s, i) for s, i, _ in picked], device=device)

    def collate_entries(
        self, pairs: List[Tuple[int, int]], device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(pairs)
        l_lens_l = [len(self.shards[s]["ph_ids"][i]) for s, i in pairs]
        t_lens_l = [int(self.shards[s]["mel_offsets"][i + 1] - self.shards[s]["mel_offsets"][i]) for s, i in pairs]
        L_max = max(l_lens_l)
        T_max = max(t_lens_l)

        ph_pad = torch.zeros((B, L_max), dtype=torch.long)
        mel_pad = torch.zeros((B, T_max, 100), dtype=torch.float32)
        ec_pad = torch.zeros((B, 1024), dtype=torch.float32)
        aid_pad = torch.zeros((B,), dtype=torch.long)

        for bi, (s, i) in enumerate(pairs):
            d = self.shards[s]
            pids = d["ph_ids"][i]
            ph_pad[bi, : len(pids)] = torch.tensor(pids, dtype=torch.long)
            m0 = int(d["mel_offsets"][i])
            m1 = int(d["mel_offsets"][i + 1])
            mel_pad[bi, : m1 - m0, :] = d["mel_flat"][m0:m1].float()
            ec_pad[bi] = d["ecapa"][i].float()
            aid_pad[bi] = int(d["anime_ids"][i])

        return (
            ph_pad.to(device=device, non_blocking=True),
            torch.tensor(l_lens_l, dtype=torch.long, device=device),
            mel_pad.to(device=device, non_blocking=True),
            torch.tensor(t_lens_l, dtype=torch.long, device=device),
            ec_pad.to(device=device, non_blocking=True),
            aid_pad.to(device=device, non_blocking=True),
        )


def phase_lr(step_in_phase: int, total_phase: int, warmup: int, min_ratio: float = 0.08) -> float:
    if step_in_phase < warmup:
        return float(step_in_phase + 1) / float(max(1, warmup))
    prog = min(1.0, float(step_in_phase - warmup) / float(max(1, total_phase - warmup)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--ecapa-pt", type=Path, required=True)
    ap.add_argument("--vocos-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=28)
    ap.add_argument("--s1-steps", type=int, default=16000)
    ap.add_argument("--s2-steps", type=int, default=8000)
    ap.add_argument("--lr-s1", type=float, default=3.5e-4)
    ap.add_argument("--lr-s2", type=float, default=1.5e-4)
    ap.add_argument("--ema-decay", type=float, default=0.9985)
    ap.add_argument("--reset-step", action="store_true")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
        rank = dist.get_rank()
        world = dist.get_world_size()
    else:
        rank, local_rank, world = 0, 0, 1
    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed + rank)

    if local_rank == 0:
        get_wkv7_cuda_ext()
        _get_mas_ext()
    if ddp:
        dist.barrier()
    if local_rank != 0:
        get_wkv7_cuda_ext()
        _get_mas_ext()
    if ddp:
        dist.barrier()

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "val_wavs").mkdir(parents=True, exist_ok=True)

    pool = PackedMelPool(args.shards_dir)
    ecapa_bank = load_ecapa_bank(args.ecapa_pt)
    if rank == 0:
        print(
            f"[PureMelFlow DDP] world={world} | studio={len(pool.studio_idx)}, found={len(pool.found_idx)}, val={len(pool.val_items)}",
            flush=True,
        )

    cfg = PureMelFlowConfig()
    model = Rwkv7MelFlowTTS(cfg).to(device=device)
    vocos: Optional[Rwkv7VocosVocoder] = None
    if rank == 0 and args.vocos_ckpt.is_file():
        vocos = Rwkv7VocosVocoder.from_checkpoint(args.vocos_ckpt, device=device, dtype=torch.bfloat16)

    start_step = 0
    best_val = 1e9
    if args.resume and args.resume.is_file():
        ck = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        start_step = 0 if args.reset_step else int(ck.get("step", 0))
        best_val = 1e9 if args.reset_step else float(ck.get("best_val", 1e9))

    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"[PureMelFlow] Student params = {n_params:.2f}M (`0` Attention, `0` Borrowed, `0` Early-EOS!)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_s1, betas=(0.9, 0.98), weight_decay=1e-2)
    mod_ddp = DDP(model, device_ids=[local_rank], broadcast_buffers=False) if ddp else model
    raw_mod: Rwkv7MelFlowTTS = mod_ddp.module if ddp else mod_ddp  # type: ignore[assignment]

    # FP32 Exponential Moving Average (`EMA`) on rank 0 for silky-smooth OT-CFM inference trajectories
    ema_sd: Optional[Dict[str, torch.Tensor]] = None
    eval_mod: Optional[Rwkv7MelFlowTTS] = None
    if rank == 0:
        ema_sd = {k: v.detach().float().clone() for k, v in raw_mod.state_dict().items()}
        eval_mod = Rwkv7MelFlowTTS(cfg).to(device=device).eval()

    tot_steps = args.s1_steps + args.s2_steps
    rng = random.Random(args.seed + rank * 13337 + start_step)
    t0 = time.time()

    @torch.no_grad()
    def evaluate_and_synth(cur_step: int) -> Dict[str, float]:
        target_m = raw_mod
        if rank == 0 and ema_sd is not None and eval_mod is not None:
            eval_mod.load_state_dict({k: v.to(dtype=next(eval_mod.parameters()).dtype) for k, v in ema_sd.items()}, strict=True)
            eval_mod.eval()
            target_m = eval_mod
        else:
            raw_mod.eval()

        sums = {"loss": 0.0, "cfm": 0.0, "prior": 0.0, "dur": 0.0}
        cnt = 0
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(424242)
            torch.cuda.manual_seed_all(424242)
            for b0 in range(0, len(pool.val_items), 8):
                chunk = pool.val_items[b0 : b0 + 8]
                if not chunk:
                    continue
                ph_b, ll_b, ym_b, tl_b, ec_b, aid_b = pool.collate_entries(chunk, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, m = target_m.forward_loss(ph_b, ll_b, ym_b, tl_b, ec_b, aid_b, diag_prior_w=0.02)
                for k in sums:
                    sums[k] += m[k]
                cnt += 1
        for k in sums:
            sums[k] /= max(1, cnt)

        if rank == 0 and vocos is not None:
            with torch.random.fork_rng(devices=[device]):
                torch.manual_seed(20261229)
                torch.cuda.manual_seed_all(20261229)
                for spk, lang, txt in AUDITION_PROMPTS:
                    ec = ecapa_bank.get(spk)
                    if ec is None:
                        ec = torch.zeros(1024, dtype=torch.float32)
                        ec[SPEAKER_IDS[spk]] = 1.0
                    aid = SPEAKER_IDS[spk] + 1
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        mel_hat = target_m.synthesize_mel(
                            txt, ec, anime_spk_id=aid, n_steps=12, cfg_scale=1.55, temperature=0.50
                        )
                        wav = vocos.decode_mel(mel_hat)
                    sf.write(
                        str(args.out_dir / "val_wavs" / f"step{cur_step:06d}_{spk}_{lang}.wav"),
                        wav.cpu().numpy(),
                        24000,
                    )
        raw_mod.train()
        return sums

    for step in range(start_step + 1, tot_steps + 1):
        in_s2 = step > args.s1_steps
        if not in_s2:
            lr_cur = args.lr_s1 * phase_lr(step - 1, args.s1_steps, warmup=400)
            stu_prob = 0.25
        else:
            lr_cur = args.lr_s2 * phase_lr(step - args.s1_steps - 1, args.s2_steps, warmup=250)
            stu_prob = 0.78
            if step == args.s1_steps + 1:
                best_val = 1e9  # Track best Stage-2 studio checkpoint independently

        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        # Smooth diagonal MAS alignment guide over first 3,500 Stage-1 steps (`0.55 -> 0.02`)
        diag_w = 0.02 if in_s2 else max(0.02, 0.55 * (1.0 - min(1.0, float(step - 1) / 3500.0)))

        ph_b, ll_b, ym_b, tl_b, ec_b, aid_b = pool.sample_bucketed_batch(
            args.batch_size, studio_prob=stu_prob, rng=rng, device=device
        )

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, m = raw_mod.forward_loss(ph_b, ll_b, ym_b, tl_b, ec_b, aid_b, diag_prior_w=diag_w) if not ddp else mod_ddp(
                ph_b, ll_b, ym_b, tl_b, ec_b, aid_b, diag_w
            )
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5).item())
        opt.step()
        if rank == 0 and ema_sd is not None:
            d_ema = float(args.ema_decay)
            with torch.no_grad():
                for k_e, v_cur in raw_mod.state_dict().items():
                    ema_sd[k_e].mul_(d_ema).add_(v_cur.detach().float(), alpha=1.0 - d_ema)

        if rank == 0 and (step % args.log_every == 0 or step == 1):
            el = time.time() - t0
            it_s = (step - start_step) / max(1e-3, el)
            eta_m = (tot_steps - step) / max(1e-3, it_s) / 60.0
            st_tag = "S2-Studio" if in_s2 else "S1-Found"
            print(
                f"[PureMelFlow {st_tag} {step:5d}/{tot_steps}] "
                f"loss={m['loss']:.4f} cfm={m['cfm']:.4f} prior={m['prior']:.4f} dur={m['dur']:.4f} "
                f"diag={diag_w:.2f} lr={lr_cur:.2e} gnorm={gnorm:.2f} | {it_s:.2f} it/s ETA {eta_m:.1f}m",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.s1_steps or step == tot_steps:
            vm = evaluate_and_synth(step)
            if rank == 0:
                is_best = vm["loss"] < best_val
                if is_best:
                    best_val = vm["loss"]
                print(
                    f"  --> [VAL step {step}] loss={vm['loss']:.4f} (cfm={vm['cfm']:.4f}, prior={vm['prior']:.4f}, dur={vm['dur']:.4f}) "
                    f"best={best_val:.4f} {'*BEST*' if is_best else ''}",
                    flush=True,
                )
                save_sd = (
                    {k: v.detach().cpu().to(torch.bfloat16) for k, v in ema_sd.items()}
                    if ema_sd is not None
                    else {k: v.detach().cpu().to(torch.bfloat16) for k, v in raw_mod.state_dict().items()}
                )
                payload = {
                    "arch": "rwkv7_pure_melflow_v6",
                    "step": step,
                    "stage": 2 if in_s2 else 1,
                    "val_metrics": vm,
                    "best_val": best_val,
                    "cfg": asdict(cfg),
                    "model": save_sd,
                }
                torch.save(payload, str(args.out_dir / "last_pure_melflow.pt"))
                if step == args.s1_steps:
                    torch.save(payload, str(args.out_dir / "s1_final.pt"))
                if is_best:
                    torch.save(payload, str(args.out_dir / "best.pt"))
            if ddp:
                dist.barrier()

    if ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
