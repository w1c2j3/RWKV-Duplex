#!/usr/bin/env python3
"""Multi-GPU DDP Trainer for 100% Pure RWKV-7 Segmental Pitch-Conditioned Flow-Matching TTS (`Rwkv7MelFlowTTS` V7).

Zero `qwen_tts`/`transformers` imports, Zero Self-Attention, Zero Cross-Attention, Zero Borrowed Weights:
  - Trains `Rwkv7MelFlowTTS` V7 (`seg_ids + tone_mods + wb_flags`, Frame-Level `Pitch/UV/Energy` Predictor,
    Smooth Coarticulated Frame Prior Refiner, 12L 2D-Enhanced Pure RWKV-7 Flow U-Net, Standard Gaussian-Source
    True Full-Conditioning CFG, and Frequency-Gradient Harmonic Comb Sharpness Loss) on 100% 8-Character
    Bilingual Studio Shards (`anime8_curated` Raw 24 kHz + `Qwen3-TTS-Anime8` 24 kHz Studio Distillation).
  - Length-bucketed mini-batching (`< 8%` padding waste) + end-to-end `.wav` synthesis via `Rwkv7VocosVocoder` V3
    at every validation checkpoint (`out_dir/val_wavs/stepXXXXXX_<spk>_<lang>.wav`) for direct ear audition!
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

from all_rwkv.talker.g2p_bilingual import text_to_phoneme_ids, text_to_segmental_phonemes
from all_rwkv.talker.pure_data_optim import load_ecapa_bank
from all_rwkv.talker.pure_rwkv_melflow import PureMelFlowConfig, Rwkv7MelFlowTTS, _get_mas_ext, sanitize_tts_text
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


class PackedSegmentalMelPool:
    """In-memory length-bucketed Segmental/Flat Phoneme + `100-bin` Mel + `F0/UV/Energy` pool."""

    def __init__(self, shards_dir: Path, use_segmental: bool = True, raw_only: bool = False) -> None:
        self.use_segmental = use_segmental
        self.shards: List[Dict[str, Any]] = []
        self.studio_idx: List[Tuple[int, int, int]] = []
        self.found_raw_idx: List[Tuple[int, int, int]] = []
        self.found_codec_idx: List[Tuple[int, int, int]] = []
        self.val_items: List[Tuple[int, int]] = []

        for sp in sorted(shards_dir.glob("*.pt")):
            if raw_only and sp.name.startswith("found_codec_"):
                continue
            d = torch.load(str(sp), map_location="cpu", weights_only=False)
            if "mel_offsets" not in d or "mel_flat" not in d:
                continue
            n = int(d["n_utts"])
            if "texts" in d and len(d["texts"]) == n:
                if use_segmental and int(d.get("subversion", 0)) < 71:
                    new_seg, new_tm, new_wb = [], [], []
                    for raw_t in d["texts"]:
                        st = sanitize_tts_text(str(raw_t))
                        s_i, tm_i, wb_i = text_to_segmental_phonemes(st if st else str(raw_t))
                        new_seg.append(s_i)
                        new_tm.append(tm_i)
                        new_wb.append(wb_i)
                    d["seg_ids"] = new_seg
                    d["tone_mods"] = new_tm
                    d["wb_flags"] = new_wb
                    d["subversion"] = 71
                elif not use_segmental:
                    new_ph = []
                    for raw_t in d["texts"]:
                        st = sanitize_tts_text(str(raw_t))
                        new_ph.append(text_to_phoneme_ids(st if st else str(raw_t)))
                    d["ph_ids"] = new_ph

            sid = len(self.shards)
            self.shards.append(d)
            offs = d["mel_offsets"]
            is_stu = sp.name.startswith("studio_") or sp.name.startswith("qwen_studio_")
            is_codec = sp.name.startswith("found_codec_")
            tok_list = (d.get("seg_ids") or d["ph_ids"]) if use_segmental else d["ph_ids"]
            for i in range(n):
                t_len = int(offs[i + 1] - offs[i])
                l_len = len(tok_list[i])
                if t_len < l_len + 2 or t_len > 1050 or l_len < 4:
                    continue
                if is_stu and len(self.val_items) < 32 and (i % 95 == 0):
                    self.val_items.append((sid, i))
                else:
                    entry = (sid, i, t_len)
                    if is_stu:
                        self.studio_idx.append(entry)
                    elif is_codec:
                        self.found_codec_idx.append(entry)
                    else:
                        self.found_raw_idx.append(entry)

    def sample_bucketed_batch(
        self,
        batch_size: int,
        studio_prob: float,
        codec_prob: float,
        rng: random.Random,
        device: torch.device,
    ):
        pool_n = batch_size * 8
        cands: List[Tuple[int, int, int]] = []
        for _ in range(pool_n):
            r_u = rng.random()
            if r_u < studio_prob and len(self.studio_idx) > 0:
                src = self.studio_idx
            elif r_u < (studio_prob + codec_prob) and len(self.found_codec_idx) > 0:
                src = self.found_codec_idx
            elif len(self.found_raw_idx) > 0:
                src = self.found_raw_idx
            elif len(self.studio_idx) > 0:
                src = self.studio_idx
            else:
                src = self.found_codec_idx
            cands.append(rng.choice(src))
        cands.sort(key=lambda x: x[2])
        start = rng.randint(0, max(0, len(cands) - batch_size))
        picked = cands[start : start + batch_size]
        max_t = max(x[2] for x in picked)
        b_cap = max(6, min(batch_size, 10200 // max(1, max_t)))
        picked = picked[:b_cap]
        return self.collate_entries([(s, i) for s, i, _ in picked], device=device)

    def collate_entries(self, pairs: List[Tuple[int, int]], device: torch.device):
        B = len(pairs)
        l_lens_l = []
        t_lens_l = []
        for s, i in pairs:
            d = self.shards[s]
            s_ids = ((d.get("seg_ids") or d["ph_ids"]) if self.use_segmental else d["ph_ids"])[i]
            l_lens_l.append(len(s_ids))
            t_lens_l.append(int(d["mel_offsets"][i + 1] - d["mel_offsets"][i]))
        L_max = max(l_lens_l)
        T_max = max(t_lens_l)

        ph_pad = torch.zeros((B, L_max), dtype=torch.long)
        tm_pad = torch.zeros((B, L_max), dtype=torch.long)
        wb_pad = torch.zeros((B, L_max), dtype=torch.long)
        mel_pad = torch.zeros((B, T_max, 100), dtype=torch.float32)
        f0_pad = torch.zeros((B, T_max), dtype=torch.float32)
        uv_pad = torch.zeros((B, T_max), dtype=torch.float32)
        en_pad = torch.full((B, T_max), -9.0, dtype=torch.float32)
        ec_pad = torch.zeros((B, 1024), dtype=torch.float32)
        aid_pad = torch.zeros((B,), dtype=torch.long)

        for bi, (s, i) in enumerate(pairs):
            d = self.shards[s]
            s_ids = ((d.get("seg_ids") or d["ph_ids"]) if self.use_segmental else d["ph_ids"])[i]
            L_i = len(s_ids)
            ph_pad[bi, :L_i] = torch.tensor(s_ids, dtype=torch.long)
            if self.use_segmental and "tone_mods" in d:
                tm_pad[bi, :L_i] = torch.tensor(d["tone_mods"][i], dtype=torch.long)
            if self.use_segmental and "wb_flags" in d:
                wb_pad[bi, :L_i] = torch.tensor(d["wb_flags"][i], dtype=torch.long)

            m0 = int(d["mel_offsets"][i])
            m1 = int(d["mel_offsets"][i + 1])
            T_i = m1 - m0
            mel_pad[bi, :T_i, :] = d["mel_flat"][m0:m1].float()
            if "f0_flat" in d:
                f0_pad[bi, :T_i] = d["f0_flat"][m0:m1].float()
                uv_pad[bi, :T_i] = d["uv_flat"][m0:m1].float()
                en_pad[bi, :T_i] = d["energy_flat"][m0:m1].float()
            ec_pad[bi] = d["ecapa"][i].float()
            aid_pad[bi] = int(d["anime_ids"][i])

        return (
            ph_pad.to(device=device, non_blocking=True),
            tm_pad.to(device=device, non_blocking=True),
            wb_pad.to(device=device, non_blocking=True),
            torch.tensor(l_lens_l, dtype=torch.long, device=device),
            mel_pad.to(device=device, non_blocking=True),
            f0_pad.to(device=device, non_blocking=True),
            uv_pad.to(device=device, non_blocking=True),
            en_pad.to(device=device, non_blocking=True),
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
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--s1-steps", type=int, default=16000)
    ap.add_argument("--s2-steps", type=int, default=8000)
    ap.add_argument("--lr-s1", type=float, default=4.0e-4)
    ap.add_argument("--lr-s2", type=float, default=1.6e-4)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--reset-step", action="store_true")
    ap.add_argument("--raw-only", action="store_true")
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

    resumed_ck: Optional[Dict[str, Any]] = None
    cfg = PureMelFlowConfig()
    if args.resume and args.resume.is_file():
        resumed_ck = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        sd_r = resumed_ck["model"] if "model" in resumed_ck else resumed_ck
        raw_cfg = dict(resumed_ck.get("cfg", {}))
        if "version" not in raw_cfg and "tone_emb.weight" not in sd_r:
            raw_cfg.update({
                "version": 6,
                "use_segmental_g2p": False,
                "use_pitch_energy": False,
                "use_frame_prior_refiner": False,
                "use_2d_freq_conv": False,
                "gaussian_source_cfg": False,
            })
        valid_f = set(PureMelFlowConfig.__dataclass_fields__.keys())
        cfg = PureMelFlowConfig(**{k: v for k, v in raw_cfg.items() if k in valid_f})

    pool = PackedSegmentalMelPool(args.shards_dir, use_segmental=cfg.use_segmental_g2p, raw_only=args.raw_only)
    ecapa_bank = load_ecapa_bank(args.ecapa_pt)
    if rank == 0:
        print(
            f"[PureMelFlow V{cfg.version} DDP] world={world} | studio={len(pool.studio_idx)}, found_raw={len(pool.found_raw_idx)}, "
            f"found_codec={len(pool.found_codec_idx)}, val={len(pool.val_items)}",
            flush=True,
        )

    model = Rwkv7MelFlowTTS(cfg).to(device=device)
    vocos: Optional[Rwkv7VocosVocoder] = None
    if rank == 0 and args.vocos_ckpt.is_file():
        vocos = Rwkv7VocosVocoder.from_checkpoint(args.vocos_ckpt, device=device, dtype=torch.bfloat16)

    start_step = 0
    best_val = 1e9
    is_resumed = resumed_ck is not None
    if resumed_ck is not None:
        sd_r = resumed_ck["model"] if "model" in resumed_ck else resumed_ck
        model.load_state_dict(sd_r, strict=True)
        start_step = 0 if args.reset_step else int(resumed_ck.get("step", 0))
        best_val = 1e9 if args.reset_step else float(resumed_ck.get("best_val", 1e9))
        del resumed_ck

    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(
            f"[PureMelFlowV7] Student params = {n_params:.2f}M (Segmental G2P + F0/Energy + Smooth Prior + 2D Flow, 0 Attention!)",
            flush=True,
        )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_s1, betas=(0.9, 0.98), weight_decay=1e-2)
    mod_ddp = DDP(model, device_ids=[local_rank], broadcast_buffers=False) if ddp else model
    raw_mod: Rwkv7MelFlowTTS = mod_ddp.module if ddp else mod_ddp  # type: ignore[assignment]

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

        sums = {"loss": 0.0, "cfm": 0.0, "prior": 0.0, "dur": 0.0, "pe": 0.0}
        cnt = 0
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(424242)
            torch.cuda.manual_seed_all(424242)
            for b0 in range(0, len(pool.val_items), 8):
                chunk = pool.val_items[b0 : b0 + 8]
                if not chunk:
                    continue
                ph_b, tm_b, wb_b, ll_b, ym_b, f0_b, uv_b, en_b, tl_b, ec_b, aid_b = pool.collate_entries(
                    chunk, device=device
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, m = target_m.forward_loss(
                        ph_b, ll_b, ym_b, tl_b, ec_b, aid_b,
                        tone_mods=tm_b, wb_flags=wb_b, f0_hz_gt=f0_b, uv_gt=uv_b, log_energy_gt=en_b,
                        diag_prior_w=0.02,
                    )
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
                        mel_hat, f0_hat = target_m.synthesize_mel(
                            txt, ec, anime_spk_id=aid, n_steps=16, return_f0=True
                        )
                        wav = vocos.decode_mel(mel_hat, f0_hz=f0_hat)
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
            lr_cur = args.lr_s1 * phase_lr(step - 1, args.s1_steps, warmup=450)
            has_raw = len(pool.found_raw_idx) > 0
            has_cod = len(pool.found_codec_idx) > 0
            if has_raw and has_cod:
                stu_prob, cod_prob = 0.54, 0.22
            elif has_raw:
                stu_prob, cod_prob = 0.72, 0.0
            elif has_cod:
                stu_prob, cod_prob = 0.75, 0.25
            else:
                stu_prob, cod_prob = 1.0, 0.0
        else:
            lr_cur = args.lr_s2 * phase_lr(step - args.s1_steps - 1, args.s2_steps, warmup=250)
            # Stage 2 strictly drops 12Hz-codec foundation (`cod_prob = 0.0`) so harmonics are 100% raw-24kHz clean!
            stu_prob = 0.88 if len(pool.found_raw_idx) > 0 else 1.0
            cod_prob = 0.0
            if step == args.s1_steps + 1:
                best_val = 1e9

        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        anneal_steps = min(3000.0, max(600.0, float(args.s1_steps) * 0.35))
        diag_w = 0.020 if (in_s2 or is_resumed) else max(0.025, 0.45 * (1.0 - min(1.0, float(step - 1) / anneal_steps)))

        ph_b, tm_b, wb_b, ll_b, ym_b, f0_b, uv_b, en_b, tl_b, ec_b, aid_b = pool.sample_bucketed_batch(
            args.batch_size, studio_prob=stu_prob, codec_prob=cod_prob, rng=rng, device=device
        )

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, m = mod_ddp(ph_b, ll_b, ym_b, tl_b, ec_b, aid_b, tm_b, wb_b, f0_b, uv_b, en_b, diag_w)
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5).item())
        opt.step()

        if rank == 0 and ema_sd is not None:
            d_ema = float(args.ema_decay) if is_resumed else min(float(args.ema_decay), float(step) / float(step + 15))
            with torch.no_grad():
                for k_e, v_cur in raw_mod.state_dict().items():
                    ema_sd[k_e].mul_(d_ema).add_(v_cur.detach().float(), alpha=1.0 - d_ema)

        if rank == 0 and (step % args.log_every == 0 or step == 1):
            el = time.time() - t0
            it_s = (step - start_step) / max(1e-3, el)
            eta_m = (tot_steps - step) / max(1e-3, it_s) / 60.0
            st_tag = "S2-Polish" if in_s2 else "S1-Studio"
            print(
                f"[PureMelFlowV7 {st_tag} {step:5d}/{tot_steps}] "
                f"loss={m['loss']:.4f} cfm={m['cfm']:.4f} prior={m['prior']:.4f} dur={m['dur']:.4f} pe={m['pe']:.4f} "
                f"diag={diag_w:.3f} lr={lr_cur:.2e} gnorm={gnorm:.2f} | {it_s:.2f} it/s ETA {eta_m:.1f}m",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.s1_steps or step == tot_steps:
            vm = evaluate_and_synth(step)
            if rank == 0:
                is_best = vm["loss"] < best_val
                if is_best:
                    best_val = vm["loss"]
                print(
                    f"  --> [VAL step {step}] loss={vm['loss']:.4f} (cfm={vm['cfm']:.4f}, prior={vm['prior']:.4f}, "
                    f"dur={vm['dur']:.4f}, pe={vm['pe']:.4f}) best={best_val:.4f} {'*BEST*' if is_best else ''}",
                    flush=True,
                )
                save_sd = (
                    {k: v.detach().cpu().float() for k, v in ema_sd.items()}
                    if ema_sd is not None
                    else {k: v.detach().cpu().float() for k, v in raw_mod.state_dict().items()}
                )
                payload = {
                    "arch": "rwkv7_pure_melflow_v6" if cfg.version == 6 else "rwkv7_pure_melflow_v7",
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
