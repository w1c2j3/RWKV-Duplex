#!/usr/bin/env python3
"""4-GPU DDP Trainer for 100% Pure RWKV-7 + ConvNeXt iSTFT 24kHz Vocoder (`Rwkv7VocosVocoder`).

Trains `Rwkv7VocosVocoder` (`100-bin Log-Mel @ 93.75 Hz -> 24 kHz PCM via iSTFT`, `0` Attention layers,
`0` ConvTranspose1d checkerboard upsampling, `0` borrowed weights) across balanced bilingual + 8-character
studio audio (`anime8_meta` ZH + `anime8_en_cs` EN/CS + `emilia_12hz` ZH + `libritts_12hz` EN):
  1. Direct `n_fft=1024` STFT Log-Magnitude L1 (`12.0 * L_mag`),
  2. Multi-Scale Log-Mel L1 (`45.0 * L_mel`) + Multi-Resolution STFT Convergence (`2.5 * L_stft`),
  3. Multi-Period (`MPD`) + Multi-Resolution Complex STFT (`MRD`) LSGAN + Feature-Matching Loss!

Saves self-contained `best.pt` (`0` `qwen_tts`/`transformers` imports) and periodic `val_wavs/*.wav`
for direct human/agent ear inspection.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import datetime
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Tuple

import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from all_rwkv.talker.pure_rwkv_vocoder import (
    MultiScaleMelSTFTLoss,
    VocoderMultiDiscriminator,
    discriminator_lsgan_loss,
    generator_lsgan_and_fm_loss,
)
from all_rwkv.talker.pure_rwkv_vocos import PureVocosConfig, Rwkv7VocosVocoder
from all_rwkv.talker.train_pure_vocoder_ddp import OfflineCodecTeacher
from all_rwkv.talker.wkv7_cuda_talker import get_wkv7_cuda_ext


class BalancedCodesPool:
    """In-memory compact `int16` 16-codebook pool across Studio Anime8 (ZH+EN/CS), Emilia ZH, and LibriTTS EN."""

    def __init__(self, crop_frames: int = 16) -> None:
        self.crop_frames = crop_frames  # 16 * 1920 = 30,720 samples = 1.28s = 121 Mel frames!
        self.pools: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {
            "studio": [],
            "zh": [],
            "en": [],
        }
        self.val_named: List[Tuple[str, torch.Tensor]] = []

    def add_pt_dir(self, pt_dir: Path, domain: str, val_limit: int = 4) -> int:
        if not pt_dir.is_dir():
            return 0
        tot = 0
        for sp in sorted(pt_dir.glob("*.pt")):
            d = torch.load(str(sp), map_location="cpu", weights_only=False)
            cf = d["codes_flat"].to(torch.int16).contiguous()
            offs = d["code_offsets"].to(torch.int64).contiguous()
            spks = d.get("speakers", [""] * (offs.numel() - 1))
            n = int(offs.numel() - 1)
            if len(self.val_named) < 16 and domain == "studio":
                seen = {k for k, _ in self.val_named}
                for i in range(n):
                    c0, c1 = int(offs[i]), int(offs[i + 1])
                    tag = f"{spks[i]}_en"
                    if (c1 - c0) >= 32 and tag not in seen:
                        self.val_named.append((tag, cf[c0 : min(c1, c0 + 64)].long().clone()))
                        seen.add(tag)
                        if len(self.val_named) >= 16:
                            break
            self.pools[domain].append((cf, offs))
            tot += n
        return tot

    def add_anime_jsonl(self, jsonl_path: Path) -> int:
        if not jsonl_path.is_file():
            return 0
        codes_list: List[torch.Tensor] = []
        offs = [0]
        seen = {k for k, _ in self.val_named}
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ac = r.get("audio_codes", r.get("codes"))
            if not ac or len(ac) < self.crop_frames:
                continue
            t_c = torch.tensor(ac, dtype=torch.int16)
            spk = str(r.get("speaker", "march7th"))
            tag = f"{spk}_zh"
            if len(ac) >= 36 and tag not in seen:
                self.val_named.append((tag, t_c[: min(len(ac), 72)].long().clone()))
                seen.add(tag)
            codes_list.append(t_c)
            offs.append(offs[-1] + t_c.shape[0])
        if not codes_list:
            return 0
        cf = torch.cat(codes_list, dim=0).contiguous()
        off_t = torch.tensor(offs, dtype=torch.int64)
        self.pools["studio"].append((cf, off_t))
        return len(codes_list)

    def sample_batch(self, batch_size: int, rng: random.Random, device: torch.device) -> torch.Tensor:
        weights = [("studio", 0.42), ("zh", 0.30), ("en", 0.28)]
        avail = [(k, w) for k, w in weights if self.pools[k]]
        doms = [k for k, _ in avail]
        probs = [w for _, w in avail]

        crops: List[torch.Tensor] = []
        cf_need = self.crop_frames
        while len(crops) < batch_size:
            dom = rng.choices(doms, weights=probs, k=1)[0]
            cf, offs = rng.choice(self.pools[dom])
            n_u = int(offs.numel() - 1)
            for _ in range(12):
                idx = rng.randrange(n_u)
                c0, c1 = int(offs[idx]), int(offs[idx + 1])
                L = c1 - c0
                if L >= cf_need:
                    st = c0 + (rng.randint(0, L - cf_need) if L > cf_need else 0)
                    crops.append(cf[st : st + cf_need].long())
                    break
            else:
                idx = rng.randrange(n_u)
                c0, c1 = int(offs[idx]), int(offs[idx + 1])
                piece = cf[c0:c1].long()
                if piece.shape[0] == 0:
                    continue
                reps = (cf_need + piece.shape[0] - 1) // piece.shape[0]
                crops.append(piece.repeat(reps, 1)[:cf_need])
        return torch.stack(crops, dim=0).to(device=device, non_blocking=True)


def cosine_lr(step: int, total_steps: int, warmup: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = min(1.0, float(step - warmup) / float(max(1, total_steps - warmup)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emilia-dir", type=Path, required=True)
    ap.add_argument("--libritts-dir", type=Path, required=True)
    ap.add_argument("--anime-en-dir", type=Path, required=True)
    ap.add_argument("--anime-zh-jsonl", type=Path, required=True)
    ap.add_argument("--speech-tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--crop-frames", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=32000)
    ap.add_argument("--gan-start-step", type=int, default=1000)
    ap.add_argument("--lr-g", type=float, default=2.0e-4)
    ap.add_argument("--lr-d", type=float, default=6.0e-5)
    ap.add_argument("--adv-weight", type=float, default=0.25)
    ap.add_argument("--fm-weight", type=float, default=0.35)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--reset-step", action="store_true")
    ap.add_argument("--warmup-steps", type=int, default=200)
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
    if ddp:
        dist.barrier()
    if local_rank != 0:
        get_wkv7_cuda_ext()
    if ddp:
        dist.barrier()

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "val_wavs").mkdir(parents=True, exist_ok=True)

    pool = BalancedCodesPool(crop_frames=args.crop_frames)
    n_azh = pool.add_anime_jsonl(args.anime_zh_jsonl)
    n_aen = pool.add_pt_dir(args.anime_en_dir, "studio")
    n_zh = pool.add_pt_dir(args.emilia_dir, "zh")
    n_en = pool.add_pt_dir(args.libritts_dir, "en")
    if rank == 0:
        print(
            f"[PureVocos DDP] world={world} | studio_zh={n_azh}, studio_en={n_aen}, zh={n_zh}, en={n_en}, val_wavs={len(pool.val_named)}",
            flush=True,
        )

    teacher = OfflineCodecTeacher(args.speech_tokenizer_dir, device=device)
    cfg = PureVocosConfig()
    voc = Rwkv7VocosVocoder(cfg).to(device=device)
    disc = VocoderMultiDiscriminator().to(device=device)
    mel_stft_loss = MultiScaleMelSTFTLoss(sample_rate=24000).to(device=device)

    start_step = 0
    best_mel = 1e9
    if args.resume and args.resume.is_file():
        ck = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        voc.load_state_dict(ck["model"], strict=True)
        if "disc" in ck and not args.reset_step:
            disc.load_state_dict(ck["disc"], strict=False)
        start_step = 0 if args.reset_step else int(ck.get("step", 0))
        best_mel = float(ck.get("best_val_mel", ck.get("val_mel_l1", 1e9)))

    if rank == 0:
        n_params = sum(p.numel() for p in voc.parameters()) / 1e6
        print(f"[PureVocos] Student params = {n_params:.2f}M (`0` Attention, `0` ConvTranspose1d, `0` Borrowed!)", flush=True)

    opt_g = torch.optim.AdamW(voc.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-2)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-2)

    voc_ddp = DDP(voc, device_ids=[local_rank], broadcast_buffers=False) if ddp else voc
    disc_ddp = DDP(disc, device_ids=[local_rank], broadcast_buffers=False) if ddp else disc
    raw_voc: Rwkv7VocosVocoder = voc_ddp.module if ddp else voc_ddp  # type: ignore[assignment]
    raw_disc: VocoderMultiDiscriminator = disc_ddp.module if ddp else disc_ddp  # type: ignore[assignment]

    rng = random.Random(args.seed + rank * 10007 + start_step)
    t0 = time.time()

    @torch.no_grad()
    def evaluate(cur_step: int) -> Tuple[float, float]:
        raw_voc.eval()
        mels, mags = [], []
        for idx, (tag, c_clip) in enumerate(pool.val_named):
            c_b = c_clip.unsqueeze(0).to(device=device)
            y_gt, _, _ = teacher.decode_targets(c_b)
            mel_in, log_mag_gt = raw_voc.mel_frontend.extract_mel_and_logmag(y_gt)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_hat, log_mag_hat = raw_voc(mel_in, target_wav_len=y_gt.shape[-1], return_spec=True)
            ml, _ = mel_stft_loss(y_hat.float(), y_gt.float())
            mgl = F.l1_loss(log_mag_hat.float(), log_mag_gt.float())
            mels.append(float(ml.item()))
            mags.append(float(mgl.item()))
            if rank == 0 and idx < 8:
                sf.write(
                    str(args.out_dir / "val_wavs" / f"step{cur_step:06d}_{tag}.wav"),
                    y_hat[0, 0].float().cpu().numpy(),
                    24000,
                )
        raw_voc.train()
        return sum(mels) / max(1, len(mels)), sum(mags) / max(1, len(mags))

    for step in range(start_step + 1, args.max_steps + 1):
        mult = cosine_lr(step - 1, args.max_steps, args.warmup_steps)
        for pg in opt_g.param_groups:
            pg["lr"] = args.lr_g * mult
        for pg in opt_d.param_groups:
            pg["lr"] = args.lr_d * mult

        codes_b = pool.sample_batch(args.batch_size, rng, device)
        y_gt, _, _ = teacher.decode_targets(codes_b)  # [B, 1, 30720]
        mel_in, log_mag_gt = raw_voc.mel_frontend.extract_mel_and_logmag(y_gt)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_hat, log_mag_hat = voc_ddp(mel_in, target_wav_len=y_gt.shape[-1], return_spec=True)

        use_gan = step >= args.gan_start_step
        loss_d_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                real_s, fake_s, _, _ = disc_ddp(y_gt, y_hat.detach())
                loss_d = discriminator_lsgan_loss(real_s, fake_s)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), args.grad_clip)
            opt_d.step()
            loss_d_val = float(loss_d.item())

        opt_g.zero_grad(set_to_none=True)
        loss_mel, loss_stft = mel_stft_loss(y_hat.float(), y_gt.float())
        loss_mag = F.l1_loss(log_mag_hat.float(), log_mag_gt.float())
        loss_g = 45.0 * loss_mel + 2.5 * loss_stft + 12.0 * loss_mag
        loss_adv_val, loss_fm_val = 0.0, 0.0
        if use_gan:
            raw_disc.requires_grad_(False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, fake_s_g, real_f_g, fake_f_g = raw_disc(y_gt, y_hat)
                loss_adv, loss_fm = generator_lsgan_and_fm_loss(fake_s_g, real_f_g, fake_f_g)
            raw_disc.requires_grad_(True)
            loss_g = loss_g + args.adv_weight * loss_adv + args.fm_weight * loss_fm
            loss_adv_val = float(loss_adv.item())
            loss_fm_val = float(loss_fm.item())

        if not torch.isfinite(loss_g):
            opt_g.zero_grad(set_to_none=True)
            continue
        loss_g.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(voc.parameters(), args.grad_clip).item())
        opt_g.step()

        if rank == 0 and (step % args.log_every == 0 or step == 1):
            el = time.time() - t0
            it_s = (step - start_step) / max(1e-3, el)
            eta_m = (args.max_steps - step) / max(1e-3, it_s) / 60.0
            print(
                f"[PureVocos step {step:5d}/{args.max_steps}] "
                f"mel={loss_mel.item():.4f} mag={loss_mag.item():.4f} stft={loss_stft.item():.4f} "
                f"d={loss_d_val:.3f} adv={loss_adv_val:.3f} fm={loss_fm_val:.3f} "
                f"gnorm={gnorm:.2f} | {it_s:.2f} it/s ETA {eta_m:.1f}m",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.max_steps:
            val_mel, val_mag = evaluate(step)
            if rank == 0:
                is_best = val_mel < best_mel
                if is_best:
                    best_mel = val_mel
                print(
                    f"  --> [VAL step {step}] val_mel_l1={val_mel:.4f} val_mag_l1={val_mag:.4f} "
                    f"(best={best_mel:.4f}) {'*BEST*' if is_best else ''}",
                    flush=True,
                )
                pure_payload = {
                    "arch": "rwkv7_pure_vocos_24k",
                    "step": step,
                    "val_mel_l1": val_mel,
                    "val_mag_l1": val_mag,
                    "best_val_mel": best_mel,
                    "cfg": asdict(cfg),
                    "model": {k: v.detach().cpu().to(torch.bfloat16) for k, v in raw_voc.state_dict().items()},
                }
                torch.save(pure_payload, str(args.out_dir / "last_pure_vocos_24k.pt"))
                if is_best:
                    torch.save(pure_payload, str(args.out_dir / "best.pt"))
            if ddp:
                dist.barrier()

    if ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
