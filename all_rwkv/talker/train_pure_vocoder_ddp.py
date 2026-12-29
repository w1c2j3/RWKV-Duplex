#!/usr/bin/env python3
"""DDP Trainer for 100% Pure Causal RWKV-7 + SnakeBeta 24kHz Vocoder (`Rwkv7CausalVocoder`).

Guarantees:
  - The student `Rwkv7CausalVocoder` has `0` Attention layers and `0` borrowed external tensors:
      * 16 from-scratch `nn.Embedding(2048, 256)` codebook tables + `CausalConv1d`,
      * 12-layer Pure Causal `RWKV-7` (`n_embd=768`) warm-started from `BlinkDL/rwkv7-g1d-0.1b`,
      * From-scratch strictly causal `SnakeBeta` multi-rate time-domain waveform generator (`1920x` -> `24 kHz`).
  - Training-time Teacher + Spectral + GAN Distillation (teacher, auxiliary projection heads, and GAN
    discriminators exist ONLY in this trainer and are NEVER saved into `best_pure_rwkv_vocoder.pt`!):
      1. Intermediate codebook latent distillation (`L_lat`) & 12L RWKV-7 contextual acoustic distillation (`L_ctx`),
      2. Multi-Resolution Log-Mel L1 (`45.0 * L_mel`) + Multi-Resolution Complex STFT Spectral Convergence (`2.0 * L_stft`),
      3. Multi-Period (`MPD`, periods `2,3,5,7,11`) + Multi-Resolution STFT (`MRD`) LSGAN + Feature-Matching Loss!
  - Exported checkpoint `best_pure_rwkv_vocoder.pt` loads with `0` `qwen_tts` / `transformers` imports!
"""
from __future__ import annotations

import os
from pathlib import Path

_lr_env = os.environ.get("LOCAL_RANK", "0")
_repo_root_early = Path(__file__).resolve().parents[2]
_cache_root = os.environ.get("RWKV_VOCODER_CACHE_ROOT", str(_repo_root_early / ".cache" / "pure_vocoder_compile"))
os.makedirs(f"{_cache_root}/inductor_r{_lr_env}", exist_ok=True)
os.makedirs(f"{_cache_root}/triton_r{_lr_env}", exist_ok=True)
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_cache_root}/inductor_r{_lr_env}")
os.environ.setdefault("TRITON_CACHE_DIR", f"{_cache_root}/triton_r{_lr_env}")

import argparse
from dataclasses import asdict
import datetime
import json
import math
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from all_rwkv.talker.pure_rwkv_vocoder import (
    MultiScaleMelSTFTLoss,
    PureVocoderConfig,
    Rwkv7CausalVocoder,
    VocoderMultiDiscriminator,
    discriminator_lsgan_loss,
    generator_lsgan_and_fm_loss,
)
from all_rwkv.talker.wkv7_cuda_talker import get_wkv7_cuda_ext


class AuxVocoderDistillHeads(nn.Module):
    """Training-only linear probes mapping student `(z_vq, h_rwkv)` to teacher `(z_q, h_pre)` dims.
    Discarded completely at checkpoint export!
    """

    def __init__(self, z_stu_dim: int, z_tea_dim: int, h_stu_dim: int, h_tea_dim: int) -> None:
        super().__init__()
        self.lat_proj = nn.Conv1d(z_stu_dim, z_tea_dim, kernel_size=1)
        self.ctx_proj = nn.Linear(h_stu_dim, h_tea_dim)

    def forward(self, z_vq: torch.Tensor, h_rwkv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.lat_proj(z_vq), self.ctx_proj(h_rwkv)


class OfflineCodecTeacher:
    """Strictly training-time offline waveform + latent teacher (`no_grad`, 0 weights in student!)."""

    def __init__(self, speech_tok_dir: Path, device: torch.device) -> None:
        from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer

        tok = Qwen3TTSTokenizer.from_pretrained(str(speech_tok_dir), device_map="cpu")
        # Keep SnakeBeta decoder (`1/exp(beta)` up to 360x across 29 layers) in FP32 to prevent -27.8 dB BF16 quantization hiss!
        self.dec = tok.model.decoder.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
        self.z_dim = int(tok.model.config.decoder_config.latent_dim)
        # Probe exact shapes on 4 dummy frames
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            dummy = torch.zeros((1, 16, 4), device=device, dtype=torch.long)
            zq = self.dec.quantizer.decode(dummy)
            hp = self.dec.pre_conv(zq).transpose(1, 2)
            ht = self.dec.pre_transformer(inputs_embeds=hp).last_hidden_state
            self.zq_dim = int(zq.shape[1])
            self.ht_dim = int(ht.shape[-1])
        self.device = device

    @torch.no_grad()
    def decode_targets(self, codes_btk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`codes_btk`: `[B, T, 16]` long -> `(y_24k [B, 1, 1920*T] f32, z_q [B, zq_dim, T] f32, h_t [B, T, ht_dim] f32)`."""
        c = codes_btk.transpose(1, 2).contiguous()  # [B, 16, T]
        with torch.amp.autocast("cuda", enabled=False):
            zq = self.dec.quantizer.decode(c)
            hp = self.dec.pre_conv(zq).transpose(1, 2)
            ht = self.dec.pre_transformer(inputs_embeds=hp).last_hidden_state
            x = ht.permute(0, 2, 1)
            for blocks in self.dec.upsample:
                for block in blocks:
                    x = block(x)
            wav = x
            for block in self.dec.decoder:
                wav = block(wav)
            wav = wav.clamp(-1.0, 1.0)
        return wav.float(), zq.float(), ht.float()


class CodesPool:
    """In-memory compact `int16` 16-codebook pool (~767 MB for all 533 hours!) with balanced domain sampling."""

    def __init__(self, crop_frames: int = 24) -> None:
        self.crop_frames = crop_frames
        self.pools: Dict[str, List[ Tuple[torch.Tensor, torch.Tensor] ]] = {"zh": [], "en": [], "studio": []}
        self.val_clips: List[torch.Tensor] = []

    def add_pt_dir(self, pt_dir: Path, domain: str, val_per_shard: int = 4) -> int:
        if not pt_dir.is_dir():
            return 0
        tot = 0
        for sp in sorted(pt_dir.glob("*.pt")):
            d = torch.load(str(sp), map_location="cpu", weights_only=False)
            cf: torch.Tensor = d["codes_flat"].to(torch.int16).contiguous()
            offs: torch.Tensor = d["code_offsets"].to(torch.int64).contiguous()
            n = int(offs.numel() - 1)
            added_v = 0
            for i in range(n):
                c0, c1 = int(offs[i]), int(offs[i + 1])
                if c1 - c0 >= self.crop_frames + 4:
                    self.val_clips.append(cf[c0 : c0 + self.crop_frames].long().clone())
                    added_v += 1
                    if added_v >= val_per_shard:
                        break
            self.pools[domain].append((cf, offs))
            tot += n
            del d
        return tot

    def add_jsonl(self, jsonl_path: Path, domain: str, is_val: bool = False) -> int:
        if not jsonl_path.is_file():
            return 0
        c_list: List[torch.Tensor] = []
        offs = [0]
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                codes = r.get("audio_codes")
                if not codes or len(codes) < 8:
                    continue
                ct = torch.tensor(codes, dtype=torch.int16)
                if is_val:
                    if ct.shape[0] >= self.crop_frames:
                        self.val_clips.append(ct[: self.crop_frames].long())
                else:
                    c_list.append(ct)
                    offs.append(offs[-1] + int(ct.shape[0]))
        if c_list and not is_val:
            self.pools[domain].append((torch.cat(c_list, dim=0).contiguous(), torch.tensor(offs, dtype=torch.int64)))
        return len(c_list)

    def sample_batch(self, batch_size: int, rng: random.Random) -> torch.Tensor:
        T = self.crop_frames
        active_domains = [k for k, v in self.pools.items() if v]
        weights = {"zh": 0.40, "en": 0.25, "studio": 0.35}
        w_list = [weights.get(k, 0.33) for k in active_domains]

        out = torch.empty((batch_size, T, 16), dtype=torch.long)
        for b in range(batch_size):
            dom = rng.choices(active_domains, weights=w_list, k=1)[0]
            cf, offs = rng.choice(self.pools[dom])
            n_u = int(offs.numel() - 1)
            for _ in range(8):
                ui = rng.randrange(n_u)
                c0, c1 = int(offs[ui]), int(offs[ui + 1])
                L = c1 - c0
                if L >= T:
                    st = c0 + (rng.randrange(L - T + 1) if L > T else 0)
                    out[b] = cf[st : st + T].long()
                    break
                elif L >= 8:
                    seg = cf[c0:c1].long()
                    reps = (T + L - 1) // L
                    out[b] = seg.repeat(reps, 1)[:T]
                    break
            else:
                out[b] = cf[:T].long()
        return out


@torch.no_grad()
def evaluate_vocoder(
    raw_voc: Rwkv7CausalVocoder,
    teacher: OfflineCodecTeacher,
    mel_stft: MultiScaleMelSTFTLoss,
    val_clips: List[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    raw_voc.eval()
    tot_mel, tot_stft, n_b = 0.0, 0.0, 0
    for s0 in range(0, min(96, len(val_clips)), batch_size):
        batch = val_clips[s0 : s0 + batch_size]
        if not batch:
            continue
        codes = torch.stack(batch, dim=0).to(device, non_blocking=True)
        y_tea, _, _ = teacher.decode_targets(codes)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_hat = raw_voc(codes).float()
        lm, ls = mel_stft(y_hat, y_tea)
        tot_mel += float(lm.item())
        tot_stft += float(ls.item())
        n_b += 1
    raw_voc.train()
    d = float(max(1, n_b))
    return {"val_mel_l1": tot_mel / d, "val_stft": tot_stft / d}


def main(argv: Optional[Sequence[str]] = None) -> int:
    data_default = Path(os.environ.get("ALL_RWKV_DATA_ROOT", "./data/rwkv_speech_all_rwkv"))
    ap = argparse.ArgumentParser(description="DDP Trainer for 100% Pure RWKV-7 + SnakeBeta 24kHz Vocoder")
    ap.add_argument("--rwkv-0p1b-pth", required=True)
    ap.add_argument("--teacher-speech-tok", required=True)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--emilia-dir", default=str(data_default / "shards/emilia_12hz"))
    ap.add_argument("--libritts-dir", default=str(data_default / "shards/libritts_12hz"))
    ap.add_argument("--anime-en-cs-dir", default=str(data_default / "shards/anime8_en_cs"))
    ap.add_argument("--anime-zh-train", default=str(data_default / "datasets_raw/anime8_meta/train_codes.jsonl"))
    ap.add_argument("--anime-zh-val", default=str(data_default / "datasets_raw/anime8_meta/val_codes.jsonl"))
    ap.add_argument("--out-dir", required=True)

    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--disc-start-step", type=int, default=1500)
    ap.add_argument("--crop-frames", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr-gen", type=float, default=2.5e-4)
    ap.add_argument("--lr-disc", type=float, default=2.0e-4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args(argv)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
    device = torch.device(f"cuda:{local_rank}")

    for r_i in range(world_size):
        if local_rank == r_i:
            assert get_wkv7_cuda_ext() is not None, f"Rank {local_rank} failed compiling WKV-7 CUDA extension!"
        if is_ddp:
            dist.barrier()

    rng = random.Random(args.seed + local_rank * 9973)
    torch.manual_seed(args.seed + local_rank)
    torch.cuda.manual_seed_all(args.seed + local_rank)

    out_dir = Path(args.out_dir)
    if local_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    pool = CodesPool(crop_frames=args.crop_frames)
    n_em = pool.add_pt_dir(Path(args.emilia_dir), "zh", val_per_shard=4)
    n_lb = pool.add_pt_dir(Path(args.libritts_dir), "en", val_per_shard=2)
    n_ae = pool.add_pt_dir(Path(args.anime_en_cs_dir), "studio", val_per_shard=6)
    n_az = pool.add_jsonl(Path(args.anime_zh_train), "studio", is_val=False)
    pool.add_jsonl(Path(args.anime_zh_val), "studio", is_val=True)

    if local_rank == 0:
        print(
            f"[PureVocoder] Loaded codes pool: emilia={n_em:,}, libritts={n_lb:,}, anime_en_cs={n_ae:,}, "
            f"anime_zh={n_az:,} | val_clips={len(pool.val_clips)}",
            flush=True,
        )

    cfg = PureVocoderConfig()
    raw_voc = Rwkv7CausalVocoder.build(cfg, rwkv_0p1b_pth=args.rwkv_0p1b_pth)
    if args.init_ckpt and Path(args.init_ckpt).is_file():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        raw_voc.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
        if local_rank == 0:
            print(f"[PureVocoder] Warm-started from {args.init_ckpt}", flush=True)
    raw_voc = raw_voc.to(device=device)

    for m_name, m_sub in raw_voc.named_modules():
        c_low = m_sub.__class__.__name__.lower()
        assert "transformer" not in c_low and "multihead" not in c_low and "xattn" not in c_low, f"Impure module {m_name}"

    teacher = OfflineCodecTeacher(Path(args.teacher_speech_tok), device)
    aux_heads = AuxVocoderDistillHeads(cfg.vq_embed_dim, teacher.zq_dim, cfg.rwkv_dim, teacher.ht_dim).to(device)
    raw_disc = VocoderMultiDiscriminator().to(device)
    mel_stft = MultiScaleMelSTFTLoss(sample_rate=cfg.sample_rate).to(device)

    voc_ddp: nn.Module = DDP(raw_voc, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else raw_voc
    aux_ddp: nn.Module = DDP(aux_heads, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else aux_heads
    disc_ddp: nn.Module = DDP(raw_disc, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else raw_disc

    opt_g = torch.optim.AdamW(
        list(raw_voc.parameters()) + list(aux_heads.parameters()),
        lr=args.lr_gen,
        betas=(0.8, 0.99),
        weight_decay=0.01,
    )
    opt_d = torch.optim.AdamW(raw_disc.parameters(), lr=args.lr_disc, betas=(0.8, 0.99), weight_decay=0.01)

    if local_rank == 0:
        n_p = sum(p.numel() for p in raw_voc.parameters())
        print(
            f"[PureVocoder] Pure RWKV-7 + SnakeBeta Params: {n_p/1e6:.2f}M | Max steps: {args.max_steps} "
            f"(GAN active from step {args.disc_start_step})",
            flush=True,
        )

    best_mel = float("inf")
    best_gan_reset = False
    t0 = time.perf_counter()

    for step in range(1, args.max_steps + 1):
        # Cosine LR decay to 0.15x
        prog = float(step) / float(max(1, args.max_steps))
        lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt_g.param_groups:
            g["lr"] = args.lr_gen * lr_mult
        for g in opt_d.param_groups:
            g["lr"] = args.lr_disc * lr_mult

        codes = pool.sample_batch(args.batch_size, rng).to(device, non_blocking=True)
        y_tea, zq_tea, ht_tea = teacher.decode_targets(codes)

        use_gan = step >= args.disc_start_step

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_hat, z_vq, h_rwkv = voc_ddp(codes, return_latents=True)

        # 1. Discriminator update
        loss_d_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_dr, y_dg, _, _ = disc_ddp(y_tea, y_hat.detach())
                loss_d = discriminator_lsgan_loss(y_dr, y_dg)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(raw_disc.parameters(), 5.0)
            opt_d.step()
            loss_d_val = float(loss_d.item())

        # 2. Generator + Pure RWKV-7 update
        opt_g.zero_grad(set_to_none=True)
        assert y_hat.shape == y_tea.shape, f"Waveform shape mismatch: student {y_hat.shape} vs teacher {y_tea.shape}"
        loss_mel, loss_stft = mel_stft(y_hat.float(), y_tea)

        zp, hp = aux_ddp(z_vq.float(), h_rwkv.float())

        loss_lat = F.l1_loss(zp, zq_tea) + (1.0 - F.cosine_similarity(zp, zq_tea, dim=1, eps=1e-8)).mean()
        loss_ctx = F.l1_loss(hp, ht_tea) + (1.0 - F.cosine_similarity(hp, ht_tea, dim=-1, eps=1e-8)).mean()

        # Gently decay auxiliary feature weight from 2.0 -> 0.4 so waveform/GAN loss dominates fine details
        w_aux = max(0.4, 2.0 * (1.0 - 0.8 * prog))
        loss_adv = torch.zeros((), device=device, dtype=torch.float32)
        loss_fm = torch.zeros((), device=device, dtype=torch.float32)

        if use_gan:
            raw_disc.requires_grad_(False)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, y_dg_g, fmap_r, fmap_g = raw_disc(y_tea, y_hat)
                    loss_adv, loss_fm = generator_lsgan_and_fm_loss(y_dg_g, fmap_r, fmap_g)
            finally:
                raw_disc.requires_grad_(True)

        loss_g = 45.0 * loss_mel + 2.0 * loss_stft + w_aux * (loss_lat + loss_ctx) + loss_adv + loss_fm
        loss_g.backward()
        gnorm = float(
            torch.nn.utils.clip_grad_norm_(
                list(raw_voc.parameters()) + list(aux_heads.parameters()),
                2.0,
            ).item()
        )
        if math.isfinite(gnorm):
            opt_g.step()

        if local_rank == 0 and (step == 1 or step % args.log_every == 0):
            el = time.perf_counter() - t0
            sps = step / max(el, 1e-3)
            eta_m = (args.max_steps - step) / max(sps, 1e-6) / 60.0
            print(
                f"[PureVocoder step {step:5d}/{args.max_steps}] "
                f"mel={loss_mel.item():.4f} stft={loss_stft.item():.4f} lat={loss_lat.item():.3f} "
                f"ctx={loss_ctx.item():.3f} adv={loss_adv.item():.3f} fm={loss_fm.item():.3f} d={loss_d_val:.3f} "
                f"| {sps:.2f} it/s ETA {eta_m:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            if is_ddp:
                dist.barrier()
            if local_rank == 0:
                v_met = evaluate_vocoder(raw_voc, teacher, mel_stft, pool.val_clips, args.batch_size, device)
                print(
                    f"  >>> [VAL step {step}] val_mel_l1={v_met['val_mel_l1']:.4f} val_stft={v_met['val_stft']:.4f}",
                    flush=True,
                )
                payload = {
                    "arch": "rwkv7_pure_causal_vocoder_v1",
                    "zero_attention": True,
                    "zero_borrowed_weights": True,
                    "step": step,
                    "cfg": asdict(cfg),
                    "val_metrics": v_met,
                    "model": {k: v.detach().cpu() for k, v in raw_voc.state_dict().items()},
                }
                torch.save(payload, out_dir / "latest.pt")
                if not use_gan:
                    torch.save(payload, out_dir / "pre_gan.pt")
                elif not best_gan_reset and step >= args.disc_start_step + args.eval_every:
                    best_mel = float("inf")
                    best_gan_reset = True
                if v_met["val_mel_l1"] < best_mel:
                    best_mel = v_met["val_mel_l1"]
                    torch.save(payload, out_dir / "best.pt")
                    print(
                        f"  *** Saved new best Pure RWKV-7 Vocoder -> {out_dir / 'best.pt'} (mel_l1={best_mel:.4f}) ***",
                        flush=True,
                    )
                with (out_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": step, **v_met}, ensure_ascii=False) + "\n")
            if is_ddp:
                dist.barrier()

    if is_ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
