#!/usr/bin/env python3
"""4-GPU Parallel Studio-Clean 100-Bin Mel Shard Extractor (`extract_melflow_shards_ddp.py`).

Decodes `12.5 Hz` 16-codebook shards on GPU into exact `24,000 Hz` waveforms and extracts normalized
`100-bin Log-Mel` (`93.75 Hz`, `n_fft=1024, hop=256`, `float16`) + sanitized bilingual `ph_ids` once,
eliminating all on-the-fly waveform decoder overhead during `Rwkv7MelFlowTTS` training:
  1. `100%` of `anime8_meta/train_codes.jsonl` (8-character studio Mandarin),
  2. `100%` of `anime8_en_cs/*.pt` (8-character studio English & Code-Switching),
  3. `100%` of `libritts_12hz/*.pt` (studio 24 kHz English),
  4. Top `--max-emilia` highest-DNSMOS (`>= --min-dnsmos`) utterances from `emilia_12hz/*.pt`
     (filters out breathy/reverberant/low-SNR clips so the acoustic model learns crisp studio voice!).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from all_rwkv.talker.g2p_bilingual import text_to_phoneme_ids
from all_rwkv.talker.pure_data_optim import load_ecapa_bank
from all_rwkv.talker.pure_rwkv_melflow import sanitize_tts_text
from all_rwkv.talker.pure_rwkv_talker import SPEAKER_IDS
from all_rwkv.talker.pure_rwkv_vocos import MelFrontend24k
from all_rwkv.talker.train_pure_vocoder_ddp import OfflineCodecTeacher


def _prepare_jobs(
    emilia_dir: Path,
    libritts_dir: Path,
    anime_en_dir: Path,
    anime_zh_jsonl: Path,
    ecapa_bank: Dict[str, torch.Tensor],
    min_dnsmos: float,
    max_emilia: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    studio_jobs: List[Dict[str, Any]] = []
    found_jobs: List[Dict[str, Any]] = []

    # 1. Studio Anime8 Mandarin (`train_codes.jsonl`)
    if anime_zh_jsonl.is_file():
        for line in anime_zh_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            spk = str(r.get("speaker", "")).lower()
            if spk not in SPEAKER_IDS:
                continue
            ac = r.get("audio_codes", r.get("codes"))
            if not ac or not (10 <= len(ac) <= 165):
                continue
            clean_txt = sanitize_tts_text(str(r.get("text", "")))
            pids = text_to_phoneme_ids(clean_txt)
            t_mel_est = int(round(len(ac) * 1920 / 256)) + 1
            if len(pids) < 4 or len(pids) > 360 or t_mel_est < len(pids) + 4:
                continue
            ec = ecapa_bank.get(spk)
            if ec is None:
                ec = torch.zeros(1024, dtype=torch.float16)
                ec[SPEAKER_IDS[spk]] = 1.0
            studio_jobs.append({
                "text": clean_txt,
                "ph_ids": pids,
                "speaker": spk,
                "anime_id": SPEAKER_IDS[spk] + 1,
                "ecapa": ec.to(torch.float16),
                "codes": torch.tensor(ac, dtype=torch.int16),
            })

    # 2. Studio Anime8 English & Code-Switching (`anime8_en_cs/*.pt`)
    if anime_en_dir.is_dir():
        for sp in sorted(anime_en_dir.glob("*.pt")):
            d = torch.load(str(sp), map_location="cpu", weights_only=False)
            n = int(d["n_utts"])
            offs = d["code_offsets"]
            cf = d["codes_flat"].to(torch.int16)
            ec_mat = d["ecapa"].to(torch.float16)
            texts = d["texts"]
            spks = d["speakers"]
            for i in range(n):
                c0, c1 = int(offs[i]), int(offs[i + 1])
                L_c = c1 - c0
                spk = str(spks[i]).lower()
                if spk not in SPEAKER_IDS or not (10 <= L_c <= 165):
                    continue
                clean_txt = sanitize_tts_text(str(texts[i]))
                pids = text_to_phoneme_ids(clean_txt)
                t_mel_est = int(round(L_c * 7.5)) + 1
                if len(pids) < 4 or len(pids) > 360 or t_mel_est < len(pids) + 4:
                    continue
                ec = ecapa_bank.get(spk, ec_mat[i])
                studio_jobs.append({
                    "text": clean_txt,
                    "ph_ids": pids,
                    "speaker": spk,
                    "anime_id": SPEAKER_IDS[spk] + 1,
                    "ecapa": ec.to(torch.float16),
                    "codes": cf[c0:c1].clone(),
                })

    # 3. Studio English Foundation (`libritts_12hz/*.pt`)
    if libritts_dir.is_dir():
        for sp in sorted(libritts_dir.glob("*.pt")):
            d = torch.load(str(sp), map_location="cpu", weights_only=False)
            n = int(d["n_utts"])
            offs = d["code_offsets"]
            cf = d["codes_flat"].to(torch.int16)
            ec_mat = d["ecapa"].to(torch.float16)
            texts = d["texts"]
            spks = d.get("speakers", ["ltts"] * n)
            for i in range(n):
                c0, c1 = int(offs[i]), int(offs[i + 1])
                L_c = c1 - c0
                if not (12 <= L_c <= 145):
                    continue
                clean_txt = sanitize_tts_text(str(texts[i]))
                pids = text_to_phoneme_ids(clean_txt)
                t_mel_est = int(round(L_c * 7.5)) + 1
                if len(pids) < 5 or len(pids) > 340 or t_mel_est < len(pids) + 4:
                    continue
                found_jobs.append({
                    "text": clean_txt,
                    "ph_ids": pids,
                    "speaker": str(spks[i]),
                    "anime_id": 0,
                    "ecapa": ec_mat[i].clone(),
                    "codes": cf[c0:c1].clone(),
                })

    # 4. Top-DNSMOS Studio-Clarity Mandarin/CS Foundation (`emilia_12hz/*.pt`)
    emilia_cands: List[Tuple[float, Dict[str, Any]]] = []
    if emilia_dir.is_dir():
        for sp in sorted(emilia_dir.glob("*.pt")):
            d = torch.load(str(sp), map_location="cpu", weights_only=False)
            n = int(d["n_utts"])
            offs = d["code_offsets"]
            cf = d["codes_flat"].to(torch.int16)
            ec_mat = d["ecapa"].to(torch.float16)
            texts = d["texts"]
            spks = d.get("speakers", ["emilia"] * n)
            mos = d.get("dnsmos")
            for i in range(n):
                score = float(mos[i].item()) if mos is not None else 3.5
                if score < min_dnsmos:
                    continue
                c0, c1 = int(offs[i]), int(offs[i + 1])
                L_c = c1 - c0
                if not (12 <= L_c <= 140):
                    continue
                raw_t = str(texts[i]).strip()
                if len(raw_t) < 4 or len(raw_t) > 95:
                    continue
                emilia_cands.append((
                    score,
                    {
                        "raw_text": raw_t,
                        "speaker": str(spks[i]),
                        "ecapa": ec_mat[i].clone(),
                        "codes": cf[c0:c1].clone(),
                        "L_c": L_c,
                    },
                ))
    emilia_cands.sort(key=lambda x: x[0], reverse=True)
    kept_em = 0
    for _, item in emilia_cands:
        if kept_em >= max_emilia:
            break
        clean_txt = sanitize_tts_text(item["raw_text"])
        pids = text_to_phoneme_ids(clean_txt)
        t_mel_est = int(round(item["L_c"] * 7.5)) + 1
        if len(pids) < 5 or len(pids) > 340 or t_mel_est < len(pids) + 4:
            continue
        found_jobs.append({
            "text": clean_txt,
            "ph_ids": pids,
            "speaker": item["speaker"],
            "anime_id": 0,
            "ecapa": item["ecapa"],
            "codes": item["codes"],
        })
        kept_em += 1

    return studio_jobs, found_jobs


@torch.no_grad()
def _decode_and_pack_shard(
    jobs: List[Dict[str, Any]],
    teacher: OfflineCodecTeacher,
    mel_fe: MelFrontend24k,
    device: torch.device,
    out_path: Path,
    batch_size: int = 32,
) -> Tuple[int, float]:
    if not jobs:
        return 0, 0.0
    # Sort by codec length for near-zero padding inside teacher batch decode
    jobs_sorted = sorted(jobs, key=lambda j: int(j["codes"].shape[0]))
    mel_chunks: List[torch.Tensor] = []
    offs = [0]
    ph_list: List[List[int]] = []
    texts: List[str] = []
    spks: List[str] = []
    aids: List[int] = []
    ecapas: List[torch.Tensor] = []

    for b0 in range(0, len(jobs_sorted), batch_size):
        batch = jobs_sorted[b0 : b0 + batch_size]
        lens = [int(it["codes"].shape[0]) for it in batch]
        max_c = max(lens)
        c_pad = torch.zeros((len(batch), max_c, 16), dtype=torch.long)
        for bi, it in enumerate(batch):
            L = lens[bi]
            c_pad[bi, :L, :] = it["codes"].long()
            if L < max_c:
                c_pad[bi, L:, :] = it["codes"][-1:].long()
        y_24k, _, _ = teacher.decode_targets(c_pad.to(device=device, non_blocking=True))
        mel_b = mel_fe(y_24k)  # [B, 100, T_max_mel]
        for bi, it in enumerate(batch):
            n_samp = lens[bi] * 1920
            n_mel = n_samp // 256 + 1
            m_i = mel_b[bi, :, :n_mel].transpose(0, 1).contiguous().to(dtype=torch.float16, device="cpu")
            if m_i.shape[0] < len(it["ph_ids"]) + 2:
                continue
            mel_chunks.append(m_i)
            offs.append(offs[-1] + int(m_i.shape[0]))
            ph_list.append(it["ph_ids"])
            texts.append(it["text"])
            spks.append(it["speaker"])
            aids.append(int(it["anime_id"]))
            ecapas.append(it["ecapa"])

    if not mel_chunks:
        return 0, 0.0
    mel_flat = torch.cat(mel_chunks, dim=0).contiguous()
    payload = {
        "n_utts": len(ph_list),
        "ph_ids": ph_list,
        "texts": texts,
        "speakers": spks,
        "anime_ids": torch.tensor(aids, dtype=torch.int16),
        "ecapa": torch.stack(ecapas, dim=0).contiguous(),
        "mel_flat": mel_flat,
        "mel_offsets": torch.tensor(offs, dtype=torch.int64),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))
    hours = float(offs[-1]) * (256.0 / 24000.0) / 3600.0
    return len(ph_list), hours


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emilia-dir", type=Path, required=True)
    ap.add_argument("--libritts-dir", type=Path, required=True)
    ap.add_argument("--anime-en-dir", type=Path, required=True)
    ap.add_argument("--anime-zh-jsonl", type=Path, required=True)
    ap.add_argument("--ecapa-pt", type=Path, required=True)
    ap.add_argument("--speech-tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-dnsmos", type=float, default=3.35)
    ap.add_argument("--max-emilia", type=int, default=45000)
    ap.add_argument("--batch-size", type=int, default=32)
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

    t0 = time.time()
    ecapa_bank = load_ecapa_bank(args.ecapa_pt)
    studio_jobs, found_jobs = _prepare_jobs(
        args.emilia_dir,
        args.libritts_dir,
        args.anime_en_dir,
        args.anime_zh_jsonl,
        ecapa_bank,
        min_dnsmos=args.min_dnsmos,
        max_emilia=args.max_emilia,
    )
    if rank == 0:
        print(
            f"[MelExtract DDP] world={world} | total studio={len(studio_jobs)}, foundation={len(found_jobs)}",
            flush=True,
        )

    my_studio = studio_jobs[rank::world]
    my_found = found_jobs[rank::world]

    teacher = OfflineCodecTeacher(args.speech_tokenizer_dir, device=device)
    mel_fe = MelFrontend24k().to(device=device)

    ns, hs = _decode_and_pack_shard(
        my_studio, teacher, mel_fe, device, args.out_dir / f"studio_rank{rank:02d}.pt", batch_size=args.batch_size
    )
    # Split foundation into 2 parts per rank for fast loading
    mid = len(my_found) // 2
    nf1, hf1 = _decode_and_pack_shard(
        my_found[:mid], teacher, mel_fe, device, args.out_dir / f"found_rank{rank:02d}_p0.pt", batch_size=args.batch_size
    )
    nf2, hf2 = _decode_and_pack_shard(
        my_found[mid:], teacher, mel_fe, device, args.out_dir / f"found_rank{rank:02d}_p1.pt", batch_size=args.batch_size
    )
    print(
        f"[MelExtract rank {rank}] DONE in {time.time() - t0:.1f}s | studio={ns} ({hs:.2f}h), found={nf1+nf2} ({hf1+hf2:.2f}h)",
        flush=True,
    )
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
