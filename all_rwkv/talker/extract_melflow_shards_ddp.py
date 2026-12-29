#!/usr/bin/env python3
"""4-GPU Studio-Clean Raw-24kHz + FP32 Bilingual 100-Bin Mel Shard Extractor (`extract_melflow_shards_ddp.py`).

Upgrades over V1:
  1. Extracts Studio Mandarin Mels **directly from true uncompressed `24,000 Hz` studio WAVs**
     (`anime8_curated/wavs/<spk>/*.wav`, `SNR = 51-70 dB`, `0` 12.5 Hz RVQ codec quantization!),
     unpadded per utterance (`0` batch right-padding reflection bleed!) with `-20 dBFS` active-speech
     loudness normalization and clean `35 ms` silence trimming.
  2. Extracts English Foundation Mels **directly from raw `24,000 Hz` `LibriTTS-R` clean WAVs**
     (`SNR >= 34 dB` studio silence floor filter).
  3. Strictly cleans `anime8_en_cs` (rejects `< 12` char fragments, `"嗯..."` ASCEND disfluencies,
     `"My name is Omni"` / `"Super AGI"` identity prompts, and `t_mel / len(pids) > 10.5` stretched drones)
     and decodes unpadded in **FP32 `OfflineCodecTeacher`** (`0` `-27.8 dB` BF16 `SnakeBeta` hiss!).
  4. Filters `emilia_12hz` strictly by `DNSMOS >= 3.48`, active `8-12 kHz` full-bandwidth check
     (`>= -0.45`, rejecting 16 kHz upsampled clips), and studio silence floor (`p05 <= -1.20`).
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from all_rwkv.talker.g2p_bilingual import text_to_phoneme_ids
from all_rwkv.talker.pure_data_optim import load_ecapa_bank
from all_rwkv.talker.pure_rwkv_melflow import sanitize_tts_text
from all_rwkv.talker.pure_rwkv_talker import SPEAKER_IDS
from all_rwkv.talker.pure_rwkv_vocos import MelFrontend24k
from all_rwkv.talker.train_pure_vocoder_ddp import OfflineCodecTeacher

_BAD_EN_CS_RE = re.compile(
    r"(?:my name is omni|super agi|^[嗯呃啊哦唔]+[a-zA-Z]|^[a-zA-Z]{1,3}[。！？.!?]$)",
    re.IGNORECASE,
)


def _clean_and_norm_wav24k(w: np.ndarray, target_rms: float = 0.10) -> Optional[np.ndarray]:
    arr = np.asarray(w, dtype=np.float32).reshape(-1)
    if len(arr) < 7200:
        return None
    # Trim leading/trailing silence cleanly with 35 ms pad (840 samples)
    idx = np.where(np.abs(arr) >= 0.008)[0]
    if len(idx) < 2400:
        return None
    lo = max(0, int(idx[0]) - 840)
    hi = min(len(arr), int(idx[-1]) + 1080)
    arr = arr[lo:hi].copy()
    n_f = len(arr) // 480
    if n_f < 4:
        return None
    f_rms = np.sqrt(np.mean(arr[: n_f * 480].reshape(n_f, 480) ** 2, axis=1) + 1e-12)
    act = f_rms[f_rms > 0.008]
    if len(act) < 3:
        return None
    rms_v = float(np.sqrt(np.mean(act ** 2)))
    arr = arr * (target_rms / max(1e-4, rms_v))
    pk = float(np.max(np.abs(arr)))
    if pk > 0.95:
        arr = arr * (0.95 / pk)
    return arr


def _prepare_jobs(
    anime_raw_dir: Path,
    anime_en_dir: Path,
    libritts_parquet_dir: Path,
    emilia_dir: Path,
    ecapa_bank: Dict[str, torch.Tensor],
    min_dnsmos: float,
    max_emilia: int,
    max_libritts: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    studio_jobs: List[Dict[str, Any]] = []
    found_jobs: List[Dict[str, Any]] = []

    # 1. True Raw 24 kHz Studio Anime8 Mandarin (`anime8_curated/train_raw.jsonl` + `val_raw.jsonl`)
    for jf_name in ("train_raw.jsonl", "val_raw.jsonl"):
        jf = anime_raw_dir / jf_name
        if not jf.is_file():
            continue
        for line in jf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            spk = str(r.get("speaker", "")).lower()
            if spk not in SPEAKER_IDS:
                continue
            rel_a = str(r.get("audio", ""))
            base_name = Path(rel_a).name
            wp = anime_raw_dir / "wavs" / spk / base_name
            if not wp.is_file():
                continue
            clean_txt = sanitize_tts_text(str(r.get("text", "")))
            pids = text_to_phoneme_ids(clean_txt)
            if len(pids) < 4 or len(pids) > 360:
                continue
            ec = ecapa_bank.get(spk)
            if ec is None:
                ec = torch.zeros(1024, dtype=torch.float16)
                ec[SPEAKER_IDS[spk]] = 1.0
            studio_jobs.append({
                "kind": "wav_path",
                "wav_path": str(wp),
                "text": clean_txt,
                "ph_ids": pids,
                "speaker": spk,
                "anime_id": SPEAKER_IDS[spk] + 1,
                "ecapa": ec.to(torch.float16),
            })

    # 2. Strictly Filtered Studio Anime8 English & Code-Switching (`anime8_en_cs/*.pt`)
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
                if spk not in SPEAKER_IDS or not (12 <= L_c <= 155):
                    continue
                raw_txt = str(texts[i]).strip()
                if len(raw_txt) < 12 or _BAD_EN_CS_RE.search(raw_txt):
                    continue
                clean_txt = sanitize_tts_text(raw_txt)
                pids = text_to_phoneme_ids(clean_txt)
                t_mel_est = int(round(L_c * 7.5)) + 1
                # Reject stretched robotic groans (`> 10.2` frames/phoneme) or truncated clips
                if len(pids) < 8 or len(pids) > 350 or t_mel_est < len(pids) + 4 or (t_mel_est / len(pids)) > 10.2:
                    continue
                ec = ecapa_bank.get(spk, ec_mat[i])
                studio_jobs.append({
                    "kind": "codes",
                    "codes": cf[c0:c1].clone(),
                    "check_bw": False,
                    "text": clean_txt,
                    "ph_ids": pids,
                    "speaker": spk,
                    "anime_id": SPEAKER_IDS[spk] + 1,
                    "ecapa": ec.to(torch.float16),
                })

    # 3. True Raw 24 kHz Clean `LibriTTS-R` English Foundation (matched by text or speaker fallback ECAPA)
    # Build speaker->ECAPA lookup from `libritts_12hz` if available, else zero/normalized vector
    if libritts_parquet_dir.is_dir():
        ltts_spk_ecapa: Dict[str, torch.Tensor] = {}
        ltts_12hz_dir = emilia_dir.parent / "libritts_12hz"
        if ltts_12hz_dir.is_dir():
            for sp in sorted(ltts_12hz_dir.glob("*.pt"))[:2]:
                d = torch.load(str(sp), map_location="cpu", weights_only=False)
                spks_l = d.get("speakers", [])
                ec_l = d["ecapa"].to(torch.float16)
                for idx_l, s_id in enumerate(spks_l):
                    k_s = str(s_id)
                    if k_s not in ltts_spk_ecapa:
                        ltts_spk_ecapa[k_s] = ec_l[idx_l].clone()
        try:
            import pyarrow.parquet as pq  # type: ignore

            kept_lt = 0
            for pf in sorted(libritts_parquet_dir.glob("*.parquet")):
                if kept_lt >= max_libritts:
                    break
                tbl = pq.read_table(str(pf))
                cols = set(tbl.column_names)
                txt_col = "text_normalized" if "text_normalized" in cols else ("text" if "text" in cols else "")
                if not txt_col or "audio" not in cols:
                    continue
                rows = tbl.select([c for c in ("audio", txt_col, "speaker_id") if c in cols]).to_pylist()
                for row in rows:
                    if kept_lt >= max_libritts:
                        break
                    aud = row.get("audio")
                    b = aud.get("bytes") if isinstance(aud, dict) else None
                    raw_t = str(row.get(txt_col, "")).strip()
                    if not b or len(raw_t) < 12 or len(raw_t) > 180:
                        continue
                    clean_txt = sanitize_tts_text(raw_t)
                    pids = text_to_phoneme_ids(clean_txt)
                    if len(pids) < 8 or len(pids) > 320:
                        continue
                    spk_id = str(row.get("speaker_id", "ltts"))
                    ec_v = ltts_spk_ecapa.get(spk_id)
                    if ec_v is None and ltts_spk_ecapa:
                        # Deterministic hash fallback into real LibriTTS ECAPA manifold
                        keys_l = list(ltts_spk_ecapa.keys())
                        ec_v = ltts_spk_ecapa[keys_l[hash(spk_id) % len(keys_l)]]
                    elif ec_v is None:
                        ec_v = next(iter(ecapa_bank.values())).to(torch.float16)
                    found_jobs.append({
                        "kind": "wav_bytes",
                        "wav_bytes": b,
                        "min_snr_ratio": 45.0,
                        "text": clean_txt,
                        "ph_ids": pids,
                        "speaker": spk_id,
                        "anime_id": 0,
                        "ecapa": ec_v,
                    })
                    kept_lt += 1
        except Exception as exc:
            print(f"[MelExtract] Warning reading LibriTTS parquets: {exc}", flush=True)

    # 4. Full-Bandwidth High-DNSMOS (`>= 3.48`) Mandarin Foundation (`emilia_12hz/*.pt`)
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
                if not (12 <= L_c <= 135):
                    continue
                raw_t = str(texts[i]).strip()
                if len(raw_t) < 5 or len(raw_t) > 90:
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
        if len(pids) < 6 or len(pids) > 330 or t_mel_est < len(pids) + 4:
            continue
        found_jobs.append({
            "kind": "codes",
            "codes": item["codes"],
            "check_bw": True,
            "text": clean_txt,
            "ph_ids": pids,
            "speaker": item["speaker"],
            "anime_id": 0,
            "ecapa": item["ecapa"],
        })
        kept_em += 1

    return studio_jobs, found_jobs


@torch.no_grad()
def _extract_pack_shard(
    jobs: List[Dict[str, Any]],
    teacher: Optional[OfflineCodecTeacher],
    mel_fe: MelFrontend24k,
    device: torch.device,
    out_path: Path,
) -> Tuple[int, float]:
    """Unpadded exact per-utterance Mel extraction (`0` batch right-padding reflection bleed!)."""
    if not jobs:
        return 0, 0.0
    mel_chunks: List[torch.Tensor] = []
    offs = [0]
    ph_list: List[List[int]] = []
    texts: List[str] = []
    spks: List[str] = []
    aids: List[int] = []
    ecapas: List[torch.Tensor] = []

    for it in jobs:
        kind = it["kind"]
        wav_np: Optional[np.ndarray] = None
        if kind == "wav_path":
            try:
                w, sr = sf.read(it["wav_path"], dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                if sr == 24000:
                    wav_np = _clean_and_norm_wav24k(w, target_rms=0.10)
            except Exception:
                wav_np = None
        elif kind == "wav_bytes":
            try:
                w, sr = sf.read(io.BytesIO(it["wav_bytes"]), dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                if sr == 24000 and 18000 <= len(w) <= 24000 * 13:
                    n_f = len(w) // 480
                    f_rms = np.sqrt(np.mean(w[: n_f * 480].reshape(n_f, 480) ** 2, axis=1) + 1e-12)
                    if float(np.percentile(f_rms, 95)) / max(1e-6, float(np.percentile(f_rms, 10))) >= float(
                        it.get("min_snr_ratio", 45.0)
                    ):
                        wav_np = _clean_and_norm_wav24k(w, target_rms=0.10)
            except Exception:
                wav_np = None
        elif kind == "codes" and teacher is not None:
            c_1 = it["codes"].long().unsqueeze(0).to(device=device)
            y_t, _, _ = teacher.decode_targets(c_1)
            wav_np = _clean_and_norm_wav24k(y_t[0, 0].cpu().numpy(), target_rms=0.10)

        if wav_np is None:
            continue

        y_gpu = torch.from_numpy(wav_np).to(device=device, dtype=torch.float32).unsqueeze(0)
        mel_1 = mel_fe(y_gpu)[0]  # [100, T_mel] FP32
        T_m = int(mel_1.shape[-1])
        L_p = len(it["ph_ids"])
        if T_m < L_p + 3 or T_m > 950 or (T_m / max(1, L_p)) > 10.5:
            continue

        # Reject 16 kHz-upsampled muffled clips or high-noise-floor clips on `check_bw` foundation items
        if it.get("check_bw", False):
            e_frame = mel_1[:60, :].mean(dim=0)
            p05 = float(torch.quantile(e_frame, 0.05).item())
            act_mask = e_frame > -0.6
            if p05 > -1.18 or act_mask.sum().item() < 10:
                continue
            hf_mean = float(mel_1[72:, act_mask].mean().item())
            if hf_mean < -0.50:
                continue

        m_cpu = mel_1.transpose(0, 1).contiguous().to(dtype=torch.float16, device="cpu")
        mel_chunks.append(m_cpu)
        offs.append(offs[-1] + T_m)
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
    ap.add_argument("--anime-raw-dir", type=Path, required=True)
    ap.add_argument("--anime-en-dir", type=Path, required=True)
    ap.add_argument("--libritts-parquet-dir", type=Path, required=True)
    ap.add_argument("--emilia-dir", type=Path, required=True)
    ap.add_argument("--ecapa-pt", type=Path, required=True)
    ap.add_argument("--speech-tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-dnsmos", type=float, default=3.48)
    ap.add_argument("--max-emilia", type=int, default=16000)
    ap.add_argument("--max-libritts", type=int, default=14000)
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
        args.anime_raw_dir,
        args.anime_en_dir,
        args.libritts_parquet_dir,
        args.emilia_dir,
        ecapa_bank,
        min_dnsmos=args.min_dnsmos,
        max_emilia=args.max_emilia,
        max_libritts=args.max_libritts,
    )
    if rank == 0:
        print(
            f"[MelExtractV2 DDP] world={world} | raw24k+clean studio={len(studio_jobs)}, studio-clean found={len(found_jobs)}",
            flush=True,
        )

    my_studio = studio_jobs[rank::world]
    my_found = found_jobs[rank::world]

    teacher = OfflineCodecTeacher(args.speech_tokenizer_dir, device=device)
    mel_fe = MelFrontend24k().to(device=device)

    ns, hs = _extract_pack_shard(
        my_studio, teacher, mel_fe, device, args.out_dir / f"studio_rank{rank:02d}.pt"
    )
    nf, hf = _extract_pack_shard(
        my_found, teacher, mel_fe, device, args.out_dir / f"found_rank{rank:02d}.pt"
    )
    print(
        f"[MelExtractV2 rank {rank}] DONE in {time.time() - t0:.1f}s | studio={ns} ({hs:.2f}h), found={nf} ({hf:.2f}h)",
        flush=True,
    )
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
