#!/usr/bin/env python3
"""8-GPU MI250 streaming downloader & 12Hz 16-RVQ + 1024-d ECAPA tokenizer for Emilia-ZH.

Streams ungated Vyvo-Research/Emilia-ZH `.tar` shards from hf-mirror.com, decodes 32kHz MP3 in
memory via soundfile, polyphase-resamples to 24kHz, filters high-DNSMOS studio/clean speech,
extracts exact 12Hz 16-RVQ codes + 1024-d L2-normalized ECAPA speaker embeddings on MI250 GPUs,
saves compact packed `.pt` shards, and deletes each `.tar` immediately to keep disk usage tiny.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
os.environ.setdefault("MIOPEN_FIND_MODE", "2")
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors import safe_open
from scipy.signal import resample_poly

from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSSpeakerEncoderConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSSpeakerEncoder, mel_spectrogram
from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer

ROOT = Path(__file__).resolve().parents[2]
ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def load_ecapa_encoder(pt_or_dir: str, device: torch.device) -> Qwen3TTSSpeakerEncoder:
    p = Path(pt_or_dir)
    if p.is_dir() and (p / "config.json").is_file() and (p / "model.safetensors").is_file():
        raw_cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        cfg = Qwen3TTSSpeakerEncoderConfig(**raw_cfg["speaker_encoder_config"])
        enc = Qwen3TTSSpeakerEncoder(cfg)
        sd = {}
        with safe_open(str(p / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("speaker_encoder."):
                    sd[k[len("speaker_encoder."):]] = f.get_tensor(k)
        enc.load_state_dict(sd, strict=True)
        return enc.to(device=device, dtype=torch.float32).eval()
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    cfg = Qwen3TTSSpeakerEncoderConfig(**ck["config"])
    enc = Qwen3TTSSpeakerEncoder(cfg)
    enc.load_state_dict(ck["state_dict"], strict=True)
    return enc.to(device=device, dtype=torch.float32).eval()


def resample_to_24k(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)
    if sr != 24000:
        g = math.gcd(24000, sr)
        wav = resample_poly(wav, 24000 // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.99:
        wav = wav * (0.98 / peak)
    return wav


def download_shard(url: str, dst: Path, retries: int = 5) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tar.part")
    for attempt in range(1, retries + 1):
        try:
            existing = tmp.stat().st_size if tmp.is_file() else 0
            headers = {"User-Agent": "Mozilla/5.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                if mode == "wb":
                    existing = 0
                with open(tmp, mode) as f:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
            os.replace(tmp, dst)
            return
        except Exception as e:
            print(f"[download] attempt {attempt}/{retries} failed for {dst.name}: {e}", flush=True)
            if attempt == retries:
                raise
            time.sleep(3 * attempt)


@torch.inference_mode()
def process_batch(
    batch_wavs: List[np.ndarray],
    tok: Qwen3TTSTokenizer,
    spk_enc: Qwen3TTSSpeakerEncoder,
    device: torch.device,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    # 1. 12Hz 16-RVQ tokenization (batched on MI250!)
    enc_out = tok.encode(batch_wavs, sr=24000)
    codes_list = [c.detach().cpu().to(torch.int16) for c in enc_out.audio_codes]

    # 2. 1024-d ECAPA speaker embeddings (per-utterance mel -> batched pad or fast loop on GPU)
    embs = []
    for w in batch_wavs:
        mel = mel_spectrogram(
            torch.from_numpy(w).unsqueeze(0),
            n_fft=1024,
            num_mels=128,
            sampling_rate=24000,
            hop_size=256,
            win_size=1024,
            fmin=0,
            fmax=12000,
        ).transpose(1, 2).to(device=device, dtype=torch.float32)
        e = F.normalize(spk_enc(mel)[0].float(), dim=-1).cpu().to(torch.float16)
        embs.append(e)
    return codes_list, torch.stack(embs, dim=0)


def tokenize_tar_shard(
    shard_id: int,
    tar_path: Path,
    out_path: Path,
    tok: Qwen3TTSTokenizer,
    spk_enc: Qwen3TTSSpeakerEncoder,
    device: torch.device,
    min_dnsmos: float = 3.15,
    min_dur: float = 1.2,
    max_dur: float = 18.0,
    batch_size: int = 32,
    max_utts: int = 0,
) -> Dict[str, float]:
    t0 = time.perf_counter()
    texts: List[str] = []
    speakers: List[str] = []
    dnsmos_list: List[float] = []
    ecapa_chunks: List[torch.Tensor] = []
    codes_chunks: List[torch.Tensor] = []
    offsets: List[int] = [0]
    total_sec = 0.0
    n_seen = 0
    n_kept = 0

    pending_meta: Dict[str, dict] = {}
    pending_audio: Dict[str, bytes] = {}
    rejected_stems: set[str] = set()
    batch_wavs: List[np.ndarray] = []
    batch_meta: List[dict] = []

    def _flush() -> None:
        nonlocal n_kept, total_sec
        if not batch_wavs:
            return
        c_list, e_mat = process_batch(batch_wavs, tok, spk_enc, device)
        kept_idx: List[int] = []
        for idx_b, (meta, c) in enumerate(zip(batch_meta, c_list)):
            if c.ndim != 2 or c.shape[1] != 16 or c.shape[0] < 10 or c.shape[0] > 240:
                continue
            kept_idx.append(idx_b)
            texts.append(meta["text"])
            speakers.append(meta["speaker"])
            dnsmos_list.append(float(meta["dnsmos"]))
            codes_chunks.append(c)
            offsets.append(offsets[-1] + int(c.shape[0]))
            total_sec += float(meta["duration"])
            n_kept += 1
        if kept_idx:
            ecapa_chunks.append(e_mat[torch.tensor(kept_idx, dtype=torch.long)])
        batch_wavs.clear()
        batch_meta.clear()

    def _enqueue_pair(meta_rec: dict, raw_bytes: bytes) -> bool:
        """Decodes & resamples matched (meta, audio) pair; returns True if max_utts cap reached."""
        try:
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            wav24 = resample_to_24k(wav, sr)
            if len(wav24) < int(24000 * min_dur) or len(wav24) > int(24000 * (max_dur + 0.5)):
                return False
        except Exception:
            return False
        batch_wavs.append(wav24)
        batch_meta.append(meta_rec)
        if len(batch_wavs) >= batch_size:
            _flush()
            if max_utts > 0 and n_kept >= max_utts:
                return True
            if n_kept % 2000 < batch_size:
                dt = time.perf_counter() - t0
                print(
                    f"[shard {shard_id:06d}] kept={n_kept}/{n_seen} ({total_sec/3600:.2f}h) "
                    f"elapsed={dt:.1f}s ({total_sec/max(dt,1e-3):.0f}x RT)",
                    flush=True,
                )
        return False

    with tarfile.open(tar_path, mode="r:") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name
            if name.endswith(".json"):
                stem = name[:-5]
                raw_audio = pending_audio.pop(stem, None)
                try:
                    f_obj = tf.extractfile(member)
                    if f_obj is None:
                        continue
                    meta = json.loads(f_obj.read().decode("utf-8"))
                except Exception:
                    if raw_audio is None:
                        rejected_stems.add(stem)
                    continue
                n_seen += 1
                dur = float(meta.get("duration", 0.0))
                dns = float(meta.get("dnsmos", 0.0))
                txt = str(meta.get("text", "")).strip()
                if (
                    dur < min_dur
                    or dur > max_dur
                    or dns < min_dnsmos
                    or len(txt) < 4
                    or len(txt) > 130
                    or not ZH_CHAR_RE.search(txt)
                ):
                    if raw_audio is None:
                        rejected_stems.add(stem)
                    continue
                meta_rec = {
                    "text": txt,
                    "speaker": str(meta.get("speaker", "")),
                    "duration": dur,
                    "dnsmos": dns,
                }
                if raw_audio is not None:
                    if _enqueue_pair(meta_rec, raw_audio):
                        break
                else:
                    pending_meta[stem] = meta_rec
            elif name.endswith((".mp3", ".wav", ".flac")):
                stem = name.rsplit(".", 1)[0]
                if stem in rejected_stems:
                    rejected_stems.discard(stem)
                    continue
                try:
                    f_obj = tf.extractfile(member)
                    if f_obj is None:
                        continue
                    raw_bytes = f_obj.read()
                except Exception:
                    pending_meta.pop(stem, None)
                    continue
                meta_rec = pending_meta.pop(stem, None)
                if meta_rec is not None:
                    if _enqueue_pair(meta_rec, raw_bytes):
                        break
                else:
                    # .flac precedes .json in lexicographically sorted .tar archives; hold bytes until .json arrives!
                    pending_audio[stem] = raw_bytes
    pending_audio.clear()
    pending_meta.clear()
    rejected_stems.clear()
    _flush()

    if n_kept == 0:
        raise RuntimeError(f"Shard {shard_id} yielded 0 valid utterances!")

    ecapa_all = torch.cat(ecapa_chunks, dim=0)
    codes_flat = torch.cat(codes_chunks, dim=0)
    assert ecapa_all.shape[0] == len(texts) == len(offsets) - 1, (
        f"Alignment bug: ecapa={ecapa_all.shape[0]}, texts={len(texts)}, offsets={len(offsets)-1}"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "shard_id": shard_id,
            "n_utts": n_kept,
            "total_sec": total_sec,
            "texts": texts,
            "speakers": speakers,
            "dnsmos": torch.tensor(dnsmos_list, dtype=torch.float16),
            "ecapa": ecapa_all,
            "codes_flat": codes_flat,
            "code_offsets": torch.tensor(offsets, dtype=torch.int64),
        },
        tmp_out,
    )
    os.replace(tmp_out, out_path)
    dt = time.perf_counter() - t0
    print(
        f"==> [DONE shard {shard_id:06d}] kept={n_kept}/{n_seen} | {total_sec/3600:.2f}h | "
        f"frames={codes_flat.shape[0]:,} | size={out_path.stat().st_size/1e6:.1f}MB | {dt:.1f}s",
        flush=True,
    )
    return {"shard_id": shard_id, "n_kept": n_kept, "hours": total_sec / 3600.0, "sec": dt}


def main() -> None:
    default_ecapa = (
        ROOT / "models/ecapa_speaker_encoder.pt"
        if (ROOT / "models/ecapa_speaker_encoder.pt").is_file()
        else ROOT / "models/Qwen3-TTS-12Hz-0.6B-Base"
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-ids", required=True, help="Comma-separated shard IDs or range like 0-23")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--device", default="", help="Target device (default: cuda:{worker_id % max(1, device_count)})")
    ap.add_argument("--base-url", default="https://hf-mirror.com/datasets/Vyvo-Research/Emilia-ZH/resolve/main")
    ap.add_argument("--tokenizer-dir", default=str(ROOT / "models/Qwen3-TTS-12Hz-0.6B-Anime8/best/speech_tokenizer"))
    ap.add_argument("--ecapa-pt", default=str(default_ecapa))
    ap.add_argument("--out-dir", default=str(ROOT / "models/datasets/emilia_12hz"))
    ap.add_argument("--tmp-dir", default=str(ROOT / ".cache/emilia_tmp"))
    ap.add_argument("--min-dnsmos", type=float, default=3.15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-utts", type=int, default=0, help="Debug cap per shard (0 = full shard)")
    ap.add_argument("--keep-tar", action="store_true")
    args = ap.parse_args()

    # Parse shard IDs
    shard_ids: List[int] = []
    for part in args.shard_ids.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            shard_ids.extend(range(int(a), int(b) + 1))
        elif part:
            shard_ids.append(int(part))
    my_shards = [s for i, s in enumerate(shard_ids) if i % args.num_workers == args.worker_id]
    dev_str = (
        args.device
        if args.device
        else (f"cuda:{args.worker_id % max(1, torch.cuda.device_count())}" if torch.cuda.is_available() else "cpu")
    )
    print(f"[worker {args.worker_id}/{args.num_workers}] device={dev_str} assigned shards: {my_shards}", flush=True)

    device = torch.device(dev_str)
    tok = Qwen3TTSTokenizer.from_pretrained(args.tokenizer_dir, device_map=dev_str)
    spk_enc = load_ecapa_encoder(args.ecapa_pt, device)
    out_dir = Path(args.out_dir)
    tmp_dir = Path(args.tmp_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tot_h = 0.0
    tot_n = 0
    for sid in my_shards:
        out_p = out_dir / f"shard_{sid:06d}.pt"
        if out_p.is_file() and args.max_utts == 0:
            meta = torch.load(out_p, map_location="cpu", weights_only=False)
            print(f"[SKIP shard {sid:06d}] already tokenized ({meta['n_utts']} utts, {meta['total_sec']/3600:.2f}h)", flush=True)
            tot_h += meta["total_sec"] / 3600.0
            tot_n += meta["n_utts"]
            continue
        tar_name = f"ZH-B{sid:06d}.tar"
        tar_p = tmp_dir / tar_name
        url = f"{args.base_url}/{tar_name}"
        if not tar_p.is_file():
            t_dl = time.perf_counter()
            print(f"[worker {args.worker_id}] Downloading {tar_name} ...", flush=True)
            download_shard(url, tar_p)
            dt_dl = time.perf_counter() - t_dl
            print(f"[worker {args.worker_id}] Downloaded {tar_name} ({tar_p.stat().st_size/1e9:.2f}GB in {dt_dl:.1f}s)", flush=True)
        res = tokenize_tar_shard(
            sid, tar_p, out_p, tok, spk_enc, device,
            min_dnsmos=args.min_dnsmos, batch_size=args.batch_size, max_utts=args.max_utts,
        )
        tot_h += res["hours"]
        tot_n += res["n_kept"]
        if not args.keep_tar:
            tar_p.unlink(missing_ok=True)
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[worker {args.worker_id}] FINISHED ALL SHARDS: total={tot_n:,} utts, {tot_h:.2f} hours!", flush=True)


if __name__ == "__main__":
    main()
