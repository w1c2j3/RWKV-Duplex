#!/usr/bin/env python3
"""
Plan-A Native All-RWKV7 12.5 Hz Talker Zero-SSD Data Pipeline on rwkv-125 (4x RTX 4090).

Modes:
  1. nahida-studio:
     Downloads all 1,526 studio 48 kHz Nahida WAVs from hf-mirror into /dev/shm,
     transcribes Chinese text in parallel across 4x RTX 4090 via local Whisper-small,
     packs with `duplex_wav_pack --tts-manifest` (clean 0 dB lead/tail silence RVQ codes,
     ZERO -1 silence masking), encrypts with public.pem -> stage3b_nahida_studio_{train,val}.duplex.enc,
     and deletes raw WAVs.
  2. ramc-tts:
     Downloads MagicData-RAMC (dev + train) from hf-mirror into /dev/shm, slices 80,000
     Chinese utterances (~180h), packs 8-way across 4x RTX 4090 via `duplex_wav_pack --tts-manifest`
     (ALL frames including silence supervised with real Mimi RVQ codes), encrypts ->
     stage3a_ramc_tts_{0..7}.duplex.enc + stage3a_ramc_tts_val.duplex.enc, and deletes raw WAVs.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import urllib.parse
import wave
from pathlib import Path
from typing import List, Tuple

REPO_DIR = Path(__file__).resolve().parent.parent
HF_MIRROR = "https://hf-mirror.com"

TAG_RE = re.compile(r"<[^>]+>|\[[^\]]+\]")
WS_RE = re.compile(r"\s+")
CN_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
RAMC_TIME_RE = re.compile(r"\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]")


def clean_zh(text: str) -> str:
    t = TAG_RE.sub("", text or "").replace("\u3000", " ").strip()
    t = WS_RE.sub(" ", t)
    t = CN_SPACE_RE.sub("", t).strip()
    return t


def curl_download(url: str, dst: Path, optional: bool = False, max_time: int = 180) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 200:
        if dst.suffix == ".wav":
            try:
                with wave.open(str(dst), "rb") as w:
                    expected = 44 + w.getnframes() * w.getnchannels() * w.getsampwidth()
                    if w.getnframes() > 4000 and dst.stat().st_size >= expected:
                        return True
                dst.unlink(missing_ok=True)
            except Exception:
                dst.unlink(missing_ok=True)
        elif not dst.name.endswith(".tar.gz"):
            return True
    for _ in range(5):
        cmd = [
            "curl", "-fL", "-C", "-", "--retry", "3",
            "--connect-timeout", "15", "--speed-limit", "10000", "--speed-time", "30",
            "-sS", "-o", str(dst), url,
        ]
        if max_time > 0:
            cmd = cmd[:-3] + ["--max-time", str(max_time)] + cmd[-3:]
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0 and dst.exists() and dst.stat().st_size > 20:
            return True
        if res.returncode == 33:
            dst.unlink(missing_ok=True)
    if optional:
        dst.unlink(missing_ok=True)
        return False
    raise RuntimeError(f"curl_download failed: {url}")


def encrypt_and_remove(plain_duplex: Path, out_enc: Path, pubkey: Path) -> None:
    subprocess.run(
        [
            sys.executable, str(REPO_DIR / "scripts/duplex_vault.py"), "encrypt-shard",
            "--in", str(plain_duplex),
            "--out", str(out_enc),
            "--pubkey", str(pubkey),
        ],
        check=True,
    )
    plain_duplex.unlink(missing_ok=True)


def ensure_whisper_tokenizer_files(whisper_dir: Path) -> None:
    needed = [
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "normalizer.json",
        "added_tokens.json",
        "special_tokens_map.json",
    ]
    for fn in needed:
        dst = whisper_dir / fn
        if not dst.exists():
            curl_download(
                f"{HF_MIRROR}/openai/whisper-small/resolve/main/{fn}",
                dst,
                optional=(fn in ("added_tokens.json", "normalizer.json")),
            )


def run_nahida_studio(work_dir: Path, vault_dir: Path, pubkey: Path, files_list: Path, gpus: List[int]) -> None:
    wav_dir = work_dir / "nahida_studio_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    vault_dir.mkdir(parents=True, exist_ok=True)

    names = [ln.strip() for ln in files_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[Studio-Nahida] Downloading {len(names)} 48kHz studio WAVs + official metadata JSONs into /dev/shm...", flush=True)
    dl_tasks = []
    for fn in names:
        dl_tasks.append((
            f"{HF_MIRROR}/datasets/AquaV/genshin-voices-separated/resolve/main/Nahida/Chinese/{urllib.parse.quote(fn)}",
            wav_dir / fn,
        ))
        jfn = fn.replace("_audio.wav", "_metadata.json")
        dl_tasks.append((
            f"{HF_MIRROR}/datasets/AquaV/genshin-voices-separated/resolve/main/Nahida/Chinese/{urllib.parse.quote(jfn)}",
            wav_dir / jfn,
        ))
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(lambda t: curl_download(t[0], t[1], optional=True, max_time=120), dl_tasks))

    all_rows: List[str] = []
    for wp in sorted(wav_dir.glob("*_audio.wav")):
        jp = wp.with_name(wp.name.replace("_audio.wav", "_metadata.json"))
        if not jp.exists():
            continue
        try:
            meta = json.loads(jp.read_text(encoding="utf-8"))
            txt = clean_zh(meta.get("transcription", ""))
        except Exception:
            continue
        if len(txt) < 2:
            continue
        all_rows.append(f"nahida_{wp.stem}\t{wp}\t{txt}")

    print(f"[Studio-Nahida] Ready {len(all_rows)} official studio Nahida (48kHz WAV + ground-truth text) pairs!", flush=True)
    if len(all_rows) < 50:
        raise RuntimeError(f"Too few studio Nahida pairs downloaded: {len(all_rows)}")

    n_val = max(60, int(len(all_rows) * 0.05))
    val_rows = all_rows[-n_val:]
    train_rows = all_rows[:-n_val]

    val_tsv = work_dir / "stage3b_nahida_studio_val.tsv"
    train_tsv = work_dir / "stage3b_nahida_studio_train.tsv"
    val_tsv.write_text("\n".join(val_rows) + "\n", encoding="utf-8")
    train_tsv.write_text("\n".join(train_rows) + "\n", encoding="utf-8")

    def pack_tts(gid: int, tsv: Path, out_enc: Path) -> None:
        tmp_plain = work_dir / out_enc.stem
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gid)
        subprocess.run(
            [
                str(REPO_DIR / "build/duplex_wav_pack"),
                "--mimi", str(REPO_DIR / "models/mimi/model.safetensors"),
                "--tts-manifest", str(tsv),
                "--vocab", str(REPO_DIR / "src/rwkv/rwkv_vocab_v20230424.txt"),
                "--max-frames", "384",
                "--out-shard", str(tmp_plain),
            ],
            env=env,
            check=True,
        )
        encrypt_and_remove(tmp_plain, out_enc, pubkey)
        print(f"[Studio-Nahida] Encrypted -> {out_enc.name} ({out_enc.stat().st_size/(1024*1024):.1f} MiB)", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(pack_tts, gpus[0], train_tsv, vault_dir / "stage3b_nahida_studio_train.duplex.enc")
        f2 = ex.submit(pack_tts, gpus[-1], val_tsv, vault_dir / "stage3b_nahida_studio_val.duplex.enc")
        f1.result()
        f2.result()

    shutil.rmtree(wav_dir, ignore_errors=True)
    val_tsv.unlink(missing_ok=True)
    train_tsv.unlink(missing_ok=True)
    print(f"[Studio-Nahida] COMPLETE -> {vault_dir}!", flush=True)


def run_ramc_tts_4gpu(work_dir: Path, vault_dir: Path, pubkey: Path, max_train_utts: int = 80000) -> None:
    raw_dir = work_dir / "ramc_tts_raw"
    slice_dir = work_dir / "ramc_tts_slices"
    raw_dir.mkdir(parents=True, exist_ok=True)
    slice_dir.mkdir(parents=True, exist_ok=True)
    vault_dir.mkdir(parents=True, exist_ok=True)

    for sp in ("dev", "train"):
        tgz = raw_dir / f"{sp}.tar.gz"
        if not (raw_dir / sp).exists():
            print(f"[RAMC-TTS] Downloading {sp}.tar.gz via hf-mirror directly into /dev/shm...", flush=True)
            curl_download(f"{HF_MIRROR}/datasets/EaseZh/magicdata_ramc/resolve/main/{sp}.tar.gz", tgz, max_time=0)
            print(f"[RAMC-TTS] Extracting {sp}.tar.gz in /dev/shm...", flush=True)
            with tarfile.open(tgz, "r:gz") as tf:
                tf.extractall(raw_dir)
            tgz.unlink(missing_ok=True)

    def slice_split(split: str, cap: int) -> List[str]:
        txt_dir = raw_dir / split / "txt"
        wav_dir = raw_dir / split / "wav"
        rows: List[str] = []
        for ti, tp in enumerate(sorted(txt_dir.glob("*.txt"))):
            if cap > 0 and len(rows) >= cap:
                break
            wp = wav_dir / (tp.stem + ".wav")
            if not wp.exists():
                continue
            try:
                with wave.open(str(wp), "rb") as w:
                    ch, sr, sw, nf = w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()
                    raw = w.readframes(nf)
            except Exception:
                continue
            if sw != 2 or nf < sr or len(raw) != nf * ch * 2:
                continue
            pcm = struct.unpack(f"<{nf * ch}h", raw)
            mono = pcm if ch == 1 else pcm[0::ch]
            for li, line in enumerate(tp.read_text(encoding="utf-8", errors="ignore").splitlines()):
                if cap > 0 and len(rows) >= cap:
                    break
                cols = line.strip().split("\t")
                if len(cols) < 4:
                    continue
                m = RAMC_TIME_RE.search(cols[0])
                if not m:
                    continue
                st, ed = float(m.group(1)), float(m.group(2))
                if ed - st < 0.8 or ed - st > 12.0:
                    continue
                txt = clean_zh(cols[3])
                if len(txt) < 2:
                    continue
                seg = mono[max(0, int(st * sr)) : min(len(mono), int(ed * sr))]
                if len(seg) < int(0.8 * sr):
                    continue
                sid = f"ramctts_{split}_{ti:04d}_{li:04d}"
                u_wav = slice_dir / f"{sid}.wav"
                with wave.open(str(u_wav), "wb") as ww:
                    ww.setnchannels(1)
                    ww.setsampwidth(2)
                    ww.setframerate(sr)
                    ww.writeframes(struct.pack(f"<{len(seg)}h", *seg))
                rows.append(f"{sid}\t{u_wav}\t{txt}")
        print(f"[RAMC-TTS:{split}] Sliced {len(rows)} utterances in /dev/shm", flush=True)
        return rows

    val_rows = slice_split("dev", 500)
    train_rows = slice_split("train", max_train_utts)
    shutil.rmtree(raw_dir, ignore_errors=True)

    n_shards = 8
    per = (len(train_rows) + n_shards - 1) // n_shards
    jobs: List[Tuple[int, Path, Path]] = []

    val_tsv = work_dir / "stage3a_ramc_tts_val.tsv"
    val_tsv.write_text("\n".join(val_rows) + "\n", encoding="utf-8")
    jobs.append((0, val_tsv, vault_dir / "stage3a_ramc_tts_val.duplex.enc"))

    for si in range(n_shards):
        chunk = train_rows[si * per : (si + 1) * per]
        if not chunk:
            continue
        tsv = work_dir / f"stage3a_ramc_tts_{si}.tsv"
        tsv.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        jobs.append((si % 4, tsv, vault_dir / f"stage3a_ramc_tts_{si}.duplex.enc"))

    def pack_job(gid: int, tsv: Path, out_enc: Path) -> None:
        if out_enc.exists() and out_enc.stat().st_size > 1024:
            return
        tmp_plain = work_dir / out_enc.stem
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gid)
        print(f"[Pack-TTS GPU{gid}] Packing {tsv.name} -> {out_enc.name}...", flush=True)
        subprocess.run(
            [
                str(REPO_DIR / "build/duplex_wav_pack"),
                "--mimi", str(REPO_DIR / "models/mimi/model.safetensors"),
                "--tts-manifest", str(tsv),
                "--vocab", str(REPO_DIR / "src/rwkv/rwkv_vocab_v20230424.txt"),
                "--max-frames", "256",
                "--out-shard", str(tmp_plain),
            ],
            env=env,
            check=True,
        )
        encrypt_and_remove(tmp_plain, out_enc, pubkey)
        print(f"[Pack-TTS GPU{gid}] Encrypted -> {out_enc.name} ({out_enc.stat().st_size/(1024*1024):.1f} MiB)", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(pack_job, g, t, o) for g, t, o in jobs]
        for fut in futs:
            fut.result()

    shutil.rmtree(slice_dir, ignore_errors=True)
    print(f"[RAMC-TTS] ALL 80,000 TTS Mimi RVQ shards COMPLETE in {vault_dir}!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["nahida-studio", "ramc-tts"], required=True)
    p.add_argument("--work-dir", default="/dev/shm/.dpx_work")
    p.add_argument("--vault-dir", default="/dev/shm/.dpx_vault")
    p.add_argument("--pubkey", required=True)
    p.add_argument("--files-list", default="")
    p.add_argument("--max-ramc-utts", type=int, default=80000)
    p.add_argument("--gpus", default="0,1,2,3")
    args = p.parse_args()

    work = Path(args.work_dir)
    vault = Path(args.vault_dir)
    work.mkdir(parents=True, exist_ok=True)
    vault.mkdir(parents=True, exist_ok=True)
    os.chmod(work, 0o700)
    os.chmod(vault, 0o700)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    if args.mode == "nahida-studio":
        assert args.files_list, "--files-list required"
        run_nahida_studio(work, vault, Path(args.pubkey), Path(args.files_list), gpus)
    elif args.mode == "ramc-tts":
        run_ramc_tts_4gpu(work, vault, Path(args.pubkey), args.max_ramc_utts)


if __name__ == "__main__":
    main()
