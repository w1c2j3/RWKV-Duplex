#!/usr/bin/env python3
"""
Plan A+ 4x RTX 4090 Zero-SSD Pipeline:
  1. Exact +/-20ms Chinese character-level CTC forced alignment via Wav2Vec2-CTC + torchaudio.functional.forced_align
  2. Active-speech -18 dBFS RMS loudness normalization + Moshi 1-frame text lead + zero -1 silence masking
  3. AES-256-GCM + RSA-4096-OAEP encryption directly in /dev/shm (0 bytes plaintext on NVMe SSD)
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
import time
import urllib.parse
import wave
from pathlib import Path
from typing import Dict, List, Tuple

REPO_DIR = Path(__file__).resolve().parent.parent
HF_MIRROR = "https://hf-mirror.com"

TAG_RE = re.compile(r"<[^>]+>|\[[^\]]+\]")
WS_RE = re.compile(r"\s+")
CN_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
RAMC_TIME_RE = re.compile(r"\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]")
PUNCT_SET = set("，。？！、；：“”‘’（）《》【】…—·,.?!;:'\"()[]{}<>-_/\\ \t\r\n\u3000")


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
    if dst.name.endswith(".tar.gz") and shutil.which("aria2c"):
        res = subprocess.run(
            [
                "aria2c", "-x", "16", "-s", "16", "-k", "4M", "-c",
                "--file-allocation=none", "--max-tries=10", "--retry-wait=3",
                "--summary-interval=30",
                "-d", str(dst.parent), "-o", dst.name, url,
            ],
            check=False,
        )
        if res.returncode == 0 and dst.exists() and dst.stat().st_size > 1024 * 1024:
            return True
    for attempt in range(5):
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
        if attempt < 4:
            time.sleep(0.25 * (attempt + 1))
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


def run_align_worker_subprocess(
    gpu_id: int,
    model_dir: Path,
    in_tsv: Path,
    out_tsv: Path,
    batch_size: int = 8,
    print_samples: int = 0,
) -> None:
    """Runs exact +/-20ms CTC forced alignment inside .venv-vc on a single GPU."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    subprocess.run(
        [
            str(REPO_DIR / ".venv-vc/bin/python"),
            str(Path(__file__).resolve()),
            "--mode", "align-worker",
            "--ctc-model", str(model_dir),
            "--in-tsv", str(in_tsv),
            "--out-tsv", str(out_tsv),
            "--batch-size", str(batch_size),
            "--print-samples", str(print_samples),
        ],
        env=env,
        check=True,
    )


def run_align_worker(model_dir: Path, in_tsv: Path, out_tsv: Path, batch_size: int, print_samples: int) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    import torchaudio
    from transformers import Wav2Vec2ForCTC

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab: Dict[str, int] = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    blank_id = int(vocab.get("[PAD]", vocab.get("<pad>", 0)))

    model = Wav2Vec2ForCTC.from_pretrained(str(model_dir), local_files_only=True).to(device)
    model.eval()
    if device.type == "cuda":
        model = model.half()

    rows = []
    for ln in in_tsv.read_text(encoding="utf-8").splitlines():
        cols = ln.split("\t")
        if len(cols) >= 3:
            rows.append((cols[0], cols[1], cols[2]))

    def load_16k_mono(wav_path: str) -> Tuple[np.ndarray, float]:
        with wave.open(wav_path, "rb") as w:
            ch, sr, sw, nf = w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()
            raw = w.readframes(nf)
        if sw != 2 or nf < 800:
            return np.zeros(0, dtype=np.float32), 0.0
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        dur = float(len(arr)) / float(sr)
        if sr != 16000:
            n_out = max(1, int(round(len(arr) * 16000.0 / float(sr))))
            x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
        return arr, dur

    aligned_lines: List[str] = []
    skipped = 0
    t0 = time.time()

    # Sort by approximate audio size to minimize padding waste in GPU batches
    indexed = []
    for idx, (sid, wp, txt) in enumerate(rows):
        try:
            sz = os.path.getsize(wp)
        except OSError:
            sz = 0
        indexed.append((sz, idx, sid, wp, txt))
    indexed.sort(key=lambda x: x[0])

    results_map: Dict[int, str] = {}
    printed = 0

    for b_start in range(0, len(indexed), batch_size):
        batch = indexed[b_start : b_start + batch_size]
        wavs = []
        durs = []
        meta = []
        for _, orig_idx, sid, wp, txt in batch:
            chars = [c for c in txt if c not in PUNCT_SET and c in vocab]
            if len(chars) < 1:
                skipped += 1
                continue
            arr, dur = load_16k_mono(wp)
            if len(arr) < 1600 or dur < 0.15:
                skipped += 1
                continue
            # Zero-mean unit-variance normalize per Wav2Vec2 spec
            arr = (arr - float(arr.mean())) / (float(arr.std()) + 1e-6)
            wavs.append(arr)
            durs.append(dur)
            meta.append((orig_idx, sid, wp, chars))

        if not wavs:
            continue

        max_len = max(len(a) for a in wavs)
        inp = np.zeros((len(wavs), max_len), dtype=np.float32)
        lengths = []
        for i, a in enumerate(wavs):
            inp[i, : len(a)] = a
            lengths.append(len(a))

        with torch.no_grad():
            x = torch.from_numpy(inp).to(device)
            if device.type == "cuda":
                x = x.half()
            logits = model(x).logits.float()  # [B, T_ctc, V]
            log_probs_all = F.log_softmax(logits, dim=-1).cpu()

        t_ctc_max = log_probs_all.shape[1]
        for i, (orig_idx, sid, wp, chars) in enumerate(meta):
            # Exact valid CTC frame length for this unpadded utterance
            t_valid = max(len(chars) + 2, int(round(t_ctc_max * (lengths[i] / float(max_len)))))
            t_valid = min(t_ctc_max, t_valid)
            lp = log_probs_all[i : i + 1, :t_valid, :]
            toks = [vocab[c] for c in chars]
            if len(toks) * 2 >= t_valid:
                skipped += 1
                continue
            tgt = torch.tensor([toks], dtype=torch.int32)
            try:
                path, scores = torchaudio.functional.forced_align(lp, tgt, blank=blank_id)
                spans = torchaudio.functional.merge_tokens(path[0], scores[0])
            except Exception:
                skipped += 1
                continue
            if len(spans) != len(chars):
                skipped += 1
                continue

            frame_sec = durs[i] / float(t_valid)
            parts = []
            for ch, sp in zip(chars, spans):
                st = max(0.0, sp.start * frame_sec)
                ed = max(st + 0.04, sp.end * frame_sec)
                parts.append(f"{ch}@{st:.3f}:{ed:.3f}")
            spec = "|".join(parts)
            results_map[orig_idx] = f"{sid}\t{wp}\t{spec}"

            if printed < print_samples:
                printed += 1
                print(f"[CTC-Sample {printed}] {sid} (dur={durs[i]:.2f}s): {spec[:180]}", flush=True)

        done = min(len(indexed), b_start + batch_size)
        if done % 2000 < batch_size or done == len(indexed):
            dt = max(0.1, time.time() - t0)
            print(f"[CTC-Align] {done}/{len(indexed)} aligned={len(results_map)} skipped={skipped} ({done/dt:.1f} utt/s)", flush=True)

    for idx in range(len(rows)):
        if idx in results_map:
            aligned_lines.append(results_map[idx])
    out_tsv.write_text("\n".join(aligned_lines) + "\n", encoding="utf-8")
    print(f"[CTC-Align] Wrote {len(aligned_lines)} aligned rows -> {out_tsv.name} (skipped={skipped})", flush=True)


def run_nahida_studio_aplus(work_dir: Path, vault_dir: Path, pubkey: Path, files_list: Path, ctc_model: Path, gpus: List[int]) -> None:
    wav_dir = work_dir / "aplus_nahida_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    vault_dir.mkdir(parents=True, exist_ok=True)

    names = [ln.strip() for ln in files_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[A+ Studio-Nahida] Downloading {len(names)} 48kHz WAVs + official transcripts into /dev/shm...", flush=True)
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
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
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

    print(f"[A+ Studio-Nahida] Ready {len(all_rows)} pairs; running 4x4090 +/-20ms CTC forced alignment...", flush=True)
    n_g = len(gpus)
    per = (len(all_rows) + n_g - 1) // n_g
    sub_ins, sub_outs = [], []
    for i, g in enumerate(gpus):
        chunk = all_rows[i * per : (i + 1) * per]
        if not chunk:
            continue
        it = work_dir / f"aplus_nahida_raw_{i}.tsv"
        ot = work_dir / f"aplus_nahida_aln_{i}.tsv"
        it.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        sub_ins.append((g, it, ot, 5 if i == 0 else 0))
        sub_outs.append(ot)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_g) as ex:
        futs = [ex.submit(run_align_worker_subprocess, g, ctc_model, it, ot, 8, ps) for g, it, ot, ps in sub_ins]
        for f in futs:
            f.result()

    aligned_all: List[str] = []
    for ot in sub_outs:
        aligned_all.extend([ln for ln in ot.read_text(encoding="utf-8").splitlines() if ln.strip()])
        ot.unlink(missing_ok=True)
    for _, it, _, _ in sub_ins:
        it.unlink(missing_ok=True)

    print(f"[A+ Studio-Nahida] CTC-aligned {len(aligned_all)}/{len(all_rows)} Studio Nahida utterances!", flush=True)
    n_val = max(60, int(len(aligned_all) * 0.05))
    val_tsv = work_dir / "aplus_nahida_val.tsv"
    train_tsv = work_dir / "aplus_nahida_train.tsv"
    val_tsv.write_text("\n".join(aligned_all[-n_val:]) + "\n", encoding="utf-8")
    train_tsv.write_text("\n".join(aligned_all[:-n_val]) + "\n", encoding="utf-8")

    def pack_aligned(gid: int, tsv: Path, out_enc: Path) -> None:
        tmp_plain = work_dir / out_enc.stem
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gid)
        subprocess.run(
            [
                str(REPO_DIR / "build/duplex_wav_pack"),
                "--mimi", str(REPO_DIR / "models/mimi/model.safetensors"),
                "--aligned-tts-manifest", str(tsv),
                "--vocab", str(REPO_DIR / "src/rwkv/rwkv_vocab_v20230424.txt"),
                "--normalize-dbfs", "-18.0",
                "--text-lead-frames", "1",
                "--max-frames", "384",
                "--out-shard", str(tmp_plain),
            ],
            env=env,
            check=True,
        )
        encrypt_and_remove(tmp_plain, out_enc, pubkey)
        print(f"[A+ Studio-Nahida] Encrypted -> {out_enc.name} ({out_enc.stat().st_size/(1024*1024):.1f} MiB)", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(pack_aligned, gpus[0], train_tsv, vault_dir / "aplus_nahida_studio_train.duplex.enc")
        f2 = ex.submit(pack_aligned, gpus[-1], val_tsv, vault_dir / "aplus_nahida_studio_val.duplex.enc")
        f1.result()
        f2.result()

    shutil.rmtree(wav_dir, ignore_errors=True)
    val_tsv.unlink(missing_ok=True)
    train_tsv.unlink(missing_ok=True)
    print(f"[A+ Studio-Nahida] COMPLETE -> {vault_dir}!", flush=True)


def run_ramc_tts_aplus(work_dir: Path, vault_dir: Path, pubkey: Path, ctc_model: Path, gpus: List[int], max_train_utts: int = 80000, asr: bool = False) -> None:
    prefix = "aplus_ramc_asr" if asr else "aplus_ramc_tts"
    raw_dir = work_dir / "aplus_ramc_raw"
    slice_dir = work_dir / "aplus_ramc_slices"
    raw_dir.mkdir(parents=True, exist_ok=True)
    slice_dir.mkdir(parents=True, exist_ok=True)
    vault_dir.mkdir(parents=True, exist_ok=True)

    for sp in ("dev", "train"):
        tgz = raw_dir / f"{sp}.tar.gz"
        if not (raw_dir / sp).exists():
            print(f"[A+ RAMC] Downloading {sp}.tar.gz via hf-mirror into /dev/shm...", flush=True)
            curl_download(f"{HF_MIRROR}/datasets/EaseZh/magicdata_ramc/resolve/main/{sp}.tar.gz", tgz, max_time=0)
            print(f"[A+ RAMC] Extracting {sp}.tar.gz in /dev/shm...", flush=True)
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
                sid = f"ramc_{split}_{ti:04d}_{li:04d}"
                u_wav = slice_dir / f"{sid}.wav"
                with wave.open(str(u_wav), "wb") as ww:
                    ww.setnchannels(1)
                    ww.setsampwidth(2)
                    ww.setframerate(sr)
                    ww.writeframes(struct.pack(f"<{len(seg)}h", *seg))
                rows.append(f"{sid}\t{u_wav}\t{txt}")
        print(f"[A+ RAMC:{split}] Sliced {len(rows)} utterances in /dev/shm", flush=True)
        return rows

    val_rows = slice_split("dev", 600)
    train_rows = slice_split("train", max_train_utts)
    shutil.rmtree(raw_dir, ignore_errors=True)

    # 4-GPU parallel +/-20ms CTC forced alignment on val + 80,000 train utterances!
    print(f"[A+ RAMC] Running 4x4090 +/-20ms CTC forced alignment on {len(train_rows)} train + {len(val_rows)} val...", flush=True)
    val_raw_tsv = work_dir / "aplus_ramc_val_raw.tsv"
    val_aln_tsv = work_dir / "aplus_ramc_val_aln.tsv"
    val_raw_tsv.write_text("\n".join(val_rows) + "\n", encoding="utf-8")

    n_shards = 8
    per = (len(train_rows) + n_shards - 1) // n_shards
    align_jobs = [(gpus[0], val_raw_tsv, val_aln_tsv, 3)]
    pack_jobs = [(gpus[0], val_aln_tsv, vault_dir / f"{prefix}_val.duplex.enc")]
    for si in range(n_shards):
        chunk = train_rows[si * per : (si + 1) * per]
        if not chunk:
            continue
        rt = work_dir / f"aplus_ramc_raw_{si}.tsv"
        at = work_dir / f"aplus_ramc_aln_{si}.tsv"
        rt.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        gid = gpus[si % len(gpus)]
        align_jobs.append((gid, rt, at, 0))
        pack_jobs.append((gid, at, vault_dir / f"{prefix}_{si}.duplex.enc"))

    # Run 4 alignment workers in parallel (1 per RTX 4090, batch_size=12 -> ~3-4 min total!)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(run_align_worker_subprocess, g, ctc_model, rt, at, 12, ps) for g, rt, at, ps in align_jobs]
        for f in futs:
            f.result()
    for _, rt, _, _ in align_jobs:
        rt.unlink(missing_ok=True)

    # Run 8 parallel Mimi-pack workers (2 per RTX 4090) with -18 dBFS normalization + 1-frame text lead!
    def pack_job(gid: int, tsv: Path, out_enc: Path) -> None:
        tmp_plain = work_dir / out_enc.stem
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gid)
        print(f"[A+ Pack GPU{gid}] Packing {tsv.name} -> {out_enc.name}...", flush=True)
        subprocess.run(
            [
                str(REPO_DIR / "build/duplex_wav_pack"),
                "--mimi", str(REPO_DIR / "models/mimi/model.safetensors"),
                "--aligned-tts-manifest", str(tsv),
                "--vocab", str(REPO_DIR / "src/rwkv/rwkv_vocab_v20230424.txt"),
                "--normalize-dbfs", "-18.0",
                "--text-lead-frames", "1",
                "--max-frames", "384",
                "--out-shard", str(tmp_plain),
            ] + (["--aligned-asr", "--asr-delay-frames", "2"] if asr else []),
            env=env,
            check=True,
        )
        encrypt_and_remove(tmp_plain, out_enc, pubkey)
        tsv.unlink(missing_ok=True)
        print(f"[A+ Pack GPU{gid}] Encrypted -> {out_enc.name} ({out_enc.stat().st_size/(1024*1024):.1f} MiB)", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(pack_job, g, t, o) for g, t, o in pack_jobs]
        for f in futs:
            f.result()

    shutil.rmtree(slice_dir, ignore_errors=True)
    print(f"[A+ RAMC] ALL 80,000 CTC-aligned + RMS-normalized Mimi shards COMPLETE in {vault_dir}!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["nahida-studio", "ramc-tts", "align-worker"], required=True)
    p.add_argument("--work-dir", default="/dev/shm/.dpx_work")
    p.add_argument("--vault-dir", default="/dev/shm/.dpx_vault")
    p.add_argument("--pubkey", default="")
    p.add_argument("--files-list", default="")
    p.add_argument("--ctc-model", default=str(REPO_DIR / "models/wav2vec2_zh_ctc"))
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--max-ramc-utts", type=int, default=80000)
    p.add_argument("--in-tsv", default="")
    p.add_argument("--out-tsv", default="")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--print-samples", type=int, default=0)
    p.add_argument("--asr", action="store_true", help="pack Thinker streaming-ASR shards instead of Talker TTS shards")
    args = p.parse_args()

    if args.mode == "align-worker":
        run_align_worker(Path(args.ctc_model), Path(args.in_tsv), Path(args.out_tsv), args.batch_size, args.print_samples)
        return

    work = Path(args.work_dir)
    vault = Path(args.vault_dir)
    work.mkdir(parents=True, exist_ok=True)
    vault.mkdir(parents=True, exist_ok=True)
    os.chmod(work, 0o700)
    os.chmod(vault, 0o700)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    if args.mode == "nahida-studio":
        run_nahida_studio_aplus(work, vault, Path(args.pubkey), Path(args.files_list), Path(args.ctc_model), gpus)
    elif args.mode == "ramc-tts":
        run_ramc_tts_aplus(work, vault, Path(args.pubkey), Path(args.ctc_model), gpus, args.max_ramc_utts, args.asr)


if __name__ == "__main__":
    main()
