#!/usr/bin/env python3
"""
Full-Throttle 4x RTX 4090 Zero-SSD Pipeline running natively on rwkv-125 inside /dev/shm (63 GiB tmpfs).

Zero local uplink bottleneck: downloads public open-source raw audio directly from hf-mirror.com
into /dev/shm (RAM), runs all 4x RTX 4090 in parallel for Mimi packing and Seed-VC Nahida timbre
conversion, immediately encrypts all output `.duplex` shards with local RSA-4096 `public.pem` ->
`.duplex.enc` (RWKVDPE1), and deletes all transient raw audio from /dev/shm.

Physical NVMe SSD usage for private data: 0 bytes.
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
import urllib.request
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


def split_cn_chunks(text: str, start: float, end: float) -> List[List]:
    units: List[str] = []
    buf = ""
    for ch in text:
        if ord(ch) < 128:
            if ch.isspace():
                if buf:
                    units.append(buf)
                    buf = ""
            else:
                buf += ch
        else:
            if buf:
                units.append(buf)
                buf = ""
            units.append(ch)
    if buf:
        units.append(buf)
    if not units or end <= start:
        return []
    step = max(0.08, end - start) / len(units)
    return [[u, [round(start + i * step, 3), round(start + (i + 1) * step, 3)], "SPEAKER_MAIN"] for i, u in enumerate(units)]


def curl_download(url: str, dst: Path, optional: bool = False) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1000:
        if dst.suffix == ".wav":
            try:
                with wave.open(str(dst), "rb") as w:
                    expected = 44 + w.getnframes() * w.getnchannels() * w.getsampwidth()
                    if w.getnframes() > 8000 and dst.stat().st_size >= expected:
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
    for attempt in range(4):
        res = subprocess.run(
            [
                "curl", "-fL", "-C", "-", "--retry", "3",
                "--connect-timeout", "15", "--speed-limit", "10000", "--speed-time", "25",
                "--max-time", "180", "-sS", "-o", str(dst), url,
            ],
            check=False,
        )
        if res.returncode == 0 and dst.exists() and dst.stat().st_size > 100:
            return True
        if res.returncode == 33:
            dst.unlink(missing_ok=True)
    if optional:
        dst.unlink(missing_ok=True)
        print(f"[warn] Skipping failed download: {dst.name}", flush=True)
        return False
    raise RuntimeError(f"curl_download failed after retries: {url}")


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


def run_stage1_ramc_4gpu(work_dir: Path, vault_dir: Path, pubkey: Path, max_train_utts: int = 80000) -> None:
    """
    Pulls MagicData-RAMC (dev + train) from hf-mirror directly into /dev/shm, slices utterances,
    and packs across 8 parallel GPU workers (2 per RTX 4090 = 100% 4x4090 saturation!),
    encrypting every shard immediately with public.pem and freeing /dev/shm raw audio.
    """
    raw_dir = work_dir / "ramc_raw"
    slice_dir = work_dir / "ramc_slices"
    raw_dir.mkdir(parents=True, exist_ok=True)
    slice_dir.mkdir(parents=True, exist_ok=True)
    vault_dir.mkdir(parents=True, exist_ok=True)

    for sp in ("dev", "train"):
        tgz = raw_dir / f"{sp}.tar.gz"
        if not (raw_dir / sp).exists():
            print(f"[RAMC] Downloading {sp}.tar.gz via hf-mirror directly into /dev/shm...", flush=True)
            curl_download(f"{HF_MIRROR}/datasets/EaseZh/magicdata_ramc/resolve/main/{sp}.tar.gz", tgz)
            print(f"[RAMC] Extracting {sp}.tar.gz in /dev/shm...", flush=True)
            with tarfile.open(tgz, "r:gz") as tf:
                tf.extractall(raw_dir)
            tgz.unlink(missing_ok=True)

    def slice_split(split: str, cap: int) -> List[str]:
        txt_dir = raw_dir / split / "txt"
        wav_dir = raw_dir / split / "wav"
        rows: List[str] = []
        txts = sorted(txt_dir.glob("*.txt"))
        for ti, tp in enumerate(txts):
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
            if sw != 2 or nf < sr:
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
        print(f"[RAMC:{split}] Sliced {len(rows)} utterances in /dev/shm", flush=True)
        return rows

    val_rows = slice_split("dev", 1000)
    train_rows = slice_split("train", max_train_utts)
    # Free raw long WAVs immediately before GPU packing
    shutil.rmtree(raw_dir, ignore_errors=True)

    # Split train_rows into 8 shards -> 2 parallel workers per RTX 4090 (8 total) for 100% 4x4090 utilization!
    n_shards = 8
    per = (len(train_rows) + n_shards - 1) // n_shards
    jobs: List[Tuple[int, Path, Path]] = []

    val_tsv = work_dir / "stage1_asr_val.tsv"
    val_tsv.write_text("\n".join(val_rows) + "\n", encoding="utf-8")
    jobs.append((0, val_tsv, vault_dir / "stage1_asr_val.duplex.enc"))

    for si in range(n_shards):
        chunk = train_rows[si * per : (si + 1) * per]
        if not chunk:
            continue
        tsv = work_dir / f"stage1_asr_{si}.tsv"
        tsv.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        jobs.append((si % 4, tsv, vault_dir / f"stage1_asr_{si}.duplex.enc"))

    def pack_job(gid: int, tsv: Path, out_enc: Path) -> None:
        if out_enc.exists() and out_enc.stat().st_size > 1024:
            return
        tmp_plain = work_dir / (out_enc.stem)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gid)
        print(f"[Pack GPU{gid}] Packing {tsv.name} -> {out_enc.name}...", flush=True)
        subprocess.run(
            [
                str(REPO_DIR / "build/duplex_wav_pack"),
                "--mimi", str(REPO_DIR / "models/mimi/model.safetensors"),
                "--asr-manifest", str(tsv),
                "--vocab", str(REPO_DIR / "src/rwkv/rwkv_vocab_v20230424.txt"),
                "--max-frames", "384",
                "--out-shard", str(tmp_plain),
            ],
            env=env,
            check=True,
        )
        encrypt_and_remove(tmp_plain, out_enc, pubkey)
        print(f"[Pack GPU{gid}] Encrypted -> {out_enc.name} ({out_enc.stat().st_size/(1024*1024):.1f} MiB)", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(pack_job, g, t, o) for g, t, o in jobs]
        for fut in futs:
            fut.result()

    shutil.rmtree(slice_dir, ignore_errors=True)
    print(f"[RAMC] Stage-1 ASR 8-way 4x4090 packing + encryption COMPLETE in {vault_dir}!", flush=True)


def run_stage2_nahida_smoothconv_4gpu(
    work_dir: Path,
    vault_dir: Path,
    pubkey: Path,
    ref_wav: Path,
    subset: str = "none_edu_20h_2ch",
    max_convs: int = 160,
    gpus: List[int] = [0, 1, 2, 3],
    diffusion_steps: int = 20,
    workers_per_gpu: int = 2,
    tag_prefix: str = "stage2_nahida",
    stems_file: str = "",
) -> None:
    """
    Pulls SmoothConv 2ch directly from hf-mirror into /dev/shm, pre-warms Seed-VC weights once,
    runs Seed-VC across (len(gpus) * workers_per_gpu) parallel GPU workers to unify Left (Agent)
    channel -> Nahida studio voice (keeping Right/User channel 100% original multi-speaker),
    packs `.duplex`, encrypts with public.pem -> `.duplex.enc`, and cleans raw audio from /dev/shm.
    """
    sc_raw = work_dir / f"sc_raw_{subset}"
    sc_in = work_dir / f"sc_stereo_in_{subset}"
    sc_vc = work_dir / f"sc_stereo_vc_{subset}"
    for d in (sc_raw, sc_in, sc_vc, vault_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Pre-warm Seed-VC HuggingFace weights ONCE before spawning parallel GPU workers (avoids cache race)
    warm_env = os.environ.copy()
    warm_env["CUDA_VISIBLE_DEVICES"] = str(gpus[0])
    warm_env["HF_ENDPOINT"] = HF_MIRROR
    warm_env["HF_HUB_DISABLE_XET"] = "1"
    print(f"[SmoothConv-Nahida] Pre-warming Seed-VC weights on GPU{gpus[0]}...", flush=True)
    subprocess.run(
        [
            str(REPO_DIR / ".venv-vc/bin/python"),
            str(REPO_DIR / "scripts/unify_agent_timbre_vc.py"),
            "--seed-vc-dir", str(REPO_DIR / "third_party/seed-vc"),
            "--ref-wav", str(ref_wav),
            "--stereo-in-dir", str(sc_in),
            "--stereo-out-dir", str(sc_vc),
            "--diffusion-steps", str(diffusion_steps),
            "--warmup-only",
        ],
        env=warm_env,
        check=True,
    )

    if stems_file and Path(stems_file).exists():
        stems = [ln.strip() for ln in Path(stems_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        api_url = f"{HF_MIRROR}/api/datasets/qualialabsAI/SmoothConv/tree/main/{subset}"
        req = urllib.request.Request(api_url, headers={"User-Agent": "curl/8"})
        items = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
        stems = sorted({Path(x["path"]).stem for x in items if x.get("type") == "file" and x["path"].endswith(".wav")})
    if max_convs > 0:
        stems = stems[:max_convs]
    print(f"[SmoothConv-Nahida] Downloading {len(stems)} stereo pairs from {subset} via hf-mirror into /dev/shm...", flush=True)

    dl_tasks = []
    for st in stems:
        for ext in (".json", ".wav"):
            rel = f"{subset}/{st}{ext}"
            dl_tasks.append((f"{HF_MIRROR}/datasets/qualialabsAI/SmoothConv/resolve/main/{urllib.parse.quote(rel)}", sc_raw / f"{st}{ext}"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(lambda t: curl_download(t[0], t[1], optional=True), dl_tasks))

    # Build Kyutai-compatible stereo pairs (both perspectives -> 2x full-duplex data!)
    pair_idx = 0
    for jpath in sorted(sc_raw.glob("*.json")):
        wpath = jpath.with_suffix(".wav")
        if not wpath.exists():
            continue
        try:
            meta = json.loads(jpath.read_text(encoding="utf-8"))
            with wave.open(str(wpath), "rb") as w:
                nch, sr, sw, nf = w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()
                raw = w.readframes(nf)
        except Exception:
            continue
        if nch != 2 or sw != 2 or nf < sr or len(raw) != nf * 4:
            continue
        samples = struct.unpack(f"<{nf * 2}h", raw)
        ch0, ch1 = samples[0::2], samples[1::2]
        instances = meta.get("instances", [])
        for agent_ch in (0, 1):
            aligns = []
            for inst in sorted(instances, key=lambda x: float(x.get("start", 0.0))):
                if int(inst.get("channelIndex", -1)) != agent_ch:
                    continue
                txt = clean_zh(inst.get("text", ""))
                if txt:
                    aligns.extend(split_cn_chunks(txt, float(inst.get("start", 0.0)), float(inst.get("end", 0.0))))
            if len(aligns) < 6:
                continue
            out_w = sc_in / f"{pair_idx}.wav"
            out_j = sc_in / f"{pair_idx}.json"
            if agent_ch == 0:
                os.link(wpath, out_w)
            else:
                swapped = [0] * (nf * 2)
                swapped[0::2] = ch1
                swapped[1::2] = ch0
                with wave.open(str(out_w), "wb") as ww:
                    ww.setnchannels(2)
                    ww.setsampwidth(2)
                    ww.setframerate(sr)
                    ww.writeframes(struct.pack(f"<{nf * 2}h", *swapped))
            out_j.write_text(json.dumps({"alignments": aligns}, ensure_ascii=False), encoding="utf-8")
            pair_idx += 1

    shutil.rmtree(sc_raw, ignore_errors=True)
    n_workers = max(1, len(gpus) * max(1, workers_per_gpu))
    print(f"[SmoothConv-Nahida] Prepared {pair_idx} dual-perspective stereo convs; launching {n_workers} parallel Seed-VC workers across GPUs {gpus}...", flush=True)

    # Split stereo pairs across workers for parallel Seed-VC + Mimi pack + encrypt
    all_wavs = sorted(sc_in.glob("*.wav"), key=lambda p: int(p.stem))
    n_val = max(8, int(len(all_wavs) * 0.05))
    val_wavs = all_wavs[-n_val:]
    train_wavs = all_wavs[:-n_val]

    chunks = []
    per = max(1, (len(train_wavs) + n_workers - 1) // n_workers)
    for i in range(n_workers):
        gid = gpus[i % len(gpus)]
        sub_wavs = train_wavs[i * per : (i + 1) * per]
        if sub_wavs:
            chunks.append((gid, f"{tag_prefix}_{i}", sub_wavs))
    chunks.append((gpus[0], f"{tag_prefix}_val", val_wavs))

    def run_vc_pack_chunk(gid: int, tag: str, wav_list: List[Path]) -> None:
        out_enc = vault_dir / f"{tag}.duplex.enc"
        if out_enc.exists() and out_enc.stat().st_size > 1024:
            return
        in_sub = work_dir / f"in_{tag}"
        vc_sub = work_dir / f"vc_{tag}"
        in_sub.mkdir(parents=True, exist_ok=True)
        vc_sub.mkdir(parents=True, exist_ok=True)
        for wp in wav_list:
            os.link(wp, in_sub / wp.name)
            shutil.copy2(wp.with_suffix(".json"), in_sub / (wp.stem + ".json"))

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gid)
        env["HF_ENDPOINT"] = HF_MIRROR
        env["HF_HUB_DISABLE_XET"] = "1"
        print(f"[VC+Pack GPU{gid}] {tag}: converting {len(wav_list)} Agent tracks -> Nahida voice...", flush=True)
        subprocess.run(
            [
                str(REPO_DIR / ".venv-vc/bin/python"),
                str(REPO_DIR / "scripts/unify_agent_timbre_vc.py"),
                "--seed-vc-dir", str(REPO_DIR / "third_party/seed-vc"),
                "--python", str(REPO_DIR / ".venv-vc/bin/python"),
                "--ref-wav", str(ref_wav),
                "--stereo-in-dir", str(in_sub),
                "--stereo-out-dir", str(vc_sub),
                "--diffusion-steps", str(diffusion_steps),
            ],
            env=env,
            check=True,
        )
        shutil.rmtree(in_sub, ignore_errors=True)

        tmp_plain = work_dir / f"{tag}.duplex"
        subprocess.run(
            [
                str(REPO_DIR / "build/duplex_wav_pack"),
                "--mimi", str(REPO_DIR / "models/mimi/model.safetensors"),
                "--stereo-dir", str(vc_sub),
                "--vocab", str(REPO_DIR / "src/rwkv/rwkv_vocab_v20230424.txt"),
                "--window-frames", "128",
                "--start-index", "0",
                "--max-files", str(len(wav_list) + 10),
                "--out-shard", str(tmp_plain),
            ],
            env=env,
            check=True,
        )
        encrypt_and_remove(tmp_plain, out_enc, pubkey)
        # Keep 2 sample converted WAVs in vault_dir/nahida_vc_samples for optional auditioning, delete rest
        if tag.endswith("_val"):
            sdir = vault_dir / "nahida_vc_samples"
            sdir.mkdir(parents=True, exist_ok=True)
            for sw in sorted(vc_sub.glob("*.wav"))[:2]:
                shutil.copy2(sw, sdir / f"{tag}_{sw.name}")
        shutil.rmtree(vc_sub, ignore_errors=True)
        print(f"[VC+Pack GPU{gid}] {tag} DONE -> {out_enc.name} ({out_enc.stat().st_size/(1024*1024):.1f} MiB)", flush=True)

    # Run train chunks across all workers simultaneously, then val chunk
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(run_vc_pack_chunk, g, t, wl) for g, t, wl in chunks[:-1]]
        for fut in futs:
            fut.result()
    g, t, wl = chunks[-1]
    run_vc_pack_chunk(g, t, wl)
    shutil.rmtree(sc_in, ignore_errors=True)
    shutil.rmtree(sc_vc, ignore_errors=True)
    print(f"[SmoothConv-Nahida] ALL DONE -> {vault_dir}!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["stage1-ramc", "stage2-nahida", "both"], required=True)
    p.add_argument("--work-dir", default="/dev/shm/.dpx_work")
    p.add_argument("--vault-dir", default="/dev/shm/.dpx_vault")
    p.add_argument("--pubkey", required=True)
    p.add_argument("--ref-wav", default="")
    p.add_argument("--max-ramc-utts", type=int, default=80000)
    p.add_argument("--smoothconv-subset", default="none_edu_20h_2ch")
    p.add_argument("--smoothconv-max-convs", type=int, default=160)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--workers-per-gpu", type=int, default=2)
    p.add_argument("--tag-prefix", default="stage2_nahida")
    p.add_argument("--stems-file", default="")
    p.add_argument("--diffusion-steps", type=int, default=20)
    args = p.parse_args()

    work = Path(args.work_dir)
    vault = Path(args.vault_dir)
    work.mkdir(parents=True, exist_ok=True)
    vault.mkdir(parents=True, exist_ok=True)
    os.chmod(work, 0o700)
    os.chmod(vault, 0o700)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    if args.mode in ("stage1-ramc", "both"):
        run_stage1_ramc_4gpu(work, vault, Path(args.pubkey), args.max_ramc_utts)
    if args.mode in ("stage2-nahida", "both"):
        assert args.ref_wav, "--ref-wav required for stage2-nahida"
        run_stage2_nahida_smoothconv_4gpu(
            work, vault, Path(args.pubkey), Path(args.ref_wav),
            args.smoothconv_subset, args.smoothconv_max_convs, gpus, args.diffusion_steps,
            args.workers_per_gpu, args.tag_prefix, args.stems_file,
        )


if __name__ == "__main__":
    main()
