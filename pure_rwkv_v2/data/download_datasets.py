#!/usr/bin/env python3
"""Resumable Multi-Stream Dataset Downloader & Manifest Builder for Pure-RWKV 2.0 Full-Duplex.

Assembles the full Chinese speech corpus under `pure_rwkv_v2/data_raw/`:
  1. Reused existing local datasets (zero duplication via symlinks):
     - AISHELL-1 (178h, 15 GB)
     - MagicData-RAMC (180h, 15 GB)
     - Certified v3 pure-Chinese search/persona/duplex scripts (9,604 rows) + March 7th studio refs
  2. Open high-speed downloads (zero gated blockers):
     - AISHELL-3 (OpenSLR #93, 85h, 218-speaker 44.1kHz studio Mandarin, 17.75 GB) -> Stage 3A
     - qualialabsAI/SmoothConv (all 5 stereo 2ch full-duplex subsets, ~130h, 40.89 GB) -> Stage 2
     - qualialabsAI/DuplexConv (curated Edu + none_Edu shards + metadata, ~60-80h, 14.8 GB) -> Stage 2
  3. Optional gated datasets (`--include-gated` after clicking Agree on HuggingFace):
     - Wenetspeech4TTS/WenetSpeech4TTS (Premium)
     - BAAI/RealTalk-CN
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DATA_RAW = ROOT / "data_raw"

SMOOTHCONV_2CH_DIRS = [
    "edu_10_2ch",
    "edu_10h_2ch",
    "edu_20h_2ch",
    "none_edu_20h_2ch",
    "none_edu_70h_2ch",
]

DUPLEXCONV_CURATED_FILES = [
    "README.md",
    "none_Edu/jsons.tar.gz",
    "none_Edu/audios/none_Edu_0001.tar",
    "Edu/audios/Edu_0001.tar",
]


def _hf_headers() -> dict[str, str]:
    h = {"User-Agent": "RWKV-PureDuplex-Downloader/2.0"}
    tok_p = Path.home() / ".cache/huggingface/token"
    tok = os.environ.get("HF_TOKEN") or (tok_p.read_text().strip() if tok_p.exists() else "")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


import requests


def _ensure_aria2() -> bool:
    return shutil.which("aria2c") is not None


def _python_range_download(
    urls: list[str],
    out_dir: Path,
    out_name: str,
    headers: dict[str, str] | None = None,
    num_chunks: int = 8,
) -> Path:
    """Fast pure-Python resumable multi-connection HTTP range downloader (zero external binary deps)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / out_name
    part = out_dir / f"{out_name}.part"
    meta_p = out_dir / f"{out_name}.meta.json"
    hdrs = dict(headers or {})
    hdrs.setdefault("User-Agent", "RWKV-PureDuplex-Downloader/2.0")

    # Probe first working URL & total size
    active_url = ""
    total_size = 0
    accept_ranges = False
    for u in urls:
        try:
            r = requests.head(u, headers=hdrs, allow_redirects=True, timeout=15)
            if r.status_code in (200, 206):
                active_url = r.url
                total_size = int(r.headers.get("Content-Length") or 0)
                accept_ranges = (r.headers.get("Accept-Ranges", "").lower() == "bytes") or total_size > 0
                break
        except Exception:
            continue
    if not active_url:
        active_url = urls[0]

    if target.exists() and target.stat().st_size > 0 and (total_size == 0 or target.stat().st_size == total_size):
        print(f"[SKIP] {target} already complete ({target.stat().st_size / 1024**2:.1f} MB)", flush=True)
        return target

    # Small files (< 32 MB) or unknown size -> single resumable stream
    if total_size < 32 * 1024 * 1024 or not accept_ranges:
        existing = part.stat().st_size if part.exists() else 0
        req_h = dict(hdrs)
        if existing > 0 and total_size > 0 and existing < total_size:
            req_h["Range"] = f"bytes={existing}-"
        else:
            existing = 0
        for attempt in range(5):
            try:
                with requests.get(active_url, headers=req_h, stream=True, timeout=(15, 60)) as r:
                    r.raise_for_status()
                    mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
                    with open(part, mode) as f:
                        for blk in r.iter_content(chunk_size=1024 * 1024):
                            if blk:
                                f.write(blk)
                break
            except Exception as exc:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
                existing = part.stat().st_size if part.exists() else 0
                if existing > 0:
                    req_h["Range"] = f"bytes={existing}-"
        part.rename(target)
        return target

    # Large files (>= 32 MB) -> parallel chunked range download into pre-allocated .part file!
    chunk_sz = 16 * 1024 * 1024  # 16 MB segments for clean resume granularity
    n_segs = (total_size + chunk_sz - 1) // chunk_sz
    done_segs: set[int] = set()
    if part.exists() and part.stat().st_size == total_size and meta_p.exists():
        try:
            done_segs = set(json.loads(meta_p.read_text()).get("done", []))
        except Exception:
            done_segs = set()
    else:
        with open(part, "wb") as f:
            f.truncate(total_size)
        done_segs = set()

    print(
        f"[DL-PY] {target.name} ({total_size / 1024**3:.2f} GB, {len(done_segs)}/{n_segs} segs done, {num_chunks} workers)",
        flush=True,
    )
    t0 = time.perf_counter()
    bytes_new = 0
    import threading

    lock = threading.Lock()
    last_log = [t0]

    def _fetch_seg(idx: int) -> None:
        nonlocal bytes_new
        s0 = idx * chunk_sz
        s1 = min(total_size - 1, s0 + chunk_sz - 1)
        expected = s1 - s0 + 1
        for attempt in range(6):
            u_try = urls[attempt % len(urls)] if attempt >= 2 else active_url
            try:
                rh = {**hdrs, "Range": f"bytes={s0}-{s1}"}
                with requests.get(u_try, headers=rh, stream=True, timeout=(15, 60)) as r:
                    if r.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {r.status_code}")
                    buf = bytearray()
                    for blk in r.iter_content(chunk_size=512 * 1024):
                        if blk:
                            buf.extend(blk)
                    if len(buf) != expected:
                        raise RuntimeError(f"short read {len(buf)} != {expected}")
                with open(part, "r+b") as f:
                    f.seek(s0)
                    f.write(buf)
                with lock:
                    done_segs.add(idx)
                    bytes_new += expected
                    now = time.perf_counter()
                    if len(done_segs) % 8 == 0 or (now - last_log[0]) >= 20.0:
                        meta_p.write_text(json.dumps({"size": total_size, "done": sorted(done_segs)}))
                        pct = 100.0 * len(done_segs) / n_segs
                        mb_s = (bytes_new / 1024**2) / max(0.1, now - t0)
                        print(f"  [{target.name}] {len(done_segs)}/{n_segs} ({pct:.1f}%) | {mb_s:.2f} MiB/s", flush=True)
                        last_log[0] = now
                return
            except Exception as exc:
                if attempt == 5:
                    raise RuntimeError(f"seg {idx} failed after retries: {exc}") from exc
                time.sleep(2 * (attempt + 1))

    todo_segs = [i for i in range(n_segs) if i not in done_segs]
    with ThreadPoolExecutor(max_workers=num_chunks) as ex:
        futs = [ex.submit(_fetch_seg, i) for i in todo_segs]
        for fut in as_completed(futs):
            fut.result()

    meta_p.unlink(missing_ok=True)
    part.rename(target)
    dt = max(0.1, time.perf_counter() - t0)
    print(f"[DONE] {target} ({total_size / 1024**3:.2f} GB in {dt:.1f}s)", flush=True)
    return target


def _aria2_download_one(urls: list[str], out_dir: Path, out_name: str, extra_headers: list[str] | None = None) -> Path:
    if not _ensure_aria2():
        hdr_map: dict[str, str] = {}
        for h in extra_headers or []:
            k, _, v = h.partition(":")
            if k.strip():
                hdr_map[k.strip()] = v.strip()
        return _python_range_download(urls, out_dir, out_name, headers=hdr_map, num_chunks=8)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / out_name
    ctrl = out_dir / f"{out_name}.aria2"
    if target.exists() and target.stat().st_size > 0 and not ctrl.exists():
        print(f"[SKIP] {target} already complete ({target.stat().st_size / 1024**2:.1f} MB)", flush=True)
        return target
    cmd = [
        "aria2c",
        "-x", "16",
        "-s", "16",
        "-k", "8M",
        "-c",
        "--auto-file-renaming=false",
        "--allow-overwrite=true",
        "--max-tries=8",
        "--retry-wait=5",
        "--console-log-level=warn",
        "--summary-interval=20",
        "-d", str(out_dir),
        "-o", out_name,
    ]
    for h in extra_headers or []:
        cmd.extend(["--header", h])
    cmd.extend(urls)
    print(f"[DL] aria2c -> {target}", flush=True)
    subprocess.run(cmd, check=True)
    return target


def download_aishell3() -> dict:
    dst = DATA_RAW / "aishell3_85h"
    urls = [
        "https://www.openslr.org/resources/93/data_aishell3.tgz",
        "https://openslr.elda.org/resources/93/data_aishell3.tgz",
    ]
    tgz = _aria2_download_one(urls, dst, "data_aishell3.tgz")
    return {
        "name": "AISHELL-3 (OpenSLR #93)",
        "stage": "Stage 3A (Multi-speaker studio Mandarin TTS, 218 speakers, 85h)",
        "path": str(dst),
        "archive": str(tgz),
        "size_gb": round(tgz.stat().st_size / 1024**3, 2) if tgz.exists() else 0.0,
    }


def download_duplexconv_curated() -> dict:
    dst = DATA_RAW / "duplexconv_curated"
    hdrs = _hf_headers()
    extra = [f"Authorization: {hdrs['Authorization']}"] if "Authorization" in hdrs else []
    done_files = []
    for rel in DUPLEXCONV_CURATED_FILES:
        out_path = dst / rel
        urls = [
            f"https://huggingface.co/datasets/qualialabsAI/DuplexConv/resolve/main/{rel}",
            f"https://hf-mirror.com/datasets/qualialabsAI/DuplexConv/resolve/main/{rel}",
        ]
        _aria2_download_one(urls, out_path.parent, out_path.name, extra_headers=extra)
        done_files.append(str(out_path))
    tot_gb = sum(Path(p).stat().st_size for p in done_files if Path(p).exists()) / 1024**3
    return {
        "name": "qualialabsAI/DuplexConv (Curated Edu + none_Edu Slice)",
        "stage": "Stage 2 (Multi-domain Chinese full-duplex dialogue, ~60-80h)",
        "path": str(dst),
        "files": len(done_files),
        "size_gb": round(tot_gb, 2),
    }


def download_smoothconv_2ch(workers: int = 12) -> dict:
    dst = DATA_RAW / "smoothconv_2ch_130h"
    dst.mkdir(parents=True, exist_ok=True)
    hdrs = _hf_headers()

    hf_base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    # Collect full file list across all 5 stereo 2ch folders
    tasks: list[tuple[str, int]] = []
    for sub in SMOOTHCONV_2CH_DIRS:
        api_url = f"{hf_base}/api/datasets/qualialabsAI/SmoothConv/tree/main/{sub}"
        req = urllib.request.Request(api_url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=20) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        for it in items:
            if it.get("type") == "file":
                tasks.append((it["path"], int(it.get("size") or 0)))

    # Write aria2c batch input file for maximum parallel throughput & resume safety!
    input_list = dst / "_aria2_smoothconv_2ch.txt"
    todo = 0
    done_already = 0
    lines: list[str] = []
    for rel, expected_size in tasks:
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        ctrl = target.parent / f"{target.name}.aria2"
        if target.exists() and not ctrl.exists() and (expected_size == 0 or target.stat().st_size == expected_size):
            done_already += 1
            continue
        todo += 1
        u1 = f"{hf_base}/datasets/qualialabsAI/SmoothConv/resolve/main/{rel}"
        u2 = f"https://hf-mirror.com/datasets/qualialabsAI/SmoothConv/resolve/main/{rel}"
        lines.append(u1 if u1 == u2 else f"{u1}\t{u2}")
        lines.append(f"  dir={target.parent}")
        lines.append(f"  out={target.name}")

    print(f"[SmoothConv 2ch] total={len(tasks)} already_ok={done_already} to_download={todo}", flush=True)
    if todo > 0:
        if _ensure_aria2():
            input_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
            cmd = [
                "aria2c",
                "-i", str(input_list),
                "-j", str(workers),
                "-x", "4",
                "-s", "4",
                "-c",
                "--auto-file-renaming=false",
                "--allow-overwrite=true",
                "--max-tries=8",
                "--retry-wait=3",
                "--console-log-level=warn",
                "--summary-interval=20",
            ]
            if "Authorization" in hdrs:
                cmd.extend(["--header", f"Authorization: {hdrs['Authorization']}"])
            subprocess.run(cmd, check=True)
            input_list.unlink(missing_ok=True)
        else:
            # Pure-Python parallel downloader for the 3,276 SmoothConv 2ch WAV+JSON files!
            todo_items = []
            for rel, expected_size in tasks:
                target = dst / rel
                if target.exists() and (expected_size == 0 or target.stat().st_size == expected_size):
                    continue
                todo_items.append((rel, expected_size))
            done_cnt = 0
            bytes_cnt = 0
            t0 = time.perf_counter()
            import threading

            lk = threading.Lock()

            def _dl_one(item: tuple[str, int]) -> None:
                nonlocal done_cnt, bytes_cnt
                rel, exp_sz = item
                target = dst / rel
                part = target.parent / f"{target.name}.part"
                urls = [
                    f"{hf_base}/datasets/qualialabsAI/SmoothConv/resolve/main/{rel}",
                    f"https://hf-mirror.com/datasets/qualialabsAI/SmoothConv/resolve/main/{rel}",
                ]
                for attempt in range(5):
                    u = urls[attempt % 2]
                    try:
                        with requests.get(u, headers=hdrs, stream=True, timeout=(15, 60)) as r:
                            r.raise_for_status()
                            with open(part, "wb") as f:
                                for blk in r.iter_content(chunk_size=512 * 1024):
                                    if blk:
                                        f.write(blk)
                        if exp_sz > 0 and part.stat().st_size != exp_sz:
                            raise RuntimeError(f"size mismatch {part.stat().st_size} != {exp_sz}")
                        part.rename(target)
                        with lk:
                            done_cnt += 1
                            bytes_cnt += target.stat().st_size
                            if done_cnt % 50 == 0 or done_cnt == len(todo_items):
                                mb_s = (bytes_cnt / 1024**2) / max(0.1, time.perf_counter() - t0)
                                print(
                                    f"  [SmoothConv 2ch] {done_cnt}/{len(todo_items)} files "
                                    f"({bytes_cnt/1024**3:.2f} GB) | {mb_s:.2f} MiB/s",
                                    flush=True,
                                )
                        return
                    except Exception:
                        if attempt == 4:
                            raise
                        time.sleep(1.5 * (attempt + 1))

            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_dl_one, it) for it in todo_items]
                for fut in as_completed(futs):
                    fut.result()

    n_wav = sum(1 for _ in dst.rglob("*.wav"))
    n_json = sum(1 for _ in dst.rglob("*.json"))
    tot_gb = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 1024**3
    return {
        "name": "qualialabsAI/SmoothConv (All 5 Stereo 2ch Subsets)",
        "stage": "Stage 2 (Human-annotated 2-channel Chinese full-duplex dialogue, ~130h)",
        "path": str(dst),
        "wav_files": n_wav,
        "json_files": n_json,
        "size_gb": round(tot_gb, 2),
    }


def write_manifest(entries: list[dict]) -> Path:
    def _dir_gb(p: Path) -> float:
        rp = p.resolve()
        if not rp.exists():
            return 0.0
        return round(sum(f.stat().st_size for f in rp.rglob("*") if f.is_file()) / 1024**3, 2)

    base_entries = [
        {
            "name": "AISHELL-1 (Reused local symlink)",
            "stage": "Stage 0 & 1 (Multi-speaker Mandarin ASR, 178h)",
            "path": str(DATA_RAW / "aishell1_178h"),
            "size_gb": _dir_gb(DATA_RAW / "aishell1_178h"),
        },
        {
            "name": "MagicData-RAMC (Reused local symlink)",
            "stage": "Stage 0 & 1 (Natural Chinese conversational speech, 180h)",
            "path": str(DATA_RAW / "magicdata_ramc_180h"),
            "size_gb": _dir_gb(DATA_RAW / "magicdata_ramc_180h"),
        },
        {
            "name": "Certified v3 Pure-Chinese Scripts + March 7th Studio Refs",
            "stage": "Stage 1/2/3B (Text replay + March 7th voice synthesis & search turns, 9,604 rows)",
            "path": str(DATA_RAW / "train_v3_zh.jsonl.gz"),
            "size_gb": round((DATA_RAW / "train_v3_zh.jsonl.gz").stat().st_size / 1024**3, 3)
            if (DATA_RAW / "train_v3_zh.jsonl.gz").exists()
            else 0.0,
        },
    ]
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data_raw_dir": str(DATA_RAW),
        "datasets": base_entries + entries,
        "total_gb": round(sum(e.get("size_gb", 0.0) for e in base_entries + entries), 2),
    }
    out = DATA_RAW / "dataset_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Manifest] Saved {out} (total={manifest['total_gb']} GB)", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only",
        choices=["all", "aishell3", "smoothconv", "duplexconv"],
        default="all",
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    if args.only in ("all", "aishell3"):
        results.append(download_aishell3())
    if args.only in ("all", "duplexconv"):
        results.append(download_duplexconv_curated())
    if args.only in ("all", "smoothconv"):
        results.append(download_smoothconv_2ch(workers=args.workers))
    write_manifest(results)
    print("PURE_RWKV_DATA_DOWNLOAD_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
