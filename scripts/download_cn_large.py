#!/usr/bin/env python3
"""
Large-scale open-source Chinese speech dataset downloader & manifest builder:
  1. qualialabsAI/SmoothConv (all 2ch subsets: edu_10h_2ch, edu_20h_2ch, none_edu_20h_2ch, none_edu_70h_2ch)
     -> ~100h native 2-channel Chinese full-duplex dialogue + clean utterance ASR slices
  2. EaseZh/magicdata_ramc (dev.tar.gz, test.tar.gz, train.tar.gz)
     -> ~180h real Mandarin mobile conversational speech (Stage-1 ASR)
  3. yuekai/aishell (AISHELL-1)
     -> ~178h standard Mandarin ASR (Stage-1 ASR)

All files are downloaded into models/datasets/cn_large/ (gitignored) with resume support.
"""

import argparse
import concurrent.futures
import json
import re
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import List, Tuple

from download_and_prep_cn_data import clean_cn_text, download_file, prepare_smoothconv_stereo_and_asr

ROOT = Path(__file__).resolve().parent.parent
LARGE_ROOT = ROOT / "models/datasets/cn_large"

SMOOTHCONV_2CH_SUBSETS = [
    "none_edu_20h_2ch",
    "none_edu_70h_2ch",
    "edu_10h_2ch",
    "edu_20h_2ch",
]


def list_hf_tree(repo: str, subdir: str = "") -> List[dict]:
    path_part = f"/{urllib.parse.quote(subdir)}" if subdir else ""
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main{path_part}"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def download_smoothconv_all_2ch(subsets: List[str], max_per_subset: int, workers: int) -> List[Path]:
    dirs: List[Path] = []
    for sub in subsets:
        raw_dir = LARGE_ROOT / "smoothconv" / sub
        raw_dir.mkdir(parents=True, exist_ok=True)
        items = list_hf_tree("qualialabsAI/SmoothConv", sub)
        stems = sorted({
            Path(it["path"]).stem
            for it in items
            if it.get("type") == "file" and it["path"].endswith(".wav")
        })
        if max_per_subset > 0:
            stems = stems[:max_per_subset]
        print(f"[SmoothConv] {sub}: {len(stems)} stereo pairs", flush=True)

        tasks: List[Tuple[str, Path]] = []
        for st in stems:
            for ext in (".json", ".wav"):
                rel = f"{sub}/{st}{ext}"
                url = f"https://huggingface.co/datasets/qualialabsAI/SmoothConv/resolve/main/{urllib.parse.quote(rel)}"
                tasks.append((url, raw_dir / f"{st}{ext}"))

        ok = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(download_file, u, p) for u, p in tasks]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                if fut.result():
                    ok += 1
                if idx % 40 == 0 or idx == len(tasks):
                    print(f"[SmoothConv:{sub}] {idx}/{len(tasks)} files ({ok} ok)", flush=True)
        dirs.append(raw_dir)
    return dirs


def download_magicdata_ramc(splits: List[str]) -> Path:
    ramc_dir = LARGE_ROOT / "magicdata_ramc"
    ramc_dir.mkdir(parents=True, exist_ok=True)
    for sp in splits:
        fname = f"{sp}.tar.gz"
        dst = ramc_dir / fname
        url = f"https://huggingface.co/datasets/EaseZh/magicdata_ramc/resolve/main/{fname}"
        print(f"[MagicData-RAMC] Downloading {fname}...", flush=True)
        if not download_file(url, dst):
            raise RuntimeError(f"Failed downloading {url}")
        marker = ramc_dir / f".extracted_{sp}"
        if not marker.exists():
            print(f"[MagicData-RAMC] Extracting {fname}...", flush=True)
            with tarfile.open(dst, "r:gz") as tf:
                tf.extractall(ramc_dir)
            marker.write_text("ok\n")
    return ramc_dir


def download_aishell(workers: int) -> Path:
    ai_dir = LARGE_ROOT / "aishell"
    ai_dir.mkdir(parents=True, exist_ok=True)
    items = list_hf_tree("yuekai/aishell", "data")
    tasks: List[Tuple[str, Path]] = []
    for it in items:
        if it.get("type") != "file":
            continue
        rel = it["path"]
        url = f"https://huggingface.co/datasets/yuekai/aishell/resolve/main/{urllib.parse.quote(rel)}"
        tasks.append((url, ai_dir / Path(rel).name))
    print(f"[AISHELL-1] Downloading {len(tasks)} archive files...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 4)) as ex:
        futs = [ex.submit(download_file, u, p) for u, p in tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            fut.result()
            if idx % 5 == 0 or idx == len(tasks):
                print(f"[AISHELL-1] {idx}/{len(tasks)} files done", flush=True)
    return ai_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download large-scale open-source Chinese speech datasets")
    parser.add_argument("--smoothconv-subsets", default=",".join(SMOOTHCONV_2CH_SUBSETS))
    parser.add_argument("--smoothconv-max-per-subset", type=int, default=0, help="0 = all files")
    parser.add_argument("--ramc-splits", default="dev,test,train", help="Comma-separated: dev,test,train or empty to skip")
    parser.add_argument("--skip-aishell", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if args.smoothconv_subsets.strip():
        subs = [s.strip() for s in args.smoothconv_subsets.split(",") if s.strip()]
        download_smoothconv_all_2ch(subs, args.smoothconv_max_per_subset, args.workers)

    if args.ramc_splits.strip():
        splits = [s.strip() for s in args.ramc_splits.split(",") if s.strip()]
        download_magicdata_ramc(splits)

    if not args.skip_aishell:
        download_aishell(args.workers)

    print("[download_cn_large] All requested datasets downloaded under", LARGE_ROOT, flush=True)


if __name__ == "__main__":
    main()
