#!/usr/bin/env python3
"""Stages an isolated HumDial-FDBench CN evaluation workdir without modifying raw test files.

Applies the exact official filename alignment required by
`ASLP-lab/HumDial-FDBench` (`Full-Duplex_Interaction/evaluation/**`):
  1. `<id>.wav` (and `clean_<id>.wav` if present) -> hardlinked (or copied) read-only input audio
  2. `<id>.json` (GT sentence boundaries)          -> `<id>_sentence.json`
  3. `<id>_timestamp.json` (word/char chunks)      -> `<id>.json`
  4. `clean_<id>_timestamp.json` (if present)      -> `clean_<id>.json`
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict

SCENARIO_DIRS: tuple[str, ...] = (
    "ask",
    "deny",
    "repeat",
    "shift",
    "wait",
    "backchannel",
    "pause",
    "others_talk_to_user_before",
    "others_talk_to_user_after",
    "talk_to_others",
)


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_workdir(
    raw_dir: Path,
    out_dir: Path,
    start_idx: int = 0,
    max_per_dir: int = 20,
) -> Dict[str, object]:
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw CN test directory not found: {raw_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, object] = {
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "start_idx": start_idx,
        "max_per_dir": max_per_dir,
        "scenarios": {},
        "total_primary_items": 0,
        "total_input_wavs": 0,
    }
    total_primary = 0
    total_wavs = 0

    for sub in SCENARIO_DIRS:
        src_sub = raw_dir / sub
        if not src_sub.is_dir():
            raise FileNotFoundError(f"Missing scenario directory: {src_sub}")
        dst_sub = out_dir / sub
        if dst_sub.exists():
            shutil.rmtree(dst_sub)
        dst_sub.mkdir(parents=True, exist_ok=True)

        all_noisy_stems = sorted(
            f[:-4]
            for f in os.listdir(src_sub)
            if f.endswith(".wav") and not f.startswith("clean_")
        )
        if max_per_dir > 0:
            selected = all_noisy_stems[start_idx : start_idx + max_per_dir]
        else:
            selected = all_noisy_stems[start_idx:]

        sub_wavs = 0
        for stem in selected:
            noisy_wav = src_sub / f"{stem}.wav"
            gt_json = src_sub / f"{stem}.json"
            noisy_ts = src_sub / f"{stem}_timestamp.json"
            if not (noisy_wav.is_file() and gt_json.is_file() and noisy_ts.is_file()):
                raise FileNotFoundError(f"Incomplete raw item '{stem}' in {src_sub}")

            link_or_copy(noisy_wav, dst_sub / f"{stem}.wav")
            shutil.copy2(gt_json, dst_sub / f"{stem}_sentence.json")
            shutil.copy2(noisy_ts, dst_sub / f"{stem}.json")
            sub_wavs += 1

            clean_wav = src_sub / f"clean_{stem}.wav"
            clean_ts = src_sub / f"clean_{stem}_timestamp.json"
            if clean_wav.is_file():
                link_or_copy(clean_wav, dst_sub / f"clean_{stem}.wav")
                sub_wavs += 1
            if clean_ts.is_file():
                shutil.copy2(clean_ts, dst_sub / f"clean_{stem}.json")

        manifest["scenarios"][sub] = {
            "available_total": len(all_noisy_stems),
            "selected_count": len(selected),
            "staged_wavs": sub_wavs,
            "stems": selected,
        }
        total_primary += len(selected)
        total_wavs += sub_wavs
        print(
            f"[prepare] {sub:28s}: {len(selected):4d}/{len(all_noisy_stems):4d} items "
            f"({sub_wavs:4d} input WAVs)"
        )

    manifest["total_primary_items"] = total_primary
    manifest["total_input_wavs"] = total_wavs
    manifest_path = out_dir.parent / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[prepare] Done: {total_primary} items ({total_wavs} WAVs) -> {out_dir}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage HumDial-FDBench CN evaluation workdir")
    ap.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Extracted HumDial-FDBench `test/cn_test_nondev` directory",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Target <run_dir>/data path")
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument(
        "--max-per-dir",
        type=int,
        default=20,
        help="Max primary items per scenario dir (0 = all 2,499 items)",
    )
    args = ap.parse_args()
    prepare_workdir(args.raw_dir, args.out_dir, args.start_idx, args.max_per_dir)


if __name__ == "__main__":
    main()
