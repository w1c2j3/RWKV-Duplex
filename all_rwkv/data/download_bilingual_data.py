#!/usr/bin/env python3
"""High-speed resumable bilingual (ZH + EN + Code-Switching) dataset & model downloader.

Writes directly to `$ALL_RWKV_DATA_ROOT` (default `./data/rwkv_speech_all_rwkv`)
without `chmod`/`chown`/`utime` calls so network/shared mounts work cleanly.

Downloads:
  1. Base & Teacher Models (`models/`):
     - `BlinkDL/rwkv7-g1`: `rwkv7-g1d-0.1b-20260129-ctx8192.pth`, `rwkv7-g1d-0.4b-20260210-ctx8192.pth`
     - `RWKV-Agent-Lab/RWKV-Duplex-OpenSource`: `sensevoice_enc_12p5hz/*`, `puff_1p5b/*`, `Qwen3-TTS-12Hz-0.6B-Anime8/best/*`
     - `FunAudioLLM/SenseVoiceSmall`: `model.pt`, `config.yaml`, `am.mvn`, `chn_jpn_yue_eng_ko_spectok.bpe.model`
     - `Qwen/Qwen3-TTS-12Hz-0.6B-Base`: full 12Hz bilingual zero-shot voice-cloning teacher
  2. Bilingual Speech & Full-Duplex Datasets (`datasets_raw/`):
     - `CAiRE/ASCEND` (100% = all 5 shards: spontaneous Mandarin-English code-switching)
     - `PolyAI/minds14` (`en-US`, `en-GB`, `en-AU`, `zh-CN` real spoken assistant queries)
     - `parler-tts/libritts_r_filtered` (all 18 shards of `train.clean.100` + `dev.clean` + `test.clean`: 105h 24kHz studio English with punctuation & casing)
     - `gpt-omni/VoiceAssistant-400K` (24 shards = ~32,000 real spoken English Q&A turns with audio + conversational assistant replies)
     - `AISHELL/AISHELL-1` (transcript + 60 speaker tarballs = ~30h clean 16kHz studio Mandarin)
     - `qualialabsAI/SmoothConv` (curated 2-channel stereo full-duplex Mandarin WAV+JSON pairs from `edu_10_2ch`, `edu_10h_2ch`, `none_edu_20h_2ch`)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import requests

HF_MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
NAS_ROOT = Path(os.environ.get("ALL_RWKV_DATA_ROOT", "./data/rwkv_speech_all_rwkv"))


def list_repo_files(kind: str, repo_id: str) -> List[str]:
    url = f"{HF_MIRROR}/api/{kind}s/{repo_id}"
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            return [s["rfilename"] for s in r.json().get("siblings", [])]
        except Exception as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed listing {kind} {repo_id}: {exc}") from exc
            time.sleep(2 * (attempt + 1))
    return []


def download_one(url: str, dest: Path, label: str = "") -> Tuple[str, int, str]:
    """Resumable streaming HTTP downloader safe for CIFS/SMB (no chmod/utime/rename-across-locks)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    done_marker = dest.parent / f"{dest.name}.done"
    if done_marker.exists() and dest.exists() and dest.stat().st_size > 0:
        return (label or dest.name, dest.stat().st_size, "cached")

    headers = {"User-Agent": "RWKV-AllRWKV-Bilingual/1.0"}
    for attempt in range(6):
        try:
            existing = dest.stat().st_size if dest.exists() else 0
            req_headers = dict(headers)
            if existing > 0:
                req_headers["Range"] = f"bytes={existing}-"

            with requests.get(url, headers=req_headers, stream=True, timeout=(15, 60), allow_redirects=True) as r:
                if r.status_code == 416:
                    # Already complete
                    done_marker.write_text(str(existing), encoding="utf-8")
                    return (label or dest.name, existing, "resumed_complete")
                if r.status_code == 206 and existing > 0:
                    mode = "ab"
                    written = existing
                elif r.status_code == 200:
                    mode = "wb"
                    written = 0
                else:
                    r.raise_for_status()
                    mode = "wb"
                    written = 0

                expected_rem = int(r.headers.get("Content-Length") or 0)
                with open(dest, mode) as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)

                if expected_rem > 0 and mode == "wb" and written < expected_rem:
                    raise IOError(f"Short read {written} < {expected_rem}")

                done_marker.write_text(str(written), encoding="utf-8")
                return (label or dest.name, written, "downloaded")
        except Exception as exc:
            if attempt == 5:
                return (label or dest.name, 0, f"ERROR: {exc}")
            time.sleep(min(15, 2 * (attempt + 1)))
    return (label or dest.name, 0, "ERROR: retries_exhausted")


def hf_resolve_url(kind: str, repo_id: str, rfilename: str) -> str:
    prefix = "datasets/" if kind == "dataset" else ""
    return f"{HF_MIRROR}/{prefix}{repo_id}/resolve/main/{rfilename}"


def build_job_list(tier: str = "balanced") -> List[Tuple[str, Path, str]]:
    jobs: List[Tuple[str, Path, str]] = []
    models_dir = NAS_ROOT / "models"
    data_dir = NAS_ROOT / "datasets_raw"

    # 1. RWKV-7 0.1B (Ear backbone) & 0.4B (Talker V4 backbone)
    for fn in ["rwkv7-g1d-0.1b-20260129-ctx8192.pth", "rwkv7-g1d-0.4b-20260210-ctx8192.pth"]:
        jobs.append((hf_resolve_url("model", "BlinkDL/rwkv7-g1", fn), models_dir / fn, f"rwkv7/{fn}"))

    # 2. RWKV-Duplex-OpenSource (SenseVoice safetensors + Puff 1.5B + Anime8 12Hz TTS)
    for fn in list_repo_files("model", "RWKV-Agent-Lab/RWKV-Duplex-OpenSource"):
        if fn.startswith(".git"):
            continue
        jobs.append((
            hf_resolve_url("model", "RWKV-Agent-Lab/RWKV-Duplex-OpenSource", fn),
            models_dir / "duplex_opensource" / fn,
            f"duplex/{fn}",
        ))

    # 3. FunAudioLLM/SenseVoiceSmall (multilingual <|auto|>/<|en|>/<|zh|> teacher weights & BPE)
    for fn in ["model.pt", "config.yaml", "configuration.json", "am.mvn", "chn_jpn_yue_eng_ko_spectok.bpe.model"]:
        jobs.append((
            hf_resolve_url("model", "FunAudioLLM/SenseVoiceSmall", fn),
            models_dir / "SenseVoiceSmall" / fn,
            f"sv_small/{fn}",
        ))

    # 4. Qwen/Qwen3-TTS-12Hz-0.6B-Base (cross-lingual English/Bilingual 8-voice zero-shot teacher)
    for fn in list_repo_files("model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base"):
        if fn.startswith(".git"):
            continue
        jobs.append((
            hf_resolve_url("model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base", fn),
            models_dir / "Qwen3-TTS-12Hz-0.6B-Base" / fn,
            f"qwen3_tts_base/{fn}",
        ))

    # 5. CAiRE/ASCEND (100% real Mandarin-English Code-Switching speech)
    for fn in list_repo_files("dataset", "CAiRE/ASCEND"):
        if fn.endswith(".parquet"):
            jobs.append((
                hf_resolve_url("dataset", "CAiRE/ASCEND", fn),
                data_dir / "ascend" / fn,
                f"ascend/{fn}",
            ))

    # 6. PolyAI/minds14 (en-US, en-GB, en-AU, zh-CN spoken voice-assistant queries)
    for split in ["en-US", "en-GB", "en-AU", "zh-CN"]:
        fn = f"{split}/train-00000-of-00001.parquet"
        jobs.append((
            hf_resolve_url("dataset", "PolyAI/minds14", fn),
            data_dir / "minds14" / fn,
            f"minds14/{fn}",
        ))

    # 7. parler-tts/libritts_r_filtered (24kHz studio-restored multi-speaker English w/ casing & punct)
    ltts_files = list_repo_files("dataset", "parler-tts/libritts_r_filtered")
    n_ltts_train = 18 if tier != "fast" else 8
    train_100 = sorted([f for f in ltts_files if f.startswith("clean/train.clean.100-") and f.endswith(".parquet")])[:n_ltts_train]
    dev_test = sorted([f for f in ltts_files if (f.startswith("clean/dev.clean-00000") or f.startswith("clean/test.clean-00000")) and f.endswith(".parquet")])
    for fn in train_100 + dev_test:
        jobs.append((
            hf_resolve_url("dataset", "parler-tts/libritts_r_filtered", fn),
            data_dir / "libritts_r" / fn,
            f"libritts_r/{fn}",
        ))

    # 8. gpt-omni/VoiceAssistant-400K (real spoken English user voice queries + spoken assistant answers)
    n_va = 24 if tier != "fast" else 10
    for idx in range(n_va):
        fn = f"data/train-{idx:05d}-of-00325.parquet"
        jobs.append((
            hf_resolve_url("dataset", "gpt-omni/VoiceAssistant-400K", fn),
            data_dir / "voiceassistant_400k" / fn,
            f"va400k/{fn}",
        ))

    # 9. AISHELL/AISHELL-1 (clean 16kHz studio Mandarin speaker tarballs + transcript)
    aishell_files = list_repo_files("dataset", "AISHELL/AISHELL-1")
    aishell_txt = [f for f in aishell_files if f.endswith(".txt")]
    n_aishell_spk = 75 if tier != "fast" else 35
    aishell_tars = sorted([f for f in aishell_files if f.endswith(".tar.gz")])[:n_aishell_spk]
    for fn in aishell_txt + aishell_tars:
        jobs.append((
            hf_resolve_url("dataset", "AISHELL/AISHELL-1", fn),
            data_dir / "aishell1" / fn,
            f"aishell1/{fn}",
        ))

    # 10. qualialabsAI/SmoothConv (2-channel stereo full-duplex Chinese conversations: WAV + JSON pairs)
    sc_files = list_repo_files("dataset", "qualialabsAI/SmoothConv")
    sc_set = set(sc_files)
    max_sc_pairs = 240 if tier != "fast" else 100
    sc_pairs: List[str] = []
    for sub in ["edu_10_2ch", "edu_10h_2ch", "none_edu_20h_2ch"]:
        sub_jsons = sorted([f for f in sc_files if f.startswith(sub + "/") and f.endswith(".json")])
        for jf in sub_jsons:
            wf = jf[:-5] + ".wav"
            if wf in sc_set:
                sc_pairs.append(jf)
                sc_pairs.append(wf)
                if len(sc_pairs) >= max_sc_pairs * 2:
                    break
        if len(sc_pairs) >= max_sc_pairs * 2:
            break
    for fn in sc_pairs:
        jobs.append((
            hf_resolve_url("dataset", "qualialabsAI/SmoothConv", fn),
            data_dir / "smoothconv_2ch" / fn,
            f"smoothconv/{fn}",
        ))

    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tier", choices=["fast", "balanced"], default="balanced")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[downloader] Building job manifest (tier={args.tier}) -> {NAS_ROOT}", flush=True)
    jobs = build_job_list(args.tier)
    print(f"[downloader] Total files queued: {len(jobs)} (workers={args.workers})", flush=True)

    status_path = NAS_ROOT / "download_status.json"
    done_cnt = 0
    err_cnt = 0
    total_bytes = 0
    errors: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {ex.submit(download_one, u, d, lbl): (u, d, lbl) for (u, d, lbl) in jobs}
        for fut in as_completed(fut_map):
            lbl, nbytes, st = fut.result()
            done_cnt += 1
            total_bytes += nbytes
            if st.startswith("ERROR"):
                err_cnt += 1
                errors.append({"label": lbl, "status": st})
                print(f"  [ERR {done_cnt}/{len(jobs)}] {lbl}: {st}", flush=True)
            elif done_cnt % 15 == 0 or done_cnt == len(jobs) or "rwkv7/" in lbl or "duplex/" in lbl or "sv_small/" in lbl:
                gb = total_bytes / (1024 ** 3)
                el = max(1e-3, time.time() - t0)
                mbps = (total_bytes / (1024 ** 2)) / el
                print(f"  [{done_cnt}/{len(jobs)}] {lbl} ({st}) | cum={gb:.2f} GiB @ {mbps:.1f} MiB/s", flush=True)

            if done_cnt % 10 == 0 or done_cnt == len(jobs):
                summary = {
                    "done": done_cnt,
                    "total": len(jobs),
                    "errors_count": err_cnt,
                    "total_gib": round(total_bytes / (1024 ** 3), 3),
                    "elapsed_s": round(time.time() - t0, 1),
                    "errors": errors[-20:],
                }
                status_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    el = time.time() - t0
    print(
        f"[downloader] FINISHED {done_cnt}/{len(jobs)} files "
        f"({total_bytes / (1024**3):.2f} GiB, errors={err_cnt}) in {el:.1f}s",
        flush=True,
    )
    return 0 if err_cnt == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
