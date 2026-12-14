#!/usr/bin/env python3
"""
Download & prepare open-source Chinese speech datasets for RWKV-SpeechChat:
  1. qualialabsAI/SmoothConv (none_edu_20h_2ch) -> native 2-channel Chinese full-duplex dialogue
     - Converted to Kyutai-compatible stereo WAV+JSON (both A/B perspectives -> 2x data)
     - Also slices clean single-speaker utterances for Stage-1 Chinese ASR alignment
  2. EaseZh/magicdata_ramc (dev.tar.gz) -> ~10h real Mandarin mobile conversational ASR

Outputs under models/datasets/cn_full/ (gitignored).
"""

import argparse
import concurrent.futures
import json
import os
import re
import struct
import tarfile
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "models/datasets/cn_full"

TAG_RE = re.compile(r"<[^>]+>|\[[^\]]+\]")
WS_RE = re.compile(r"\s+")


def clean_cn_text(text: str) -> str:
    t = TAG_RE.sub("", text or "")
    t = t.replace("\u3000", " ").strip()
    t = WS_RE.sub(" ", t).strip()
    return t


def download_file(url: str, dst: Path, retries: int = 3) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return True
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dst)
            return True
        except Exception as exc:
            if attempt + 1 == retries:
                print(f"[warn] Failed {url}: {exc}", flush=True)
                if tmp.exists():
                    tmp.unlink()
                return False
    return False


def download_smoothconv(subset: str, max_conv: int, workers: int) -> Path:
    raw_dir = OUT_ROOT / "raw_smoothconv" / subset
    raw_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://huggingface.co/api/datasets/qualialabsAI/SmoothConv/tree/main/{subset}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode())

    stems = sorted({
        Path(it["path"]).stem
        for it in items
        if it.get("type") == "file" and it["path"].endswith(".wav")
    })
    stems = stems[:max_conv]
    print(f"[SmoothConv] Downloading {len(stems)} stereo pairs from {subset}...", flush=True)

    tasks: List[Tuple[str, Path]] = []
    for st in stems:
        for ext in (".json", ".wav"):
            rel = f"{subset}/{st}{ext}"
            url = f"https://huggingface.co/datasets/qualialabsAI/SmoothConv/resolve/main/{urllib.parse.quote(rel)}"
            tasks.append((url, raw_dir / f"{st}{ext}"))

    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_file, u, p) for u, p in tasks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            if fut.result():
                ok += 1
            if idx % 20 == 0 or idx == len(tasks):
                print(f"[SmoothConv] Progress: {idx}/{len(tasks)} files ({ok} ok)", flush=True)
    return raw_dir


def split_cn_chunks(text: str, start: float, end: float) -> List[List]:
    """Distribute Chinese characters / ASCII words evenly across [start, end]."""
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

    dur = max(0.08, end - start)
    step = dur / len(units)
    out = []
    for i, u in enumerate(units):
        t0 = start + i * step
        t1 = start + (i + 1) * step
        out.append([u, [round(t0, 3), round(t1, 3)], "SPEAKER_MAIN"])
    return out


def prepare_smoothconv_stereo_and_asr(raw_dir: Path, val_ratio: float = 0.08) -> None:
    train_stereo = OUT_ROOT / "stereo_train"
    val_stereo = OUT_ROOT / "stereo_val"
    asr_wav_dir = OUT_ROOT / "asr_slices"
    for d in (train_stereo, val_stereo, asr_wav_dir):
        d.mkdir(parents=True, exist_ok=True)

    jsons = sorted(raw_dir.glob("*.json"))
    n_val = max(2, int(len(jsons) * val_ratio))
    val_set = set(range(len(jsons) - n_val, len(jsons)))

    asr_train_rows: List[str] = []
    asr_val_rows: List[str] = []
    stereo_train_idx = 0
    stereo_val_idx = 0

    for fi, jpath in enumerate(jsons):
        wpath = jpath.with_suffix(".wav")
        if not wpath.exists() or wpath.stat().st_size < 1000:
            continue
        try:
            meta = json.loads(jpath.read_text(encoding="utf-8"))
            with wave.open(str(wpath), "rb") as w:
                nch = w.getnchannels()
                sr = w.getframerate()
                sw = w.getsampwidth()
                nframes = w.getnframes()
                raw = w.readframes(nframes)
        except Exception as exc:
            print(f"[warn] Skip {wpath.name}: {exc}", flush=True)
            continue

        if nch != 2 or sw != 2 or nframes < sr:
            continue

        samples = struct.unpack(f"<{nframes * 2}h", raw)
        ch0 = samples[0::2]
        ch1 = samples[1::2]
        instances = meta.get("instances", [])
        is_val = fi in val_set

        # 1) Build stereo full-duplex pairs (both perspectives: ch0=Agent/ch1=User & ch1=Agent/ch0=User)
        for agent_ch_idx in (0, 1):
            aligns = []
            for inst in sorted(instances, key=lambda x: float(x.get("start", 0.0))):
                if int(inst.get("channelIndex", -1)) != agent_ch_idx:
                    continue
                txt = clean_cn_text(inst.get("text", ""))
                if not txt:
                    continue
                st = float(inst.get("start", 0.0))
                ed = float(inst.get("end", 0.0))
                aligns.extend(split_cn_chunks(txt, st, ed))

            if len(aligns) < 6:
                continue

            if is_val:
                out_dir = val_stereo
                out_idx = stereo_val_idx
                stereo_val_idx += 1
            else:
                out_dir = train_stereo
                out_idx = stereo_train_idx
                stereo_train_idx += 1

            out_wav = out_dir / f"{out_idx}.wav"
            out_json = out_dir / f"{out_idx}.json"
            if not out_wav.exists():
                if agent_ch_idx == 0:
                    # Already ch0=Left(Agent), ch1=Right(User)
                    out_wav.write_bytes(wpath.read_bytes())
                else:
                    # Swap channels so ch1 becomes Left(Agent) and ch0 becomes Right(User)
                    swapped = [0] * (nframes * 2)
                    swapped[0::2] = ch1
                    swapped[1::2] = ch0
                    with wave.open(str(out_wav), "wb") as ww:
                        ww.setnchannels(2)
                        ww.setsampwidth(2)
                        ww.setframerate(sr)
                        ww.writeframes(struct.pack(f"<{nframes * 2}h", *swapped))
            out_json.write_text(
                json.dumps({"alignments": aligns}, ensure_ascii=False),
                encoding="utf-8",
            )

        # 2) Extract clean single-speaker Chinese utterances (1.0s - 12.0s) for Stage-1 ASR
        for ui, inst in enumerate(instances):
            ch_idx = int(inst.get("channelIndex", -1))
            if ch_idx not in (0, 1):
                continue
            txt = clean_cn_text(inst.get("text", ""))
            if len(txt) < 2:
                continue
            st = max(0.0, float(inst.get("start", 0.0)))
            ed = min(nframes / float(sr), float(inst.get("end", 0.0)))
            dur = ed - st
            if dur < 0.8 or dur > 12.0:
                continue
            s0 = int(st * sr)
            s1 = int(ed * sr)
            mono = ch0[s0:s1] if ch_idx == 0 else ch1[s0:s1]
            if len(mono) < int(0.8 * sr):
                continue
            sid = f"sc_{fi:04d}_{ui:04d}"
            u_wav = asr_wav_dir / f"{sid}.wav"
            if not u_wav.exists():
                with wave.open(str(u_wav), "wb") as ww:
                    ww.setnchannels(1)
                    ww.setsampwidth(2)
                    ww.setframerate(sr)
                    ww.writeframes(struct.pack(f"<{len(mono)}h", *mono))
            row = f"{sid}\t{u_wav.resolve()}\t{txt}"
            if is_val:
                asr_val_rows.append(row)
            else:
                asr_train_rows.append(row)

    (OUT_ROOT / "asr_train.tsv").write_text("\n".join(asr_train_rows) + "\n", encoding="utf-8")
    (OUT_ROOT / "asr_val.tsv").write_text("\n".join(asr_val_rows) + "\n", encoding="utf-8")
    print(
        f"[Prepare] Done! stereo_train={stereo_train_idx}, stereo_val={stereo_val_idx}, "
        f"asr_train={len(asr_train_rows)}, asr_val={len(asr_val_rows)}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="none_edu_20h_2ch")
    parser.add_argument("--max-conv", type=int, default=60)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    raw_dir = download_smoothconv(args.subset, args.max_conv, args.workers)
    prepare_smoothconv_stereo_and_asr(raw_dir)


if __name__ == "__main__":
    main()
