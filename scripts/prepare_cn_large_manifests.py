#!/usr/bin/env python3
"""
Pure-CPU (0% GPU) unified dataset preparer for all downloaded large-scale Chinese corpora:
  1. SmoothConv (all 4 2ch subsets: ~1,470 stereo pairs -> ~2,900 dual-perspective stereo WAV+JSON)
     - Left channel (ch0) = Agent (ready for Furina single-timbre VC unification!)
     - Right channel (ch1) = User (kept 100% original multi-speaker human audio)
     - Also slices clean single-speaker utterances for Stage-1 ASR.
  2. MagicData-RAMC (dev/test/train: ~180h real Mandarin mobile conversational speech)
     - Parses [start,end]\tspk\tdesc\ttext -> slices clean utterances for Stage-1 ASR.
  3. AISHELL-1 (32 Lhotse tar.gz/jsonl.gz archives: ~178h standard Mandarin)
     - Extracts WAVs and cleans inter-character spaces for Stage-1 ASR.

Outputs under models/datasets/cn_large/prepared/:
  - stereo_train/, stereo_val/              (Kyutai-compatible stereo WAV + JSON)
  - stage1_cn_asr_train.tsv, stage1_cn_asr_val.tsv   (merged 350+ hours Chinese ASR)
"""

import argparse
import gzip
import json
import os
import re
import struct
import tarfile
import wave
from pathlib import Path
from typing import List

from download_and_prep_cn_data import clean_cn_text, split_cn_chunks

ROOT = Path(__file__).resolve().parent.parent
LARGE_ROOT = ROOT / "models/datasets/cn_large"
PREP_ROOT = LARGE_ROOT / "prepared"

RAMC_TIME_RE = re.compile(r"\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]")
CN_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")


def clean_zh_spaces(text: str) -> str:
    t = clean_cn_text(text)
    t = CN_SPACE_RE.sub("", t)
    return t.strip()


def prepare_smoothconv_all(val_ratio: float = 0.05) -> tuple[List[str], List[str]]:
    sc_root = LARGE_ROOT / "smoothconv"
    train_stereo = PREP_ROOT / "stereo_train"
    val_stereo = PREP_ROOT / "stereo_val"
    asr_dir = PREP_ROOT / "asr_smoothconv"
    for d in (train_stereo, val_stereo, asr_dir):
        d.mkdir(parents=True, exist_ok=True)

    jsons = sorted(sc_root.glob("*/*.json"))
    n_val = max(10, int(len(jsons) * val_ratio))
    val_indices = set(range(len(jsons) - n_val, len(jsons)))

    asr_train: List[str] = []
    asr_val: List[str] = []
    st_tr_idx = 0
    st_va_idx = 0

    print(f"[SmoothConv] Processing {len(jsons)} stereo conversations...", flush=True)
    for fi, jpath in enumerate(jsons):
        wpath = jpath.with_suffix(".wav")
        if not wpath.exists() or wpath.stat().st_size < 1000:
            continue
        try:
            meta = json.loads(jpath.read_text(encoding="utf-8"))
            with wave.open(str(wpath), "rb") as w:
                nch, sr, sw, nf = w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()
                raw = w.readframes(nf)
        except Exception:
            continue
        if nch != 2 or sw != 2 or nf < sr:
            continue

        samples = struct.unpack(f"<{nf * 2}h", raw)
        ch0 = samples[0::2]
        ch1 = samples[1::2]
        instances = meta.get("instances", [])
        is_val = fi in val_indices

        for agent_ch in (0, 1):
            aligns = []
            for inst in sorted(instances, key=lambda x: float(x.get("start", 0.0))):
                if int(inst.get("channelIndex", -1)) != agent_ch:
                    continue
                txt = clean_zh_spaces(inst.get("text", ""))
                if not txt:
                    continue
                aligns.extend(split_cn_chunks(txt, float(inst.get("start", 0.0)), float(inst.get("end", 0.0))))
            if len(aligns) < 6:
                continue

            if is_val:
                out_dir, out_idx = val_stereo, st_va_idx
                st_va_idx += 1
            else:
                out_dir, out_idx = train_stereo, st_tr_idx
                st_tr_idx += 1

            out_wav = out_dir / f"{out_idx}.wav"
            out_json = out_dir / f"{out_idx}.json"
            if not out_wav.exists():
                if agent_ch == 0:
                    try:
                        os.link(wpath, out_wav)
                    except OSError:
                        out_wav.write_bytes(wpath.read_bytes())
                else:
                    swapped = [0] * (nf * 2)
                    swapped[0::2] = ch1
                    swapped[1::2] = ch0
                    with wave.open(str(out_wav), "wb") as ww:
                        ww.setnchannels(2)
                        ww.setsampwidth(2)
                        ww.setframerate(sr)
                        ww.writeframes(struct.pack(f"<{nf * 2}h", *swapped))
            if not out_json.exists():
                out_json.write_text(json.dumps({"alignments": aligns}, ensure_ascii=False), encoding="utf-8")

        for ui, inst in enumerate(instances):
            ci = int(inst.get("channelIndex", -1))
            if ci not in (0, 1):
                continue
            txt = clean_zh_spaces(inst.get("text", ""))
            if len(txt) < 2:
                continue
            st = max(0.0, float(inst.get("start", 0.0)))
            ed = min(nf / float(sr), float(inst.get("end", 0.0)))
            if ed - st < 0.8 or ed - st > 15.0:
                continue
            mono = ch0[int(st * sr) : int(ed * sr)] if ci == 0 else ch1[int(st * sr) : int(ed * sr)]
            if len(mono) < int(0.8 * sr):
                continue
            sid = f"sc_{fi:04d}_{ui:04d}"
            u_wav = asr_dir / f"{sid}.wav"
            if not u_wav.exists():
                with wave.open(str(u_wav), "wb") as ww:
                    ww.setnchannels(1)
                    ww.setsampwidth(2)
                    ww.setframerate(sr)
                    ww.writeframes(struct.pack(f"<{len(mono)}h", *mono))
            row = f"{sid}\t{u_wav.resolve()}\t{txt}"
            (asr_val if is_val else asr_train).append(row)

        if (fi + 1) % 200 == 0 or fi + 1 == len(jsons):
            print(
                f"[SmoothConv] {fi + 1}/{len(jsons)} convs -> stereo_train={st_tr_idx}, stereo_val={st_va_idx}, "
                f"asr_train={len(asr_train)}, asr_val={len(asr_val)}",
                flush=True,
            )

    return asr_train, asr_val


def prepare_magicdata_ramc() -> tuple[List[str], List[str]]:
    ramc_root = LARGE_ROOT / "magicdata_ramc"
    out_wav_dir = PREP_ROOT / "asr_ramc"
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    asr_train: List[str] = []
    asr_val: List[str] = []

    for split in ("train", "dev", "test"):
        txt_dir = ramc_root / split / "txt"
        wav_dir = ramc_root / split / "wav"
        if not txt_dir.exists():
            continue
        txts = sorted(txt_dir.glob("*.txt"))
        print(f"[MagicData-RAMC:{split}] Processing {len(txts)} dialogs...", flush=True)
        for ti, tp in enumerate(txts):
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
            mono_all = pcm if ch == 1 else pcm[0::ch]

            for li, line in enumerate(tp.read_text(encoding="utf-8", errors="ignore").splitlines()):
                cols = line.strip().split("\t")
                if len(cols) < 4:
                    continue
                m = RAMC_TIME_RE.search(cols[0])
                if not m:
                    continue
                st, ed = float(m.group(1)), float(m.group(2))
                if ed - st < 0.8 or ed - st > 15.0:
                    continue
                txt = clean_zh_spaces(cols[3])
                if len(txt) < 2:
                    continue
                s0, s1 = max(0, int(st * sr)), min(len(mono_all), int(ed * sr))
                seg = mono_all[s0:s1]
                if len(seg) < int(0.8 * sr):
                    continue
                sid = f"ramc_{split}_{ti:04d}_{li:04d}"
                u_wav = out_wav_dir / f"{sid}.wav"
                if not u_wav.exists():
                    with wave.open(str(u_wav), "wb") as ww:
                        ww.setnchannels(1)
                        ww.setsampwidth(2)
                        ww.setframerate(sr)
                        ww.writeframes(struct.pack(f"<{len(seg)}h", *seg))
                row = f"{sid}\t{u_wav.resolve()}\t{txt}"
                (asr_train if split == "train" else asr_val).append(row)

            if (ti + 1) % 100 == 0 or ti + 1 == len(txts):
                print(
                    f"[MagicData-RAMC:{split}] {ti + 1}/{len(txts)} -> train={len(asr_train)}, val={len(asr_val)}",
                    flush=True,
                )
    return asr_train, asr_val


def prepare_aishell() -> tuple[List[str], List[str]]:
    ai_root = LARGE_ROOT / "aishell"
    ext_root = PREP_ROOT / "asr_aishell"
    ext_root.mkdir(parents=True, exist_ok=True)
    asr_train: List[str] = []
    asr_val: List[str] = []

    manifests = sorted(ai_root.glob("aishell_cuts_*.jsonl.gz"))
    print(f"[AISHELL-1] Processing {len(manifests)} Lhotse cut archives...", flush=True)
    for mp in manifests:
        stem = mp.name.replace(".jsonl.gz", "")
        tar_path = ai_root / (stem + ".tar.gz")
        marker = ext_root / f".extracted_{stem}"
        if tar_path.exists() and not marker.exists():
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(ext_root)
            marker.write_text("ok\n")

        is_train = "_train." in stem
        with gzip.open(mp, "rt", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                sups = obj.get("supervisions", [])
                srcs = obj.get("recording", {}).get("sources", [])
                if not sups or not srcs:
                    continue
                txt = clean_zh_spaces(sups[0].get("text", ""))
                if len(txt) < 2:
                    continue
                rel = srcs[0].get("source", "")
                if rel.startswith("data/"):
                    rel = rel[len("data/"):]
                wpath = ext_root / rel
                if not wpath.exists():
                    continue
                sid = f"aishell_{obj.get('id', wpath.stem)}"
                row = f"{sid}\t{wpath.resolve()}\t{txt}"
                (asr_train if is_train else asr_val).append(row)

    print(f"[AISHELL-1] Done -> train={len(asr_train)}, val={len(asr_val)}", flush=True)
    return asr_train, asr_val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-smoothconv", action="store_true")
    parser.add_argument("--skip-ramc", action="store_true")
    parser.add_argument("--skip-aishell", action="store_true")
    args = parser.parse_args()

    PREP_ROOT.mkdir(parents=True, exist_ok=True)
    all_tr: List[str] = []
    all_va: List[str] = []

    if not args.skip_smoothconv:
        tr, va = prepare_smoothconv_all()
        all_tr.extend(tr)
        all_va.extend(va)
    if not args.skip_ramc:
        tr, va = prepare_magicdata_ramc()
        all_tr.extend(tr)
        all_va.extend(va)
    if not args.skip_aishell:
        tr, va = prepare_aishell()
        all_tr.extend(tr)
        all_va.extend(va)

    (PREP_ROOT / "stage1_cn_asr_train.tsv").write_text("\n".join(all_tr) + "\n", encoding="utf-8")
    (PREP_ROOT / "stage1_cn_asr_val.tsv").write_text("\n".join(all_va) + "\n", encoding="utf-8")
    print(
        f"[prepare_cn_large] ALL DONE! stage1_asr_train={len(all_tr)}, stage1_asr_val={len(all_va)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
