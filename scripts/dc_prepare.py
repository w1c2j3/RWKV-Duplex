#!/usr/bin/env python3
"""Convert DuplexConv (2-track, 48 kHz) into Kyutai-style stereo dirs for duplex_wav_pack --stereo-dir.

Each conversation yields TWO perspectives (swap who is the Agent):
  left channel  = Agent track  (target text = this track's utterances, chars spread over their times)
  right channel = User track   (model input)
Pure filler / very short Agent utterances are dropped from the TARGET (audio kept).

Usage: dc_prepare.py --tar Edu_0001.tar --jsons jsons.tar.gz --out DIR [--val-frac 0.03] [--max-convs N]
"""
import argparse
import io
import json
import re
import struct
import tarfile
import wave
from pathlib import Path

import numpy as np

CJK = re.compile(r"[\u4e00-\u9fff]")
KEEP = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9 ]")
UNIT = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")
FILLER = set("嗯啊哦呃对哎呀诶哈嘿唉哇呢吧嘛哟喔额")


TAG = re.compile(r"<[^>]*>|\[[^\]]*\]|【[^】]*】|（[^）]*）|\([^)]*\)")


def clean(txt: str) -> str:
    # Non-speech event tags such as <咂嘴> <吸气> <迟疑> <笑声> must never become targets.
    txt = TAG.sub(" ", txt or "")
    return re.sub(r"\s+", " ", KEEP.sub(" ", txt)).strip()


def keep_utt(t: str) -> bool:
    cjk = CJK.findall(t)
    if len(cjk) < 3 and len(t) < 6:
        return False
    if cjk and all(c in FILLER for c in cjk) and len(t) == len(cjk):
        return False
    return True


def alignments(utts, dur_s):
    out = []
    for u in utts:
        if u.get("privacyFlag"):
            continue
        t = clean(u.get("txt") or (u.get("labels") or {}).get("txt") or "")
        if not keep_utt(t):
            continue
        st, ed = u["startInMs"] / 1000.0, u["endInMs"] / 1000.0
        if ed <= st or st >= dur_s:
            continue
        units = UNIT.findall(t)
        if not units:
            continue
        step = (ed - st) / len(units)
        for i, w in enumerate(units):
            out.append([w, [round(st + i * step, 3), round(st + (i + 1) * step, 3)], "SPEAKER_MAIN"])
    return out


def write_stereo(path: Path, left: np.ndarray, right: np.ndarray, fs: int):
    inter = np.empty(left.size * 2, dtype=np.int16)
    inter[0::2] = left
    inter[1::2] = right
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(inter.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--jsons", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--max-convs", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "val").mkdir(parents=True, exist_ok=True)

    wanted = {}
    with tarfile.open(args.tar) as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(".wav")]
    names = [Path(m.name).stem for m in members]
    jtf = tarfile.open(args.jsons, "r:gz")
    jmap = {}
    name_set = set(names)
    for m in jtf:
        s = Path(m.name).stem
        if s in name_set:
            jmap[s] = json.loads(jtf.extractfile(m).read().decode("utf-8"))
    print(f"[dc_prepare] {len(members)} wavs, {len(jmap)} jsons matched", flush=True)

    n_val_start = int(len(members) * (1 - args.val_frac))
    counters = {"train": 0, "val": 0}
    kept_chars = total_chars = 0
    with tarfile.open(args.tar) as tf:
        for ci, m in enumerate(members):
            stem = Path(m.name).stem
            if stem not in jmap:
                continue
            if args.max_convs and ci >= args.max_convs:
                break
            info = jmap[stem].get("wavInfo", jmap[stem])
            if info.get("nTrack") != 2:
                continue
            with wave.open(io.BytesIO(tf.extractfile(m).read()), "rb") as w:
                ch, fs, nf = w.getnchannels(), w.getframerate(), w.getnframes()
                if ch != 2 or w.getsampwidth() != 2:
                    continue
                pcm = np.frombuffer(w.readframes(nf), dtype=np.int16)
            t0, t1 = pcm[0::2], pcm[1::2]
            dur = nf / fs
            split = "val" if ci >= n_val_start else "train"
            for agent in (0, 1):
                al = alignments(info["asr"][agent], dur)
                total_chars += sum(len(u["txt"]) if "txt" in u else 0 for u in info["asr"][agent])
                kept_chars += len(al)
                if len(al) < 4:
                    continue
                idx = counters[split]
                counters[split] += 1
                write_stereo(out / split / f"{idx}.wav", t0 if agent == 0 else t1, t1 if agent == 0 else t0, fs)
                (out / split / f"{idx}.json").write_text(
                    json.dumps({"alignments": al}, ensure_ascii=False), encoding="utf-8")
            if (ci + 1) % 10 == 0:
                print(f"[dc_prepare] {ci + 1}/{len(members)} -> {counters}", flush=True)
    print(f"[dc_prepare] DONE {counters} aligned_units={kept_chars}", flush=True)


if __name__ == "__main__":
    main()
