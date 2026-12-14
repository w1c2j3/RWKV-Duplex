#!/usr/bin/env python3
"""Gate A: Stage-1 ASR check. Feeds held-out RAMC dev utterances into the Thinker
(greedy, trailing silence) and computes CER against the reference transcript.

Usage: python3 scripts/gate_a_cer.py --thinker-ckpt models/checkpoints/X.pth [--n 30]
"""
import argparse
import re
import struct
import subprocess
import tarfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAR = ROOT / "models/datasets/cn_large/magicdata_ramc/dev.tar.gz"
WORK = ROOT / "models/datasets/gate_a"
TIME_RE = re.compile(r"\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]")
KEEP = re.compile(r"[^\u4e00-\u9fff]")


def clean(t: str) -> str:
    return KEEP.sub("", t)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalize_active_rms(seg, target_dbfs=-18.0):
    """Same active-speech RMS normalization as duplex_wav_pack (threshold 0.003, peak limit 0.92)."""
    vals = [v / 32768.0 for v in seg]
    act = [v for v in vals if abs(v) > 0.003]
    peak = max((abs(v) for v in vals), default=0.0)
    if len(act) > 400 and peak > 1e-4:
        cur = (sum(v * v for v in act) / len(act)) ** 0.5
        target = 10 ** (target_dbfs / 20.0)
        gain = min(max(target / max(cur, 1e-5), 0.2), min(12.0, 0.92 / peak))
        vals = [v * gain for v in vals]
    return tuple(max(-32768, min(32767, int(round(v * 32768.0)))) for v in vals)


def extract(n: int, skip: int):
    WORK.mkdir(parents=True, exist_ok=True)
    txts, wavs = {}, {}
    with tarfile.open(TAR, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            if m.name.endswith(".txt") and "/txt/" in m.name:
                txts[Path(m.name).stem] = tf.extractfile(m).read().decode("utf-8", "ignore")
            elif m.name.endswith(".wav") and "/wav/" in m.name and len(wavs) < 6:
                data = tf.extractfile(m).read()
                p = WORK / Path(m.name).name
                p.write_bytes(data)
                wavs[Path(m.name).stem] = p
            if len(wavs) >= 6 and len(txts) >= 6:
                break
    items = []
    for stem, wp in sorted(wavs.items()):
        with wave.open(str(wp), "rb") as w:
            ch, sr, nf = w.getnchannels(), w.getframerate(), w.getnframes()
            pcm = struct.unpack(f"<{nf * ch}h", w.readframes(nf))
        mono = pcm[0::ch]
        for line in txts.get(stem, "").splitlines():
            cols = line.strip().split("\t")
            if len(cols) < 4:
                continue
            m = TIME_RE.search(cols[0])
            if not m:
                continue
            st, ed = float(m.group(1)), float(m.group(2))
            ref = clean(cols[3])
            if not (1.5 <= ed - st <= 8.0) or len(ref) < 4:
                continue
            seg = mono[int(st * sr): int(ed * sr)]
            seg = normalize_active_rms(seg) + (0,) * int(5.0 * sr)
            out = WORK / f"u{len(items):03d}.wav"
            with wave.open(str(out), "wb") as ww:
                ww.setnchannels(1)
                ww.setsampwidth(2)
                ww.setframerate(sr)
                ww.writeframes(struct.pack(f"<{len(seg)}h", *seg))
            items.append((out, ref))
            if len(items) >= n + skip:
                return items[skip:]
    return items[skip:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thinker-ckpt", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--skip", type=int, default=0)
    args = ap.parse_args()
    items = extract(args.n, args.skip)
    errs = tot = 0
    for wav, ref in items:
        r = subprocess.run(
            [
                str(ROOT / "build/duplex_s2s_cli"),
                "--mimi", str(ROOT / "models/mimi/model.safetensors"),
                "--thinker", str(ROOT / "models/rwkv7-g1m-2.9b-20261130-ctx65536.pth"),
                "--thinker-ckpt", args.thinker_ckpt,
                "--vocab", str(ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"),
                "--in-wav", str(wav), "--out-wav", str(WORK / "_out.wav"),
                "--temperature", "0.0",
            ],
            capture_output=True, text=True,
        )
        m = re.search(r'decoded="(.*)"', r.stdout + r.stderr)
        hyp = clean(m.group(1)) if m else ""
        e = edit_distance(ref, hyp)
        errs += e
        tot += len(ref)
        print(f"REF: {ref}\nHYP: {hyp}\n  CER={e / max(1, len(ref)):.2f}")
    print(f"\n=== Gate A: {len(items)} utts, CER = {errs / max(1, tot):.3f} (target < 0.15) ===")


if __name__ == "__main__":
    main()
