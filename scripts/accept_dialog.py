#!/usr/bin/env python3
"""Acceptance 2 (dialogue): feed the USER channel of held-out DuplexConv conversations to the
Thinker and inspect what the Agent says. Reports reply length and non-filler ratio.

Usage: python3 scripts/accept_dialog.py --thinker-ckpt models/checkpoints/X.pth [--n 6] [--max-sec 40]
"""
import argparse
import json
import re
import struct
import subprocess
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VAL = ROOT / "models/datasets/dc_val"
FILLER = set("嗯啊哦呃对哎呀诶哈嘿唉哇呢吧嘛哟喔额")
CJK = re.compile(r"[\u4e00-\u9fff]")


def user_channel_mono(src: Path, dst: Path, max_sec: float):
    with wave.open(str(src), "rb") as w:
        fs, nf = w.getframerate(), w.getnframes()
        n = min(nf, int(max_sec * fs))
        raw = w.readframes(n)
    vals = struct.unpack(f"<{n * 2}h", raw)
    right = vals[1::2]
    with wave.open(str(dst), "wb") as o:
        o.setnchannels(1)
        o.setsampwidth(2)
        o.setframerate(fs)
        o.writeframes(struct.pack(f"<{len(right)}h", *right))


def ref_text(js: Path, max_sec: float) -> str:
    al = json.loads(js.read_text(encoding="utf-8"))["alignments"]
    return "".join(w[0] for w in al if w[1][0] < max_sec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thinker-ckpt", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-sec", type=float, default=40.0)
    args = ap.parse_args()

    tot_cjk = tot_nonfill = replied = tag_hits = 0
    tmp = ROOT / "models/datasets/dc_val/_user.wav"
    for i in range(args.n):
        wav = VAL / f"{i}.wav"
        if not wav.exists():
            break
        user_channel_mono(wav, tmp, args.max_sec)
        r = subprocess.run(
            [
                str(ROOT / "build/duplex_s2s_cli"),
                "--mimi", str(ROOT / "models/mimi/model.safetensors"),
                "--thinker", str(ROOT / "models/rwkv7-g1m-2.9b-20261130-ctx65536.pth"),
                "--thinker-ckpt", args.thinker_ckpt,
                "--vocab", str(ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"),
                "--in-wav", str(tmp), "--out-wav", str(VAL / "_out.wav"),
                "--temperature", "0.7", "--top-p", "0.9", "--rep-penalty", "1.1", "--seed", "1",
            ],
            capture_output=True, text=True,
        )
        m = re.search(r'decoded="(.*)"', r.stdout + r.stderr)
        hyp = m.group(1) if m else ""
        cjk = CJK.findall(hyp)
        nonf = [c for c in cjk if c not in FILLER]
        tot_cjk += len(cjk)
        tot_nonfill += len(nonf)
        replied += 1 if len(nonf) >= 4 else 0
        tags = [t for t in ("咂嘴", "吸气", "吸鼻", "迟疑", "笑声", "杂音", "清嗓", "叹气") if t in hyp]
        if tags:
            tag_hits += 1
        print(f"--- conv {i}\nREF(agent): {ref_text(VAL / f'{i}.json', args.max_sec)[:100]}\nHYP(agent): {hyp[:100]}"
              + (f"\n!! event tags in output: {tags}" if tags else ""))
    n = max(1, args.n)
    print(f"\n=== Dialogue check: {replied}/{n} conversations had a real reply (>=4 non-filler chars); "
          f"non-filler ratio = {tot_nonfill / max(1, tot_cjk):.2f}, total chars = {tot_cjk}; "
          f"conversations with event-tag leakage = {tag_hits}/{n} ===")


if __name__ == "__main__":
    main()
