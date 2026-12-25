#!/usr/bin/env python3
"""Local objective Chinese CER evaluator using SenseVoice-Small INT8 (sherpa-onnx)."""
from __future__ import annotations

import argparse
import json
import re
import sys
import wave
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[2]
_VENV_SP = ROOT / ".venv/lib/python3.13/site-packages"
if _VENV_SP.is_dir() and str(_VENV_SP) not in sys.path:
    sys.path.append(str(_VENV_SP))

import numpy as np
import sherpa_onnx

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from g2p_zh import normalize_numbers_zh, text_to_phoneme_ids

PUNCT_RE = re.compile(r"[^\u4e00-\u9fff0-9a-zA-Z]+")


def normalize_text(s: str) -> str:
    return PUNCT_RE.sub("", normalize_numbers_zh(s)).lower()


def edit_distance(a, b) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ca = a[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ca == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def load_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch, sr, nf = wf.getnchannels(), wf.getframerate(), wf.getnframes()
        raw = np.frombuffer(wf.readframes(nf), dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            raw = raw[0::ch]
    if sr != 16000:
        n_out = int(round(len(raw) * 16000.0 / sr))
        x_old = np.linspace(0.0, 1.0, len(raw), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        raw = np.interp(x_new, x_old, raw).astype(np.float32)
    return raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="Directory containing eval_summary.json and *.wav")
    args = ap.parse_args()

    sv_dir = ROOT / "models/mobile_bundle/sensevoice_int8"
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(sv_dir / "model.int8.onnx"),
        tokens=str(sv_dir / "tokens.txt"),
        use_itn=False,
        language="zh",
        num_threads=4,
    )

    eval_dir = Path(args.eval_dir)
    summary = json.loads((eval_dir / "eval_summary.json").read_text(encoding="utf-8"))
    tot_edits, tot_chars = 0, 0
    tot_ped, tot_p = 0, 0
    rows: List[Tuple[str, str, str, float]] = []

    for r in summary["results"]:
        wav_p = eval_dir / Path(r["wav"]).name
        if not wav_p.is_file():
            continue
        samples = load_wav_16k(wav_p)
        st = rec.create_stream()
        st.accept_waveform(16000, samples)
        rec.decode_stream(st)
        hyp = st.result.text.strip()
        ref = r["text"]
        ref_n, hyp_n = normalize_text(ref), normalize_text(hyp)
        ed = edit_distance(ref_n, hyp_n)
        tot_edits += ed
        tot_chars += max(1, len(ref_n))
        cer = ed / max(1, len(ref_n))
        rp = text_to_phoneme_ids(ref)[1:-1]
        hp = text_to_phoneme_ids(hyp)[1:-1]
        ped = edit_distance(rp, hp)
        tot_ped += ped
        tot_p += max(1, len(rp))
        per = ped / max(1, len(rp))
        rows.append((r["speaker"], ref, hyp, cer))
        print(f"  [{r['speaker']:10s}] CER={cer*100:5.1f}% PER={per*100:5.1f}% | REF={ref} | HYP={hyp}")

    overall = tot_edits / max(1, tot_chars) * 100.0
    overall_per = tot_ped / max(1, tot_p) * 100.0
    print(f"\n==> [{eval_dir.name}] OVERALL CER = {overall:.2f}% ({tot_edits}/{tot_chars}) | Pinyin PER = {overall_per:.2f}% ({tot_ped}/{tot_p})")


if __name__ == "__main__":
    main()
