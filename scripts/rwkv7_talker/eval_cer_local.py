#!/usr/bin/env python3
"""Local objective Chinese CER evaluator using SenseVoice-Small INT8 (sherpa-onnx)."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import wave
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.signal import resample_poly

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None

ROOT = Path(__file__).resolve().parents[2]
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


def _read_wav_fallback(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        ch, sr, nf, sw = wf.getnchannels(), wf.getframerate(), wf.getnframes(), wf.getsampwidth()
        buf = wf.readframes(nf)
        if sw == 2:
            raw = np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            raw = np.frombuffer(buf, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sw == 3:
            b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 3)
            signed = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
            raw = signed.astype(np.float32) / 8388608.0
        elif sw == 1:
            raw = (np.frombuffer(buf, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        if ch > 1:
            raw = raw.reshape(-1, ch).mean(axis=1).astype(np.float32)
    return raw, sr


def load_wav_16k(path: Path) -> np.ndarray:
    if sf is not None:
        try:
            raw, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if raw.ndim > 1:
                raw = raw.mean(axis=1)
            raw = np.asarray(raw, dtype=np.float32)
        except Exception:
            raw, sr = _read_wav_fallback(path)
    else:
        raw, sr = _read_wav_fallback(path)

    if raw.size > 0 and int(sr) != 16000:
        g = math.gcd(16000, int(sr))
        raw = resample_poly(raw, 16000 // g, int(sr) // g).astype(np.float32)
    return raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="Directory containing eval_summary.json and *.wav")
    ap.add_argument(
        "--sensevoice-dir",
        default=str(ROOT / "models/mobile_bundle/sensevoice_int8"),
        help="Directory containing SenseVoice model.int8.onnx (or model.onnx) and tokens.txt",
    )
    args = ap.parse_args()

    import sherpa_onnx

    sv_dir = Path(args.sensevoice_dir)
    model_onnx = sv_dir / "model.int8.onnx"
    if not model_onnx.is_file() and (sv_dir / "model.onnx").is_file():
        model_onnx = sv_dir / "model.onnx"
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model_onnx),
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
        ref = r["text"]
        ref_n = normalize_text(ref)
        rp = text_to_phoneme_ids(ref)[1:-1]
        wav_str = str(r.get("wav", "")).strip()
        wav_p = (eval_dir / Path(wav_str).name) if wav_str else None
        is_empty = (r.get("frames", 1) == 0) or (not wav_str) or (wav_p is None) or (not wav_p.is_file())

        if is_empty:
            hyp = ""
            ed = len(ref_n)
            ped = len(rp)
        else:
            samples = load_wav_16k(wav_p)
            if samples.size == 0:
                hyp = ""
                ed = len(ref_n)
                ped = len(rp)
            else:
                st = rec.create_stream()
                st.accept_waveform(16000, samples)
                rec.decode_stream(st)
                hyp = st.result.text.strip()
                hyp_n = normalize_text(hyp)
                ed = edit_distance(ref_n, hyp_n)
                hp = text_to_phoneme_ids(hyp)[1:-1]
                ped = edit_distance(rp, hp)

        tot_edits += ed
        tot_chars += max(1, len(ref_n))
        cer = ed / max(1, len(ref_n))
        tot_ped += ped
        tot_p += max(1, len(rp))
        per = ped / max(1, len(rp))
        rows.append((r["speaker"], ref, hyp, cer))
        print(f"  [{r['speaker']:10s}] CER={cer*100:5.1f}% PER={per*100:5.1f}% | REF={ref} | HYP={hyp or '<EMPTY>'}")

    overall = tot_edits / max(1, tot_chars) * 100.0
    overall_per = tot_ped / max(1, tot_p) * 100.0
    print(f"\n==> [{eval_dir.name}] OVERALL CER = {overall:.2f}% ({tot_edits}/{tot_chars}) | Pinyin PER = {overall_per:.2f}% ({tot_ped}/{tot_p})")


if __name__ == "__main__":
    main()
