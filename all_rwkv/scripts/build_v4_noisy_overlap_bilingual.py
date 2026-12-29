#!/usr/bin/env python3
"""Builds V4 Noisy-Overlap & Multi-Turn Barge-In Bilingual (`ZH` + `EN` + `CS`) Stage 2-B1 & B2 Manifests.

Directly targets the exact failure mode diagnosed in `All-RWKV v1` (`C_UNKNOWN` under multi-speaker
overlapping speech, room noise, and `-20..-38 dBFS` low-gain mics in `HumDial-FDBench` & `Full-Duplex-Bench v1.5`):
  1. Preserves all 57,390 clean balanced V3 B1 utterances (`manifest_b1_train_v3.jsonl`) and all 15,223
     clean balanced V3 B2 dialogues (`manifest_b2_train_v3.jsonl`).
  2. Synthesizes 9,600 realistic noisy + competing-speaker-overlapped (`3..16 dB` foreground-to-interferer SNR,
     `-32..-3 dBFS` wide microphone gain, causal multi-tap room early reflections) 16 kHz WAVs on disk
     in parallel across 16 CPU threads (`~20s` total):
       - `6,400` B1 noisy/overlapped foreground-dictation WAVs (`ZH` + `EN` + `CS`) + `600` held-out noisy val WAVs;
       - `2,600` B2 noisy/overlapped single-turn & **2-turn full-duplex barge-in interruption / topic-shift /
         follow-up / wait / repeat** Mandarin & English dialogues (where Turn 2's audio contains overlapping
         background/prior speech + foreground user interruption, training `S_content V4` to attend strictly
         to the foreground user's interrupting request and ignore background chatter!).
  3. Also emits 4 pre-sharded JSONL files (`b1_train_v4_s{0..3}.jsonl`, `b2_train_v4_s{0..3}.jsonl`) so
     `duplex_extract_content` runs 4-way parallel across all 4 RTX 4090 D GPUs!
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

FAKE_CHECK_RE = re.compile(
    r"查一下|搜一下|搜索一下|帮你查|先看看今天|Let me search|Let me check|I'll search|I will search",
    re.IGNORECASE,
)
BOT_SLOP_RE = re.compile(
    r"\bAI assistant\b|\bartificial intelligence\b|\blanguage model\b|\bchatbot\b|\bvoice assistant\b|"
    r"\bdigital assistant\b|\bvirtual assistant\b|\bFrench-speaking\b|数码好帮手|语音助手|人工智能助手|小助手",
    re.IGNORECASE,
)
TONE_TAG_RE = re.compile(r"^\s*\[(自然|轻松|关切|认真)\]\s*(.*)$", re.DOTALL)


def _is_clean_b2_row(r: Dict[str, Any]) -> bool:
    src = str(r.get("source", ""))
    if "voiceassistant_400k" in src or "va400k" in src:
        return False
    for t in r.get("turns", []):
        tgt = str(t.get("target", ""))
        if not tgt:
            continue
        body = tgt.split("</think>", 1)[1] if "</think>" in tgt else tgt
        if "<tool_call>" not in body and (FAKE_CHECK_RE.search(body) or BOT_SLOP_RE.search(body)):
            return False
    return True


def _to_confirmed_turn0(base_t: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    tgt = str(base_t.get("target", ""))
    if "<tool_call>" in tgt:
        return None
    body = tgt.split("</think>", 1)[1].strip() if "</think>" in tgt else tgt.strip()
    m = TONE_TAG_RE.match(body)
    emo = m.group(1) if m else "自然"
    spoken = m.group(2).strip() if m else body
    if not spoken or FAKE_CHECK_RE.search(spoken) or BOT_SLOP_RE.search(spoken):
        return None
    t0: Dict[str, Any] = {
        "wav": base_t["wav"],
        "prefix": "User: ",
        "mid": f"\n\nAssistant: <think></think>[{emo}]{spoken}\n\n",
        "target": "",
    }
    for k in ("start_s", "end_s", "channel"):
        if k in base_t:
            t0[k] = base_t[k]
    return t0


def _load_mono_16k(path: str, start_s: float = 0.0, end_s: float = -1.0, channel: int = -1) -> Optional[np.ndarray]:
    try:
        info = sf.info(path)
        sr = int(info.samplerate)
        s_frame = max(0, int(round(start_s * sr))) if start_s > 0.0 else 0
        e_frame = min(info.frames, int(round(end_s * sr))) if end_s > start_s else info.frames
        if e_frame <= s_frame + int(0.35 * sr):
            return None
        data, _ = sf.read(path, start=s_frame, stop=e_frame, dtype="float32", always_2d=True)
        if channel >= 0 and channel < data.shape[1]:
            arr = data[:, channel]
        else:
            arr = data.mean(axis=1)
        if sr != 16000:
            from scipy.signal import resample_poly

            g = math.gcd(16000, sr)
            arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
        return arr.astype(np.float32, copy=False)
    except Exception:
        return None


def _mix_noisy_overlap(
    fg: np.ndarray,
    interferers: Sequence[np.ndarray],
    seed: int,
    barge_prefix: Optional[np.ndarray] = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = fg.astype(np.float32).copy()

    # Optional barge-in overlap prefix: 0.25..0.85s of prior/competing speech fading right into foreground turn
    if barge_prefix is not None and len(barge_prefix) > 3200:
        pre_len = min(len(barge_prefix), int(rng.uniform(0.25, 0.85) * 16000))
        ov_len = min(len(x) // 2, int(rng.uniform(0.20, 0.65) * 16000), pre_len)
        pre_seg = barge_prefix[-pre_len:].copy()
        fg_rms = float(np.sqrt(np.mean(x * x) + 1e-10))
        pre_rms = float(np.sqrt(np.mean(pre_seg * pre_seg) + 1e-10))
        pre_seg *= (fg_rms * float(rng.uniform(0.28, 0.58))) / pre_rms
        ramp = np.linspace(1.0, 0.05, ov_len, dtype=np.float32)
        pre_seg[-ov_len:] *= ramp
        combined = np.zeros( (pre_len - ov_len) + len(x), dtype=np.float32 )
        combined[:pre_len] += pre_seg
        combined[pre_len - ov_len :] += x
        x = combined

    n = len(x)
    # 40% causal multi-tap early-reflection room reverb
    if rng.random() < 0.40:
        rev = x.copy()
        for ti in range(int(rng.integers(2, 5))):
            d = int(round(float(rng.uniform(11.0 + 9.0 * ti, 24.0 + 11.0 * ti)) * 16.0))
            if 0 < d < n:
                rev[d:] += float(rng.uniform(0.10, 0.26) / (ti + 1)) * x[: n - d]
        x = rev

    sig_p = float(np.mean(x * x))
    if sig_p > 1e-10:
        if interferers and rng.random() < 0.72:
            bg = interferers[int(rng.integers(0, len(interferers)))]
            if len(bg) >= n:
                off = int(rng.integers(0, len(bg) - n + 1))
                ns = bg[off : off + n].copy()
            else:
                reps = (n + len(bg) - 1) // max(1, len(bg))
                ns = np.tile(bg, reps)[:n].copy()
            # 60% partial window overlap (simulating side-talk / background interruption)
            if rng.random() < 0.60 and n > 16000:
                wlen = int(rng.integers(int(0.30 * n), int(0.88 * n)))
                woff = int(rng.integers(0, n - wlen + 1))
                mask = np.zeros(n, dtype=np.float32)
                mask[woff : woff + wlen] = 1.0
                ns *= mask
            snr_db = float(rng.uniform(3.5, 16.0))
        else:
            white = rng.standard_normal(n).astype(np.float32)
            kernel = np.ones(11, dtype=np.float32) / 11.0
            brown = np.convolve(white, kernel, mode="same").astype(np.float32)
            ns = 0.35 * white + 0.65 * brown
            snr_db = float(rng.uniform(4.0, 18.0))

        act = np.abs(ns) > 1e-5
        ns_p = float(np.mean(ns[act] ** 2)) if int(np.sum(act)) > 160 else float(np.mean(ns * ns))
        if ns_p > 1e-12:
            tgt_p = sig_p / (10.0 ** (snr_db / 10.0))
            x = x + ns * math.sqrt(tgt_p / ns_p)

    peak = float(np.max(np.abs(x)))
    if peak > 1e-7:
        gain_db = float(rng.uniform(-31.0, -2.0))
        x = np.clip(x * ((10.0 ** (gain_db / 20.0)) / peak), -1.0, 32767.0 / 32768.0)
    return x


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hot-dir", type=Path, required=True)
    ap.add_argument("--num-b1-noisy", type=int, default=6400)
    ap.add_argument("--num-b1-val-noisy", type=int, default=600)
    ap.add_argument("--num-b2-noisy-single", type=int, default=1400)
    ap.add_argument("--num-b2-barge-2turn", type=int, default=1400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    hot = args.hot_dir
    out_wav_dir = hot / "wavs_16k/noisy_overlap_v4"
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    b1_train_v3 = [json.loads(l) for l in (hot / "manifest_b1_train_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    b1_val_v3 = [json.loads(l) for l in (hot / "manifest_b1_val_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    b2_train_v3 = [r for r in (json.loads(l) for l in (hot / "manifest_b2_train_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()) if _is_clean_b2_row(r)]
    b2_val_v3 = [r for r in (json.loads(l) for l in (hot / "manifest_b2_val_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()) if _is_clean_b2_row(r)]

    # Preload diverse interferer pool (256 train WAVs + 64 val WAVs, strictly split-disjoint!)
    tr_pool_cands = list(b1_train_v3)
    va_pool_cands = list(b1_val_v3)
    rng.shuffle(tr_pool_cands)
    rng.shuffle(va_pool_cands)

    tr_interferers: List[np.ndarray] = []
    for r in tr_pool_cands[:400]:
        w = _load_mono_16k(r["wav"], r.get("start_s", 0.0), r.get("end_s", -1.0), r.get("channel", -1))
        if w is not None and len(w) >= 16000:
            tr_interferers.append(w)
            if len(tr_interferers) >= 256:
                break

    va_interferers: List[np.ndarray] = []
    for r in va_pool_cands[:140]:
        w = _load_mono_16k(r["wav"], r.get("start_s", 0.0), r.get("end_s", -1.0), r.get("channel", -1))
        if w is not None and len(w) >= 16000:
            va_interferers.append(w)
            if len(va_interferers) >= 64:
                break

    print(f"[v4_builder] Interferer pools loaded: train={len(tr_interferers)}, val={len(va_interferers)}", flush=True)

    # 1. Select balanced ZH / EN / CS B1 items for noisy-overlap augmentation
    by_lg: Dict[str, List[Dict[str, Any]]] = {"zh": [], "en": [], "zh_en": []}
    for r in b1_train_v3:
        by_lg.setdefault(r.get("lang", "zh"), []).append(r)
    for lst in by_lg.values():
        rng.shuffle(lst)

    n_zh = int(args.num_b1_noisy * 0.48)
    n_en = int(args.num_b1_noisy * 0.36)
    n_cs = args.num_b1_noisy - n_zh - n_en
    b1_sel = by_lg["zh"][:n_zh] + by_lg["en"][:n_en] + by_lg.get("zh_en", [])[:n_cs]

    def _synth_b1_item(task_tuple: Tuple[int, Dict[str, Any], bool]) -> Optional[Dict[str, Any]]:
        idx, row, is_val_item = task_tuple
        tag = "val" if is_val_item else "tr"
        dst = out_wav_dir / f"b1_{tag}_{idx:05d}.wav"
        if not dst.is_file():
            fg = _load_mono_16k(row["wav"], row.get("start_s", 0.0), row.get("end_s", -1.0), row.get("channel", -1))
            if fg is None or len(fg) < 8000 or len(fg) > 16000 * 14:
                return None
            pool = va_interferers if is_val_item else tr_interferers
            mixed = _mix_noisy_overlap(fg, pool, seed=args.seed + (900000 if is_val_item else 100000) + idx)
            pcm16 = np.round(mixed * 32768.0).astype(np.int16)
            sf.write(str(dst), pcm16, 16000, subtype="PCM_16", format="WAV")
        nr = dict(row)
        nr["wav"] = str(dst.resolve())
        nr["start_s"] = 0.0
        nr["end_s"] = -1.0
        nr["channel"] = -1
        nr["source"] = str(row.get("source", "b1")) + "_noisy_v4"
        return nr

    b1_val_cands = list(b1_val_v3)
    rng.shuffle(b1_val_cands)
    b1_tasks = [(i, r, False) for i, r in enumerate(b1_sel)] + [
        (i, r, True) for i, r in enumerate(b1_val_cands[: args.num_b1_val_noisy])
    ]

    b1_noisy_tr: List[Dict[str, Any]] = []
    b1_noisy_va: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for (_, _, is_v), res in zip(b1_tasks, ex.map(_synth_b1_item, b1_tasks)):
            if res is not None:
                (b1_noisy_va if is_v else b1_noisy_tr).append(res)

    # 2. Build noisy-overlap single-turn & 2-turn barge-in topic-shift / follow-up dialogues for B2 V4!
    b2_1turn_pool = [
        r for r in b2_train_v3
        if r.get("mode") == 1 and len(r.get("turns", [])) == 1 and r.get("lang") in ("zh", "en", "zh_en")
    ]
    rng.shuffle(b2_1turn_pool)
    zh_1t = [r for r in b2_1turn_pool if r.get("lang") == "zh"]
    en_1t = [r for r in b2_1turn_pool if r.get("lang") == "en"]
    cs_1t = [r for r in b2_1turn_pool if r.get("lang") == "zh_en"]

    single_cands = (
        zh_1t[: int(args.num_b2_noisy_single * 0.50)]
        + en_1t[: int(args.num_b2_noisy_single * 0.35)]
        + cs_1t[: int(args.num_b2_noisy_single * 0.15)]
    )

    def _synth_b2_single(item: Tuple[int, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        idx, row = item
        t0 = row["turns"][0]
        dst = out_wav_dir / f"b2_1t_{idx:05d}.wav"
        if not dst.is_file():
            fg = _load_mono_16k(t0["wav"], t0.get("start_s", 0.0), t0.get("end_s", -1.0), t0.get("channel", -1))
            if fg is None or len(fg) < 8000 or len(fg) > 16000 * 14:
                return None
            pre = tr_interferers[idx % len(tr_interferers)] if (tr_interferers and idx % 2 == 0) else None
            mixed = _mix_noisy_overlap(fg, tr_interferers, seed=args.seed + 300000 + idx, barge_prefix=pre)
            sf.write(str(dst), np.round(mixed * 32768.0).astype(np.int16), 16000, subtype="PCM_16", format="WAV")
        nt = dict(t0, wav=str(dst.resolve()))
        nt.pop("start_s", None)
        nt.pop("end_s", None)
        nt.pop("channel", None)
        return {"mode": 1, "turns": [nt], "lang": row.get("lang", "zh"), "source": "b2_noisy_1t_v4"}

    # Build 2-turn barge-in / topic-shift / follow-up pairs (Turn 1 clean/mild -> Turn 2 overlapped barge-in!)
    barge_pairs: List[Tuple[int, Dict[str, Any], Dict[str, Any], str]] = []
    n_b2_zh = int(args.num_b2_barge_2turn * 0.55)
    n_b2_en = args.num_b2_barge_2turn - n_b2_zh
    for i in range(min(n_b2_zh, max(0, len(zh_1t) // 2))):
        barge_pairs.append((len(barge_pairs), zh_1t[2 * i], zh_1t[2 * i + 1], "zh"))
    for i in range(min(n_b2_en, max(0, len(en_1t) // 2))):
        barge_pairs.append((len(barge_pairs), en_1t[2 * i], en_1t[2 * i + 1], "en"))

    def _synth_b2_barge(item: Tuple[int, Dict[str, Any], Dict[str, Any], str]) -> Optional[Dict[str, Any]]:
        idx, r1, r2, lg = item
        t1 = _to_confirmed_turn0(r1["turns"][0])
        if t1 is None:
            return None
        t2_orig = r2["turns"][0]
        dst = out_wav_dir / f"b2_barge_{idx:05d}.wav"
        if not dst.is_file():
            fg2 = _load_mono_16k(
                t2_orig["wav"], t2_orig.get("start_s", 0.0), t2_orig.get("end_s", -1.0), t2_orig.get("channel", -1)
            )
            if fg2 is None or len(fg2) < 8000 or len(fg2) > 16000 * 13:
                return None
            pre = tr_interferers[(idx * 7) % len(tr_interferers)] if tr_interferers else None
            mixed2 = _mix_noisy_overlap(fg2, tr_interferers, seed=args.seed + 500000 + idx, barge_prefix=pre)
            sf.write(str(dst), np.round(mixed2 * 32768.0).astype(np.int16), 16000, subtype="PCM_16", format="WAV")
        t2 = dict(t2_orig, wav=str(dst.resolve()))
        t2.pop("start_s", None)
        t2.pop("end_s", None)
        t2.pop("channel", None)
        return {"mode": 1, "turns": [t1, t2], "lang": lg, "source": f"barge_shift_{lg}_v4"}

    b2_noisy_new: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_synth_b2_single, list(enumerate(single_cands))):
            if res is not None:
                b2_noisy_new.append(res)
        for res in ex.map(_synth_b2_barge, barge_pairs):
            if res is not None:
                b2_noisy_new.append(res)

    b1_train_v4 = list(b1_train_v3) + b1_noisy_tr
    b1_val_v4 = list(b1_val_v3) + b1_noisy_va
    b2_train_v4 = list(b2_train_v3) + b2_noisy_new + rng.sample(b1_noisy_tr, min(1600, len(b1_noisy_tr)))
    b2_val_v4 = list(b2_val_v3) + b1_noisy_va[:300]

    rng.shuffle(b1_train_v4)
    rng.shuffle(b1_val_v4)
    rng.shuffle(b2_train_v4)
    rng.shuffle(b2_val_v4)

    _write_jsonl(hot / "manifest_b1_train_v4.jsonl", b1_train_v4)
    _write_jsonl(hot / "manifest_b1_val_v4.jsonl", b1_val_v4)
    _write_jsonl(hot / "manifest_b2_train_v4.jsonl", b2_train_v4)
    _write_jsonl(hot / "manifest_b2_val_v4.jsonl", b2_val_v4)

    # Pre-split 4 balanced shards for 4-GPU parallel `duplex_extract_content`
    for s_idx in range(4):
        _write_jsonl(hot / f"manifest_b1_train_v4_s{s_idx}.jsonl", b1_train_v4[s_idx::4])
        _write_jsonl(hot / f"manifest_b2_train_v4_s{s_idx}.jsonl", b2_train_v4[s_idx::4])

    print(
        f"[v4_builder] DONE: b1_train_v4={len(b1_train_v4)} (+{len(b1_noisy_tr)} noisy), "
        f"b1_val_v4={len(b1_val_v4)} (+{len(b1_noisy_va)} noisy), "
        f"b2_train_v4={len(b2_train_v4)} (+{len(b2_noisy_new)} noisy/barge dialogues, "
        f"langs={Counter(r.get('lang') for r in b2_train_v4)}), b2_val_v4={len(b2_val_v4)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
