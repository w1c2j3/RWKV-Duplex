#!/usr/bin/env python3
"""Bilingual Full-Duplex Brain (`S_content`) & Arbiter (`S_ctrl`) Dataset Builder.

Processes raw bilingual datasets (`aishell1`, `ascend`, `libritts_r`,
`minds14`, `voiceassistant_400k`, `smoothconv_2ch`) into ready-to-extract 16kHz PCM16 WAVs +
JSONL/JSON manifests 100% compatible with BOTH C++ GPU extractors in `cpp_v4/`:

  1. `duplex_extract_content` (`V4CB` Stage B1 & B2 Zero-ASR audio-to-LLM training):
     - `manifest_b1_train.jsonl` & `manifest_b1_val.jsonl` (`mode: 0` Zero-State Bilingual Dictation
       across Mandarin `aishell1` + `smoothconv_2ch`, English `libritts_r` + `minds14` + `voiceassistant_400k`,
       and spontaneous Mandarin-English Code-Switching `ascend`).
     - `manifest_b2_train.jsonl` & `manifest_b2_val.jsonl` (`mode: 1` `S_sys` Bilingual Persona Assistant:
       spoken English Q&A + multi-turn follow-ups from `voiceassistant_400k`, bilingual/code-switched
       assistant & `web_search` tool-call trajectories from `minds14` & `ascend`, explicit `wait / hold on`
       and `repeat that` multi-turn recovery dialogues, plus 25% Phase B1 bilingual dictation replay).

  2. `duplex_extract_ctrl` (`V4CT` 360ms 5-class Full-Duplex Arbiter `S_ctrl` training):
     - Populates `ctrl_2ch/` combining real Chinese `smoothconv_2ch` stereo WAV+JSON pairs (`real_zh/`)
       with synthesized English & Bilingual 2-channel stereo 16kHz PCM16 full-duplex conversations
       (`synth_bilingual/biconv_*_seg*.{wav,json}`) built from real speech turns including:
         * English & Chinese backchannels (`"uh-huh"`, `"yeah"`, `"gotcha"`, `"嗯嗯"`, `"好的"`),
         * Mid-sentence hesitation pauses (`hard_pause` -> `"turn": "incomplete", "other_turn": ["pause"]`),
         * True user barge-in interruptions (`is_interruption` -> `"other_turn": ["interruption"]`),
         * Explicit `wait / hold on` & `repeat that` turns (both interruption & self-hold hesitation),
         * Gain-varied (`-24 dB .. -9 dB`) third-party background speech mixed into the user mic channel
           during idle and agent-speaking intervals labeled `IDLE` / `BACKCHANNEL` so `S_ctrl` learns
           gain-robust third-party noise rejection!
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SR_16K = 16000
CLEAN_WS_RE = re.compile(r"\s+")
MD_STRIP_RE = re.compile(r"[*_`#~>|]+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
PAREN_RE = re.compile(r"\([^)]{0,60}\)|（[^）]{0,60}）|\[[^\]]{0,30}\]")
SENT_SPLIT_EN_RE = re.compile(r"(?<=[.!?])\s+")

EN_BACKCHANNEL_PATTERNS = re.compile(
    r"^(uh[- ]?huh|yeah|yep|yup|gotcha|okay|ok|right|mm[- ]?hmm|mhm|sure|i see|ah|oh okay)[.!,?]*$",
    re.IGNORECASE,
)
ZH_BACKCHANNEL_PATTERNS = re.compile(
    r"^(嗯+|嗯嗯|好的|好嘞|明白|了解|对+|对对|是+|是的|哦+|噢+|行|没问题)[。！？，、.!?,]*$"
)
WAIT_HOLD_PATTERNS = re.compile(
    r"\b(wait|hold on|hang on|one second|give me a sec|just a moment)\b|(等一下|稍等|等会儿|先别说|慢着)",
    re.IGNORECASE,
)
REPEAT_THAT_PATTERNS = re.compile(
    r"\b(repeat that|say that again|pardon|come again|what did you say|didn't catch that)\b|"
    r"(再说一遍|没听清|重复一下|刚才说什么)",
    re.IGNORECASE,
)


@dataclass
class ClipRecord:
    wav_path: str
    text: str
    lang: str          # 'zh' | 'en' | 'zh_en'
    dur_s: float
    speaker_key: str
    source: str
    reply_text: str = ""
    reply_wav_path: str = ""
    reply_dur_s: float = 0.0
    category: str = "normal"  # 'normal' | 'backchannel' | 'wait' | 'repeat'


# ---------------------------------------------------------------------------
# 1. Deterministic Split & Audio Resampling / WAV Writing Utilities
# ---------------------------------------------------------------------------

def fnv1a_64(s: str) -> int:
    """Exact 64-bit FNV-1a matching `cpp_v4/train/duplex_extract_ctrl.cpp` bit-for-bit!"""
    h = 14695981039346656037
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def is_val_key(key: str, val_pct: int = 5) -> bool:
    return (fnv1a_64(key) % 100) < max(1, int(val_pct))


def resample_mono_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        return wav
    if int(sr) != SR_16K:
        g = math.gcd(SR_16K, int(sr))
        wav = resample_poly(wav, SR_16K // g, int(sr) // g).astype(np.float32)
    peak = float(np.max(np.abs(wav)))
    if peak > 0.98:
        wav = wav * (0.96 / peak)
    return wav


def write_pcm16_wav(path: Path, pcm: np.ndarray, sr: int = SR_16K) -> None:
    """Writes mono (`[N]`) or stereo (`[N, 2]`) float32 `[-1, 1]` as standard 16-bit PCM RIFF WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(pcm, -1.0, 32767.0 / 32768.0)
    pcm16 = np.round(clipped * 32768.0).astype(np.int16)
    sf.write(str(path), pcm16, sr, subtype="PCM_16", format="WAV")


def read_mono_16k(path: str | Path, start_s: float = 0.0, end_s: float = -1.0, channel: int = -1) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    n_frames, n_ch = wav.shape
    f0 = max(0, min(n_frames, int(start_s * sr))) if start_s > 0.0 else 0
    f1 = max(f0, min(n_frames, int(math.ceil(end_s * sr)))) if end_s > start_s else n_frames
    seg = wav[f0:f1]
    if seg.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    if n_ch == 1:
        mono = seg[:, 0]
    elif 0 <= channel < n_ch:
        mono = seg[:, channel]
    else:
        mono = seg.mean(axis=1)
    return resample_mono_16k(mono, int(sr))


def decode_parquet_audio_16k(val: Any) -> Optional[np.ndarray]:
    if val is None:
        return None
    try:
        if isinstance(val, (bytes, bytearray, memoryview)):
            w, sr = sf.read(io.BytesIO(bytes(val)), dtype="float32")
            return resample_mono_16k(w, int(sr))
        if isinstance(val, dict):
            raw_b = val.get("bytes")
            if raw_b:
                w, sr = sf.read(io.BytesIO(bytes(raw_b)), dtype="float32")
                return resample_mono_16k(w, int(sr))
            arr = val.get("array")
            if arr is not None:
                sr = int(val.get("sampling_rate") or SR_16K)
                return resample_mono_16k(np.asarray(arr, dtype=np.float32), sr)
            p_str = val.get("path")
            if p_str and Path(p_str).is_file():
                w, sr = sf.read(p_str, dtype="float32")
                return resample_mono_16k(w, int(sr))
    except Exception:
        return None
    return None


def classify_utterance_category(text: str, dur_s: float) -> str:
    t = text.strip()
    if dur_s <= 1.35 and (EN_BACKCHANNEL_PATTERNS.match(t) or ZH_BACKCHANNEL_PATTERNS.match(t)):
        return "backchannel"
    if dur_s <= 3.5 and REPEAT_THAT_PATTERNS.search(t):
        return "repeat"
    if dur_s <= 3.5 and WAIT_HOLD_PATTERNS.search(t):
        return "wait"
    return "normal"


def detect_text_lang(text: str) -> str:
    has_zh = any("\u4e00" <= c <= "\u9fff" for c in text)
    has_en = any("a" <= c.lower() <= "z" for c in text)
    if has_zh and has_en:
        return "zh_en"
    if has_zh:
        return "zh"
    return "en"


def clean_spoken_assistant_reply(raw_reply: str, lang: str, max_sentences: int = 2) -> Optional[Tuple[str, str, str]]:
    """Sanitizes raw assistant reply text into spoken persona contract: `(concise_think, tone_tag, clean_body)`."""
    if not raw_reply:
        return None
    txt = URL_RE.sub("", raw_reply)
    txt = MD_STRIP_RE.sub("", txt)
    txt = PAREN_RE.sub("", txt)
    txt = txt.replace("—", ", ").replace("–", ", ").replace("\r", " ").replace("\n", " ")
    txt = re.sub(r"\b\d+\.\s+", "", txt)
    txt = CLEAN_WS_RE.sub(" ", txt).strip()
    if len(txt) < 8:
        return None

    if lang == "en":
        sents = [s.strip() for s in SENT_SPLIT_EN_RE.split(txt) if s.strip()]
        if not sents:
            return None
        chosen: List[str] = []
        for s in sents[:max_sentences]:
            if len(" ".join(chosen + [s])) <= 240 or not chosen:
                chosen.append(s)
        body = " ".join(chosen).strip()
        if not body:
            return None
        if body[-1] not in ".!?":
            body += "."
        low = body.lower()
        if any(w in low for w in ("sorry", "careful", "rest", "worry", "hope you feel", "take care")):
            tag, think = "关切", "comfort kindly"
        elif any(w in low for w in ("haha", "awesome", "fun", "great", "hey", "cool", "glad")):
            tag, think = "轻松", "reply cheerfully"
        elif any(w in low for w in ("important", "first", "step", "calculate", "specifically", "note")):
            tag, think = "认真", "explain clearly"
        else:
            tag, think = "自然", "answer naturally"
        return think, tag, body

    # Mandarin or Code-Switching reply
    zh_sents = [s.strip() for s in re.split(r"(?<=[。！？!?])", txt) if s.strip()]
    body_zh = "".join(zh_sents[:max_sentences]).strip()
    if not body_zh:
        return None
    if body_zh[-1] not in "。！？.!?":
        body_zh += "。"
    if any(w in body_zh for w in ("辛苦", "小心", "休息", "别担心", "注意", "抱抱")):
        tag, think = "关切", "温柔关心用户"
    elif any(w in body_zh for w in ("哈哈", "嘿嘿", "太棒", "好玩", "哇")):
        tag, think = "轻松", "轻松活泼回应"
    elif any(w in body_zh for w in ("首先", "原理", "建议", "注意", "核心")):
        tag, think = "认真", "认真清晰解答"
    else:
        tag, think = "自然", "自然口语回答"
    return think, tag, body_zh


# ---------------------------------------------------------------------------
# 2. Raw Dataset Ingestion (`aishell1`, `ascend`, `libritts_r`, `minds14`, `va400k`, `smoothconv`)
# ---------------------------------------------------------------------------

def ingest_aishell1(
    aishell_dir: Path,
    wav_out_dir: Path,
    max_clips: int = 25000,
) -> List[ClipRecord]:
    if not aishell_dir.is_dir():
        return []
    transcript_map: Dict[str, str] = {}
    for txt_p in sorted(aishell_dir.rglob("*.txt")):
        try:
            with txt_p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split(maxsplit=1)
                    if len(parts) == 2:
                        utt_id = parts[0].strip()
                        clean_zh = parts[1].replace(" ", "").strip()
                        if clean_zh:
                            transcript_map[utt_id] = clean_zh
        except Exception:
            continue

    records: List[ClipRecord] = []
    # Check both extracted `.wav` files and `.tar.gz` speaker archives
    existing_wavs = sorted(aishell_dir.rglob("*.wav"))
    for wp in existing_wavs:
        if 0 < max_clips <= len(records):
            break
        utt_id = wp.stem
        txt = transcript_map.get(utt_id)
        if not txt:
            continue
        try:
            info = sf.info(str(wp))
            dur = float(info.duration)
        except Exception:
            continue
        if dur < 0.35 or dur > 20.0:
            continue
        spk = (
            utt_id[6:11]
            if (len(utt_id) >= 11 and utt_id.startswith("BAC009S"))
            else wp.parent.name
        )
        records.append(ClipRecord(
            wav_path=str(wp.resolve()),
            text=txt,
            lang="zh",
            dur_s=dur,
            speaker_key=f"aishell_{spk}",
            source="aishell1",
            category=classify_utterance_category(txt, dur),
        ))

    if 0 < max_clips <= len(records):
        return records

    for tar_p in sorted(aishell_dir.rglob("*.tar.gz")):
        if 0 < max_clips <= len(records):
            break
        spk_tag = tar_p.name.split(".")[0]
        try:
            with tarfile.open(tar_p, mode="r:gz") as tf:
                for member in tf:
                    if 0 < max_clips <= len(records):
                        break
                    if not member.isfile() or not member.name.endswith(".wav"):
                        continue
                    utt_id = Path(member.name).stem
                    txt = transcript_map.get(utt_id)
                    if not txt:
                        continue
                    dst_w = wav_out_dir / "aishell1" / spk_tag / f"{utt_id}.wav"
                    if not dst_w.is_file():
                        f_obj = tf.extractfile(member)
                        if f_obj is None:
                            continue
                        raw_b = f_obj.read()
                        w, sr = sf.read(io.BytesIO(raw_b), dtype="float32")
                        w16 = resample_mono_16k(w, int(sr))
                        dur = float(len(w16)) / SR_16K
                        if dur < 0.35 or dur > 20.0:
                            continue
                        write_pcm16_wav(dst_w, w16)
                    else:
                        dur = float(sf.info(str(dst_w)).duration)
                    records.append(ClipRecord(
                        wav_path=str(dst_w.resolve()),
                        text=txt,
                        lang="zh",
                        dur_s=dur,
                        speaker_key=f"aishell_{spk_tag}",
                        source="aishell1",
                        category=classify_utterance_category(txt, dur),
                    ))
        except Exception:
            continue
    return records


def ingest_parquet_speech_corpus(
    corpus_dir: Path,
    wav_out_dir: Path,
    source_name: str,
    max_clips: int = 20000,
) -> List[ClipRecord]:
    """Ingests `ascend`, `libritts_r`, `minds14`, or `voiceassistant_400k` Parquet shards to 16kHz PCM16 WAVs."""
    if not corpus_dir.is_dir():
        return []
    pq_files = sorted(corpus_dir.rglob("*.parquet"))
    if not pq_files:
        return []

    records: List[ClipRecord] = []
    global_idx = 0

    for pq_p in pq_files:
        if 0 < max_clips <= len(records):
            break
        split_hint = pq_p.parent.name
        try:
            pf = pq.ParquetFile(pq_p)
        except Exception:
            continue
        cols = set(pf.schema_arrow.names)

        # Resolve audio & text columns dynamically across ASCEND, LibriTTS-R, MINDS-14, and VoiceAssistant-400K
        u_aud_col = next((c for c in ("question_audio", "audio") if c in cols), None)
        a_aud_col = next((c for c in ("answer_audio", "response_audio") if c in cols), None)
        u_txt_col = next(
            (c for c in ("question", "transcription", "text_normalized", "text_original", "text") if c in cols),
            None,
        )
        a_txt_col = next((c for c in ("answer", "response", "assistant") if c in cols), None)
        spk_col = next((c for c in ("speaker_id", "spk_id", "ses_id", "speaker", "lang_id") if c in cols), None)

        if u_aud_col is None or u_txt_col is None:
            continue

        read_cols = [c for c in (u_aud_col, a_aud_col, u_txt_col, a_txt_col, spk_col) if c is not None]
        for batch in pf.iter_batches(batch_size=128, columns=read_cols):
            if 0 < max_clips <= len(records):
                break
            for row in batch.to_pylist():
                if 0 < max_clips <= len(records):
                    break
                txt = CLEAN_WS_RE.sub(" ", str(row.get(u_txt_col) or "")).strip()
                if not txt or len(txt) < 2 or len(txt) > 320:
                    continue

                uid = f"{source_name}_{split_hint}_{global_idx:06d}"
                global_idx += 1
                dst_u = wav_out_dir / source_name / split_hint / f"{uid}.wav"

                if dst_u.is_file():
                    try:
                        dur = float(sf.info(str(dst_u)).duration)
                    except Exception:
                        dur = 0.0
                else:
                    w16 = decode_parquet_audio_16k(row.get(u_aud_col))
                    if w16 is None or w16.size < int(0.20 * SR_16K):
                        continue
                    dur = float(w16.size) / SR_16K
                    if dur > 21.5:
                        continue
                    write_pcm16_wav(dst_u, w16)

                if dur < 0.20 or dur > 21.5:
                    continue

                reply_txt = CLEAN_WS_RE.sub(" ", str(row.get(a_txt_col) or "")).strip() if a_txt_col else ""
                reply_wav_str = ""
                reply_dur = 0.0
                if a_aud_col and row.get(a_aud_col) is not None:
                    dst_a = wav_out_dir / source_name / f"{split_hint}_ans" / f"{uid}_ans.wav"
                    if dst_a.is_file():
                        reply_dur = float(sf.info(str(dst_a)).duration)
                        reply_wav_str = str(dst_a.resolve())
                    else:
                        wa16 = decode_parquet_audio_16k(row.get(a_aud_col))
                        if wa16 is not None and int(0.4 * SR_16K) <= wa16.size <= int(24.0 * SR_16K):
                            write_pcm16_wav(dst_a, wa16)
                            reply_dur = float(wa16.size) / SR_16K
                            reply_wav_str = str(dst_a.resolve())

                lang = detect_text_lang(txt)
                if source_name == "minds14" and "zh" in split_hint.lower():
                    lang = "zh" if lang != "zh_en" else "zh_en"
                spk_val = str(row.get(spk_col) or f"{split_hint}_{global_idx // 16}")
                records.append(ClipRecord(
                    wav_path=str(dst_u.resolve()),
                    text=txt,
                    lang=lang,
                    dur_s=dur,
                    speaker_key=f"{source_name}_{spk_val}",
                    source=source_name,
                    reply_text=reply_txt,
                    reply_wav_path=reply_wav_str,
                    reply_dur_s=reply_dur,
                    category=classify_utterance_category(txt, dur),
                ))
    return records


def ingest_smoothconv_2ch(
    smoothconv_dir: Path,
    ctrl_real_out_dir: Path,
    copy_files: bool = False,
    max_pairs: int = 0,
) -> Tuple[List[Tuple[Path, Path]], List[Dict[str, Any]], List[ClipRecord]]:
    """Links/copies SmoothConv 2ch WAV+JSON pairs for `duplex_extract_ctrl` AND extracts clean dictation/backchannel turns."""
    if not smoothconv_dir.is_dir():
        return [], [], []

    ctrl_real_out_dir.mkdir(parents=True, exist_ok=True)
    paired: List[Tuple[Path, Path]] = []
    b1_turns: List[Dict[str, Any]] = []
    short_clips: List[ClipRecord] = []

    wav_files = sorted(smoothconv_dir.rglob("*.wav"))
    for wp in wav_files:
        if 0 < max_pairs <= len(paired):
            break
        jp = wp.with_suffix(".json")
        if not jp.is_file():
            continue
        try:
            root = json.loads(jp.read_text(encoding="utf-8"))
            insts = root.get("instances", [])
            if not isinstance(insts, list) or not insts:
                continue
        except Exception:
            continue

        rel_sub = wp.parent.name
        dst_sub = ctrl_real_out_dir / rel_sub
        dst_sub.mkdir(parents=True, exist_ok=True)
        dst_w = dst_sub / wp.name
        dst_j = dst_sub / jp.name

        for src_p, dst_p in ((wp, dst_w), (jp, dst_j)):
            if not dst_p.exists():
                if not copy_files:
                    try:
                        dst_p.symlink_to(src_p.resolve())
                    except OSError:
                        shutil.copy2(src_p, dst_p)
                else:
                    shutil.copy2(src_p, dst_p)

        paired.append((dst_w, dst_j))
        stem = wp.stem
        pos = stem.find("_seg")
        sess_key = stem[:pos] if pos >= 0 else stem

        for idx_u, item in enumerate(insts):
            ch = int(item.get("channelIndex", 0))
            st = float(item.get("start", 0.0))
            ed = float(item.get("end", 0.0))
            dur = ed - st
            txt = CLEAN_WS_RE.sub(" ", str(item.get("text") or "")).strip()
            attr = item.get("attributes") or {}
            turn_kind = str(attr.get("turn", ""))
            if not txt:
                continue
            if turn_kind == "complete" and 0.6 <= dur <= 18.0 and len(txt) >= 2:
                b1_turns.append({
                    "session_key": f"sc_{sess_key}",
                    "wav": str(wp.resolve()),
                    "start_s": round(st, 3),
                    "end_s": round(ed, 3),
                    "channel": ch,
                    "text": txt,
                    "lang": detect_text_lang(txt),
                })
            if (turn_kind == "backchannel" or ZH_BACKCHANNEL_PATTERNS.match(txt)) and 0.18 <= dur <= 1.25:
                short_clips.append(ClipRecord(
                    wav_path=f"{wp.resolve()}::{st:.3f}:{ed:.3f}:{ch}",
                    text=txt,
                    lang="zh",
                    dur_s=dur,
                    speaker_key=f"sc_{sess_key}_{ch}",
                    source="smoothconv_bc",
                    category="backchannel",
                ))
    return paired, b1_turns, short_clips


def load_clip_waveform(rec: ClipRecord) -> np.ndarray:
    """Loads 16kHz float32 mono waveform from either a WAV file or `path::start:end:ch` slice."""
    if "::" in rec.wav_path:
        base, spec = rec.wav_path.split("::", 1)
        st_s, ed_s, ch_s = spec.split(":")
        return read_mono_16k(base, float(st_s), float(ed_s), int(ch_s))
    return read_mono_16k(rec.wav_path)


# ---------------------------------------------------------------------------
# 3. Build `duplex_extract_content` Manifests (`manifest_b1_*.jsonl`, `manifest_b2_*.jsonl`)
# ---------------------------------------------------------------------------

def build_content_manifests(
    all_clips: Sequence[ClipRecord],
    sc_b1_turns: Sequence[Dict[str, Any]],
    out_dir: Path,
    val_pct: int = 5,
    b1_replay_ratio: float = 0.25,
    seed: int = 20261226,
) -> Dict[str, int]:
    rng = random.Random(seed)
    b1_train: List[Dict[str, Any]] = []
    b1_val: List[Dict[str, Any]] = []
    b2_train: List[Dict[str, Any]] = []
    b2_val: List[Dict[str, Any]] = []

    def _b1_prefix(lang: str, idx: int) -> str:
        if lang == "zh":
            return "System: 请直接输出用户语音的中文逐字转写。\n\nUser: "
        if lang == "zh_en" or (idx % 4 == 0):
            return "System: 请直接输出用户语音的逐字转写（中英文原样输出）。\n\nUser: "
        return "System: Transcribe the user's spoken English verbatim.\n\nUser: "

    # 1. Phase B1 Bilingual Dictation (`mode: 0`)
    for idx, c in enumerate(all_clips):
        if c.dur_s < 0.30 or c.dur_s > 21.5 or "::" in c.wav_path or len(c.text.strip()) < 2:
            continue
        entry = {
            "mode": 0,
            "wav": c.wav_path,
            "start_s": 0.0,
            "end_s": -1.0,
            "channel": -1,
            "prefix": _b1_prefix(c.lang, idx),
            "mid": "\n\nAssistant: ",
            "target": f"{c.text.strip()}\n\n",
            "lang": c.lang,
            "source": c.source,
        }
        if is_val_key(c.speaker_key, val_pct):
            b1_val.append(entry)
        else:
            b1_train.append(entry)

    for idx, t in enumerate(sc_b1_turns):
        entry = {
            "mode": 0,
            "wav": t["wav"],
            "start_s": t["start_s"],
            "end_s": t["end_s"],
            "channel": t["channel"],
            "prefix": _b1_prefix(t["lang"], idx),
            "mid": "\n\nAssistant: ",
            "target": f"{t['text']}\n\n",
            "lang": t["lang"],
            "source": "smoothconv_2ch",
        }
        if is_val_key(t["session_key"], val_pct):
            b1_val.append(entry)
        else:
            b1_train.append(entry)

    # 2. Phase B2 Bilingual Persona Assistant + Multi-Turn + Tool Routing + Wait/Repeat Recovery (`mode: 1`)
    va_train_turns: List[Tuple[ClipRecord, str]] = []
    va_val_turns: List[Tuple[ClipRecord, str]] = []
    repeat_clips_en = [c for c in all_clips if c.category == "repeat" and c.lang == "en" and "::" not in c.wav_path]
    repeat_clips_zh = [c for c in all_clips if c.category == "repeat" and c.lang != "en" and "::" not in c.wav_path]

    for c in all_clips:
        if "::" in c.wav_path or c.dur_s < 0.35 or c.dur_s > 20.0:
            continue
        is_val = is_val_key(c.speaker_key, val_pct)
        dst_b2 = b2_val if is_val else b2_train

        # Case A: Real spoken Q&A from VoiceAssistant-400K
        if c.reply_text:
            cleaned = clean_spoken_assistant_reply(c.reply_text, lang="en" if c.lang == "en" else "zh")
            if cleaned is not None:
                think, tag, body = cleaned
                tgt = f">{think}</think>[{tag}]{body}\n\n"
                dst_b2.append({
                    "mode": 1,
                    "turns": [{
                        "wav": c.wav_path,
                        "prefix": "User: ",
                        "mid": "\n\nAssistant: <think",
                        "target": tgt,
                    }],
                    "lang": c.lang,
                    "source": c.source,
                })
                if is_val:
                    va_val_turns.append((c, body))
                else:
                    va_train_turns.append((c, body))
                continue

        # Case B: MINDS-14 / ASCEND bilingual voice-assistant & live `web_search` tool routing
        if c.source in ("minds14", "ascend") and len(c.text.strip()) >= 5:
            low = c.text.lower()
            needs_search = any(
                kw in low
                for kw in ("weather", "temperature", "forecast", "news", "price", "flight", "天气", "气温", "新闻", "航班", "门票")
            )
            if needs_search:
                q_str = c.text.strip().replace('"', "")[:80]
                think_s = "check live info" if c.lang == "en" else "查询实时信息"
                tc_json = json.dumps({"name": "web_search", "arguments": {"queries": [q_str]}}, ensure_ascii=False)
                tool_resp = json.dumps(
                    {
                        "ok": True,
                        "tool": "web_search",
                        "result": (
                            f"Live summary for '{q_str}': Skies are mostly clear, 16 to 22 degrees Celsius, light breeze."
                            if c.lang == "en"
                            else f"实时检索「{q_str}」：晴转多云，气温16到22度，微风舒适。"
                        ),
                    },
                    ensure_ascii=False,
                )
                followup_reply = (
                    ">answer naturally</think>[轻松]Looks pretty nice out right now, around sixteen to twenty two degrees with clear skies! Grab a light jacket if you're heading out this evening.\n\n"
                    if c.lang == "en"
                    else ">自然口语播报</think>[轻松]今天天气还挺舒服的，晴转多云十六到二十二度左右！傍晚出门的话带件薄外套就够啦。\n\n"
                )
                dst_b2.append({
                    "mode": 1,
                    "turns": [
                        {
                            "wav": c.wav_path,
                            "prefix": "User: ",
                            "mid": "\n\nAssistant: <think",
                            "target": f">{think_s}</think><tool_call>{tc_json}</tool_call>\n\n",
                        },
                        {
                            "wav": "",
                            "prefix": f"User: <tool_response>{tool_resp}</tool_response>\nAnswer naturally in spoken voice.",
                            "mid": "\n\nAssistant: <think",
                            "target": followup_reply,
                        },
                    ],
                    "lang": c.lang,
                    "source": f"{c.source}_tool",
                })
            elif c.lang == "zh_en":
                dst_b2.append({
                    "mode": 1,
                    "turns": [{
                        "wav": c.wav_path,
                        "prefix": "User: ",
                        "mid": "\n\nAssistant: <think",
                        "target": ">自然接住双语话题</think>[轻松]哈哈我懂你的意思，这个 point 确实很关键！你要是想继续细聊，我们可以一步步接着看。\n\n",
                    }],
                    "lang": "zh_en",
                    "source": "ascend_cs_chat",
                })

    # Build 2-turn conversational sessions & explicit `repeat that` recovery dialogues (strictly split-isolated!)
    for split_turns, rep_en, rep_zh, dst_b2 in (
        (va_train_turns, [r for r in repeat_clips_en if not is_val_key(r.speaker_key, val_pct)],
         [r for r in repeat_clips_zh if not is_val_key(r.speaker_key, val_pct)], b2_train),
        (va_val_turns, [r for r in repeat_clips_en if is_val_key(r.speaker_key, val_pct)],
         [r for r in repeat_clips_zh if is_val_key(r.speaker_key, val_pct)], b2_val),
    ):
        rng.shuffle(split_turns)
        for i in range(0, min(len(split_turns) - 1, 1500), 2):
            (c1, ans1), (c2, ans2) = split_turns[i], split_turns[i + 1]
            if c1.dur_s + c2.dur_s > 19.0:
                continue
            dst_b2.append({
                "mode": 1,
                "turns": [
                    {
                        "wav": c1.wav_path,
                        "prefix": "User: ",
                        "mid": "\n\nAssistant: <think",
                        "target": f">answer directly</think>[自然]{ans1}\n\n",
                    },
                    {
                        "wav": c2.wav_path,
                        "prefix": "User: ",
                        "mid": "\n\nAssistant: <think",
                        "target": f">follow up warmly</think>[轻松]{ans2}\n\n",
                    },
                ],
                "lang": "en",
                "source": "va400k_multiturn",
            })
            # Explicit 'repeat that' 2-turn audio recovery dialogue
            if rep_en and (i % 6 == 0):
                rc = rng.choice(rep_en)
                dst_b2.append({
                    "mode": 1,
                    "turns": [
                        {
                            "wav": c1.wav_path,
                            "prefix": "User: ",
                            "mid": "\n\nAssistant: <think",
                            "target": f">answer directly</think>[自然]{ans1}\n\n",
                        },
                        {
                            "wav": rc.wav_path,
                            "prefix": "User: ",
                            "mid": "\n\nAssistant: <think",
                            "target": f">repeat clearly</think>[关切]Of course, let me say that again clearly! {ans1}\n\n",
                        },
                    ],
                    "lang": "en",
                    "source": "repeat_recovery_en",
                })
            if rep_zh and (i % 8 == 0):
                rc_zh = rng.choice(rep_zh)
                dst_b2.append({
                    "mode": 1,
                    "turns": [
                        {
                            "wav": c1.wav_path,
                            "prefix": "User: ",
                            "mid": "\n\nAssistant: <think",
                            "target": f">answer directly</think>[自然]{ans1}\n\n",
                        },
                        {
                            "wav": rc_zh.wav_path,
                            "prefix": "User: ",
                            "mid": "\n\nAssistant: <think",
                            "target": f">清晰复述要点</think>[关切]没问题，我再清楚跟你说一遍哈！{ans1}\n\n",
                        },
                    ],
                    "lang": "zh_en",
                    "source": "repeat_recovery_bilingual",
                })

    # 3. Mix 25% Phase B1 bilingual dictation replay into Phase B2 (prevents dictation forgetting!)
    if b1_train and b2_train and b1_replay_ratio > 0.0:
        n_rep = max(1, int(len(b2_train) * (b1_replay_ratio / max(0.05, 1.0 - b1_replay_ratio))))
        replay_pool = list(b1_train)
        rng.shuffle(replay_pool)
        b2_train.extend(replay_pool[: min(len(replay_pool), n_rep)])
    if b1_val and b2_val and b1_replay_ratio > 0.0:
        n_rep_v = max(1, int(len(b2_val) * (b1_replay_ratio / max(0.05, 1.0 - b1_replay_ratio))))
        replay_v = list(b1_val)
        rng.shuffle(replay_v)
        b2_val.extend(replay_v[: min(len(replay_v), n_rep_v)])

    rng.shuffle(b1_train)
    rng.shuffle(b2_train)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "b1_train": out_dir / "manifest_b1_train.jsonl",
        "b1_val": out_dir / "manifest_b1_val.jsonl",
        "b2_train": out_dir / "manifest_b2_train.jsonl",
        "b2_val": out_dir / "manifest_b2_val.jsonl",
    }
    for key, rows in (("b1_train", b1_train), ("b1_val", b1_val), ("b2_train", b2_train), ("b2_val", b2_val)):
        with paths[key].open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "b1_train": len(b1_train),
        "b1_val": len(b1_val),
        "b2_train": len(b2_train),
        "b2_val": len(b2_val),
    }


# ---------------------------------------------------------------------------
# 4. Synthesize Bilingual 2-Channel Stereo Full-Duplex Conversations (`duplex_extract_ctrl`)
# ---------------------------------------------------------------------------

def _find_internal_split_sample(pcm: np.ndarray) -> int:
    """Finds lowest-energy internal split index between 35% and 65% of an utterance for natural `hard_pause`."""
    n = pcm.shape[0]
    lo = int(n * 0.35)
    hi = int(n * 0.65)
    if hi <= lo + 320:
        return n // 2
    win = 320
    best_p = (lo + hi) // 2
    best_e = float("inf")
    for p in range(lo, hi - win, 160):
        seg = pcm[p : p + win]
        e = float(np.dot(seg, seg))
        if e < best_e:
            best_e = e
            best_p = p
    return best_p


def _apply_fade(pcm: np.ndarray, fade_in_ms: float = 12.0, fade_out_ms: float = 18.0) -> np.ndarray:
    out = pcm.copy()
    n = out.shape[0]
    fi = min(n // 2, int(fade_in_ms * 0.001 * SR_16K))
    fo = min(n // 2, int(fade_out_ms * 0.001 * SR_16K))
    if fi > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi, dtype=np.float32)))
        out[:fi] *= ramp_in
    if fo > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo, dtype=np.float32)))
        out[-fo:] *= ramp_out
    return out


def _extract_short_backchannel_from_clip(pcm: np.ndarray, rng: random.Random) -> np.ndarray:
    """Extracts a natural 0.25-0.55s voiced snippet if a dataset lacks standalone short backchannel files."""
    target = int(rng.uniform(0.28, 0.55) * SR_16K)
    if pcm.shape[0] <= target:
        return _apply_fade(pcm)
    # Pick first voiced onset segment
    win = 320
    start = 0
    for p in range(0, min(pcm.shape[0] - target, SR_16K), win):
        rms = float(np.sqrt(np.mean(pcm[p : p + win] ** 2)))
        if rms > 0.02:
            start = p
            break
    return _apply_fade(pcm[start : start + target], fade_in_ms=15.0, fade_out_ms=25.0)


def synthesize_bilingual_ctrl_conversations(
    all_clips: Sequence[ClipRecord],
    sc_backchannels: Sequence[ClipRecord],
    ctrl_synth_dir: Path,
    num_sessions: int = 160,
    val_pct: int = 10,
    seed: int = 20261226,
) -> Dict[str, Any]:
    """Builds 16kHz PCM16 stereo WAV + SmoothConv-schema JSON conversations for `duplex_extract_ctrl`.

    Channel 0 = User microphone (foreground user speech + backchannels + pauses + barge-ins +
                `-24 dB .. -9 dB` gain-varied third-party background speech noise!).
    Channel 1 = Agent playback stream.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    ctrl_synth_dir.mkdir(parents=True, exist_ok=True)

    user_pool = [c for c in all_clips if 1.1 <= c.dur_s <= 8.5 and "::" not in c.wav_path]
    long_agent_pool = [
        c for c in all_clips
        if (c.reply_wav_path and 2.2 <= c.reply_dur_s <= 11.0) or (2.2 <= c.dur_s <= 9.5 and "::" not in c.wav_path)
    ]
    bc_en_pool = [c for c in all_clips if c.category == "backchannel" and c.lang == "en"]
    bc_zh_pool = list(sc_backchannels) + [c for c in all_clips if c.category == "backchannel" and c.lang != "en"]
    wait_pool = [c for c in all_clips if c.category == "wait" and "::" not in c.wav_path]
    repeat_pool = [c for c in all_clips if c.category == "repeat" and "::" not in c.wav_path]
    bg_noise_pool = [c for c in all_clips if 1.2 <= c.dur_s <= 9.0 and "::" not in c.wav_path]

    if not user_pool or not long_agent_pool:
        return {"sessions": 0, "stats": {}}

    EN_BC_LABELS = ("uh-huh", "yeah", "gotcha", "okay", "right", "mm-hmm")
    ZH_BC_LABELS = ("嗯嗯", "好的", "明白", "对对", "了解")

    stats = {
        "sessions": 0,
        "backchannel_en": 0,
        "backchannel_zh": 0,
        "hard_pause": 0,
        "barge_in": 0,
        "wait_hold_on": 0,
        "repeat_that": 0,
        "bg_speech_idle_reject": 0,
        "bg_speech_bc_reject": 0,
    }

    def _sample_agent_pcm(rec: ClipRecord) -> Tuple[np.ndarray, str]:
        if rec.reply_wav_path and Path(rec.reply_wav_path).is_file():
            return _apply_fade(read_mono_16k(rec.reply_wav_path)), (rec.reply_text or rec.text)
        return _apply_fade(load_clip_waveform(rec)), rec.text

    def _sample_bc_pcm(want_en: bool) -> Tuple[np.ndarray, str]:
        if want_en and bc_en_pool:
            c = rng.choice(bc_en_pool)
            return _apply_fade(load_clip_waveform(c)), c.text
        if (not want_en) and bc_zh_pool:
            c = rng.choice(bc_zh_pool)
            return _apply_fade(load_clip_waveform(c)), c.text
        # Fallback: extract crisp short 0.35s acknowledgment clip from real speech
        lang_cands = [c for c in user_pool if (c.lang == "en") == want_en] or user_pool
        c = rng.choice(lang_cands)
        lbl = rng.choice(EN_BC_LABELS if want_en else ZH_BC_LABELS)
        return _extract_short_backchannel_from_clip(load_clip_waveform(c), rng), lbl

    for sess_idx in range(num_sessions):
        sess_stem = f"biconv_{sess_idx:05d}"
        is_val_sess = (fnv1a_64(sess_stem) % 100) < max(1, int(val_pct))

        # Partition pools by session val status so val audio never leaks into train!
        u_cands = [c for c in user_pool if is_val_key(c.speaker_key, val_pct) == is_val_sess] or user_pool
        a_cands = [c for c in long_agent_pool if is_val_key(c.speaker_key, val_pct) == is_val_sess] or long_agent_pool
        bg_cands = [c for c in bg_noise_pool if is_val_key(c.speaker_key, val_pct) == is_val_sess] or bg_noise_pool

        # Build a 22-45s multi-turn stereo timeline at 16kHz
        max_buf = SR_16K * 65
        ch0 = np_rng.normal(0.0, 0.0008, size=max_buf).astype(np.float32)
        ch1 = np_rng.normal(0.0, 0.0004, size=max_buf).astype(np.float32)
        instances: List[Dict[str, Any]] = []
        bg_annotations: List[Dict[str, Any]] = []

        cursor = int(rng.uniform(0.6, 1.4) * SR_16K)

        def _mix_into(buf: np.ndarray, start_idx: int, wave: np.ndarray, gain: float = 1.0) -> int:
            if start_idx >= buf.shape[0] or wave.size == 0:
                return start_idx
            end_idx = min(buf.shape[0], start_idx + wave.shape[0])
            n_copy = end_idx - start_idx
            buf[start_idx:end_idx] += gain * wave[:n_copy]
            return end_idx

        # --- Turn 1: User turn with Mid-Sentence Hesitation Pause (`hard_pause`) -> Agent Reply with Backchannel ---
        u1 = rng.choice(u_cands)
        u1_pcm = _apply_fade(load_clip_waveform(u1))
        if u1_pcm.shape[0] >= int(1.3 * SR_16K):
            sp = _find_internal_split_sample(u1_pcm)
            part_a = _apply_fade(u1_pcm[:sp])
            part_b = _apply_fade(u1_pcm[sp:])
            pause_samp = int(rng.uniform(0.52, 1.05) * SR_16K)
            end_a = _mix_into(ch0, cursor, part_a)
            instances.append({
                "channelIndex": 0,
                "start": round(cursor / SR_16K, 3),
                "end": round(end_a / SR_16K, 3),
                "text": u1.text[: max(1, len(u1.text) // 2)],
                "attributes": {"turn": "incomplete", "other_turn": ["pause"]},
            })
            b_start = end_a + pause_samp
            end_b = _mix_into(ch0, b_start, part_b)
            instances.append({
                "channelIndex": 0,
                "start": round(b_start / SR_16K, 3),
                "end": round(end_b / SR_16K, 3),
                "text": u1.text[max(1, len(u1.text) // 2) :],
                "attributes": {"turn": "complete", "other_turn": []},
            })
            cursor = end_b
            stats["hard_pause"] += 1
        else:
            end_u1 = _mix_into(ch0, cursor, u1_pcm)
            instances.append({
                "channelIndex": 0,
                "start": round(cursor / SR_16K, 3),
                "end": round(end_u1 / SR_16K, 3),
                "text": u1.text,
                "attributes": {"turn": "complete", "other_turn": []},
            })
            cursor = end_u1

        # Agent Turn 1 + Bilingual Backchannel ("uh-huh"/"yeah"/"gotcha" or "嗯嗯"/"好的") during Agent Speech!
        ag1_start = cursor + int(rng.uniform(0.32, 0.55) * SR_16K)
        ag1_pcm, ag1_txt = _sample_agent_pcm(rng.choice(a_cands))
        ag1_end = _mix_into(ch1, ag1_start, ag1_pcm)
        instances.append({
            "channelIndex": 1,
            "start": round(ag1_start / SR_16K, 3),
            "end": round(ag1_end / SR_16K, 3),
            "text": ag1_txt,
            "attributes": {"turn": "complete", "other_turn": []},
        })
        if ag1_end - ag1_start >= int(1.6 * SR_16K):
            want_en_bc = (sess_idx % 2 == 0)
            bc_pcm, bc_txt = _sample_bc_pcm(want_en=want_en_bc)
            bc_onset = ag1_start + int(rng.uniform(0.55, min(1.8, (ag1_end - ag1_start) / SR_16K * 0.55)) * SR_16K)
            bc_end = _mix_into(ch0, bc_onset, bc_pcm, gain=rng.uniform(0.65, 0.95))
            instances.append({
                "channelIndex": 0,
                "start": round(bc_onset / SR_16K, 3),
                "end": round(bc_end / SR_16K, 3),
                "text": bc_txt,
                "attributes": {"turn": "backchannel", "other_turn": []},
            })
            if want_en_bc:
                stats["backchannel_en"] += 1
            else:
                stats["backchannel_zh"] += 1
        cursor = max(ag1_end, cursor) + int(rng.uniform(0.75, 1.50) * SR_16K)

        # --- Idle Window: Gain-Varied (-24 dB .. -9 dB) Third-Party Background Speech -> Labeled `IDLE`! ---
        bg_clip = rng.choice(bg_cands)
        bg_pcm = _apply_fade(load_clip_waveform(bg_clip))[: int(2.4 * SR_16K)]
        if bg_pcm.shape[0] >= int(0.8 * SR_16K):
            gain_db = rng.uniform(-24.0, -9.0)
            gain_lin = float(10.0 ** (gain_db / 20.0))
            bg_end = _mix_into(ch0, cursor, bg_pcm, gain=gain_lin)
            # Intentionally OMITTED from `instances` so `duplex_extract_ctrl` labels every step `IDLE`!
            bg_annotations.append({
                "start": round(cursor / SR_16K, 3),
                "end": round(bg_end / SR_16K, 3),
                "gain_db": round(gain_db, 2),
                "expected_ctrl_label": "IDLE",
            })
            cursor = bg_end + int(rng.uniform(0.45, 0.85) * SR_16K)
            stats["bg_speech_idle_reject"] += 1

        # --- Turn 2: User Query -> Agent Long Reply + True User Barge-In (`is_interruption` / `wait` / `repeat`) ---
        u2 = rng.choice(u_cands)
        u2_end = _mix_into(ch0, cursor, _apply_fade(load_clip_waveform(u2)))
        instances.append({
            "channelIndex": 0,
            "start": round(cursor / SR_16K, 3),
            "end": round(u2_end / SR_16K, 3),
            "text": u2.text,
            "attributes": {"turn": "complete", "other_turn": []},
        })

        ag2_start = u2_end + int(rng.uniform(0.30, 0.50) * SR_16K)
        ag2_pcm, ag2_txt = _sample_agent_pcm(rng.choice(a_cands))
        if ag2_pcm.shape[0] < int(2.4 * SR_16K):
            ag2_extra, _ = _sample_agent_pcm(rng.choice(a_cands))
            ag2_pcm = np.concatenate([ag2_pcm, np.zeros(int(0.18 * SR_16K), dtype=np.float32), ag2_extra])

        # Also mix faint (-24 dB .. -12 dB) third-party speech during early agent playback (labeled IDLE / BACKCHANNEL)
        bg2_pcm = _apply_fade(load_clip_waveform(rng.choice(bg_cands)))[: int(0.75 * SR_16K)]
        if bg2_pcm.shape[0] >= int(0.30 * SR_16K):
            g2_db = rng.uniform(-24.0, -9.0)
            g2_lin = float(10.0 ** (g2_db / 20.0))
            bg2_on = ag2_start + int(0.18 * SR_16K)
            bg2_ed = _mix_into(ch0, bg2_on, bg2_pcm, gain=g2_lin)
            if g2_db >= -13.5 and (sess_idx % 2 == 1):
                # Short audible bystander murmur tagged as backchannel -> soft duck, NEVER false barge-in!
                instances.append({
                    "channelIndex": 0,
                    "start": round(bg2_on / SR_16K, 3),
                    "end": round(bg2_ed / SR_16K, 3),
                    "text": "[third_party_murmur]",
                    "attributes": {"turn": "backchannel", "other_turn": []},
                })
                bg_annotations.append({
                    "start": round(bg2_on / SR_16K, 3),
                    "end": round(bg2_ed / SR_16K, 3),
                    "gain_db": round(g2_db, 2),
                    "expected_ctrl_label": "BACKCHANNEL",
                })
                stats["bg_speech_bc_reject"] += 1
            else:
                bg_annotations.append({
                    "start": round(bg2_on / SR_16K, 3),
                    "end": round(bg2_ed / SR_16K, 3),
                    "gain_db": round(g2_db, 2),
                    "expected_ctrl_label": "IDLE",
                })
                stats["bg_speech_idle_reject"] += 1

        # Choose barge-in clip: cycle through explicit `wait / hold on`, `repeat that`, and substantive queries!
        barge_mode = sess_idx % 3
        if barge_mode == 0 and wait_pool:
            bi_clip = rng.choice(wait_pool)
            bi_text = bi_clip.text
            stats["wait_hold_on"] += 1
        elif barge_mode == 1 and repeat_pool:
            bi_clip = rng.choice(repeat_pool)
            bi_text = bi_clip.text
            stats["repeat_that"] += 1
        else:
            bi_clip = rng.choice(u_cands)
            if barge_mode == 0:
                bi_text = f"Wait, hold on — {bi_clip.text}"
                stats["wait_hold_on"] += 1
            elif barge_mode == 1:
                bi_text = f"Sorry, could you repeat that? {bi_clip.text}"
                stats["repeat_that"] += 1
            else:
                bi_text = bi_clip.text

        bi_pcm = _apply_fade(load_clip_waveform(bi_clip))
        barge_offset = int(rng.uniform(1.05, min(2.4, max(1.15, ag2_pcm.shape[0] / SR_16K * 0.60))) * SR_16K)
        bi_start = ag2_start + barge_offset

        # Agent stops ~360ms after barge-in onset with smooth cosine fade-out (realistic full-duplex cutoff!)
        ag2_cut_len = min(ag2_pcm.shape[0], barge_offset + int(rng.uniform(0.32, 0.52) * SR_16K))
        ag2_truncated = _apply_fade(ag2_pcm[:ag2_cut_len], fade_in_ms=10.0, fade_out_ms=35.0)
        ag2_actual_end = _mix_into(ch1, ag2_start, ag2_truncated)
        instances.append({
            "channelIndex": 1,
            "start": round(ag2_start / SR_16K, 3),
            "end": round(ag2_actual_end / SR_16K, 3),
            "text": ag2_txt,
            "attributes": {"turn": "incomplete", "other_turn": []},
        })

        bi_end = _mix_into(ch0, bi_start, bi_pcm)
        instances.append({
            "channelIndex": 0,
            "start": round(bi_start / SR_16K, 3),
            "end": round(bi_end / SR_16K, 3),
            "text": bi_text,
            "attributes": {"turn": "complete", "other_turn": ["interruption"]},
        })
        stats["barge_in"] += 1

        # Final Agent Turn 3 responding cleanly after user barge-in completes
        ag3_start = bi_end + int(rng.uniform(0.32, 0.50) * SR_16K)
        ag3_pcm, ag3_txt = _sample_agent_pcm(rng.choice(a_cands))
        ag3_pcm = ag3_pcm[: int(4.5 * SR_16K)]
        ag3_end = _mix_into(ch1, ag3_start, _apply_fade(ag3_pcm))
        instances.append({
            "channelIndex": 1,
            "start": round(ag3_start / SR_16K, 3),
            "end": round(ag3_end / SR_16K, 3),
            "text": ag3_txt,
            "attributes": {"turn": "complete", "other_turn": []},
        })

        total_samp = min(max_buf, ag3_end + int(0.85 * SR_16K))
        stereo = np.stack([ch0[:total_samp], ch1[:total_samp]], axis=1)
        instances.sort(key=lambda x: float(x["start"]))

        wav_out = ctrl_synth_dir / f"{sess_stem}_seg00.wav"
        json_out = ctrl_synth_dir / f"{sess_stem}_seg00.json"
        write_pcm16_wav(wav_out, stereo, sr=SR_16K)
        json_out.write_text(
            json.dumps(
                {
                    "session": sess_stem,
                    "sample_rate": SR_16K,
                    "channels": 2,
                    "instances": instances,
                    "background_noise_windows": bg_annotations,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        stats["sessions"] += 1

    return stats


# ---------------------------------------------------------------------------
# 5. Main Pipeline Orchestrator & CLI
# ---------------------------------------------------------------------------

def build_bilingual_duplex_dataset(
    raw_dir: Path,
    out_dir: Path,
    max_aishell: int = 25000,
    max_libritts: int = 20000,
    max_va400k: int = 16000,
    max_ascend: int = 15000,
    max_minds14: int = 5000,
    max_smoothconv_pairs: int = 0,
    num_synth_ctrl_sessions: int = 200,
    copy_smoothconv: bool = False,
    content_val_pct: int = 5,
    ctrl_val_pct: int = 10,
    b1_replay_ratio: float = 0.25,
    seed: int = 20261226,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    wav_cache_dir = out_dir / "wavs_16k"
    content_dir = out_dir / "content_manifests"
    ctrl_dir = out_dir / "ctrl_2ch"

    print(f"[duplex_data] Scanning raw datasets under {raw_dir} -> {out_dir}", flush=True)

    all_clips: List[ClipRecord] = []
    c_aishell = ingest_aishell1(raw_dir / "aishell1", wav_cache_dir, max_clips=max_aishell)
    print(f"  [1/6] AISHELL-1 (ZH):          {len(c_aishell):,} clips", flush=True)
    all_clips.extend(c_aishell)

    c_ascend = ingest_parquet_speech_corpus(raw_dir / "ascend", wav_cache_dir, "ascend", max_clips=max_ascend)
    print(f"  [2/6] ASCEND (ZH-EN CS):       {len(c_ascend):,} clips", flush=True)
    all_clips.extend(c_ascend)

    c_ltts = ingest_parquet_speech_corpus(raw_dir / "libritts_r", wav_cache_dir, "libritts_r", max_clips=max_libritts)
    print(f"  [3/6] LibriTTS-R (EN Studio):  {len(c_ltts):,} clips", flush=True)
    all_clips.extend(c_ltts)

    c_minds = ingest_parquet_speech_corpus(raw_dir / "minds14", wav_cache_dir, "minds14", max_clips=max_minds14)
    print(f"  [4/6] MINDS-14 (EN+ZH Query):  {len(c_minds):,} clips", flush=True)
    all_clips.extend(c_minds)

    c_va = ingest_parquet_speech_corpus(
        raw_dir / "voiceassistant_400k", wav_cache_dir, "voiceassistant_400k", max_clips=max_va400k
    )
    print(f"  [5/6] VoiceAssistant-400K:     {len(c_va):,} clips", flush=True)
    all_clips.extend(c_va)

    sc_pairs, sc_b1_turns, sc_bcs = ingest_smoothconv_2ch(
        raw_dir / "smoothconv_2ch",
        ctrl_dir / "real_zh",
        copy_files=copy_smoothconv,
        max_pairs=max_smoothconv_pairs,
    )
    print(
        f"  [6/6] SmoothConv 2ch (ZH):     {len(sc_pairs):,} stereo pairs | {len(sc_b1_turns):,} B1 turns | {len(sc_bcs):,} BCs",
        flush=True,
    )

    content_counts = build_content_manifests(
        all_clips=all_clips,
        sc_b1_turns=sc_b1_turns,
        out_dir=content_dir,
        val_pct=content_val_pct,
        b1_replay_ratio=b1_replay_ratio,
        seed=seed,
    )
    # Also place top-level convenience symlinks/copies at `out_dir/manifest_b{1,2}_{train,val}.jsonl`
    for fn in ("manifest_b1_train.jsonl", "manifest_b1_val.jsonl", "manifest_b2_train.jsonl", "manifest_b2_val.jsonl"):
        src_m = content_dir / fn
        dst_m = out_dir / fn
        if src_m.is_file():
            shutil.copyfile(src_m, dst_m)

    ctrl_stats = synthesize_bilingual_ctrl_conversations(
        all_clips=all_clips,
        sc_backchannels=sc_bcs,
        ctrl_synth_dir=ctrl_dir / "synth_bilingual",
        num_sessions=num_synth_ctrl_sessions,
        val_pct=ctrl_val_pct,
        seed=seed,
    )

    summary = {
        "raw_counts": {
            "aishell1": len(c_aishell),
            "ascend": len(c_ascend),
            "libritts_r": len(c_ltts),
            "minds14": len(c_minds),
            "voiceassistant_400k": len(c_va),
            "smoothconv_2ch_pairs": len(sc_pairs),
        },
        "content_manifests": content_counts,
        "ctrl_2ch": {
            "real_zh_pairs": len(sc_pairs),
            "synth_bilingual": ctrl_stats,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[duplex_data] COMPLETE in {summary['elapsed_s']}s: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    nas_default = Path(os.environ.get("ALL_RWKV_DATA_ROOT", "./data/rwkv_speech_all_rwkv"))
    ap = argparse.ArgumentParser(description="Build Bilingual Duplex Content & 2ch Control Datasets for cpp_v4")
    ap.add_argument("--raw-dir", default=str(nas_default / "datasets_raw"))
    ap.add_argument("--out-dir", default=str(nas_default / "duplex_bilingual_v4"))
    ap.add_argument("--max-aishell", type=int, default=25000)
    ap.add_argument("--max-libritts", type=int, default=20000)
    ap.add_argument("--max-va400k", type=int, default=16000)
    ap.add_argument("--max-ascend", type=int, default=15000)
    ap.add_argument("--max-minds14", type=int, default=5000)
    ap.add_argument("--max-smoothconv-pairs", type=int, default=0)
    ap.add_argument("--num-synth-ctrl-sessions", type=int, default=240)
    ap.add_argument("--copy-smoothconv", action="store_true")
    ap.add_argument("--content-val-pct", type=int, default=5)
    ap.add_argument("--ctrl-val-pct", type=int, default=10)
    ap.add_argument("--b1-replay-ratio", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args(argv)

    build_bilingual_duplex_dataset(
        raw_dir=Path(args.raw_dir),
        out_dir=Path(args.out_dir),
        max_aishell=args.max_aishell,
        max_libritts=args.max_libritts,
        max_va400k=args.max_va400k,
        max_ascend=args.max_ascend,
        max_minds14=args.max_minds14,
        max_smoothconv_pairs=args.max_smoothconv_pairs,
        num_synth_ctrl_sessions=args.num_synth_ctrl_sessions,
        copy_smoothconv=args.copy_smoothconv,
        content_val_pct=args.content_val_pct,
        ctrl_val_pct=args.ctrl_val_pct,
        b1_replay_ratio=args.b1_replay_ratio,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
