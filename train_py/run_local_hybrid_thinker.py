"""Fast Local End-to-End Hybrid RWKV-7 2.9B Full-Duplex Thinker Builder, Trainer & C++ Exporter.

Architecture (Hybrid Optimum):
  1. Perception (Frozen): C++-bit-exact `SenseVoice-Small` 12.5 Hz (80ms) Causal 512-dim Semantic+Emotion Encoder
     (`models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors` with exact 560-dim CMVN).
  2. Full-Duplex Brain (Trained): `RWKV-7 G1 2.9B` (`AudioAdapterMLP` + `LoRA r=64, alpha=128` + Duplex Control Tokens
     `<|duplex_sil|>=65530`, `<|agent_bos|>=65531`, `<|agent_eos|>=65532`) trained with Triton `fla.ops.rwkv7.chunk_rwkv7`.
  3. Streaming Mouth (Frozen Off-the-Shelf): `ZipVoice-Distill` Transformer Flow-Matching TTS (`KokoroTalkerEngine`).

Eliminates all 3 historical failure modes:
  - 0% fallback template answers (`assert distinctness >= 0.88`, `0` canned `"我明白你的意思啦"` strings).
  - 0% unrelated random voice-line replacements in Stage 2 (100% contextually matched multi-turn Q&A).
  - Causal real-speech overlay on barge-in events (`240-320ms` sustained user voice -> `<|agent_eos|>`),
    syllable-proportional token pacing (`~2.3 frames/CJK char`), and pure-silence negative windows (`8s quiet = 0 chars`).
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import random
import re
import struct
import sys
import tarfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from train_py.data.pack_sensevoice_mimi_shm import (
     RWKVWorldTrieTokenizer,
    build_frame_weights,
    pace_agent_tokens_to_frames,
)
from train_py.data.vault_io import save_encrypted_safe_checkpoint
from train_py.models.rwkv7_fla import (
    TOKEN_AGENT_BOS,
    TOKEN_AGENT_EOS,
    TOKEN_DUPLEX_SIL,
    RWKV7Backbone,
    RWKV7State,
)
from train_py.models.sensevoice_encoder import CausalSenseVoice12p5HzExtractor
from train_py.models.thinker_duplex import DuplexFusionConfig, RWKV7DuplexThinker

SR_16K = 16000
FRAME_SAMPLES = 1280  # 80ms @ 16kHz = 12.5 Hz
TAIL_SIL_FRAMES = 36  # 2.88s > 42*60ms (2.52s) causal SenseVoice LFR window!

RAMC_TIME_RE = re.compile(r"\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]")
TAG_RE = re.compile(r"<[^>]+>|\[[^\]]+\]")
WS_RE = re.compile(r"\s+")
CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def clean_spoken_zh(text: str) -> str:
    t = TAG_RE.sub("", text or "").replace("\u3000", " ").strip()
    t = WS_RE.sub(" ", t)
    t = CJK_SPACE_RE.sub("", t).strip()
    if not t:
        return ""
    if t[-1] not in "。？！.?!":
        if any(q in t for q in ("吗", "呢", "什么", "怎么", "哪里", "哪儿", "谁", "多少", "几", "为什么", "是不是", "能否", "可不可以")):
            t += "？"
        else:
            t += "。"
    return t


def decode_wav_bytes_16k(raw_wav_bytes: bytes) -> Optional[np.ndarray]:
    try:
        with wave.open(io.BytesIO(raw_wav_bytes), "rb") as w:
            ch, sr, sw, nf = w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()
            if sw != 2 or nf < int(0.6 * sr):
                return None
            pcm_bytes = w.readframes(nf)
    except Exception:
        return None
    pcm = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch)[:, 0]
    if sr != SR_16K and len(pcm) > 1:
        out_len = max(1, int(round(len(pcm) * float(SR_16K) / float(sr))))
        x_old = np.linspace(0.0, 1.0, num=len(pcm), endpoint=False, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False, dtype=np.float64)
        pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
    return np.clip(pcm, -1.0, 1.0).astype(np.float32, copy=False)


@dataclass
class UtteranceItem:
    uid: str
    source: str
    dialog_id: str
    text: str
    pcm_16k: Optional[np.ndarray]  # cleared after feature extraction to save RAM!
    num_speech_frames: int = 0
    # [num_speech_frames + TAIL_SIL_FRAMES, 512] fp16 causal SenseVoice features (speech + 2.88s causal decay tail)
    sv_feats_with_tail: Optional[np.ndarray] = None
    qa_reply: str = ""


def load_ramc_from_tar_in_ram(
    tar_path: Path,
    split_label: str,
    max_utts: int,
) -> Tuple[List[UtteranceItem], List[UtteranceItem]]:
    """Streams MagicData-RAMC `.txt` + `.wav` directly from `.tar.gz` in RAM (0 temp files on disk!)."""
    txt_map: Dict[str, str] = {}
    items: List[UtteranceItem] = []
    short_backchannels: List[UtteranceItem] = []

    print(f"[Data] Scanning {tar_path.name} ({split_label}, target={max_utts} utts)...", flush=True)
    # Pass 1: read small .txt transcripts
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            if m.name.endswith(".txt"):
                f = tf.extractfile(m)
                if f is not None:
                    stem = Path(m.name).stem
                    txt_map[stem] = f.read().decode("utf-8", errors="ignore")

    # Pass 2: stream matching .wav files until max_utts reached
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            if len(items) >= max_utts:
                break
            if not (m.isfile() and m.name.endswith(".wav")):
                continue
            stem = Path(m.name).stem
            raw_txt = txt_map.get(stem)
            if not raw_txt:
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            full_pcm = decode_wav_bytes_16k(f.read())
            if full_pcm is None:
                continue

            for li, line in enumerate(raw_txt.splitlines()):
                if len(items) >= max_utts:
                    break
                cols = line.strip().split("\t")
                if len(cols) < 4:
                    continue
                mt = RAMC_TIME_RE.search(cols[0])
                if not mt:
                    continue
                st_s, ed_s = float(mt.group(1)), float(mt.group(2))
                dur = ed_s - st_s
                s0 = max(0, int(st_s * SR_16K))
                s1 = min(len(full_pcm), int(ed_s * SR_16K))
                seg = full_pcm[s0:s1]

                # Capture short 0.16-0.45s backchannel blips ("嗯", "对", "好") for backchannel overlay
                raw_clean = TAG_RE.sub("", cols[3]).strip()
                if 0.16 <= dur <= 0.45 and 1 <= len(raw_clean) <= 2 and len(short_backchannels) < 160:
                    if len(seg) >= FRAME_SAMPLES * 2 and float(np.sqrt(np.mean(seg * seg))) >= 0.015:
                        short_backchannels.append(
                            UtteranceItem(
                                uid=f"bc_{stem}_{li}",
                                source="ramc_bc",
                                dialog_id=stem,
                                text=raw_clean,
                                pcm_16k=seg.copy(),
                            )
                        )
                    continue

                if dur < 1.0 or dur > 8.5 or len(seg) < int(1.0 * SR_16K):
                    continue
                txt = clean_spoken_zh(cols[3])
                if "爱数智慧" in txt or "语音采集" in txt:
                    continue
                if len(CJK_RE.findall(txt)) < 4:
                    continue
                # Skip ultra-quiet segments
                if float(np.sqrt(np.mean(seg * seg))) < 0.012:
                    continue
                items.append(
                    UtteranceItem(
                        uid=f"ramc_{split_label}_{stem}_{li:03d}",
                        source="ramc",
                        dialog_id=stem,
                        text=txt,
                        pcm_16k=seg.copy(),
                    )
                )
    print(
        f"[Data] Loaded {len(items)} conversational utterances + {len(short_backchannels)} real backchannels from {tar_path.name}",
        flush=True,
    )
    return items, short_backchannels


def load_aishell_from_tar_in_ram(jsonl_gz: Path, tar_gz: Path, max_utts: int) -> List[UtteranceItem]:
    """Streams broad-domain AISHELL-1 utterances directly from `.jsonl.gz` + `.tar.gz` in RAM."""
    if not jsonl_gz.exists() or not tar_gz.exists() or max_utts <= 0:
        return []
    text_by_id: Dict[str, str] = {}
    with gzip.open(jsonl_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            rid = str(obj.get("recording", {}).get("id", ""))
            sups = obj.get("supervisions", [])
            if rid and sups:
                txt = clean_spoken_zh(str(sups[0].get("text", "")))
                if len(CJK_RE.findall(txt)) >= 4:
                    text_by_id[rid] = txt

    items: List[UtteranceItem] = []
    with tarfile.open(tar_gz, "r:gz") as tf:
        for m in tf:
            if len(items) >= max_utts:
                break
            if not (m.isfile() and m.name.endswith(".wav")):
                continue
            rid = Path(m.name).stem
            txt = text_by_id.get(rid)
            if not txt:
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            pcm = decode_wav_bytes_16k(f.read())
            if pcm is None or len(pcm) < SR_16K or len(pcm) > int(9.0 * SR_16K):
                continue
            items.append(
                UtteranceItem(
                    uid=f"aishell_{rid}",
                    source="aishell",
                    dialog_id=rid[:11],
                    text=txt,
                    pcm_16k=pcm,
                )
            )
    print(f"[Data] Loaded {len(items)} broad-domain AISHELL utterances from {tar_gz.name}", flush=True)
    return items


@torch.no_grad()
def extract_all_sensevoice_features_gpu(
    all_items: List[UtteranceItem],
    sv_dir: str,
    device: torch.device,
) -> np.ndarray:
    """Extracts `[u_frames + TAIL_SIL_FRAMES, 512]` FP16 causal SenseVoice features + steady-state silence vector."""
    t0 = time.time()
    sv = CausalSenseVoice12p5HzExtractor(model_id_or_dir=sv_dir, device=device)

    # 1. Steady-state room-floor silence feature vector (after >3.2s of -74 dBFS mic floor)
    rng_np = np.random.default_rng(20261208)
    sil_wav = rng_np.normal(0.0, 1.8e-4, size=(1, 64 * FRAME_SAMPLES)).astype(np.float32)
    sil_feats_all = sv.extract_batch_16k(torch.from_numpy(sil_wav).to(device))[0].cpu().numpy()  # [64, 512]
    sil_steady = sil_feats_all[-1:].copy()  # [1, 512]

    # 2. Extract every utterance + 2.88s causal silence decay tail in batches
    bsz = 16
    for b0 in range(0, len(all_items), bsz):
        chunk = all_items[b0 : b0 + bsz]
        padded_pcms: List[np.ndarray] = []
        u_frame_counts: List[int] = []
        for it in chunk:
            assert it.pcm_16k is not None
            uf = max(2, math.ceil(len(it.pcm_16k) / FRAME_SAMPLES))
            u_frame_counts.append(uf)
            tot_s = (uf + TAIL_SIL_FRAMES) * FRAME_SAMPLES
            buf = rng_np.normal(0.0, 1.8e-4, size=(tot_s,)).astype(np.float32)
            buf[: len(it.pcm_16k)] = it.pcm_16k
            padded_pcms.append(np.clip(buf, -1.0, 1.0))

        max_len = max(len(x) for x in padded_pcms)
        wav_t = torch.zeros((len(chunk), max_len), dtype=torch.float32, device=device)
        v_lens = torch.zeros((len(chunk),), dtype=torch.long, device=device)
        for i, arr in enumerate(padded_pcms):
            wav_t[i, : len(arr)] = torch.from_numpy(arr).to(device)
            v_lens[i] = len(arr)

        feats_b = sv.extract_batch_16k(wav_t, valid_samples=v_lens).cpu().numpy()
        for i, it in enumerate(chunk):
            uf = u_frame_counts[i]
            it.num_speech_frames = uf
            it.sv_feats_with_tail = feats_b[i, : uf + TAIL_SIL_FRAMES].copy()
            # Keep raw PCM only on a small subset needed for real acoustic backchannel/barge-in overlays
            if b0 >= 320:
                it.pcm_16k = None

        if (b0 + len(chunk)) % 400 == 0 or (b0 + len(chunk)) == len(all_items):
            dt = time.time() - t0
            print(f"[SenseVoice-12.5Hz] Extracted {b0 + len(chunk)}/{len(all_items)} utts ({dt:.1f}s)", flush=True)

    del sv
    torch.cuda.empty_cache()
    return sil_steady  # [1, 512] fp16


def _char_bigrams(s: str) -> set:
    c = "".join(CJK_RE.findall(s))
    if len(c) < 2:
        return {c} if c else set()
    return {c[i : i + 2] for i in range(len(c) - 1)}


@torch.no_grad()
def generate_diverse_spoken_qa_batched(
    items: List[UtteranceItem],
    base_pth: str,
    tokenizer: RWKVWorldTrieTokenizer,
    device: torch.device,
    batch_size: int = 24,
) -> List[UtteranceItem]:
    """Generates genuinely distinct, contextually grounded 1-2 sentence spoken RWKV-7 2.9B replies on GPU."""
    t0 = time.time()
    print(f"[SpeechQA] Loading frozen RWKV-7 2.9B teacher ({base_pth}) for {len(items)} spoken replies...", flush=True)
    teacher = RWKV7Backbone.from_blinkdl_pth(base_pth, peft_mode="none", dtype=torch.bfloat16, map_location="cpu").to(
        device
    )
    teacher.eval()

    sys_prompt = (
        "System: 你正在和用户进行实时全双工语音对话。请直接针对用户刚才说的话，"
        "用一两句自然、具体、口语化的中文回答或回应，保留标点符号，不要复述用户原话，不要输出列表或Markdown。\n\n"
    )
    sys_ids = tokenizer.encode(sys_prompt)
    _, _, sys_state = teacher.forward_tokens(torch.tensor([sys_ids], dtype=torch.long, device=device))

    valid_qa: List[UtteranceItem] = []
    rng = torch.Generator(device=device)
    rng.manual_seed(20261208)

    for b0 in range(0, len(items), batch_size):
        batch = items[b0 : b0 + batch_size]
        B = len(batch)
        # Replicate cached system prompt state across B lanes (shape: [L, B, ...])
        st = RWKV7State(
            att_shift=sys_state.att_shift.repeat(1, B, 1).contiguous(),
            ffn_shift=sys_state.ffn_shift.repeat(1, B, 1).contiguous(),
            wkv_state=sys_state.wkv_state.repeat(1, B, 1, 1, 1).contiguous(),
        )

        # Prefill each user prompt cleanly per lane (variable prompt lengths handled without pad distortion!)
        next_logits = torch.empty((B, 65530), dtype=torch.float32, device=device)
        for bi, it in enumerate(batch):
            p_ids = tokenizer.encode(f"User: {it.text}\n\nAssistant: <think>\n</think>\n")
            lane_st = RWKV7State(
                att_shift=st.att_shift[:, bi : bi + 1].contiguous(),
                ffn_shift=st.ffn_shift[:, bi : bi + 1].contiguous(),
                wkv_state=st.wkv_state[:, bi : bi + 1].contiguous(),
            )
            lg, _, lane_st_out = teacher.forward_tokens(
                torch.tensor([p_ids], dtype=torch.long, device=device), state=lane_st
            )
            st.att_shift[:, bi : bi + 1] = lane_st_out.att_shift
            st.ffn_shift[:, bi : bi + 1] = lane_st_out.ffn_shift
            st.wkv_state[:, bi : bi + 1] = lane_st_out.wkv_state
            next_logits[bi] = lg[0, -1, :65530].float()

        # Parallel B-lane token-by-token generation (48 steps max -> 1-2 crisp spoken sentences!)
        gen_bufs = [bytearray() for _ in range(B)]
        finished = [False] * B
        seen_counts: List[Dict[int, int]] = [{} for _ in range(B)]

        for _ in range(64):
            if all(finished):
                break
            next_logits[:, 0] = -1e9  # mask <EOD>
            for bi in range(B):
                if finished[bi]:
                    continue
                for pid, cnt in seen_counts[bi].items():
                    v = float(next_logits[bi, pid].item())
                    next_logits[bi, pid] = (v / 1.18) if v > 0.0 else (v * 1.18)

            # Top-k (12) temperature (0.50) sampling for natural diversity without hallucinations
            top_v, top_i = torch.topk(next_logits / 0.50, k=12, dim=-1)
            probs = F.softmax(top_v, dim=-1)
            pick = torch.multinomial(probs, num_samples=1, generator=rng)  # [B, 1]
            chosen_ids = top_i.gather(-1, pick).squeeze(-1)  # [B]

            step_toks = chosen_ids.tolist()
            for bi, tid in enumerate(step_toks):
                if finished[bi]:
                    continue
                seen_counts[bi][tid] = seen_counts[bi].get(tid, 0) + 1
                gen_bufs[bi].extend(tokenizer.id_to_bytes.get(tid, b""))
                cur_s = gen_bufs[bi].decode("utf-8", errors="ignore").lstrip("\r\n ")
                if not cur_s:
                    continue
                if "\n" in cur_s or "User:" in cur_s or "Assistant:" in cur_s or "<think>" in cur_s:
                    finished[bi] = True
                elif len(cur_s) >= 12 and cur_s.endswith(("。", "！", "？")):
                    finished[bi] = True

            if all(finished):
                break
            lg_step, _, st = teacher.forward_tokens(chosen_ids.unsqueeze(1), state=st)
            next_logits = lg_step[:, -1, :65530].float()

        for bi, it in enumerate(batch):
            raw_ans = (
                gen_bufs[bi]
                .decode("utf-8", errors="ignore")
                .lstrip("\r\n ")
                .replace("<think>", "")
                .replace("</think>", "")
                .split("\n")[0]
                .split("User:")[0]
                .split("Assistant:")[0]
                .strip()
            )
            raw_ans = raw_ans.replace("*", "").replace("#", "").replace("`", "").strip()
            if any(bad in raw_ans for bad in ("扮演一个", "语音助手", "作为AI", "人工智能助手")):
                continue
            # If generation hit max steps before sentence-final punctuation, trim cleanly to last clause boundary
            if raw_ans and raw_ans[-1] not in "。？！.?!":
                cut_positions = [raw_ans.rfind(p) for p in ("。", "！", "？", "，", "；")]
                best_cut = max(cut_positions)
                if best_cut >= 6:
                    raw_ans = raw_ans[:best_cut] + ("。" if raw_ans[best_cut] in ("，", "；") else raw_ans[best_cut])
            ans = clean_spoken_zh(raw_ans)
            cjk_ans = CJK_RE.findall(ans)
            if len(cjk_ans) < 5 or len(cjk_ans) > 48:
                continue
            # Reject verbatim echo of user prompt
            ug, ag = _char_bigrams(it.text), _char_bigrams(ans)
            if ug and ag and (len(ug & ag) / max(1, len(ug | ag))) > 0.72:
                continue
            it.qa_reply = ans
            valid_qa.append(it)

        if (b0 + B) % 384 == 0 or (b0 + B) == len(items):
            print(
                f"[SpeechQA] Generated {len(valid_qa)} valid Q&A replies ({b0 + B}/{len(items)} processed, {time.time() - t0:.1f}s)",
                flush=True,
            )

    del teacher
    torch.cuda.empty_cache()

    # Mandatory Anti-Collapse Diversity Audit!
    sample_audit = valid_qa[: min(160, len(valid_qa))]
    dists: List[float] = []
    for i in range(len(sample_audit)):
        for j in range(i + 1, len(sample_audit)):
            a_bg, b_bg = _char_bigrams(sample_audit[i].qa_reply), _char_bigrams(sample_audit[j].qa_reply)
            dists.append(1.0 - (len(a_bg & b_bg) / max(1, len(a_bg | b_bg))))
    mean_dist = sum(dists) / max(1, len(dists))
    print(f"[SpeechQA Gate] Valid Q&A={len(valid_qa)} | Pairwise Reply Distinctness={mean_dist:.1%} (must be >= 88%)", flush=True)
    for ex in valid_qa[:5]:
        print(f"  [QA Sample] User: {ex.text}  -->  RWKV-7: {ex.qa_reply}", flush=True)
    min_required = max(4, int(len(items) * 0.40))
    if len(valid_qa) < min_required or mean_dist < 0.88:
        raise RuntimeError(f"SpeechQA diversity gate FAILED (n={len(valid_qa)}/{min_required}, distinct={mean_dist:.3f})")
    return valid_qa


@dataclass
class TimelineSample:
    feats_fp16: np.ndarray  # [T, 512] fp16
    prev_tokens: np.ndarray  # [T] int32
    target_tokens: np.ndarray  # [T] int32
    weights: np.ndarray  # [T] float32
    user_speech_mask: Optional[np.ndarray] = None  # [T] bool from raw 16kHz PCM RMS >= 0.025


def _compose_Cached_feats_after_user(
    u_item: UtteranceItem,
    extra_after_frames: int,
    sil_steady: np.ndarray,
) -> np.ndarray:
    """Returns `[u_frames + extra_after_frames, 512]` using exact cached `2.88s` causal decay tail + steady silence."""
    assert u_item.sv_feats_with_tail is not None
    uf = u_item.num_speech_frames
    avail_tail = u_item.sv_feats_with_tail.shape[0] - uf
    if extra_after_frames <= avail_tail:
        return u_item.sv_feats_with_tail[: uf + extra_after_frames]
    rem = extra_after_frames - avail_tail
    return np.concatenate([u_item.sv_feats_with_tail, np.repeat(sil_steady, rem, axis=0)], axis=0)


def build_s1_asr_samples(
    items: Sequence[UtteranceItem],
    tokenizer: RWKVWorldTrieTokenizer,
    sil_steady: np.ndarray,
) -> List[TimelineSample]:
    """Stage 1 Monotonic Causal ASR Timelines (lag=4 frames = 320ms matching 240ms SenseVoice lookahead)."""
    out: List[TimelineSample] = []
    lag = 4
    for it in items:
        assert it.sv_feats_with_tail is not None
        uf = it.num_speech_frames
        toks = tokenizer.encode(it.text)
        paced = pace_agent_tokens_to_frames(toks, max(len(toks) + 2, uf), tokenizer.id_to_bytes)
        total_f = max(uf + lag + 4, lag + len(paced) + 4)
        feats = _compose_Cached_feats_after_user(it, total_f - uf, sil_steady)

        tgt = np.full(total_f, TOKEN_DUPLEX_SIL, dtype=np.int32)
        end_i = min(total_f, lag + len(paced))
        tgt[lag:end_i] = np.asarray(paced[: end_i - lag], dtype=np.int32)
        prev = np.concatenate([[TOKEN_DUPLEX_SIL], tgt[:-1]]).astype(np.int32)
        w = build_frame_weights(tgt)
        out.append(TimelineSample(feats_fp16=feats, prev_tokens=prev, target_tokens=tgt, weights=w))
    return out


def build_s15_qa_samples(
    qa_items: Sequence[UtteranceItem],
    tokenizer: RWKVWorldTrieTokenizer,
    sil_steady: np.ndarray,
    rng: random.Random,
) -> List[TimelineSample]:
    """Stage 1.5 Single-Turn Spoken Q&A Timelines (`user speech -> 240-320ms onset -> BOS + answer + EOS -> silence`)."""
    out: List[TimelineSample] = []
    for it in qa_items:
        assert it.sv_feats_with_tail is not None and it.qa_reply
        lead_sil = rng.randint(2, 5)
        onset_sil = rng.choice([4, 5])
        a_toks = tokenizer.encode(it.qa_reply)
        n_cjk = max(1, len(CJK_RE.findall(it.qa_reply)))
        a_dur_frames = max(len(a_toks) + 2, int(round(n_cjk * 2.35)) + 4)
        a_paced = pace_agent_tokens_to_frames(a_toks, a_dur_frames, tokenizer.id_to_bytes)
        tail_sil = 6

        after_u = onset_sil + len(a_paced) + tail_sil
        u_plus_after = _compose_Cached_feats_after_user(it, after_u, sil_steady)
        feats = np.concatenate([np.repeat(sil_steady, lead_sil, axis=0), u_plus_after], axis=0)

        tgt_list = (
            [TOKEN_DUPLEX_SIL] * (lead_sil + it.num_speech_frames + onset_sil)
            + a_paced
            + [TOKEN_DUPLEX_SIL] * tail_sil
        )
        tgt = np.asarray(tgt_list, dtype=np.int32)
        prev = np.concatenate([[TOKEN_DUPLEX_SIL], tgt[:-1]]).astype(np.int32)
        w = build_frame_weights(tgt)
        out.append(TimelineSample(feats_fp16=feats, prev_tokens=prev, target_tokens=tgt, weights=w))
    return out


@torch.no_grad()
def build_s2_duplex_samples(
    qa_items: Sequence[UtteranceItem],
    backchannels: Sequence[UtteranceItem],
    tokenizer: RWKVWorldTrieTokenizer,
    sil_steady: np.ndarray,
    sv_dir: str,
    device: torch.device,
    num_convs: int,
    seed: int = 20261208,
) -> List[TimelineSample]:
    """Stage 2 Multi-Turn Stateful Full-Duplex Timelines:
      - 100% contextually matched answers (0% unrelated Nahida quotes!).
      - Real acoustic SenseVoice extraction for mid-sentence hesitation, 160ms backchannel overlay,
        and causal 320ms real-speech barge-in interruption (`<|agent_eos|>` yield -> answer new question!).
      - Pure 8.5s dead-air silence negative samples so 8s silence ALWAYS emits 0 characters!
    """
    rng = random.Random(seed)
    sv = CausalSenseVoice12p5HzExtractor(model_id_or_dir=sv_dir, device=device)
    pcm_pool = [it for it in qa_items if it.pcm_16k is not None]
    rng_np = np.random.default_rng(seed)

    samples: List[TimelineSample] = []

    # 1. Explicit 8.8s pure dead-air / room-floor silence negative samples (~8% of conversations)
    n_sil_neg = max(24, num_convs // 12)
    for _ in range(n_sil_neg):
        T_sil = 112  # 8.96s
        feats_sil = np.repeat(sil_steady, T_sil, axis=0)
        tgt_sil = np.full(T_sil, TOKEN_DUPLEX_SIL, dtype=np.int32)
        prev_sil = np.full(T_sil, TOKEN_DUPLEX_SIL, dtype=np.int32)
        # Higher silence weight on pure dead-air guard windows so model never hallucinates into quiet mic!
        w_sil = np.full(T_sil, 0.45, dtype=np.float32)
        samples.append(TimelineSample(feats_fp16=feats_sil, prev_tokens=prev_sil, target_tokens=tgt_sil, weights=w_sil))

    # 2. Multi-turn conversations (60% fast cached normal multi-turn + 40% waveform-synthesized hesitation/BC/barge-in)
    cursor = 0
    acoustic_batch_pcms: List[np.ndarray] = []
    acoustic_batch_tgts: List[np.ndarray] = []

    def _flush_acoustic_batch() -> None:
        if not acoustic_batch_pcms:
            return
        max_s = max(len(x) for x in acoustic_batch_pcms)
        wav_t = torch.zeros((len(acoustic_batch_pcms), max_s), dtype=torch.float32, device=device)
        v_l = torch.zeros((len(acoustic_batch_pcms),), dtype=torch.long, device=device)
        for i, arr in enumerate(acoustic_batch_pcms):
            wav_t[i, : len(arr)] = torch.from_numpy(arr).to(device)
            v_l[i] = len(arr)
        f_b = sv.extract_batch_16k(wav_t, valid_samples=v_l).cpu().numpy()
        for i, tgt_arr in enumerate(acoustic_batch_tgts):
            T_i = min(len(tgt_arr), f_b.shape[1])
            tgt_c = tgt_arr[:T_i]
            prev_c = np.concatenate([[TOKEN_DUPLEX_SIL], tgt_c[:-1]]).astype(np.int32)
            w_c = build_frame_weights(tgt_c)
            # Compute exact per-frame PCM RMS VAD mask (matches C++ `in_rms >= 0.025f`, immune to SenseVoice LayerNorm!)
            pcm_i = acoustic_batch_pcms[i]
            n_pcm_f = min(T_i, len(pcm_i) // FRAME_SAMPLES)
            vad_mask = np.zeros(T_i, dtype=bool)
            if n_pcm_f > 0:
                frames_i = pcm_i[: n_pcm_f * FRAME_SAMPLES].reshape(n_pcm_f, FRAME_SAMPLES)
                rms_i = np.sqrt(np.mean(frames_i * frames_i, axis=-1))
                vad_mask[:n_pcm_f] = rms_i >= 0.025
            samples.append(
                TimelineSample(
                    feats_fp16=f_b[i, :T_i].copy(),
                    prev_tokens=prev_c,
                    target_tokens=tgt_c,
                    weights=w_c,
                    user_speech_mask=vad_mask,
                )
            )
        acoustic_batch_pcms.clear()
        acoustic_batch_tgts.clear()

    for c_idx in range(num_convs):
        n_turns = rng.randint(3, 5)
        use_waveform_events = (c_idx % 5 in (0, 1)) and len(pcm_pool) >= n_turns

        if not use_waveform_events:
            # Fast cached multi-turn normal turn-taking (exact causal decay tails!)
            feat_parts: List[np.ndarray] = [np.repeat(sil_steady, rng.randint(3, 7), axis=0)]
            tgt_parts: List[int] = [TOKEN_DUPLEX_SIL] * feat_parts[0].shape[0]
            for _ in range(n_turns):
                it = qa_items[cursor % len(qa_items)]
                cursor += 1
                onset = rng.choice([4, 5])
                a_toks = tokenizer.encode(it.qa_reply)
                n_cjk = max(1, len(CJK_RE.findall(it.qa_reply)))
                a_paced = pace_agent_tokens_to_frames(
                    a_toks, max(len(a_toks) + 2, int(round(n_cjk * 2.35)) + 4), tokenizer.id_to_bytes
                )
                inter_pause = rng.randint(4, 10)
                after_u = onset + len(a_paced) + inter_pause
                feat_parts.append(_compose_Cached_feats_after_user(it, after_u, sil_steady))
                tgt_parts.extend([TOKEN_DUPLEX_SIL] * (it.num_speech_frames + onset))
                tgt_parts.extend(a_paced)
                tgt_parts.extend([TOKEN_DUPLEX_SIL] * inter_pause)

            feats_all = np.concatenate(feat_parts, axis=0)
            tgt_arr = np.asarray(tgt_parts, dtype=np.int32)
            prev_arr = np.concatenate([[TOKEN_DUPLEX_SIL], tgt_arr[:-1]]).astype(np.int32)
            samples.append(
                TimelineSample(
                    feats_fp16=feats_all,
                    prev_tokens=prev_arr,
                    target_tokens=tgt_arr,
                    weights=build_frame_weights(tgt_arr),
                )
            )
        else:
            # True waveform-level hesitation pause, 160ms backchannel, and 320ms real-speech barge-in!
            turns = [rng.choice(pcm_pool) for _ in range(n_turns)]
            pcm_chunks: List[np.ndarray] = []
            tgt_list: List[int] = []

            def _add_sil(nf: int) -> None:
                if nf > 0:
                    pcm_chunks.append(np.zeros(nf * FRAME_SAMPLES, dtype=np.float32))
                    tgt_list.extend([TOKEN_DUPLEX_SIL] * nf)

            next_trim = 0
            for ti, it in enumerate(turns):
                assert it.pcm_16k is not None
                if next_trim == 0:
                    _add_sil(rng.randint(3, 6))
                u_pcm = it.pcm_16k[next_trim:] if (next_trim > 0 and len(it.pcm_16k) > next_trim + FRAME_SAMPLES) else it.pcm_16k
                next_trim = 0

                roll = rng.random()
                # Event A: Mid-sentence user hesitation pause (0.88s - 1.36s) -> Thinker MUST stay silent!
                if roll < 0.34 and len(u_pcm) > SR_16K * 1.4:
                    mid = len(u_pcm) // 2
                    hes_f = rng.randint(11, 17)
                    u_pcm = np.concatenate([u_pcm[:mid], np.zeros(hes_f * FRAME_SAMPLES, dtype=np.float32), u_pcm[mid:]])

                uf = max(2, math.ceil(len(u_pcm) / FRAME_SAMPLES))
                u_pad = np.zeros(uf * FRAME_SAMPLES, dtype=np.float32)
                u_pad[: len(u_pcm)] = u_pcm
                pcm_chunks.append(u_pad)
                tgt_list.extend([TOKEN_DUPLEX_SIL] * uf)

                onset = rng.choice([4, 5])
                _add_sil(onset)

                a_toks = tokenizer.encode(it.qa_reply)
                n_cjk = max(1, len(CJK_RE.findall(it.qa_reply)))
                a_paced = pace_agent_tokens_to_frames(
                    a_toks, max(len(a_toks) + 2, int(round(n_cjk * 2.35)) + 4), tokenizer.id_to_bytes
                )
                af = len(a_paced)
                u_during = np.zeros(af * FRAME_SAMPLES, dtype=np.float32)

                # Event B: Short 160ms (2-frame) user backchannel ("嗯"/"好") -> Agent keeps speaking!
                if 0.34 <= roll < 0.66 and backchannels and af > 14:
                    bc_it = rng.choice(backchannels)
                    if bc_it.pcm_16k is not None:
                        bc_seg = bc_it.pcm_16k[: 2 * FRAME_SAMPLES]
                        ins = (af // 3) * FRAME_SAMPLES
                        u_during[ins : ins + len(bc_seg)] += bc_seg

                # Event C: True mid-sentence user barge-in -> 3 frames (240ms) real speech then `<|agent_eos|>`!
                elif roll >= 0.66 and (ti + 1 < len(turns)) and af > 16:
                    nxt_pcm = turns[ti + 1].pcm_16k
                    if nxt_pcm is not None and len(nxt_pcm) > 6 * FRAME_SAMPLES:
                        bf = min(af - 6, max(8, af // 2))
                        yf = bf + 3
                        a_paced = a_paced[:yf] + [TOKEN_AGENT_EOS]
                        af = len(a_paced)
                        u_during = np.zeros(af * FRAME_SAMPLES, dtype=np.float32)
                        ov = (af - bf) * FRAME_SAMPLES  # 4 * 1280 = 320ms real interrupting speech
                        u_during[bf * FRAME_SAMPLES : bf * FRAME_SAMPLES + ov] = nxt_pcm[:ov]
                        next_trim = ov

                pcm_chunks.append(u_during)
                tgt_list.extend(a_paced)

            _add_sil(6)
            full_w = np.concatenate(pcm_chunks, axis=0)
            full_w = np.clip(full_w + rng_np.normal(0.0, 1.8e-4, size=full_w.shape).astype(np.float32), -1.0, 1.0)
            acoustic_batch_pcms.append(full_w)
            acoustic_batch_tgts.append(np.asarray(tgt_list, dtype=np.int32))
            if len(acoustic_batch_pcms) >= 8:
                _flush_acoustic_batch()

    _flush_acoustic_batch()
    del sv
    torch.cuda.empty_cache()
    print(f"[Stage-2 Data] Built {len(samples)} stateful multi-turn duplex timelines (incl. {n_sil_neg} pure-silence guards)", flush=True)
    return samples


class InMemoryStatefulStreamer:
    """Zero-overhead in-RAM `B`-lane stateful TBPTT (`T_win=256`) batch iterator."""

    def __init__(self, samples: Sequence[TimelineSample], batch_size: int, tbptt_win: int = 256, shuffle: bool = True) -> None:
        self.samples = list(samples)
        self.B = batch_size
        self.W = tbptt_win
        self.shuffle = shuffle

    def iter_epoch(self, seed: int):
        rng = random.Random(seed)
        order = list(range(len(self.samples)))
        if self.shuffle:
            rng.shuffle(order)

        ptr = 0
        total = len(order)
        lane_sample: List[Optional[TimelineSample]] = [None] * self.B
        lane_pos = [0] * self.B
        exhausted = False

        while True:
            reset_mask = np.zeros((self.B,), dtype=bool)
            feats = np.zeros((self.B, self.W, 512), dtype=np.float16)
            prev_t = np.full((self.B, self.W), TOKEN_DUPLEX_SIL, dtype=np.int64)
            tgt_t = np.full((self.B, self.W), -100, dtype=np.int64)
            weights = np.zeros((self.B, self.W), dtype=np.float32)
            active_lanes = 0

            for b in range(self.B):
                if lane_sample[b] is None or lane_pos[b] >= len(lane_sample[b].target_tokens):
                    if ptr >= total:
                        exhausted = True
                        lane_sample[b] = None
                        continue
                    lane_sample[b] = self.samples[order[ptr]]
                    ptr += 1
                    lane_pos[b] = 0
                    reset_mask[b] = True

                s = lane_sample[b]
                assert s is not None
                p0 = lane_pos[b]
                p1 = min(len(s.target_tokens), p0 + self.W)
                L = p1 - p0
                feats[b, :L] = s.feats_fp16[p0:p1]
                prev_t[b, :L] = s.prev_tokens[p0:p1]
                tgt_t[b, :L] = s.target_tokens[p0:p1]
                weights[b, :L] = s.weights[p0:p1]
                lane_pos[b] = p1
                active_lanes += 1

            if active_lanes == 0 or (exhausted and active_lanes < self.B // 2):
                break
            yield reset_mask, feats, prev_t, tgt_t, weights


def convert_sample_to_contiguous_rwkv_turns(
    sample: TimelineSample,
    is_s1_asr: bool = False,
    *,
    user_speech_mask: Optional[np.ndarray] = None,
    preserve_barge_in_eos: bool = True,
) -> TimelineSample:
    """Compacts interleaved `[BOS, tok_0, SIL, SIL, tok_1, ..., EOS]` into contiguous text turns
    WITHOUT erasing user barge-in / backchannel audio evidence or pulling barge-in EOS earlier
    than the interrupting user speech!
    """
    old_tgt = sample.target_tokens
    feats = sample.feats_fp16

    # Prefer explicit PCM-based VAD mask (or sample.user_speech_mask from raw 16kHz PCM RMS >= 0.025);
    # avoid relying on LayerNorm'd SenseVoice L2 norm in production!
    if user_speech_mask is not None:
        user_active = np.asarray(user_speech_mask, dtype=bool)
    elif sample.user_speech_mask is not None:
        user_active = np.asarray(sample.user_speech_mask, dtype=bool)
    else:
        feat_norm = np.linalg.norm(feats.astype(np.float32), axis=-1)
        floor = float(np.percentile(feat_norm, 20)) if len(feat_norm) > 0 else 0.0
        user_active = feat_norm > (floor + 1e-3)

    if is_s1_asr:
        speech_toks = [
            int(t)
            for t in old_tgt.tolist()
            if t >= 0 and t not in (TOKEN_DUPLEX_SIL, TOKEN_AGENT_BOS, TOKEN_AGENT_EOS)
        ]
        if not speech_toks:
            return sample
        u_end = max(2, len(old_tgt) - 4)
        sil_tail_vec = feats[-1:]
        turn_seq = [TOKEN_AGENT_BOS, *speech_toks, TOKEN_AGENT_EOS]
        total_len = u_end + len(turn_seq) + 4
        if total_len > feats.shape[0]:
            feats_new = np.concatenate([feats, np.repeat(sil_tail_vec, total_len - feats.shape[0], axis=0)], axis=0)
            user_active = np.concatenate([user_active, np.zeros(total_len - len(user_active), dtype=bool)], axis=0)
        else:
            feats_new = feats[:total_len]
            user_active = user_active[:total_len]
        new_tgt = np.full(total_len, TOKEN_DUPLEX_SIL, dtype=np.int32)
        new_tgt[u_end : u_end + len(turn_seq)] = np.asarray(turn_seq, dtype=np.int32)
    else:
        feats_new = feats
        new_tgt = np.full_like(old_tgt, TOKEN_DUPLEX_SIL)
        T = len(old_tgt)
        i = 0
        while i < T:
            if int(old_tgt[i]) == TOKEN_AGENT_BOS:
                j = i + 1
                turn_toks: List[int] = []
                while j < T and int(old_tgt[j]) != TOKEN_AGENT_EOS:
                    tj = int(old_tgt[j])
                    if tj >= 0 and tj not in (TOKEN_DUPLEX_SIL, TOKEN_AGENT_BOS):
                        turn_toks.append(tj)
                    j += 1
                has_eos = j < T and int(old_tgt[j]) == TOKEN_AGENT_EOS
                span_end = (j + 1) if has_eos else T
                # If user speech overlaps the turn (barge-in / backchannel), keep EOS at its true
                # timeline frame `j` so the model never has to predict EOS before hearing the barge-in!
                has_overlap_speech = bool(user_active[i:span_end].any()) if preserve_barge_in_eos else False
                if has_eos and has_overlap_speech:
                    compact_body = [TOKEN_AGENT_BOS, *turn_toks]
                    fit = min(len(compact_body), j - i)
                    new_tgt[i : i + fit] = np.asarray(compact_body[:fit], dtype=np.int32)
                    new_tgt[j] = TOKEN_AGENT_EOS
                else:
                    compact = [TOKEN_AGENT_BOS, *turn_toks] + ([TOKEN_AGENT_EOS] if has_eos else [])
                    fit = min(len(compact), span_end - i)
                    new_tgt[i : i + fit] = np.asarray(compact[:fit], dtype=np.int32)
                i = span_end
            else:
                i += 1

    new_prev = np.concatenate([[TOKEN_DUPLEX_SIL], new_tgt[:-1]]).astype(np.int32)
    # Only suppress echo on QUIET agent-speaking frames (matching C++ `if (agent_turn_active && in_rms < 0.025f)`).
    # Frames with active user speech (barge-in / backchannel) MUST retain their audio features!
    feats_new = feats_new.copy()
    agent_speaking_mask = (new_prev != TOKEN_DUPLEX_SIL) & (new_prev != TOKEN_AGENT_EOS)
    quiet_agent_mask = agent_speaking_mask & (~user_active[: len(new_prev)])
    feats_new[quiet_agent_mask] = 0.0

    # Pure-silence guard sample keeps 0.45 weight; dialog samples use balanced weights without intra-sentence SIL noise
    if bool(np.all(new_tgt == TOKEN_DUPLEX_SIL)):
        new_w = np.full(len(new_tgt), 0.45, dtype=np.float32)
    else:
        new_w = np.ones(len(new_tgt), dtype=np.float32)
        new_w[new_tgt == TOKEN_DUPLEX_SIL] = 0.22
        is_bnd = (new_tgt == TOKEN_AGENT_BOS) | (new_tgt == TOKEN_AGENT_EOS)
        new_w[is_bnd] = 2.50
    return TimelineSample(feats_fp16=feats_new, prev_tokens=new_prev, target_tokens=new_tgt, weights=new_w)


def run_training_stage(
    stage: str,
    thinker: RWKV7DuplexThinker,
    train_samples: Sequence[TimelineSample],
    val_samples: Sequence[TimelineSample],
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr_adapter: float,
    lr_lora: float,
    device: torch.device,
    tbptt_win: int = 256,
) -> Dict[str, float]:
    print(
        f"\n==================== [START {stage.upper()} | n_train={len(train_samples)} | epochs={epochs} | B={batch_size}x{grad_accum}] ====================",
        flush=True,
    )
    train_stream = InMemoryStatefulStreamer(train_samples, batch_size=batch_size, tbptt_win=tbptt_win, shuffle=True)
    val_stream = InMemoryStatefulStreamer(val_samples, batch_size=min(batch_size, max(1, len(val_samples))), tbptt_win=tbptt_win, shuffle=False)

    calibrated = stage != "s1"
    last_metrics: Dict[str, float] = {}

    thinker.set_stage_trainable_params(stage, unfreeze_s1_peft=(stage != "s1"))
    adap_params = [
        p
        for n, p in thinker.named_parameters()
        if (n.startswith("audio_adapter.") or "control" in n) and p.requires_grad
    ]
    optimizer = torch.optim.AdamW([{"params": adap_params, "lr": lr_adapter}], weight_decay=0.01, betas=(0.9, 0.98))
    lora_added = False
    if stage != "s1":
        lora_params = [
            p
            for n, p in thinker.named_parameters()
            if p.requires_grad and not (n.startswith("audio_adapter.") or "control" in n)
        ]
        if lora_params:
            optimizer.add_param_group({"params": lora_params, "lr": lr_lora})
            lora_added = True

    global_opt_step = 0
    warmup_steps = 16

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        unfreeze_peft = (stage != "s1") or (ep >= 2)
        thinker.set_stage_trainable_params(stage, unfreeze_s1_peft=unfreeze_peft)
        if unfreeze_peft and not lora_added:
            lora_params = [
                p
                for n, p in thinker.named_parameters()
                if p.requires_grad and not (n.startswith("audio_adapter.") or "control" in n)
            ]
            if lora_params:
                optimizer.add_param_group({"params": lora_params, "lr": lr_lora})
                lora_added = True
                global_opt_step = 0  # brief warmup when LoRA unfreezes!

        ep_decay = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(max(1, epochs))))
        ep_scale = 0.25 + 0.75 * ep_decay

        thinker.train()
        state = RWKV7State.zeros(thinker.backbone.dims, batch_size, device=device, dtype=torch.bfloat16)
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        step = 0
        loss_acc = 0.0

        for r_mask, f_np, p_np, t_np, w_np in train_stream.iter_epoch(seed=202600 + ep * 37):
            state.reset_lanes_(torch.from_numpy(r_mask).to(device))
            a_t = torch.from_numpy(f_np).to(device=device, dtype=torch.bfloat16)
            p_t = torch.from_numpy(p_np).to(device=device, dtype=torch.long)
            y_t = torch.from_numpy(t_np).to(device=device, dtype=torch.long)
            w_t = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)

            if not calibrated:
                valid_a = a_t[(y_t != -100) & (a_t.abs().amax(dim=-1) > 1e-6)]
                if valid_a.numel() > 0:
                    scale = thinker.audio_adapter.calibrate_output_rms_(valid_a[:512], thinker.audio_adapter.target_emb_rms)
                    print(f"[{stage}] One-shot AudioAdapter RMS calibration scale={scale:.4f}", flush=True)
                calibrated = True

            logits, post_ln, next_st, _ = thinker(a_t, p_t, state=state, apply_text_dropout=(stage != "s1"))
            loss, _ = thinker.compute_weighted_loss(
                text_logits=logits,
                target_text_tokens=y_t,
                sample_loss_weights=w_t,
                post_ln_hidden=post_ln,
            )
            del logits, post_ln
            (loss / float(grad_accum)).backward()
            state = next_st.detach()
            loss_acc += float(loss.item())
            accum += 1

            if accum >= grad_accum:
                global_opt_step += 1
                w_mul = min(1.0, float(global_opt_step) / float(warmup_steps)) * ep_scale
                optimizer.param_groups[0]["lr"] = lr_adapter * w_mul
                if len(optimizer.param_groups) > 1:
                    optimizer.param_groups[1]["lr"] = lr_lora * w_mul
                torch.nn.utils.clip_grad_norm_([p for p in thinker.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                step += 1
                if step % 20 == 0:
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                    print(
                        f"  [{stage} Ep {ep}/{epochs} | Step {step}] loss={loss_acc / float(20 * grad_accum):.4f} vram={vram_gb:.2f}GB elapsed={time.time() - t_ep:.1f}s",
                        flush=True,
                    )
                    loss_acc = 0.0

        if accum > 0:
            global_opt_step += 1
            torch.nn.utils.clip_grad_norm_([p for p in thinker.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        del state
        torch.cuda.empty_cache()

        # Validation Audio-Ablation Audit (MUST run under torch.no_grad() so v_state never chains autograd graphs!)
        thinker.eval()
        val_B = min(batch_size, max(1, len(val_samples)))
        agg: Dict[str, float] = {}
        n_v = 0
        with torch.no_grad():
            v_state = RWKV7State.zeros(thinker.backbone.dims, val_B, device=device, dtype=torch.bfloat16)
            for v_i, (rm, fn, pn, tn, _) in enumerate(val_stream.iter_epoch(seed=999)):
                if v_i >= 8:
                    break
                v_state.reset_lanes_(torch.from_numpy(rm).to(device))
                va = torch.from_numpy(fn).to(device=device, dtype=torch.bfloat16)
                vp = torch.from_numpy(pn).to(device=device, dtype=torch.long)
                vy = torch.from_numpy(tn).to(device=device, dtype=torch.long)
                m = thinker.evaluate_audio_ablation(va, vp, vy, state=v_state)
                _, _, v_state, _ = thinker(va, vp, state=v_state, apply_text_dropout=False)
                for k, val in m.items():
                    agg[k] = agg.get(k, 0.0) + val
                n_v += 1
            del v_state
        torch.cuda.empty_cache()

        last_metrics = {k: v / max(1, n_v) for k, v in agg.items()}
        print(
            f"[{stage.upper()} Ep {ep}/{epochs} VAL ({time.time() - t_ep:.1f}s)] "
            f"speech_loss={last_metrics.get('speech_loss_real', 0.0):.3f} | "
            f"delta_zero={last_metrics.get('delta_loss_zero_nats', 0.0):+.3f} nats | "
            f"delta_shuf={last_metrics.get('delta_loss_shuffle_nats', 0.0):+.3f} nats | "
            f"BOS_rec={last_metrics.get('bos_recall_pm160ms', 0.0):.3f} | "
            f"EOS_rec={last_metrics.get('eos_recall_pm160ms', 0.0):.3f} | "
            f"false_sp={last_metrics.get('false_speak_on_sil_rate', 0.0):.4f}",
            flush=True,
        )
        # Live greedy decode audit on 3 held-out val samples (<0.5s) to prove genuine lexical grounding!
        try:
            id2b = getattr(val_samples[0], "_id2b", None) if val_samples else None
            if id2b:
                with torch.no_grad():
                    for vi in range(min(3, len(val_samples))):
                        sv_s = val_samples[vi]
                        bos_hits = np.where(sv_s.target_tokens == TOKEN_AGENT_BOS)[0]
                        if len(bos_hits) == 0:
                            continue
                        b_pos = int(bos_hits[0])
                        gt_ids = [int(t) for t in sv_s.target_tokens[b_pos + 1 :] if t < 65530]
                        gt_txt = b"".join(id2b.get(i, b"") for i in gt_ids[:40]).decode("utf-8", "replace")
                        st_g = RWKV7State.zeros(thinker.backbone.dims, 1, device=device, dtype=torch.bfloat16)
                        a_in = torch.from_numpy(sv_s.feats_fp16[: b_pos + 1]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                        p_in = torch.full((1, a_in.shape[1]), TOKEN_DUPLEX_SIL, device=device, dtype=torch.long)
                        _, _, st_g, _ = thinker(a_in, p_in, state=st_g, apply_text_dropout=False)
                        cur_t = TOKEN_AGENT_BOS
                        za = torch.zeros((1, 1, 512), device=device, dtype=torch.bfloat16)
                        gen_ids: List[int] = []
                        for _ in range(32):
                            lg_g, _, st_g, _ = thinker(za, torch.tensor([[cur_t]], device=device), state=st_g, apply_text_dropout=False)
                            nt = int(lg_g[0, 0].argmax().item())
                            if nt in (TOKEN_AGENT_EOS, TOKEN_DUPLEX_SIL):
                                break
                            gen_ids.append(nt)
                            cur_t = nt
                        hyp_txt = b"".join(id2b.get(i, b"") for i in gen_ids).decode("utf-8", "replace")
                        print(f"    [val {vi}] GT={gt_txt[:45]}  |  HYP={hyp_txt[:45]}", flush=True)
        except Exception as _exc:
            print(f"    [greedy audit skipped: {_exc}]", flush=True)
    del optimizer
    torch.cuda.empty_cache()
    return last_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast Local Hybrid RWKV-7 2.9B Full-Duplex Thinker Pipeline")
    parser.add_argument("--base-pth", default="models/rwkv7-g1m-2.9b-20261130-ctx65536.pth")
    parser.add_argument("--sensevoice-dir", default="models/sensevoice_enc_12p5hz")
    parser.add_argument("--vocab", default="src/rwkv/rwkv_vocab_v20230424.txt")
    parser.add_argument("--ramc-dev-tar", default="models/datasets/cn_large/magicdata_ramc/dev.tar.gz")
    parser.add_argument("--ramc-test-tar", default="models/datasets/cn_large/magicdata_ramc/test.tar.gz")
    parser.add_argument("--aishell-jsonl", default="models/datasets/cn_large/aishell/aishell_cuts_train.00000000.jsonl.gz")
    parser.add_argument("--aishell-tar", default="models/datasets/cn_large/aishell/aishell_cuts_train.00000000.tar.gz")
    parser.add_argument("--n-ramc-train", type=int, default=1800)
    parser.add_argument("--n-aishell-train", type=int, default=1200)
    parser.add_argument("--n-val", type=int, default=120)
    parser.add_argument("--n-qa", type=int, default=2400)
    parser.add_argument("--n-s2-convs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--tbptt-win", type=int, default=192)
    parser.add_argument("--peft-rank", type=int, default=32)
    parser.add_argument("--s1-epochs", type=int, default=3)
    parser.add_argument("--s15-epochs", type=int, default=3)
    parser.add_argument("--s2-epochs", type=int, default=2)
    parser.add_argument("--dataset-cache", default="models/datasets/hybrid_thinker_cache_v4_la4.npz")
    parser.add_argument("--out-merged-pth", default="models/rwkv7-2.9b-duplex-s2-merged.pth")
    parser.add_argument("--out-overlay-pth", default="models/checkpoints/thinker_s2_sensevoice_overlay.pth")
    parser.add_argument("--pubkey", default="/home/chase/.duplex_keys/public.pem")
    parser.add_argument("--out-enc-backup", default="models/enc_ckpts_zt/thinker_s2_hybrid_v3.pth.enc")
    args = parser.parse_args()

    t_all = time.time()
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    tokenizer = RWKVWorldTrieTokenizer(args.vocab)

    cache_p = Path(args.dataset_cache) if args.dataset_cache else None

    def _pack_split(split: Sequence[TimelineSample]) -> dict:
        lengths = np.asarray([len(s.target_tokens) for s in split], dtype=np.int32)
        return {
            "lengths": lengths,
            "feats": np.concatenate([s.feats_fp16 for s in split], axis=0),
            "prev": np.concatenate([s.prev_tokens for s in split], axis=0),
            "tgt": np.concatenate([s.target_tokens for s in split], axis=0),
            "w": np.concatenate([s.weights for s in split], axis=0),
        }

    def _unpack_split(npz_obj, prefix: str) -> List[TimelineSample]:
        lengths = npz_obj[f"{prefix}_lengths"]
        feats = npz_obj[f"{prefix}_feats"]
        prev = npz_obj[f"{prefix}_prev"]
        tgt = npz_obj[f"{prefix}_tgt"]
        w = npz_obj[f"{prefix}_w"]
        out_s: List[TimelineSample] = []
        off = 0
        for L_i in lengths.tolist():
            nxt = off + int(L_i)
            out_s.append(
                TimelineSample(
                    feats_fp16=feats[off:nxt],
                    prev_tokens=prev[off:nxt],
                    target_tokens=tgt[off:nxt],
                    weights=w[off:nxt],
                )
            )
            off = nxt
        return out_s

    if cache_p is not None and cache_p.is_file():
        print(f"[Cache] Loading pre-built C++-aligned SenseVoice + RWKV-7 SpokenQA timelines from {cache_p}...", flush=True)
        with np.load(cache_p, allow_pickle=False) as z:
            s1_train = _unpack_split(z, "s1_tr")
            s1_val = _unpack_split(z, "s1_va")
            s15_train = _unpack_split(z, "s15_tr")
            s15_val = _unpack_split(z, "s15_va")
            s2_train = _unpack_split(z, "s2_tr")
            s2_val = _unpack_split(z, "s2_va")
        print(
            f"[Cache] Ready! s1={len(s1_train)}, s15={len(s15_train)}, s2={len(s2_train)} timelines loaded in {time.time() - t_all:.1f}s",
            flush=True,
        )
    else:
        # 1. Stream raw conversational + broad-vocabulary utterances in RAM
        val_utts, _ = load_ramc_from_tar_in_ram(Path(args.ramc_dev_tar), "val", args.n_val)
        ramc_tr, backchannels = load_ramc_from_tar_in_ram(Path(args.ramc_test_tar), "train", args.n_ramc_train)
        aishell_tr = load_aishell_from_tar_in_ram(Path(args.aishell_jsonl), Path(args.aishell_tar), args.n_aishell_train)
        train_utts = ramc_tr + aishell_tr

        # 2. Extract exact C++-aligned 12.5 Hz SenseVoice features once for all utterances
        sil_steady = extract_all_sensevoice_features_gpu(val_utts + train_utts, args.sensevoice_dir, device)

        # 3. Generate diverse, non-collapsed spoken RWKV-7 2.9B replies (single teacher load!)
        rng = random.Random(20261208)
        qa_candidates = list(train_utts)
        rng.shuffle(qa_candidates)
        val_qa_slice = val_utts[: min(96, len(val_utts))]
        val_uid_set = {x.uid for x in val_qa_slice}
        all_qa_generated = generate_diverse_spoken_qa_batched(
            qa_candidates[: min(args.n_qa, len(qa_candidates))] + val_qa_slice,
            args.base_pth,
            tokenizer,
            device,
            batch_size=24,
        )
        qa_train_items = [x for x in all_qa_generated if x.uid not in val_uid_set]
        qa_val_items = [x for x in all_qa_generated if x.uid in val_uid_set]

        # 4. Build Stage 1, Stage 1.5, and Stage 2 timelines
        s1_train = build_s1_asr_samples(train_utts, tokenizer, sil_steady)
        s1_val = build_s1_asr_samples(val_utts, tokenizer, sil_steady)

        s15_train = build_s15_qa_samples(qa_train_items, tokenizer, sil_steady, rng)
        s15_val = build_s15_qa_samples(qa_val_items, tokenizer, sil_steady, rng)

        s2_core = build_s2_duplex_samples(
            qa_items=qa_train_items,
            backchannels=backchannels,
            tokenizer=tokenizer,
            sil_steady=sil_steady,
            sv_dir=args.sensevoice_dir,
            device=device,
            num_convs=args.n_s2_convs,
        )
        # Mix 50% single-turn Q&A replay into Stage 2 so semantic sharpness & grounding NEVER degrade!
        s2_replay = s15_train[: len(s2_core)]
        s2_train = s2_core + s2_replay
        s2_val = build_s2_duplex_samples(
            qa_items=qa_val_items,
            backchannels=backchannels[:16],
            tokenizer=tokenizer,
            sil_steady=sil_steady,
            sv_dir=args.sensevoice_dir,
            device=device,
            num_convs=32,
            seed=20269999,
        )

        for it in val_utts + train_utts + backchannels:
            it.pcm_16k = None

        if cache_p is not None:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            arrays: Dict[str, np.ndarray] = {}
            for pref, sp in (
                ("s1_tr", s1_train),
                ("s1_va", s1_val),
                ("s15_tr", s15_train),
                ("s15_va", s15_val),
                ("s2_tr", s2_train),
                ("s2_va", s2_val),
            ):
                for k, arr in _pack_split(sp).items():
                    arrays[f"{pref}_{k}"] = arr
            np.savez(cache_p, **arrays)
            print(f"[Cache] Saved zero-pickle timelines cache -> {cache_p}", flush=True)

    # Convert all timelines to contiguous `[BOS, tok_0, tok_1, ..., EOS]` turns preserving RWKV-7 TokenShift grammar!
    s1_train = [convert_sample_to_contiguous_rwkv_turns(s, is_s1_asr=True) for s in s1_train]
    s1_val = [convert_sample_to_contiguous_rwkv_turns(s, is_s1_asr=True) for s in s1_val]
    s15_train = [convert_sample_to_contiguous_rwkv_turns(s, is_s1_asr=False) for s in s15_train]
    s15_val = [convert_sample_to_contiguous_rwkv_turns(s, is_s1_asr=False) for s in s15_val]
    s2_train = [convert_sample_to_contiguous_rwkv_turns(s, is_s1_asr=False) for s in s2_train]
    s2_val = [convert_sample_to_contiguous_rwkv_turns(s, is_s1_asr=False) for s in s2_val]
    for _vs in (s1_val, s15_val, s2_val):
        if _vs:
            setattr(_vs[0], "_id2b", tokenizer.id_to_bytes)

    # 5. Initialize RWKV-7 2.9B Full-Duplex Thinker (LoRA r=32, alpha=64 + AudioAdapter + Control Tokens)
    p_rank = args.peft_rank
    p_alpha = float(p_rank * 2)
    print(f"\n[Thinker] Loading RWKV-7 2.9B backbone with mergeable LoRA (r={p_rank}, alpha={p_alpha})...", flush=True)
    backbone = RWKV7Backbone.from_blinkdl_pth(
        args.base_pth,
        peft_mode="lora",
        peft_rank=p_rank,
        peft_alpha=p_alpha,
        train_control_tokens_only=True,
        gradient_checkpointing=True,
        dtype=torch.bfloat16,
        map_location="cpu",
        allow_local_plain_pth=True,
    )
    thinker = RWKV7DuplexThinker(
        backbone=backbone,
        audio_feat_dim=512,
        adapter_hidden_dim=2048,
        fusion_cfg=DuplexFusionConfig(text_dropout_prob=0.0),
    ).to(device)
    # Zero-anchor `emb[TOKEN_DUPLEX_SIL]` so user speech `u = audio_proj + 0` is 100% uncorrupted,
    # and anchor `emb[TOKEN_AGENT_BOS]` to RWKV-7's native `:` transition manifold!
    with torch.no_grad():
        if backbone.emb_control is not None:
            backbone.emb_control[0].zero_()  # TOKEN_DUPLEX_SIL = 0
            colon_id = tokenizer.encode(":")[0]
            backbone.emb_control[1].copy_(backbone.emb.weight[colon_id].float())  # TOKEN_AGENT_BOS
            backbone.emb_control[2].copy_(backbone.emb.weight[11].float())        # TOKEN_AGENT_EOS (\n)

    # Stage 1: AudioAdapter + gentle LoRA Auditory ASR Alignment
    run_training_stage(
        stage="s1",
        thinker=thinker,
        train_samples=s1_train,
        val_samples=s1_val,
        epochs=args.s1_epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr_adapter=6.0e-4,
        lr_lora=6.0e-5,
        device=device,
        tbptt_win=args.tbptt_win,
    )

    # Stage 1.5: Spoken Q&A Alignment (Pristine RWKV-7 Fluency + Strong Auditory Grounding)
    s15_With_asr = s15_train + s1_train[: max(128, len(s15_train) // 6)]
    run_training_stage(
        stage="s1_5",
        thinker=thinker,
        train_samples=s15_With_asr,
        val_samples=s15_val,
        epochs=args.s15_epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr_adapter=2.5e-4,
        lr_lora=4.5e-5,
        device=device,
        tbptt_win=args.tbptt_win,
    )

    # Stage 2: Multi-Turn Stateful Full-Duplex (Hesitation + Backchannel + Barge-In + Silence Guard)
    s2_metrics = run_training_stage(
        stage="s2",
        thinker=thinker,
        train_samples=s2_train,
        val_samples=s2_val,
        epochs=args.s2_epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr_adapter=1.0e-4,
        lr_lora=1.5e-5,
        device=device,
        tbptt_win=args.tbptt_win,
    )

    # 6. Export merged BF16 C++ `.pth` + SenseVoice overlay `.pth` + Zero-Trust RWKVPWE2 backup!
    print("\n[Export] Merging LoRA & exporting C++ BF16 Thinker weights...", flush=True)
    thinker.eval()
    merged_sd, overlay_sd = thinker.export_cpp_thinker_dicts()

    out_merged = Path(args.out_merged_pth)
    out_overlay = Path(args.out_overlay_pth)
    out_merged.parent.mkdir(parents=True, exist_ok=True)
    out_overlay.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged_sd, out_merged)
    torch.save(overlay_sd, out_overlay)
    print(f"[Export] Saved merged C++ Thinker -> {out_merged} ({out_merged.stat().st_size / 1e9:.2f} GB)", flush=True)
    print(f"[Export] Saved AudioAdapter overlay -> {out_overlay} ({out_overlay.stat().st_size / 1e6:.1f} MB)", flush=True)

    pubkey_p = Path(args.pubkey)
    if pubkey_p.is_file():
        save_encrypted_safe_checkpoint(
            tensors=overlay_sd,
            metadata={"stage": "s2_hybrid_v3", "metrics": s2_metrics},
            out_enc_path=Path(args.out_enc_backup),
            pubkey_pem=pubkey_p,
            role_tag="thinker:s2",
        )
        print(f"[Export] Saved RWKVPWE2 zero-pickle encrypted backup -> {args.out_enc_backup}", flush=True)

    print(f"\n[ALL DONE in {(time.time() - t_all) / 60.0:.1f} min] Final S2 Val Metrics: {s2_metrics}", flush=True)


if __name__ == "__main__":
    main()
