#!/usr/bin/env python3
"""4-GPU Blackwell DDP Bilingual Teacher Synthesizer & LibriTTS-R 12Hz Tokenizer for Talker V4.

Runs across 4x Blackwell GPUs via `torchrun --standalone --nproc_per_node=4`:

  1. `--task teacher` (or `--task all`):
     Uses `Qwen3-TTS-12Hz-0.6B-Base` with studio reference audio / `speaker_init_embeds.pt` for all 8
     Anime characters (`march7th, furina, firefly, kafka, silverwolf, zhongli, danheng, aventurine`)
     to synthesize native-accent English + Mandarin-English Code-Switching 12Hz RVQ codes (`[T, 16]`)
     AND extract exact teacher pre-CodePredictor hidden states (`[T, D_teacher]` BF16) directly on GPU
     without waveform decoding overhead!
     Saves compact packed shards (`anime8_en_cs/shard_rank{rank:02d}_{idx:04d}.pt`).

  2. `--task libritts` (or `--task all`):
     Encodes `LibriTTS-R` 24kHz studio English parquet shards (`libritts_r/clean/*.parquet`) into
     12Hz 16-RVQ (`[T, 16]`) + ECAPA speaker embedding shards (`libritts_12hz/shard_*.pt`, exact same
     dictionary schema as `emilia_12hz/shard_*.pt`!) using `Qwen3-TTS` `speech_tokenizer` +
     `ecapa_speaker_encoder.pt` (or `Qwen3-TTS-12Hz-0.6B-Base` speaker encoder).
"""
from __future__ import annotations

import argparse
import datetime
import gc
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from safetensors import safe_open
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSSpeakerEncoderConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSSpeakerEncoder, mel_spectrogram
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel, VoiceClonePromptItem
from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer

SPEAKERS: Tuple[str, ...] = (
    "march7th",
    "furina",
    "firefly",
    "kafka",
    "silverwolf",
    "zhongli",
    "danheng",
    "aventurine",
)

DEFAULT_REF_PROMPTS_ZH: Dict[str, str] = {
    "march7th": "哈哈，你真是慧眼识英才。",
    "furina": "哼哼，意料之内的事情，没什么好惊讶的。",
    "firefly": "我…是向你隐瞒了一些事…",
    "kafka": "各位听说过罗浮吗？",
    "silverwolf": "真瘆人。这人身上没线索了。",
    "zhongli": "从前大约不是，今后或许会是。",
    "danheng": "看书…不算爱好，只是过去的习惯。",
    "aventurine": "我的价格，你花了多少钱买我？",
}

CLEAN_SPACE_RE = re.compile(r"\s+")
BAD_TEXT_RE = re.compile(
    r"(https?://|```|\{.*\}|<\|.*?\|>|<think|</think|<tool|User:|Assistant:|System:|www\.|\\n|__)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 1. Shared Audio / ECAPA / Parquet Helpers
# ---------------------------------------------------------------------------

def load_ecapa_encoder(pt_or_dir: str | Path, device: torch.device) -> Qwen3TTSSpeakerEncoder:
    """Loads Qwen3-TTS ECAPA speaker encoder from either `ecapa_speaker_encoder.pt` or `Qwen3-TTS-12Hz-0.6B-Base/`."""
    p = Path(pt_or_dir)
    if p.is_dir() and (p / "config.json").is_file() and (p / "model.safetensors").is_file():
        raw_cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        cfg = Qwen3TTSSpeakerEncoderConfig(**raw_cfg["speaker_encoder_config"])
        enc = Qwen3TTSSpeakerEncoder(cfg)
        sd: Dict[str, torch.Tensor] = {}
        with safe_open(str(p / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("speaker_encoder."):
                    sd[k[len("speaker_encoder.") :]] = f.get_tensor(k)
        enc.load_state_dict(sd, strict=True)
        return enc.to(device=device, dtype=torch.float32).eval()

    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    cfg = Qwen3TTSSpeakerEncoderConfig(**ck["config"])
    enc = Qwen3TTSSpeakerEncoder(cfg)
    enc.load_state_dict(ck["state_dict"], strict=True)
    return enc.to(device=device, dtype=torch.float32).eval()


def resample_to_24k(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)
    if sr != 24000:
        g = math.gcd(24000, int(sr))
        wav = resample_poly(wav, 24000 // g, int(sr) // g).astype(np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.99:
        wav = wav * (0.98 / peak)
    return wav


def decode_parquet_audio(audio_val: Any) -> Optional[Tuple[np.ndarray, int]]:
    """Schema-resilient decoder for HuggingFace Parquet `audio` structs (`bytes`, `array`, or `path`)."""
    if audio_val is None:
        return None
    if isinstance(audio_val, (bytes, bytearray, memoryview)):
        wav, sr = sf.read(io.BytesIO(bytes(audio_val)), dtype="float32")
        return np.asarray(wav, dtype=np.float32), int(sr)
    if isinstance(audio_val, dict):
        raw_b = audio_val.get("bytes")
        if raw_b:
            wav, sr = sf.read(io.BytesIO(bytes(raw_b)), dtype="float32")
            return np.asarray(wav, dtype=np.float32), int(sr)
        arr = audio_val.get("array")
        if arr is not None:
            sr = int(audio_val.get("sampling_rate") or 24000)
            return np.asarray(arr, dtype=np.float32), sr
        p_str = audio_val.get("path")
        if p_str and Path(p_str).is_file():
            wav, sr = sf.read(p_str, dtype="float32")
            return np.asarray(wav, dtype=np.float32), int(sr)
    return None


@torch.inference_mode()
def compute_ecapa_batch(
    wavs_24k: Sequence[np.ndarray],
    spk_enc: Qwen3TTSSpeakerEncoder,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes L2-normalized Qwen ECAPA embeddings (`[B, 1024]` FP16) + compact `192`-d slice (`[B, 192]` FP16)."""
    embs_1024: List[torch.Tensor] = []
    embs_192: List[torch.Tensor] = []
    for w in wavs_24k:
        mel = mel_spectrogram(
            torch.from_numpy(w).unsqueeze(0),
            n_fft=1024,
            num_mels=128,
            sampling_rate=24000,
            hop_size=256,
            win_size=1024,
            fmin=0,
            fmax=12000,
        ).transpose(1, 2).to(device=device, dtype=torch.float32)
        raw = spk_enc(mel)[0].float()
        e1024 = F.normalize(raw, dim=-1).cpu().to(torch.float16)
        e192 = F.normalize(raw[:192], dim=-1).cpu().to(torch.float16)
        embs_1024.append(e1024)
        embs_192.append(e192)
    return torch.stack(embs_1024, dim=0), torch.stack(embs_192, dim=0)


# ---------------------------------------------------------------------------
# 2. Subtask B: Encode LibriTTS-R 24kHz Parquet -> `libritts_12hz/shard_*.pt`
# ---------------------------------------------------------------------------

@torch.inference_mode()
def encode_libritts_parquet_shards(
    libritts_dir: Path,
    out_dir: Path,
    tokenizer_dir: str,
    ecapa_source: str,
    device: torch.device,
    rank: int,
    world_size: int,
    batch_size: int = 32,
    min_dur: float = 1.2,
    max_dur: float = 18.0,
    max_utts_per_shard: int = 0,
) -> Dict[str, Any]:
    parquet_files = sorted(libritts_dir.rglob("*.parquet"))
    if not parquet_files:
        if rank == 0:
            print(f"[libritts] No parquet files found under {libritts_dir}; skipping.", flush=True)
        return {"shards": 0, "utts": 0, "hours": 0.0}

    my_files = [(idx, fp) for idx, fp in enumerate(parquet_files) if idx % world_size == rank]
    print(
        f"[libritts rank={rank}/{world_size}] Assigned {len(my_files)}/{len(parquet_files)} parquet shards on {device}",
        flush=True,
    )
    if not my_files:
        return {"shards": 0, "utts": 0, "hours": 0.0}

    dev_str = str(device)
    tok = Qwen3TTSTokenizer.from_pretrained(tokenizer_dir, device_map=dev_str)
    spk_enc = load_ecapa_encoder(ecapa_source, device)
    out_dir.mkdir(parents=True, exist_ok=True)

    tot_utts = 0
    tot_hours = 0.0
    n_shards_done = 0

    for shard_id, pq_path in my_files:
        is_eval = any(tag in pq_path.name for tag in ("dev.", "test."))
        prefix = "val_shard" if is_eval else "shard"
        out_p = out_dir / f"{prefix}_{shard_id:06d}.pt"
        if out_p.is_file() and max_utts_per_shard == 0:
            meta = torch.load(out_p, map_location="cpu", weights_only=False)
            n_u = int(meta.get("n_utts", 0))
            hrs = float(meta.get("total_sec", 0.0)) / 3600.0
            print(f"[libritts rank={rank}] SKIP {out_p.name} (cached {n_u} utts, {hrs:.2f}h)", flush=True)
            tot_utts += n_u
            tot_hours += hrs
            n_shards_done += 1
            continue

        t0 = time.perf_counter()
        pf = pq.ParquetFile(pq_path)
        col_names = set(pf.schema_arrow.names)
        audio_col = "audio" if "audio" in col_names else next((c for c in col_names if "audio" in c), "audio")
        text_col = (
            "text_normalized"
            if "text_normalized" in col_names
            else ("text_original" if "text_original" in col_names else "text")
        )
        spk_col = "speaker_id" if "speaker_id" in col_names else ("speaker" if "speaker" in col_names else None)
        read_cols = [c for c in (audio_col, text_col, spk_col) if c is not None and c in col_names]

        texts: List[str] = []
        speakers: List[str] = []
        dnsmos_list: List[float] = []
        ecapa_chunks: List[torch.Tensor] = []
        ecapa192_chunks: List[torch.Tensor] = []
        codes_chunks: List[torch.Tensor] = []
        offsets: List[int] = [0]
        total_sec = 0.0
        n_seen = 0
        n_kept = 0

        batch_wavs: List[np.ndarray] = []
        batch_meta: List[Tuple[str, str, float]] = []

        def _flush_batch() -> None:
            nonlocal n_kept, total_sec
            if not batch_wavs:
                return
            enc_out = tok.encode(batch_wavs, sr=24000)
            c_list = [c.detach().cpu().to(torch.int16) for c in enc_out.audio_codes]
            e1024_mat, e192_mat = compute_ecapa_batch(batch_wavs, spk_enc, device)

            kept_idx: List[int] = []
            for bi, ((txt, spk, dur), c) in enumerate(zip(batch_meta, c_list)):
                if c.ndim != 2 or c.shape[1] != 16 or c.shape[0] < 10 or c.shape[0] > 240:
                    continue
                kept_idx.append(bi)
                texts.append(txt)
                speakers.append(spk)
                dnsmos_list.append(3.85)  # Studio-restored LibriTTS-R clean speech
                codes_chunks.append(c)
                offsets.append(offsets[-1] + int(c.shape[0]))
                total_sec += dur
                n_kept += 1
            if kept_idx:
                idx_t = torch.tensor(kept_idx, dtype=torch.long)
                ecapa_chunks.append(e1024_mat[idx_t])
                ecapa192_chunks.append(e192_mat[idx_t])
            batch_wavs.clear()
            batch_meta.clear()

        stop_early = False
        for rg_batch in pf.iter_batches(batch_size=max(64, batch_size * 2), columns=read_cols):
            rows = rg_batch.to_pylist()
            for row in rows:
                n_seen += 1
                txt = CLEAN_SPACE_RE.sub(" ", str(row.get(text_col) or "")).strip()
                if len(txt) < 4 or len(txt) > 220 or BAD_TEXT_RE.search(txt):
                    continue
                dec = decode_parquet_audio(row.get(audio_col))
                if dec is None:
                    continue
                wav, sr = dec
                wav24 = resample_to_24k(wav, sr)
                dur = float(len(wav24)) / 24000.0
                if dur < min_dur or dur > max_dur:
                    continue
                spk = f"ltts_{row.get(spk_col, 'unk')}" if spk_col else "ltts_unk"
                batch_wavs.append(wav24)
                batch_meta.append((txt, spk, dur))
                if len(batch_wavs) >= batch_size:
                    _flush_batch()
                    if max_utts_per_shard > 0 and n_kept >= max_utts_per_shard:
                        stop_early = True
                        break
            if stop_early:
                break

        _flush_batch()
        if n_kept == 0:
            print(f"[libritts rank={rank}] WARN: {pq_path.name} yielded 0 valid clips", flush=True)
            continue

        ecapa_all = torch.cat(ecapa_chunks, dim=0)
        ecapa192_all = torch.cat(ecapa192_chunks, dim=0)
        codes_flat = torch.cat(codes_chunks, dim=0)
        assert ecapa_all.shape[0] == len(texts) == len(offsets) - 1

        # Save in exact `emilia_12hz/shard_*.pt` schema (+ `ecapa_192` & `lang="en"`)!
        payload = {
            "shard_id": shard_id,
            "lang": "en",
            "n_utts": n_kept,
            "total_sec": total_sec,
            "texts": texts,
            "speakers": speakers,
            "dnsmos": torch.tensor(dnsmos_list, dtype=torch.float16),
            "ecapa": ecapa_all,          # [N, 1024] fp16 (exact match with emilia_12hz!)
            "ecapa_192": ecapa192_all,   # [N, 192] fp16 compact slice
            "codes_flat": codes_flat,    # [sum_T, 16] int16
            "code_offsets": torch.tensor(offsets, dtype=torch.int64),
        }
        # Direct write without cross-lock chmod/utime so CIFS/SMB NAS works cleanly
        torch.save(payload, out_p)
        dt = time.perf_counter() - t0
        hrs = total_sec / 3600.0
        tot_utts += n_kept
        tot_hours += hrs
        n_shards_done += 1
        print(
            f"==> [libritts rank={rank}] Saved {out_p.name}: kept={n_kept}/{n_seen} ({hrs:.2f}h) in {dt:.1f}s",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    del tok, spk_enc
    gc.collect()
    torch.cuda.empty_cache()
    return {"shards": n_shards_done, "utts": tot_utts, "hours": tot_hours}


# ---------------------------------------------------------------------------
# 3. Subtask A: Bilingual (EN + ZH-EN Code-Switch) 8-Voice Teacher Synthesis
# ---------------------------------------------------------------------------

def build_curated_bilingual_prompts(seed: int = 20261226) -> List[Tuple[str, str]]:
    """Generates rich conversational English (`en`) and Mandarin-English Code-Switching (`zh_en`) utterances."""
    rng = random.Random(seed)
    prompts: List[Tuple[str, str]] = []

    en_conversational = [
        "Hey there! Let me grab my camera real quick so we don't miss this sunset.",
        "Honestly, that plot twist caught me completely off guard, tell me what happens next!",
        "Take a deep breath and slow down, I am right here listening whenever you are ready.",
        "Wait a second, let me double check the weather forecast before you head outside.",
        "Twelve milliseconds per frame on a single GPU is way faster than I expected!",
        "You can interrupt me anytime mid-sentence, our full-duplex audio state handles it smoothly.",
        "Let's keep things simple: finish the main quest first, then grab some hot tea together.",
        "Sorry about that, could you repeat the last part? There was some background noise.",
        "Try switching between Mandarin and English naturally, I will follow your lead right away.",
        "If it starts raining this evening, an indoor cafe near the river sounds like a cozy backup plan.",
        "Don't stay up too late debugging tonight, get some rest and look at it with fresh eyes tomorrow.",
        "Oh, nice catch! That zero-shot speaker embedding sounds crisp even above four kilohertz.",
        "Hold on, twelve percent battery is cutting it way too close for an outdoor trip.",
        "Sure thing, let's set an alarm for nine oh five tomorrow morning so nobody oversleeps.",
        "Whether you want to chat about games, travel, or code architecture, I'm all ears.",
        "That deal looks tempting on paper, though a smart gambler always checks the hidden odds first.",
    ]
    for s in en_conversational:
        prompts.append(("en", s))

    # Combinatorial English spoken templates (numbers, times, tech, daily chat)
    cities_en = ["Tokyo", "London", "Seattle", "Singapore", "Shanghai", "Chengdu", "New York", "Sydney"]
    topics_en = ["coffee shops", "evening walks", "photography spots", "quiet bookstores", "local street food"]
    for _ in range(320):
        c = rng.choice(cities_en)
        tp = rng.choice(topics_en)
        lo = rng.randint(4, 21)
        hi = lo + rng.randint(4, 9)
        prompts.append((
            "en",
            f"If you are visiting {c} this weekend, the temperature should stay between {lo} and {hi} degrees, which is lovely for exploring {tp}.",
        ))
    for _ in range(260):
        ms = rng.choice([15, 24, 35, 48, 72, 80, 120, 240, 360])
        vram = rng.choice(["0.8", "1.2", "1.6", "2.4", "4.4"])
        prompts.append((
            "en",
            f"With RWKV version 4 streaming at 12Hz, first-packet latency drops to {ms} milliseconds while using only {vram} gigabytes of VRAM.",
        ))

    # Natural Mandarin-English Code-Switching (`zh_en`) templates
    cs_templates = [
        "今天测试一下 RWKV seven 的 full duplex latency，反应真的超快！",
        "刚才那个 bug 我已经帮你 fix 好了，现在 streaming 特别丝滑。",
        "别担心啦，就算你在我说话的时候 barge in，我的 state 也能瞬间回滚。",
        "这个零样本 voice cloning 在 RTX GPU 上跑起来几乎没有 background noise。",
        "咱们先把 README 和 unit test 跑通，然后再去喝杯 iced coffee 休息一下。",
        "我刚才看了一下 schedule，明天上午十点有个简短的 sync meeting。",
        "如果你直接说 English 或者中英混着聊，我都能无缝 code switch 接住你的梗。",
        "这套 12Hz CodePredictor 是完全 frozen 的，所以高频细节特别 crisp。",
        "等一下，这个 API 返回的 JSON 好像少了一个字段，我再 check 一遍。",
        "今晚早点 offline 休息吧，连续肝了这么多 commit 也太辛苦啦。",
        "用 W8A16 量化之后，显存占用不到两 G，手机连上 Wi-Fi 就能随时语音通话。",
        "哇，这张夜景 photo 的构图绝了，简直是 studio 级别的光影质感！",
    ]
    for s in cs_templates:
        prompts.append(("zh_en", s))

    en_terms = [
        "full duplex", "zero-shot TTS", "voice assistant", "code switching", "streaming audio",
        "CUDA kernel", "low latency", "barge-in detection", "background noise", "speaker embedding",
        "weekend trip", "coffee break", "camera lens", "game update", "live search",
    ]
    zh_frames = [
        "其实 {term} 最核心的体验就是自然，完全不会有机械感。",
        "我刚刚试了一下 {term} 的新版本，整体表现比之前稳定多了。",
        "你要是对 {term} 感兴趣的话，我们可以随时展开聊聊细节。",
        "放心吧，关于 {term} 的设置我已经全部帮你搞定啦！",
    ]
    for _ in range(360):
        term = rng.choice(en_terms)
        frame = rng.choice(zh_frames)
        prompts.append(("zh_en", frame.format(term=term)))

    return prompts


def collect_bilingual_prompt_pool(
    datasets_raw_dir: Optional[Path],
    target_utterances: int,
    seed: int = 20261226,
) -> List[Tuple[str, str, str]]:
    """Builds `(speaker, lang, text)` job list combining curated prompts + real ASCEND & VoiceAssistant-400K."""
    rng = random.Random(seed)
    seen: set[str] = set()
    en_pool: List[str] = []
    cs_pool: List[str] = []

    def _add(lang: str, txt: str) -> None:
        t = CLEAN_SPACE_RE.sub(" ", txt).strip().strip('"\'')
        if len(t) < 10 or len(t) > 150 or BAD_TEXT_RE.search(t):
            return
        if t in seen:
            return
        seen.add(t)
        if lang == "en":
            en_pool.append(t)
        else:
            cs_pool.append(t)

    for lang, txt in build_curated_bilingual_prompts(seed=seed):
        _add(lang, txt)

    if datasets_raw_dir is not None and datasets_raw_dir.is_dir():
        # 1. Real spontaneous Mandarin-English code-switching from CAiRE/ASCEND
        for pq_p in sorted((datasets_raw_dir / "ascend").rglob("*.parquet")):
            try:
                pf = pq.ParquetFile(pq_p)
                cols = [c for c in ("transcription", "text", "language") if c in pf.schema_arrow.names]
                for batch in pf.iter_batches(batch_size=256, columns=cols):
                    for r in batch.to_pylist():
                        txt = str(r.get("transcription") or r.get("text") or "").strip()
                        has_zh = any("\u4e00" <= c <= "\u9fff" for c in txt)
                        has_en = any("a" <= c.lower() <= "z" for c in txt)
                        if has_zh and has_en:
                            _add("zh_en", txt)
                        elif has_en and not has_zh and len(txt.split()) >= 5:
                            _add("en", txt)
            except Exception:
                continue

        # 2. Real conversational spoken English replies from VoiceAssistant-400K
        va_files = sorted((datasets_raw_dir / "voiceassistant_400k").rglob("*.parquet"))[:8]
        sent_split = re.compile(r"(?<=[.!?])\s+")
        for pq_p in va_files:
            try:
                pf = pq.ParquetFile(pq_p)
                ans_col = "answer" if "answer" in pf.schema_arrow.names else None
                if not ans_col:
                    continue
                for batch in pf.iter_batches(batch_size=256, columns=[ans_col]):
                    for r in batch.to_pylist():
                        ans = str(r.get(ans_col) or "").strip()
                        if not ans or "\n" in ans or "*" in ans or "#" in ans:
                            continue
                        sents = [s.strip() for s in sent_split.split(ans) if s.strip()]
                        if sents:
                            cand = sents[0] if len(sents[0]) >= 32 or len(sents) == 1 else f"{sents[0]} {sents[1]}"
                            if 18 <= len(cand) <= 145 and any("a" <= c.lower() <= "z" for c in cand):
                                _add("en", cand)
                    if len(en_pool) >= target_utterances:
                        break
            except Exception:
                continue
            if len(en_pool) >= target_utterances:
                break

    rng.shuffle(en_pool)
    rng.shuffle(cs_pool)

    # Interleave 60% native English + 40% ZH-EN code-switching evenly across all 8 Anime speakers
    jobs: List[Tuple[str, str, str]] = []
    ei, ci = 0, 0
    if not en_pool:
        en_pool = ["Testing twelve hertz streaming speech synthesis on RWKV version four."]
    if not cs_pool:
        cs_pool = ["今天测试一下 RWKV seven 的 full duplex latency!"]

    for idx in range(target_utterances):
        spk = SPEAKERS[idx % len(SPEAKERS)]
        if idx % 5 in (0, 1, 2):
            txt = en_pool[ei % len(en_pool)]
            ei += 1
            jobs.append((spk, "en", txt))
        else:
            txt = cs_pool[ci % len(cs_pool)]
            ci += 1
            jobs.append((spk, "zh_en", txt))
    return jobs


def resolve_speaker_references(
    ecapa_pt: Path,
    voices_dir: Optional[Path],
    anime_curated_dir: Optional[Path],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Tuple[Optional[Path], str]]]:
    """Resolves raw `1024`-d speaker embeddings + optional studio reference `(wav_path, ref_text)` for all 8 voices."""
    raw_bank = torch.load(str(ecapa_pt), map_location="cpu", weights_only=False)
    raw_embeds: Dict[str, torch.Tensor] = {}
    for spk in SPEAKERS:
        if spk in raw_bank:
            emb = raw_bank[spk]["embed"] if isinstance(raw_bank[spk], dict) else raw_bank[spk]
            raw_embeds[spk] = emb.detach().cpu().float()

    refs: Dict[str, Tuple[Optional[Path], str]] = {spk: (None, DEFAULT_REF_PROMPTS_ZH[spk]) for spk in SPEAKERS}

    # Check `voices_anime8/voices.json` first (cleanest 4s studio anchors!)
    if voices_dir is not None and voices_dir.is_dir():
        vj = voices_dir / "voices.json"
        meta_by_id: Dict[str, dict] = {}
        if vj.is_file():
            for item in json.loads(vj.read_text(encoding="utf-8")).get("voices", []):
                meta_by_id[item["id"]] = item
        for spk in SPEAKERS:
            wp = voices_dir / f"{spk}.wav"
            if wp.is_file():
                ptxt = meta_by_id.get(spk, {}).get("prompt_text", DEFAULT_REF_PROMPTS_ZH[spk])
                refs[spk] = (wp, ptxt)

    # Fallback to `anime8_curated/train_raw.jsonl` if any speaker wav is still missing
    if anime_curated_dir is not None and (anime_curated_dir / "train_raw.jsonl").is_file():
        missing = {s for s, (wp, _) in refs.items() if wp is None}
        if missing:
            with (anime_curated_dir / "train_raw.jsonl").open("r", encoding="utf-8") as f:
                for line in f:
                    if not missing:
                        break
                    r = json.loads(line)
                    s = r.get("speaker", "")
                    if s in missing and 3.0 <= float(r.get("dur_s", 0.0)) <= 6.0:
                        cand_w = Path(r["audio"])
                        if not cand_w.is_file():
                            cand_w = ROOT / r["audio"]
                        if cand_w.is_file():
                            refs[s] = (cand_w, str(r["text"]))
                            missing.discard(s)

    return raw_embeds, refs


@torch.inference_mode()
def synthesize_bilingual_teacher_shards(
    base_model_dir: Path,
    ecapa_pt: Path,
    voices_dir: Optional[Path],
    anime_curated_dir: Optional[Path],
    datasets_raw_dir: Optional[Path],
    out_dir: Path,
    target_utterances: int,
    clone_mode: str,
    batch_size: int,
    utts_per_shard: int,
    device: torch.device,
    rank: int,
    world_size: int,
    seed: int = 20261226,
) -> Dict[str, Any]:
    all_jobs = collect_bilingual_prompt_pool(datasets_raw_dir, target_utterances=target_utterances, seed=seed)
    my_jobs = all_jobs[rank::world_size]
    # Group by (lang, clone_style, approx_len) so batches have minimal padding & homogeneous prompt structure
    my_jobs.sort(key=lambda x: (x[1], len(x[2])))

    out_dir.mkdir(parents=True, exist_ok=True)
    # Check existing shards for resume
    done_keys: set[Tuple[str, str]] = set()
    existing_shards = sorted(out_dir.glob(f"shard_rank{rank:02d}_*.pt"))
    next_shard_idx = len(existing_shards)
    for sp in existing_shards:
        try:
            d = torch.load(sp, map_location="cpu", weights_only=False)
            for s, t in zip(d["speakers"], d["texts"]):
                done_keys.add((s, t))
        except Exception:
            pass

    todo = [(s, lg, t) for (s, lg, t) in my_jobs if (s, t) not in done_keys]
    print(
        f"[teacher rank={rank}/{world_size}] total={len(my_jobs)} cached={len(done_keys)} todo={len(todo)} on {device}",
        flush=True,
    )
    if not todo:
        return {"utts": len(done_keys), "shards": len(existing_shards)}

    raw_embeds, refs = resolve_speaker_references(ecapa_pt, voices_dir, anime_curated_dir)

    wrap = Qwen3TTSModel.from_pretrained(
        str(base_model_dir),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=str(device),
    )
    wrap.model.eval()

    # Prebuild x-vector & optional ICL VoiceClonePromptItem caches for all 8 characters
    xvec_items: Dict[str, VoiceClonePromptItem] = {}
    icl_items: Dict[str, VoiceClonePromptItem] = {}
    ref_tok_cache: Dict[str, Optional[torch.Tensor]] = {}

    for spk in SPEAKERS:
        wav_p, ref_txt = refs[spk]
        if wav_p is not None and wav_p.is_file():
            xvec_items[spk] = wrap.create_voice_clone_prompt(
                ref_audio=str(wav_p), ref_text=None, x_vector_only_mode=True
            )[0]
            if clone_mode in ("auto", "icl"):
                icl_items[spk] = wrap.create_voice_clone_prompt(
                    ref_audio=str(wav_p), ref_text=ref_txt, x_vector_only_mode=False
                )[0]
                ref_tok_cache[spk] = wrap._tokenize_texts([wrap._build_ref_text(ref_txt)])[0]
        elif spk in raw_embeds:
            emb_gpu = raw_embeds[spk].to(device=device, dtype=torch.bfloat16)
            xvec_items[spk] = VoiceClonePromptItem(
                ref_code=None,
                ref_spk_embedding=emb_gpu,
                x_vector_only_mode=True,
                icl_mode=False,
                ref_text=None,
            )
            raw_embeds[spk] = raw_embeds[spk]
        else:
            raise RuntimeError(f"Missing speaker embedding or reference WAV for {spk}")

        if spk not in raw_embeds:
            raw_embeds[spk] = xvec_items[spk].ref_spk_embedding.detach().cpu().float()

    norm_ecapa_fp16 = {
        spk: F.normalize(emb.float(), dim=-1).to(torch.float16) for spk, emb in raw_embeds.items()
    }

    # Shard accumulator buffers
    buf_texts: List[str] = []
    buf_spks: List[str] = []
    buf_langs: List[str] = []
    buf_ecapa: List[torch.Tensor] = []
    buf_codes: List[torch.Tensor] = []
    buf_hiddens: List[torch.Tensor] = []
    buf_offsets: List[int] = [0]
    buf_sec = 0.0

    def _flush_shard() -> None:
        nonlocal next_shard_idx, buf_sec
        if not buf_texts:
            return
        shard_p = out_dir / f"shard_rank{rank:02d}_{next_shard_idx:04d}.pt"
        payload = {
            "shard_id": rank * 10000 + next_shard_idx,
            "n_utts": len(buf_texts),
            "total_sec": buf_sec,
            "texts": list(buf_texts),
            "speakers": list(buf_spks),
            "langs": list(buf_langs),
            "ecapa": torch.stack(buf_ecapa, dim=0),               # [N, 1024] fp16
            "codes_flat": torch.cat(buf_codes, dim=0),            # [sum_T, 16] int16
            "teacher_hidden_flat": torch.cat(buf_hiddens, dim=0), # [sum_T, D_teacher] bf16
            "code_offsets": torch.tensor(buf_offsets, dtype=torch.int64),
        }
        torch.save(payload, shard_p)
        print(
            f"==> [teacher rank={rank}] Flushed {shard_p.name}: {len(buf_texts)} utts ({buf_sec/60.0:.1f} min)",
            flush=True,
        )
        next_shard_idx += 1
        buf_texts.clear()
        buf_spks.clear()
        buf_langs.clear()
        buf_ecapa.clear()
        buf_codes.clear()
        buf_hiddens.clear()
        buf_offsets[:] = [0]
        buf_sec = 0.0

    kept = 0
    dropped = 0
    t0 = time.perf_counter()

    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        spks = [b[0] for b in batch]
        lgs = [b[1] for b in batch]
        txts = [b[2] for b in batch]

        # Pure English uses x-vector + language="English" for crisp native English accent;
        # ZH-EN code-switching uses ICL (when ref WAV available and clone_mode!='xvector') + language="Auto".
        prompt_items: List[VoiceClonePromptItem] = []
        ref_ids_batch: List[Optional[torch.Tensor]] = []
        qwen_langs: List[str] = []
        for spk, lg in zip(spks, lgs):
            use_icl = (
                clone_mode == "icl" or (clone_mode == "auto" and lg != "en")
            ) and (spk in icl_items)
            if use_icl:
                prompt_items.append(icl_items[spk])
                ref_ids_batch.append(ref_tok_cache.get(spk))
            else:
                prompt_items.append(xvec_items[spk])
                ref_ids_batch.append(None)
            qwen_langs.append("English" if lg == "en" else "Auto")

        vc_dict = wrap._prompt_items_to_voice_clone_prompt(prompt_items)
        input_ids = wrap._tokenize_texts([wrap._build_assistant_text(t) for t in txts])
        # Estimate dynamic max codec frames (~1.4 frames/ASCII char for English, ~3.5 frames/CJK char)
        est_max = max(
            int(sum(3.6 if ("\u4e00" <= c <= "\u9fff") else 1.25 for c in t))
            for t in txts
        )
        max_new = min(240, max(56, est_max + 32))

        try:
            codes_list, hiddens_list = wrap.model.generate(
                input_ids=input_ids,
                ref_ids=ref_ids_batch if any(r is not None for r in ref_ids_batch) else None,
                voice_clone_prompt=vc_dict,
                languages=qwen_langs,
                non_streaming_mode=True,
                do_sample=True,
                temperature=0.75,
                top_k=30,
                top_p=0.90,
                subtalker_dosample=True,
                subtalker_temperature=0.45,
                subtalker_top_k=20,
                subtalker_top_p=0.85,
                repetition_penalty=1.05,
                max_new_tokens=max_new,
            )
        except Exception as exc:
            print(f"[teacher rank={rank}] batch {i} error: {exc}", flush=True)
            continue

        for spk, lg, txt, codes, hid in zip(spks, lgs, txts, codes_list, hiddens_list):
            T = int(codes.shape[0])
            if T < 8 or T >= max_new - 1 or int(hid.shape[0]) != T:
                dropped += 1
                continue
            c_cpu = codes.detach().cpu().to(torch.int16)
            h_cpu = hid.detach().cpu().to(torch.bfloat16)
            if (c_cpu < 0).any() or (c_cpu >= 2048).any() or not torch.isfinite(h_cpu.float()).all():
                dropped += 1
                continue
            buf_texts.append(txt)
            buf_spks.append(spk)
            buf_langs.append(lg)
            buf_ecapa.append(norm_ecapa_fp16[spk])
            buf_codes.append(c_cpu)
            buf_hiddens.append(h_cpu)
            buf_offsets.append(buf_offsets[-1] + T)
            buf_sec += T / 12.5
            kept += 1
            if len(buf_texts) >= utts_per_shard:
                _flush_shard()

        if ((i // batch_size) % 10 == 0) or (i + batch_size >= len(todo)):
            dt = max(1e-2, time.perf_counter() - t0)
            rate = (kept + dropped) / dt
            print(
                f"[teacher rank={rank}] {min(i + batch_size, len(todo))}/{len(todo)} "
                f"kept={kept} drop={dropped} ({rate:.2f} utt/s)",
                flush=True,
            )

    _flush_shard()
    return {"utts": len(done_keys) + kept, "shards": next_shard_idx, "dropped": dropped}


# ---------------------------------------------------------------------------
# 4. CLI Entrypoint (`torchrun --nproc_per_node=4` or Single-Process)
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    nas_default = Path(os.environ.get("ALL_RWKV_DATA_ROOT", "./data/rwkv_speech_all_rwkv"))
    base_default = (
        nas_default / "models/Qwen3-TTS-12Hz-0.6B-Base"
        if (nas_default / "models/Qwen3-TTS-12Hz-0.6B-Base").is_dir()
        else ROOT / "models/Qwen3-TTS-12Hz-0.6B-Base"
    )
    ecapa_default = (
        ROOT / "models/datasets/anime8_curated/speaker_init_embeds.pt"
        if (ROOT / "models/datasets/anime8_curated/speaker_init_embeds.pt").is_file()
        else nas_default / "models/duplex_opensource/speaker_init_embeds.pt"
    )
    voices_default = (
        ROOT / "models/mobile_bundle/voices_anime8"
        if (ROOT / "models/mobile_bundle/voices_anime8").is_dir()
        else nas_default / "models/duplex_opensource/voices_anime8"
    )

    ap = argparse.ArgumentParser(description="4-GPU Bilingual Teacher Synthesizer & LibriTTS-R 12Hz Tokenizer")
    ap.add_argument("--task", choices=["all", "teacher", "libritts"], default="all")
    ap.add_argument("--base-model-dir", default=str(base_default))
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--ecapa-encoder", default="")
    ap.add_argument("--speaker-embeds-pt", default=str(ecapa_default))
    ap.add_argument("--voices-dir", default=str(voices_default))
    ap.add_argument("--anime-curated-dir", default=str(ROOT / "models/datasets/anime8_curated"))
    ap.add_argument("--datasets-raw-dir", default=str(nas_default / "datasets_raw"))
    ap.add_argument("--libritts-dir", default="")
    ap.add_argument("--libritts-out-dir", default=str(nas_default / "talker_v4_data/libritts_12hz"))
    ap.add_argument("--teacher-out-dir", default=str(nas_default / "talker_v4_data/anime8_en_cs"))
    ap.add_argument("--target-utterances", type=int, default=16000)
    ap.add_argument("--clone-mode", choices=["auto", "xvector", "icl"], default="auto")
    ap.add_argument("--teacher-batch-size", type=int, default=16)
    ap.add_argument("--libritts-batch-size", type=int, default=32)
    ap.add_argument("--utts-per-shard", type=int, default=500)
    ap.add_argument("--max-utts-per-shard", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args(argv)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo",
            timeout=datetime.timedelta(hours=2),
        )

    base_dir = Path(args.base_model_dir)
    tok_dir = args.tokenizer_dir or str(base_dir / "speech_tokenizer")
    ecapa_enc_src = args.ecapa_encoder or (
        str(ROOT / "models/ecapa_speaker_encoder.pt")
        if (ROOT / "models/ecapa_speaker_encoder.pt").is_file()
        else str(base_dir)
    )
    raw_dir = Path(args.datasets_raw_dir)
    ltts_dir = Path(args.libritts_dir) if args.libritts_dir else (raw_dir / "libritts_r")

    if args.task in ("all", "libritts"):
        res_ltts = encode_libritts_parquet_shards(
            libritts_dir=ltts_dir,
            out_dir=Path(args.libritts_out_dir),
            tokenizer_dir=tok_dir,
            ecapa_source=ecapa_enc_src,
            device=device,
            rank=rank,
            world_size=world_size,
            batch_size=args.libritts_batch_size,
            max_utts_per_shard=args.max_utts_per_shard,
        )
        print(f"[rank {rank}] LibriTTS-R summary: {res_ltts}", flush=True)
        if world_size > 1:
            dist.barrier()

    if args.task in ("all", "teacher"):
        res_t = synthesize_bilingual_teacher_shards(
            base_model_dir=base_dir,
            ecapa_pt=Path(args.speaker_embeds_pt),
            voices_dir=Path(args.voices_dir) if args.voices_dir else None,
            anime_curated_dir=Path(args.anime_curated_dir) if args.anime_curated_dir else None,
            datasets_raw_dir=raw_dir if raw_dir.is_dir() else None,
            out_dir=Path(args.teacher_out_dir),
            target_utterances=args.target_utterances,
            clone_mode=args.clone_mode,
            batch_size=args.teacher_batch_size,
            utts_per_shard=args.utts_per_shard,
            device=device,
            rank=rank,
            world_size=world_size,
            seed=args.seed,
        )
        print(f"[rank {rank}] Bilingual Teacher summary: {res_t}", flush=True)
        if world_size > 1:
            dist.barrier()

    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
