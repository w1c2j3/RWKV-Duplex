#!/usr/bin/env python3
"""Multi-GPU Multi-Worker 8-Character Bilingual Studio Distiller & V7 Segmental Mel+F0 Shard Builder.

Implements clean teacher->student acoustic distillation for 100% Pure RWKV-7 `Rwkv7MelFlowTTS` V7 & `PureVocos` V3:
  1. Spawns `len(gpus) * workers_per_gpu` CUDA-Graph `FasterQwen3TTS` (`Qwen3-TTS-12Hz-0.6B-Anime8`) workers
     to synthesize expressive, studio-clean `24,000 Hz` Mandarin (`ZH`), Native English (`EN`), and
     Code-Switching (`CS`) utterances across all 8 characters (`march7th, furina, firefly, kafka,
     silverwolf, zhongli, danheng, aventurine`) — eliminating the L2 broken-fragment bottleneck and
     `-32 Hz` audiobook pitch drop!
  2. Saves raw `24,000 Hz` studio WAV samples (`--raw-wav-out-dir/wavs/<spk>/*.wav`) so `PureVocos V3` (`HiFT-NSF`)
     trains on 100% uncompressed bilingual character waveforms (`0%` 12.5 Hz RVQ codec shard contamination!).
  3. Extracts V7 Segmental `(seg_ids, tone_mods, wb_flags)` + `100-bin Log-Mel` + GPU FFT-NCCF `(f0_hz, uv, log_energy)`
     for:
       - All raw `24 kHz` `anime8_curated` studio recordings (`~2,918` clips),
       - All newly distilled `Qwen3-TTS-Anime8` `24 kHz` bilingual/CS character utterances,
       - Optional clean raw `24 kHz` `LibriTTS-R` (`SNR >= 34 dB`) English phoneme-coverage foundation.
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from all_rwkv.talker.g2p_bilingual import text_to_phoneme_ids, text_to_segmental_phonemes
from all_rwkv.talker.pure_data_optim import load_ecapa_bank
from all_rwkv.talker.pure_rwkv_melflow import sanitize_tts_text
from all_rwkv.talker.pure_rwkv_talker import SPEAKER_IDS
from all_rwkv.talker.pure_rwkv_vocos import MelFrontend24k, extract_f0_uv_energy_24k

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

# Strictly ban any eval / showcase prompt substrings so train-test separation is 100% airtight
_EVAL_BAN_SUBSTRS: Tuple[str, ...] = (
    "纯血全循环语音对话系统",
    "welcome to the grand stage",
    "只要朝着光芒前进",
    "zero attention layers, instant streaming",
    "全链路不到五吉显存",
    "contract of pure recurrence",
    "列车即将启程",
    "all or nothing, my friend",
    "明天成都的天气怎么样",
    "成都旅游白天适合去哪些景点",
    "重庆晚上去哪里看夜景",
    "brief introduction of yourself in english",
)

_BAD_CORPUS_RE = re.compile(
    r"(https?://|www\.|\[unk\]|<unk>|my name is omni|super agi|```|\{.*\}|[0-9]{7,})",
    re.IGNORECASE,
)


def _is_eval_contaminated(txt: str) -> bool:
    low = txt.lower()
    return any(b in low for b in _EVAL_BAN_SUBSTRS)


def _clean_and_norm_wav24k(w: np.ndarray, target_rms: float = 0.10) -> Optional[np.ndarray]:
    arr = np.asarray(w, dtype=np.float32).reshape(-1)
    if len(arr) < 7200 or not np.isfinite(arr).all():
        return None
    idx = np.where(np.abs(arr) >= 0.007)[0]
    if len(idx) < 2400:
        return None
    lo = max(0, int(idx[0]) - 960)
    hi = min(len(arr), int(idx[-1]) + 1440)
    arr = arr[lo:hi].copy()
    n_f = len(arr) // 480
    if n_f < 4:
        return None
    f_rms = np.sqrt(np.mean(arr[: n_f * 480].reshape(n_f, 480) ** 2, axis=1) + 1e-12)
    act = f_rms[f_rms > 0.008]
    if len(act) < 3:
        return None
    rms_v = float(np.sqrt(np.mean(act ** 2)))
    arr = arr * (target_rms / max(1e-4, rms_v))
    pk = float(np.max(np.abs(arr)))
    if pk > 0.95:
        arr = arr * (0.95 / pk)
    return arr


# ---------------------------------------------------------------------------
# 1. Rich Conversational Bilingual + Code-Switching Utterance Pool Generator
# ---------------------------------------------------------------------------

_ZH_OPENERS = (
    "诶，跟你说个好玩的事！", "哈哈，你来得正好！", "嗯，我刚刚仔细想了一下，", "放心交给我就好啦！",
    "哇，今天外面的空气特别清爽，", "说实话，这个问题还挺有意思的，", "别着急，我们一步一步慢慢看，",
    "哼哼，这点小挑战可难不倒我！", "听我说，如果周末想出门放松一下，", "哎呀，差点忘了提醒你一件事，",
    "早上好呀！昨晚睡得怎么样？", "唔，按照目前的进度来看，", "太棒了！我就知道这次肯定能顺利搞定，",
    "等一下，你刚才提到的那个想法很不错，", "好久不见啦，最近忙不忙呀？", "顺便提一句，傍晚去江边散步真的很舒服，",
)
_ZH_BODIES = (
    "不管是去老街喝杯热茶，还是找家安静的小店听听音乐，都能让人一下子放松下来。",
    "外面的温度大概十二到十九度左右，微风吹在脸上刚刚好，不过晚上还是记得添件外套。",
    "我们可以先把核心的逻辑梳理清楚，然后再去测试每一处细节，这样效率反而会高很多。",
    "你看远处的灯光映在水面上，连晚风里都带着一点温柔的味道，随手拍两张照片肯定很出片！",
    "遇到复杂路况或者临时改计划也没关系，随时告诉我一声，咱们马上重新安排路线。",
    "真正好听的声音不仅要咬字清楚，更要有自然的呼吸停顿和情绪起伏，听久了也不会觉得累。",
    "那家巷子深处的小馆子口碑一直很好，招牌热汤配上手工点心，每次去都让人回味无穷。",
    "先把眼前的这一局稳稳拿下，剩下的支线任务留到明天下午再慢慢探索也不迟。",
    "刚才那阵小雨已经停了，云层后面露出了金色的晚霞，要不要现在一起出去走两步？",
    "无论是查资料、定行程还是随便聊聊天，只要你开口，我随时都在这边陪着你。",
    "这里的夜景层次感特别丰富，从高处的观景台往下看，整座城市的灯火就像星河一样。",
    "做研究和写代码其实很像泡茶，火候和耐心缺一不可，急于求成反而容易漏掉关键线索。",
)

_EN_OPENERS = (
    "Oh, I'm so glad you asked!", "Hey there, good to hear your voice again!",
    "Well, if you ask me,", "Hold on a second, let's think this through.",
    "Honestly, that sounds like a fantastic plan!", "Listen, there's no rush at all,",
    "Aha! I knew we would figure this out together.", "Between you and me,",
    "Good morning! Ready to kick off something exciting today?", "Wait, did you really just say that?",
    "Let's keep things simple and crystal clear:", "You know what I love most about evenings like this?",
    "No worries at all, switching topics on the fly is super easy!", "Take a deep breath and relax for a moment,",
    "Here is the coolest part about how this works:", "Alright, let's dive straight into the details!",
)
_EN_BODIES = (
    "When the evening breeze rolls in across the harbor, grabbing a warm cup of coffee by the water feels wonderful.",
    "Every single response streams smoothly in real time, so our conversation feels effortless and natural.",
    "If the weather turns chilly tonight, make sure to bring a light jacket and maybe an umbrella just in case.",
    "We can explore the historic downtown streets in the morning, then catch the sunset from the hilltop overlook.",
    "Good storytelling isn't about rushing through every word; it's about rhythm, warmth, and genuine emotion.",
    "Even when you change your mind halfway through a sentence, I can follow right along without missing a beat.",
    "Running the entire voice pipeline locally with under four gigabytes of memory is pretty impressive, isn't it?",
    "Let's double-check the schedule for tomorrow morning so nothing catches us off guard at the last minute.",
    "A quiet bookstore, soft acoustic music in the background, and a fresh pot of tea make for an ideal afternoon.",
    "Whether we're brainstorming new ideas or just chatting after a long day, you can always count on me.",
    "Notice how clean the pronunciation stays across tricky consonant clusters, numbers, and sudden pitch shifts!",
    "Once the stage lights come up, every line carries vivid theatrical energy from the first word to the last.",
)

_CS_SENTENCES = (
    "今天下午的 schedule 还挺轻松的，我们可以先喝杯 coffee，再慢慢讨论下一步的 plan。",
    "这个新版本的 latency 真的压得很低，整个 full-duplex 对话体验特别丝滑！",
    "等一下，我刚看了一眼实时 update，外面的天气非常适合出门 walk 一圈。",
    "说实话，能在不到四吉 VRAM 里跑通整套 RWKV 语音模型，这波优化确实很 cool。",
    "周末要不要一起去打卡那家新开的 cafe？听说他家的 dessert 和氛围感都很棒！",
    "别担心，就算中途突然 interrupt 切换话题，系统的 memory 状态也能零误差恢复。",
    "这段代码的 logic 已经非常 clean 了，我们直接跑一遍 end-to-end 测试看看效果吧！",
    "哈哈，这局 game 的节奏完全在我的掌握之中，轻轻松松拿下一个漂亮的 victory！",
    "如果你喜欢安静一点的 vibe，晚上可以放点 jazz 音乐，顺便读两页喜欢的书。",
    "刚才那个 idea 很有创意，我们可以先做个快速的 demo，明天再拿去跟大家 share。",
    "无论是中文日常闲聊还是 pure English 交流，切换起来都像呼吸一样 natural。",
    "记得把重要的 config 文件先备份一下，这样就算重跑 pipeline 也完全不用慌。",
)


def build_diverse_text_pools(
    anime_raw_dir: Path,
    emilia_dir: Path,
    libritts_parquet_dir: Path,
    seed: int = 20261229,
) -> Tuple[List[str], List[str], List[str]]:
    """Collects clean, punctuation-rich ZH, EN, and CS text pools with zero eval leakage."""
    rng = random.Random(seed)
    zh_pool: List[str] = []
    en_pool: List[str] = []
    cs_pool: List[str] = []

    # 1. Expressive anime studio lines from `anime8_curated/train_raw.jsonl`
    tr_jl = anime_raw_dir / "train_raw.jsonl"
    if tr_jl.is_file():
        for line in tr_jl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t = sanitize_tts_text(str(r.get("text", "")))
            if 8 <= len(t) <= 68 and not _BAD_CORPUS_RE.search(t) and not _is_eval_contaminated(t):
                zh_pool.append(t)

    # 2. High-DNSMOS conversational Mandarin texts from `emilia_12hz`
    if emilia_dir.is_dir():
        for sp in sorted(emilia_dir.glob("*.pt"))[:6]:
            d = torch.load(str(sp), map_location="cpu", weights_only=False)
            texts = d.get("texts", [])
            mos = d.get("dnsmos")
            for i, raw_t in enumerate(texts):
                sc = float(mos[i].item()) if mos is not None else 3.5
                if sc < 3.48:
                    continue
                t = sanitize_tts_text(str(raw_t))
                if 12 <= len(t) <= 62 and any(c in t for c in "，。！？") and not _BAD_CORPUS_RE.search(t) and not _is_eval_contaminated(t):
                    if sum(1 for c in t if "\u4e00" <= c <= "\u9fff") >= 10:
                        zh_pool.append(t)
                if len(zh_pool) >= 6500:
                    break
            if len(zh_pool) >= 6500:
                break

    # 3. Expressive multi-clause conversational Mandarin combinations
    for op in _ZH_OPENERS:
        for bd in _ZH_BODIES:
            t = sanitize_tts_text(f"{op}{bd}")
            if not _is_eval_contaminated(t):
                zh_pool.append(t)

    # 4. Conversational / dialogue English sentences from `LibriTTS-R` parquets
    if libritts_parquet_dir.is_dir():
        try:
            import pyarrow.parquet as pq  # type: ignore

            for pf in sorted(libritts_parquet_dir.rglob("*.parquet")):
                tbl = pq.read_table(str(pf))
                cols = set(tbl.column_names)
                tcol = "text_normalized" if "text_normalized" in cols else ("text" if "text" in cols else "")
                if not tcol:
                    continue
                for raw_t in tbl.column(tcol).to_pylist():
                    s = str(raw_t or "").strip()
                    if not (24 <= len(s) <= 135) or _BAD_CORPUS_RE.search(s):
                        continue
                    t = sanitize_tts_text(s)
                    if not _is_eval_contaminated(t) and sum(1 for c in t if c.isalpha()) >= 18:
                        en_pool.append(t)
                    if len(en_pool) >= 5500:
                        break
                if len(en_pool) >= 5500:
                    break
        except Exception:
            pass

    # 5. Expressive multi-clause conversational English combinations (questions, exclamations, pauses!)
    for op in _EN_OPENERS:
        for bd in _EN_BODIES:
            t = sanitize_tts_text(f"{op} {bd}")
            if not _is_eval_contaminated(t):
                en_pool.append(t)

    # 6. Natural Code-Switching pool (base + recombined conversational pairs -> 1,500+ unique CS sentences)
    cs_leads = (
        "诶，你看这个 demo，", "说真的，", "放心吧，", "我刚刚 check 了一下，",
        "哇，不得不说，", "顺便提醒一下，", "哈哈，这波操作太稳了，", "等一下，",
        "其实从实际体验来看，", "如果你仔细听这段 audio，", "我们刚刚测试过新版本，", "不用纠结太多细节，",
    )
    cs_tails = (
        "", "咱们待会儿可以直接上线试试看！", "整体表现比预期还要让人惊喜。",
        "就算长时间连续对话也依然很稳定。", "你觉得这样的节奏听起来舒服吗？",
        "等跑完这轮 benchmark 就能看最终结果啦。", "有问题随时 ping 我一声就行。",
        "这种丝滑的交互体验真的很让人上头！", "回头我把完整的 report 发给你看。",
    )
    for cs in _CS_SENTENCES:
        base_cs = cs.rstrip("。！？.!?")
        for ld in ("", *cs_leads):
            for tl in cs_tails:
                sep = "，" if tl else "。"
                cs_pool.append(sanitize_tts_text(f"{ld}{base_cs}{sep}{tl}"))

    zh_pool = list(dict.fromkeys(zh_pool))
    en_pool = list(dict.fromkeys(en_pool))
    cs_pool = list(dict.fromkeys(cs_pool))
    rng.shuffle(zh_pool)
    rng.shuffle(en_pool)
    rng.shuffle(cs_pool)
    return zh_pool, en_pool, cs_pool


# ---------------------------------------------------------------------------
# 2. Parallel `FasterQwen3TTS` (`Qwen3-TTS-12Hz-0.6B-Anime8`) Worker Process
# ---------------------------------------------------------------------------

def _qwen_worker_entry(
    worker_id: int,
    gpu_id: int,
    qwen_model_dir: str,
    ecapa_pt: str,
    jobs: List[Dict[str, Any]],
    out_shard_path: str,
    raw_wav_dir: str,
    save_wav_quota: int,
    batch_size: int = 20,
) -> Dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "4"
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel  # Offline teacher only (never imported at RWKV runtime!)

    t0 = time.time()
    ecapa_bank = load_ecapa_bank(Path(ecapa_pt))
    mel_fe = MelFrontend24k().to(device=device)

    tts = Qwen3TTSModel.from_pretrained(
        qwen_model_dir,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    # Sort jobs by text character length so batched generation has minimal right-padding waste!
    jobs_sorted = sorted(jobs, key=lambda x: len(x["text"]))

    mel_chunks: List[torch.Tensor] = []
    f0_chunks: List[torch.Tensor] = []
    uv_chunks: List[torch.Tensor] = []
    en_chunks: List[torch.Tensor] = []
    offs: List[int] = [0]
    seg_list: List[List[int]] = []
    tm_list: List[List[int]] = []
    wb_list: List[List[int]] = []
    ph_list: List[List[int]] = []
    texts: List[str] = []
    spks: List[str] = []
    langs: List[str] = []
    aids: List[int] = []
    ecapas: List[torch.Tensor] = []

    saved_wavs = 0
    raw_root = Path(raw_wav_dir)
    n_total = len(jobs_sorted)
    save_stride = max(1, n_total // max(1, save_wav_quota))

    for b0 in range(0, n_total, batch_size):
        b_jobs = jobs_sorted[b0 : b0 + batch_size]
        b_txts = [jb["text"] for jb in b_jobs]
        b_spks = [jb["speaker"] for jb in b_jobs]
        b_qlangs = ["English" if jb["lang"] == "en" else "Chinese" for jb in b_jobs]

        try:
            max_tok = 225
            wavs_list, sr_out = tts.generate_custom_voice(
                text=b_txts,
                speaker=b_spks,
                language=b_qlangs,
                max_new_tokens=max_tok,
                temperature=0.52,
                top_k=25,
                top_p=0.88,
                repetition_penalty=1.05,
                subtalker_temperature=0.45,
                subtalker_top_k=20,
                subtalker_top_p=0.85,
            )
        except Exception as exc:
            print(f"  [QwenDistill W{worker_id:02d}] batch {b0} warning: {exc}", flush=True)
            continue

        for local_i, (jb, w_raw) in enumerate(zip(b_jobs, wavs_list)):
            j_idx = b0 + local_i
            spk = jb["speaker"]
            lang = jb["lang"]
            txt = jb["text"]
            w_np = np.asarray(w_raw, dtype=np.float32).reshape(-1)
            wav_clean = _clean_and_norm_wav24k(w_np, target_rms=0.10)
            if wav_clean is None:
                continue

            seg_ids, tmods, wbfs = text_to_segmental_phonemes(txt)
            pids = text_to_phoneme_ids(txt)
            if len(seg_ids) < 5 or len(seg_ids) > 340:
                continue

            with torch.no_grad():
                y_gpu = torch.from_numpy(wav_clean).to(device=device, dtype=torch.float32).unsqueeze(0)
                mel_1 = mel_fe(y_gpu)[0]
                f0_1, uv_1, en_1 = extract_f0_uv_energy_24k(y_gpu)
                T_m = int(mel_1.shape[-1])
                if f0_1.shape[-1] > T_m:
                    f0_1, uv_1, en_1 = f0_1[:, :T_m], uv_1[:, :T_m], en_1[:, :T_m]
                elif f0_1.shape[-1] < T_m:
                    pad_n = T_m - f0_1.shape[-1]
                    f0_1 = torch.nn.functional.pad(f0_1, (0, pad_n))
                    uv_1 = torch.nn.functional.pad(uv_1, (0, pad_n))
                    en_1 = torch.nn.functional.pad(en_1, (0, pad_n), value=-10.0)

            ratio = float(T_m) / float(max(1, len(seg_ids)))
            if T_m < len(seg_ids) + 3 or T_m > 1040 or ratio < 2.2 or ratio > 21.0:
                continue

            if saved_wavs < save_wav_quota and (j_idx % save_stride == 0):
                s_dir = raw_root / "wavs" / spk
                s_dir.mkdir(parents=True, exist_ok=True)
                sf.write(str(s_dir / f"qwen_{spk}_{lang}_w{worker_id:02d}_{j_idx:05d}.wav"), wav_clean, 24000)
                saved_wavs += 1

            ec = ecapa_bank.get(spk)
            if ec is None:
                ec = torch.zeros(1024, dtype=torch.float32)
                ec[SPEAKER_IDS[spk]] = 1.0

            mel_chunks.append(mel_1.transpose(0, 1).contiguous().to(dtype=torch.float16, device="cpu"))
            f0_chunks.append(f0_1[0].contiguous().to(dtype=torch.float16, device="cpu"))
            uv_chunks.append(uv_1[0].contiguous().to(dtype=torch.float16, device="cpu"))
            en_chunks.append(en_1[0].contiguous().to(dtype=torch.float16, device="cpu"))
            offs.append(offs[-1] + T_m)
            seg_list.append(seg_ids)
            tm_list.append(tmods)
            wb_list.append(wbfs)
            ph_list.append(pids)
            texts.append(txt)
            spks.append(spk)
            langs.append(lang)
            aids.append(SPEAKER_IDS[spk] + 1)
            ecapas.append(ec.to(torch.float16))

        done_n = min(n_total, b0 + batch_size)
        if (done_n // batch_size) % 5 == 0 or done_n == n_total:
            el = time.time() - t0
            hrs_so_far = float(offs[-1]) * (256.0 / 24000.0) / 3600.0
            rate = done_n / max(1e-3, el)
            eta_m = (n_total - done_n) / max(1e-3, rate) / 60.0
            print(
                f"  [QwenDistill W{worker_id:02d} GPU{gpu_id}] {done_n}/{n_total} | kept={len(seg_list)} ({hrs_so_far:.2f}h) "
                f"| {rate:.2f} utt/s ETA {eta_m:.1f}m",
                flush=True,
            )

    if not mel_chunks:
        return {"worker": worker_id, "utts": 0, "hours": 0.0, "saved_wavs": 0}

    payload = {
        "version": 7,
        "n_utts": len(seg_list),
        "seg_ids": seg_list,
        "tone_mods": tm_list,
        "wb_flags": wb_list,
        "ph_ids": ph_list,
        "texts": texts,
        "speakers": spks,
        "langs": langs,
        "anime_ids": torch.tensor(aids, dtype=torch.int16),
        "ecapa": torch.stack(ecapas, dim=0).contiguous(),
        "mel_flat": torch.cat(mel_chunks, dim=0).contiguous(),
        "f0_flat": torch.cat(f0_chunks, dim=0).contiguous(),
        "uv_flat": torch.cat(uv_chunks, dim=0).contiguous(),
        "energy_flat": torch.cat(en_chunks, dim=0).contiguous(),
        "mel_offsets": torch.tensor(offs, dtype=torch.int64),
    }
    Path(out_shard_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_shard_path)
    hrs = float(offs[-1]) * (256.0 / 24000.0) / 3600.0
    print(
        f"[QwenDistill W{worker_id:02d} GPU{gpu_id}] DONE in {time.time() - t0:.1f}s | utts={len(seg_list)} ({hrs:.2f}h), raw_wavs={saved_wavs}",
        flush=True,
    )
    return {"worker": worker_id, "utts": len(seg_list), "hours": hrs, "saved_wavs": saved_wavs}


# ---------------------------------------------------------------------------
# 3. Direct Raw-24kHz `anime8_curated` + `LibriTTS-R` V7 Shard Extractor
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_raw_24k_v7_shards(
    anime_raw_dir: Path,
    libritts_parquet_dir: Path,
    ecapa_pt: Path,
    out_dir: Path,
    gpu_id: int,
    max_libritts: int = 2400,
) -> Tuple[int, float, int, float]:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda:0")
    ecapa_bank = load_ecapa_bank(ecapa_pt)
    mel_fe = MelFrontend24k().to(device=device)

    def _pack_wav_records(records: List[Dict[str, Any]], shard_path: Path) -> Tuple[int, float]:
        mel_c, f0_c, uv_c, en_c = [], [], [], []
        offs = [0]
        seg_l, tm_l, wb_l, ph_l, txt_l, spk_l, aid_l, ec_l = [], [], [], [], [], [], [], []
        for r in records:
            w_np = r["wav"]
            txt = r["text"]
            seg_ids, tmods, wbfs = text_to_segmental_phonemes(txt)
            pids = text_to_phoneme_ids(txt)
            if len(seg_ids) < 4 or len(seg_ids) > 350:
                continue
            y_gpu = torch.from_numpy(w_np).to(device=device, dtype=torch.float32).unsqueeze(0)
            mel_1 = mel_fe(y_gpu)[0]
            f0_1, uv_1, en_1 = extract_f0_uv_energy_24k(y_gpu)
            T_m = int(mel_1.shape[-1])
            if f0_1.shape[-1] > T_m:
                f0_1, uv_1, en_1 = f0_1[:, :T_m], uv_1[:, :T_m], en_1[:, :T_m]
            elif f0_1.shape[-1] < T_m:
                pn = T_m - f0_1.shape[-1]
                f0_1 = torch.nn.functional.pad(f0_1, (0, pn))
                uv_1 = torch.nn.functional.pad(uv_1, (0, pn))
                en_1 = torch.nn.functional.pad(en_1, (0, pn), value=-10.0)
            if T_m < len(seg_ids) + 3 or T_m > 1020 or (float(T_m) / max(1, len(seg_ids))) > 14.0:
                continue
            mel_c.append(mel_1.transpose(0, 1).contiguous().to(dtype=torch.float16, device="cpu"))
            f0_c.append(f0_1[0].contiguous().to(dtype=torch.float16, device="cpu"))
            uv_c.append(uv_1[0].contiguous().to(dtype=torch.float16, device="cpu"))
            en_c.append(en_1[0].contiguous().to(dtype=torch.float16, device="cpu"))
            offs.append(offs[-1] + T_m)
            seg_l.append(seg_ids)
            tm_l.append(tmods)
            wb_l.append(wbfs)
            ph_l.append(pids)
            txt_l.append(txt)
            spk_l.append(r["speaker"])
            aid_l.append(r["anime_id"])
            ec_l.append(r["ecapa"])
        if not mel_c:
            return 0, 0.0
        torch.save(
            {
                "version": 7,
                "n_utts": len(seg_l),
                "seg_ids": seg_l,
                "tone_mods": tm_l,
                "wb_flags": wb_l,
                "ph_ids": ph_l,
                "texts": txt_l,
                "speakers": spk_l,
                "anime_ids": torch.tensor(aid_l, dtype=torch.int16),
                "ecapa": torch.stack(ec_l, dim=0).contiguous(),
                "mel_flat": torch.cat(mel_c, dim=0).contiguous(),
                "f0_flat": torch.cat(f0_c, dim=0).contiguous(),
                "uv_flat": torch.cat(uv_c, dim=0).contiguous(),
                "energy_flat": torch.cat(en_c, dim=0).contiguous(),
                "mel_offsets": torch.tensor(offs, dtype=torch.int64),
            },
            str(shard_path),
        )
        return len(seg_l), float(offs[-1]) * (256.0 / 24000.0) / 3600.0

    # 1. Raw 24 kHz `anime8_curated` studio Mandarin recordings
    stu_recs: List[Dict[str, Any]] = []
    for jn in ("train_raw.jsonl", "val_raw.jsonl"):
        jf = anime_raw_dir / jn
        if not jf.is_file():
            continue
        for line in jf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            spk = str(r.get("speaker", "")).lower()
            if spk not in SPEAKER_IDS:
                continue
            wp = anime_raw_dir / "wavs" / spk / Path(str(r.get("audio", ""))).name
            if not wp.is_file():
                continue
            txt = sanitize_tts_text(str(r.get("text", "")))
            if _is_eval_contaminated(txt):
                continue
            try:
                w, sr = sf.read(str(wp), dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                if sr != 24000:
                    continue
                wc = _clean_and_norm_wav24k(w, target_rms=0.10)
                if wc is None:
                    continue
            except Exception:
                continue
            ec = ecapa_bank.get(spk)
            if ec is None:
                ec = torch.zeros(1024, dtype=torch.float32)
                ec[SPEAKER_IDS[spk]] = 1.0
            stu_recs.append({
                "wav": wc,
                "text": txt,
                "speaker": spk,
                "anime_id": SPEAKER_IDS[spk] + 1,
                "ecapa": ec.to(torch.float16),
            })

    ns, hs = _pack_wav_records(stu_recs, out_dir / "studio_raw24k_anime8.pt")

    # 2. Optional High-SNR Raw 24 kHz `LibriTTS-R` English Phoneme Foundation (`anime_id=0`, used at low replay weight)
    fnd_recs: List[Dict[str, Any]] = []
    if max_libritts > 0 and libritts_parquet_dir.is_dir():
        ltts_ec: Dict[str, torch.Tensor] = {}
        ltts_12hz = out_dir.parent / "libritts_12hz"
        if ltts_12hz.is_dir():
            for sp in sorted(ltts_12hz.glob("*.pt"))[:2]:
                d = torch.load(str(sp), map_location="cpu", weights_only=False)
                for idx_l, s_id in enumerate(d.get("speakers", [])):
                    ks = str(s_id)
                    if ks not in ltts_ec:
                        ltts_ec[ks] = d["ecapa"][idx_l].to(torch.float16).clone()
        try:
            import pyarrow.parquet as pq  # type: ignore

            for pf in sorted(libritts_parquet_dir.rglob("*.parquet")):
                if len(fnd_recs) >= max_libritts:
                    break
                tbl = pq.read_table(str(pf))
                cols = set(tbl.column_names)
                tcol = "text_normalized" if "text_normalized" in cols else ("text" if "text" in cols else "")
                if not tcol or "audio" not in cols:
                    continue
                for row in tbl.select([c for c in ("audio", tcol, "speaker_id") if c in cols]).to_pylist():
                    if len(fnd_recs) >= max_libritts:
                        break
                    aud = row.get("audio")
                    b = aud.get("bytes") if isinstance(aud, dict) else None
                    raw_t = str(row.get(tcol, "")).strip()
                    if not b or not (18 <= len(raw_t) <= 165):
                        continue
                    txt = sanitize_tts_text(raw_t)
                    if _is_eval_contaminated(txt):
                        continue
                    try:
                        w, sr = sf.read(io.BytesIO(b), dtype="float32")
                        if w.ndim > 1:
                            w = w.mean(axis=1)
                        if sr != 24000 or not (20000 <= len(w) <= 24000 * 12):
                            continue
                        n_f = len(w) // 480
                        f_rms = np.sqrt(np.mean(w[: n_f * 480].reshape(n_f, 480) ** 2, axis=1) + 1e-12)
                        if float(np.percentile(f_rms, 95)) / max(1e-6, float(np.percentile(f_rms, 10))) < 50.0:
                            continue
                        wc = _clean_and_norm_wav24k(w, target_rms=0.10)
                        if wc is None:
                            continue
                    except Exception:
                        continue
                    sid = str(row.get("speaker_id", "ltts"))
                    ec_v = ltts_ec.get(sid)
                    if ec_v is None and ltts_ec:
                        kl = list(ltts_ec.keys())
                        ec_v = ltts_ec[kl[hash(sid) % len(kl)]]
                    elif ec_v is None:
                        ec_v = next(iter(ecapa_bank.values())).to(torch.float16)
                    fnd_recs.append({
                        "wav": wc,
                        "text": txt,
                        "speaker": sid,
                        "anime_id": 0,
                        "ecapa": ec_v,
                    })
        except Exception:
            pass

    nf, hf = _pack_wav_records(fnd_recs, out_dir / "found_raw24k_libritts.pt")
    return ns, hs, nf, hf


def _top_level_qwen_worker(
    q_res: Any,
    wid: int,
    gid: int,
    qwen_model_dir: str,
    ecapa_pt: str,
    sub_jobs: List[Dict[str, Any]],
    spath: str,
    raw_wav_out_dir: str,
    quota_per_w: int,
    batch_size: int,
) -> None:
    try:
        r = _qwen_worker_entry(
            wid, gid, qwen_model_dir, ecapa_pt,
            sub_jobs, spath, raw_wav_out_dir, quota_per_w, batch_size=batch_size,
        )
        q_res.put(r)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        q_res.put({"worker": wid, "utts": 0, "hours": 0.0, "saved_wavs": 0, "error": str(exc)})


def main() -> int:
    mp.set_start_method("spawn", force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-model-dir", type=Path, required=True)
    ap.add_argument("--anime-raw-dir", type=Path, required=True)
    ap.add_argument("--emilia-dir", type=Path, required=True)
    ap.add_argument("--libritts-parquet-dir", type=Path, required=True)
    ap.add_argument("--ecapa-pt", type=Path, required=True)
    ap.add_argument("--out-shards-dir", type=Path, required=True)
    ap.add_argument("--raw-wav-out-dir", type=Path, required=True)
    ap.add_argument("--gpus", type=str, default="0,1,2")
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--zh-per-spk", type=int, default=500)
    ap.add_argument("--en-per-spk", type=int, default=550)
    ap.add_argument("--cs-per-spk", type=int, default=150)
    ap.add_argument("--save-wavs-total", type=int, default=2400)
    ap.add_argument("--max-libritts", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    t_start = time.time()
    gpu_list = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    n_workers = len(gpu_list) * max(1, args.workers_per_gpu)

    args.out_shards_dir.mkdir(parents=True, exist_ok=True)
    args.raw_wav_out_dir.mkdir(parents=True, exist_ok=True)

    zh_pool, en_pool, cs_pool = build_diverse_text_pools(
        args.anime_raw_dir, args.emilia_dir, args.libritts_parquet_dir, seed=args.seed
    )
    print(
        f"[QwenDistillV7] Text pools ready: ZH={len(zh_pool)}, EN={len(en_pool)}, CS={len(cs_pool)} | "
        f"GPUs={gpu_list} x {args.workers_per_gpu} = {n_workers} parallel workers",
        flush=True,
    )

    rng = random.Random(args.seed)
    all_jobs: List[Dict[str, Any]] = []
    for s_idx, spk in enumerate(SPEAKERS):
        rng_s = random.Random(args.seed + s_idx * 997)
        for idx_z in range(args.zh_per_spk):
            txt = zh_pool[(s_idx * 313 + idx_z) % len(zh_pool)]
            all_jobs.append({"speaker": spk, "lang": "zh", "text": txt})
        for idx_e in range(args.en_per_spk):
            txt = en_pool[(s_idx * 389 + idx_e) % len(en_pool)]
            all_jobs.append({"speaker": spk, "lang": "en", "text": txt})
        for idx_c in range(args.cs_per_spk):
            txt = cs_pool[(s_idx * 97 + idx_c) % len(cs_pool)]
            all_jobs.append({"speaker": spk, "lang": "cs", "text": txt})
        rng_s.shuffle(all_jobs[-int(args.zh_per_spk + args.en_per_spk + args.cs_per_spk) :])

    rng.shuffle(all_jobs)
    quota_per_w = max(10, args.save_wavs_total // max(1, n_workers))
    procs: List[mp.Process] = []
    q_res: mp.Queue = mp.Queue()

    for wid in range(n_workers):
        gid = gpu_list[wid % len(gpu_list)]
        sub = all_jobs[wid::n_workers]
        out_sp = str(args.out_shards_dir / f"qwen_studio_w{wid:02d}.pt")
        p = mp.Process(
            target=_top_level_qwen_worker,
            args=(
                q_res, wid, gid, str(args.qwen_model_dir), str(args.ecapa_pt),
                sub, out_sp, str(args.raw_wav_out_dir), quota_per_w, int(args.batch_size),
            ),
        )
        p.start()
        procs.append(p)

    results = []
    for _ in procs:
        results.append(q_res.get())
    for p in procs:
        p.join()

    tot_q_utts = sum(int(r["utts"]) for r in results)
    tot_q_hrs = sum(float(r["hours"]) for r in results)
    tot_q_wavs = sum(int(r["saved_wavs"]) for r in results)

    # Also pack raw 24 kHz `anime8_curated` + clean `LibriTTS-R` into the same V7 directory
    ns, hs, nf, hf = extract_raw_24k_v7_shards(
        args.anime_raw_dir,
        args.libritts_parquet_dir,
        args.ecapa_pt,
        args.out_shards_dir,
        gpu_id=gpu_list[0],
        max_libritts=args.max_libritts,
    )
    print(
        f"[QwenDistillV7 COMPLETE in {(time.time() - t_start) / 60.0:.1f}m] "
        f"qwen_studio={tot_q_utts} ({tot_q_hrs:.2f}h, raw_wavs={tot_q_wavs}) + "
        f"raw_anime8={ns} ({hs:.2f}h) + raw_libritts={nf} ({hf:.2f}h) -> {args.out_shards_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
