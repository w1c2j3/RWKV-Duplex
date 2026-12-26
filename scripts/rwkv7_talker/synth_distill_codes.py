#!/usr/bin/env python3
"""8-GPU parallel 12Hz 16-RVQ teacher code synthesizer using Qwen3-TTS-12Hz-0.6B-Anime8.

Skips waveform decoding completely: extracts exact `[T, 16]` teacher RVQ codes straight from
`Qwen3TTSForConditionalGeneration.generate(...)`, achieving high throughput on 8x MI250.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]

SPEAKERS = [
    "march7th",
    "furina",
    "firefly",
    "kafka",
    "silverwolf",
    "zhongli",
    "danheng",
    "aventurine",
]

EMO_TAG_RE = re.compile(r"\[[^\]]{1,8}\]\s*")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S)
CLEAN_SPACE_RE = re.compile(r"\s+")
BAD_TEXT_RE = re.compile(
    r"(https?://|```|\{.*\}|<\|.*?\|>|<think|</think|<tool|User:|Assistant:|System:|http|www\.|@|#|\\n|__|^\s*\d+[\.\、\)）])",
    re.I,
)
SPLIT_RE = re.compile(r"(?<=[。！？!?])")


def clean_sentence(s: str) -> str:
    s = THINK_BLOCK_RE.sub("", s)
    s = EMO_TAG_RE.sub("", s)
    s = s.replace("\u3000", " ").replace("\r", " ").replace("\n", " ")
    s = CLEAN_SPACE_RE.sub(" ", s).strip()
    s = s.strip('"\'“”‘’()（）')
    return s


def is_good_tts_text(s: str) -> bool:
    if len(s) < 6 or len(s) > 56:
        return False
    if BAD_TEXT_RE.search(s):
        return False
    # Must contain at least 5 Chinese characters and mostly natural spoken Chinese/punctuation
    zh_cnt = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    if zh_cnt < 5 or zh_cnt / max(1, len(s)) < 0.65:
        return False
    sym_cnt = sum(1 for ch in s if ch in "*_`~^|<>$[]{}()/\\=+:：")
    if sym_cnt > 0:
        return False
    return True


def build_synthetic_edge_prompts() -> List[str]:
    """Curated templates covering numbers, temperatures, dates, prices, bilingual tech terms, and emotions."""
    cities = ["成都", "重庆", "北京", "上海", "杭州", "深圳", "广州", "南京", "西安", "苏州", "武汉", "厦门"]
    weathers = ["多云转晴", "小阵雨", "晴朗微风", "局部雷阵雨", "阴有小雨", "晴间多云"]
    out: List[str] = []
    rng = random.Random(20261224)
    for _ in range(300):
        c = rng.choice(cities)
        w = rng.choice(weathers)
        lo = rng.randint(-3, 22)
        hi = lo + rng.randint(5, 13)
        m = rng.randint(1, 12)
        d = rng.randint(1, 28)
        out.append(f"{c}{m}月{d}日{w}，气温{lo}度到{hi}度，出门记得注意添减衣物。")
    for _ in range(250):
        h = rng.randint(6, 23)
        mn = rng.choice([0, 5, 10, 15, 20, 30, 40, 45, 50])
        price = rng.choice([18, 25, 39, 68, 99, 128, 256, 399, 520, 1299])
        out.append(f"已经帮你记好了，今天{h}点{mn:02d}分出发，预算大概{price}块钱左右。")
    tech_lines = [
        "这个模型的显存占用只有四点五G，在普通显卡上也能流畅运行。",
        "我们把延迟从两秒压到了三百毫秒左右，对话听起来自然多了。",
        "如果支持Wi-Fi和蓝牙直连，出门带着手机也能随时语音聊天。",
        "你可以试试切换成芙宁娜或者钟离的声音，每个人的语气都不一样。",
        "别着急，慢慢说就行，我在认真听着呢，有需要随时打断我。",
        "今晚加班辛苦啦，回去洗个热水澡早点睡，明天再接着忙。",
        "傍晚去江边吹吹风拍几张晚霞照片，光线柔和特别出片。",
        "明天上午九点半开会，下午两点还有一次版本测试，别忘了带电脑。",
        "这次量化采用的是W8A16格式，速度提升很明显而且音质几乎没损失。",
        "帮我查一下附近评分最高的火锅店，最好步行十分钟以内能到。",
    ]
    out.extend(tech_lines * 20)
    return out


def collect_prompt_pool(duplex_data_dir: Path, max_prompts: int, seed: int = 42) -> List[str]:
    seen = set()
    pool: List[str] = []

    def add_text(raw: str) -> None:
        raw = clean_sentence(raw)
        if not raw:
            return
        # Also split overly long paragraphs into natural 1-2 sentence chunks
        if len(raw) <= 64:
            cands = [raw]
        else:
            parts = [p.strip() for p in SPLIT_RE.split(raw) if p.strip()]
            cands = []
            buf = ""
            for p in parts:
                if len(buf) + len(p) <= 58:
                    buf += p
                else:
                    if buf:
                        cands.append(buf)
                    buf = p
            if buf:
                cands.append(buf)
        for c in cands:
            c = clean_sentence(c)
            if is_good_tts_text(c) and c not in seen:
                seen.add(c)
                pool.append(c)

    # 1. Curated edge-case templates (numbers, dates, weather, tech)
    for t in build_synthetic_edge_prompts():
        add_text(t)

    # 2. Conversational Chinese responses from ~/rwkv-duplex-v4/data/
    jsonl_sources = [
        duplex_data_dir / "puff_1p5b/train_puff_1p5b.jsonl",
        duplex_data_dir / "stage_b_shards/smoothconv_b1_train.jsonl",
        duplex_data_dir / "stage_b_shards/smoothconv_b2_human_cands.jsonl",
        duplex_data_dir / "stage_b_shards/b2_train_manifest_v2.jsonl",
        duplex_data_dir / "stage_b_shards/b2_teacher_gold.jsonl",
        duplex_data_dir / "stage_b_shards/b2_human_gold.jsonl",
    ]
    role_re = re.compile(r"(?:User|Assistant):\s*")
    for src in jsonl_sources:
        if not src.is_file():
            continue
        with src.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                # Format A: {"segments": [{"text": "..."}]}
                if "segments" in obj and isinstance(obj["segments"], list):
                    for seg in obj["segments"]:
                        txt = seg.get("text", "")
                        if "System:" in txt:
                            continue
                        txt = THINK_BLOCK_RE.sub("", txt)
                        for part in role_re.split(txt):
                            add_text(part)
                # Format B: {"turns": [{"text": ..., "target": ...}]}
                if "turns" in obj and isinstance(obj["turns"], list):
                    for trn in obj["turns"]:
                        if isinstance(trn, dict):
                            for key in ("text", "target", "reply", "assistant", "transcript"):
                                val = trn.get(key)
                                if isinstance(val, str):
                                    add_text(val)
                # Format C: direct fields
                for key in ("target", "assistant", "reply", "text", "transcript", "spoken_text", "user_text"):
                    val = obj.get(key)
                    if isinstance(val, str):
                        add_text(val)

    rng = random.Random(seed)
    rng.shuffle(pool)
    if max_prompts > 0:
        pool = pool[:max_prompts]
    return pool


def run_worker(args: argparse.Namespace) -> None:
    rank = int(args.rank)
    world = int(args.world_size)
    dev = args.device or (f"cuda:{rank % max(1, torch.cuda.device_count())}" if torch.cuda.is_available() else "cpu")

    # Read prebuilt job manifest (text + speaker)
    jobs_path = Path(args.jobs_jsonl)
    all_jobs: List[Tuple[str, str]] = []
    with jobs_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                all_jobs.append((obj["speaker"], obj["text"]))

    my_jobs = all_jobs[rank::world]
    out_path = Path(args.out_dir) / f"distill_codes_rank{rank}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support
    done_keys = set()
    if out_path.is_file():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        o = json.loads(line)
                        done_keys.add((o["speaker"], o["text"]))
                    except Exception:
                        pass
    todo = [j for j in my_jobs if j not in done_keys]
    # Sort by text length to minimize padding inside batches!
    todo.sort(key=lambda x: len(x[1]))

    print(
        f"[rank {rank}] total={len(my_jobs)} done={len(done_keys)} todo={len(todo)} on {dev}",
        flush=True,
    )
    if not todo:
        return

    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    wrap = Qwen3TTSModel.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=dev,
    )
    wrap.model.eval()

    bs = int(args.batch_size)
    kept = 0
    dropped = 0
    t0 = time.perf_counter()

    with out_path.open("a", encoding="utf-8") as fout:
        for i in range(0, len(todo), bs):
            batch = todo[i : i + bs]
            speakers = [s for s, _ in batch]
            texts = [t for _, t in batch]
            max_len_chars = max(len(t) for t in texts)
            # Dynamic max_new_tokens cap saves huge time on short utterances (~3.5 frames/char + margin)
            max_new = min(220, max(48, int(max_len_chars * 4.2) + 24))

            try:
                input_ids = wrap._tokenize_texts([wrap._build_assistant_text(t) for t in texts])
                with torch.no_grad():
                    codes_list, _ = wrap.model.generate(
                        input_ids=input_ids,
                        instruct_ids=[None] * len(texts),
                        languages=["Chinese"] * len(texts),
                        speakers=speakers,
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
            except Exception as e:
                print(f"[rank {rank}] batch {i} error: {e}", flush=True)
                continue

            for spk, txt, codes in zip(speakers, texts, codes_list):
                T = int(codes.shape[0])
                n_ch = max(1, len(txt))
                ratio = T / float(n_ch)
                # Sanity filter: 12.5 Hz -> normal Chinese speech is ~1.6 to 4.5 frames/char
                if T < 8 or T >= max_new - 1 or ratio < 1.1 or ratio > 6.0:
                    dropped += 1
                    continue
                rec = {
                    "speaker": spk,
                    "text": txt,
                    "dur_s": round(T / 12.5, 2),
                    "audio_codes": codes.cpu().tolist(),
                    "source": "distill_anime8",
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
            fout.flush()

            if (i // bs) % 10 == 0 or i + bs >= len(todo):
                dt = max(0.01, time.perf_counter() - t0)
                rate = (kept + dropped) / dt
                eta_m = (len(todo) - (i + len(batch))) / max(rate, 1e-3) / 60.0
                print(
                    f"[rank {rank}] {min(i + bs, len(todo))}/{len(todo)} "
                    f"kept={kept} drop={dropped} rate={rate:.2f} utt/s ETA={eta_m:.1f}m",
                    flush=True,
                )

    print(f"[rank {rank}] DONE kept={kept} dropped={dropped} elapsed={(time.perf_counter()-t0)/60:.1f}m", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prepare", "worker", "merge"], required=True)
    ap.add_argument("--duplex-data-dir", default=str(ROOT / "models/datasets"))
    ap.add_argument("--model-dir", default=str(ROOT / "models/Qwen3-TTS-12Hz-0.6B-Anime8/best"))
    ap.add_argument("--jobs-jsonl", default=str(ROOT / "models/datasets/distill_jobs.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "models/datasets/distill"))
    ap.add_argument("--merged-out", default=str(ROOT / "models/datasets/distill_codes_all.jsonl"))
    ap.add_argument("--target-utterances", type=int, default=24000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    if args.mode == "prepare":
        pool = collect_prompt_pool(Path(args.duplex_data_dir), max_prompts=args.target_utterances)
        jobs_p = Path(args.jobs_jsonl)
        jobs_p.parent.mkdir(parents=True, exist_ok=True)
        with jobs_p.open("w", encoding="utf-8") as f:
            for idx, txt in enumerate(pool):
                spk = SPEAKERS[idx % len(SPEAKERS)]
                f.write(json.dumps({"speaker": spk, "text": txt}, ensure_ascii=False) + "\n")
        print(f"[prepare] Collected {len(pool)} unique Chinese prompts across {len(SPEAKERS)} speakers -> {jobs_p}")
    elif args.mode == "worker":
        run_worker(args)
    elif args.mode == "merge":
        out_dir = Path(args.out_dir)
        merged = Path(args.merged_out)
        n = 0
        by_spk = {s: 0 for s in SPEAKERS}
        with merged.open("w", encoding="utf-8") as fout:
            for p in sorted(out_dir.glob("distill_codes_rank*.jsonl")):
                with p.open("r", encoding="utf-8") as fin:
                    for line in fin:
                        if line.strip():
                            o = json.loads(line)
                            by_spk[o["speaker"]] = by_spk.get(o["speaker"], 0) + 1
                            fout.write(line)
                            n += 1
        print(f"[merge] Merged {n} utterances -> {merged} | per-speaker={by_spk}")


if __name__ == "__main__":
    main()
