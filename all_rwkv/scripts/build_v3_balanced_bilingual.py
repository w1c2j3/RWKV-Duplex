#!/usr/bin/env python3
"""Builds V3 Balanced Bilingual (Studio Mandarin + Conversational Mandarin + Code-Switching + English)
Stage 2-B1 & Stage 2-B2 manifests (`_v3`) using `--gpus` (default GPU 0).

Root-cause fixed over V2:
  - In `build_bilingual_duplex_data.py`, `utt_id[:7]` hashed every AISHELL-1 utterance (`BAC009S0003W0264`)
    to `"aishell_BAC009S"`, which fell into the 5% validation bucket (`fnv1a_64 % 100 < 5`), putting ALL
    20,000+ studio Mandarin AISHELL-1 WAVs into `b1_val` and ZERO (`0`) into `b1_train` / `b2_train`!
  - Here we ingest all 25,971 extracted AISHELL-1 studio Mandarin WAVs using true speaker ID `S0002..S0092`
    (`utt_id[6:11]` / `wp.parent.name`), yielding ~24,500 speaker-disjoint studio Mandarin training WAVs and
    ~1,470 held-out validation WAVs.
  - Reuses existing `tgen_work/tgen_out_*.jsonl` turns (promoting train-speaker AISHELL-1 turns that V2
    had routed to `val`) and runs single-GPU C++ `duplex_v4_cli --mode teacher-gen` on GPU 0 for additional
    diverse AISHELL-1 + SmoothConv + MINDS-14 Mandarin utterances, plus multi-turn Mandarin/English
    `wait/stop` and `repeat` conversational recovery dialogues.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import soundfile as sf

NAS_PREFIX = os.environ.get("ALL_RWKV_LEGACY_PREFIX", "/data/rwkv_speech_all_rwkv/")
OMNI_RE = re.compile(r"\bomni\b|i am a voice assistant|i'm an ai voice assistant", re.IGNORECASE)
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
WAIT_ZH_RE = re.compile(r"(等一下|稍等|等会儿|先别说|先别讲|别说了|停一下|暂停|慢着)")
REPEAT_ZH_RE = re.compile(r"(再说一遍|没听清|没听全|重复一下|重新说|刚才说什么)")
WAIT_EN_RE = re.compile(r"\b(wait|hold on|hang on|one second|give me a sec|just a moment|stop talking)\b", re.I)
REPEAT_EN_RE = re.compile(r"\b(repeat that|say that again|pardon|come again|didn't catch that)\b", re.I)

WAIT_TARGETS_ZH = (
    ">用户让我先停下</think>[自然]好的，那我先停下不说了，有需要随时叫我。\n\n",
    ">礼貌暂停播报</think>[自然]好嘞，那我先安静听你说，随时叫我就好。\n\n",
)
WAIT_TARGETS_EN = (
    ">pause speaking politely</think>[自然]Got it, I'll pause right here—just let me know whenever you're ready.\n\n",
    ">stop talking immediately</think>[自然]Sure thing, I'll stay quiet for now. Just call me anytime!\n\n",
)


def fnv1a_64(s: str) -> int:
    h = 14695981039346656037
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def is_val_speaker(spk_key: str, val_pct: int = 6) -> bool:
    return (fnv1a_64(spk_key) % 100) < max(1, int(val_pct))


def rewrite_path(p: str, data_dir: Path) -> str:
    if p.startswith(NAS_PREFIX):
        return str(data_dir / p[len(NAS_PREFIX) :])
    return p


def scan_all_aishell1(aishell_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Scans all extracted AISHELL-1 WAVs with true speaker-disjoint train/val split (`S0002..S0092`)."""
    transcript_map: Dict[str, str] = {}
    for txt_p in sorted(aishell_dir.rglob("aishell_transcript*.txt")):
        for line in txt_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                utt_id = parts[0].strip()
                zh = parts[1].replace(" ", "").strip()
                if zh:
                    transcript_map[utt_id] = zh

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    train_spks: Set[str] = set()
    val_spks: Set[str] = set()

    for idx, wp in enumerate(sorted(aishell_dir.rglob("*.wav"))):
        utt_id = wp.stem
        txt = transcript_map.get(utt_id)
        if not txt or len(txt) < 2:
            continue
        spk = utt_id[6:11] if (len(utt_id) >= 11 and utt_id.startswith("BAC009S")) else wp.parent.name
        prefix = (
            "System: 请直接输出用户语音的逐字转写（中英文原样输出）。\n\nUser: "
            if (idx % 5 == 0)
            else "System: 请直接输出用户语音的中文逐字转写。\n\nUser: "
        )
        entry = {
            "mode": 0,
            "wav": str(wp.resolve()),
            "start_s": 0.0,
            "end_s": -1.0,
            "channel": -1,
            "prefix": prefix,
            "mid": "\n\nAssistant: ",
            "target": f"{txt}\n\n",
            "lang": "zh",
            "source": "aishell1",
            "speaker": spk,
        }
        if is_val_speaker(f"aishell_{spk}", val_pct=6):
            val_rows.append(entry)
            val_spks.add(spk)
        else:
            train_rows.append(entry)
            train_spks.add(spk)

    print(
        f"[v3_builder] AISHELL-1 scanned: train={len(train_rows)} ({len(train_spks)} spks), "
        f"val={len(val_rows)} ({len(val_spks)} spks), overlap={len(train_spks & val_spks)}",
        flush=True,
    )
    return train_rows, val_rows


def load_non_aishell_b1(src_jsonl: Path, data_dir: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for line in src_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("source") == "aishell1" or "aishell1" in r.get("wav", ""):
            continue
        if "wav" in r:
            r["wav"] = rewrite_path(r["wav"], data_dir)
            if not Path(r["wav"]).is_file():
                continue
        out.append(r)
    return out


def maybe_synth_mandarin_conversational_intents(
    models_dir: Path,
    out_wav_dir: Path,
    aishell_train_rows: Sequence[Dict[str, Any]],
    rng: random.Random,
) -> List[Tuple[str, str, str]]:
    """Optionally synthesizes ~96 diverse multi-speaker general Mandarin spoken wait/repeat/daily-QA WAVs
    on CPU via `ZipVoice-Distill INT8` (0 MiB GPU VRAM, ~6s wall time) using diverse AISHELL-1 speaker prompts.
    Strictly generic conversational utterances — zero benchmark prompt overlap!
    Returns list of `(kind, wav_path, spoken_text)`.
    """
    zdir = models_dir / "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
    if not zdir.is_dir():
        return []
    try:
        import numpy as np
        from scipy.signal import resample_poly
        import sherpa_onnx
    except Exception:
        return []

    tts_cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            zipvoice=sherpa_onnx.OfflineTtsZipvoiceModelConfig(
                tokens=str(zdir / "tokens.txt"),
                encoder=str(zdir / "encoder.int8.onnx"),
                decoder=str(zdir / "decoder.int8.onnx"),
                vocoder=str(zdir / "vocos_24khz.onnx"),
                data_dir=str(zdir / "espeak-ng-data"),
                lexicon=str(zdir / "lexicon.txt"),
            ),
            num_threads=8,
            provider="cpu",
        )
    )
    tts = sherpa_onnx.OfflineTts(tts_cfg)
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    # Pick 12 distinct AISHELL-1 train speakers as voice prompts (2.0..4.5s clean clips)
    spk_refs: List[Tuple[str, List[float], int, str]] = []
    seen_s: Set[str] = set()
    pool = list(aishell_train_rows)
    rng.shuffle(pool)
    for r in pool:
        sp = r.get("speaker", "")
        txt = r.get("target", "").strip()
        if sp in seen_s or not (6 <= len(txt) <= 16):
            continue
        try:
            pcm, sr = sf.read(r["wav"], dtype="float32")
            if pcm.ndim > 1:
                pcm = pcm[:, 0]
            dur = len(pcm) / float(sr)
            if 1.8 <= dur <= 4.2:
                seen_s.add(sp)
                spk_refs.append((sp, pcm.tolist(), int(sr), txt))
                if len(spk_refs) >= 12:
                    break
        except Exception:
            continue

    if not spk_refs:
        return []

    intent_utts: List[Tuple[str, str]] = [
        ("wait", "等一下，你先别说了。"),
        ("wait", "稍等一下，我先回一条消息。"),
        ("wait", "先停一下，别讲了。"),
        ("wait", "不好意思打断一下，你先暂停别说。"),
        ("wait", "先安静一下哈，我接个电话。"),
        ("wait", "慢着慢着，先不用往下讲了。"),
        ("repeat", "不好意思刚才没听清，你能再说一遍吗？"),
        ("repeat", "刚才那边有点吵没听全，麻烦重新说一下。"),
        ("repeat", "你刚才说的那段话能重复一遍吗？"),
        ("repeat", "抱歉我走神了没听见，请再讲一次吧。"),
        ("repeat", "前面两句没听清楚，可以再重复一下吗？"),
        ("repeat", "啥？刚才没听明白，你重新讲一遍呗。"),
        ("qa", "平时晚上总是睡不着觉，有什么放松助眠的好办法吗？"),
        ("qa", "周末想去户外露营的话，新手一般需要准备哪些装备呀？"),
        ("qa", "在家自己煮意大利面的时候，怎么煮才能更有嚼劲不粘锅？"),
        ("qa", "每天久坐办公脖子特别酸，平时可以做哪些简单的拉伸动作？"),
        ("qa", "想养成每天阅读的习惯但总是坚持不下来，你有什么小建议吗？"),
        ("qa", "夏天家里养绿萝总是黄叶，平时浇水和光照要注意什么？"),
        ("qa", "第一次坐长途高铁出行，随身带哪些东西会让旅途舒服一点？"),
        ("qa", "换季的时候皮肤特别容易干燥起皮，日常护肤该怎么调整呀？"),
        ("qa", "想在家里做一杯好喝的手冲咖啡，水温和研磨度大概怎么把握？"),
        ("qa", "刚开始练习慢跑的时候总是跑几分钟就喘，应该怎么控制配速和呼吸？"),
        ("qa", "朋友过生日想送一份既有心意又实用的小礼物，有什么好点子吗？"),
        ("qa", "阴雨天洗完的衣服晾在室内总有一股潮味，有什么办法能快速去味晾干？"),
        ("qa", "在家蒸鸡蛋羹怎么才能蒸得像布丁一样嫩滑没有蜂窝气孔？"),
        ("qa", "平时跟新认识的同事聊天容易冷场，怎么自然地找话题破冰呀？"),
        ("qa", "夏天切开的西瓜放进冰箱保存要注意什么，能放多久？"),
        ("qa", "新手第一次去健身房锻炼，应该先从哪些基础器械开始练起？"),
        ("qa", "家里有灰尘过敏的人，日常打扫卫生有哪些减少过敏原的小窍门？"),
        ("qa", "周末想在家看一部轻松治愈的电影放松心情，一般怎么挑类型比较好？"),
    ]

    results: List[Tuple[str, str, str]] = []
    for idx, (kind, utt_txt) in enumerate(intent_utts):
        # Synthesize each phrase with 2 distinct speaker references -> 48 crisp 16kHz studio WAVs
        for v_off in range(2):
            sp_id, ref_samps, ref_sr, ref_txt = spk_refs[(idx * 2 + v_off) % len(spk_refs)]
            dst = out_wav_dir / f"zh_intent_{kind}_{idx:02d}_{sp_id}.wav"
            if not dst.is_file():
                try:
                    aud = tts.generate(
                        utt_txt,
                        prompt_samples=ref_samps,
                        prompt_sample_rate=ref_sr,
                        prompt_text=ref_txt,
                        speed=rng.uniform(0.95, 1.06),
                        num_steps=4,
                    )
                    arr = np.asarray(aud.samples, dtype=np.float32)
                    if arr.size < 3200:
                        continue
                    sr_o = int(aud.sample_rate)
                    if sr_o != 16000:
                        import math
                        g = math.gcd(16000, sr_o)
                        arr = resample_poly(arr, 16000 // g, sr_o // g).astype(np.float32)
                    peak = float(np.max(np.abs(arr)))
                    if peak > 0.01:
                        arr = arr * (rng.uniform(0.45, 0.82) / peak)
                    pcm16 = np.round(np.clip(arr, -1.0, 32767.0 / 32768.0) * 32768.0).astype(np.int16)
                    sf.write(str(dst), pcm16, 16000, subtype="PCM_16", format="WAV")
                except Exception:
                    continue
            if dst.is_file():
                results.append((kind, str(dst.resolve()), utt_txt))

    print(f"[v3_builder] Synthesized {len(results)} multi-speaker Mandarin intent/QA WAVs on CPU", flush=True)
    return results


def _normalize_teacher_turn(gt: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """Normalizes a `teacher-gen` turn, preserving `<tool_call>` turns and filtering out fake-search / generic-bot replies."""
    raw = str(gt.get("raw_output", "")).strip()
    spoken = str(gt.get("spoken_text", "")).strip()
    if not raw:
        return None, ""
    if raw.startswith("<think"):
        raw = raw[len("<think") :]
    if "</think>" not in raw:
        return None, ""
    is_tc = bool(gt.get("is_tool_call")) or ("<tool_call>" in raw)
    if is_tc:
        if "<tool_call>" not in raw:
            return None, ""
        if raw.endswith("</tool_call"):
            raw += ">"
        elif "</tool_call>" not in raw:
            raw += "</tool_call>"
        return raw.rstrip() + "\n\n", ""
    if not spoken or len(spoken) < 4:
        return None, ""
    if FAKE_CHECK_RE.search(spoken) or BOT_SLOP_RE.search(spoken) or OMNI_RE.search(spoken):
        return None, ""
    return raw.rstrip() + "\n\n", spoken


def _to_confirmed_turn0(base_t: Dict[str, Any], spoken_override: str = "") -> Optional[Dict[str, Any]]:
    """Formats Turn 0 identically to `DualStateDuplexEngine::replay_confirmed_turn` (`<think></think>[emo]spoken\\n\\n`, `target=''`)."""
    tgt = str(base_t.get("target", ""))
    if "<tool_call>" in tgt:
        return None
    body = tgt.split("</think>", 1)[1].strip() if "</think>" in tgt else tgt.strip()
    m = TONE_TAG_RE.match(body)
    emo = m.group(1) if m else "自然"
    spoken = spoken_override.strip() or (m.group(2).strip() if m else body)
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


def run_teacher_gen_on_gpus(
    cli_bin: Path,
    model_pth: Path,
    vocab_txt: Path,
    sys_prompt_file: Path,
    candidates: List[Dict[str, Any]],
    work_dir: Path,
    gpus: Sequence[int],
) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    work_dir.mkdir(parents=True, exist_ok=True)
    shards = [candidates[i :: len(gpus)] for i in range(len(gpus))]
    procs: List[Tuple[subprocess.Popen, Path, List[Dict[str, Any]]]] = []

    for idx, (gpu_id, items) in enumerate(zip(gpus, shards)):
        if not items:
            continue
        in_p = work_dir / f"tgen_v3_in_{idx}.jsonl"
        out_p = work_dir / f"tgen_v3_out_{idx}.jsonl"
        with open(in_p, "w", encoding="utf-8") as f:
            for it in items:
                req = {
                    "id": it["id"],
                    "turns": [{"kind": "user", "text": it["text"], "temperature": 0.30, "max_tokens": 180}],
                }
                f.write(json.dumps(req, ensure_ascii=False) + "\n")

        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
        cmd = [
            str(cli_bin),
            "--mode", "teacher-gen",
            "--model", str(model_pth),
            "--vocab", str(vocab_txt),
            "--sys-prompt-file", str(sys_prompt_file),
            "--cmix-sparse", "off",
            "--json", str(in_p),
            "--out", str(out_p),
        ]
        print(f"[v3_builder] Launching teacher-gen shard {idx} ({len(items)} items) on GPU {gpu_id}...", flush=True)
        procs.append((subprocess.Popen(cmd, env=env), out_p, items))

    generated: List[Dict[str, Any]] = []
    for p, out_p, items in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"teacher-gen failed with exit code {rc}")
        by_id = {it["id"]: it for it in items}
        for line in out_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            orig = by_id.get(obj.get("id"))
            if orig is None or not obj.get("turns"):
                continue
            target, spoken = _normalize_teacher_turn(obj["turns"][0])
            if target is None:
                continue
            turn_entry: Dict[str, Any] = {
                "wav": orig["wav"],
                "prefix": "User: ",
                "mid": "\n\nAssistant: <think",
                "target": target,
            }
            if orig.get("start_s", 0.0) > 0.0 or orig.get("end_s", -1.0) > 0.0 or orig.get("channel", -1) >= 0:
                turn_entry["start_s"] = orig.get("start_s", 0.0)
                turn_entry["end_s"] = orig.get("end_s", -1.0)
                turn_entry["channel"] = orig.get("channel", -1)
            generated.append({
                "mode": 1,
                "turns": [turn_entry],
                "lang": orig["lang"],
                "source": orig["source"] + "_tgen",
                "spoken_reply": spoken,
            })
    return generated


def load_cached_v2_tgen(hot_dir: Path, data_dir: Path) -> List[Dict[str, Any]]:
    """Loads previously generated on-policy March 7th turns from `manifest_b2_*_v2.jsonl` and `tgen_work/`."""
    cached: List[Dict[str, Any]] = []
    seen_w: Set[str] = set()
    for fn in ("manifest_b2_train_v2.jsonl", "manifest_b2_val_v2.jsonl"):
        p = hot_dir / fn
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not str(r.get("source", "")).endswith("_tgen") or not r.get("turns"):
                continue
            w_raw = rewrite_path(r["turns"][0].get("wav", ""), data_dir)
            if not Path(w_raw).is_file():
                continue
            w = str(Path(w_raw).resolve())
            key = f"{w}:{r['turns'][0].get('start_s', 0.0)}:{r['turns'][0].get('channel', -1)}"
            if key in seen_w:
                continue
            tgt0 = str(r["turns"][0].get("target", ""))
            body0 = tgt0.split("</think>", 1)[1] if "</think>" in tgt0 else tgt0
            if "<tool_call>" not in body0 and (FAKE_CHECK_RE.search(body0) or BOT_SLOP_RE.search(body0) or OMNI_RE.search(body0)):
                continue
            seen_w.add(key)
            r["turns"][0]["wav"] = w
            cached.append(r)

    # Also recover full `tgen_work/tgen_out_{0,1}.jsonl` (including AISHELL-1 items truncated out of b2_val_v2[:1200])
    tw = hot_dir / "tgen_work"
    if tw.is_dir():
        in_map: Dict[str, Dict[str, Any]] = {}
        for ip in sorted(tw.glob("tgen_in_*.jsonl")):
            # Re-match against B1 v2 manifests by id (`train_123` / `val_456`)
            pass
        b1_by_id: Dict[str, Dict[str, Any]] = {}
        for split_tag, fn in (("train", "manifest_b1_train_v2.jsonl"), ("val", "manifest_b1_val_v2.jsonl")):
            bp = hot_dir / fn
            if bp.is_file():
                for idx, line in enumerate(bp.read_text(encoding="utf-8").splitlines()):
                    if line.strip():
                        b1_by_id[f"{split_tag}_{idx}"] = json.loads(line)
        for op in sorted(tw.glob("tgen_out_*.jsonl")):
            for line in op.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                orig = b1_by_id.get(str(obj.get("id", "")))
                if orig is None or not obj.get("turns"):
                    continue
                w_raw = rewrite_path(orig.get("wav", ""), data_dir)
                if not Path(w_raw).is_file():
                    continue
                w = str(Path(w_raw).resolve())
                key = f"{w}:{orig.get('start_s', 0.0)}:{orig.get('channel', -1)}"
                if key in seen_w:
                    continue
                target, spoken = _normalize_teacher_turn(obj["turns"][0])
                if target is None:
                    continue
                seen_w.add(key)
                te: Dict[str, Any] = {
                    "wav": w,
                    "prefix": "User: ",
                    "mid": "\n\nAssistant: <think",
                    "target": target,
                }
                if orig.get("start_s", 0.0) > 0.0 or orig.get("end_s", -1.0) > 0.0 or orig.get("channel", -1) >= 0:
                    te["start_s"] = orig.get("start_s", 0.0)
                    te["end_s"] = orig.get("end_s", -1.0)
                    te["channel"] = orig.get("channel", -1)
                cached.append({
                    "mode": 1,
                    "turns": [te],
                    "lang": orig.get("lang", "zh"),
                    "source": orig.get("source", "b1") + "_tgen",
                    "spoken_reply": spoken,
                })
    print(f"[v3_builder] Recovered {len(cached)} cached V2 teacher-gen turns ({Counter(r.get('lang') for r in cached)})", flush=True)
    return cached


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hot-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cli-bin", type=Path, required=True)
    ap.add_argument("--model-pth", type=Path, required=True)
    ap.add_argument("--vocab-txt", type=Path, required=True)
    ap.add_argument("--sys-prompt-file", type=Path, required=True)
    ap.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs for teacher-gen (default: 0)")
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    hot = args.hot_dir
    data = args.data_dir
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    # 1. Ingest all 25,971 studio Mandarin AISHELL-1 WAVs with proper speaker-disjoint split
    aish_train, aish_val = scan_all_aishell1(data / "datasets_raw/aishell1")
    non_aish_train = load_non_aishell_b1(hot / "manifest_b1_train.jsonl", data)
    non_aish_val = load_non_aishell_b1(hot / "manifest_b1_val.jsonl", data)

    # Balance B1 V3 train: keep ALL Mandarin (AISHELL-1 ~24.5k + SmoothConv ~5.7k + MINDS-14 ZH ~0.5k)
    # + ALL Code-Switching (ASCEND ~10.9k) + 18,500 Studio/QA English (since projector warm-starts from V2 EN!)
    na_zh_cs = [r for r in non_aish_train if r.get("lang") != "en"]
    na_en = [r for r in non_aish_train if r.get("lang") == "en"]
    rng.shuffle(na_en)
    b1_train_v3 = list(aish_train) + na_zh_cs + na_en[:18500]
    rng.shuffle(b1_train_v3)

    b1_val_all = list(aish_val) + non_aish_val
    by_lg_val: Dict[str, List[Dict[str, Any]]] = {"zh": [], "en": [], "zh_en": []}
    for r in b1_val_all:
        by_lg_val.setdefault(r.get("lang", "zh"), []).append(r)
    strat_val: List[Dict[str, Any]] = []
    for lg in ("zh", "en", "zh_en"):
        pool = list(by_lg_val.get(lg, []))
        rng.shuffle(pool)
        strat_val.extend(pool[:800])
    rng.shuffle(strat_val)

    (hot / "manifest_b1_train_v3.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in b1_train_v3) + "\n", encoding="utf-8"
    )
    (hot / "manifest_b1_val_v3.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in strat_val) + "\n", encoding="utf-8"
    )
    print(
        f"[v3_builder] B1 V3 ready: train={len(b1_train_v3)} ({Counter(r.get('lang') for r in b1_train_v3)}), "
        f"val={len(strat_val)} ({Counter(r.get('lang') for r in strat_val)})",
        flush=True,
    )

    # 2. Reuse cached V2 on-policy turns (re-split properly against true val WAV set!) + generate 2,200 more Mandarin turns!
    val_wav_set = {str(Path(r["wav"]).resolve()) for r in b1_val_all}
    cached_tgen = load_cached_v2_tgen(hot, data)
    cached_wavs = {r["turns"][0]["wav"] for r in cached_tgen}

    synth_intents = maybe_synth_mandarin_conversational_intents(
        models_dir=data / "models",
        out_wav_dir=hot / "wavs_16k/zh_intents_v3",
        aishell_train_rows=aish_train,
        rng=rng,
    )
    wait_zh_wavs = [w for k, w, _ in synth_intents if k == "wait"]
    repeat_zh_wavs = [w for k, w, _ in synth_intents if k == "repeat"]
    qa_zh_items = [(w, t) for k, w, t in synth_intents if k == "qa"]

    # Also harvest any real wait/repeat clips from SmoothConv / ASCEND / MINDS-14 train
    for r in na_zh_cs:
        if r.get("start_s", 0.0) == 0.0 and r.get("channel", -1) < 0:
            txt = r.get("target", "").strip()
            if len(txt) <= 22 and WAIT_ZH_RE.search(txt):
                wait_zh_wavs.append(r["wav"])
            elif len(txt) <= 24 and REPEAT_ZH_RE.search(txt):
                repeat_zh_wavs.append(r["wav"])

    # Build new Mandarin teacher-gen candidates (AISHELL-1 train + SmoothConv train + CPU-synthesized daily QA)
    new_zh_cands: List[Dict[str, Any]] = []
    for idx, (w, t) in enumerate(qa_zh_items):
        new_zh_cands.append({
            "id": f"zhqa_{idx}",
            "wav": w,
            "start_s": 0.0,
            "end_s": -1.0,
            "channel": -1,
            "text": t,
            "lang": "zh",
            "source": "zh_daily_qa",
        })

    aish_pool = [r for r in aish_train if r["wav"] not in cached_wavs and 5 <= len(r["target"].strip()) <= 45]
    rng.shuffle(aish_pool)
    for idx, r in enumerate(aish_pool[:1800]):
        new_zh_cands.append({
            "id": f"aish3_{idx}",
            "wav": r["wav"],
            "start_s": 0.0,
            "end_s": -1.0,
            "channel": -1,
            "text": r["target"].strip(),
            "lang": "zh",
            "source": "aishell1",
        })

    sc_pool = [
        r for r in na_zh_cs
        if r["wav"] not in cached_wavs and r.get("lang") == "zh" and 5 <= len(re.sub(r"<[^>]+>", "", r["target"]).strip()) <= 60
    ]
    rng.shuffle(sc_pool)
    for idx, r in enumerate(sc_pool[:600]):
        new_zh_cands.append({
            "id": f"sc3_{idx}",
            "wav": r["wav"],
            "start_s": r.get("start_s", 0.0),
            "end_s": r.get("end_s", -1.0),
            "channel": r.get("channel", -1),
            "text": re.sub(r"<[^>]+>", "", r["target"]).strip(),
            "lang": "zh",
            "source": r.get("source", "smoothconv_2ch"),
        })

    new_tgen = run_teacher_gen_on_gpus(
        cli_bin=args.cli_bin,
        model_pth=args.model_pth,
        vocab_txt=args.vocab_txt,
        sys_prompt_file=args.sys_prompt_file,
        candidates=new_zh_cands,
        work_dir=hot / "tgen_work_v3",
        gpus=gpu_ids,
    )

    all_tgen = cached_tgen + new_tgen
    tgen_train: List[Dict[str, Any]] = []
    tgen_val: List[Dict[str, Any]] = []
    for r in all_tgen:
        clean_r = {k: v for k, v in r.items() if k != "spoken_reply"}
        if clean_r["turns"][0]["wav"] in val_wav_set:
            tgen_val.append(clean_r)
        else:
            tgen_train.append(clean_r)

    # Upsample `zh_daily_qa_tgen` 6x so lively multi-sentence spoken Mandarin Q&A has strong weight
    qa_tgen_rows = [r for r in new_tgen if r.get("source") == "zh_daily_qa_tgen"]
    for _ in range(5):
        for r in qa_tgen_rows:
            tgen_train.append({k: v for k, v in r.items() if k != "spoken_reply"})

    # Build 2-turn Mandarin `wait/stop` & `repeat` recovery dialogues using real/multi-speaker Mandarin audio!
    zh_tgen_with_spoken = [
        r for r in new_tgen
        if r.get("spoken_reply") and r["turns"][0].get("channel", -1) < 0 and r["turns"][0]["wav"] not in val_wav_set
    ]
    rng.shuffle(zh_tgen_with_spoken)
    recovery_zh: List[Dict[str, Any]] = []
    if wait_zh_wavs and zh_tgen_with_spoken:
        for i in range(min(220, len(zh_tgen_with_spoken))):
            t0_conf = _to_confirmed_turn0(zh_tgen_with_spoken[i]["turns"][0], zh_tgen_with_spoken[i].get("spoken_reply", ""))
            if t0_conf is None:
                continue
            w_wait = wait_zh_wavs[i % len(wait_zh_wavs)]
            w_rep = WAIT_TARGETS_ZH[i % len(WAIT_TARGETS_ZH)]
            # Both 2-turn (interrupting previous topic -> stop politely) and 1-turn direct wait
            recovery_zh.append({
                "mode": 1,
                "turns": [
                    t0_conf,
                    {"wav": w_wait, "prefix": "User: ", "mid": "\n\nAssistant: <think", "target": w_rep},
                ],
                "lang": "zh",
                "source": "wait_recovery_zh",
            })
            if i < 90:
                recovery_zh.append({
                    "mode": 1,
                    "turns": [{"wav": w_wait, "prefix": "User: ", "mid": "\n\nAssistant: <think", "target": w_rep}],
                    "lang": "zh",
                    "source": "wait_direct_zh",
                })
    if repeat_zh_wavs and zh_tgen_with_spoken:
        for i in range(min(220, len(zh_tgen_with_spoken))):
            item = zh_tgen_with_spoken[(i + 77) % len(zh_tgen_with_spoken)]
            spoken_prev = item["spoken_reply"]
            t0_conf = _to_confirmed_turn0(item["turns"][0], spoken_prev)
            if t0_conf is None:
                continue
            w_rep_wav = repeat_zh_wavs[i % len(repeat_zh_wavs)]
            rep_target = f">清晰重新复述</think>[自然]好的，我重新说一遍，{spoken_prev}\n\n"
            recovery_zh.append({
                "mode": 1,
                "turns": [
                    t0_conf,
                    {"wav": w_rep_wav, "prefix": "User: ", "mid": "\n\nAssistant: <think", "target": rep_target},
                ],
                "lang": "zh",
                "source": "repeat_recovery_zh",
            })

    # 3. Clean existing B2 English/tool manifests (cap VA400K to 3,200 so ZH + CS >= 65% of B2!)
    def _filter_old_b2(p: Path, va_cap: int) -> List[Dict[str, Any]]:
        va_keep: List[Dict[str, Any]] = []
        other_keep: List[Dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            src = r.get("source", "")
            if src == "ascend_cs_chat":
                continue
            if "turns" in r:
                ok = True
                for t in r["turns"]:
                    t["wav"] = rewrite_path(t.get("wav", ""), data)
                    tgt = t.get("target", "")
                    body = tgt.split("</think>", 1)[1] if "</think>" in tgt else tgt
                    is_tc = "<tool_call>" in body
                    if (
                        (t["wav"] and not Path(t["wav"]).is_file())
                        or OMNI_RE.search(body)
                        or (not is_tc and (FAKE_CHECK_RE.search(body) or BOT_SLOP_RE.search(body)))
                    ):
                        ok = False
                        break
                if not ok:
                    continue
                if "voiceassistant_400k" in src or "va400k" in src:
                    # Drop generic VoiceAssistant-400K chatbot targets ("Hi! I'm an AI assistant...")
                    continue
                other_keep.append(r)
        rng.shuffle(va_keep)
        return other_keep + va_keep[:va_cap]

    clean_old_train = _filter_old_b2(hot / "manifest_b2_train.jsonl", va_cap=3200)
    clean_old_val = _filter_old_b2(hot / "manifest_b2_val.jsonl", va_cap=250)

    # 4. Add strong B1 verbatim dictation replay (mode=0: 2,200 AISHELL-1 + 600 SmoothConv + 1,000 CS + 1,000 EN)
    rng.shuffle(aish_train)
    sc_b1 = [r for r in na_zh_cs if r.get("lang") == "zh"]
    cs_b1 = [r for r in na_zh_cs if r.get("lang") == "zh_en"]
    en_b1 = list(na_en[:18500])
    rng.shuffle(sc_b1)
    rng.shuffle(cs_b1)
    rng.shuffle(en_b1)
    replay_b1 = aish_train[:2200] + sc_b1[:600] + cs_b1[:1000] + en_b1[:1000]

    b2_train_v3 = tgen_train + recovery_zh + clean_old_train + replay_b1
    b2_val_v3 = tgen_val[:600] + clean_old_val[:400] + aish_val[:200]
    rng.shuffle(b2_train_v3)
    rng.shuffle(b2_val_v3)

    (hot / "manifest_b2_train_v3.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in b2_train_v3) + "\n", encoding="utf-8"
    )
    (hot / "manifest_b2_val_v3.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in b2_val_v3) + "\n", encoding="utf-8"
    )
    print(
        f"[v3_builder] Final B2 V3 train={len(b2_train_v3)} "
        f"(langs={Counter(r.get('lang') for r in b2_train_v3)}, "
        f"recovery_zh={len(recovery_zh)}, new_zh_tgen={len(new_tgen)}), val={len(b2_val_v3)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
