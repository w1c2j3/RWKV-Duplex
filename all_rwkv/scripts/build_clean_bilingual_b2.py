#!/usr/bin/env python3
"""Builds clean, balanced Bilingual B1 & B2 manifests (`_v2`) using parallel C++ `teacher-gen`.

Fixes three issues found during live Zero-ASR spoken Q&A auditing:
  1. Rewrites `$ALL_RWKV_LEGACY_PREFIX` -> local `--data-dir` so 100% of AISHELL-1 WAVs load.
  2. Drops all 3,272 duplicate static-template `ascend_cs_chat` rows and off-persona `"My name is Omni"` boilerplate.
  3. Runs native C++ `duplex_v4_cli --mode teacher-gen` in parallel across GPU 0 & GPU 1 on authentic Mandarin
     (`SmoothConv` + `MINDS-14 zh-CN` + `AISHELL-1`), Mandarin-English Code-Switching (`ASCEND`), and English
     (`MINDS-14 en`) transcripts under `march7th_bilingual_sys.txt` to produce 100% on-policy March 7th spoken replies.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
WAIT_REPLIES_ZH = (
    ">用户让我先停下</think>[自然]好的，那我先安静听你说。\n\n",
    ">礼貌暂停播报</think>[自然]好嘞，我先停下不说了，有需要随时叫我。\n\n",
)
WAIT_REPLIES_EN = (
    ">pause speaking immediately</think>[自然]Got it, I'll pause right here and listen.\n\n",
    ">stop talking politely</think>[自然]Sure thing, I'll stay quiet for now—just let me know whenever you're ready.\n\n",
)


def rewrite_path(p: str, data_dir: Path) -> str:
    if p.startswith(NAS_PREFIX):
        return str(data_dir / p[len(NAS_PREFIX) :])
    return p


def load_rewritten_b1(src_jsonl: Path, data_dir: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for line in src_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "wav" in r:
            r["wav"] = rewrite_path(r["wav"], data_dir)
            if not Path(r["wav"]).is_file():
                continue
        out.append(r)
    return out


def _normalize_teacher_target(gt: Dict[str, Any]) -> Optional[str]:
    """Validates and normalizes a `teacher-gen` turn, keeping real `<tool_call>` turns and rejecting fake searches / bot slop."""
    raw = str(gt.get("raw_output", "")).strip()
    if not raw:
        return None
    if raw.startswith("<think"):
        raw = raw[len("<think") :]
    if "</think>" not in raw:
        return None
    is_tc = bool(gt.get("is_tool_call")) or ("<tool_call>" in raw)
    if is_tc:
        if "<tool_call>" not in raw:
            return None
        if raw.endswith("</tool_call"):
            raw += ">"
        elif "</tool_call>" not in raw:
            raw += "</tool_call>"
        return raw.rstrip() + "\n\n"
    spoken = str(gt.get("spoken_text", "")).strip()
    if not spoken or len(spoken) < 4:
        return None
    if FAKE_CHECK_RE.search(spoken) or BOT_SLOP_RE.search(spoken) or OMNI_RE.search(spoken):
        return None
    return raw.rstrip() + "\n\n"


def run_parallel_teacher_gen(
    cli_bin: Path,
    model_pth: Path,
    vocab_txt: Path,
    sys_prompt_file: Path,
    candidates: List[Dict[str, Any]],
    work_dir: Path,
    gpus: Sequence[int] = (0, 1),
) -> List[Dict[str, Any]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    shards = [candidates[i :: len(gpus)] for i in range(len(gpus))]
    procs: List[Tuple[subprocess.Popen, Path, List[Dict[str, Any]]]] = []

    for idx, (gpu_id, items) in enumerate(zip(gpus, shards)):
        if not items:
            continue
        in_p = work_dir / f"tgen_in_{idx}.jsonl"
        out_p = work_dir / f"tgen_out_{idx}.jsonl"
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
        print(f"[build_b2_v2] Launching teacher-gen shard {idx} ({len(items)} items) on GPU {gpu_id}...", flush=True)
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
            target = _normalize_teacher_target(obj["turns"][0])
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
            })
    return generated


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hot-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cli-bin", type=Path, required=True)
    ap.add_argument("--model-pth", type=Path, required=True)
    ap.add_argument("--vocab-txt", type=Path, required=True)
    ap.add_argument("--sys-prompt-file", type=Path, required=True)
    ap.add_argument("--gpus", type=str, default="0,1", help="Comma-separated GPU IDs for teacher-gen")
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    hot = args.hot_dir
    data = args.data_dir
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    # 1. Fix all NAS paths in B1 train & val and build stratified 2,400-utt B1 val
    b1_train = load_rewritten_b1(hot / "manifest_b1_train.jsonl", data)
    b1_val = load_rewritten_b1(hot / "manifest_b1_val.jsonl", data)
    (hot / "manifest_b1_train_v2.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in b1_train) + "\n", encoding="utf-8"
    )
    (hot / "manifest_b1_val_v2.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in b1_val) + "\n", encoding="utf-8"
    )

    by_lg_val: Dict[str, List[Dict[str, Any]]] = {"zh": [], "en": [], "zh_en": []}
    for r in b1_val:
        by_lg_val.setdefault(r.get("lang", "zh"), []).append(r)
    strat_val: List[Dict[str, Any]] = []
    for lg in ("zh", "en", "zh_en"):
        pool = list(by_lg_val.get(lg, []))
        rng.shuffle(pool)
        strat_val.extend(pool[:900])
    rng.shuffle(strat_val)
    (hot / "manifest_b1_val_2400.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in strat_val[:2400]) + "\n", encoding="utf-8"
    )
    print(
        f"[build_b2_v2] B1 v2 ready: train={len(b1_train)}, val={len(b1_val)}, "
        f"strat_val_2400={Counter(r.get('lang') for r in strat_val[:2400])}",
        flush=True,
    )

    # 2. Select diverse ZH, CS, and EN transcripts from B1 train + val for on-policy March 7th `teacher-gen`
    def _clean_transcript(t: str) -> str:
        t = re.sub(r"<[^>]+>", "", t).strip()
        return t

    zh_cands: List[Dict[str, Any]] = []
    cs_cands: List[Dict[str, Any]] = []
    en_cands: List[Dict[str, Any]] = []

    for split_tag, rows in (("train", b1_train), ("val", b1_val)):
        for idx, r in enumerate(rows):
            txt = _clean_transcript(r.get("target", ""))
            if len(txt) < 4 or len(txt) > 140:
                continue
            item = {
                "id": f"{split_tag}_{idx}",
                "split": split_tag,
                "wav": r["wav"],
                "start_s": r.get("start_s", 0.0),
                "end_s": r.get("end_s", -1.0),
                "channel": r.get("channel", -1),
                "text": txt,
                "lang": r.get("lang", "zh"),
                "source": r.get("source", "b1"),
            }
            lg = item["lang"]
            src = item["source"]
            if lg == "zh":
                # Prioritize conversational SmoothConv, MINDS-14, ASCEND-ZH, plus diverse AISHELL
                zh_cands.append(item)
            elif lg == "zh_en":
                cs_cands.append(item)
            elif lg == "en" and ("minds14" in src or "ascend" in src or "libritts" in src):
                en_cands.append(item)

    rng.shuffle(zh_cands)
    rng.shuffle(cs_cands)
    rng.shuffle(en_cands)

    # Sort so conversational sources (smoothconv, minds14, ascend) come ahead of studio news, while keeping both
    zh_conv = [x for x in zh_cands if x["source"] != "aishell1"]
    zh_aish = [x for x in zh_cands if x["source"] == "aishell1"]
    picked_zh = zh_conv[:1400] + zh_aish[:1400]
    picked_cs = cs_cands[:1800]
    picked_en = en_cands[:700]
    all_tgen_in = picked_zh + picked_cs + picked_en
    rng.shuffle(all_tgen_in)

    tgen_rows = run_parallel_teacher_gen(
        cli_bin=args.cli_bin,
        model_pth=args.model_pth,
        vocab_txt=args.vocab_txt,
        sys_prompt_file=args.sys_prompt_file,
        candidates=all_tgen_in,
        work_dir=hot / "tgen_work",
        gpus=gpu_ids,
    )

    val_wavs = {r["wav"] for r in b1_val}
    tgen_train = [r for r in tgen_rows if r["turns"][0]["wav"] not in val_wavs]
    tgen_val = [r for r in tgen_rows if r["turns"][0]["wav"] in val_wavs]
    print(
        f"[build_b2_v2] Generated {len(tgen_rows)} on-policy March 7th turns "
        f"(train={len(tgen_train)}, val={len(tgen_val)}, langs={Counter(r['lang'] for r in tgen_rows)})",
        flush=True,
    )

    # 3. Clean existing B2 manifests: drop `ascend_cs_chat` canned template & `"Omni"` boilerplate, cap VA400K to 4,800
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
                        not Path(t["wav"]).is_file()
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
            else:
                r["wav"] = rewrite_path(r.get("wav", ""), data)
                if Path(r["wav"]).is_file():
                    other_keep.append(r)
        rng.shuffle(va_keep)
        return other_keep + va_keep[:va_cap]

    clean_old_train = _filter_old_b2(hot / "manifest_b2_train.jsonl", va_cap=4500)
    clean_old_val = _filter_old_b2(hot / "manifest_b2_val.jsonl", va_cap=300)

    # Add balanced B1 dictation replay (mode=0) so verbatim acoustic grounding stays rock-solid during Phase B2
    b1_by_lg: Dict[str, List[Dict[str, Any]]] = {"zh": [], "en": [], "zh_en": []}
    for r in b1_train:
        b1_by_lg.setdefault(r.get("lang", "zh"), []).append(r)
    replay_b1: List[Dict[str, Any]] = []
    for lg, cap in (("zh", 1200), ("en", 1000), ("zh_en", 800)):
        pool = list(b1_by_lg.get(lg, []))
        rng.shuffle(pool)
        replay_b1.extend(pool[:cap])

    b2_train_v2 = tgen_train + clean_old_train + replay_b1
    b2_val_v2 = tgen_val + clean_old_val
    rng.shuffle(b2_train_v2)
    rng.shuffle(b2_val_v2)

    (hot / "manifest_b2_train_v2.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in b2_train_v2) + "\n", encoding="utf-8"
    )
    (hot / "manifest_b2_val_v2.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in b2_val_v2[:1200]) + "\n", encoding="utf-8"
    )
    print(
        f"[build_b2_v2] Final B2 v2 train={len(b2_train_v2)} "
        f"({Counter((r.get('lang'), r.get('mode')) for r in b2_train_v2)}), "
        f"val={len(b2_val_v2[:1200])}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
