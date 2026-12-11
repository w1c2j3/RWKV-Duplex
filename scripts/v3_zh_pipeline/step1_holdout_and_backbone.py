#!/usr/bin/env python3
"""Step 1: Freeze 20-case Chinese Voice OOD holdout & mine clean Pure-Chinese Text Backbone + Daily Anchor."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    LeakageGuard,
    OUT_DIR,
    V1_DIR,
    V2_DIR,
    VOICE_OOD_20,
    WRITTEN_EXAM_LEAKS,
    load_rwkv_tokenizer,
    verify_row_format_and_tools,
)

MAX_CTX_TOKENS = 24576
TARGET_TEXT_WEB = 2400
TARGET_DAILY_ZH = 600


def is_zh_dominant(text: str, min_zh: int = 8) -> bool:
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    en_words = len(re.findall(r"[A-Za-z]{3,}", text))
    if zh < min_zh:
        return False
    # Allow tech terms (Python, Node.js, HTTP), reject English prose with a couple Chinese chars
    return zh >= en_words * 1.2 or zh >= 40


def extract_parts(obj: dict) -> tuple[str, str, list[str], str, bool]:
    s0 = obj["segments"][0]["text"]
    s1 = obj["segments"][1]["text"]
    parts = re.split(r"(?:^|\n\n)User:\s*", s0)
    real_users = [
        p.split("\n\nAssistant:", 1)[0].strip()
        for p in parts[1:]
        if not p.strip().startswith("<tool_response>")
        and not p.strip().startswith("Use the Tool results")
        and not p.strip().startswith("The tool call failed")
    ]
    after = s1.rsplit("</think>", 1)[-1] if "</think>" in s1 else s1
    ans = re.sub(r"\n\nUser:\s*$", "", after).strip()
    is_tool = "<tool_call>" in after
    return s0, s1, real_users, ans, is_tool


def main() -> int:
    rng = random.Random(20261210)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Freeze eval_voice_ood_20.jsonl & eval_holdout_100.jsonl & eval_harbor_zh.jsonl
    ood_fp = OUT_DIR / "eval_voice_ood_20.jsonl"
    with ood_fp.open("w", encoding="utf-8") as f:
        for row in VOICE_OOD_20:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    holdout_src = V2_DIR / "eval_holdout_100.jsonl"
    holdout_dst = OUT_DIR / "eval_holdout_100.jsonl"
    holdout_dst.write_text(holdout_src.read_text(encoding="utf-8"), encoding="utf-8")

    zh_holdout_rows = []
    for line in holdout_src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        inst = (obj.get("instruction") or "").strip()
        if len(re.findall(r"[\u4e00-\u9fff]", inst)) >= 4:
            zh_holdout_rows.append(obj)
    (OUT_DIR / "eval_harbor_zh.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in zh_holdout_rows) + "\n",
        encoding="utf-8",
    )
    print(f"[Step1] Locked eval_voice_ood_20 ({len(VOICE_OOD_20)} cases) & eval_harbor_zh ({len(zh_holdout_rows)}/{100} zh Harbor cases)")

    guard = LeakageGuard(holdout_dst)
    tok = load_rwkv_tokenizer()

    def row_tokens(obj: dict) -> int:
        return sum(len(tok.encode(seg["text"])) for seg in obj["segments"])

    # 2. Mine pure-Chinese web-search text backbone & daily anchor from V1 train.jsonl
    seen_sha: set[str] = set()
    drops = collections.Counter()
    web_candidates: list[tuple[int, dict]] = []  # (priority, obj)
    daily_candidates: list[dict] = []

    def try_ingest(obj: dict, source_tag: str) -> None:
        ok_fmt, reason = verify_row_format_and_tools(obj)
        if not ok_fmt:
            drops[f"{source_tag}:{reason}"] += 1
            return
        s0, s1, real_users, ans, is_tool = extract_parts(obj)
        # Skip old voice rows
        if "三月七" in s0[:2500] or "纯口语" in s0[:2500] or "Voice Spoken Mode" in s0[:2500]:
            drops[f"{source_tag}:old_voice"] += 1
            return
        if not real_users:
            drops[f"{source_tag}:no_user"] += 1
            return
        first_u = real_users[0]
        last_u = real_users[-1]
        # Must be genuinely Chinese!
        if not is_zh_dominant(first_u + " " + last_u, min_zh=5):
            drops[f"{source_tag}:non_zh_user"] += 1
            return
        if not is_tool and not is_zh_dominant(ans, min_zh=10):
            drops[f"{source_tag}:non_zh_ans"] += 1
            return
        # Reject repeated '来源：' or empty answer
        if not is_tool and (ans.count("来源：") >= 2 or len(ans) < 12):
            drops[f"{source_tag}:bad_ans_or_repeat_src"] += 1
            return
        # Reject written exam prompt leaks
        if any(k in first_u or k in last_u for k in WRITTEN_EXAM_LEAKS):
            drops[f"{source_tag}:written_exam_leak"] += 1
            return
        # Check zero leakage (strict against eval_holdout_100 + VOICE_OOD_20 exact/norm/12gram)
        leaked, lreason = guard.is_leaked(first_u + "\n" + last_u, voice_mode=False)
        if leaked:
            drops[f"{source_tag}:leak:{lreason.split(':')[0]}"] += 1
            return
        # Exact dedup
        h = hashlib.sha256((s0 + "\0" + s1).encode("utf-8")).hexdigest()
        if h in seen_sha:
            drops[f"{source_tag}:dup"] += 1
            return
        # Exact RWKV token budget check
        ntok = row_tokens(obj)
        if ntok > MAX_CTX_TOKENS:
            drops[f"{source_tag}:over_ctx"] += 1
            return
        seen_sha.add(h)

        is_daily = s0.startswith("User:") and "<tools>" not in s0[:3000]
        if is_daily:
            if ntok <= 12000:
                daily_candidates.append(obj)
            else:
                drops[f"{source_tag}:daily_too_long"] += 1
        else:
            # Prioritize: 3=not-found/honest or web_fetch, 2=web_search/ans_after_tool, 1=direct
            has_fetch = '"name":"web_fetch"' in s1 or '"name": "web_fetch"' in s1
            has_search = '"name":"web_search"' in s1 or '"name": "web_search"' in s1
            has_tool_resp = "<tool_response>" in s0
            is_notfound = (not is_tool) and any(
                w in ans for w in ("未找到", "没有找到", "尚未公布", "暂无官方", "无法确认")
            )
            if is_notfound or has_fetch:
                prio = 3
            elif has_search or has_tool_resp:
                prio = 2
            else:
                prio = 1
            web_candidates.append((prio, obj))

    print("[Step1] Scanning V1 train.jsonl...")
    with (V1_DIR / "train.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try_ingest(json.loads(line), "v1")

    print(f"[Step1] After V1: web_candidates={len(web_candidates)}, daily_candidates={len(daily_candidates)}")

    # 3. Top up daily_candidates from stage2-s-plus-boutique-v2 (pure Chinese no-tool chat)
    boutique_fp = Path("/mnt/f/rwkv-pi-data/02_train_ready/stage2-s-plus-boutique-v2/train_bucketed.jsonl")
    if len(daily_candidates) < TARGET_DAILY_ZH and boutique_fp.exists():
        print(f"[Step1] Topping up daily_zh from {boutique_fp.name}...")
        with boutique_fp.open("r", encoding="utf-8") as f:
            for line in f:
                if len(daily_candidates) >= TARGET_DAILY_ZH + 120:
                    break
                if "<tool_call>" in line or "<tools>" in line:
                    continue
                if len(re.findall(r"[\u4e00-\u9fff]", line[:3000])) < 20:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                try_ingest(obj, "boutique")

    # 4. Also inspect dsh-longctx-unfolded-v1 Chinese pure-web (not-found / multi-hop fetch) if we need more web diversity
    longctx_fp = Path("/mnt/f/rwkv-pi-data/datasets/dsh-longctx-unfolded-v1/train_longctx_all.jsonl")
    if len(web_candidates) < TARGET_TEXT_WEB + 200 and longctx_fp.exists():
        print(f"[Step1] Scanning additional pure-Chinese web rows from {longctx_fp.name}...")
        with longctx_fp.open("r", encoding="utf-8") as f:
            for line in f:
                if len(web_candidates) >= TARGET_TEXT_WEB + 500:
                    break
                if "web_search" not in line and "web_fetch" not in line:
                    continue
                if any(bad in line for bad in ('"bash"', '"edit_lines"', '"read_file"', '"write_file"', '"apply_patch"')):
                    continue
                if len(re.findall(r"[\u4e00-\u9fff]", line[:3500])) < 15:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                try_ingest(obj, "longctx")

    # Balanced selection for TARGET_TEXT_WEB: keep all prio=3 (fetch & not-found), then prio=2, then prio=1
    p3 = [o for pr, o in web_candidates if pr == 3]
    p2 = [o for pr, o in web_candidates if pr == 2]
    p1 = [o for pr, o in web_candidates if pr == 1]
    rng.shuffle(p3)
    rng.shuffle(p2)
    rng.shuffle(p1)
    selected_web = p3[:900]
    rem = TARGET_TEXT_WEB - len(selected_web)
    selected_web.extend(p2[: max(0, rem - min(len(p1), 350))])
    rem = TARGET_TEXT_WEB - len(selected_web)
    selected_web.extend(p1[:rem])
    if len(selected_web) < TARGET_TEXT_WEB:
        # Fill any shortfall from leftover p2/p3
        leftover = p3[900:] + p2[max(0, TARGET_TEXT_WEB - min(len(p3), 900) - min(len(p1), 350)):]
        selected_web.extend(leftover[: TARGET_TEXT_WEB - len(selected_web)])
    rng.shuffle(selected_web)

    rng.shuffle(daily_candidates)
    selected_daily = daily_candidates[:TARGET_DAILY_ZH]

    b7_fp = OUT_DIR / "bucket7_text_web_zh.jsonl"
    b8_fp = OUT_DIR / "bucket8_daily_chat_zh.jsonl"
    with b7_fp.open("w", encoding="utf-8") as f:
        for obj in selected_web:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    with b8_fp.open("w", encoding="utf-8") as f:
        for obj in selected_daily:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # Report stats
    stats = {
        "eval_voice_ood_20": len(VOICE_OOD_20),
        "eval_harbor_zh": len(zh_holdout_rows),
        "bucket7_text_web_zh": len(selected_web),
        "bucket7_pool_p3_p2_p1": [len(p3), len(p2), len(p1)],
        "bucket8_daily_chat_zh": len(selected_daily),
        "bucket8_pool": len(daily_candidates),
        "drops": dict(drops.most_common(30)),
    }
    (OUT_DIR / "step1_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Step1] DONE:", json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
