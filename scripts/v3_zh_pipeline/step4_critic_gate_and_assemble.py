#!/usr/bin/env python3
"""Step 4: Two-Stage deepseek-v4-pro Critic Reject-Sampling + Global Diversity Rebalancer + 6-Gate Certification + Assembly."""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys
import threading
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    BANNED_FILLERS,
    BANNED_POST_TOOL_MEMORY,
    DeepSeekV4ProClient,
    LeakageGuard,
    OUT_DIR,
    POST_TOOL_REMINDER_VOICE,
    ROLEPLAY_KEYWORDS,
    TONE_TAG_RE,
    dsh_record_tool_call,
    dsh_tool_response,
    load_rwkv_tokenizer,
    make_dsh_segment_row,
    render_dsh_voice_system_prompt,
    validate_voice_answer,
    validate_voice_query,
    validate_voice_think,
    verify_row_format_and_tools,
)

MAX_CTX_TOKENS = 24576
CRITIC_MIN_AVG = 4.5
CRITIC_MIN_AXIS = 4
WORKERS_CRITIC = 24


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def strip_tone(ans: str) -> str:
    return TONE_TAG_RE.sub("", ans.strip(), count=1).strip()


# ---------------------------------------------------------------------------
# Stage 4A: Batch Critic Scoring + 1-shot Targeted Rewrite via deepseek-v4-pro
# ---------------------------------------------------------------------------
def critic_score_and_filter(
    client: DeepSeekV4ProClient,
    guard: LeakageGuard,
    items: list[dict[str, Any]],
    cache_fp: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Each item has: uid, bucket, user, evidence, answer, after_tool, allow_roleplay."""
    cached: dict[str, dict[str, Any]] = {}
    if cache_fp.exists():
        for r in load_jsonl(cache_fp):
            cached[r["uid"]] = r

    todo = [it for it in items if it["uid"] not in cached]
    print(f"[Critic] total={len(items)}, cached={len(cached)}, todo={len(todo)}")
    lock = threading.Lock()

    def judge_batch(batch: list[dict[str, Any]]) -> None:
        compact = []
        for it in batch:
            compact.append(
                {
                    "uid": it["uid"],
                    "bucket": it["bucket"],
                    "after_tool": it["after_tool"],
                    "allow_roleplay": it["allow_roleplay"],
                    "user": it["user"][:140],
                    "evidence": (it.get("evidence") or "")[:900],
                    "answer": it["answer"],
                }
            )
        prompt = (
            "你是极其严格的数据质量裁判，正在审校「三月七」中文全双工语音助手的训练集。\n"
            "请对下面每一条样本的 `answer` 从 4 个维度严格打分（1–5 整数）：\n"
            "1. factuality：完全忠实于 evidence（无工具题则常识/数学/物理必须 100% 准确；若 after_tool=true，严禁编造数字或假装‘我记得/我知道’）。\n"
            "2. naturalness：自然、真诚、清亮活泼的中文口语（严禁机器人味、严禁套话‘稍等/刚帮你查/这个我知/哎呀这个’、严禁油腻尬演；若 allow_roleplay=false 严禁出现‘本姑娘/列车/帕姆’）。\n"
            "3. tts_fluency：适合 TTS 直接朗读（单行、有合法语气标签、无 URL/Markdown/括号动作/原始 ISO 日期或 24 小时冒号时间）。\n"
            "4. helpfulness：简洁直接解决问题（40–120字，无废话）。\n\n"
            "如果某条任意维度 < 4 或四项均分 < 4.5，且能基于原 evidence 修好，请给出更好的 `rewrite`（以合法语气标签开头，换一个新鲜自然的开头两字）；若原 evidence 本身错误或无法修好，则 `rewrite` 留空字符串。\n"
            "严格输出 JSON 数组，顺序对应输入：\n"
            '[{"uid":"...", "factuality":5, "naturalness":5, "tts_fluency":5, "helpfulness":5, "rewrite":""}]\n\n'
            f"待审样本：\n{json.dumps(compact, ensure_ascii=False)}"
        )
        try:
            arr = client.chat_json(
                [{"role": "user", "content": prompt}],
                max_tokens=3000,
                temperature=0.2,
                thinking=False,
            )
        except Exception as e:
            print(f"[Critic] batch err: {e}")
            return
        if not isinstance(arr, list):
            return
        by_uid = {it["uid"]: it for it in batch}
        lines = []
        for res in arr:
            if not isinstance(res, dict):
                continue
            uid = str(res.get("uid") or "")
            if uid not in by_uid:
                continue
            scores = [
                int(res.get(k) or 0)
                for k in ("factuality", "naturalness", "tts_fluency", "helpfulness")
            ]
            avg = sum(scores) / 4.0
            rec = {
                "uid": uid,
                "scores": scores,
                "avg": avg,
                "rewrite": str(res.get("rewrite") or "").strip(),
            }
            cached[uid] = rec
            lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
        if lines:
            with lock:
                with cache_fp.open("a", encoding="utf-8") as f:
                    f.writelines(lines)

    batches = [todo[i : i + 10] for i in range(0, len(todo), 10)]
    done_b = 0
    with ThreadPoolExecutor(max_workers=WORKERS_CRITIC) as ex:
        futs = [ex.submit(judge_batch, b) for b in batches]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception:
                pass
            done_b += 1
            if done_b % 40 == 0:
                print(f"[Critic] judged {done_b}/{len(batches)} batches")

    stats = collections.Counter()
    accepted = []
    for it in items:
        res = cached.get(it["uid"])
        if not res:
            stats["critic_missing"] += 1
            continue
        scores = res["scores"]
        avg = res["avg"]
        if avg >= CRITIC_MIN_AVG and min(scores) >= CRITIC_MIN_AXIS:
            stats["critic_pass_direct"] += 1
            it["critic_avg"] = avg
            accepted.append(it)
            continue
        rw = res.get("rewrite") or ""
        if rw and validate_voice_answer(
            rw,
            after_tool=it["after_tool"],
            allow_roleplay=it["allow_roleplay"],
            min_chars=22,
            max_chars=135,
        )[0] and not guard.is_leaked(it["user"] + "\n" + rw, voice_mode=True)[0]:
            stats["critic_rewritten_pass"] += 1
            it = dict(it)
            it["answer"] = rw
            it["critic_avg"] = 4.6
            accepted.append(it)
        else:
            stats["critic_rejected"] += 1
    print(f"[Critic] DONE: {dict(stats)} -> kept {len(accepted)}/{len(items)}")
    return accepted, dict(stats)


# ---------------------------------------------------------------------------
# Stage 4B: Global Diversity Rebalancer (starters <= 3.0%, 呀 <= 22%, 啦 <= 18%, 嘿嘿 <= 10%)
# ---------------------------------------------------------------------------
def rebalance_voice_diversity(
    client: DeepSeekV4ProClient,
    guard: LeakageGuard,
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rewrite excess over-represented 2-char starters and over-dense particles so global caps hold strictly."""
    n = len(items)
    if n == 0:
        return items
    starter_cap = max(8, int(n * 0.030))
    ya_cap = int(n * 0.21)
    la_cap = int(n * 0.17)
    hei_cap = int(n * 0.095)

    # Identify excess items to diversify
    starter_counts = collections.Counter()
    ya_cnt = la_cnt = hei_cnt = 0
    need_rewrite: list[tuple[int, list[str]]] = []

    for i, it in enumerate(items):
        clean = strip_tone(it["answer"])
        st2 = clean[:2]
        reasons = []
        if starter_counts[st2] >= starter_cap:
            reasons.append(f"开头‘{st2}’已超配额，必须换完全不同的开头两字")
        else:
            starter_counts[st2] += 1
        if "呀" in clean:
            if ya_cnt >= ya_cap:
                reasons.append("去掉‘呀’")
            else:
                ya_cnt += 1
        if "啦" in clean:
            if la_cnt >= la_cap:
                reasons.append("去掉‘啦’")
            else:
                la_cnt += 1
        if "嘿嘿" in clean:
            if hei_cnt >= hei_cap:
                reasons.append("去掉‘嘿嘿’")
            else:
                hei_cnt += 1
        if reasons:
            need_rewrite.append((i, reasons))

    print(f"[Rebalance] {len(need_rewrite)}/{n} voice answers need starter/particle diversification")
    if not need_rewrite:
        return items

    # Batch rewrite excess items cleanly via deepseek-v4-pro
    def fix_batch(batch: list[tuple[int, list[str]]]) -> list[tuple[int, str]]:
        payload = [
            {
                "idx": idx,
                "user": items[idx]["user"][:120],
                "answer": items[idx]["answer"],
                "fix": "；".join(rs),
            }
            for idx, rs in batch
        ]
        prompt = (
            "请微调下面每条三月七中文口播回答的措辞，**100% 保留原有事实数字与含义**，仅按 `fix` 要求换掉重复开头或多余语气词（呀/啦/嘿嘿），"
            "保持合法语气标签 `[自然|轻松|关切|认真]`、自然流畅的口语节奏，且严禁出现‘这个/哎呀/嘿嘿/刚帮你查/我记得/我知道’。\n"
            '仅输出 JSON 数组：[{"idx": 0, "answer": "[自然]..."}]\n\n'
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
        try:
            arr = client.chat_json([{"role": "user", "content": prompt}], max_tokens=2800, temperature=0.6, thinking=False)
        except Exception:
            return []
        out = []
        if isinstance(arr, list):
            for r in arr:
                if isinstance(r, dict) and isinstance(r.get("idx"), int):
                    out.append((r["idx"], str(r.get("answer") or "").strip()))
        return out

    batches = [need_rewrite[i : i + 12] for i in range(0, len(need_rewrite), 12)]
    rewritten = 0
    with ThreadPoolExecutor(max_workers=20) as ex:
        for res in ex.map(fix_batch, batches):
            for idx, new_ans in res:
                if 0 <= idx < len(items):
                    it = items[idx]
                    if validate_voice_answer(
                        new_ans,
                        after_tool=it["after_tool"],
                        allow_roleplay=it["allow_roleplay"],
                        min_chars=22,
                        max_chars=135,
                    )[0] and not guard.is_leaked(it["user"] + "\n" + new_ans, voice_mode=True)[0]:
                        items[idx] = dict(it)
                        items[idx]["answer"] = new_ans
                        rewritten += 1
    print(f"[Rebalance] Successfully diversified {rewritten}/{len(need_rewrite)} answers")

    # Hard final trim fallback if any particle/starter still slightly over cap
    final_items = []
    st2_c = collections.Counter()
    ya_c = la_c = hei_c = 0
    for it in items:
        clean = strip_tone(it["answer"])
        st2 = clean[:2]
        if st2_c[st2] >= int(n * 0.034):
            continue
        if "嘿嘿" in clean and hei_c >= int(n * 0.10):
            continue
        if "呀" in clean and ya_c >= int(n * 0.22):
            continue
        if "啦" in clean and la_c >= int(n * 0.18):
            continue
        st2_c[st2] += 1
        if "呀" in clean:
            ya_c += 1
        if "啦" in clean:
            la_c += 1
        if "嘿嘿" in clean:
            hei_c += 1
        final_items.append(it)
    print(f"[Rebalance] Hard-capped kept {len(final_items)}/{n} voice answers")
    return final_items


# ---------------------------------------------------------------------------
# Stage 4C: Unfold Verified Metadata into Exact C++ 3-Segment Rows
# ---------------------------------------------------------------------------
def unfold_all_voice_buckets(
    b1: list[dict[str, Any]],
    b2: list[dict[str, Any]],
    b3: list[dict[str, Any]],
    b4: list[dict[str, Any]],
    b5: list[dict[str, Any]],
    b6a: list[dict[str, Any]],
    b6b: list[dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []

    # Helper to build voice system entry
    def sys_entry(date_line: str) -> dict[str, str]:
        return {
            "role": "system",
            "text": render_dsh_voice_system_prompt(persona="march7th", date_line=date_line, thinking=True),
        }

    # Bucket 1: 1-hop voice search (call + ans)
    for r in b1:
        se = sys_entry(r["date_line"])
        e1 = [se, {"role": "user", "text": r["user"]}]
        tc = dsh_record_tool_call("web_search", {"queries": r["queries"]})
        rows.append(("b1_voice_1hop_call", make_dsh_segment_row(e1, r["think_call"], tc)))
        e2 = [
            se,
            {"role": "user", "text": r["user"]},
            {"role": "assistant", "text": f"<think>{r['think_call']}</think>\n{tc}"},
            {"role": "user", "text": dsh_tool_response("web_search", True, r["tool_body"]) + "\n\n" + POST_TOOL_REMINDER_VOICE},
        ]
        rows.append(("b1_voice_1hop_ans", make_dsh_segment_row(e2, r["think_ans"], r["answer"])))

    # Bucket 2: 2-hop web_search -> web_fetch -> spoken answer (3 steps)
    for r in b2:
        se = sys_entry(r["date_line"])
        tc1 = dsh_record_tool_call("web_search", {"queries": r["queries"]})
        tc2 = dsh_record_tool_call("web_fetch", {"url": r["fetch_url"]})
        e1 = [se, {"role": "user", "text": r["user"]}]
        rows.append(("b2_voice_2hop_search", make_dsh_segment_row(e1, r["think_search"], tc1)))
        e2 = e1 + [
            {"role": "assistant", "text": f"<think>{r['think_search']}</think>\n{tc1}"},
            {"role": "user", "text": dsh_tool_response("web_search", True, r["search_body"]) + "\n\n" + POST_TOOL_REMINDER_VOICE},
        ]
        rows.append(("b2_voice_2hop_fetch", make_dsh_segment_row(e2, r["think_fetch"], tc2)))
        e3 = e2 + [
            {"role": "assistant", "text": f"<think>{r['think_fetch']}</think>\n{tc2}"},
            {"role": "user", "text": dsh_tool_response("web_fetch", True, r["fetch_body"]) + "\n\n" + POST_TOOL_REMINDER_VOICE},
        ]
        rows.append(("b2_voice_2hop_ans", make_dsh_segment_row(e3, r["think_ans"], r["answer"])))

    # Bucket 3: Real Open-Meteo weather (call + ans)
    for r in b3:
        se = sys_entry(r["date_line"])
        tc = dsh_record_tool_call("web_search", {"queries": r["queries"]})
        e1 = [se, {"role": "user", "text": r["user"]}]
        rows.append(("b3_voice_weather_call", make_dsh_segment_row(e1, r["think_call"], tc)))
        e2 = e1 + [
            {"role": "assistant", "text": f"<think>{r['think_call']}</think>\n{tc}"},
            {"role": "user", "text": dsh_tool_response("web_search", True, r["tool_body"]) + "\n\n" + POST_TOOL_REMINDER_VOICE},
        ]
        rows.append(("b3_voice_weather_ans", make_dsh_segment_row(e2, r["think_ans"], r["answer"])))

    # Bucket 4: Not-found & Timeout/Empty Retry
    for r in b4:
        se = sys_entry(r["date_line"])
        if r.get("subbucket") == "notfound":
            tc = dsh_record_tool_call("web_search", {"queries": r["queries"]})
            e1 = [se, {"role": "user", "text": r["user"]}]
            rows.append(("b4_voice_notfound_call", make_dsh_segment_row(e1, r["think_call"], tc)))
            e2 = e1 + [
                {"role": "assistant", "text": f"<think>{r['think_call']}</think>\n{tc}"},
                {"role": "user", "text": dsh_tool_response("web_search", True, r["tool_body"]) + "\n\n" + POST_TOOL_REMINDER_VOICE},
            ]
            rows.append(("b4_voice_notfound_ans", make_dsh_segment_row(e2, r["think_ans"], r["answer"])))
        else:
            tc1 = dsh_record_tool_call("web_search", {"queries": r["fail_query"]})
            tc2 = dsh_record_tool_call("web_search", {"queries": r["queries_2"]})
            e1 = [se, {"role": "user", "text": r["user"]}]
            rows.append(("b4_voice_retry_call1", make_dsh_segment_row(e1, r["think_call_1"], tc1)))
            e2 = e1 + [
                {"role": "assistant", "text": f"<think>{r['think_call_1']}</think>\n{tc1}"},
                {
                    "role": "user",
                    "text": dsh_tool_response("web_search", bool(r["fail_ok"]), r["fail_body"])
                    + "\n\n"
                    + POST_TOOL_REMINDER_VOICE,
                },
            ]
            rows.append(("b4_voice_retry_call2", make_dsh_segment_row(e2, r["think_retry"], tc2)))
            e3 = e2 + [
                {"role": "assistant", "text": f"<think>{r['think_retry']}</think>\n{tc2}"},
                {"role": "user", "text": dsh_tool_response("web_search", True, r["tool_body_2"]) + "\n\n" + POST_TOOL_REMINDER_VOICE},
            ]
            rows.append(("b4_voice_retry_ans", make_dsh_segment_row(e3, r["think_ans"], r["answer"])))

    # Bucket 5: 3-4 turn full-duplex dialogues (unfold every step cleanly!)
    for d in b5:
        entries = [sys_entry(d["date_line"])]
        for tr in d["turns"]:
            entries.append({"role": "user", "text": tr["user"]})
            if tr["need_tool"]:
                tc = dsh_record_tool_call("web_search", {"queries": tr["queries"]})
                rows.append(("b5_voice_duplex_call", make_dsh_segment_row(list(entries), tr["think_call"], tc)))
                entries.append({"role": "assistant", "text": f"<think>{tr['think_call']}</think>\n{tc}"})
                entries.append(
                    {
                        "role": "user",
                        "text": dsh_tool_response("web_search", True, tr["tool_body"]) + "\n\n" + POST_TOOL_REMINDER_VOICE,
                    }
                )
                rows.append(("b5_voice_duplex_tool_ans", make_dsh_segment_row(list(entries), tr["think_ans"], tr["answer"])))
                entries.append({"role": "assistant", "text": tr["answer"]})
            else:
                rows.append(("b5_voice_duplex_chat", make_dsh_segment_row(list(entries), tr["think"], tr["answer"])))
                entries.append({"role": "assistant", "text": tr["answer"]})

    # Bucket 6a & 6b: Direct persona chat & local refusal
    for r in b6a:
        e = [sys_entry(r["date_line"]), {"role": "user", "text": r["user"]}]
        rows.append(("b6a_voice_persona_chat", make_dsh_segment_row(e, r["think"], r["answer"])))
    for r in b6b:
        e = [sys_entry(r["date_line"]), {"role": "user", "text": r["user"]}]
        rows.append(("b6b_voice_sensor_refusal", make_dsh_segment_row(e, r["think"], r["answer"])))

    return rows


def main() -> int:
    t0 = time.time()
    client = DeepSeekV4ProClient("deepseek-v4-pro")
    guard = LeakageGuard(OUT_DIR / "eval_holdout_100.jsonl")
    tok = load_rwkv_tokenizer()

    b1 = load_jsonl(OUT_DIR / "meta_bucket1_1hop.jsonl")
    b2 = load_jsonl(OUT_DIR / "meta_bucket2_2hop_fetch.jsonl")
    b3 = load_jsonl(OUT_DIR / "meta_bucket3_weather.jsonl")
    b4 = load_jsonl(OUT_DIR / "meta_bucket4_notfound_retry.jsonl")
    b5 = load_jsonl(OUT_DIR / "meta_bucket5_multiturn_duplex.jsonl")
    b6a = load_jsonl(OUT_DIR / "meta_bucket6a_persona.jsonl")
    b6b = load_jsonl(OUT_DIR / "meta_bucket6b_refusal.jsonl")

    print(
        f"[Step4] Loaded raw meta counts: b1={len(b1)}, b2={len(b2)}, b3={len(b3)}, "
        f"b4={len(b4)}, b5_dialogues={len(b5)}, b6a={len(b6a)}, b6b={len(b6b)}"
    )

    # Flatten every voice final answer into Critic queue (keeping pointer back to source object)
    critic_items: list[dict[str, Any]] = []
    for r in b1:
        critic_items.append({"uid": f"b1:{r['id']}", "bucket": "b1", "user": r["user"], "evidence": r["tool_body"], "answer": r["answer"], "after_tool": True, "allow_roleplay": False, "ref": r})
    for r in b2:
        critic_items.append({"uid": f"b2:{r['id']}", "bucket": "b2", "user": r["user"], "evidence": r["fetch_body"], "answer": r["answer"], "after_tool": True, "allow_roleplay": False, "ref": r})
    for r in b3:
        critic_items.append({"uid": f"b3:{r['id']}", "bucket": "b3", "user": r["user"], "evidence": r["tool_body"], "answer": r["answer"], "after_tool": True, "allow_roleplay": False, "ref": r})
    for r in b4:
        if r.get("subbucket") == "notfound":
            critic_items.append({"uid": f"b4nf:{r['id']}", "bucket": "b4nf", "user": r["user"], "evidence": r["tool_body"], "answer": r["answer"], "after_tool": True, "allow_roleplay": False, "ref": r})
    for d in b5:
        for ti, tr in enumerate(d["turns"]):
            critic_items.append({"uid": f"b5:{d['id']}:t{ti}", "bucket": "b5", "user": tr["user"], "evidence": tr.get("tool_body", ""), "answer": tr["answer"], "after_tool": bool(tr["need_tool"]), "allow_roleplay": False, "ref": tr, "dlg": d})
    for r in b6a:
        critic_items.append({"uid": f"b6a:{r['id']}", "bucket": "b6a", "user": r["user"], "evidence": "", "answer": r["answer"], "after_tool": False, "allow_roleplay": bool(r.get("allow_roleplay", False)), "ref": r})
    for r in b6b:
        critic_items.append({"uid": f"b6b:{r['id']}", "bucket": "b6b", "user": r["user"], "evidence": "", "answer": r["answer"], "after_tool": False, "allow_roleplay": False, "ref": r})

    # Stage 4A: Critic reject sampling
    passed_items, critic_stats = critic_score_and_filter(
        client, guard, critic_items, OUT_DIR / "critic_scores_cache.jsonl"
    )

    # Stage 4B: Global diversity rebalance across all accepted voice answers
    rebalanced = rebalance_voice_diversity(client, guard, passed_items)
    kept_map = {it["uid"]: it["answer"] for it in rebalanced}

    # Filter & update source buckets based on kept_map
    b1_ok = []
    for r in b1:
        k = f"b1:{r['id']}"
        if k in kept_map:
            r = dict(r)
            r["answer"] = kept_map[k]
            b1_ok.append(r)

    b2_ok = []
    for r in b2:
        k = f"b2:{r['id']}"
        if k in kept_map:
            r = dict(r)
            r["answer"] = kept_map[k]
            b2_ok.append(r)

    b3_ok = []
    for r in b3:
        k = f"b3:{r['id']}"
        if k in kept_map:
            r = dict(r)
            r["answer"] = kept_map[k]
            b3_ok.append(r)

    b1_kept_users = {r["user"]: r["answer"] for r in b1_ok}
    b4_ok = []
    for r in b4:
        if r.get("subbucket") == "notfound":
            k = f"b4nf:{r['id']}"
            if k in kept_map:
                r = dict(r)
                r["answer"] = kept_map[k]
                b4_ok.append(r)
        else:
            # Retry uses already-verified b1 answer if kept
            if r["user"] in b1_kept_users:
                r = dict(r)
                r["answer"] = b1_kept_users[r["user"]]
                b4_ok.append(r)

    b5_ok = []
    for d in b5:
        ok_all = True
        new_turns = []
        for ti, tr in enumerate(d["turns"]):
            k = f"b5:{d['id']}:t{ti}"
            if k not in kept_map:
                ok_all = False
                break
            nt = dict(tr)
            nt["answer"] = kept_map[k]
            new_turns.append(nt)
        if ok_all:
            nd = dict(d)
            nd["turns"] = new_turns
            b5_ok.append(nd)

    b6a_ok = []
    for r in b6a:
        k = f"b6a:{r['id']}"
        if k in kept_map:
            r = dict(r)
            r["answer"] = kept_map[k]
            b6a_ok.append(r)

    b6b_ok = []
    for r in b6b:
        k = f"b6b:{r['id']}"
        if k in kept_map:
            r = dict(r)
            r["answer"] = kept_map[k]
            b6b_ok.append(r)

    # Unfold voice rows + load pure-Chinese text backbone & daily anchor
    voice_rows = unfold_all_voice_buckets(b1_ok, b2_ok, b3_ok, b4_ok, b5_ok, b6a_ok, b6b_ok)
    b7_rows = [("b7_text_web_zh", r) for r in load_jsonl(OUT_DIR / "bucket7_text_web_zh.jsonl")]
    b8_rows = [("b8_daily_chat_zh", r) for r in load_jsonl(OUT_DIR / "bucket8_daily_chat_zh.jsonl")]

    all_labeled = voice_rows + b7_rows + b8_rows

    # Stage 4D: Final 6-Gate Hard Certification + Exact Dedup + Exact RWKV Byte-Trie Token Audit
    seen_sha: set[str] = set()
    voice_think_counts = collections.Counter()
    final_rows: list[tuple[str, dict[str, Any]]] = []
    gate_drops = collections.Counter()
    tok_totals = 0
    sup_totals = 0
    max_row_toks = 0

    for bname, obj in all_labeled:
        ok_fmt, reason = verify_row_format_and_tools(obj)
        if not ok_fmt:
            gate_drops[f"fmt:{reason}"] += 1
            continue
        s0 = obj["segments"][0]["text"]
        s1 = obj["segments"][1]["text"]
        is_voice = bname.startswith(("b1_", "b2_", "b3_", "b4_", "b5_", "b6"))

        # Check exact dedup
        h = hashlib.sha256((s0 + "\0" + s1).encode("utf-8")).hexdigest()
        if h in seen_sha:
            gate_drops["exact_dup"] += 1
            continue

        # Final zero-leakage gate on user utterances!
        parts = re.split(r"(?:^|\n\n)User:\s*", s0)
        real_us = [
            p.split("\n\nAssistant:", 1)[0].strip()
            for p in parts[1:]
            if not p.strip().startswith("<tool_response>")
            and not p.strip().startswith("Use the Tool results")
            and not p.strip().startswith("The tool call failed")
        ]
        user_blob = "\n".join(real_us)
        leaked, lreason = guard.is_leaked(user_blob, voice_mode=is_voice)
        if leaked:
            gate_drops[f"leak:{lreason.split(':')[0]}"] += 1
            continue

        # Voice-specific think uniqueness cap (<= 3 identical voice thinks globally!)
        if is_voice:
            th = s1.split("</think>", 1)[0].lstrip(">").strip()
            if voice_think_counts[th] >= 3:
                gate_drops["voice_think_repeat_gt3"] += 1
                continue
            voice_think_counts[th] += 1

        # Exact RWKV token count check
        t0_n = len(tok.encode(s0))
        t1_n = len(tok.encode(s1))
        t2_n = len(tok.encode(obj["segments"][2]["text"]))
        tot_n = t0_n + t1_n + t2_n
        if tot_n > MAX_CTX_TOKENS:
            gate_drops["over_ctx_24576"] += 1
            continue

        seen_sha.add(h)
        tok_totals += tot_n
        sup_totals += t1_n
        if tot_n > max_row_toks:
            max_row_toks = tot_n
        final_rows.append((bname, obj))

    # Deterministic shuffle for training
    rng = random.Random(20261210)
    rng.shuffle(final_rows)

    out_jsonl = OUT_DIR / "train_v3_zh.jsonl"
    out_gz = OUT_DIR / "train_v3_zh.jsonl.gz"
    sha_hasher = hashlib.sha256()
    with out_jsonl.open("w", encoding="utf-8") as f, gzip.open(out_gz, "wt", encoding="utf-8") as gz:
        for _, obj in final_rows:
            line = json.dumps(obj, ensure_ascii=False) + "\n"
            f.write(line)
            gz.write(line)
            sha_hasher.update(line.encode("utf-8"))

    # Exhaustive audit report over final_rows
    bucket_counts = collections.Counter(b for b, _ in final_rows)
    voice_ans_rows = []
    voice_call_rows = []
    voice_thinks_all = collections.Counter()
    voice_tags = collections.Counter()
    voice_starters2 = collections.Counter()
    voice_word_rates = collections.Counter()
    voice_roleplay_by_bucket = collections.Counter()
    voice_query_bad = 0
    voice_query_total = 0
    voice_turns_dist = collections.Counter()
    voice_asr_noisy_turns = 0
    samples_by_bucket: dict[str, list[dict[str, str]]] = collections.defaultdict(list)

    for bname, obj in final_rows:
        s0 = obj["segments"][0]["text"]
        s1 = obj["segments"][1]["text"]
        is_voice = bname.startswith(("b1_", "b2_", "b3_", "b4_", "b5_", "b6"))
        th = s1.split("</think>", 1)[0].lstrip(">").strip()
        after = s1.rsplit("</think>", 1)[-1]
        ans = re.sub(r"\n\nUser:\s*$", "", after).strip()
        parts = re.split(r"(?:^|\n\n)User:\s*", s0)
        real_us = [
            p.split("\n\nAssistant:", 1)[0].strip()
            for p in parts[1:]
            if not p.strip().startswith("<tool_response>")
            and not p.strip().startswith("Use the Tool results")
            and not p.strip().startswith("The tool call failed")
        ]
        last_u = real_us[-1] if real_us else ""
        if len(samples_by_bucket[bname]) < 3:
            samples_by_bucket[bname].append(
                {
                    "turns": str(len(real_us)),
                    "user": last_u[:180],
                    "think": th[:120],
                    "action": ans[:240],
                }
            )
        if not is_voice:
            continue
        voice_thinks_all[th] += 1
        voice_turns_dist[len(real_us)] += 1
        if "<tool_call>" in ans:
            voice_call_rows.append(ans)
            for m in re.finditer(r'"queries"\s*:\s*\[([^\]]+)\]', ans):
                try:
                    qs = json.loads("[" + m.group(1) + "]")
                except Exception:
                    qs = []
                for q in qs:
                    voice_query_total += 1
                    if not validate_voice_query(str(q))[0]:
                        voice_query_bad += 1
        else:
            voice_ans_rows.append(ans)
            m_tag = TONE_TAG_RE.match(ans)
            voice_tags[m_tag.group(1) if m_tag else "NONE"] += 1
            clean = strip_tone(ans)
            voice_starters2[clean[:2]] += 1
            for w in ("呀", "啦", "嘛", "呢", "嘿嘿", "哎呀", "稍等", "刚帮你查", "我记得", "我知道"):
                if w in clean:
                    voice_word_rates[w] += 1
            if any(rp in clean for rp in ROLEPLAY_KEYWORDS):
                voice_roleplay_by_bucket[bname] += 1

    # Count ASR noisy turns in b5_ok
    b5_total_turns = sum(len(d["turns"]) for d in b5_ok)
    voice_asr_noisy_turns = sum(1 for d in b5_ok for tr in d["turns"] if tr.get("asr_noisy"))

    n_va = max(1, len(voice_ans_rows))
    audit = {
        "name": "dsh-2p9b-zh-v3",
        "format": "rwkv-lightning-segments-eos-target-v2",
        "total_rows": len(final_rows),
        "unique_rows": len(seen_sha),
        "bytes": out_jsonl.stat().st_size,
        "sha256": sha_hasher.hexdigest(),
        "exact_total_tokens": tok_totals,
        "exact_supervised_tokens": sup_totals,
        "supervised_ratio": round(sup_totals / max(1, tok_totals), 4),
        "max_row_tokens": max_row_toks,
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "voice_total_rows": sum(v for k, v in bucket_counts.items() if k.startswith(("b1_", "b2_", "b3_", "b4_", "b5_", "b6"))),
        "text_total_rows": bucket_counts.get("b7_text_web_zh", 0) + bucket_counts.get("b8_daily_chat_zh", 0),
        "critic_stats": critic_stats,
        "gate_drops": dict(gate_drops),
        "voice_quality_metrics": {
            "voice_final_answers": len(voice_ans_rows),
            "voice_tool_calls": len(voice_call_rows),
            "voice_unique_thinks": len(voice_thinks_all),
            "voice_max_think_repeat": max(voice_thinks_all.values()) if voice_thinks_all else 0,
            "voice_query_keyword_pass_rate": round(1.0 - voice_query_bad / max(1, voice_query_total), 4),
            "voice_query_bad_count": voice_query_bad,
            "voice_turns_dist": dict(sorted(voice_turns_dist.items())),
            "b5_asr_noisy_turns": f"{voice_asr_noisy_turns}/{b5_total_turns}",
            "tone_tags": dict(voice_tags),
            "top_10_starters2": [(k, v, f"{100*v/n_va:.2f}%") for k, v in voice_starters2.most_common(10)],
            "max_starter2_pct": round(100 * voice_starters2.most_common(1)[0][1] / n_va, 2) if voice_starters2 else 0.0,
            "word_rates_pct": {w: f"{100*voice_word_rates[w]/n_va:.2f}%" for w in ("呀", "啦", "嘛", "呢", "嘿嘿", "哎呀", "稍等", "刚帮你查", "我记得", "我知道")},
            "roleplay_keywords_by_bucket": dict(voice_roleplay_by_bucket),
            "answer_char_len_p50_p90_max": (
                [
                    int(statistics.median(len(strip_tone(a)) for a in voice_ans_rows)),
                    sorted(len(strip_tone(a)) for a in voice_ans_rows)[int(n_va * 0.9)],
                    max(len(strip_tone(a)) for a in voice_ans_rows),
                ]
                if voice_ans_rows
                else [0, 0, 0]
            ),
        },
        "samples_by_bucket": dict(sorted(samples_by_bucket.items())),
        "elapsed_s": round(time.time() - t0, 1),
    }

    (OUT_DIR / "audit_v3_zh.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Step4] ASSEMBLY & CERTIFICATION COMPLETE!")
    print(json.dumps({k: v for k, v in audit.items() if k != "samples_by_bucket"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
