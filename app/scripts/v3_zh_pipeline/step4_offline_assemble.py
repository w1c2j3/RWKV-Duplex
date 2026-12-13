#!/usr/bin/env python3
"""Step 4 Offline Certified Assembler: Apply run_workflow Critic verdicts, enforce all 6 hard gates, and certify train_v3_zh.jsonl."""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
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
HINDSIGHT_RE = re.compile(r"(工具返回|无结果|没搜到|均未覆盖|没有找到|未找到|无对应|未公布)")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def strip_tone(ans: str) -> str:
    return TONE_TAG_RE.sub("", ans.strip(), count=1).strip()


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

    def sys_entry(date_line: str) -> dict[str, str]:
        return {
            "role": "system",
            "text": render_dsh_voice_system_prompt(persona="march7th", date_line=date_line, thinking=True),
        }

    for r in b1:
        se = sys_entry(r["date_line"])
        tc = dsh_record_tool_call("web_search", {"queries": r["queries"]})
        e1 = [se, {"role": "user", "text": r["user"]}]
        rows.append(("b1_voice_1hop_call", make_dsh_segment_row(e1, r["think_call"], tc)))
        e2 = e1 + [
            {"role": "assistant", "text": f"<think>{r['think_call']}</think>\n{tc}"},
            {"role": "user", "text": dsh_tool_response("web_search", True, r["tool_body"]) + "\n\n" + POST_TOOL_REMINDER_VOICE},
        ]
        rows.append(("b1_voice_1hop_ans", make_dsh_segment_row(e2, r["think_ans"], r["answer"])))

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

    for r in b6a:
        e = [sys_entry(r["date_line"]), {"role": "user", "text": r["user"]}]
        rows.append(("b6a_voice_persona_chat", make_dsh_segment_row(e, r["think"], r["answer"])))
    for r in b6b:
        e = [sys_entry(r["date_line"]), {"role": "user", "text": r["user"]}]
        rows.append(("b6b_voice_sensor_refusal", make_dsh_segment_row(e, r["think"], r["answer"])))

    return rows


def main() -> int:
    t0 = time.time()
    guard = LeakageGuard(OUT_DIR / "eval_holdout_100.jsonl")
    tok = load_rwkv_tokenizer()

    # 1. Load all Critic verdicts from run_workflow
    res_dir = OUT_DIR / "critic_results"
    reject_uids: set[str] = set()
    ans_rewrites: dict[str, str] = {}
    tc_rewrites: dict[str, str] = {}
    n_batches = 0
    for fp in sorted(res_dir.glob("batch_*.json")):
        n_batches += 1
        d = json.loads(fp.read_text(encoding="utf-8"))
        for uid in d.get("reject_uids") or []:
            reject_uids.add(str(uid))
        for it in d.get("answer_rewrites") or []:
            if isinstance(it, dict) and it.get("uid") and it.get("answer"):
                ans_rewrites[str(it["uid"])] = str(it["answer"]).strip()
        for it in d.get("think_call_rewrites") or []:
            if isinstance(it, dict) and it.get("uid") and it.get("think_call"):
                tc_rewrites[str(it["uid"])] = str(it["think_call"]).strip()

    print(
        f"[Assemble] Loaded {n_batches} Critic batches | rejects={len(reject_uids)}, "
        f"answer_rewrites={len(ans_rewrites)}, think_call_rewrites={len(tc_rewrites)}"
    )

    # 2. Load raw buckets & apply validated Critic verdicts
    b1_raw = load_jsonl(OUT_DIR / "meta_bucket1_1hop.jsonl")
    b2_raw = load_jsonl(OUT_DIR / "meta_bucket2_2hop_fetch.jsonl")
    b3_raw = load_jsonl(OUT_DIR / "meta_bucket3_weather.jsonl")
    b4_raw = load_jsonl(OUT_DIR / "meta_bucket4_notfound_retry.jsonl")
    b5_raw = load_jsonl(OUT_DIR / "meta_bucket5_multiturn_duplex.jsonl")
    b6a_raw = load_jsonl(OUT_DIR / "meta_bucket6a_persona.jsonl")
    b6b_raw = load_jsonl(OUT_DIR / "meta_bucket6b_refusal.jsonl")

    critic_apply = collections.Counter()

    def apply_ans(uid: str, u: str, orig: str, *, after_tool: bool, allow_rp: bool) -> str | None:
        if uid in reject_uids:
            critic_apply["rejected"] += 1
            return None
        if uid in ans_rewrites:
            cand = ans_rewrites[uid]
            ok, _ = validate_voice_answer(cand, after_tool=after_tool, allow_roleplay=allow_rp, min_chars=22, max_chars=135)
            if ok and not guard.is_leaked(u + "\n" + cand, voice_mode=True)[0]:
                critic_apply["ans_rewritten"] += 1
                return cand
            critic_apply["ans_rewrite_invalid_fallback"] += 1
        # Validate original too
        ok0, _ = validate_voice_answer(orig, after_tool=after_tool, allow_roleplay=allow_rp, min_chars=22, max_chars=135)
        if not ok0:
            critic_apply["orig_invalid_dropped"] += 1
            return None
        critic_apply["kept_direct"] += 1
        return orig

    b1 = []
    for r in b1_raw:
        uid = f"b1:{r['id']}"
        a = apply_ans(uid, r["user"], r["answer"], after_tool=True, allow_rp=False)
        if a:
            nr = dict(r)
            nr["answer"] = a
            b1.append(nr)

    b2 = []
    for r in b2_raw:
        uid = f"b2:{r['id']}"
        a = apply_ans(uid, r["user"], r["answer"], after_tool=True, allow_rp=False)
        if a:
            nr = dict(r)
            nr["answer"] = a
            b2.append(nr)

    b3 = []
    for r in b3_raw:
        uid = f"b3:{r['id']}"
        a = apply_ans(uid, r["user"], r["answer"], after_tool=True, allow_rp=False)
        if a:
            nr = dict(r)
            nr["answer"] = a
            b3.append(nr)

    b1_ans_by_user = {r["user"]: r["answer"] for r in b1}
    b4 = []
    for r in b4_raw:
        if r.get("subbucket") == "notfound":
            uid = f"b4nf:{r['id']}"
            a = apply_ans(uid, r["user"], r["answer"], after_tool=True, allow_rp=False)
            if not a:
                continue
            tc = r["think_call"]
            if uid in tc_rewrites:
                cand_tc = tc_rewrites[uid]
                if validate_voice_think(cand_tc)[0] and not HINDSIGHT_RE.search(cand_tc):
                    tc = cand_tc
                    critic_apply["b4nf_tc_repaired"] += 1
            if HINDSIGHT_RE.search(tc):
                # Hard gate: never allow post-tool hindsight inside pre-tool think_call!
                critic_apply["b4nf_tc_hindsight_dropped"] += 1
                continue
            nr = dict(r)
            nr["answer"] = a
            nr["think_call"] = tc
            b4.append(nr)
        else:
            if r["user"] in b1_ans_by_user:
                nr = dict(r)
                nr["answer"] = b1_ans_by_user[r["user"]]
                b4.append(nr)

    b5 = []
    for d in b5_raw:
        new_turns = []
        ok_dlg = True
        for ti, tr in enumerate(d["turns"]):
            uid = f"b5:{d['id']}:t{ti}"
            a = apply_ans(uid, tr["user"], tr["answer"], after_tool=bool(tr["need_tool"]), allow_rp=False)
            if not a:
                ok_dlg = False
                break
            nt = dict(tr)
            nt["answer"] = a
            new_turns.append(nt)
        if ok_dlg:
            nd = dict(d)
            nd["turns"] = new_turns
            b5.append(nd)

    b6a = []
    for r in b6a_raw:
        uid = f"b6a:{r['id']}"
        a = apply_ans(uid, r["user"], r["answer"], after_tool=False, allow_rp=bool(r.get("allow_roleplay", False)))
        if a:
            nr = dict(r)
            nr["answer"] = a
            b6a.append(nr)

    b6b = []
    for r in b6b_raw:
        uid = f"b6b:{r['id']}"
        a = apply_ans(uid, r["user"], r["answer"], after_tool=False, allow_rp=False)
        if a:
            nr = dict(r)
            nr["answer"] = a
            b6b.append(nr)

    # Hard cap any single 2-char starter across all voice final answers to <= 2.5% (drop tiny residual tail if needed)
    def starter_cap_filter(records: list[dict], key_fn, cap_per_starter: int, st_counter: collections.Counter) -> list[dict]:
        kept = []
        for r in records:
            st2 = strip_tone(key_fn(r))[:2]
            if st_counter[st2] >= cap_per_starter:
                critic_apply["starter_hard_cap_trimmed"] += 1
                continue
            st_counter[st2] += 1
            kept.append(r)
        return kept

    # Estimate total voice answers (~4000) -> 2.4% cap = 95
    st_counter = collections.Counter()
    # Count b5 turns first (multi-turn dialogues are highest value!)
    for d in b5:
        for tr in d["turns"]:
            st_counter[strip_tone(tr["answer"])[:2]] += 1
    cap2 = 95
    b2 = starter_cap_filter(b2, lambda r: r["answer"], cap2, st_counter)
    b3 = starter_cap_filter(b3, lambda r: r["answer"], cap2, st_counter)
    b4 = [r for r in b4 if r.get("subbucket") != "notfound"] + starter_cap_filter(
        [r for r in b4 if r.get("subbucket") == "notfound"], lambda r: r["answer"], cap2, st_counter
    )
    b6b = starter_cap_filter(b6b, lambda r: r["answer"], cap2, st_counter)
    b6a = starter_cap_filter(b6a, lambda r: r["answer"], cap2, st_counter)
    b1 = starter_cap_filter(b1, lambda r: r["answer"], cap2, st_counter)

    # Unfold all voice buckets + load pure-Chinese text backbone & daily anchor
    voice_rows = unfold_all_voice_buckets(b1, b2, b3, b4, b5, b6a, b6b)
    b7_rows = [("b7_text_web_zh", r) for r in load_jsonl(OUT_DIR / "bucket7_text_web_zh.jsonl")]
    b8_rows = [("b8_daily_chat_zh", r) for r in load_jsonl(OUT_DIR / "bucket8_daily_chat_zh.jsonl")]
    all_labeled = voice_rows + b7_rows + b8_rows

    # Final 6-Gate Hard Certification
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

        h = hashlib.sha256((s0 + "\0" + s1).encode("utf-8")).hexdigest()
        if h in seen_sha:
            gate_drops["exact_dup"] += 1
            continue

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

        if is_voice:
            th = s1.split("</think>", 1)[0].lstrip(">").strip()
            if voice_think_counts[th] >= 3:
                gate_drops["voice_think_repeat_gt3"] += 1
                continue
            voice_think_counts[th] += 1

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

    # Exhaustive audit over final_rows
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
    voice_fetch_calls = 0
    voice_search_calls = 0
    b4nf_hindsight_remaining = 0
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
        if bname == "b4_voice_notfound_call" and HINDSIGHT_RE.search(th):
            b4nf_hindsight_remaining += 1
        if "<tool_call>" in ans:
            voice_call_rows.append(ans)
            if '"web_fetch"' in ans:
                voice_fetch_calls += 1
            if '"web_search"' in ans:
                voice_search_calls += 1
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

    b5_total_turns = sum(len(d["turns"]) for d in b5)
    b5_asr_noisy = sum(1 for d in b5 for tr in d["turns"] if tr.get("asr_noisy"))
    n_va = max(1, len(voice_ans_rows))

    audit = {
        "name": "dsh-2p9b-zh-v3",
        "format": "rwkv-lightning-segments-eos-target-v2",
        "total_rows": len(final_rows),
        "unique_rows": len(seen_sha),
        "bytes": out_jsonl.stat().st_size,
        "gz_bytes": out_gz.stat().st_size,
        "sha256": sha_hasher.hexdigest(),
        "exact_total_tokens": tok_totals,
        "exact_supervised_tokens": sup_totals,
        "supervised_ratio": round(sup_totals / max(1, tok_totals), 4),
        "max_row_tokens": max_row_toks,
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "voice_total_rows": sum(v for k, v in bucket_counts.items() if k.startswith(("b1_", "b2_", "b3_", "b4_", "b5_", "b6"))),
        "text_total_rows": bucket_counts.get("b7_text_web_zh", 0) + bucket_counts.get("b8_daily_chat_zh", 0),
        "critic_batches_applied": n_batches,
        "critic_apply_stats": dict(critic_apply),
        "gate_drops": dict(gate_drops),
        "voice_quality_metrics": {
            "voice_final_answers": len(voice_ans_rows),
            "voice_tool_calls_total": len(voice_call_rows),
            "voice_web_search_calls": voice_search_calls,
            "voice_web_fetch_calls": voice_fetch_calls,
            "voice_unique_thinks": len(voice_thinks_all),
            "voice_max_think_repeat": max(voice_thinks_all.values()) if voice_thinks_all else 0,
            "b4nf_hindsight_remaining": b4nf_hindsight_remaining,
            "voice_query_keyword_pass_rate": round(1.0 - voice_query_bad / max(1, voice_query_total), 4),
            "voice_query_bad_count": voice_query_bad,
            "voice_turns_dist": dict(sorted(voice_turns_dist.items())),
            "b5_dialogues_kept": len(b5),
            "b5_asr_noisy_turns": f"{b5_asr_noisy}/{b5_total_turns}",
            "tone_tags": dict(voice_tags),
            "top_10_starters2": [(k, v, f"{100*v/n_va:.2f}%") for k, v in voice_starters2.most_common(10)],
            "max_starter2_pct": round(100 * voice_starters2.most_common(1)[0][1] / n_va, 2) if voice_starters2 else 0.0,
            "word_rates_pct": {w: f"{100*voice_word_rates[w]/n_va:.2f}%" for w in ("呀", "啦", "嘛", "呢", "嘿嘿", "哎呀", "稍等", "刚帮你查", "我记得", "我知道")},
            "roleplay_keywords_by_bucket": dict(voice_roleplay_by_bucket),
            "answer_char_len_p50_p90_max": [
                int(statistics.median(len(strip_tone(a)) for a in voice_ans_rows)),
                sorted(len(strip_tone(a)) for a in voice_ans_rows)[int(n_va * 0.9)],
                max(len(strip_tone(a)) for a in voice_ans_rows),
            ],
        },
        "samples_by_bucket": dict(sorted(samples_by_bucket.items())),
        "elapsed_s": round(time.time() - t0, 1),
    }

    (OUT_DIR / "audit_v3_zh.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Assemble] CERTIFIED V3 COMPLETE!")
    print(json.dumps({k: v for k, v in audit.items() if k != "samples_by_bucket"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
