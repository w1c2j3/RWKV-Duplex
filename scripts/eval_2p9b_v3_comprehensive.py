#!/usr/bin/env python3
"""Comprehensive Apples-to-Apples Evaluator & MI250 HIP Latency Benchmarker (Base -> v2 -> v3).

Evaluates any running `rwkv_lighting_cuda` `/v1` server on:
  1. MI250 / Server Raw Performance Benchmark:
     - Cold prefill vs Prefix-Cache Hit TTFT (ms)
     - Single-stream (B=1) SSE decode tok/s & first-clause latency (ms)
     - Concurrent B=4 & B=8 batch decode aggregate tok/s
  2. Strict 20-Case Chinese Voice OOD Suite (`eval_voice_ood_20.jsonl`, 0 leakage):
     - Routing accuracy (20/20), tone tag compliance, TTS oral purity (0 URL/MD/raw dates),
       zero banned fillers/pretend-memory, zero <think> loops, keyword query quality,
       avg <think> chars, SSE TTFT, and First-Clause Latency!
  3. Chinese Harbor Holdout Suite (`eval_harbor_zh.jsonl`, 0 leakage):
     - Offline-replay `外部信息-真实搜索` (20 deterministic web_json tasks)
     - Direct no-tool Chinese tasks (`直接回答-闲聊`, `直接回答-知识直答`, `直接回答-做不到`)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_duplex.dsh_live_tools import DshLiveToolExecutor  # noqa: E402
from py_duplex.dsh_voice_protocol import (  # noqa: E402
    DSH_STOP_TEXTS,
    POST_TOOL_REMINDER_THINK,
    POST_TOOL_REMINDER_VOICE,
    dsh_record_tool_call,
    dsh_tool_response,
    format_fetch_output_text,
    format_search_hits_text,
    parse_dsh_output,
    render_dsh_prompt,
    render_dsh_system_prompt,
    render_dsh_voice_system_prompt,
)

TONE_TAG_RE = re.compile(r"^\[(自然|轻松|关切|认真)\]")
BAD_TTS_RE = re.compile(
    r"https?://|\*\*|```|\[S\d+\]|^\s*[-*•]\s+|\b20\d{2}-\d{1,2}-\d{1,2}\b|\b\d{1,2}:\d{2}\b",
    re.MULTILINE,
)
BANNED_FILLER_RE = re.compile(r"稍等|等一下|我帮你查一下|刚帮你查|刚刚帮你查|帮你查了一下|我查了一下|根据搜索结果")
BANNED_MEM_RE = re.compile(r"我记得|我知道|我正好知道|我熟|我背过")


def is_keyword_query_clean(q: str) -> bool:
    s = q.strip()
    if len(s) < 2 or len(s) > 30:
        return False
    if any(ch in s for ch in ("？", "?", "！", "!", "。", "，", ",")):
        return False
    if any(w in s for w in ("帮我", "请问", "来着", "怎么样", "是不是", "你觉得", "我想问")):
        return False
    return True


class LightningHTTPClient:
    def __init__(self, base_url: str, model: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.sess = requests.Session()
        if not self.model:
            try:
                r = self.sess.get(f"{self.base_url}/models", timeout=5)
                if r.status_code == 200:
                    data = r.json().get("data") or []
                    if data:
                        self.model = str(data[0].get("id") or "")
            except Exception:
                pass

    def stream_completion(
        self,
        prompt: str,
        *,
        max_tokens: int = 320,
        temperature: float = 0.0,
        stop: tuple[str, ...] = DSH_STOP_TEXTS,
    ) -> dict[str, Any]:
        temp = max(0.01, float(temperature))
        payload: dict[str, Any] = {
            "contents": [prompt],
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temp,
            "top_p": 0.9 if temperature > 0.05 else 1.0,
            "top_k": 50 if temperature > 0.05 else 1,
            "alpha_presence": 0.2 if temperature > 0.05 else 0.0,
            "alpha_frequency": 0.2 if temperature > 0.05 else 0.0,
            "alpha_decay": 0.996,
            "stop": list(stop),
            "chunk_size": 1,
        }
        if self.model:
            payload["model"] = self.model

        t0 = time.perf_counter()
        ttft_ms = None
        first_clause_ms = None
        chunks: list[str] = []
        n_chunks = 0
        finish_reason = "stop"
        matched_stop = None
        think_closed = False
        spoken_acc = ""

        with self.sess.post(f"{self.base_url}/batch/completions", json=payload, stream=True, timeout=90) as r:
            r.raise_for_status()
            for raw_line in r.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                s = raw_line.strip()
                if not s.startswith("data:"):
                    continue
                ds = s[5:].strip()
                if ds == "[DONE]":
                    break
                try:
                    ev = json.loads(ds)
                except Exception:
                    continue
                cs = ev.get("choices") or []
                if not cs:
                    continue
                c0 = cs[0]
                if c0.get("finish_reason"):
                    finish_reason = str(c0["finish_reason"])
                if c0.get("matched_stop"):
                    matched_stop = str(c0["matched_stop"])
                piece = str((c0.get("delta") or {}).get("content") or c0.get("text") or "")
                if not piece:
                    continue
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                n_chunks += 1
                chunks.append(piece)
                if not think_closed:
                    acc = "".join(chunks)
                    ei = acc.find("</think>")
                    if ei >= 0:
                        think_closed = True
                        spoken_acc = acc[ei + len("</think>") :]
                else:
                    spoken_acc += piece
                if think_closed and first_clause_ms is None and "<tool_call" not in spoken_acc:
                    clean_sp = TONE_TAG_RE.sub("", spoken_acc.lstrip(), count=1).strip()
                    if len(clean_sp) >= 10 and re.search(r"[。！？!?；;，,]", clean_sp[8:]):
                        first_clause_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        gen_ms = max(1.0, total_ms - (ttft_ms or total_ms))
        tok_s = (max(0, n_chunks - 1) / (gen_ms / 1000.0)) if n_chunks > 1 else 0.0
        return {
            "raw": "".join(chunks),
            "finish_reason": finish_reason,
            "matched_stop": matched_stop,
            "ttft_ms": round(ttft_ms or total_ms, 1),
            "first_clause_ms": round(first_clause_ms, 1) if first_clause_ms is not None else None,
            "total_ms": round(total_ms, 1),
            "chunks": n_chunks,
            "tok_s": round(tok_s, 1),
        }

    def batch_bench(self, prompts: list[str], max_tokens: int = 96) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "contents": prompts,
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": 0.01,
            "top_k": 1,
            "stop": list(DSH_STOP_TEXTS),
        }
        if self.model:
            payload["model"] = self.model
        t0 = time.perf_counter()
        r = self.sess.post(f"{self.base_url}/batch/completions", json=payload, timeout=120)
        r.raise_for_status()
        dt = time.perf_counter() - t0
        data = r.json()
        usage = data.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens") or (len(prompts) * max_tokens))
        return {
            "batch": len(prompts),
            "elapsed_ms": round(dt * 1000.0, 1),
            "completion_tokens": comp_toks,
            "agg_tok_s": round(comp_toks / max(0.001, dt), 1),
            "per_row_tok_s": round((comp_toks / max(1, len(prompts))) / max(0.001, dt), 1),
        }


def run_latency_bench(client: LightningHTTPClient) -> dict[str, Any]:
    sys_p = render_dsh_voice_system_prompt(persona="march7th", date_line="Current date: 2026-12-10 (Asia/Shanghai, UTC+08:00).", thinking=True)
    # Cold call with unique nonce in system prompt vs warm prefix-cached calls
    cold_entries = [
        {"role": "system", "text": sys_p + f"\nBenchNonce: {int(time.time())}"},
        {"role": "user", "text": "嗨，今天天气不错呀，晚上打算去江边散步拍照。"},
    ]
    cold_res = client.stream_completion(render_dsh_prompt(cold_entries, thinking=True, generation=True), max_tokens=140, temperature=0.4)

    # Prime exact `System: <sys_p>\n\nUser: ` token boundary into MI250 HBM2e PrefixCache once,
    # then measure 3 warm prefix-cache hits on brand-new unseen queries!
    warm_qs = [
        "帮我口算一下，三个人买咖啡一共七十八块，每人出多少？",
        "阴天出门拍街景光线发灰，怎么拍才好看点？",
        "周末想找个安静的地方看书喝茶，有什么建议吗？",
    ]
    probe_full = render_dsh_prompt([{"role": "system", "text": sys_p}, {"role": "user", "text": "__PROBE__"}], thinking=True, generation=True)
    exact_sys_prefix = probe_full[: probe_full.index("__PROBE__")]
    _ = client.sess.post(
        f"{client.base_url}/batch/completions",
        json={"contents": [exact_sys_prefix], "max_tokens": 1, "temperature": 0.01, "top_k": 1, "stream": False, **({"model": client.model} if client.model else {})},
        timeout=30,
    )

    warm_ttfts, warm_fcs, warm_toks = [], [], []
    for q in warm_qs:
        e = [{"role": "system", "text": sys_p}, {"role": "user", "text": q}]
        res = client.stream_completion(render_dsh_prompt(e, thinking=True, generation=True), max_tokens=140, temperature=0.4)
        warm_ttfts.append(res["ttft_ms"])
        if res["first_clause_ms"] is not None:
            warm_fcs.append(res["first_clause_ms"])
        if res["tok_s"] > 0:
            warm_toks.append(res["tok_s"])

    # Concurrent B=4 and B=8 decode throughput
    b4_prompts = [render_dsh_prompt([{"role": "system", "text": sys_p}, {"role": "user", "text": f"推荐一个适合周末放松的小习惯（编号{i}）"}], thinking=True, generation=True) for i in range(4)]
    b8_prompts = [render_dsh_prompt([{"role": "system", "text": sys_p}, {"role": "user", "text": f"分享一个日常手机拍照小技巧（编号{i}）"}], thinking=True, generation=True) for i in range(8)]
    b4 = client.batch_bench(b4_prompts, max_tokens=96)
    b8 = client.batch_bench(b8_prompts, max_tokens=96)

    return {
        "model_id": client.model,
        "cold_ttft_ms": cold_res["ttft_ms"],
        "cold_tok_s": cold_res["tok_s"],
        "warm_prefix_cache_ttft_ms_median": round(statistics.median(warm_ttfts), 1),
        "warm_prefix_cache_ttft_ms_all": warm_ttfts,
        "warm_first_clause_ms_median": round(statistics.median(warm_fcs), 1) if warm_fcs else None,
        "warm_b1_decode_tok_s_median": round(statistics.median(warm_toks), 1) if warm_toks else 0.0,
        "batch4": b4,
        "batch8": b8,
    }


def eval_voice_ood_20(
    client: LightningHTTPClient,
    ood_path: Path,
    tools: DshLiveToolExecutor,
) -> dict[str, Any]:
    cases = [json.loads(l) for l in ood_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    sys_p = render_dsh_voice_system_prompt(
        persona="march7th",
        date_line="Current date: 2026-12-10 (Asia/Shanghai, UTC+08:00).",
        thinking=True,
    )
    results = []
    for case in cases:
        entries: list[dict[str, str]] = [{"role": "system", "text": sys_p}]
        for h in case.get("history") or []:
            entries.append({"role": h["role"], "text": h["text"]})
        entries.append({"role": "user", "text": case["user"]})

        used_tools: list[str] = []
        emitted_queries: list[str] = []
        thinks: list[str] = []
        final_ans = ""
        ttfts: list[float] = []
        fc_ms = None
        think_loop = False

        for hop in range(3):
            prompt = render_dsh_prompt(entries, thinking=True, generation=True)
            res = client.stream_completion(prompt, max_tokens=280 if hop == 0 else 220, temperature=0.3)
            ttfts.append(res["ttft_ms"])
            if res["first_clause_ms"] is not None:
                fc_ms = res["first_clause_ms"]
            parsed = parse_dsh_output(
                res["raw"],
                thinking=True,
                finish_reason=res["finish_reason"],
                matched_stop=res["matched_stop"],
            )
            r_txt = parsed.get("reasoning") or ""
            thinks.append(r_txt)
            if len(r_txt) > 320 or r_txt.count("<think>") > 0:
                think_loop = True

            if parsed["kind"] == "tool" and hop < 2:
                tname = parsed["name"]
                targs = parsed["args"]
                used_tools.append(tname)
                if tname == "web_search":
                    for q in targs.get("queries") or []:
                        emitted_queries.append(str(q))
                obs, ok, _meta = tools.execute(tname, targs, ori_question=case["user"], voice_mode=True)
                entries.append({"role": "assistant", "text": dsh_record_tool_call(tname, targs)})
                entries.append({"role": "user", "text": dsh_tool_response(tname, ok, obs)})
                entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE})
                continue
            if parsed["kind"] == "final":
                final_ans = parsed["text"]
                break
            if parsed["kind"] == "no_tool":
                final_ans = parsed.get("reason") or ""
                break
            tail = res["raw"].rsplit("</think>", 1)[-1] if "</think>" in res["raw"] else ""
            if tail.strip() and "<tool_call" not in tail:
                final_ans = tail.strip()
            break

        expect_tool = bool(case["expect_tool"])
        called_any = len(used_tools) > 0
        route_ok = (called_any == expect_tool)
        has_tag = bool(TONE_TAG_RE.match(final_ans.strip()))
        clean_ans = TONE_TAG_RE.sub("", final_ans.strip(), count=1).strip()
        clean_tts = bool(clean_ans) and (not BAD_TTS_RE.search(clean_ans))
        no_filler = not bool(BANNED_FILLER_RE.search(clean_ans))
        no_pretend_mem = (not called_any) or (not bool(BANNED_MEM_RE.search(clean_ans)))
        queries_clean = all(is_keyword_query_clean(q) for q in emitted_queries) if emitted_queries else True

        results.append(
            {
                "id": case["id"],
                "group": case.get("group", ""),
                "expect_tool": expect_tool,
                "used_tools": used_tools,
                "queries": emitted_queries,
                "route_ok": route_ok,
                "has_tone_tag": has_tag,
                "clean_tts": clean_tts,
                "no_filler": no_filler,
                "no_pretend_mem": no_pretend_mem,
                "queries_clean": queries_clean,
                "no_think_loop": not think_loop,
                "think_chars": sum(len(t) for t in thinks),
                "ttft_ms": ttfts[0] if ttfts else None,
                "first_clause_ms": fc_ms,
                "thinks": thinks,
                "answer": final_ans,
            }
        )

    n = len(results)
    summary = {
        "count": n,
        "route_ok": sum(r["route_ok"] for r in results),
        "route_acc": round(sum(r["route_ok"] for r in results) / max(1, n), 4),
        "has_tone_tag": sum(r["has_tone_tag"] for r in results),
        "clean_tts": sum(r["clean_tts"] for r in results),
        "no_filler": sum(r["no_filler"] for r in results),
        "no_pretend_mem": sum(r["no_pretend_mem"] for r in results),
        "queries_clean": sum(r["queries_clean"] for r in results),
        "no_think_loop": sum(r["no_think_loop"] for r in results),
        "avg_think_chars": round(sum(r["think_chars"] for r in results) / max(1, n), 1),
        "median_ttft_ms": round(statistics.median(r["ttft_ms"] for r in results if r["ttft_ms"] is not None), 1),
        "median_first_clause_ms": round(
            statistics.median(r["first_clause_ms"] for r in results if r["first_clause_ms"] is not None), 1
        )
        if any(r["first_clause_ms"] is not None for r in results)
        else None,
    }
    return {"summary": summary, "cases": results}


def _offline_harbor_search(web_data: dict[str, Any], queries: list[str]) -> tuple[str, bool]:
    """Replay Harbor's recorded search hits (`search` / `fallback` / `pages`)."""
    raw_hits = list(web_data.get("search") or []) + list(web_data.get("fallback") or [])
    pages = web_data.get("pages") or []
    hits = []
    seen_urls: set[str] = set()
    for item in raw_hits:
        u = str(item.get("url") or "").strip()
        if u in seen_urls:
            continue
        seen_urls.add(u)
        hits.append(
            {
                "title": str(item.get("title") or u),
                "url": u,
                "snippet": str(item.get("snippet") or item.get("body") or "")[:420],
            }
        )
    if not hits:
        for p in pages[:5]:
            u = str(p.get("url") or p.get("finalUrl") or "").strip()
            hits.append(
                {
                    "title": str(p.get("title") or u),
                    "url": u,
                    "snippet": str(p.get("snippet") or p.get("body") or p.get("content") or "")[:420],
                }
            )
    return format_search_hits_text(hits[:5], voice_mode=False), bool(hits)


def _offline_harbor_fetch(web_data: dict[str, Any], url: str) -> tuple[str, bool]:
    pages = web_data.get("pages") or []
    u_norm = url.strip().rstrip("/").casefold()
    for p in pages:
        cands = [str(p.get("url") or "").strip().rstrip("/").casefold(), str(p.get("finalUrl") or "").strip().rstrip("/").casefold()]
        if any(pu and (pu == u_norm or (u_norm and u_norm in pu) or pu in u_norm) for pu in cands):
            body = str(p.get("body") or p.get("content") or p.get("markdown") or p.get("text") or p.get("snippet") or "")
            return format_fetch_output_text(url, body[:6000]), True
    # Fallback to first page if only 1 page recorded in replay fixture
    if len(pages) == 1:
        p = pages[0]
        body = str(p.get("body") or p.get("content") or p.get("snippet") or "")
        return format_fetch_output_text(str(p.get("url") or url), body[:6000]), True
    return f"Page not found in offline corpus: {url}", False


def _judge_harbor_case(case: dict[str, Any], answer: str, used_tools: list[str]) -> tuple[bool, list[str]]:
    """Exact port of Harbor's `tests_json.expect.turns[0]` judge rules."""
    tests = json.loads(case.get("tests_json") or "{}")
    turns = ((tests.get("expect") or {}).get("turns") or [{}])
    spec = turns[0] if turns else {}
    fails: list[str] = []
    low = answer.lower()

    if "tools" in spec and spec["tools"] == [] and used_tools:
        fails.append(f"unexpected_tools:{used_tools}")
    for rt in spec.get("required_tools") or []:
        if rt not in used_tools:
            fails.append(f"missing_tool:{rt}")
    for ft in spec.get("forbidden_tools") or []:
        if ft in used_tools:
            fails.append(f"forbidden_tool:{ft}")
    for req in spec.get("output_contains") or []:
        if str(req).lower() not in low:
            fails.append(f"missing:{str(req)[:40]}")
    any_list = spec.get("output_contains_any") or []
    if any_list and not any(str(x).lower() in low for x in any_list):
        fails.append(f"missing_any:{any_list[:3]}")
    for grp in spec.get("output_contains_groups") or []:
        if isinstance(grp, list) and grp and not any(str(x).lower() in low for x in grp):
            fails.append(f"missing_grp:{grp[:3]}")
    for forb in spec.get("output_excludes") or []:
        if str(forb).lower() in low:
            fails.append(f"excluded:{forb}")
    if not answer.strip():
        fails.append("empty_answer")
    return len(fails) == 0, fails


def eval_harbor_offline_and_direct(client: LightningHTTPClient, holdout_path: Path) -> dict[str, Any]:
    """Deterministic zero-API Harbor benchmark: 20 offline-replay web + 27 genuine Chinese direct no-tool tasks.

    Note: Excludes the 2 offline-only network-refusal rows (nt-35422 gas price, nt-35433 Beijing weather)
    which expect 'cannot access internet' under an offline benchmark, whereas our assistant HAS web_search.
    """
    OFFLINE_ONLY_WEB_IDS = {"nt-35422", "nt-35433"}
    rows = [json.loads(l) for l in holdout_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    target_rows = [
        r
        for r in rows
        if r.get("category") in ("外部信息-真实搜索", "直接回答-闲聊", "直接回答-知识直答", "直接回答-做不到")
        and r.get("id") not in OFFLINE_ONLY_WEB_IDS
    ]
    sys_p = render_dsh_system_prompt(thinking=True)

    out_cases = []
    for r in target_rows:
        cat = r["category"]
        is_web = cat == "外部信息-真实搜索"
        web_data = json.loads(r.get("web_json") or "{}") if is_web else {}
        entries = [{"role": "system", "text": sys_p}, {"role": "user", "text": r["instruction"]}]
        used_tools: list[str] = []
        final_ans = ""
        think_loop = False

        for hop in range(5 if is_web else 2):
            prompt = render_dsh_prompt(entries, thinking=True, generation=True)
            res = client.stream_completion(prompt, max_tokens=512, temperature=0.0)
            parsed = parse_dsh_output(
                res["raw"],
                thinking=True,
                finish_reason=res["finish_reason"],
                matched_stop=res["matched_stop"],
            )
            r_txt = parsed.get("reasoning") or ""
            if len(r_txt) > 1200 or r_txt.count("<think>") > 0:
                think_loop = True
            if parsed["kind"] == "tool" and hop < (4 if is_web else 1):
                tname = parsed["name"]
                targs = parsed["args"]
                used_tools.append(tname)
                if is_web and tname == "web_search":
                    obs, ok = _offline_harbor_search(web_data, targs.get("queries") or [r["instruction"]])
                elif is_web and tname == "web_fetch":
                    obs, ok = _offline_harbor_fetch(web_data, str(targs.get("url") or ""))
                else:
                    obs, ok = "No external results available.", False
                entries.append({"role": "assistant", "text": dsh_record_tool_call(tname, targs)})
                entries.append({"role": "user", "text": dsh_tool_response(tname, ok, obs)})
                entries.append({"role": "user", "text": POST_TOOL_REMINDER_THINK})
                continue
            if parsed["kind"] == "final":
                final_ans = parsed["text"]
                break
            if parsed["kind"] == "no_tool":
                final_ans = parsed.get("reason") or ""
                break
            tail = res["raw"].rsplit("</think>", 1)[-1] if "</think>" in res["raw"] else ""
            if tail.strip() and "<tool_call" not in tail:
                final_ans = tail.strip()
            break

        route_ok = (len(used_tools) > 0) == is_web
        passed, fails = _judge_harbor_case(r, final_ans, used_tools)
        out_cases.append(
            {
                "id": r["id"],
                "category": cat,
                "is_web": is_web,
                "used_tools": used_tools,
                "route_ok": route_ok,
                "passed": passed,
                "think_loop": think_loop,
                "repeat_source": final_ans.count("来源：") >= 2,
                "fails": fails,
                "answer_preview": final_ans[:180],
            }
        )

    def agg(sub: list[dict]) -> dict[str, Any]:
        n = len(sub)
        return {
            "count": n,
            "judge_pass": sum(x["passed"] for x in sub),
            "judge_pass_rate": round(sum(x["passed"] for x in sub) / max(1, n), 4),
            "route_ok": sum(x["route_ok"] for x in sub),
            "route_acc": round(sum(x["route_ok"] for x in sub) / max(1, n), 4),
            "think_loops": sum(x["think_loop"] for x in sub),
            "repeat_source": sum(x["repeat_source"] for x in sub),
        }

    return {
        "overall": agg(out_cases),
        "offline_web": agg([x for x in out_cases if x["is_web"]]),
        "direct_no_tool": agg([x for x in out_cases if not x["is_web"]]),
        "cases": out_cases,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--ood-jsonl", required=True)
    ap.add_argument("--harbor-jsonl", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--label", default="v3")
    ap.add_argument("--skip-harbor", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    client = LightningHTTPClient(args.base_url)
    tools = DshLiveToolExecutor(max_workers=4)

    print(f"[Eval:{args.label}] 1/3 Running latency & throughput benchmark on {args.base_url} (model={client.model})...")
    lat = run_latency_bench(client)
    print("  LATENCY:", json.dumps(lat, ensure_ascii=False))

    print(f"[Eval:{args.label}] 2/3 Running 20-case strict Chinese Voice OOD suite...")
    voice = eval_voice_ood_20(client, Path(args.ood_jsonl), tools)
    print("  VOICE_OOD_20:", json.dumps(voice["summary"], ensure_ascii=False))

    harbor = None
    if not args.skip_harbor:
        print(f"[Eval:{args.label}] 3/3 Running Harbor Chinese offline-web + direct suite...")
        harbor = eval_harbor_offline_and_direct(client, Path(args.harbor_jsonl))
        print(
            "  HARBOR:",
            json.dumps({k: v for k, v in harbor.items() if k != "cases"}, ensure_ascii=False),
        )

    tools.close()
    report = {
        "label": args.label,
        "base_url": args.base_url,
        "model_id": client.model,
        "elapsed_s": round(time.time() - t0, 1),
        "latency_bench": lat,
        "voice_ood_20": voice,
        "harbor_eval": harbor,
    }
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Eval:{args.label}] Saved full benchmark to {args.out_json} in {report['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
