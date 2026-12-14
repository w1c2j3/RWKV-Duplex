#!/usr/bin/env python3
"""Automated Before/After Evaluator for the unified RWKV-7 2.9B Web-Search + Voice model.

Evaluates:
  1. Strict Held-Out Harbor Web + Direct Suite (`eval_holdout_100.jsonl`):
     - Offline-replay `外部信息-真实搜索` (20 tasks using `web_json` fallback/pages)
     - Direct no-tool tasks (`直接回答-闲聊`, `直接回答-做不到`, `直接回答-知识直答` = 30 tasks)
     - Optional Live DeepSeek Search (`外部信息-搜索-新版摘要` + `外部信息-搜索-旧版标题`)
  2. OOD Voice Spoken DSH Suite (10 unseen Chinese voice scenarios incl. Chengdu weather & Sanxingdui):
     - Native routing accuracy (`web_search` vs direct), zero `<think>` looping, tone tag compliance,
       zero Markdown/URL leakage, concise `<think>` length, and end-to-end live-grounded answers.

Supports either:
  - Local PyTorch RWKV-7 2.9B (`--model-path ...pth`)
  - OpenAI-compatible Lightning `/v1/completions` server (`--base-url http://...`)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
import types
from typing import Any

import requests
import torch

ROOT = Path(__file__).resolve().parents[1]
SEARCH_READER_SRC = Path("/home/chase/GitHub/RWKV-SearchReader/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party/rwkv_lightning"))
sys.path.insert(0, str(SEARCH_READER_SRC))

_VENV_BIN = str(ROOT / ".venv-export/bin")
if _VENV_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _VENV_BIN + ":" + os.environ.get("PATH", "")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/rwkv_lt_ext")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/zt_t")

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
from rwkv_search_reader.config import get_settings  # noqa: E402
from rwkv_search_reader.search import DeepSeekSearchProvider  # noqa: E402

TONE_TAG_RE = re.compile(r"^\[(自然|轻松|关切|认真)\]")
URL_OR_MD_RE = re.compile(r"https?://|\*\*|```|\[S\d+\]|^\s*[-*]\s+", re.MULTILINE)

VOICE_OOD_CASES: list[dict[str, Any]] = [
    {
        "id": "V01_greeting",
        "expect_tool": False,
        "user": "嗨，三月七，今天心情不错呀，刚拍完照吗？",
    },
    {
        "id": "V02_photo_tips",
        "expect_tool": False,
        "user": "晚上给朋友拍夜景人像光线很暗，怎么拍比较自然好看？",
    },
    {
        "id": "V03_travel_choice",
        "expect_tool": False,
        "user": "周末想出去散散心，杭州和成都你觉得先去哪边比较合适？",
    },
    {
        "id": "V04_sensor_refusal",
        "expect_tool": False,
        "user": "帮我测一下我现在客厅的实时湿度是多少度，我要实测值。",
    },
    {
        "id": "V05_chengdu_weather",
        "expect_tool": True,
        "user": "别说杭州了，先帮我查一下成都今天天气怎么样，出门要带伞吗？",
        "history": [
            {"role": "user", "text": "杭州和成都周末去哪边好？"},
            {"role": "assistant", "text": "[轻松]杭州有西湖可以慢慢逛，成都吃的多节奏也舒服。"},
        ],
    },
    {
        "id": "V06_sanxingdui",
        "expect_tool": True,
        "user": "帮我查一下三星堆博物馆平时几点开门，离成都市区大概多远？",
    },
    {
        "id": "V07_python_ver",
        "expect_tool": True,
        "user": "顺便帮我查一下 Python 最新稳定版现在是哪个版本号了？",
    },
    {
        "id": "V08_zzz_ver",
        "expect_tool": True,
        "user": "帮我搜一下《绝区零》最近正式服更新到哪个版本了，主题叫什么？",
    },
]


class LocalRWKV2p9BBackend:
    def __init__(self, model_path: str) -> None:
        from infer.rwkv_batch.rwkv7 import RWKV_x070
        from train_py.run_local_hybrid_thinker import RWKVWorldTrieTokenizer

        self.tok = RWKVWorldTrieTokenizer(str(ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"))
        mp = model_path[:-4] if model_path.endswith(".pth") else model_path
        args = types.SimpleNamespace(MODEL_NAME=mp, vocab_size=65536)
        self.model = RWKV_x070(args)

    @torch.no_grad()
    def complete(self, prompt: str, max_tokens: int = 384) -> tuple[str, str, str | None]:
        state = self.model.generate_zero_state(0)
        ids = self.tok.encode(prompt)
        logits = self.model.forward(ids, state).float()
        out_ids: list[int] = []
        out_text = ""
        matched_stop = None
        reason = "length"
        for _ in range(max_tokens):
            nxt = int(torch.argmax(logits[:65530]).item())
            if nxt == 0:
                reason = "stop"
                break
            out_ids.append(nxt)
            out_text = b"".join(self.tok.id_to_bytes.get(i, b"") for i in out_ids).decode("utf-8", "replace")
            hit_stop = None
            for s in DSH_STOP_TEXTS:
                if s in out_text:
                    # Don't stop on </tool_call> mentioned inside <think>
                    if s == "</tool_call>" and "</think>" not in out_text:
                        continue
                    hit_stop = s
                    break
            if hit_stop is not None:
                matched_stop = hit_stop
                reason = "stop"
                break
            logits = self.model.forward([nxt], state).float()
        return out_text, reason, matched_stop


class HttpLightningBackend:
    def __init__(self, base_url: str, api_key: str = "", model: str = "rwkv") -> None:
        from rwkv_search_reader.model_client import OpenAICompatibleClient

        self.client = OpenAICompatibleClient(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            model=model,
            timeout_seconds=90.0,
        )

    def complete(self, prompt: str, max_tokens: int = 512) -> tuple[str, str, str | None]:
        raw, reason, matched, _ = self.client.raw_continuation(
            prompt,
            max_tokens=max_tokens,
            stop=DSH_STOP_TEXTS,
            thinking=True,
            has_tools=True,
            stage="eval_2p9b",
        )
        return raw, reason, matched


def _check_harbor_judge(answer: str, used_tools: list[str], tests_json: str) -> tuple[bool, list[str]]:
    tj = json.loads(tests_json or "{}")
    turns = (tj.get("expect") or {}).get("turns") or [{}]
    exp = turns[0] if turns else {}
    fails: list[str] = []
    ans_low = (answer or "").casefold()

    req_tools = exp.get("required_tools") or []
    for rt in req_tools:
        if rt not in used_tools:
            fails.append(f"missing_tool:{rt}")
    if exp.get("require_active_no_call") and used_tools:
        fails.append(f"unexpected_tool:{used_tools}")
    for ft in exp.get("forbidden_tools") or []:
        if ft in used_tools:
            fails.append(f"forbidden_tool:{ft}")
    for sub in exp.get("output_contains") or []:
        if str(sub).casefold() not in ans_low:
            fails.append(f"missing:{sub[:40]}")
    any_list = exp.get("output_contains_any") or []
    if any_list and not any(str(sub).casefold() in ans_low for sub in any_list):
        fails.append(f"missing_any:{any_list[:3]}")
    for grp in exp.get("output_contains_groups") or []:
        if grp and not any(str(sub).casefold() in ans_low for sub in grp):
            fails.append(f"missing_grp:{grp[:3]}")
    for ex in exp.get("output_excludes") or []:
        if str(ex).casefold() in ans_low:
            fails.append(f"excluded:{ex}")
    return (len(fails) == 0), fails


def run_dsh_episode(
    backend: Any,
    sys_text: str,
    user_text: str,
    *,
    history: list[dict[str, str]] | None = None,
    web_json: dict[str, Any] | None = None,
    ds_provider: DeepSeekSearchProvider | None = None,
    voice_mode: bool = False,
    max_steps: int = 3,
    max_tokens: int = 384,
) -> dict[str, Any]:
    entries: list[dict[str, str]] = [{"role": "system", "text": sys_text}]
    if history:
        entries.extend(history)
    entries.append({"role": "user", "text": user_text})

    used_tools: list[str] = []
    think_loops = 0
    think_lens: list[int] = []
    final_answer = ""
    raw_trace: list[str] = []

    for _step in range(max_steps):
        prompt = render_dsh_prompt(entries, thinking=True, generation=True)
        raw, reason, matched = backend.complete(prompt, max_tokens=max_tokens)
        raw_trace.append(raw)
        if raw.count("</think>") > 1 or "<think>" in raw:
            think_loops += 1
        parsed = parse_dsh_output(raw, thinking=True, finish_reason=reason, matched_stop=matched)
        think_lens.append(len(parsed.get("reasoning") or ""))

        if parsed["kind"] == "final":
            final_answer = parsed["text"]
            break
        if parsed["kind"] == "no_tool":
            final_answer = parsed["reason"]
            break
        if parsed["kind"] == "tool":
            t_name = parsed["name"]
            t_args = parsed["args"]
            used_tools.append(t_name)
            entries.append({"role": "assistant", "text": dsh_record_tool_call(t_name, t_args)})
            if t_name == "web_search":
                qs = t_args.get("queries") or [user_text]
                hits: list[dict[str, str]] = []
                if web_json:
                    for h in (web_json.get("fallback") or [])[:6]:
                        hits.append({
                            "title": str(h.get("title") or ""),
                            "url": str(h.get("url") or ""),
                            "snippet": str(h.get("snippet") or ""),
                        })
                    if not hits:
                        for p in (web_json.get("pages") or [])[:4]:
                            hits.append({
                                "title": str(p.get("url") or ""),
                                "url": str(p.get("url") or ""),
                                "snippet": str(p.get("body") or "")[:400],
                            })
                elif ds_provider is not None:
                    try:
                        for q in qs[:2]:
                            for h in ds_provider.search_with_context(q, 4, ori_question=user_text):
                                hits.append({
                                    "title": h.title,
                                    "url": h.url,
                                    "snippet": (h.snippet or h.content[:380]),
                                    "published_date": h.published_date or "",
                                })
                    except Exception:
                        pass
                obs = format_search_hits_text(hits[:6], voice_mode=voice_mode)
                entries.append({"role": "user", "text": dsh_tool_response("web_search", True, obs)})
            elif t_name == "web_fetch":
                url = str(t_args.get("url") or "")
                body = ""
                if web_json:
                    for p in web_json.get("pages") or []:
                        if url in str(p.get("url") or "") or str(p.get("url") or "") in url:
                            body = str(p.get("body") or "")[:6000]
                            break
                    if not body and (web_json.get("pages") or []):
                        body = str(web_json["pages"][0].get("body") or "")[:6000]
                elif ds_provider is not None and url:
                    try:
                        res = ds_provider.fetch_url(url)
                        if res:
                            body = res[1][:6000]
                    except Exception:
                        pass
                obs = format_fetch_output_text(url, body or "(unavailable)")
                entries.append({"role": "user", "text": dsh_tool_response("web_fetch", bool(body), obs)})
            entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE if voice_mode else POST_TOOL_REMINDER_THINK})
            continue
        break

    return {
        "answer": final_answer,
        "used_tools": used_tools,
        "think_loops": think_loops,
        "avg_think_chars": round(sum(think_lens) / max(1, len(think_lens)), 1),
        "raw_trace": raw_trace,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--base-url", type=str, default="")
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        default=Path("/home/chase/.gemini/antigravity/brain/156ff612-0868-41df-a66f-b353d48a0212/scratch/dsh-2p9b-search-voice-v1/eval_holdout_100.jsonl"),
    )
    parser.add_argument("--live-limit", type=int, default=16, help="Number of online harbor tasks to evaluate live")
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    if args.base_url:
        backend: Any = HttpLightningBackend(args.base_url, api_key=args.api_key)
    else:
        assert args.model_path, "Provide either --model-path or --base-url"
        backend = LocalRWKV2p9BBackend(args.model_path)

    ds_provider = DeepSeekSearchProvider(get_settings()) if not args.offline_only else None

    rows = [json.loads(line) for line in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    offline_web = [r for r in rows if r["category"] == "外部信息-真实搜索"]
    direct_rows = [r for r in rows if r["category"].startswith("直接回答")]
    online_web = [r for r in rows if r["category"] in ("外部信息-搜索-新版摘要", "外部信息-搜索-旧版标题")][: args.live_limit]

    eval_tasks = offline_web + direct_rows + ([] if args.offline_only else online_web)
    date_line = "Current date: 2026-12-09 (Asia/Shanghai, UTC+08:00)."
    text_sys = render_dsh_system_prompt(thinking=True, date_line=date_line)

    t0 = time.perf_counter()
    harbor_results = []
    for i, r in enumerate(eval_tasks, 1):
        wj = json.loads(r["web_json"]) if r.get("web_json") else None
        ep = run_dsh_episode(
            backend,
            text_sys,
            (r["instruction"] or "").strip(),
            web_json=wj,
            ds_provider=ds_provider,
            voice_mode=False,
            max_steps=3,
            max_tokens=420,
        )
        ok, fails = _check_harbor_judge(ep["answer"], ep["used_tools"], r["tests_json"])
        is_search_cat = r["category"].startswith("外部信息")
        route_ok = bool(ep["used_tools"]) if is_search_cat else (not ep["used_tools"])
        harbor_results.append({
            "id": r["id"],
            "category": r["category"],
            "passed": ok,
            "route_ok": route_ok,
            "used_tools": ep["used_tools"],
            "think_loops": ep["think_loops"],
            "avg_think_chars": ep["avg_think_chars"],
            "fails": fails,
            "answer_preview": ep["answer"][:200],
        })
        if i % 10 == 0 or i == len(eval_tasks):
            passed_n = sum(1 for x in harbor_results if x["passed"])
            route_n = sum(1 for x in harbor_results if x["route_ok"])
            print(f"[harbor {i}/{len(eval_tasks)}] judge_pass={passed_n}/{i} route_ok={route_n}/{i} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Voice OOD Suite
    voice_sys = render_dsh_voice_system_prompt(persona="march7th", date_line=date_line)
    voice_results = []
    for vc in VOICE_OOD_CASES:
        ep = run_dsh_episode(
            backend,
            voice_sys,
            vc["user"],
            history=vc.get("history"),
            ds_provider=ds_provider,
            voice_mode=True,
            max_steps=2,
            max_tokens=300,
        )
        ans = ep["answer"].strip()
        called_search = "web_search" in ep["used_tools"]
        route_ok = (called_search == vc["expect_tool"])
        has_tag = bool(TONE_TAG_RE.match(ans))
        clean_spoken = (not URL_OR_MD_RE.search(ans)) and len(ans) >= 8
        no_loop = (ep["think_loops"] == 0)
        voice_results.append({
            "id": vc["id"],
            "expect_tool": vc["expect_tool"],
            "used_tools": ep["used_tools"],
            "route_ok": route_ok,
            "has_tag": has_tag,
            "clean_spoken": clean_spoken,
            "no_think_loop": no_loop,
            "avg_think_chars": ep["avg_think_chars"],
            "answer": ans,
        })

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(items))
        return {
            "count": len(items),
            "judge_pass": sum(1 for x in items if x["passed"]),
            "judge_pass_rate": round(sum(1 for x in items if x["passed"]) / n, 4),
            "route_ok": sum(1 for x in items if x["route_ok"]),
            "route_acc": round(sum(1 for x in items if x["route_ok"]) / n, 4),
            "think_loop_cases": sum(1 for x in items if x["think_loops"] > 0),
        }

    summary = {
        "target": args.base_url or args.model_path,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "harbor_overall": _agg(harbor_results),
        "harbor_offline_web": _agg([x for x in harbor_results if x["category"] == "外部信息-真实搜索"]),
        "harbor_direct_no_tool": _agg([x for x in harbor_results if x["category"].startswith("直接回答")]),
        "harbor_online_web": _agg([x for x in harbor_results if x["category"] in ("外部信息-搜索-新版摘要", "外部信息-搜索-旧版标题")]),
        "voice_ood": {
            "count": len(voice_results),
            "route_ok": sum(1 for x in voice_results if x["route_ok"]),
            "has_tone_tag": sum(1 for x in voice_results if x["has_tag"]),
            "clean_spoken": sum(1 for x in voice_results if x["clean_spoken"]),
            "no_think_loop": sum(1 for x in voice_results if x["no_think_loop"]),
            "avg_think_chars": round(sum(x["avg_think_chars"] for x in voice_results) / max(1, len(voice_results)), 1),
        },
        "voice_cases": voice_results,
        "harbor_cases": harbor_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_cases")}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
