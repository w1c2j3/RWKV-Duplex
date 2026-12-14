#!/usr/bin/env python3
"""Step 2: Generate high-craft, live-grounded Chinese voice search buckets (Buckets 1, 2, 3, 4).

Buckets produced (with full resumable JSONL caches + structured meta for Critic/Rebalance):
  - Bucket 1: 1-hop live Chinese voice search (~2,200 rows = 1,100 tasks x call+ans)
  - Bucket 2: 2-hop web_search -> web_fetch -> spoken answer (~900 rows = 300 tasks x 3 steps)
  - Bucket 3: Real Open-Meteo weather & dressing advice (~600 rows = 300 tasks x call+ans)
  - Bucket 4: Not-found/unannounced + tool-timeout/empty retry (~600 rows)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DeepSeekV4ProClient,
    LeakageGuard,
    LiveToolCache,
    OUT_DIR,
    POST_TOOL_REMINDER_VOICE,
    SAMPLE_DATES,
    dsh_record_tool_call,
    dsh_tool_response,
    format_fetch_output_text,
    format_meteo_tool_body,
    format_search_hits_text,
    make_dsh_segment_row,
    norm_text_for_dedup,
    render_dsh_voice_system_prompt,
    validate_voice_answer,
    validate_voice_query,
    validate_voice_think,
    verify_row_format_and_tools,
)
from golden_seeds import (
    GOLDEN_1HOP_EXAMPLES,
    GOLDEN_2HOP_FETCH_EXAMPLES,
    GOLDEN_NOTFOUND_EXAMPLES,
    GOLDEN_WEATHER_EXAMPLES,
    MARCH7TH_STYLE_SPEC,
    OPENING_DIVERSITY_DIRECTIVES,
    VOICE_SEARCH_DOMAINS,
    WEATHER_CITIES,
)

WORKERS_LLM = 24
WORKERS_TOOLS = 20


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def append_jsonl(path: Path, row: dict[str, Any], lock: threading.Lock) -> None:
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


# ---------------------------------------------------------------------------
# Phase 2A: Ideate diverse, natural spoken Chinese questions per domain
# ---------------------------------------------------------------------------
def ideate_domain_questions(
    client: DeepSeekV4ProClient,
    guard: LeakageGuard,
    cache_path: Path,
) -> list[dict[str, Any]]:
    if cache_path.exists():
        items = load_jsonl(cache_path)
        if len(items) >= 1150:
            print(f"[B1-Ideate] Loaded cached {len(items)} questions from {cache_path.name}")
            return items

    print("[B1-Ideate] Generating diverse spoken Chinese questions across 12 domains via deepseek-v4-pro...")
    seen: set[str] = set()
    all_items: list[dict[str, Any]] = []
    lock = threading.Lock()

    def gen_chunk(domain: str, desc: str, chunk_idx: int, count: int) -> list[dict[str, Any]]:
        prompt = (
            f"请为中文语音助手生成 {count} 条完全不重复、真实自然、用户平时张口会问的「{domain}」联网检索口语提问。\n"
            f"领域范围：{desc}\n"
            f"这是第 {chunk_idx + 1} 批，请覆盖不同细分对象/城市/品牌/事件，避免与常见套题重复。\n"
            "严格要求：\n"
            "1. 每条必须是自然中文口语提问（12–42字），像对着手机语音助手说话，不要写书面考试指令。\n"
            "2. 每条同时给出 1–2 个精炼的搜索引擎关键词 query（4–22字，用空格分词，绝对禁止照抄口语问句、禁止带‘帮我/请问/来着/吗/？’）。\n"
            "3. 必须是可以客观联网查证的真实中国或全球公开事实，不要编造不存在的品牌。\n"
            "4. 严格避开：三星堆、北京故宫、敦煌莫高窟、绝区零、Python最新稳定版、12306退票手续费、成都/哈尔滨天气。\n"
            '仅输出 JSON 数组，每项格式：{"q": "自然口语提问", "queries": ["关键词1"]}'
        )
        data = client.chat_json(
            [{"role": "user", "content": prompt}],
            max_tokens=3200,
            temperature=0.85,
            thinking=False,
        )
        res = []
        if isinstance(data, list):
            for it in data:
                if not isinstance(it, dict):
                    continue
                q = str(it.get("q") or "").strip()
                qs = [str(x).strip() for x in (it.get("queries") or []) if str(x).strip()][:2]
                if not q or len(q) < 8 or len(q) > 65 or not qs:
                    continue
                ok_q = all(validate_voice_query(x)[0] for x in qs)
                if not ok_q:
                    continue
                leaked, _ = guard.is_leaked(q, voice_mode=True)
                if leaked:
                    continue
                res.append({"domain": domain, "q": q, "queries": qs})
        return res

    tasks = []
    for domain, target_n, desc in VOICE_SEARCH_DOMAINS:
        # Generate in chunks of ~35 with +20% headroom
        total_need = int(target_n * 1.25)
        n_chunks = max(2, (total_need + 34) // 35)
        per = (total_need + n_chunks - 1) // n_chunks
        for ci in range(n_chunks):
            tasks.append((domain, desc, ci, per))

    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(gen_chunk, *t) for t in tasks]
        for fut in as_completed(futs):
            try:
                batch = fut.result()
            except Exception as e:
                print(f"[B1-Ideate] chunk err: {e}")
                continue
            with lock:
                for it in batch:
                    nk = norm_text_for_dedup(it["q"])
                    if nk in seen:
                        continue
                    seen.add(nk)
                    it["id"] = f"b1_{len(all_items):04d}"
                    all_items.append(it)

    with cache_path.open("w", encoding="utf-8") as f:
        for it in all_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"[B1-Ideate] Saved {len(all_items)} unique clean spoken questions")
    return all_items


def build_bucket1_1hop(
    client: DeepSeekV4ProClient,
    tools: LiveToolCache,
    guard: LeakageGuard,
    target_tasks: int = 1100,
) -> Path:
    meta_fp = OUT_DIR / "meta_bucket1_1hop.jsonl"
    q_fp = OUT_DIR / "seeds_bucket1_questions.jsonl"
    questions = ideate_domain_questions(client, guard, q_fp)
    existing = {r["id"] for r in load_jsonl(meta_fp)}
    todo = [q for q in questions if q["id"] not in existing]
    print(f"[B1-1hop] existing={len(existing)}, todo={len(todo)}, target={target_tasks}")
    if len(existing) >= target_tasks:
        return meta_fp

    rng = random.Random(20261210)
    lock = threading.Lock()
    done_cnt = len(existing)

    def process_one(idx: int, item: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal done_cnt
        if done_cnt >= target_tasks + 60:
            return None
        q = item["q"]
        qs = item["queries"]
        # 1. Real live web search
        sr = tools.web_search(qs, top_k=5)
        hits = sr.get("hits") or []
        tool_body = format_search_hits_text(hits, voice_mode=True)
        if not hits or len(tool_body) < 180:
            return None

        directive = OPENING_DIVERSITY_DIRECTIVES[idx % len(OPENING_DIVERSITY_DIRECTIVES)]
        sys_msg = MARCH7TH_STYLE_SPEC + "\n\n" + GOLDEN_1HOP_EXAMPLES
        user_msg = (
            f"{directive}\n\n"
            f"领域：{item['domain']}\n"
            f"用户语音提问：{q}\n"
            f"已执行的搜索词：{json.dumps(qs, ensure_ascii=False)}\n"
            f"真实搜索结果：\n{tool_body[:2600]}\n\n"
            "请判断搜索结果是否包含能直接回答用户问题的可靠事实。\n"
            "如果证据充分，严格输出 JSON：\n"
            '{"usable": true, "queries": ["精炼搜索词"], "think_call": "18-42字具体短思考(说明为什么要查哪些关键词)", '
            '"think_ans": "18-48字具体短思考(写明从搜索结果核对到的具体数字/事实)", '
            '"answer": "[自然|轻松|关切|认真]45-110字自然三月七口播回答"}\n'
            '如果搜索结果完全答非所问、全是空泛广告或无法核实，输出：{"usable": false}'
        )

        feedback = ""
        for attempt in range(2):
            msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg + feedback}]
            try:
                obj = client.chat_json(
                    msgs,
                    max_tokens=900,
                    temperature=0.65 if attempt == 0 else 0.5,
                    thinking=True,
                    reasoning_effort="low",
                )
            except Exception:
                continue
            if not isinstance(obj, dict) or not obj.get("usable"):
                return None
            out_qs = [str(x).strip() for x in (obj.get("queries") or qs) if str(x).strip()][:2]
            tc = str(obj.get("think_call") or "").strip()
            ta = str(obj.get("think_ans") or "").strip()
            ans = str(obj.get("answer") or "").strip()

            errs = []
            for x in out_qs:
                ok, r = validate_voice_query(x)
                if not ok:
                    errs.append(f"query:{r}")
            ok1, r1 = validate_voice_think(tc)
            if not ok1:
                errs.append(f"think_call:{r1}")
            ok2, r2 = validate_voice_think(ta)
            if not ok2:
                errs.append(f"think_ans:{r2}")
            ok3, r3 = validate_voice_answer(ans, after_tool=True, allow_roleplay=False)
            if not ok3:
                errs.append(f"answer:{r3}")
            leaked, lr = guard.is_leaked(q + "\n" + ans, voice_mode=True)
            if leaked:
                return None

            if not errs:
                rec = {
                    "id": item["id"],
                    "bucket": "b1_voice_1hop",
                    "domain": item["domain"],
                    "date_line": SAMPLE_DATES[idx % len(SAMPLE_DATES)],
                    "user": q,
                    "queries": out_qs,
                    "tool_body": tool_body,
                    "think_call": tc,
                    "think_ans": ta,
                    "answer": ans,
                }
                append_jsonl(meta_fp, rec, lock)
                with lock:
                    done_cnt += 1
                    if done_cnt % 100 == 0:
                        print(f"[B1-1hop] progress: {done_cnt}/{target_tasks} (LLM calls={client.calls})")
                return rec
            feedback = f"\n\n上次输出未通过质检（错误：{', '.join(errs)}），请严格按规则修正重新输出 JSON。"
        return None

    rng.shuffle(todo)
    with ThreadPoolExecutor(max_workers=WORKERS_LLM) as ex:
        futs = [ex.submit(process_one, i, it) for i, it in enumerate(todo)]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception:
                pass
            if done_cnt >= target_tasks + 60:
                break

    total = len(load_jsonl(meta_fp))
    print(f"[B1-1hop] DONE: {total} grounded 1-hop tasks (= {total * 2} training rows)")
    return meta_fp


# ---------------------------------------------------------------------------
# Phase 2B: Bucket 2 — 2-hop web_search -> web_fetch -> spoken answer (300 tasks = 900 rows)
# ---------------------------------------------------------------------------
FETCH_DOMAINS = [
    ("景点门票与优惠细则", 80, "知名博物馆、动物园、国家公园、主题乐园的淡旺季票价、老人/学生/儿童免票优惠、预约放票细则（避开三星堆/故宫/莫高窟）"),
    ("交通出行与票务规则", 75, "高铁儿童票/改签/行李尺寸、地铁一日票/机场线首末班、轮渡/高速免费通行政策细则（避开12306退票手续费）"),
    ("手机电脑汽车官方规格", 80, "主流手机/相机/平板/新能源车官网规格页里的具体屏幕尺寸、电池容量、充电功率、防水等级、接口类型"),
    ("政务民生与考试官网规则", 80, "医保异地备案步骤、公积金提取条件、护照换发材料、驾照期满换证体检、考研/四六级/软考官网报名与成绩细则"),
    ("开源软件与工具官方发布说明", 75, "Rust/Go/Node.js/PostgreSQL/Redis/Nginx/VS Code/PyTorch/Vue/Docker 等官网或 GitHub Release 具体新特性与最低系统要求（避开Python最新稳定版）"),
]


def build_bucket2_2hop_fetch(
    client: DeepSeekV4ProClient,
    tools: LiveToolCache,
    guard: LeakageGuard,
    target_tasks: int = 300,
) -> Path:
    meta_fp = OUT_DIR / "meta_bucket2_2hop_fetch.jsonl"
    seed_fp = OUT_DIR / "seeds_bucket2_fetch_questions.jsonl"

    if seed_fp.exists() and len(load_jsonl(seed_fp)) >= 950:
        seeds = load_jsonl(seed_fp)
    else:
        print("[B2-Fetch] Generating detailed Chinese questions needing webpage fetch...")
        seeds = []
        seen: set[str] = set()

        def gen_dom(dom: str, count: int, desc: str, part: int) -> list[dict[str, Any]]:
            prompt = (
                f"请生成 {count} 条适合「先搜索再打开官网/权威网页正文核对细节」的中文口语语音提问（补充批次 #{part + 5}，请换全新冷门或细分城市/品牌/工具/政策，绝对不要重复常见题目）。\n"
                f"主题：{dom}（{desc}）\n"
                "要求：\n"
                "1. 问题包含 2 个需要从正文细则确认的具体点（例如“淡旺季票价+学生优惠”或“充电功率+电池容量”或“提取条件+所需材料”）。\n"
                "2. 自然口语表达（15–45字），同时给出 1–2 个精炼搜索关键词 queries（严禁照抄口语问句）。\n"
                "3. 严格避开：三星堆、故宫、莫高窟、绝区零、Python最新稳定版、12306退票手续费。\n"
                '仅输出 JSON 数组：[{"q": "...", "queries": ["关键词"]}]'
            )
            data = client.chat_json(
                [{"role": "user", "content": prompt}],
                max_tokens=3600,
                temperature=0.92,
                thinking=False,
            )
            out = []
            if isinstance(data, list):
                for it in data:
                    if not isinstance(it, dict):
                        continue
                    q = str(it.get("q") or "").strip()
                    qs = [str(x).strip() for x in (it.get("queries") or []) if str(x).strip()][:2]
                    if not q or not qs or not all(validate_voice_query(x)[0] for x in qs):
                        continue
                    if guard.is_leaked(q, voice_mode=True)[0]:
                        continue
                    out.append({"domain": dom, "q": q, "queries": qs})
            return out

        existing_seeds = load_jsonl(seed_fp)
        seeds = list(existing_seeds)
        seen = {norm_text_for_dedup(s["q"]) for s in seeds}
        dom_tasks = []
        for dom, cnt, desc in FETCH_DOMAINS:
            for pi in range(3):
                dom_tasks.append((dom, 28, desc, pi))
        with ThreadPoolExecutor(max_workers=15) as ex:
            futs = [ex.submit(gen_dom, *d) for d in dom_tasks]
            for fut in as_completed(futs):
                try:
                    for it in fut.result():
                        nk = norm_text_for_dedup(it["q"])
                        if nk not in seen:
                            seen.add(nk)
                            it["id"] = f"b2_{len(seeds):04d}"
                            seeds.append(it)
                except Exception as e:
                    print(f"[B2-Fetch] seed err: {e}")
        with seed_fp.open("w", encoding="utf-8") as f:
            for s in seeds:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"[B2-Fetch] Saved {len(seeds)} fetch-worthy questions")

    existing = {r["id"] for r in load_jsonl(meta_fp)}
    todo = [s for s in seeds if s["id"] not in existing]
    print(f"[B2-Fetch] existing={len(existing)}, todo={len(todo)}, target={target_tasks}")
    if len(existing) >= target_tasks:
        return meta_fp

    lock = threading.Lock()
    done_cnt = len(existing)

    def pick_best_url(hits: list[dict[str, str]]) -> str:
        # Prefer official / wiki / gov / org / docs / non-video URLs
        bad_hosts = ("bilibili.com", "douyin.com", "youtube.com", "xiaohongshu.com", "tiktok.com", "weibo.com")
        for h in hits:
            u = h.get("url", "")
            if u.startswith("http") and not any(bh in u for bh in bad_hosts):
                return u
        return hits[0].get("url", "") if hits else ""

    def process_fetch(idx: int, item: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal done_cnt
        if done_cnt >= target_tasks + 25:
            return None
        q = item["q"]
        qs = item["queries"]
        sr = tools.web_search(qs, top_k=5)
        hits = sr.get("hits") or []
        if not hits:
            return None
        search_body = format_search_hits_text(hits, voice_mode=True)
        # Try top 2 candidate URLs for real web_fetch
        fetched = None
        chosen_url = ""
        tried = []
        for h in hits[:3]:
            u = h.get("url", "")
            if not u.startswith("http") or u in tried:
                continue
            if any(bh in u for bh in ("bilibili.com", "douyin.com", "youtube.com", "xiaohongshu.com")):
                continue
            tried.append(u)
            fr = tools.web_fetch(u, max_chars=3600)
            content = fr.get("content") or ""
            if fr.get("ok") and len(content) >= 280 and not any(
                blk in content[:400] for blk in ("403 Forbidden", "Access Denied", "Captcha", "安全验证", "请开启JavaScript")
            ):
                fetched = fr
                chosen_url = u
                break
        if not fetched:
            return None

        fetch_body = format_fetch_output_text(chosen_url, fetched["content"], status_code=200)
        directive = OPENING_DIVERSITY_DIRECTIVES[idx % len(OPENING_DIVERSITY_DIRECTIVES)]
        sys_msg = MARCH7TH_STYLE_SPEC + "\n\n" + GOLDEN_2HOP_FETCH_EXAMPLES
        user_msg = (
            f"{directive}\n\n"
            f"用户语音提问：{q}\n"
            f"步骤 1 搜索词：{json.dumps(qs, ensure_ascii=False)}\n"
            f"步骤 1 搜索摘要：\n{search_body[:1400]}\n\n"
            f"步骤 2 抓取网页：{chosen_url}\n"
            f"步骤 2 网页正文节选：\n{fetched['content'][:2600]}\n\n"
            "请判断抓取到的网页正文是否包含能准确回答用户细节问题的可靠信息。\n"
            "如果包含，严格输出 JSON：\n"
            '{"usable": true, "queries": ["精炼搜索词"], '
            '"think_search": "18-40字具体短思考(决定发web_search查什么)", '
            '"think_fetch": "18-45字具体短思考(说明摘要缺少哪项细节，需要web_fetch打开该网页核实)", '
            '"think_ans": "20-52字具体短思考(列出从网页正文核实到的关键数字/条件)", '
            '"answer": "[自然|轻松|关切|认真]55-120字自然流畅的三月七口播答复，绝对禁止念网页导航栏、Markdown或URL"}\n'
            '如果正文里找不到答案或全是乱码广告，输出：{"usable": false}'
        )
        feedback = ""
        for attempt in range(2):
            try:
                obj = client.chat_json(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg + feedback}],
                    max_tokens=1000,
                    temperature=0.6 if attempt == 0 else 0.45,
                    thinking=True,
                    reasoning_effort="low",
                )
            except Exception:
                continue
            if not isinstance(obj, dict) or not obj.get("usable"):
                return None
            out_qs = [str(x).strip() for x in (obj.get("queries") or qs) if str(x).strip()][:2]
            t1 = str(obj.get("think_search") or "").strip()
            t2 = str(obj.get("think_fetch") or "").strip()
            t3 = str(obj.get("think_ans") or "").strip()
            ans = str(obj.get("answer") or "").strip()

            errs = []
            for x in out_qs:
                ok, r = validate_voice_query(x)
                if not ok:
                    errs.append(f"query:{r}")
            for nm, tv in (("t1", t1), ("t2", t2), ("t3", t3)):
                ok, r = validate_voice_think(tv)
                if not ok:
                    errs.append(f"{nm}:{r}")
            ok_a, r_a = validate_voice_answer(ans, after_tool=True, allow_roleplay=False, min_chars=35, max_chars=135)
            if not ok_a:
                errs.append(f"ans:{r_a}")
            if guard.is_leaked(q + "\n" + ans, voice_mode=True)[0]:
                return None
            if not errs:
                rec = {
                    "id": item["id"],
                    "bucket": "b2_voice_2hop_fetch",
                    "domain": item["domain"],
                    "date_line": SAMPLE_DATES[idx % len(SAMPLE_DATES)],
                    "user": q,
                    "queries": out_qs,
                    "search_body": search_body,
                    "fetch_url": chosen_url,
                    "fetch_body": fetch_body,
                    "think_search": t1,
                    "think_fetch": t2,
                    "think_ans": t3,
                    "answer": ans,
                }
                append_jsonl(meta_fp, rec, lock)
                with lock:
                    done_cnt += 1
                    if done_cnt % 50 == 0:
                        print(f"[B2-Fetch] progress: {done_cnt}/{target_tasks}")
                return rec
            feedback = f"\n\n上次输出未通过质检（{', '.join(errs)}），请修正并重新输出 JSON。"
        return None

    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(process_fetch, i, it) for i, it in enumerate(todo)]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception:
                pass
            if done_cnt >= target_tasks + 25:
                break

    total = len(load_jsonl(meta_fp))
    print(f"[B2-Fetch] DONE: {total} 2-hop fetch tasks (= {total * 3} training rows)")
    return meta_fp


# ---------------------------------------------------------------------------
# Phase 2C: Bucket 3 — Real Open-Meteo Live Weather & Dressing Advice (300 tasks = 600 rows)
# ---------------------------------------------------------------------------
WEATHER_SCENARIOS = [
    "早起上班通勤，担心降温或下雨要不要带伞",
    "周末带老人或孩子去公园/景区玩，关心温差和风力",
    "计划傍晚去江边/海边散步或拍外景人像，问光线和穿衣",
    "这两天飞过去出差，问行李箱该塞厚外套还是薄衫",
    "准备晨跑或骑行，问空气湿度、风速和是否降雨",
    "问后天有没有雨、紫外线强不强、要不要防晒",
    "临时起意周末短途逛吃，问现在实况温度和体感冷不冷",
    "帮刚落地当地的朋友问晚上出门穿什么鞋和外套合适",
]


def build_bucket3_weather(
    client: DeepSeekV4ProClient,
    tools: LiveToolCache,
    guard: LeakageGuard,
    target_tasks: int = 300,
) -> Path:
    meta_fp = OUT_DIR / "meta_bucket3_weather.jsonl"
    existing = {r["id"] for r in load_jsonl(meta_fp)}
    if len(existing) >= target_tasks:
        print(f"[B3-Weather] Already have {len(existing)} tasks")
        return meta_fp

    # 1. Fetch real Open-Meteo for all 72 non-holdout cities in parallel
    print(f"[B3-Weather] Fetching live Open-Meteo forecasts for {len(WEATHER_CITIES)} cities...")
    city_weather: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(tools.open_meteo, c, lat, lon): c for c, lat, lon in WEATHER_CITIES}
        for fut in as_completed(futs):
            c = futs[fut]
            try:
                data = fut.result()
                if data and data.get("current") and data.get("daily"):
                    city_weather[c] = format_meteo_tool_body(c, data)
            except Exception:
                pass
    print(f"[B3-Weather] Live Open-Meteo ready for {len(city_weather)}/{len(WEATHER_CITIES)} cities")

    # Build 330 unique (city, scenario) combinations
    cities = sorted(city_weather.keys())
    rng = random.Random(20261210)
    plan = []
    idx_seq = 0
    for round_i in range(5):
        shuffled = cities[:]
        rng.shuffle(shuffled)
        for c in shuffled:
            if len(plan) >= target_tasks + 35:
                break
            rid = f"b3_{idx_seq:04d}"
            idx_seq += 1
            if rid in existing:
                continue
            scen = WEATHER_SCENARIOS[(idx_seq + round_i) % len(WEATHER_SCENARIOS)]
            plan.append((rid, c, scen, idx_seq))

    lock = threading.Lock()
    done_cnt = len(existing)

    def gen_one_weather(rid: str, city: str, scen: str, seq: int) -> dict[str, Any] | None:
        nonlocal done_cnt
        if done_cnt >= target_tasks + 15:
            return None
        wbody = city_weather[city]
        directive = OPENING_DIVERSITY_DIRECTIVES[seq % len(OPENING_DIVERSITY_DIRECTIVES)]
        sys_msg = MARCH7TH_STYLE_SPEC + "\n\n" + GOLDEN_WEATHER_EXAMPLES
        user_msg = (
            f"{directive}\n\n"
            f"目标城市：{city}\n"
            f"用户场景：{scen}\n"
            f"真实气象数据：\n{wbody}\n\n"
            "请生成一条**完全不套模板**的真实中文语音天气提问 + 搜索词 + 思考 + 三月七口播回复。\n"
            "严格要求：\n"
            "1. user 提问要高度口语化且紧扣上述场景，**严禁**使用“明天要去XX出差，帮我看看天气和穿衣建议呗”这类固定句式！\n"
            "2. answer 里的气温、天气状况、降水概率/风力必须 100% 忠于上面的真实气象数据（可自然四舍五入为整数度），温度用口语念法（如“零下二度”“十六到二十二度”）。\n"
            '仅输出 JSON：{"user": "自然口语提问", "queries": ["城市 关键词"], "think_call": "18-40字思考", '
            '"think_ans": "20-48字思考(写明核对到的真实气温和天气)", "answer": "[自然|轻松|关切|认真]45-110字口播回复"}'
        )
        feedback = ""
        for attempt in range(2):
            try:
                obj = client.chat_json(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg + feedback}],
                    max_tokens=850,
                    temperature=0.8 if attempt == 0 else 0.55,
                    thinking=True,
                    reasoning_effort="low",
                )
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            u = str(obj.get("user") or "").strip()
            qs = [str(x).strip() for x in (obj.get("queries") or [f"{city} 天气预报 气温"]) if str(x).strip()][:2]
            tc = str(obj.get("think_call") or "").strip()
            ta = str(obj.get("think_ans") or "").strip()
            ans = str(obj.get("answer") or "").strip()

            errs = []
            if len(u) < 8 or "出差，帮我看看天气和穿衣建议呗" in u:
                errs.append("template_user")
            for x in qs:
                ok, r = validate_voice_query(x)
                if not ok:
                    errs.append(f"q:{r}")
            ok1, r1 = validate_voice_think(tc)
            if not ok1:
                errs.append(f"tc:{r1}")
            ok2, r2 = validate_voice_think(ta)
            if not ok2:
                errs.append(f"ta:{r2}")
            ok3, r3 = validate_voice_answer(ans, after_tool=True, allow_roleplay=False)
            if not ok3:
                errs.append(f"ans:{r3}")
            if guard.is_leaked(u + "\n" + ans, voice_mode=True)[0]:
                return None

            if not errs:
                rec = {
                    "id": rid,
                    "bucket": "b3_voice_weather",
                    "city": city,
                    "date_line": SAMPLE_DATES[seq % len(SAMPLE_DATES)],
                    "user": u,
                    "queries": qs,
                    "tool_body": format_search_hits_text([], summary=wbody, voice_mode=True),
                    "think_call": tc,
                    "think_ans": ta,
                    "answer": ans,
                }
                append_jsonl(meta_fp, rec, lock)
                with lock:
                    done_cnt += 1
                    if done_cnt % 60 == 0:
                        print(f"[B3-Weather] progress: {done_cnt}/{target_tasks}")
                return rec
            feedback = f"\n\n上次输出未通过质检（{', '.join(errs)}），请修正并重新输出 JSON。"
        return None

    with ThreadPoolExecutor(max_workers=WORKERS_LLM) as ex:
        futs = [ex.submit(gen_one_weather, *p) for p in plan]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception:
                pass
            if done_cnt >= target_tasks + 15:
                break

    total = len(load_jsonl(meta_fp))
    print(f"[B3-Weather] DONE: {total} weather tasks (= {total * 2} training rows)")
    return meta_fp


# ---------------------------------------------------------------------------
# Phase 2D: Bucket 4 — Not-found / Unannounced + Timeout/Empty Retry (~600 rows)
# ---------------------------------------------------------------------------
NOTFOUND_CATS = [
    ("未官宣的新品与未来发售日", 55, "尚未公布上市日期/价格的下一代数码新品、未官宣续作游戏/电影定档日（避开苹果智能眼镜）"),
    ("社区小店与非公开实时经营信息", 55, "小区门口小餐馆今晚几点打烊、某偏僻理发店现在要不要排队、某农贸市场此刻青菜几块钱（避开老王牛肉面）"),
    ("未公开的企业内部/个人统计数据", 55, "某公司今年尚未公布的内部单店营收、某学校内部具体班级课表、某冷门赛事尚未公布的明年精确赛程"),
]


def build_bucket4_notfound_and_retry(
    client: DeepSeekV4ProClient,
    tools: LiveToolCache,
    guard: LeakageGuard,
    b1_meta_fp: Path,
    target_notfound: int = 160,
    target_retry: int = 95,
) -> Path:
    meta_fp = OUT_DIR / "meta_bucket4_notfound_retry.jsonl"
    existing = load_jsonl(meta_fp)
    existing_ids = {r["id"] for r in existing}
    nf_done = sum(1 for r in existing if r.get("subbucket") == "notfound")
    rt_done = sum(1 for r in existing if r.get("subbucket") == "retry")
    print(f"[B4] existing notfound={nf_done}/{target_notfound}, retry={rt_done}/{target_retry}")

    lock = threading.Lock()

    # 4a. Not-found / unannounced honest spoken replies (2 steps each)
    if nf_done < target_notfound:
        nf_seeds = []
        seen: set[str] = set()
        for cat, cnt, desc in NOTFOUND_CATS:
            prompt = (
                f"请生成 {cnt + 10} 条用户会随口问语音助手、但**公开网络上确实查不到官方确定消息**的中文语音提问（{cat}：{desc}）。\n"
                "要求：自然中文口语，每条附带 1–2 个合理的精炼关键词查询 queries，严禁涉及苹果智能眼镜、老王牛肉面、三星堆、故宫。\n"
                '仅输出 JSON 数组：[{"q": "...", "queries": ["关键词"]}]'
            )
            try:
                arr = client.chat_json(
                    [{"role": "user", "content": prompt}], max_tokens=3000, temperature=0.85, thinking=False
                )
            except Exception:
                arr = []
            if isinstance(arr, list):
                for it in arr:
                    if not isinstance(it, dict):
                        continue
                    q = str(it.get("q") or "").strip()
                    qs = [str(x).strip() for x in (it.get("queries") or []) if str(x).strip()][:2]
                    if not q or not qs or not all(validate_voice_query(x)[0] for x in qs):
                        continue
                    if guard.is_leaked(q, voice_mode=True)[0]:
                        continue
                    nk = norm_text_for_dedup(q)
                    if nk not in seen:
                        seen.add(nk)
                        nf_seeds.append({"id": f"b4nf_{len(nf_seeds):04d}", "cat": cat, "q": q, "queries": qs})

        def proc_nf(idx: int, item: dict[str, Any]) -> None:
            nonlocal nf_done
            if item["id"] in existing_ids or nf_done >= target_notfound + 5:
                return
            q, qs = item["q"], item["queries"]
            # Real search OR realistic empty/unconfirmed tool result
            sr = tools.web_search(qs, top_k=3)
            hits = sr.get("hits") or []
            # For hyper-local shop / private info, empty results are realistic; for unannounced products, real hits show rumors only
            if item["cat"].startswith("社区小店") or not hits:
                tool_body = format_search_hits_text([], summary="", voice_mode=True)
            else:
                tool_body = format_search_hits_text(hits[:3], voice_mode=True)

            directive = OPENING_DIVERSITY_DIRECTIVES[idx % len(OPENING_DIVERSITY_DIRECTIVES)]
            sys_msg = MARCH7TH_STYLE_SPEC + "\n\n" + GOLDEN_NOTFOUND_EXAMPLES
            user_msg = (
                f"{directive}\n\n"
                f"用户语音提问：{q}\n"
                f"查询词：{json.dumps(qs, ensure_ascii=False)}\n"
                f"工具返回：\n{tool_body[:1600]}\n\n"
                "注意：这是一个公开渠道确实没有官方确切消息/查不到的场景！\n"
                "请严格输出 JSON：\n"
                '{"still_unconfirmed": true, "think_call": "18-40字思考", '
                '"think_ans": "20-48字思考(说明公开检索没找到官方确切答案，绝不瞎编)", '
                '"answer": "[自然|轻松|关切|认真]40-105字诚实、自然、不重复、不编造的三月七口播答复，并给一个实用的确认建议"}\n'
                '如果上面工具返回里居然真有明确官方答案，输出：{"still_unconfirmed": false}'
            )
            try:
                obj = client.chat_json(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                    max_tokens=800,
                    temperature=0.65,
                    thinking=True,
                    reasoning_effort="low",
                )
            except Exception:
                return
            if not isinstance(obj, dict) or not obj.get("still_unconfirmed"):
                return
            tc = str(obj.get("think_call") or "").strip()
            ta = str(obj.get("think_ans") or "").strip()
            ans = str(obj.get("answer") or "").strip()
            if (
                validate_voice_think(tc)[0]
                and validate_voice_think(ta)[0]
                and validate_voice_answer(ans, after_tool=True, allow_roleplay=False)[0]
                and not guard.is_leaked(q + "\n" + ans, voice_mode=True)[0]
            ):
                rec = {
                    "id": item["id"],
                    "bucket": "b4_voice_notfound",
                    "subbucket": "notfound",
                    "date_line": SAMPLE_DATES[idx % len(SAMPLE_DATES)],
                    "user": q,
                    "queries": qs,
                    "tool_body": tool_body,
                    "think_call": tc,
                    "think_ans": ta,
                    "answer": ans,
                }
                append_jsonl(meta_fp, rec, lock)
                with lock:
                    nf_done += 1

        with ThreadPoolExecutor(max_workers=WORKERS_LLM) as ex:
            list(ex.map(lambda p: proc_nf(*p), enumerate(nf_seeds)))
        print(f"[B4-notfound] done={nf_done}")

    # 4b. Tool timeout / empty-hit -> query reformulation retry -> real grounded answer (3 steps each!)
    if rt_done < target_retry:
        b1_items = load_jsonl(b1_meta_fp)
        rng = random.Random(20261211)
        rng.shuffle(b1_items)
        candidates = b1_items[: target_retry + 30]

        def proc_retry(idx: int, src: dict[str, Any]) -> None:
            nonlocal rt_done
            rid = f"b4rt_{idx:04d}"
            if rid in existing_ids or rt_done >= target_retry + 5:
                return
            is_timeout = idx % 2 == 0
            # Build an initial narrower query that "timed out" or "returned no results", then reformulate to the real working query
            good_qs = src["queries"]
            fail_q = good_qs[0] + (" 官方详细公告 2026" if len(good_qs[0]) <= 14 else " 详情")
            if not validate_voice_query(fail_q)[0]:
                fail_q = good_qs[0]
            err_body = (
                "Error: search request timed out after 15000ms"
                if is_timeout
                else format_search_hits_text([], summary="", voice_mode=True)
            )
            prompt = (
                f"用户问：{src['user']}\n"
                f"第一次检索词：{fail_q}\n"
                f"第一次工具返回：{'超时失败' if is_timeout else '未找到匹配结果'}\n"
                f"第二次将改用更精简的核心词：{json.dumps(good_qs, ensure_ascii=False)}\n"
                "请写出 18–45 字的真实中文短思考 think_retry（说明第一次失败原因以及为什么换用新关键词重试）。\n"
                '仅输出 JSON：{"think_retry": "..."}'
            )
            try:
                obj = client.chat_json(
                    [{"role": "user", "content": prompt}], max_tokens=300, temperature=0.7, thinking=False
                )
            except Exception:
                return
            tr = str(obj.get("think_retry") or "").strip() if isinstance(obj, dict) else ""
            if not validate_voice_think(tr)[0]:
                return
            rec = {
                "id": rid,
                "bucket": "b4_voice_retry",
                "subbucket": "retry",
                "date_line": src["date_line"],
                "user": src["user"],
                "fail_query": [fail_q],
                "fail_ok": not is_timeout,
                "fail_body": err_body,
                "think_call_1": src["think_call"],
                "think_retry": tr,
                "queries_2": good_qs,
                "tool_body_2": src["tool_body"],
                "think_ans": src["think_ans"],
                "answer": src["answer"],
            }
            append_jsonl(meta_fp, rec, lock)
            with lock:
                rt_done += 1

        with ThreadPoolExecutor(max_workers=20) as ex:
            list(ex.map(lambda p: proc_retry(*p), enumerate(candidates)))
        print(f"[B4-retry] done={rt_done}")

    return meta_fp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "b1", "b2", "b3", "b4"], default="all")
    args = ap.parse_args()

    client = DeepSeekV4ProClient("deepseek-v4-pro")
    tools = LiveToolCache()
    guard = LeakageGuard(OUT_DIR / "eval_holdout_100.jsonl")

    t0 = time.time()
    b1_fp = OUT_DIR / "meta_bucket1_1hop.jsonl"
    if args.only in ("all", "b1"):
        b1_fp = build_bucket1_1hop(client, tools, guard, target_tasks=1100)
    if args.only in ("all", "b2"):
        build_bucket2_2hop_fetch(client, tools, guard, target_tasks=300)
    if args.only in ("all", "b3"):
        build_bucket3_weather(client, tools, guard, target_tasks=300)
    if args.only in ("all", "b4"):
        build_bucket4_notfound_and_retry(client, tools, guard, b1_fp, target_notfound=160, target_retry=95)

    print(
        f"[Step2] ALL DONE in {time.time() - t0:.1f}s | LLM calls={client.calls}, "
        f"prompt_toks={client.prompt_tokens}, comp_toks={client.completion_tokens}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
