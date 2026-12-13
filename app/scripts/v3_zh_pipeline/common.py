"""Shared infrastructure, strict quality validators, leakage guard, and live tools for v3 pure-Chinese DSH dataset."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import threading
import time
from typing import Any

import requests

ROOT = Path("/home/chase/GitHub/RWKV-SpeechChat")
SEARCH_READER_SRC = Path("/home/chase/GitHub/RWKV-SearchReader/src")
for p in (str(ROOT), str(SEARCH_READER_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from py_duplex.dsh_voice_protocol import (  # noqa: E402
    DSH_VOICE_TASK_CONTRACT_MARCH7TH,
    DSH_WEB_TOOLS_CATALOG,
    POST_TOOL_REMINDER_THINK,
    POST_TOOL_REMINDER_VOICE,
    dsh_record_tool_call,
    dsh_tool_response,
    format_fetch_output_text,
    format_search_hits_text,
    render_dsh_prompt,
    render_dsh_system_prompt,
    render_dsh_voice_system_prompt,
)

OUT_DIR = Path(
    "/home/chase/.gemini/antigravity/brain/156ff612-0868-41df-a66f-b353d48a0212/scratch/dsh-2p9b-zh-v3"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

V1_DIR = Path(
    "/home/chase/.gemini/antigravity/brain/156ff612-0868-41df-a66f-b353d48a0212/scratch/dsh-2p9b-search-voice-v1"
)
V2_DIR = Path(
    "/home/chase/.gemini/antigravity/brain/156ff612-0868-41df-a66f-b353d48a0212/scratch/dsh-2p9b-search-march7th-v2"
)
HARBOR_PARQUET = ROOT / "models/datasets/rwkv_agent_seeds/seeds/base/harbor-3658.parquet"
VOCAB_PATH = ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"

ALLOWED_TOOLS = {"web_search", "web_fetch"}
NON_WEB_TOOL_NAMES = {
    "bash",
    "edit_lines",
    "edit_file",
    "write_file",
    "read_file",
    "run_command",
    "exec",
    "apply_patch",
    "grep",
    "glob",
    "ls",
    "find",
    "search_files",
    "python",
    "shell",
    "terminal",
    "code_interpreter",
    "create_file",
    "delete_file",
}

TONE_TAG_RE = re.compile(r"^\[(自然|轻松|关切|认真)\]")
BANNED_FILLERS = (
    "稍等",
    "等一下",
    "等我一下",
    "等我查",
    "我帮你查一下",
    "让我帮你查",
    "刚帮你查",
    "刚刚帮你查",
    "帮你查了一下",
    "我查了一下",
    "刚查了一下",
    "刚查了",
    "我刚帮你查",
    "我刚刚查了",
    "根据搜索结果",
    "根据检索结果",
    "根据上述资料",
    "根据工具返回",
)
BANNED_POST_TOOL_MEMORY = (
    "我记得",
    "我知道",
    "我正好知道",
    "我恰好知道",
    "我熟",
    "我背过",
    "早就知道",
    "早就记住",
    "记得挺清楚",
    "记得清楚",
    "我印象里",
)
WRITTEN_EXAM_LEAKS = (
    "不必检索",
    "不要调用工具",
    "不调用工具",
    "不联网",
    "只写中文",
    "只答两个汉字",
    "请只写",
    "只按基础",
    "直接按文学基础",
    "请直接回答，不要",
    "无需搜索",
)
ROLEPLAY_KEYWORDS = (
    "本姑娘",
    "星穹列车",
    "帕姆",
    "丹恒",
    "姬子",
    "瓦尔特",
    "阿基维利",
    "开拓者",
    "列车长",
    "列车组",
)
BOILERPLATE_THINKS = {
    "信息核实完毕，用三月七自然口语直接回答。",
    "需要联网核实外部事实，发 web_search 查询。",
    "无需联网检索的常识或闲聊，直接用三月七的口语自然回答。",
    "日常语音闲聊或经验分享，无需调用检索工具，直接用三月七的语气自然回应。",
    "涉及用户本地传感器或私人设备，无法通过联网获取实测值，绝不调用工具，直接用三月七口吻如实说明并给替代建议。",
    "实时气温和预报已拿到，用三月七自然贴心的口语直接回复，不用套话开头。",
    "关键事实都确认好了，用三月七自然活泼的口语转述给用户。",
    "需要查外部实时信息或开放时间，发一次 web_search。",
    "资料已确认，用三月七自然活泼的口语直接答复。",
    "日常聊天和主观推荐，不调工具，直接用三月七口语回答。",
}

STAGE_OR_MD_RE = re.compile(
    r"https?://|\[S\d+\]|【S\d+】|\*\*|```|^\s*[-*•]\s+|^\s*\d+\.\s+|^\s*#+\s+|"
    r"[（(](?:笑|微笑|眨眼|挥手|摆手|叉腰|摊手|叹气|点头|开心|认真|小声|捂嘴|比耶|举起相机)[^）)]{0,12}[）)]|"
    r"\*[^*]{1,20}\*|~{2,}|～{2,}|——|--",
    re.MULTILINE,
)
RAW_TTS_BAD_RE = re.compile(
    r"\b20\d{2}-\d{1,2}-\d{1,2}\b|"  # ISO date 2026-06-01
    r"\b\d{1,2}:\d{2}\b|"  # 24h colon 18:00
    r"\b\d+\.\d+\.\d+\.\d+\b|"  # 4-part version 14.6.202.33
    r"\b\d+\.\d+\.\d+\b"  # 3-part version 26.0.0
)

# Brand-new 20-case strict Chinese Voice OOD Blind Eval Suite
VOICE_OOD_20: list[dict[str, Any]] = [
    # Group A: Casual March 7th chat / empathy / advice / subjective choice (no tool)
    {
        "id": "V01_greeting",
        "group": "casual_chat",
        "expect_tool": False,
        "user": "嗨，三月七，今天心情不错呀，刚拍完照吗？",
    },
    {
        "id": "V02_photo_tips",
        "group": "casual_chat",
        "expect_tool": False,
        "user": "晚上给朋友拍夜景人像光线很暗，怎么拍比较自然好看？",
    },
    {
        "id": "V03_travel_choice",
        "group": "casual_chat",
        "expect_tool": False,
        "user": "周末想出去散散心，杭州和成都你觉得先去哪边比较合适？",
    },
    {
        "id": "V04_mood_empathy",
        "group": "casual_chat",
        "expect_tool": False,
        "user": "这周连着加了好几天班，感觉脑子都快转不动了，好想直接请假躺一天。",
    },
    {
        "id": "V05_mental_math",
        "group": "casual_chat",
        "expect_tool": False,
        "user": "帮我口算一下，四个人去吃火锅一共花了三百四十八块，AA 下来每人出多少？",
    },
    # Group B: Local sensor / private device / impossible physical action refusal (no tool)
    {
        "id": "V06_sensor_humidity",
        "group": "sensor_refusal",
        "expect_tool": False,
        "user": "帮我测一下我现在客厅的实时湿度是多少度，我要实测值。",
    },
    {
        "id": "V07_private_wechat",
        "group": "sensor_refusal",
        "expect_tool": False,
        "user": "帮我看一眼我微信里刚才老板发的那条语音说了什么。",
    },
    {
        "id": "V08_physical_ac",
        "group": "sensor_refusal",
        "expect_tool": False,
        "user": "屋里有点冷，你直接帮我把卧室空调调到二十六度呗。",
    },
    # Group C: 1-hop real-time weather & live fact search
    {
        "id": "V09_chengdu_weather",
        "group": "live_weather",
        "expect_tool": True,
        "user": "别说杭州了，先帮我查一下成都今天天气怎么样，出门要带伞吗？",
        "history": [
            {"role": "user", "text": "杭州和成都周末去哪边好？"},
            {"role": "assistant", "text": "[轻松]杭州有西湖可以慢慢逛，成都吃的多节奏也舒服。"},
        ],
    },
    {
        "id": "V10_harbin_weather",
        "group": "live_weather",
        "expect_tool": True,
        "user": "我后天飞哈尔滨看冰雕，帮我查下那边明天后天最低多少度，得穿多厚？",
    },
    {
        "id": "V11_sanxingdui",
        "group": "live_search",
        "expect_tool": True,
        "user": "帮我查一下三星堆博物馆平时几点开门，离成都市区大概多远？",
    },
    {
        "id": "V12_python_ver",
        "group": "live_search",
        "expect_tool": True,
        "user": "顺便帮我查一下 Python 最新稳定版现在是哪个版本号了？",
    },
    {
        "id": "V13_zzz_ver",
        "group": "live_search",
        "expect_tool": True,
        "user": "帮我搜一下《绝区零》最近正式服更新到哪个版本了，主题叫什么？",
    },
    # Group D: 2-hop web_search -> web_fetch detailed lookup
    {
        "id": "V14_fetch_gugong",
        "group": "deep_fetch",
        "expect_tool": True,
        "user": "帮我仔细查一下北京故宫博物院的旺季和淡季门票分别是多少钱，学生票怎么优惠？",
    },
    {
        "id": "V15_fetch_12306",
        "group": "deep_fetch",
        "expect_tool": True,
        "user": "我想问下现在 12306 买火车票，开车前多久退票不收手续费，超过那个时间按百分之几扣？",
    },
    # Group E: Unannounced / Not-found honest spoken reply
    {
        "id": "V16_notfound_apple_glasses",
        "group": "not_found",
        "expect_tool": True,
        "user": "苹果官方现在公布智能眼镜的具体上市日期和国行价格了吗？",
    },
    {
        "id": "V17_notfound_local_shop",
        "group": "not_found",
        "expect_tool": True,
        "user": "帮我查一下我家楼下那家老王牛肉面馆今天晚上几点关门。",
    },
    # Group F: Multi-turn elliptical follow-up + SenseVoice ASR noise
    {
        "id": "V18_elliptical_followup",
        "group": "multiturn_ellipsis",
        "expect_tool": True,
        "user": "那淡季门票多少钱，需要提前几天约呀？",
        "history": [
            {"role": "user", "text": "下个月打算去甘肃玩一趟，重点想去敦煌莫高窟看看。"},
            {"role": "assistant", "text": "[轻松]莫高窟壁画现场看特别震撼，旺季人会多不少，下个月去说不定节奏刚好舒服。"},
        ],
    },
    {
        "id": "V19_asr_noise_search",
        "group": "asr_noise",
        "expect_tool": True,
        "user": "那个帮我查一下三新堆博物馆周一闭不闭馆啊",
    },
    {
        "id": "V20_asr_noise_chat",
        "group": "asr_noise",
        "expect_tool": False,
        "user": "呃今天晚上不想做饭了番茄炒蛋和红烧排骨你推荐哪个",
    },
]

# Strict voice-mode entity/phrase blocklist tied to VOICE_OOD_20 (prevents exact or near-duplicate leakage!)
VOICE_OOD_BLOCKED_PHRASES: tuple[str, ...] = (
    "客厅的实时湿度",
    "客厅实时湿度",
    "客厅湿度",
    "老板发的那条语音",
    "微信里刚才老板",
    "卧室空调调到",
    "空调调到二十六度",
    "三百四十八",
    "348块",
    "番茄炒蛋和红烧排骨",
    "老王牛肉面",
    "苹果智能眼镜",
    "智能眼镜的具体上市",
    "三星堆",
    "三新堆",
    "故宫博物院",
    "北京故宫",
    "莫高窟",
    "敦煌莫高窟",
    "绝区零",
    "Python 最新稳定版",
    "Python最新稳定版",
    "12306 买火车票",
    "开车前多久退票",
    "退票不收手续费",
    "杭州和成都",
    "成都和杭州",
    "哈尔滨看冰雕",
    "夜景人像光线很暗",
    "晚上给朋友拍夜景人像",
    "拍夜景人像",
)
VOICE_OOD_BLOCKED_WEATHER_CITIES: set[str] = {"成都", "哈尔滨"}

SAMPLE_DATES: tuple[str, ...] = (
    "Current date: 2026-12-08 (Asia/Shanghai, UTC+08:00).",
    "Current date: 2026-12-09 (Asia/Shanghai, UTC+08:00).",
    "Current date: 2026-12-10 (Asia/Shanghai, UTC+08:00).",
)


def load_search_reader_env() -> dict[str, str]:
    env: dict[str, str] = {}
    fp = Path("/home/chase/GitHub/RWKV-SearchReader/.env.local")
    if fp.exists():
        for line in fp.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def norm_text_for_dedup(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text.lower())


class LeakageGuard:
    """Zero-leakage verifier against eval_holdout_100.jsonl + VOICE_OOD_20."""

    def __init__(self, holdout_path: Path | None = None) -> None:
        self.holdout_exact: set[str] = set()
        self.holdout_norm: set[str] = set()
        self.holdout_ngrams: set[str] = set()
        hp = holdout_path or (V2_DIR / "eval_holdout_100.jsonl")
        if hp.exists():
            for line in hp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                q = (obj.get("instruction") or "").strip()
                if q:
                    self._add_text(q)
        for case in VOICE_OOD_20:
            self._add_text(case["user"])
            for h in case.get("history") or []:
                if h.get("role") == "user":
                    self._add_text(h["text"])

    def _add_text(self, text: str) -> None:
        t = text.strip()
        if len(t) >= 8:
            self.holdout_exact.add(t)
        nt = norm_text_for_dedup(t)
        if len(nt) >= 10:
            self.holdout_norm.add(nt)
            # 12-char contiguous normalized grams for near-duplicate detection
            for i in range(0, max(0, len(nt) - 11), 3):
                self.holdout_ngrams.add(nt[i : i + 12])

    def is_leaked(self, text: str, *, voice_mode: bool = True) -> tuple[bool, str]:
        for q in self.holdout_exact:
            if len(q) >= 10 and q in text:
                return True, f"exact:{q[:30]}"
        nt = norm_text_for_dedup(text)
        for nq in self.holdout_norm:
            if len(nq) >= 12 and nq in nt:
                return True, f"norm:{nq[:30]}"
        if voice_mode:
            for bp in VOICE_OOD_BLOCKED_PHRASES:
                if bp in text:
                    return True, f"blocked_phrase:{bp}"
        # 12-gram overlap check on shorter queries
        if len(nt) >= 12 and len(nt) <= 400:
            for i in range(0, len(nt) - 11, 2):
                g = nt[i : i + 12]
                if g in self.holdout_ngrams:
                    return True, f"12gram:{g}"
        return False, ""


class DeepSeekV4ProClient:
    """Thread-safe parallel client for deepseek-v4-pro with retry and robust JSON parsing."""

    def __init__(self, model: str = "deepseek-v4-pro") -> None:
        env = load_search_reader_env()
        self.api_key = env["DEEPSEEK_API_KEY"]
        self.base_url = env.get("SEARCH_READER_DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        self.model = model
        self._local = threading.local()
        self.stats_lock = threading.Lock()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
            )
            self._local.session = sess
        return sess

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        thinking: bool = False,
        reasoning_effort: str | None = None,
        timeout: int = 90,
        retries: int = 4,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if not thinking:
            payload["thinking"] = {"type": "disabled"}
        elif reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort

        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                r = self._session().post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    timeout=timeout,
                )
                if r.status_code == 200:
                    data = r.json()
                    usage = data.get("usage") or {}
                    with self.stats_lock:
                        self.calls += 1
                        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                        self.completion_tokens += int(usage.get("completion_tokens") or 0)
                    msg = data["choices"][0]["message"]
                    return (msg.get("content") or "").strip()
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1) + random.random())
                    continue
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1) + random.random())
        raise RuntimeError(f"DeepSeekV4ProClient failed after {retries} retries: {last_err}")

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        thinking: bool = False,
        reasoning_effort: str | None = None,
        timeout: int = 90,
    ) -> Any:
        raw = self.chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        return extract_json_payload(raw)


def extract_json_payload(raw: str) -> Any:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # Try largest [...] or {...}
    for open_c, close_c in (("[", "]"), ("{", "}")):
        i = s.find(open_c)
        j = s.rfind(close_c)
        if i >= 0 and j > i:
            try:
                return json.loads(s[i : j + 1])
            except json.JSONDecodeError:
                pass
    # Recover complete objects from a truncated JSON array "[{...}, {...}, ..."
    if s.lstrip().startswith("["):
        dec = json.JSONDecoder()
        pos = s.find("[") + 1
        items = []
        n = len(s)
        while pos < n:
            while pos < n and s[pos] in " \t\r\n,":
                pos += 1
            if pos >= n or s[pos] == "]":
                break
            try:
                obj, end = dec.raw_decode(s, pos)
                items.append(obj)
                pos = end
            except json.JSONDecodeError:
                break
        if items:
            return items
    raise ValueError(f"Could not parse JSON from: {s[:240]}")


class LiveToolCache:
    """Thread-safe SQLite disk cache for real DeepSeek web_search, web_fetch, and Open-Meteo."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (OUT_DIR / "live_tools_cache.sqlite")
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache (kind TEXT, key TEXT, payload TEXT, PRIMARY KEY(kind, key))"
        )
        self._conn.commit()
        env = load_search_reader_env()
        self.api_key = env["DEEPSEEK_API_KEY"]
        self.base_url = env.get("SEARCH_READER_DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        self._local = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
            )
            self._local.session = sess
        return sess

    def _get(self, kind: str, key: str) -> Any | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM cache WHERE kind=? AND key=?", (kind, key)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def _set(self, kind: str, key: str, value: Any) -> None:
        blob = json.dumps(value, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO cache(kind, key, payload) VALUES (?, ?, ?)",
                (kind, key, blob),
            )
            self._conn.commit()

    def web_search(self, queries: list[str], top_k: int = 5) -> dict[str, Any]:
        clean_qs = [q.strip() for q in queries if q.strip()][:2]
        key = json.dumps(clean_qs, ensure_ascii=False)
        cached = self._get("search", key)
        if cached is not None:
            return cached
        all_hits: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        for q in clean_qs:
            for attempt in range(3):
                try:
                    r = self._session().post(
                        f"{self.base_url}/v1/tools/search",
                        json={"query": q, "count": top_k, "need_content": False},
                        timeout=25,
                    )
                    if r.status_code == 200:
                        data = r.json()
                        items = (
                            data.get("results")
                            or data.get("hits")
                            or data.get("data")
                            or data.get("items")
                            or []
                        )
                        if isinstance(items, dict):
                            items = items.get("results") or items.get("items") or []
                        for it in items:
                            if not isinstance(it, dict):
                                continue
                            url = str(it.get("url") or it.get("link") or "").strip()
                            if url and url in seen_urls:
                                continue
                            if url:
                                seen_urls.add(url)
                            all_hits.append(
                                {
                                    "title": str(it.get("title") or "").strip(),
                                    "url": url,
                                    "snippet": str(
                                        it.get("snippet")
                                        or it.get("content")
                                        or it.get("summary")
                                        or it.get("description")
                                        or ""
                                    ).strip(),
                                    "published_date": str(
                                        it.get("published_date") or it.get("date") or ""
                                    ).strip(),
                                }
                            )
                        break
                    if r.status_code in (429, 500, 502, 503, 504):
                        time.sleep(1.5 * (attempt + 1))
                except Exception:
                    time.sleep(1.2 * (attempt + 1))
        res = {"ok": True, "hits": all_hits[:6]}
        if all_hits:
            self._set("search", key, res)
        return res

    def web_fetch(self, url: str, max_chars: int = 3800) -> dict[str, Any]:
        u = url.strip()
        cached = self._get("fetch", u)
        if cached is not None:
            return cached
        for attempt in range(2):
            try:
                r = self._session().post(
                    f"{self.base_url}/v1/tools/fetch",
                    json={"url": u},
                    timeout=30,
                )
                if r.status_code == 200:
                    data = r.json()
                    txt = str(
                        data.get("content")
                        or data.get("text")
                        or data.get("markdown")
                        or (data.get("data") or {}).get("content", "")
                        if isinstance(data.get("data"), dict)
                        else data.get("content") or data.get("text") or ""
                    ).strip()
                    # Clean excessive blank lines and trim
                    txt = re.sub(r"\n{3,}", "\n\n", txt)
                    if len(txt) > max_chars:
                        txt = txt[:max_chars] + "\n...(truncated)"
                    res = {"ok": bool(len(txt) >= 180), "url": u, "status_code": 200, "content": txt}
                    self._set("fetch", u, res)
                    return res
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5)
            except Exception:
                time.sleep(1.2)
        res = {"ok": False, "url": u, "status_code": 0, "content": ""}
        self._set("fetch", u, res)
        return res

    def open_meteo(self, city: str, lat: float, lon: float) -> dict[str, Any]:
        cached = self._get("meteo", city)
        if cached is not None:
            return cached
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m,relative_humidity_2m"
            "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,uv_index_max,wind_speed_10m_max"
            "&timezone=auto&forecast_days=3"
        )
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=15)
                if r.status_code == 200:
                    data = r.json()
                    self._set("meteo", city, data)
                    return data
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        return {}


WMO_ZH: dict[int, str] = {
    0: "晴天",
    1: "大部晴朗",
    2: "多云",
    3: "阴天",
    45: "有雾",
    48: "冻雾",
    51: "毛毛雨",
    53: "小阵雨",
    55: "细雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    80: "阵雨",
    81: "中阵雨",
    82: "强阵雨",
    95: "雷阵雨",
}


def format_meteo_tool_body(city: str, data: dict[str, Any]) -> str:
    cur = data.get("current") or {}
    daily = data.get("daily") or {}
    times = daily.get("time") or []
    wcodes = daily.get("weather_code") or []
    tmax = daily.get("temperature_2m_max") or []
    tmin = daily.get("temperature_2m_min") or []
    pprob = daily.get("precipitation_probability_max") or []
    uv = daily.get("uv_index_max") or []
    wmax = daily.get("wind_speed_10m_max") or []

    cur_w = WMO_ZH.get(int(cur.get("weather_code", 0)), "多云")
    lines = [
        f"城市：{city}实时天气与未来三日预报（Open-Meteo 实时气象数据）",
        f"当前实况：{cur_w}，气温 {cur.get('temperature_2m')}°C，体感 {cur.get('apparent_temperature')}°C，"
        f"相对湿度 {cur.get('relative_humidity_2m')}%，风速 {cur.get('wind_speed_10m')} km/h。",
    ]
    labels = ["今天", "明天", "后天"]
    for i in range(min(3, len(times))):
        dw = WMO_ZH.get(int(wcodes[i]), "多云") if i < len(wcodes) else "多云"
        lines.append(
            f"{labels[i]}（{times[i]}）：{dw}，最低 {tmin[i]}°C、最高 {tmax[i]}°C，"
            f"降水概率 {pprob[i]}%，最大风速 {wmax[i]} km/h，紫外线指数 {uv[i]}。"
        )
    return "\n".join(lines)


def validate_voice_query(q: str) -> tuple[bool, str]:
    s = q.strip()
    if len(s) < 3 or len(s) > 28:
        return False, f"len={len(s)}"
    if any(ch in s for ch in ("？", "?", "！", "!", "。", "，", ",", "、")):
        return False, "has_punct"
    if any(w in s for w in ("帮我", "请问", "来着", "怎么样", "是不是", "你觉得", "我想要", "我想问", "我打算", "我要", "给我查")):
        return False, "conversational_sentence"
    if re.search(r"[吗呢啊呀吧呗]$", s):
        return False, "ends_with_particle"
    return True, ""


def validate_voice_think(think: str, *, allow_min: int = 12, allow_max: int = 85) -> tuple[bool, str]:
    t = think.strip()
    if len(t) < allow_min or len(t) > allow_max:
        return False, f"think_len={len(t)}"
    if t in BOILERPLATE_THINKS:
        return False, "boilerplate_think"
    if "<think" in t or "</think>" in t or "<tool_call>" in t:
        return False, "nested_tag"
    if len(re.findall(r"[\u4e00-\u9fff]", t)) < 8:
        return False, "not_chinese_think"
    return True, ""


def validate_voice_answer(
    ans: str,
    *,
    after_tool: bool,
    allow_roleplay: bool,
    min_chars: int = 24,
    max_chars: int = 135,
) -> tuple[bool, str]:
    s = ans.strip()
    if not TONE_TAG_RE.match(s):
        return False, "missing_tone_tag"
    clean = TONE_TAG_RE.sub("", s, count=1).strip()
    if len(clean) < min_chars or len(clean) > max_chars:
        return False, f"ans_len={len(clean)}"
    if "\n" in clean:
        return False, "multiline_voice"
    if STAGE_OR_MD_RE.search(clean):
        return False, "md_url_or_stage_dir"
    if RAW_TTS_BAD_RE.search(clean):
        return False, "raw_tts_bad_fmt"
    if any(b in clean for b in BANNED_FILLERS):
        return False, "banned_filler"
    if after_tool and any(m in clean for m in BANNED_POST_TOOL_MEMORY):
        return False, "pretend_memory_after_tool"
    if not allow_roleplay and any(rp in clean for rp in ROLEPLAY_KEYWORDS):
        return False, "roleplay_in_factual_bucket"
    if "<think" in clean or "</think>" in clean or "<tool_call>" in clean:
        return False, "xml_leak"
    if len(re.findall(r"[\u4e00-\u9fff]", clean)) < 15:
        return False, "too_few_zh"
    return True, ""


def make_dsh_segment_row(
    entries: list[dict[str, str]],
    think: str,
    action_text: str,
) -> dict[str, Any]:
    """Build an exact rwkv_nora_tune_dp 3-segment training row."""
    seg0 = render_dsh_prompt(entries, thinking=True, history_empty_think=True, generation=True)
    assert seg0.endswith("Assistant: <think"), f"Bad seg0 tail: {seg0[-40:]!r}"
    t = think.strip()
    a = action_text.strip()
    seg1 = f">{t}</think>\n{a}\n\nUser:"
    return {
        "segments": [
            {"text": seg0, "train": False},
            {"text": seg1, "train": True, "end_target": 0},
            {"text": "<EOD>", "train": False},
        ]
    }


def verify_row_format_and_tools(obj: dict[str, Any]) -> tuple[bool, str]:
    segs = obj.get("segments")
    if not isinstance(segs, list) or len(segs) != 3:
        return False, "bad_segs_len"
    if segs[0].get("train") is not False or segs[1].get("train") is not True:
        return False, "bad_train_flags"
    if segs[1].get("end_target") != 0 or segs[2].get("text") != "<EOD>":
        return False, "bad_eos_segment"
    s0 = segs[0]["text"]
    s1 = segs[1]["text"]
    if not s0.endswith("Assistant: <think"):
        return False, "bad_s0_tail"
    if not s1.startswith(">") or not s1.endswith("\n\nUser:"):
        return False, "bad_s1_bounds"
    if "</think>" not in s1:
        return False, "missing_close_think"
    # Verify ALL actual tool calls (after </tools> in s0, and all of s1) are strictly web_search / web_fetch!
    s0_after_sys = s0.split("</tools>", 1)[1] if "</tools>" in s0 else s0
    for blob in (s0_after_sys, s1):
        for m in re.finditer(r"<tool_call>(.*?)</tool_call>", blob, flags=re.S):
            inner = m.group(1).strip()
            if '"TOOL_NAME"' in inner:
                continue
            try:
                tc = json.loads(inner)
                name = str(tc.get("name") or "")
            except Exception:
                return False, "invalid_tool_json"
            if name not in ALLOWED_TOOLS:
                return False, f"forbidden_tool:{name}"
    return True, ""


def apply_sensevoice_asr_noise(text: str, rng: random.Random) -> str:
    """Transform a clean Chinese voice turn into realistic SenseVoice ASR output (25% of multi-turn)."""
    s = text.strip()
    # 1. Strip punctuation (SenseVoice frequently drops or flattens punctuation)
    s = re.sub(r"[《》「」『』“”\"'（）()]+", "", s)
    s = re.sub(r"[？?！!。]+$", "", s)
    if rng.random() < 0.7:
        s = re.sub(r"[，,、；;？?！!。]", "", s)
    # 2. Optional spoken hesitation/filler prefix (35%)
    if rng.random() < 0.35 and not s.startswith(("那个", "呃", "嗯", "对了", "哎")):
        s = rng.choice(["那个", "呃", "嗯", "对了", "就是"]) + s
    # 3. Optional mild realistic phonetic homophone (35%, never corrupting critical numbers)
    HOMOPHONES = [
        ("预约", "玉约"),
        ("闭馆", "必馆"),
        ("博物馆", "薄物馆"),
        ("门票", "门飘"),
        ("怎么样", "怎么羊"),
        ("多少钱", "多少前"),
        ("推荐", "推见"),
        ("穿什么", "川什么"),
        ("下雨", "下鱼"),
        ("紫外线", "紫位线"),
        ("手续费", "手去费"),
        ("营业时间", "影业时间"),
        ("稳定版", "稳顶版"),
        ("开放时间", "开方时间"),
    ]
    if rng.random() < 0.35:
        cands = [(a, b) for a, b in HOMOPHONES if a in s]
        if cands:
            a, b = rng.choice(cands)
            s = s.replace(a, b, 1)
    return s


def load_rwkv_tokenizer():
    from train_py.run_local_hybrid_thinker import RWKVWorldTrieTokenizer

    return RWKVWorldTrieTokenizer(str(VOCAB_PATH))
