"""Live Web Tool Executor for unified 2.9B DSH Voice + Search Agent.

Supports:
1. Primary: `RWKV-SearchReader`'s `DeepSeekSearchProvider` (`/v1/tools/search` & `/v1/tools/fetch`)
   when a funded DeepSeek API key is available.
2. Live Weather: Open-Meteo real-time & 3-day forecasts (free, unlimited, 10-min TTL cached).
3. Resilient Keyless Fallback: When DeepSeek Search is unavailable / HTTP 402, falls back to
   Baidu Baike / direct HTTP BeautifulSoup `web_fetch` + clean Bing CN search so deployed
   servers (like `mi250-2`) never hard-fail.
4. In-memory TTL caching (default 600s) for instant 0ms repeat/follow-up queries.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import html as html_lib
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import urllib.parse

import requests

ROOT = Path(__file__).resolve().parents[1]
SEARCH_READER_SRC = Path("/home/chase/GitHub/RWKV-SearchReader/src")
if SEARCH_READER_SRC.exists() and str(SEARCH_READER_SRC) not in sys.path:
    sys.path.insert(0, str(SEARCH_READER_SRC))

from py_duplex.async_search import (  # noqa: E402
    CITY_COORDS,
    COMMON_CITIES,
    _fetch_weather,
    _fetch_web_knowledge,
)
from py_duplex.dsh_voice_protocol import (  # noqa: E402
    format_fetch_output_text,
    format_search_hits_text,
)

WEATHER_QUERY_RE = re.compile(
    r"天气|气温|温度|下雨|下雪|冷不冷|热不热|穿什么|带伞|风力|紫外线|weather|forecast",
    re.IGNORECASE,
)


def _clean_html_text(raw_html: str, max_chars: int = 4500) -> str:
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
            tag.decompose()
        txt = soup.get_text("\n", strip=True)
    except Exception:
        txt = re.sub(r"<script[^>]*>.*?</script>|<style[^>]*>.*?</style>", " ", raw_html, flags=re.S | re.I)
        txt = html_lib.unescape(re.sub(r"<[^>]+>", " ", txt))
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    txt = re.sub(r"[ \t]{2,}", " ", txt).strip()
    return txt[:max_chars]


def _bing_cn_fallback_search(query: str, max_results: int = 4) -> list[dict[str, str]]:
    """Keyless Bing CN HTML fallback when paid search API is unavailable."""
    hits: list[dict[str, str]] = []
    try:
        r = requests.get(
            "https://cn.bing.com/search",
            params={"q": query, "mkt": "zh-CN", "setlang": "zh-Hans"},
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "zh-CN,zh;q=0.9",
            },
            timeout=6.0,
        )
        if r.status_code != 200:
            return []
        blocks = re.findall(r'<li class="b_algo"[^>]*>(.*?)</li>', r.text, flags=re.S)
        for b in blocks[: max_results + 2]:
            m_a = re.search(r'<h2[^>]*>.*?<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', b, flags=re.S)
            m_p = re.search(r"<p[^>]*>(.*?)</p>", b, flags=re.S)
            if not m_a:
                continue
            url = html_lib.unescape(m_a.group(1)).strip()
            title = html_lib.unescape(re.sub(r"<[^>]+>", "", m_a.group(2))).strip()
            snippet = html_lib.unescape(re.sub(r"<[^>]+>", "", m_p.group(1))).strip() if m_p else ""
            if title and (snippet or url):
                hits.append({"title": title, "url": url, "snippet": snippet, "published_date": ""})
            if len(hits) >= max_results:
                break
    except Exception:
        return []
    return hits


@dataclass
class _BuiltinHit:
    title: str
    url: str
    snippet: str
    content: str = ""
    content_markdown: str = ""
    published_date: str = ""


class _BuiltinDeepSeekSearchProvider:
    """Zero-dependency official DeepSeek Search/Fetch client (`/v1/tools/search` & `/v1/tools/fetch`)."""

    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com") -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self._local = threading.local()

    def _sess(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            self._local.session = s
        return s

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def search_with_context(
        self, query: str, max_results: int = 4, *, ori_question: str = ""
    ) -> list[_BuiltinHit]:
        q = " ".join(str(query or "").split()).strip()[:128]
        if not q:
            return []
        payload: dict[str, Any] = {
            "query": q,
            "count": max(1, min(20, int(max_results))),
            "need_content": True,
        }
        oq = " ".join(str(ori_question or "").split()).strip()[:128]
        if oq:
            payload["ori_question"] = oq
        r = self._sess().post(
            f"{self.base_url}/v1/tools/search",
            headers=self._headers(),
            json=payload,
            timeout=(5, 12),
        )
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        out: list[_BuiltinHit] = []
        for item in data.get("results") or []:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                continue
            snippet = str(item.get("snippet") or item.get("summary") or "").strip()
            content = str(item.get("content") or item.get("summary") or "").strip()
            out.append(
                _BuiltinHit(
                    title=str(item.get("title") or url).strip()[:300],
                    url=url,
                    snippet=(snippet or content[:400])[:1200],
                    content=content[:6000],
                    content_markdown=content[:6000],
                    published_date=str(item.get("date") or item.get("published_date") or "").strip()[:80],
                )
            )
            if len(out) >= max_results:
                break
        return out

    def fetch_url(self, url: str) -> tuple[str, str]:
        r = self._sess().post(
            f"{self.base_url}/v1/tools/fetch",
            headers=self._headers(),
            json={"url": url},
            timeout=(4, 10),
        )
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        title = str(data.get("title") or "").strip()
        body = str(data.get("content") or data.get("markdown") or data.get("text") or "").strip()
        return title, body


class DshLiveToolExecutor:
    """Executes `web_search` and `web_fetch` tool calls emitted natively by RWKV-7."""

    @staticmethod
    def _load_local_env() -> None:
        """Loads gitignored `.env.local` / `.env` in repo root without overriding explicit env vars."""
        for fname in (".env.local", ".env"):
            env_path = ROOT / fname
            if not env_path.is_file():
                continue
            try:
                for raw in env_path.read_text(encoding="utf-8").splitlines():
                    line = raw.strip()
                    if not line or line.startswith("#"):
                        continue
                    key, sep, val = line.partition("=")
                    key = key.strip()
                    if not sep or not key:
                        continue
                    val = val.strip()
                    if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                        val = val[1:-1]
                    os.environ.setdefault(key, val)
            except OSError:
                pass

    def __init__(self, max_workers: int = 4, ttl_seconds: float = 600.0) -> None:
        self._load_local_env()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dsh-tool")
        self._ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._ds_provider: Any = None
        self._ds_disabled_until: float = 0.0
        self._url_cache: dict[str, tuple[float, str]] = {}
        self._search_cache: dict[str, tuple[float, list[dict[str, str]]]] = {}
        self._weather_cache: dict[str, tuple[float, str]] = {}
        # Prefer explicit process env or local repo .env.local before sibling RWKV-SearchReader
        ds_key = (
            os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("DS_SEARCH_API_KEY")
            or os.environ.get("SEARCH_READER_DEEPSEEK_API_KEY")
            or ""
        ).strip()
        if ds_key:
            ds_base = (
                os.environ.get("SEARCH_READER_DEEPSEEK_BASE_URL")
                or os.environ.get("DEEPSEEK_BASE_URL")
                or "https://api.deepseek.com"
            ).strip()
            self._ds_provider = _BuiltinDeepSeekSearchProvider(ds_key, base_url=ds_base)
        if self._ds_provider is None:
            try:
                from rwkv_search_reader.config import get_settings
                from rwkv_search_reader.search import DeepSeekSearchProvider

                settings = get_settings()
                if settings.deepseek_api_key:
                    self._ds_provider = DeepSeekSearchProvider(settings)
            except Exception:
                self._ds_provider = None

    def _detect_weather_city(self, queries: list[str], ori_question: str) -> str:
        combined = " ".join(queries) + " " + (ori_question or "")
        if not WEATHER_QUERY_RE.search(combined):
            return ""
        for src in (" ".join(queries), ori_question or ""):
            best_pos = -1
            best_city = ""
            for c in COMMON_CITIES:
                pos = src.rfind(c)
                if pos > best_pos:
                    best_pos = pos
                    best_city = c
            if best_city:
                return best_city
            for c in CITY_COORDS:
                pos = src.rfind(c)
                if pos > best_pos:
                    best_pos = pos
                    best_city = c
            if best_city:
                return best_city
        return ""

    def _get_weather_cached(self, city: str) -> str:
        now = time.monotonic()
        day_key = f"{city.casefold()}|{time.strftime('%Y-%m-%d')}"
        with self._lock:
            entry = self._weather_cache.get(day_key)
            if entry and (now - entry[0]) < self._ttl_seconds:
                return entry[1]
        txt = _fetch_weather(city)
        if txt:
            with self._lock:
                self._weather_cache[day_key] = (now, txt)
        return txt

    @staticmethod
    def _build_search_cache_key(q_list: list[str], wx_city: str, ori_question: str) -> str:
        norm_queries = "|".join(" ".join(q.split()).casefold() for q in q_list)
        if wx_city:
            date_tags = [
                tok
                for tok in ("今天", "明天", "后天", "大后天", "本周", "下周", "周末", "today", "tomorrow")
                if tok in (ori_question or "").casefold() or tok in norm_queries
            ]
            day_tag = ",".join(date_tags) or time.strftime("%Y-%m-%d")
            return f"wx:{wx_city.casefold()}|day:{day_tag}|q:{norm_queries}"
        return f"q:{norm_queries}"

    def execute(
        self,
        name: str,
        args: dict[str, Any],
        *,
        ori_question: str = "",
        voice_mode: bool = True,
    ) -> tuple[str, bool, dict[str, Any]]:
        t0 = time.perf_counter()
        now = time.monotonic()

        if name == "web_search":
            q_list = [str(x).strip() for x in (args.get("queries") or []) if str(x).strip()][:4]
            if not q_list and ori_question.strip():
                q_list = [ori_question.strip()[:64]]
            if not q_list:
                return "queries must contain at least one query", False, {"ms": 0.0}

            wx_city = self._detect_weather_city(q_list, ori_question)
            cache_key = self._build_search_cache_key(q_list, wx_city, ori_question)
            with self._lock:
                c_entry = self._search_cache.get(cache_key)
                if c_entry and (now - c_entry[0]) < self._ttl_seconds:
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    obs = format_search_hits_text(c_entry[1][:5], voice_mode=voice_mode)
                    return obs, bool(c_entry[1]), {
                        "ms": ms,
                        "queries": q_list,
                        "hit_count": len(c_entry[1]),
                        "weather_city": wx_city,
                        "cached": True,
                    }

            hits: list[dict[str, str]] = []
            seen_urls: set[str] = set()
            pure_weather = bool(wx_city) and all(WEATHER_QUERY_RE.search(q) for q in q_list)
            wx_fut = self._pool.submit(self._get_weather_cached, wx_city) if wx_city else None

            # Fast-path pure weather queries via Open-Meteo (~300ms, compact prompt) without blocking on web search
            if pure_weather and wx_fut is not None:
                try:
                    wx_txt = wx_fut.result(timeout=5.0)
                    if wx_txt:
                        hits.append(
                            {
                                "title": f"{wx_city}实时天气与明日预报 (Open-Meteo)",
                                "url": f"https://open-meteo.com/forecast?city={urllib.parse.quote(wx_city)}",
                                "snippet": wx_txt,
                            }
                        )
                        wx_fut = None
                except Exception:
                    wx_fut = None

            if not hits and self._ds_provider is not None and now >= self._ds_disabled_until:
                try:
                    futs = [
                        self._pool.submit(
                            self._ds_provider.search_with_context,
                            q,
                            4,
                            ori_question=ori_question,
                        )
                        for q in q_list[:2]
                    ]
                    for fut in futs:
                        for h in fut.result(timeout=8.0):
                            ukey = (h.url or "").split("#", 1)[0].casefold()
                            if ukey and ukey in seen_urls:
                                continue
                            if ukey:
                                seen_urls.add(ukey)
                            body = (h.content_markdown or h.content or "").strip()
                            if h.url and len(body) >= 300:
                                with self._lock:
                                    self._url_cache[ukey] = (now, body)
                            hits.append(
                                {
                                    "title": h.title or "",
                                    "url": h.url or "",
                                    "snippet": (h.snippet or body[:400]).strip(),
                                    "published_date": h.published_date or "",
                                }
                            )
                except Exception as exc:
                    if "402" in str(exc) or "Insufficient Balance" in str(exc):
                        # Circuit-break for 5 min so voice latency never wastes 1s on 402 retries
                        self._ds_disabled_until = now + 300.0

            if wx_fut is not None:
                try:
                    wx_txt = wx_fut.result(timeout=6.0)
                    if wx_txt:
                        hits.insert(
                            0,
                            {
                                "title": f"{wx_city}实时天气与明日预报 (Open-Meteo)",
                                "url": f"https://open-meteo.com/forecast?city={urllib.parse.quote(wx_city)}",
                                "snippet": wx_txt,
                            },
                        )
                except Exception:
                    pass

            if not hits:
                # Keyless fallback chain: Baidu Baike / Wikipedia + Bing CN
                fb = _fetch_web_knowledge(q_list[0])
                if fb:
                    hits.append(
                        {
                            "title": q_list[0],
                            "url": "https://baike.baidu.com/",
                            "snippet": fb,
                        }
                    )
                for bh in _bing_cn_fallback_search(q_list[0], max_results=4):
                    ukey = bh["url"].split("#", 1)[0].casefold()
                    if ukey not in seen_urls:
                        seen_urls.add(ukey)
                        hits.append(bh)

            if hits:
                with self._lock:
                    self._search_cache[cache_key] = (now, hits[:5])

            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            obs = format_search_hits_text(hits[:5], voice_mode=voice_mode)
            return obs, bool(hits), {
                "ms": ms,
                "queries": q_list,
                "hit_count": len(hits),
                "weather_city": wx_city,
                "cached": False,
            }

        if name == "web_fetch":
            url = str(args.get("url") or "").strip()
            if not url:
                return "url must be a non-empty HTTP(S) URL", False, {"ms": 0.0}
            ukey = url.split("#", 1)[0].casefold()
            with self._lock:
                u_entry = self._url_cache.get(ukey)
                if u_entry and (now - u_entry[0]) < self._ttl_seconds and len(u_entry[1]) >= 300:
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    return format_fetch_output_text(url, u_entry[1][:4500]), True, {
                        "ms": ms,
                        "url": url,
                        "cached": True,
                    }

            if self._ds_provider is not None and now >= self._ds_disabled_until:
                try:
                    fetched = self._ds_provider.fetch_url(url)
                    if fetched and fetched[1].strip():
                        body = fetched[1].strip()
                        with self._lock:
                            self._url_cache[ukey] = (now, body)
                        ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        return format_fetch_output_text(url, body[:4500]), True, {
                            "ms": ms,
                            "url": url,
                            "cached": False,
                        }
                except Exception as exc:
                    if "402" in str(exc) or "Insufficient Balance" in str(exc):
                        self._ds_disabled_until = now + 300.0

            # Direct HTTP fallback fetch (keyless, clean HTML -> text extraction)
            try:
                r = requests.get(
                    url,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                            "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
                        ),
                        "Accept-Language": "zh-CN,zh;q=0.9",
                    },
                    timeout=8.0,
                )
                if r.status_code == 200 and r.text:
                    r.encoding = r.apparent_encoding or "utf-8"
                    body = _clean_html_text(r.text, max_chars=4500)
                    if len(body) >= 120:
                        with self._lock:
                            self._url_cache[ukey] = (now, body)
                        ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        return format_fetch_output_text(url, body), True, {
                            "ms": ms,
                            "url": url,
                            "cached": False,
                            "direct_http": True,
                        }
            except Exception:
                pass

            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return f"HTTP fetch failed for {url}", False, {"ms": ms, "url": url}

        return f"Unknown tool '{name}'. Available tools: web_search, web_fetch.", False, {"ms": 0.0}

    def close(self) -> None:
        self._pool.shutdown(wait=False)
