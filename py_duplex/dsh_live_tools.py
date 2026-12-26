"""Live Web Tool Executor for unified DSH Voice + Search Agent.

Supports:
1. Primary: `RWKV-SearchReader`'s `DeepSeekSearchProvider` (`/v1/tools/search` & `/v1/tools/fetch`)
   when a funded DeepSeek API key is available.
2. Live Weather: Open-Meteo real-time & 3-day forecasts (free, unlimited, 10-min TTL cached).
3. Resilient Keyless Fallback: When DeepSeek Search is unavailable / HTTP 402, falls back to
   Baidu Baike / direct HTTP BeautifulSoup `web_fetch` + clean Bing CN search so deployed
   servers never hard-fail.
4. Bounded LRU + TTL in-memory caching (max 256 entries, <= 4500 chars, default 600s) with strict
   SSRF public-IP validation and 512 KiB streaming download caps.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import html as html_lib
import ipaddress
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time
from typing import Any, TypeVar
import urllib.parse

import requests

ROOT = Path(__file__).resolve().parents[1]
_SEARCH_READER_ENV = (os.environ.get("RWKV_SEARCH_READER_SRC") or "").strip()
if _SEARCH_READER_ENV:
    _SEARCH_READER_SRC = Path(_SEARCH_READER_ENV).expanduser()
    if _SEARCH_READER_SRC.exists() and str(_SEARCH_READER_SRC) not in sys.path:
        sys.path.insert(0, str(_SEARCH_READER_SRC))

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

MAX_CACHE_SIZE = 256
MAX_CACHED_CHARS = 4500
MAX_FETCH_BYTES = 512 * 1024  # 512 KiB
FETCH_CONNECT_READ_TIMEOUT = (4.0, 6.0)
FETCH_WALL_DEADLINE_SEC = 8.0
MAX_REDIRECT_HOPS = 3
ALLOWED_EXACT_CONTENT_TYPES = frozenset(
    {
        "application/json",
        "application/xhtml+xml",
        "application/xml",
    }
)
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_CHARSET_RE = re.compile(r"charset=([A-Za-z0-9._-]+)", re.IGNORECASE)
_META_CHARSET_RE = re.compile(br"""charset=["']?\s*([A-Za-z0-9._-]+)""", re.IGNORECASE)

_T = TypeVar("_T")


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        if _is_disallowed_ip(ip.ipv4_mapped):
            return True
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET:
        return True
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


def _validate_public_http_url(url: str) -> str:
    """Validates `url` is public HTTP(S) and every resolved DNS A/AAAA record is globally routable."""
    clean_url = str(url or "").strip()
    if not clean_url:
        raise ValueError("URL must not be empty")
    parsed = urllib.parse.urlsplit(clean_url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Disallowed URL scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("Credentials in URL are not allowed")
    host = (parsed.hostname or "").strip()
    if not host:
        raise ValueError("URL must include a non-empty hostname")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError(f"Invalid URL port: {exc}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"URL port out of range: {port}")

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"DNS resolution failed for {host!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"No DNS records resolved for {host!r}")

    for _family, _socktype, _proto, _canon, sockaddr in infos:
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise ValueError(f"Invalid resolved IP {raw_ip!r}") from exc
        if _is_disallowed_ip(ip_obj):
            raise ValueError(f"Blocked non-public IP address {ip_obj} for host {host!r}")

    return clean_url


def _is_allowed_content_type(content_type_header: str) -> bool:
    mime = (content_type_header or "").split(";", 1)[0].strip().lower()
    return mime.startswith("text/") or mime in ALLOWED_EXACT_CONTENT_TYPES


def _decode_http_bytes(raw_bytes: bytes, content_type_header: str) -> str:
    candidates: list[str] = []
    m_hdr = _CHARSET_RE.search(content_type_header or "")
    if m_hdr:
        candidates.append(m_hdr.group(1))
    candidates.append("utf-8")
    m_meta = _META_CHARSET_RE.search(raw_bytes[:4096])
    if m_meta:
        try:
            candidates.append(m_meta.group(1).decode("ascii", errors="ignore"))
        except Exception:
            pass
    candidates.append("gb18030")
    seen: set[str] = set()
    for enc in candidates:
        norm = enc.strip().lower()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        try:
            return raw_bytes.decode(norm)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _fetch_public_http_content(
    url: str,
    *,
    params: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    max_bytes: int = MAX_FETCH_BYTES,
    wall_deadline_s: float = FETCH_WALL_DEADLINE_SEC,
) -> tuple[str, str, str]:
    """Fetches a public HTTP(S) URL with SSRF validation on every redirect hop and a 512 KiB stream cap."""
    deadline = time.monotonic() + wall_deadline_s
    cur_url = _validate_public_http_url(url)
    if params:
        parts = list(urllib.parse.urlsplit(cur_url))
        merged_q = urllib.parse.parse_qsl(parts[3], keep_blank_values=True) + list(params.items())
        parts[3] = urllib.parse.urlencode(merged_q)
        cur_url = _validate_public_http_url(urllib.parse.urlunsplit(parts))

    req_headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml,application/json;q=0.9,text/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9",
    }
    if headers:
        req_headers.update(headers)

    for hop in range(MAX_REDIRECT_HOPS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            raise TimeoutError("HTTP fetch wall-clock deadline exceeded")
        timeout = (
            min(FETCH_CONNECT_READ_TIMEOUT[0], remaining),
            min(FETCH_CONNECT_READ_TIMEOUT[1], remaining),
        )
        with requests.get(
            cur_url,
            headers=req_headers,
            timeout=timeout,
            allow_redirects=False,
            stream=True,
        ) as resp:
            if resp.status_code in {301, 302, 303, 307, 308}:
                if hop >= MAX_REDIRECT_HOPS:
                    raise ValueError(f"Exceeded max redirects ({MAX_REDIRECT_HOPS})")
                location = (resp.headers.get("Location") or "").strip()
                if not location:
                    raise ValueError("Redirect missing Location header")
                next_url = urllib.parse.urljoin(cur_url, location)
                cur_url = _validate_public_http_url(next_url)
                continue

            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}")

            ctype = (resp.headers.get("Content-Type") or "").strip()
            if not _is_allowed_content_type(ctype):
                raise ValueError(f"Unsupported Content-Type: {ctype or 'missing'}")

            buf = bytearray()
            for chunk in resp.iter_content(chunk_size=16384):
                if time.monotonic() > deadline:
                    raise TimeoutError("HTTP stream exceeded wall-clock deadline")
                if not chunk:
                    continue
                room = max_bytes - len(buf)
                if room <= 0:
                    break
                if len(chunk) >= room:
                    buf.extend(chunk[:room])
                    break
                buf.extend(chunk)

            decoded = _decode_http_bytes(bytes(buf), ctype)
            return cur_url, decoded, ctype

    raise ValueError("Redirect loop failed")


def _clean_html_text(raw_html: str, max_chars: int = MAX_CACHED_CHARS) -> str:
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
        _final_url, html_text, _ctype = _fetch_public_http_content(
            "https://cn.bing.com/search",
            params={"q": query, "mkt": "zh-CN", "setlang": "zh-Hans"},
            max_bytes=MAX_FETCH_BYTES,
            wall_deadline_s=FETCH_WALL_DEADLINE_SEC,
        )
        blocks = re.findall(r'<li class="b_algo"[^>]*>(.*?)</li>', html_text, flags=re.S)
        for b in blocks[: max_results + 2]:
            m_a = re.search(r'<h2[^>]*>.*?<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', b, flags=re.S)
            m_p = re.search(r"<p[^>]*>(.*?)</p>", b, flags=re.S)
            if not m_a:
                continue
            url = html_lib.unescape(m_a.group(1)).strip()
            title = html_lib.unescape(re.sub(r"<[^>]+>", "", m_a.group(2))).strip()[:300]
            snippet = (
                html_lib.unescape(re.sub(r"<[^>]+>", "", m_p.group(1))).strip()[:800] if m_p else ""
            )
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
                    content=content[:MAX_CACHED_CHARS],
                    content_markdown=content[:MAX_CACHED_CHARS],
                    published_date=str(item.get("date") or item.get("published_date") or "").strip()[:80],
                )
            )
            if len(out) >= max_results:
                break
        return out

    def fetch_url(self, url: str) -> tuple[str, str]:
        _validate_public_http_url(url)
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
        return title, body[:MAX_CACHED_CHARS]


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
                    if line.startswith("export ") or line.startswith("export\t"):
                        line = line[6:].strip()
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

    def __init__(
        self,
        max_workers: int = 4,
        ttl_seconds: float = 600.0,
        max_cache_size: int = MAX_CACHE_SIZE,
    ) -> None:
        self._load_local_env()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dsh-tool")
        self._ttl_seconds = float(ttl_seconds)
        self._max_cache_size = max(1, int(max_cache_size))
        self._lock = threading.Lock()
        self._ds_provider: Any = None
        self._ds_disabled_until: float = 0.0
        self._url_cache: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._search_cache: OrderedDict[str, tuple[float, list[dict[str, str]]]] = OrderedDict()
        self._weather_cache: OrderedDict[str, tuple[float, str]] = OrderedDict()
        # Prefer explicit process env or local repo .env.local before optional RWKV-SearchReader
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

    def _cache_get_locked(
        self, cache: OrderedDict[str, tuple[float, _T]], key: str, now: float
    ) -> _T | None:
        entry = cache.get(key)
        if entry is None:
            return None
        if (now - entry[0]) < self._ttl_seconds:
            cache.move_to_end(key)
            return entry[1]
        del cache[key]
        return None

    def _cache_put_locked(
        self, cache: OrderedDict[str, tuple[float, _T]], key: str, now: float, val: _T
    ) -> None:
        if key in cache:
            cache.move_to_end(key)
        cache[key] = (now, val)
        while len(cache) > self._max_cache_size:
            cache.popitem(last=False)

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
            cached = self._cache_get_locked(self._weather_cache, day_key, now)
            if cached is not None:
                return cached
        txt = (_fetch_weather(city) or "")[:MAX_CACHED_CHARS]
        if txt:
            with self._lock:
                self._cache_put_locked(self._weather_cache, day_key, now, txt)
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

    @staticmethod
    def _truncate_hits(hits: list[dict[str, str]]) -> list[dict[str, str]]:
        trimmed: list[dict[str, str]] = []
        budget = MAX_CACHED_CHARS
        for h in hits[:5]:
            title = str(h.get("title") or "")[:300]
            url = str(h.get("url") or "")[:500]
            pub = str(h.get("published_date") or "")[:80]
            snip_cap = max(0, min(800, budget))
            snippet = str(h.get("snippet") or "")[:snip_cap]
            budget = max(0, budget - len(title) - len(snippet))
            trimmed.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "published_date": pub,
                }
            )
        return trimmed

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
            raw_queries = args.get("queries") if isinstance(args, dict) else None
            if isinstance(raw_queries, str):
                raw_queries = [raw_queries]
            q_list = [
                str(x).strip()
                for x in (raw_queries if isinstance(raw_queries, list) else [])
                if str(x).strip()
            ][:4]
            if not q_list and ori_question.strip():
                q_list = [ori_question.strip()[:64]]
            if not q_list:
                return "queries must contain at least one query", False, {"ms": 0.0}

            wx_city = self._detect_weather_city(q_list, ori_question)
            cache_key = self._build_search_cache_key(q_list, wx_city, ori_question)
            with self._lock:
                cached_hits = self._cache_get_locked(self._search_cache, cache_key, now)
                if cached_hits is not None:
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    obs = format_search_hits_text(cached_hits[:5], voice_mode=voice_mode)
                    return obs, bool(cached_hits), {
                        "ms": ms,
                        "queries": q_list,
                        "hit_count": len(cached_hits),
                        "weather_city": wx_city,
                        "cached": True,
                    }

            hits: list[dict[str, str]] = []
            seen_urls: set[str] = set()
            pure_weather = bool(wx_city) and all(WEATHER_QUERY_RE.search(q) for q in q_list)
            wx_fut = self._pool.submit(self._get_weather_cached, wx_city) if wx_city else None

            if pure_weather and wx_fut is not None:
                try:
                    wx_txt = wx_fut.result(timeout=5.0)
                    if wx_txt:
                        hits.append(
                            {
                                "title": f"{wx_city}实时天气与明日预报 (Open-Meteo)",
                                "url": f"https://open-meteo.com/forecast?city={urllib.parse.quote(wx_city)}",
                                "snippet": wx_txt[:MAX_CACHED_CHARS],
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
                            body = (h.content_markdown or h.content or "").strip()[:MAX_CACHED_CHARS]
                            if h.url and len(body) >= 300:
                                with self._lock:
                                    self._cache_put_locked(self._url_cache, ukey, now, body)
                            hits.append(
                                {
                                    "title": (h.title or "")[:300],
                                    "url": h.url or "",
                                    "snippet": (h.snippet or body[:400]).strip()[:800],
                                    "published_date": (h.published_date or "")[:80],
                                }
                            )
                except Exception as exc:
                    if "402" in str(exc) or "Insufficient Balance" in str(exc):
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
                                "snippet": wx_txt[:MAX_CACHED_CHARS],
                            },
                        )
                except Exception:
                    pass

            if not hits:
                fb = _fetch_web_knowledge(q_list[0])
                if fb:
                    hits.append(
                        {
                            "title": q_list[0][:300],
                            "url": "https://baike.baidu.com/",
                            "snippet": fb[:MAX_CACHED_CHARS],
                        }
                    )
                for bh in _bing_cn_fallback_search(q_list[0], max_results=4):
                    ukey = bh["url"].split("#", 1)[0].casefold()
                    if ukey not in seen_urls:
                        seen_urls.add(ukey)
                        hits.append(bh)

            if hits:
                stored_hits = self._truncate_hits(hits)
                with self._lock:
                    self._cache_put_locked(self._search_cache, cache_key, now, stored_hits)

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
            url = str((args.get("url") if isinstance(args, dict) else "") or "").strip()
            if not url:
                return "url must be a non-empty HTTP(S) URL", False, {"ms": 0.0}
            try:
                url = _validate_public_http_url(url)
            except ValueError as exc:
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return f"Blocked or invalid URL ({exc})", False, {
                    "ms": ms,
                    "url": url,
                    "blocked": True,
                }

            ukey = url.split("#", 1)[0].casefold()
            with self._lock:
                cached_body = self._cache_get_locked(self._url_cache, ukey, now)
                if cached_body is not None and len(cached_body) >= 120:
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    return format_fetch_output_text(url, cached_body[:MAX_CACHED_CHARS]), True, {
                        "ms": ms,
                        "url": url,
                        "cached": True,
                    }

            if self._ds_provider is not None and now >= self._ds_disabled_until:
                try:
                    fetched = self._ds_provider.fetch_url(url)
                    if fetched and fetched[1].strip():
                        body = fetched[1].strip()[:MAX_CACHED_CHARS]
                        with self._lock:
                            self._cache_put_locked(self._url_cache, ukey, now, body)
                        ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        return format_fetch_output_text(url, body), True, {
                            "ms": ms,
                            "url": url,
                            "cached": False,
                        }
                except Exception as exc:
                    if "402" in str(exc) or "Insufficient Balance" in str(exc):
                        self._ds_disabled_until = now + 300.0

            # Direct HTTP fallback fetch (SSRF-validated per redirect hop, 512 KiB stream cap)
            try:
                final_url, raw_text, ctype = _fetch_public_http_content(
                    url,
                    max_bytes=MAX_FETCH_BYTES,
                    wall_deadline_s=FETCH_WALL_DEADLINE_SEC,
                )
                mime = (ctype or "").split(";", 1)[0].strip().lower()
                if mime == "application/json":
                    body = raw_text.strip()[:MAX_CACHED_CHARS]
                else:
                    body = _clean_html_text(raw_text, max_chars=MAX_CACHED_CHARS)
                if len(body) >= 120:
                    with self._lock:
                        self._cache_put_locked(self._url_cache, ukey, now, body)
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    return format_fetch_output_text(final_url, body), True, {
                        "ms": ms,
                        "url": final_url,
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
