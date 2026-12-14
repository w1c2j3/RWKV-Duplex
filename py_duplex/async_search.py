"""Weather and web lookup fallbacks used by the V3 tool executor."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

WMO_ZH = {
    0: "晴",
    1: "大部晴朗",
    2: "多云",
    3: "阴天",
    45: "有雾",
    48: "冻雾",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "浓毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "阵雨",
    81: "中阵雨",
    82: "强阵雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴冰雹",
    99: "强雷阵雨伴冰雹",
}

COMMON_CITIES = (
    "北京", "上海", "广州", "深圳", "杭州", "成都", "重庆", "武汉", "南京", "西安",
    "苏州", "天津", "长沙", "郑州", "青岛", "沈阳", "大连", "哈尔滨", "长春", "济南",
    "厦门", "福州", "合肥", "昆明", "贵阳", "南宁", "海口", "三亚", "拉萨", "乌鲁木齐",
    "兰州", "西宁", "银川", "呼和浩特", "太原", "石家庄", "香港", "澳门", "台北",
    "东京", "大阪", "首尔", "新加坡", "伦敦", "纽约", "巴黎", "悉尼", "洛杉矶", "旧金山",
)

# Direct WGS-84 coordinates cache so live Open-Meteo skips the geocoding hop (~2-3s faster!)
CITY_COORDS = {
    "北京": (39.9075, 116.3972), "上海": (31.2222, 121.4581), "广州": (23.1167, 113.2500),
    "深圳": (22.5455, 114.0683), "杭州": (30.2936, 120.1614), "成都": (30.6667, 104.0667),
    "重庆": (29.5628, 106.5528), "武汉": (30.5833, 114.2667), "南京": (32.0617, 118.7778),
    "西安": (34.2583, 108.9286), "苏州": (31.3041, 120.5954), "天津": (39.1422, 117.1767),
    "长沙": (28.1987, 112.9709), "青岛": (36.0649, 120.3804), "厦门": (24.4798, 118.0819),
    "哈尔滨": (45.7500, 126.6500), "昆明": (25.0389, 102.7183), "三亚": (18.2431, 109.5050),
    "香港": (22.2783, 114.1747), "台北": (25.0478, 121.5319), "东京": (35.6895, 139.6917),
}

def _http_get_json(url: str, timeout: float = 4.5) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "RWKV-SpeechChat-Duplex/2.0 (+https://github.com/RWKV-Vibe/rwkv_lightning)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _fetch_weather(city: str) -> str:
    if city in CITY_COORDS:
        lat, lon = CITY_COORDS[city]
        cname = city
    else:
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?name="
            + urllib.parse.quote(city)
            + "&count=1&language=zh&format=json"
        )
        geo_data = _http_get_json(geo_url, timeout=4.5)
        results = geo_data.get("results") or []
        if not results:
            return f"未查到{city}的天气坐标信息。"
        g = results[0]
        lat, lon = g["latitude"], g["longitude"]
        cname = g.get("name", city)
    w_url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m"
        "&daily=temperature_2m_max,temperature_2m_min,weather_code,wind_speed_10m_max"
        "&timezone=Asia/Shanghai&forecast_days=3"
    )
    wx = _http_get_json(w_url, timeout=4.5)
    cur = wx.get("current", {})
    daily = wx.get("daily", {})
    c_code = WMO_ZH.get(int(cur.get("weather_code", 0)), "多云")
    c_temp = cur.get("temperature_2m", "?")
    c_app = cur.get("apparent_temperature", "?")
    c_wind = cur.get("wind_speed_10m", "?")

    parts = [
        f"{cname}当前天气：{c_code}，气温 {c_temp}°C（体感 {c_app}°C），风速 {c_wind} km/h。"
    ]
    times = daily.get("time") or []
    mins = daily.get("temperature_2m_min") or []
    maxs = daily.get("temperature_2m_max") or []
    codes = daily.get("weather_code") or []
    if len(times) >= 2:
        t_code = WMO_ZH.get(int(codes[1]), "多云")
        parts.append(f"明天（{times[1]}）：{t_code}，最低 {mins[1]}°C，最高 {maxs[1]}°C。")
    if len(times) >= 3:
        d2_code = WMO_ZH.get(int(codes[2]), "多云")
        parts.append(f"后天（{times[2]}）：{d2_code}，{mins[2]}°C 到 {maxs[2]}°C。")
    return "".join(parts)


def _extract_search_query(query: str) -> str:
    # Handle punctuation-free streaming ASR cleanly by stopping on spoken clause boundaries!
    m = re.search(
        r"(?:查一下|搜一下|搜索一下|搜索|介绍一下|什么是|谁是|查询|了解一下)(.+)",
        query,
    )
    q = m.group(1) if m else re.sub(
        r"(帮我|顺便|请|麻烦|查一下|搜一下|搜索|联网|介绍一下|告诉我|什么是|谁是)",
        "",
        query,
    )
    q = re.split(
        r"[，。？！,?!；;]|(?:看看|看下|看一看|有什么|怎么样|好不好|值不值得|是不是|在哪里|在哪儿|离|怎么去|好不好玩|什么时候|大概|顺便|或者|还有)",
        q,
        maxsplit=1,
    )[0]
    q = re.sub(r"(?:吧|呀|呢|啊|吗|的)$", "", q).strip(" ，。？！?!：:")
    return q or query.strip()


_GENERIC_SUFFIX_RE = re.compile(r"(?:博物馆|纪念馆|美术馆|图书馆|公园|景区|风景区|广场|大学|学院|医院|公司|集团|机场|火车站|酒店|中心)$")


def _title_overlaps(query: str, title: str) -> bool:
    core_q = _GENERIC_SUFFIX_RE.sub("", query).strip() or query
    core_t = _GENERIC_SUFFIX_RE.sub("", title).strip() or title
    q_chars = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", core_q.lower()))
    t_chars = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", core_t.lower()))
    if not q_chars or not t_chars:
        return False
    return len(q_chars & t_chars) >= min(2, len(q_chars))


def _fetch_web_knowledge(query: str) -> str:
    q = _extract_search_query(query)
    snippets = []

    # 1. Fast Baidu Baike live OpenAPI (~180ms in CN, clean Simplified Chinese summary)
    try:
        bk_url = (
            "https://baike.baidu.com/api/openapi/BaikeLemmaCardApi?scope=103&format=json&appid=379020&bk_key="
            + urllib.parse.quote(q)
            + "&bk_length=260"
        )
        bk = _http_get_json(bk_url, timeout=3.0)
        ab = (bk.get("abstract") or "").strip().replace("\n", " ")
        title = (bk.get("title") or q).strip()
        if ab and _title_overlaps(q, title):
            snippets.append(f"百度百科[{title}]：{ab[:220]}")
    except Exception:
        pass

    # 2. Wikipedia zh live API fallback (require title overlap so garbage off-topic hits are never returned!)
    if not snippets:
        try:
            s_url = (
                "https://zh.wikipedia.org/w/api.php?action=query&list=search&srsearch="
                + urllib.parse.quote(q)
                + "&utf8=1&format=json&srlimit=3"
            )
            s_res = _http_get_json(s_url, timeout=4.5).get("query", {}).get("search", [])
            top_title = ""
            for cand in s_res:
                cand_title = cand.get("title", "")
                if _title_overlaps(q, cand_title):
                    top_title = cand_title
                    break
            if top_title:
                ex_url = (
                    "https://zh.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1"
                    "&explaintext=1&exsentences=3&titles="
                    + urllib.parse.quote(top_title)
                    + "&utf8=1&format=json"
                )
                pages = _http_get_json(ex_url, timeout=4.5).get("query", {}).get("pages", {})
                for p in pages.values():
                    ext = (p.get("extract") or "").strip().replace("\n", " ")
                    if ext:
                        snippets.append(f"维基百科[{top_title}]：{ext[:220]}")
                        break
        except Exception:
            pass

    # 2. DuckDuckGo Instant Answer fallback
    if not snippets:
        try:
            ddg_url = (
                "https://api.duckduckgo.com/?q="
                + urllib.parse.quote(q)
                + "&format=json&no_html=1&skip_disambig=1"
            )
            ddg = _http_get_json(ddg_url, timeout=4.0)
            abs_txt = (ddg.get("AbstractText") or "").strip()
            if abs_txt:
                snippets.append(f"网络检索：{abs_txt[:220]}")
            else:
                for rt in ddg.get("RelatedTopics") or []:
                    if isinstance(rt, dict) and rt.get("Text"):
                        snippets.append(f"网络检索：{rt['Text'][:200]}")
                        break
        except Exception:
            pass

    if not snippets:
        return f"联网检索“{q}”暂未返回直接摘要，请结合自身知识坦诚回答。"
    return " ".join(snippets)
