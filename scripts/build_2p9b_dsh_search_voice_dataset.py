#!/usr/bin/env python3
"""Build `dsh-2p9b-search-voice-v1` (strict C++ `rwkv_nora_tune_dp` segments format)
and strict zero-leakage `eval_holdout_100.jsonl` for the unified 2.9B Web-Search + Voice model.

Sources:
  1. `RWKV-Agent-Lab/rwkv-agent-data/seeds/base/harbor-3658.parquet` (963 pure-web + direct seeds):
     - Holds out 100 unseen tasks (`eval_holdout_100.jsonl`) BEFORE building training rows.
     - Uses offline `web_json` (`fallback` + `pages`) for `外部信息-真实搜索`.
     - Queries live DeepSeek Search API (`RWKV-SearchReader`) for real search results on non-heldout
       `外部信息-搜索-*` tasks, grounded against verified `solution_json` replies.
     - Uses all non-heldout `直接回答-*` tasks (direct knowledge, casual chat, honest refusal).
  2. Verified pure-web DSH trajectories from `dsh-searchreader-native-v1` and `dsh-longctx-unfolded-v1`:
     - Drops ALL 8-tool / coding / bash / file-edit trajectories and strips stale CWD mentions.
  3. Live-evidence Voice Spoken Mode trajectories (`DSH_VOICE_WEB_SYSTEM_HEAD`):
     - Live Open-Meteo weather across 24 cities (excluding Chengdu -> OOD voice test!).
     - Live DeepSeek Search across Chinese landmarks/museums/travel/tech (excluding Sanxingdui/Chengdu -> OOD!).
     - Spoken-adapted non-heldout `harbor-3658` Chinese web-search + direct-chat + refusal turns.
     - Multi-turn spoken conversations, topic-switch barge-ins, and zero-loop concise `<think>`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SEARCH_READER_SRC = Path("/home/chase/GitHub/RWKV-SearchReader/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SEARCH_READER_SRC))

from py_duplex.dsh_voice_protocol import (  # noqa: E402
    POST_TOOL_REMINDER_THINK,
    POST_TOOL_REMINDER_VOICE,
    clean_chat_text,
    dsh_record_tool_call,
    dsh_tool_response,
    format_fetch_output_text,
    format_search_hits_text,
    render_dsh_prompt,
    render_dsh_system_prompt,
    render_dsh_voice_system_prompt,
)
from rwkv_search_reader.config import get_settings  # noqa: E402
from rwkv_search_reader.epoch_compress import estimate_rwkv_tokens  # noqa: E402
from rwkv_search_reader.search import DeepSeekSearchProvider  # noqa: E402

LOCAL_TOOLS = ("bash", "read", "read_file", "write", "write_file", "edit", "edit_file", "glob", "grep")
STALE_LOCAL_RE = re.compile(
    r"working directory|modify files|file sandbox|workspace-write|file policy|"
    r"\b(?:bash|read_file|write_file|edit_file|glob|grep|/home/user/project)\b",
    re.IGNORECASE,
)
URL_RE = re.compile(r"https?://[^\s)\]>\"'，。；！？]+")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^)]+\)")
WMO_ZH = {
    0: "晴朗", 1: "大致晴朗", 2: "多云", 3: "阴天",
    45: "有雾", 48: "雾凇", 51: "小毛毛雨", 53: "毛毛雨", 55: "浓毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨", 71: "小雪", 73: "中雪", 75: "大雪",
    80: "阵雨", 81: "中阵雨", 82: "强阵雨", 95: "雷阵雨",
}

# 24 cities (deliberately excluding 成都 so our Chengdu/Sanxingdui voice test stays 100% OOD!)
WEATHER_CITIES: list[tuple[str, float, float]] = [
    ("北京", 39.9042, 116.4074),
    ("上海", 31.2304, 121.4737),
    ("广州", 23.1291, 113.2644),
    ("深圳", 22.5431, 114.0579),
    ("杭州", 30.2741, 120.1551),
    ("重庆", 29.5630, 106.5516),
    ("西安", 34.3416, 108.9398),
    ("南京", 32.0603, 118.7969),
    ("武汉", 30.5928, 114.3055),
    ("苏州", 31.2989, 120.5853),
    ("厦门", 24.4798, 118.0894),
    ("青岛", 36.0671, 120.3826),
    ("大连", 38.9140, 121.6147),
    ("哈尔滨", 45.8038, 126.5349),
    ("昆明", 25.0389, 102.7183),
    ("三亚", 18.2528, 109.5119),
    ("长沙", 28.2282, 112.9388),
    ("郑州", 34.7466, 113.6253),
    ("天津", 39.3434, 117.3616),
    ("沈阳", 41.8057, 123.4315),
    ("东京", 35.6762, 139.6503),
    ("首尔", 37.5665, 126.9780),
    ("新加坡", 1.3521, 103.8198),
    ("伦敦", 51.5074, -0.1278),
]

# Diverse Chinese voice knowledge / landmark / travel questions (excluding 成都 & 三星堆!)
SPOKEN_SEARCH_QUESTIONS: list[tuple[str, list[str], str]] = [
    ("帮我查一下北京故宫博物院平时几点开门，周一闭馆吗？", ["故宫博物院 开放时间 周一闭馆"], "认真"),
    ("西安兵马俑博物馆离西安市区远不远，大概怎么过去？", ["秦始皇帝陵博物院 兵马俑 距离西安市区 交通"], "自然"),
    ("重庆洪崖洞晚上一般几点亮灯，几点关灯啊？", ["重庆 洪崖洞 亮灯时间 关灯时间"], "轻松"),
    ("敦煌莫高窟参观需要提前预约门票吗，怎么预约？", ["敦煌莫高窟 门票 预约 提前几天"], "认真"),
    ("苏州拙政园平时开放到几点，逛一圈大概需要多久？", ["苏州拙政园 开放时间 游览时间"], "自然"),
    ("上海迪士尼乐园一般几点开门，烟花秀通常是几点？", ["上海迪士尼 开放时间 烟花时间"], "轻松"),
    ("北京环球影城坐地铁几号线可以直达啊？", ["北京环球影城 地铁 几号线"], "自然"),
    ("厦门鼓浪屿坐轮渡一般从哪个码头出发，要提前买票吗？", ["鼓浪屿 轮渡 码头 提前买票"], "认真"),
    ("南京博物院周一开门吗，需要提前预约吗？", ["南京博物院 开放时间 预约 周一"], "认真"),
    ("陕西历史博物馆怎么预约门票，周一闭馆吗？", ["陕西历史博物馆 门票 预约 开放时间"], "认真"),
    ("中国国家博物馆在北京哪儿，去参观要带身份证吗？", ["中国国家博物馆 地址 预约 身份证"], "自然"),
    ("杭州西湖断桥和雷峰塔隔得远不远，雷峰塔门票多少钱？", ["杭州 雷峰塔 门票 开放时间 西湖断桥距离"], "自然"),
    ("长沙橘子洲头小火车怎么收费，晚上开不开？", ["长沙橘子洲 观光车 收费 开放时间"], "轻松"),
    ("武汉黄鹤楼晚上有灯光秀吗，门票大概多少钱？", ["武汉黄鹤楼 夜游 灯光秀 门票"], "轻松"),
    ("西安大唐不夜城一般晚上几点最热闹，要不要门票？", ["西安 大唐不夜城 门票 演出时间"], "轻松"),
    ("安徽黄山风景区平时门票多少钱，索道怎么坐？", ["黄山风景区 门票 索道 价格"], "认真"),
    ("山东泰山夜爬一般从哪个入口上山，大概爬几个小时？", ["泰山 夜爬 入口 红门 爬山时间"], "自然"),
    ("北京颐和园旺季和淡季开放时间有什么区别？", ["颐和园 旺季 淡季 开放时间"], "认真"),
    ("上海外滩的景观灯晚上一般几点亮，几点熄灯？", ["上海外滩 亮灯时间 熄灯时间"], "轻松"),
    ("广州塔小蛮腰观光层开放到晚上几点啊？", ["广州塔 开放时间 观光层"], "自然"),
    ("青岛栈桥和八大关离得近吗，这两个地方收不收门票？", ["青岛 栈桥 八大关 门票 距离"], "轻松"),
    ("北京天坛公园的祈年殿周一开放吗？", ["北京天坛 祈年殿 周一 开放时间"], "认真"),
    ("哈尔滨冰雪大世界一般每年几月份开园啊？", ["哈尔滨冰雪大世界 开园时间 月份"], "轻松"),
    ("大理洱海骑行一圈大概有多少公里，租电动车方便吗？", ["大理洱海 一圈 多少公里 租车"], "轻松"),
    ("丽江玉龙雪山海拔有多高，去的话要注意什么？", ["玉龙雪山 海拔 高原反应 注意事项"], "关切"),
    ("杭州灵隐寺和飞来峰门票是分开买的吗？", ["灵隐寺 飞来峰 门票 分开"], "认真"),
    ("上海博物馆东馆在浦东哪里，周一还是周二闭馆？", ["上海博物馆东馆 地址 闭馆日"], "认真"),
    ("洛阳龙门石窟晚上亮灯吗，夜游值不值得去？", ["洛阳 龙门石窟 亮灯时间 夜游"], "轻松"),
    ("桂林漓江坐游船一般从哪儿到哪儿，要坐多久？", ["桂林漓江 游船 路线 时长"], "自然"),
    ("张家界国家森林公园的门票有效期是几天啊？", ["张家界国家森林公园 门票 有效期 几天"], "认真"),
    ("帮我搜一下高铁票现在最多可以提前几天买？", ["铁路12306 高铁票 提前几天 预售期"], "认真"),
    ("国内坐飞机随身带的充电宝容量上限是多少？", ["民航 充电宝 容量 限制 额定能量"], "认真"),
    ("顺便查一下现在人民币兑日元大概是多少汇率？", ["今日 人民币 兑 日元 汇率"], "自然"),
    ("查一下现在国际金价或者国内足金大概多少钱一克了？", ["今日 国际金价 国内金价 每克"], "自然"),
    ("《崩坏：星穹铁道》最近一次版本更新是什么时候，叫什么主题？", ["崩坏星穹铁道 最新版本 更新时间 主题 2026"], "轻松"),
    ("《原神》现在最新的版本是哪一版啊？", ["原神 最新版本 版本号 主题 2026"], "轻松"),
    ("帮我查一下最近热门的国产动画电影或者院线新片有什么？", ["2026 近期 热门 电影 院线 票房"], "轻松"),
    ("Rust 语言现在最新稳定版本是多少了？", ["Rust latest stable release version 2026"], "认真"),
    ("Node.js 目前推荐的 LTS 长期支持版本是哪个？", ["Node.js current LTS version 2026"], "认真"),
    ("PyTorch 最新正式发布版本是多少，有什么新特性？", ["PyTorch latest stable release version 2026"], "认真"),
]

# Multi-turn & single-turn direct spoken chat (NO search needed)
SPOKEN_DIRECT_DIALOGUES: list[list[tuple[str, str, str, str]]] = [
    [
        ("嗨，你好呀，我刚下班有点累，陪我随便聊聊吧。", "用户刚下班想随便聊聊天，不需要检索，直接轻松回应。", "轻松", "嗨，辛苦啦，忙了一天赶紧先歇口气吧。今天工作是不是特别耗精力，想吐槽还是听我讲点轻松的？"),
        ("也没啥大事，就是一直盯着屏幕眼睛有点酸。", "闲聊安抚，不需要联网，给一个贴心简短的建议。", "关切", "那可得让眼睛赶紧歇会儿，先别刷手机啦。去倒杯温水，顺便往窗外远处看看，闭眼敷两分钟会舒服很多。"),
    ],
    [
        ("晚上出门给朋友拍人像，街上光线有点暗，怎么拍比较自然好看？", "拍照经验分享，属于通用技巧，不需要联网检索。", "自然", "晚上拍人像最好找路灯或者橱窗这种带一点暖光的背景，让人脸微微侧向光源，皮肤质感会柔和很多。手机直接打开人像模式或者稍微拉低一点曝光，背景的灯海虚化出来就特别有氛围。"),
        ("那构图上有什么简单好用的技巧吗？", "延续上一轮摄影技巧话题，无需联网。", "轻松", "构图别太纠结，把人物放在画面偏左或者偏右三分之一的位置，头顶留一点空间就行。如果对方面对镜头有点紧张，让她边走边回头或者拿杯奶茶自然抓拍，表情会生动很多。"),
    ],
    [
        ("周末想找个城市随便逛两天放松一下，苏州和青岛你觉得怎么选？", "旅行偏好对比，主观建议不需要联网。", "自然", "这两个地方风格挺不一样的。想慢悠悠逛园林、吃点精致苏帮菜和评弹，选苏州特别舒服；要是更想吹吹海风、在海边散步喝啤酒吃海鲜，那就冲青岛，看你这会儿更想看水乡还是看海。"),
        ("我这阵子挺想看海散散心的。", "自然承接用户偏好，无需搜索。", "轻松", "那就果断选青岛呀，下午沿着海边步道慢慢溜达，吹着风看个日落，心情一下就松快了。记得带件薄防风外套，海边傍晚风还是有点凉的。"),
    ],
    [
        ("你平时没事干的时候都喜欢干嘛呀？", "角色闲聊，无需工具。", "轻松", "我平时最喜欢整理相册、挑几张好看的风景照配点小感想，偶尔也会拉着大家逛逛街吃点甜品。你周末一般喜欢宅在家里，还是出门到处转转？"),
        ("我一般喜欢宅家打游戏或者看电影。", "延续闲聊，无需工具。", "自然", "宅家多舒服呀，泡杯热茶或者来点小零食，舒舒服服窝在沙发里通关一部好游戏或者看部老电影，比到处赶行程解压多了。"),
    ],
    [
        ("帮我听听我这会儿心跳是多少，或者测一下我房间现在的温度。", "无法访问本地传感器或人体生理数据，不能联网编造，应如实说明。", "认真", "这个我真测不了呢，我连不上你身边的温度计或者心率设备。想看心率可以用运动手表或手环测一下，房间温度看看空调面板或者室内温湿度计最准。"),
    ],
    [
        ("我现在冰箱里只有鸡蛋、西红柿和一把挂面，晚饭做点什么快手又好吃？", "日常做饭建议，不需要联网。", "轻松", "这配置做一碗浓汤番茄鸡蛋面简直绝配呀。先把西红柿炒出沙再加开水煮开，卧个荷包蛋或者淋蛋花，下面条煮熟撒点葱花，十分钟就能吃上热乎的。"),
    ],
    [
        ("最近晚上老是熬夜睡不着，有没有什么靠谱又不玄学的办法？", "日常作息建议，无需联网。", "关切", "最管用的还是睡前半小时把手机放到够不着的地方，把屋里灯光调暗一点。要是躺下满脑子停不下来，可以试试慢慢深呼吸，吸四秒呼六秒，重复几轮身体就会慢慢放松下来。"),
    ],
    [
        ("帮我给刚养的一只橘猫起几个顺口点的中文名字吧。", "创意起名，无需联网。", "轻松", "橘猫的话叫橘子、蛋黄、奶盖、年糕都挺可爱的，听着就圆滚滚的。要是它特别能吃或者性格憨憨的，叫汤圆或者胖虎也特别贴脸。"),
    ],
    [
        ("谢谢你啦，今天聊得挺开心的，那我先去忙了。", "礼貌道别，无需工具。", "轻松", "不客气呀，能帮上忙我也挺开心的。你先忙你的，有空或者想查什么东西了随时喊我就行，拜拜。"),
    ],
    [
        ("帮我看看我电脑桌面刚才新建的那个文档写了什么内容。", "无权读取用户本地私密电脑文件，直接诚实说明。", "认真", "我这边看不到你电脑本地的文件，也没法直接打开桌面文档。你可以把里面需要帮忙看的那段念给我听，或者贴过来，我再帮你一起整理。"),
    ],
    [
        ("解释一下为什么冬天从室外进温暖的屋子眼镜片会起雾？", "基础物理常识，无需联网检索。", "认真", "因为室外冷，镜片温度很低，一进温暖潮湿的屋里，空气里的水蒸气碰到冷镜片就会迅速液化成细密的小水珠，看起来就白茫茫一片了。进门前提前擦一点防雾液或者稍微等一两分钟镜片回温就好。"),
    ],
    [
        ("我明天要做一个五分钟的部门汇报，有点紧张怎么办？", "情绪鼓励和实用建议，无需联网。", "关切", "五分钟其实很快的，别把逐字稿背得太死，记住开头、三个核心重点和结尾就行。上台前深呼吸两下，开头第一句放慢语速讲稳了，后面自然就顺下来了。"),
    ],
    [
        ("咖啡和茶你更推荐下午提神喝哪个？", "日常建议，无需联网。", "自然", "下午如果怕晚上睡不着，喝淡一点的绿茶或乌龙茶会更温和，提神效果平稳也不容易心慌。要是实在困得眼皮打架，就在下午两点前喝半杯美式或拿铁，尽量别太晚喝就行。"),
    ],
    [
        ("你好呀，你叫什么名字，能帮我做些什么？", "自我介绍，无需联网。", "轻松", "嗨，我是三月七，平时可以陪你随便语音聊天，也能随时帮你上网查天气、搜攻略或者核对最新消息。你今天想聊点什么，或者想让我帮你查点啥？"),
    ],
]

SAMPLE_DATES = (
    "Current date: 2026-11-11 (Asia/Shanghai, UTC+08:00).",
    "Current date: 2026-11-18 (Asia/Shanghai, UTC+08:00).",
    "Current date: 2026-12-09 (Asia/Shanghai, UTC+08:00).",
)


def _norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).casefold()


def _extract_first_user_question(prompt: str) -> str:
    idx = prompt.find("\n\nUser: ")
    if idx < 0:
        if prompt.startswith("User: "):
            rest = prompt[6:]
            end = rest.find("\n\n")
            return rest[:end] if end >= 0 else rest
        return ""
    rest = prompt[idx + 8 :]
    end = rest.find("\n\n")
    return rest[:end] if end >= 0 else rest


def _make_row(seg0: str, seg1: str) -> dict[str, Any] | None:
    if not seg0 or not seg1:
        return None
    if not seg1.endswith("\n\nUser:"):
        seg1 = seg1.rstrip() + "\n\nUser:"
    return {
        "segments": [
            {"text": seg0, "train": False},
            {"text": seg1, "train": True, "end_target": 0},
            {"text": "<EOD>", "train": False},
        ]
    }


def _to_spoken_cn(text: str, max_chars: int = 165) -> str:
    """Convert a factual text answer into clean spoken Chinese (zero URLs/Markdown/brackets)."""
    t = MD_LINK_RE.sub(r"\1", text or "")
    t = URL_RE.sub("", t)
    t = re.sub(r"来源[:：]?\s*", "", t)
    t = re.sub(r"参考(?:资料|链接|来源)?[:：]?\s*", "", t)
    t = re.sub(r"\[S\d+\]|【S\d+】", "", t)
    t = re.sub(r"[*_`#>~|]", "", t)
    t = re.sub(r"[（(][^（）()]{0,36}[）)]", "", t)
    t = re.sub(r"\s*[—–-]{2,}\s*", "，", t)
    t = re.sub(r"\n+", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" ，,；;。")
    if not t:
        return ""
    # Trim to at most 3 sentences / max_chars
    sents = re.split(r"(?<=[。！？!?])", t)
    out = ""
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if out and len(out) + len(s) > max_chars:
            break
        out += s
    if not out:
        out = t[:max_chars].rstrip("，,；;")
    if out and out[-1] not in "。！？!?":
        out += "。"
    return out


def _fetch_open_meteo(city: str, lat: float, lon: float) -> dict[str, Any] | None:
    params = urlencode({
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "timezone": "auto",
        "forecast_days": 2,
    })
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    try:
        req = Request(url, headers={"User-Agent": "RWKV-SearchVoice/1.0"})
        with urlopen(req, timeout=8.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cur = data.get("current") or {}
        daily = data.get("daily") or {}
        w_cur = WMO_ZH.get(int(cur.get("weather_code", 0)), "多云")
        temp = float(cur.get("temperature_2m", 15.0))
        app = float(cur.get("apparent_temperature", temp))
        wind = float(cur.get("wind_speed_10m", 5.0))
        tmin_0 = float((daily.get("temperature_2m_min") or [temp])[0])
        tmax_0 = float((daily.get("temperature_2m_max") or [temp])[0])
        rain_0 = int((daily.get("precipitation_probability_max") or [0])[0] or 0)
        w_tmr = WMO_ZH.get(int((daily.get("weather_code") or [0, 0])[1]), "多云")
        tmin_1 = float((daily.get("temperature_2m_min") or [temp, temp])[1])
        tmax_1 = float((daily.get("temperature_2m_max") or [temp, temp])[1])
        rain_1 = int((daily.get("precipitation_probability_max") or [0, 0])[1] or 0)
        return {
            "city": city,
            "url": f"https://open-meteo.com/forecast?city={city}",
            "cur_desc": w_cur,
            "temp": temp,
            "apparent": app,
            "wind": wind,
            "tmin_0": tmin_0,
            "tmax_0": tmax_0,
            "rain_0": rain_0,
            "tmr_desc": w_tmr,
            "tmin_1": tmin_1,
            "tmax_1": tmax_1,
            "rain_1": rain_1,
        }
    except Exception:
        return None


def _build_weather_spoken_reply(w: dict[str, Any], ask_tomorrow: bool) -> tuple[str, str]:
    city = w["city"]
    if ask_tomorrow:
        desc = w["tmr_desc"]
        lo = round(w["tmin_1"])
        hi = round(w["tmax_1"])
        rain = w["rain_1"]
        need_umb = any(k in desc for k in ("雨", "雪")) or rain >= 40
        if hi <= 6:
            wear = "气温挺低的，建议直接穿厚羽绒服加保暖内搭"
        elif hi <= 14:
            wear = "有点偏凉，穿件防风外套或者轻羽绒服会比较稳妥"
        elif hi <= 22:
            wear = "温度比较舒适，长袖搭件薄外套，早晚加一件就行"
        else:
            wear = "白天偏暖，穿轻便透气的衣服就行"
        umb_txt = "顺手带把伞，降雨概率不算低。" if need_umb else "暂时不太需要带伞。"
        emo = "关切" if (need_umb or hi <= 10) else "自然"
        reply = f"刚帮你查了一下，{city}明天是{desc}，最低{lo}度，最高{hi}度。{wear}，{umb_txt}"
        return emo, reply
    else:
        desc = w["cur_desc"]
        t = round(w["temp"])
        app = round(w["apparent"])
        lo = round(w["tmin_0"])
        hi = round(w["tmax_0"])
        rain = w["rain_0"]
        need_umb = any(k in desc for k in ("雨", "雪")) or rain >= 40
        if t <= 6:
            wear = "外面挺冷的，出门一定穿厚点注意保暖"
        elif t <= 14:
            wear = "体感微凉，记得穿件外套"
        elif t <= 23:
            wear = "体感挺舒服的，正常穿长袖加件薄外套就行"
        else:
            wear = "天气挺暖和，穿清凉一点就行"
        umb_txt = "降水概率不低，出门顺手带把伞。" if need_umb else "今天基本不会下雨，不用特意带伞。"
        emo = "关切" if (need_umb or t <= 10) else "轻松"
        reply = f"刚查了一下，{city}现在是{desc}，气温{t}度左右，体感大概{app}度，今天全天在{lo}到{hi}度之间。{wear}，{umb_txt}"
        return emo, reply


def _make_query_from_instruction(inst: str) -> list[str]:
    clean = " ".join((inst or "").split()).strip()
    # Remove polite boilerplate so queries look like real crisp search queries
    q = re.sub(
        r"^(?:请(?:上网)?(?:搜索|查询|帮我查(?:一下)?|核实|查一下|搜一下)|帮我(?:查|搜)(?:一下)?)",
        "",
        clean,
    ).strip(" ，,：:")
    q = re.split(r"[。！？!?]", q)[0].strip()
    if len(q) > 72:
        q = q[:72].rsplit(" ", 1)[0] if " " in q[:72] else q[:72]
    return [q] if q else [clean[:64]]


def _load_extra_heldout() -> set[str]:
    heldout: set[str] = set()
    candidates = [
        Path("/mnt/f/pikv-ageval-data/work/pikv-agent-eval/chat_eval/tasks/searchchat40.jsonl"),
        Path("/home/chase/GitHub/RWKV-SearchReader/data/search_router_v6r2/test.jsonl"),
        Path("/home/chase/GitHub/RWKV-SearchReader/evals/user_like_10_20260826.json"),
    ]
    for fp in candidates:
        if not fp.is_file():
            continue
        if fp.suffix == ".json":
            obj = json.loads(fp.read_text(encoding="utf-8"))
            for c in obj.get("cases") or []:
                if c.get("query"):
                    heldout.add(_norm_q(c["query"]))
        else:
            with fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    for k in ("question", "prompt", "instruction", "query"):
                        if isinstance(obj.get(k), str) and obj[k].strip():
                            heldout.add(_norm_q(obj[k]))
                    for m in obj.get("messages") or []:
                        if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                            heldout.add(_norm_q(m["content"]))
    return heldout


def _summarize_hits_to_spoken(question: str, hits: list[dict[str, str]]) -> str:
    """Synthesize a clean 2-3 sentence spoken Chinese answer grounded strictly in retrieved snippets."""
    best_snippets: list[str] = []
    for h in hits[:4]:
        sn = " ".join((h.get("snippet") or "").split()).strip()
        if len(sn) >= 24:
            best_snippets.append(sn)
    if not best_snippets:
        return ""
    raw = best_snippets[0]
    # Remove navigation menu clutter and boilerplate
    raw = re.sub(r"(?:首页|登录|注册|更多|分享|收藏|立即预约|点击查看|展开全部|关注我们)[\s|｜/]*", " ", raw)
    raw = re.sub(r"[|｜•·]+", "，", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    cleaned = _to_spoken_cn(raw, max_chars=135)
    if len(cleaned) < 18:
        return ""
    if not cleaned.startswith(("刚", "查", "根据", "目前")):
        cleaned = "刚帮你查了一下，" + cleaned
    return cleaned


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/home/chase/.gemini/antigravity/brain/156ff612-0868-41df-a66f-b353d48a0212/scratch/dsh-2p9b-search-voice-v1"),
    )
    parser.add_argument("--max-ctx", type=int, default=16384)
    parser.add_argument("--live-harbor-limit", type=int, default=260)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    bucket_counts = Counter()

    # 1. Load harbor-3658.parquet & split strict 100-task holdout
    harbor_fp = ROOT / "models/datasets/rwkv_agent_seeds/seeds/base/harbor-3658.parquet"
    all_harbor = pq.read_table(harbor_fp).to_pylist()
    pure_by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in all_harbor:
        cat = r["category"] or ""
        if not (cat.startswith("外部信息") or cat.startswith("直接回答")):
            continue
        tj = json.loads(r["tests_json"]) if r["tests_json"] else {}
        turns = (tj.get("expect") or {}).get("turns") or []
        req_tools = {t for turn in turns for t in (turn.get("required_tools") or [])}
        if req_tools - {"web_search", "web_fetch", "no_tool"}:
            continue
        pure_by_cat.setdefault(cat, []).append(r)

    holdout_quotas = {
        "外部信息-真实搜索": 20,
        "外部信息-搜索-新版摘要": 35,
        "外部信息-搜索-旧版标题": 15,
        "直接回答-闲聊": 10,
        "直接回答-做不到": 10,
        "直接回答-知识直答": 10,
    }
    eval_holdout: list[dict[str, Any]] = []
    train_harbor: dict[str, list[dict[str, Any]]] = {}
    for cat, items in sorted(pure_by_cat.items()):
        shuffled = list(items)
        rng.shuffle(shuffled)
        q = holdout_quotas.get(cat, 0)
        eval_holdout.extend(shuffled[:q])
        train_harbor[cat] = shuffled[q:]

    eval_path = out_dir / "eval_holdout_100.jsonl"
    with eval_path.open("w", encoding="utf-8") as fh:
        for r in eval_holdout:
            fh.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "category": r["category"],
                        "split": r["split"],
                        "network": r["network"],
                        "instruction": r["instruction"],
                        "turns_json": r["turns_json"],
                        "web_json": r["web_json"],
                        "tests_json": r["tests_json"],
                        "solution_json": r["solution_json"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"[holdout] Wrote {len(eval_holdout)} strict held-out tasks to {eval_path}", flush=True)

    heldout_qs = _load_extra_heldout()
    for r in eval_holdout:
        heldout_qs.add(_norm_q(r["instruction"]))
        for t in json.loads(r["turns_json"] or "[]"):
            heldout_qs.add(_norm_q(t))

    seen_sigs: set[str] = set()
    final_rows: list[dict[str, Any]] = []

    def register_row(seg0: str, seg1: str, bucket: str, check_ood: bool = True) -> bool:
        if check_ood:
            q = _extract_first_user_question(seg0)
            if q and _norm_q(q) in heldout_qs:
                stats["dropped_heldout"] += 1
                return False
            # Keep Chengdu weather & Sanxingdui completely OOD for voice demo
            if ("三星堆" in seg0 or ("成都" in seg0 and "天气" in seg0)) and "Voice Spoken Mode" in seg0:
                stats["dropped_ood_voice_demo"] += 1
                return False
        est = estimate_rwkv_tokens(seg0 + seg1) + 16
        if est > args.max_ctx - 256:
            stats["dropped_over_ctx"] += 1
            return False
        if not seg0.endswith("Assistant: <think") or not seg1.startswith(">"):
            stats["dropped_bad_wire"] += 1
            return False
        end_tools = seg0.find("</tools>")
        body_key = (seg0[end_tools + 8 :] if end_tools >= 0 else seg0) + "\x00" + seg1
        sig = hashlib.sha1(body_key.encode("utf-8")).hexdigest()
        if sig in seen_sigs:
            stats["dropped_dup"] += 1
            return False
        row = _make_row(seg0, seg1)
        if row is None:
            return False
        seen_sigs.add(sig)
        final_rows.append(row)
        bucket_counts[bucket] += 1
        return True

    # 2. Bucket A: Pure-Web DSH trajectories from `dsh-searchreader-native-v1` + `dsh-longctx-unfolded-v1`
    native_fp = Path("/home/chase/.gemini/antigravity-cli/brain/8dae0695-ec4f-4680-9c3f-97e168ede018/scratch/dsh-searchreader-native-v1/train.jsonl")
    daily_chat_pool: list[tuple[str, str]] = []
    if native_fp.is_file():
        with native_fp.open("r", encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                segs = obj.get("segments") or []
                if len(segs) < 2:
                    continue
                s0, s1 = segs[0]["text"], segs[1]["text"]
                if not s0.startswith("System: "):
                    daily_chat_pool.append((s0, s1))
                    continue
                if any(f'"name":"{lt}"' in s0 for lt in LOCAL_TOOLS):
                    stats["dropped_8tool_native"] += 1
                    continue
                if STALE_LOCAL_RE.search(s1):
                    stats["dropped_stale_local_think"] += 1
                    continue
                # Distinguish pure-web vs web-only-direct
                if '"name":"web_search"' in s0 + s1 or '"name":"web_fetch"' in s0 + s1 or "<tool_response>" in s0:
                    register_row(s0, s1, "native_pure_web")
                else:
                    register_row(s0, s1, "native_web_direct")

    longctx_fp = Path("/mnt/f/rwkv-pi-data/datasets/dsh-longctx-unfolded-v1/train_longctx_all.jsonl")
    if longctx_fp.is_file():
        with longctx_fp.open("r", encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                segs = obj.get("segments") or []
                if len(segs) < 2:
                    continue
                s0, s1 = segs[0]["text"], segs[1]["text"]
                if not s0.startswith("System: "):
                    continue
                et = s0.find("</tools>")
                after = s0[et + 8 :] if et >= 0 else s0
                comb = after + s1
                uses_local = any(f'"name":"{lt}"' in comb or f'"tool":"{lt}"' in comb for lt in LOCAL_TOOLS)
                uses_web = '"name":"web_search"' in comb or '"name":"web_fetch"' in comb
                if not uses_web or uses_local or STALE_LOCAL_RE.search(s1):
                    continue
                u_idx = s0.find("\n\nUser: ")
                if u_idx < 0:
                    continue
                tail = s0[u_idx:]
                tail = re.sub(
                    r'\n\nUser: Current working directory: "[^"]*"\.\nCurrent DSH file policy: [^\n]*(?:\n[^\n]+)*?(?=\n\n(?:User:|Assistant:))',
                    "",
                    tail,
                )
                web_sys = clean_chat_text(render_dsh_system_prompt(thinking=True, date_line=rng.choice(SAMPLE_DATES)))
                swapped = f"System: {web_sys}{tail}"
                register_row(swapped, s1, "longctx_pure_web")

    print(f"[bucket A] native+longctx pure-web done: {dict(bucket_counts)}", flush=True)

    # 3. Bucket B: harbor-3658.parquet non-heldout pure-web + direct tasks
    # 3a. Offline replay `外部信息-真实搜索` (70 tasks with exact web_json!)
    for r in train_harbor.get("外部信息-真实搜索", []):
        inst = (r["instruction"] or "").strip()
        wj = json.loads(r["web_json"] or "{}")
        sol = json.loads(r["solution_json"] or "{}")
        replies = sol.get("replies") or []
        if not inst or not replies:
            continue
        gold_reply = str(replies[0]).strip()
        fallback = wj.get("fallback") or []
        pages = wj.get("pages") or []
        hits = [
            {
                "title": str(h.get("title") or ""),
                "url": str(h.get("url") or ""),
                "snippet": str(h.get("snippet") or ""),
            }
            for h in fallback[:6]
        ]
        if not hits and pages:
            hits = [
                {
                    "title": str(p.get("url") or ""),
                    "url": str(p.get("url") or ""),
                    "snippet": str(p.get("body") or "")[:360],
                }
                for p in pages[:4]
            ]
        if not hits:
            continue

        queries = _make_query_from_instruction(inst)
        date_line = rng.choice(SAMPLE_DATES)
        sys_txt = render_dsh_system_prompt(thinking=True, date_line=date_line)
        entries: list[dict[str, str]] = [
            {"role": "system", "text": sys_txt},
            {"role": "user", "text": inst},
        ]
        # Step 1: web_search call
        p1 = render_dsh_prompt(entries, thinking=True, generation=True)
        t1 = (
            f">需要上网搜索核实相关外部事实，先用简洁准确的关键词发起 web_search。</think>"
            f"{dsh_record_tool_call('web_search', {'queries': queries})}\n\nUser:"
        )
        register_row(p1, t1, "harbor_replay_web_call")

        search_obs = format_search_hits_text(hits, voice_mode=False)
        entries.append({"role": "assistant", "text": dsh_record_tool_call("web_search", {"queries": queries})})
        entries.append({"role": "user", "text": dsh_tool_response("web_search", True, search_obs)})
        entries.append({"role": "user", "text": POST_TOOL_REMINDER_THINK})

        # Optional Step 2: web_fetch if pages[0] exists and has rich body
        if pages and pages[0].get("url") and len(str(pages[0].get("body") or "")) > 240:
            fetch_url = str(pages[0]["url"])
            p_fetch = render_dsh_prompt(entries, thinking=True, generation=True)
            t_fetch = (
                f">搜索摘要已定位到权威页面，抓取该页面正文核对完整细节。</think>"
                f"{dsh_record_tool_call('web_fetch', {'url': fetch_url})}\n\nUser:"
            )
            register_row(p_fetch, t_fetch, "harbor_replay_web_fetch")

            body = str(pages[0]["body"])[:6500]
            fetch_obs = format_fetch_output_text(fetch_url, body, status_code=int(pages[0].get("status") or 200))
            entries.append({"role": "assistant", "text": dsh_record_tool_call("web_fetch", {"url": fetch_url})})
            entries.append({"role": "user", "text": dsh_tool_response("web_fetch", True, fetch_obs)})
            entries.append({"role": "user", "text": POST_TOOL_REMINDER_THINK})

        # Final Step: verified answer
        p_ans = render_dsh_prompt(entries, thinking=True, generation=True)
        t_ans = f">检索结果已经确认所需事实和权威来源链接，直接按要求简洁回答并附上链接。</think>{gold_reply}\n\nUser:"
        register_row(p_ans, t_ans, "harbor_replay_web_ans")

        # Also create a Chinese Voice Spoken version if question is Chinese!
        if re.search(r"[\u4e00-\u9fff]", inst):
            spoken_ans = _to_spoken_cn(gold_reply)
            if len(spoken_ans) >= 12:
                persona = rng.choice(["march7th", "default"])
                v_sys = render_dsh_voice_system_prompt(persona=persona, date_line=date_line)
                v_entries = [
                    {"role": "system", "text": v_sys},
                    {"role": "user", "text": inst},
                ]
                vp1 = render_dsh_prompt(v_entries, thinking=True, generation=True)
                vt1 = (
                    f">需要联网查一下外部事实，先发一次 web_search。</think>"
                    f"{dsh_record_tool_call('web_search', {'queries': queries})}\n\nUser:"
                )
                register_row(vp1, vt1, "voice_harbor_call")

                v_obs = format_search_hits_text(hits[:4], voice_mode=True)
                v_entries.append({"role": "assistant", "text": dsh_record_tool_call("web_search", {"queries": queries})})
                v_entries.append({"role": "user", "text": dsh_tool_response("web_search", True, v_obs)})
                v_entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE})
                vp2 = render_dsh_prompt(v_entries, thinking=True, generation=True)
                vt2 = f">信息已经查清楚了，用自然简洁的中文口语直接说给用户听。</think>[认真]{spoken_ans}\n\nUser:"
                register_row(vp2, vt2, "voice_harbor_ans")

    # 3b. Live DeepSeek Search on non-heldout `外部信息-搜索-新版摘要` & `外部信息-搜索-旧版标题`
    live_candidates = (
        train_harbor.get("外部信息-搜索-新版摘要", [])
        + train_harbor.get("外部信息-搜索-旧版标题", [])
    )
    rng.shuffle(live_candidates)
    live_candidates = live_candidates[: args.live_harbor_limit]
    settings = get_settings()
    ds_provider = DeepSeekSearchProvider(settings)

    def _run_harbor_live(r: dict[str, Any]) -> tuple[dict[str, Any], list[str], list[dict[str, str]]] | None:
        inst = (r["instruction"] or "").strip()
        qs = _make_query_from_instruction(inst)
        try:
            hits = ds_provider.search_with_context(qs[0], 4, ori_question=inst)
            hit_dicts = [
                {
                    "title": h.title,
                    "url": h.url,
                    "snippet": (h.snippet or h.content[:380]),
                    "published_date": h.published_date or "",
                }
                for h in hits[:4]
            ]
            return (r, qs, hit_dicts) if hit_dicts else None
        except Exception:
            return None

    t_live0 = time.perf_counter()
    live_results: list[tuple[dict[str, Any], list[str], list[dict[str, str]]]] = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_run_harbor_live, r) for r in live_candidates]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                live_results.append(res)
    print(
        f"[bucket B live] DeepSeek fetched {len(live_results)}/{len(live_candidates)} harbor tasks "
        f"in {time.perf_counter() - t_live0:.1f}s",
        flush=True,
    )

    for r, queries, hit_dicts in live_results:
        inst = (r["instruction"] or "").strip()
        sol = json.loads(r["solution_json"] or "{}")
        replies = sol.get("replies") or []
        if not replies:
            continue
        gold_reply = str(replies[0]).strip()
        date_line = "Current date: 2026-12-09 (Asia/Shanghai, UTC+08:00)."
        sys_txt = render_dsh_system_prompt(thinking=True, date_line=date_line)
        entries = [
            {"role": "system", "text": sys_txt},
            {"role": "user", "text": inst},
        ]
        p1 = render_dsh_prompt(entries, thinking=True, generation=True)
        is_zh = bool(re.search(r"[\u4e00-\u9fff]", inst))
        think1 = (
            "这个问题需要核实外部网络资料，先发起 web_search 检索。"
            if is_zh
            else "This requires external web verification. Let me run a concise web_search first."
        )
        t1 = f">{think1}</think>{dsh_record_tool_call('web_search', {'queries': queries})}\n\nUser:"
        register_row(p1, t1, "harbor_live_web_call")

        obs = format_search_hits_text(hit_dicts, voice_mode=False)
        entries.append({"role": "assistant", "text": dsh_record_tool_call("web_search", {"queries": queries})})
        entries.append({"role": "user", "text": dsh_tool_response("web_search", True, obs)})
        entries.append({"role": "user", "text": POST_TOOL_REMINDER_THINK})
        p2 = render_dsh_prompt(entries, thinking=True, generation=True)
        think2 = (
            "已从检索结果核实核心信息，直接简明回答并保留来源链接。"
            if is_zh
            else "The search results confirm the requested facts and source URL. I can answer directly now."
        )
        t2 = f">{think2}</think>{gold_reply}\n\nUser:"
        register_row(p2, t2, "harbor_live_web_ans")

        # Voice Spoken version for Chinese tasks
        if is_zh:
            spoken_ans = _to_spoken_cn(gold_reply)
            if len(spoken_ans) >= 12:
                persona = rng.choice(["march7th", "default"])
                v_sys = render_dsh_voice_system_prompt(persona=persona, date_line=date_line)
                v_entries = [
                    {"role": "system", "text": v_sys},
                    {"role": "user", "text": inst},
                ]
                vp1 = render_dsh_prompt(v_entries, thinking=True, generation=True)
                vt1 = f">需要查一下外部最新信息，先调用 web_search。</think>{dsh_record_tool_call('web_search', {'queries': queries})}\n\nUser:"
                register_row(vp1, vt1, "voice_harbor_call")

                v_obs = format_search_hits_text(hit_dicts[:3], voice_mode=True)
                v_entries.append({"role": "assistant", "text": dsh_record_tool_call("web_search", {"queries": queries})})
                v_entries.append({"role": "user", "text": dsh_tool_response("web_search", True, v_obs)})
                v_entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE})
                vp2 = render_dsh_prompt(v_entries, thinking=True, generation=True)
                vt2 = f">查到准确答案了，用自然简短的口语回复用户。</think>[自然]{spoken_ans}\n\nUser:"
                register_row(vp2, vt2, "voice_harbor_ans")

    # 3c. Non-heldout `直接回答-*` tasks (Text Mode + Voice Spoken Mode!)
    for cat in ("直接回答-知识直答", "直接回答-知识", "直接回答-做不到", "直接回答-闲聊", "直接回答-先答再查"):
        for r in train_harbor.get(cat, []):
            inst = (r["instruction"] or "").strip()
            sol = json.loads(r["solution_json"] or "{}")
            replies = sol.get("replies") or []
            if not inst or not replies:
                continue
            gold = str(replies[0]).strip()
            date_line = rng.choice(SAMPLE_DATES)
            sys_txt = render_dsh_system_prompt(thinking=True, date_line=date_line)
            p = render_dsh_prompt(
                [{"role": "system", "text": sys_txt}, {"role": "user", "text": inst}],
                thinking=True,
                generation=True,
            )
            if cat == "直接回答-做不到":
                th = "该请求涉及我无法访问的实时传感器或权限范围，不需要联网乱搜，直接如实说明并提供可行替代建议。"
                emo = "认真"
            elif cat == "直接回答-闲聊":
                th = "这是日常闲聊，不需要调用任何检索工具，直接自然回复即可。"
                emo = "轻松"
            else:
                th = "这是通用常识/直接问答，无需外部联网检索，直接清晰回答。"
                emo = "自然"
            register_row(p, f">{th}</think>{gold}\n\nUser:", "harbor_direct_text")

            if re.search(r"[\u4e00-\u9fff]", inst):
                spoken = _to_spoken_cn(gold, max_chars=150)
                if len(spoken) >= 8:
                    persona = rng.choice(["march7th", "default"])
                    v_sys = render_dsh_voice_system_prompt(persona=persona, date_line=date_line)
                    vp = render_dsh_prompt(
                        [{"role": "system", "text": v_sys}, {"role": "user", "text": inst}],
                        thinking=True,
                        generation=True,
                    )
                    register_row(vp, f">{th}</think>[{emo}]{spoken}\n\nUser:", "voice_harbor_direct")

    # 4. Bucket C1: Live Open-Meteo Spoken Weather Trajectories (24 non-Chengdu cities)
    t_wx0 = time.perf_counter()
    wx_data: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_fetch_open_meteo, c, lat, lon) for c, lat, lon in WEATHER_CITIES]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                wx_data.append(res)
    print(f"[bucket C1 weather] Open-Meteo fetched {len(wx_data)}/{len(WEATHER_CITIES)} cities in {time.perf_counter() - t_wx0:.1f}s", flush=True)

    wx_templates_today = [
        "帮我查一下{city}今天天气怎么样，出门要不要带伞？",
        "{city}现在冷不冷啊，今天大概多少度？",
        "我现在要去{city}，帮我看看今天那边什么天气、穿什么合适？",
    ]
    wx_templates_tmr = [
        "明天要去{city}出差，帮我查一下天气和穿衣建议吧。",
        "帮我看看{city}明天会下雨吗，最高最低气温是多少？",
    ]
    barge_other_cities = ["苏州", "杭州", "南京", "武汉", "青岛", "厦门"]
    for idx, w in enumerate(wx_data):
        city = w["city"]
        date_line = "Current date: 2026-12-09 (Asia/Shanghai, UTC+08:00)."
        wx_obs_hit = [
            {
                "title": f"{city}实时天气与明日预报",
                "url": w["url"],
                "snippet": (
                    f"{city}当前：{w['cur_desc']}，气温 {w['temp']:.1f}°C，体感 {w['apparent']:.1f}°C，"
                    f"风速 {w['wind']:.0f}km/h；今日 {w['tmin_0']:.1f}~{w['tmax_0']:.1f}°C，降水概率 {w['rain_0']}%；"
                    f"明日：{w['tmr_desc']}，{w['tmin_1']:.1f}~{w['tmax_1']:.1f}°C，降水概率 {w['rain_1']}%。"
                ),
            }
        ]
        for ask_tmr in (False, True):
            persona = "march7th" if (idx + int(ask_tmr)) % 2 == 0 else "default"
            v_sys = render_dsh_voice_system_prompt(persona=persona, date_line=date_line)
            if ask_tmr:
                u_q = rng.choice(wx_templates_tmr).format(city=city)
                q_str = f"{city} 明天 天气预报 气温"
            else:
                u_q = rng.choice(wx_templates_today).format(city=city)
                q_str = f"{city} 今天 实时天气 气温"

            # Add realistic multi-turn barge-in / topic switch on ~30% of cities
            v_entries: list[dict[str, str]] = [{"role": "system", "text": v_sys}]
            if idx % 3 == 0 and not ask_tmr:
                other = next((c for c in barge_other_cities if c != city), "苏州")
                v_entries.append({"role": "user", "text": f"周末去{other}玩还是去{city}玩比较好？"})
                v_entries.append({"role": "assistant", "text": f"[轻松]{other}和{city}都挺好逛的，看你这次更想慢慢散步还是吃当地特色。"})
                u_q = f"别说{other}了，先帮我查一下{city}今天天气怎么样，冷不冷？"
            v_entries.append({"role": "user", "text": u_q})

            vp1 = render_dsh_prompt(v_entries, thinking=True, generation=True)
            vt1 = f">用户问{city}的实时天气，必须先调用 web_search 查询最新预报。</think>{dsh_record_tool_call('web_search', {'queries': [q_str]})}\n\nUser:"
            register_row(vp1, vt1, "voice_weather_call")

            v_obs = format_search_hits_text(wx_obs_hit, voice_mode=True)
            v_entries.append({"role": "assistant", "text": dsh_record_tool_call("web_search", {"queries": [q_str]})})
            v_entries.append({"role": "user", "text": dsh_tool_response("web_search", True, v_obs)})
            v_entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE})
            emo, spoken = _build_weather_spoken_reply(w, ask_tmr)
            vp2 = render_dsh_prompt(v_entries, thinking=True, generation=True)
            vt2 = f">天气和温度都已经查到了，直接用自然贴心的口语告诉用户并给穿衣带伞建议。</think>[{emo}]{spoken}\n\nUser:"
            register_row(vp2, vt2, "voice_weather_ans")

    # 5. Bucket C2: Live DeepSeek Search Spoken Landmarks / Travel / Tech Questions
    t_sp0 = time.perf_counter()
    def _run_spoken_search(item: tuple[str, list[str], str]) -> tuple[str, list[str], str, list[dict[str, str]]] | None:
        q_txt, qs, emo = item
        try:
            hits = ds_provider.search_with_context(qs[0], 4, ori_question=q_txt)
            hd = [
                {
                    "title": h.title,
                    "url": h.url,
                    "snippet": (h.snippet or h.content[:400]),
                    "published_date": h.published_date or "",
                }
                for h in hits[:4]
            ]
            return (q_txt, qs, emo, hd) if hd else None
        except Exception:
            return None

    spoken_live_rows: list[tuple[str, list[str], str, list[dict[str, str]]]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for fut in as_completed([pool.submit(_run_spoken_search, it) for it in SPOKEN_SEARCH_QUESTIONS]):
            res = fut.result()
            if res is not None:
                spoken_live_rows.append(res)
    print(f"[bucket C2 spoken live] DeepSeek fetched {len(spoken_live_rows)}/{len(SPOKEN_SEARCH_QUESTIONS)} in {time.perf_counter() - t_sp0:.1f}s", flush=True)

    for idx, (u_q, qs, emo, hd) in enumerate(spoken_live_rows):
        spoken = _summarize_hits_to_spoken(u_q, hd)
        if not spoken:
            continue
        date_line = "Current date: 2026-12-09 (Asia/Shanghai, UTC+08:00)."
        for persona in ("march7th", "default"):
            v_sys = render_dsh_voice_system_prompt(persona=persona, date_line=date_line)
            v_entries = [{"role": "system", "text": v_sys}, {"role": "user", "text": u_q}]
            vp1 = render_dsh_prompt(v_entries, thinking=True, generation=True)
            vt1 = f">这个问题需要核实真实开放时间或最新外部信息，先调用 web_search 查询。</think>{dsh_record_tool_call('web_search', {'queries': qs})}\n\nUser:"
            register_row(vp1, vt1, "voice_live_search_call")

            v_obs = format_search_hits_text(hd[:3], voice_mode=True)
            v_entries.append({"role": "assistant", "text": dsh_record_tool_call("web_search", {"queries": qs})})
            v_entries.append({"role": "user", "text": dsh_tool_response("web_search", True, v_obs)})
            v_entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE})
            vp2 = render_dsh_prompt(v_entries, thinking=True, generation=True)
            vt2 = f">检索信息足够回答了，用两三句自然顺口的中文口语直接讲给用户。</think>[{emo}]{spoken}\n\nUser:"
            register_row(vp2, vt2, "voice_live_search_ans")

    # 6. Bucket C3: Multi-turn Spoken Direct Dialogues (BOTH personas, zero search needed!)
    for dlg in SPOKEN_DIRECT_DIALOGUES:
        for persona in ("march7th", "default"):
            date_line = rng.choice(SAMPLE_DATES)
            v_sys = render_dsh_voice_system_prompt(persona=persona, date_line=date_line)
            entries: list[dict[str, str]] = [{"role": "system", "text": v_sys}]
            for u_txt, th_txt, emo, a_txt in dlg:
                entries.append({"role": "user", "text": u_txt})
                vp = render_dsh_prompt(entries, thinking=True, generation=True)
                vt = f">{th_txt}</think>[{emo}]{a_txt}\n\nUser:"
                register_row(vp, vt, "voice_direct_dialogue")
                entries.append({"role": "assistant", "text": f"[{emo}]{a_txt}"})

    # 7. Bucket D: General Bilingual Daily Chat Anchor (~1,100 rows from native daily_chat)
    rng.shuffle(daily_chat_pool)
    chat_kept = 0
    for s0, s1 in daily_chat_pool:
        if chat_kept >= 1100:
            break
        if estimate_rwkv_tokens(s0 + s1) > 10000:
            continue
        if register_row(s0, s1, "daily_chat_anchor"):
            chat_kept += 1

    # Length-grouped stochastic batching (groups of 8 for DP2/DP4 zero straggler wait!)
    rng.shuffle(final_rows)
    final_rows.sort(key=lambda r: estimate_rwkv_tokens(r["segments"][0]["text"] + r["segments"][1]["text"]))
    groups = [final_rows[i : i + 8] for i in range(0, len(final_rows), 8)]
    rng.shuffle(groups)
    final_rows = [row for grp in groups for row in grp]

    train_path = out_dir / "train.jsonl"
    total_toks = 0
    sup_toks = 0
    max_toks = 0
    with train_path.open("w", encoding="utf-8") as fh:
        for row in final_rows:
            segs = row["segments"]
            assert list(row.keys()) == ["segments"]
            assert len(segs) == 3
            assert segs[0]["train"] is False and "end_target" not in segs[0]
            assert segs[1]["train"] is True and segs[1]["end_target"] == 0 and len(segs[1]["text"]) > 0
            assert segs[2]["train"] is False and segs[2]["text"] == "<EOD>"
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            t_all = estimate_rwkv_tokens(segs[0]["text"] + segs[1]["text"]) + 4
            t_sup = estimate_rwkv_tokens(segs[1]["text"]) + 1
            total_toks += t_all
            sup_toks += t_sup
            max_toks = max(max_toks, t_all)

    sha256 = hashlib.file_digest(train_path.open("rb"), "sha256").hexdigest()
    summary = {
        "name": "dsh-2p9b-search-voice-v1",
        "format": "rwkv-lightning-segments-eos-target-v2",
        "rows": len(final_rows),
        "bytes": train_path.stat().st_size,
        "sha256": sha256,
        "estimated_total_tokens": total_toks,
        "estimated_supervised_tokens": sup_toks,
        "max_estimated_row_tokens": max_toks,
        "holdout_eval_tasks": len(eval_holdout),
        "heldout_questions_excluded": len(heldout_qs),
        "buckets": dict(sorted(bucket_counts.items())),
        "drop_stats": dict(sorted(stats.items())),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
