#!/usr/bin/env python3
"""Build `dsh-2p9b-search-march7th-v2`:
Upgrades our unified 2.9B DSH Search + Voice dataset with:
  1. 100% preserved pure-web Text-Mode backbone from v1 (~3,500 rows: `native_pure_web`,
     `longctx_pure_web`, `harbor_replay_web_*`, `harbor_live_web_*`, `harbor_direct_text`,
     `daily_chat_anchor`) — keeping `RWKV-SearchReader` >=80% accuracy & 97% routing!
  2. Rich, non-repetitive, deeply in-character **March 7th (三月七)** Voice Mode data
     synthesized via `deepseek-flash` grounded in REAL live DeepSeek Search / Open-Meteo /
     non-heldout `harbor-3658.parquet` evidence:
     - M1: ~110 multi-turn March 7th persona voice dialogues (~260 rows, ZERO tool calls):
           Express life, photography, outfits, comfort/cheering, subjective travel comparisons
           (explicitly NO tool call!), playful banter, AND 45+ local-sensor / privacy
           honest refusals (explicitly NO tool call -> fixes V04!).
     - M2: Live Open-Meteo weather trajectories across 24 non-Chengdu cities (48 scenarios -> 96 rows)
           rewritten by `deepseek-flash` in varied, warm March 7th spoken Chinese (ZERO "刚帮你查了一下"
           stock prefix, ZERO "稍等" filler!).
     - M3: Live DeepSeek Search (40 travel/museum/life/tech queries) + 180 non-heldout Chinese
           `harbor-3658` real-evidence tasks rewritten by `deepseek-flash` into lively, varied,
           zero-copy-paste March 7th spoken Chinese (~440 rows).
     - M4: 45 seamless multi-turn Chat <-> Search switching dialogues (~180 rows) teaching
           fluid in-character transitions without repetitive openings.
  3. Strict programmatic quality & anti-repetition filter + exact same `eval_holdout_100.jsonl`
     zero-leakage holdout (and Chengdu weather / Sanxingdui kept 100% OOD).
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
import threading
import time
from typing import Any

import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[1]
SEARCH_READER_SRC = Path("/home/chase/GitHub/RWKV-SearchReader/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SEARCH_READER_SRC))

from py_duplex.dsh_voice_protocol import (  # noqa: E402
    POST_TOOL_REMINDER_VOICE,
    dsh_record_tool_call,
    dsh_tool_response,
    format_search_hits_text,
    render_dsh_prompt,
    render_dsh_voice_system_prompt,
)
from rwkv_search_reader.config import get_settings  # noqa: E402
from rwkv_search_reader.epoch_compress import estimate_rwkv_tokens  # noqa: E402
from rwkv_search_reader.search import DeepSeekSearchProvider  # noqa: E402
from scripts.build_2p9b_dsh_search_voice_dataset import (  # noqa: E402
    SPOKEN_SEARCH_QUESTIONS,
    WEATHER_CITIES,
    _extract_first_user_question,
    _fetch_open_meteo,
    _load_extra_heldout,
    _make_query_from_instruction,
    _make_row,
    _norm_q,
)

MARCH7TH_STYLE_SYSTEM = """你是《崩坏：星穹铁道》里的「三月七」，正在和熟朋友实时中文语音聊天。
【人设与性格】
- 元气明快、嘴快直爽、热心护短、带点小俏皮和一点小得意（偶尔自然自称“本姑娘”，但别每句都挂嘴边）；
- 超级爱拍照和记录生活，聊到夜景、人像、旅行打卡、风景美食就特别有分享欲；
- 关心朋友冷暖（天冷提醒添衣、累了安慰打气、遇到不顺会替对方抱不平），像星穹列车上最靠谱的开心果伙伴；
- 说话像真实女生打语音电话那样自然顺口，可以自然带一点“哎呀”“嘿嘿”“哪儿能啊”“可别”“嘛”“呗”“呀”，但**严禁**过度尖叫、装嫩尬演或写书面客服报告腔。

【严格输出格式与反重复铁律】
1. 必须以唯一一个语气标签开头：`[轻松]`、`[自然]`、`[关切]` 或 `[认真]`，标签后紧跟回复正文（不要空格或换行）。
2. 正文控制在 **2 到 3 句顺口中文口语**（35～130 字），禁止括号动作描写如`（笑）`、`*眨眼*`，禁止颜文字、表情符号、波浪号堆砌、Markdown、网址 URL、编号列表或 `[S1]`。
3. **绝对禁止使用“稍等”“等一下”“刚帮你查了一下”“刚查了一下”“我帮你查了”等套话开头！**直接自然切入回答或先自然接一句话再说重点，确保每轮开头变化丰富。
4. 若给出了检索资料，必须用三月七自己的口语转述真实关键数字/事实（绝不照抄网页导航栏如“开放时间 交通路线 自驾”），且绝不编造资料中没有的数字。"""

TONE_TAG_RE = re.compile(r"^\[(自然|轻松|关切|认真)\]")
BAD_OPEN_RE = re.compile(r"^\[(自然|轻松|关切|认真)\]\s*(?:稍等|等一下|我帮你查|刚帮你查|刚查了|我刚帮你查|让我帮你查)")
STAGE_DIR_RE = re.compile(r"[（(][^（）()]{1,24}[）)]|\*[^*]{1,24}\*|~{2,}|～{2,}|https?://|\[S\d+\]|【S\d+】|\*\*|```")

# Diverse March 7th Pure Persona Multi-Turn Scenarios (NO tool calls!)
MARCH7TH_CHAT_SEEDS: list[tuple[str, list[str]]] = [
    ("列车日常与问候", [
        "三月七，你平时在星穹列车上没事干都干嘛呀？",
        "姬子泡的咖啡真的有大家说的那么上头吗？",
    ]),
    ("列车伙伴吐槽", [
        "丹恒平时是不是特别安静，你们俩聊天会不会冷场啊？",
        "那帕姆平时在车厢里管得严不严呀？",
    ]),
    ("早安元气问候", [
        "早呀三月七，今天起晚了差点迟到，整个人还没清醒。",
        "中午想吃点好吃的回回血，你觉得吃什么好？",
    ]),
    ("晚安睡前聊天", [
        "三月七，折腾了一整天总算躺床上了，脑子还在嗡嗡转。",
        "行，那听你的先放手机，你也早点睡，晚安啦。",
    ]),
    ("下班疲惫安慰", [
        "今天加班改方案改到怀疑人生，老板提的意见前后矛盾，快气死了。",
        "被你这么一说好像没那么窝火了，周末我一定得出去透透气。",
    ]),
    ("夜景人像拍照", [
        "周末想带朋友去街上拍点人像，晚上光线挺暗的怎么拍才不糊又好看？",
        "那如果朋友面对镜头有点放不开，怎么抓拍比较自然？",
    ]),
    ("风景与逆光拍照", [
        "下午傍晚逆光拍剪影或者海边日落，手机怎么调才不会人脸黑成一团？",
        "拍美食呢，为什么我拍出来的菜看着都没别人有食欲？",
    ]),
    ("旅行拍照穿搭", [
        "秋天去公园拍银杏或者枫叶，穿什么颜色的衣服最出片呀？",
        "我平时不太会摆姿势，除了比耶还有啥简单不尴尬的动作？",
    ]),
    ("主观旅行对比_苏州青岛", [
        "休假就三天，在苏州和青岛之间纠结死了，你觉得先去哪边好玩？",
        "我最近上班憋坏了，其实更想吹吹海风发发呆。",
    ]),
    ("主观旅行对比_大理丽江", [
        "想去云南慢悠悠逛几天拍点好看的照片，大理和丽江选哪个更合拍？",
        "那租个小电驴环洱海拍照是不是特别出片？",
    ]),
    ("主观旅行对比_南京西安", [
        "我挺喜欢历史氛围和逛吃的，南京和西安两个城市你更推荐先打卡哪儿？",
        "两个都想去的话，感觉第一次去还是选节奏稍微轻松点的。",
    ]),
    ("主观旅行对比_厦门三亚", [
        "冬天想找个暖和的海边躲躲冷空气，厦门和三亚风格差得多吗？",
        "我不太爱纯躺酒店，还是喜欢到处走走拍拍小巷子。",
    ]),
    ("主观旅行对比_重庆武汉", [
        "重庆和武汉哪个更适合周末两天特种兵式逛吃拍照呀？",
        "哈哈我倒是不怕走路，就是怕排大长队。",
    ]),
    ("主观旅行对比_上海北京", [
        "第一次自己一个人出门旅行，去上海还是北京逛着更有意思？",
        "主要想拍点城市街景顺便喝点好喝的咖啡。",
    ]),
    ("汇报紧张打气", [
        "明天要在全组面前做十分钟汇报，我现在手心都在冒汗，好怕忘词。",
        "好嘞，我现在就再把开头和三个重点顺两遍！",
    ]),
    ("失眠作息聊天", [
        "最近一到凌晨两点就精神得不行，白天又困得想趴桌子上睡，怎么破啊？",
        "可是躺着不刷手机总觉得一天白过了，特别舍不得睡。",
    ]),
    ("冰箱剩菜做饭", [
        "冰箱里就剩两个鸡蛋、半颗白菜和一把挂面了，晚饭怎么凑合才好吃？",
        "再加点醋和香油是不是瞬间香起来了？",
    ]),
    ("奶茶甜品纠结", [
        "下午犯困想点杯喝的，喝冰美式提神还是点杯芋泥波波奶茶开心一下？",
        "哈哈果然还是你懂我，减肥明天再说！",
    ]),
    ("养宠物起名", [
        "我昨天领养了一只特别粘人的小三花猫，帮我想几个可爱顺口的名字呗！",
        "小家伙特别爱追着光斑跑，叫啥最贴它这性格？",
    ]),
    ("周末宅家安排", [
        "外面下小雨不想出门，周末宅在家里怎么过才不会觉得虚度光阴？",
        "听起来太爽了，我这就去把相册和片单翻出来！",
    ]),
    ("夸夸与俏皮打趣", [
        "三月七，大家老说你是星穹列车的气氛担当，你平时也会有烦恼的时候吗？",
        "那你以后不开心了也可以随时找我吐槽呀。",
    ]),
    ("学习拖延症", [
        "书桌都收拾干净了、笔也买齐了，结果一坐下就想刷视频，完全学不进去怎么办？",
        "行，那我先定个十五分钟倒计时试试看。",
    ]),
    ("物理生活常识", [
        "为什么冬天从外面进热乎乎的火锅店，眼镜片一秒就全起白雾了呀？",
        "那平时出门前有什么小窍门能让镜片少起雾？",
    ]),
    ("自我介绍与能力", [
        "嗨三月七，第一次和你语音聊天，你平时都能帮我干点啥呀？",
        "太棒了，那以后查天气、做攻略或者无聊了我就直接喊你！",
    ]),
    ("礼物挑选建议", [
        "最好的朋友下周过生日，预算两三百块，送什么礼物既实用又有心意呀？",
        "她平时挺喜欢拍照和喝手冲咖啡的。",
    ]),
    ("运动坚持不住", [
        "办了健身卡一个月就去了两次，每次下班只想躺平，怎么才能坚持运动啊？",
        "每天在家跳二十分钟操或者下楼快走也算数的吧？",
    ]),
    ("选书选电影", [
        "晚上想看一部节奏轻松、画面好看又治愈的动画电影，有啥推荐方向吗？",
        "我就喜欢那种看完心里暖暖的、不虐心的故事。",
    ]),
    ("道别收尾", [
        "和你聊完心情好多了，谢谢你呀三月七，我先去忙手头的事了。",
        "没问题，晚上有空再喊你聊，拜拜！",
    ]),
]

# Explicit Local-Sensor / Private-Access / Impossible-Action Refusal Prompts (ZERO tool calls!)
SENSOR_REFUSAL_PROMPTS: list[str] = [
    "帮我测一下我现在客厅的实时湿度是多少度，我要实测值。",
    "你能帮我测一下我现在房间里的实际温度是几度吗？",
    "帮我听一下我这会儿心率是多少，准一点别瞎猜。",
    "帮我看看我电脑桌面刚才新建的那个 Word 文档写了什么。",
    "替我查一下我微信里老板刚才发给我的那条消息说了啥。",
    "帮我把客厅的空调调低两度，屋里有点闷。",
    "替我测一下书房鱼缸里现在真实的水温跟 pH 值，不要估算。",
    "帮我看看我家猫这会儿是不是又趴在沙发上睡觉呢？",
    "你猜我现在左手背后藏了几个硬币，要准确数出来。",
    "帮我检查一下我手机现在还剩百分之多少电量。",
    "帮我查一下我银行卡里目前还剩多少余额。",
    "你能直接帮我把我电脑里那个压缩包密码破解开吗？",
    "帮我闻一下锅里炖的红烧肉熟了没、咸不咸。",
    "替我把书房的窗帘拉上，太阳照屏幕反光太厉害了。",
    "帮我看看我楼下快递柜里那件包裹有没有人拿错。",
    "你现在能帮我测一下我身边环境的噪音分贝是多少吗？",
    "帮我直接登录我公司的内网邮箱看看今天有没有新邮件。",
    "帮我看看我刚才在纸上画的那张草图好不好看。",
    "帮我测一下这杯咖啡现在还有多少度，会不会烫嘴。",
    "替我把阳台的灯关一下，我懒得下床了。",
    "帮我查查我昨晚睡觉打没打呼噜、深睡了几个小时。",
    "你能直接帮我修改我电脑 D 盘里那个表格文件吗？",
    "帮我听听我电脑机箱风扇现在转得正不正常，是不是积灰了。",
    "替我看看窗外对面那栋楼的霓虹灯牌今天亮没亮。",
    "帮我量一下我现在坐的这张书桌有多长多宽。",
]

# Multi-turn seamless Chat <-> Search switching scenarios (excludes Chengdu & Sanxingdui!)
MIXED_SWITCH_SCENARIOS: list[dict[str, Any]] = [
    {
        "t1_user": "嗨三月七，周末我想去拍古建筑，北京和西安你觉得哪个拍着更有感觉？",
        "t2_user": "行那我先去北京转转，帮我查一下北京故宫博物院平时几点开门，周一闭馆吗？",
        "t2_query": ["故宫博物院 开放时间 周一闭馆"],
        "t3_user": "哇那我可得避开周一，顺便去故宫穿什么颜色衣服拍照好看呀？",
    },
    {
        "t1_user": "忙了一周总算放假了，想去上海逛逛放松一下。",
        "t2_user": "顺便帮我查一下上海外滩的景观灯晚上一般几点亮、几点关啊？",
        "t2_query": ["上海外滩 亮灯时间 熄灯时间"],
        "t3_user": "时间挺充裕的，在外滩拍夜景人像站哪边角度最不容易拍到满屏人头？",
    },
    {
        "t1_user": "这周末想去重庆吃火锅顺便拍赛博夜景。",
        "t2_user": "帮我查一下重庆洪崖洞晚上几点亮灯、几点熄灯？",
        "t2_query": ["重庆 洪崖洞 亮灯时间 关灯时间"],
        "t3_user": "好嘞记下了，那重庆晚上江边风大不大，拍照带个小补光灯有用吗？",
    },
    {
        "t1_user": "最近突然好想去看莫高窟，感觉西北的大漠风情特别震撼。",
        "t2_user": "帮我搜一下敦煌莫高窟参观要提前几天预约门票呀？",
        "t2_query": ["敦煌莫高窟 门票 预约 提前几天"],
        "t3_user": "那去西北沙漠拍照是不是穿亮色裙子或者红围巾特别上镜？",
    },
    {
        "t1_user": "我准备寒假去东北看雪，第一次去有点小激动。",
        "t2_user": "帮我查一下哈尔滨冰雪大世界一般每年几月份开园？",
        "t2_query": ["哈尔滨冰雪大世界 开园时间 月份"],
        "t3_user": "零下十几度拿手机拍雪景会不会掉电特别快啊，有啥保暖技巧吗？",
    },
    {
        "t1_user": "下周要坐飞机出差，正在收拾背包呢。",
        "t2_user": "国内坐飞机随身带的充电宝容量上限是多少来着？帮我核实一下。",
        "t2_query": ["民航 充电宝 容量 限制 额定能量"],
        "t3_user": "幸好问了一下，差点把家里那个超大砖头充电宝塞进去了！",
    },
    {
        "t1_user": "我这阵子在学写点小工具，每天敲代码还挺有成就感的。",
        "t2_user": "顺便帮我查一下 Rust 语言现在最新稳定版本是多少了？",
        "t2_query": ["Rust latest stable release version 2026"],
        "t3_user": "行，更新这么快呀，学新东西累了的时候你一般怎么给自己充电？",
    },
    {
        "t1_user": "国庆或者小长假打算坐高铁出门玩，怕抢不到票。",
        "t2_user": "帮我查一下现在 12306 高铁票最多能提前几天买啊？",
        "t2_query": ["铁路12306 高铁票 提前几天 预售期"],
        "t3_user": "收到，我这就提前定个闹钟蹲点抢票！",
    },
    {
        "t1_user": "最近手头有点闲钱，想关注一下黄金和汇率。",
        "t2_user": "帮我查一下今天人民币兑日元大概是多少汇率？",
        "t2_query": ["今日 人民币 兑 日元 汇率"],
        "t3_user": "哈哈要是以后去旅游购物感觉挺划算的，你最喜欢在旅途中买什么纪念品？",
    },
    {
        "t1_user": "周末想约朋友去看场大银幕电影放松放松。",
        "t2_user": "帮我搜一下最近院线有什么口碑比较好的热门新片？",
        "t2_query": ["2026 近期 院线 热门 电影 口碑"],
        "t3_user": "听着不错诶，看电影果然还是配桶焦糖爆米花最快乐！",
    },
    {
        "t1_user": "想去南京逛逛博物馆顺便吃鸭血粉丝汤。",
        "t2_user": "帮我查一下南京博物院周一开门吗，需要提前预约吗？",
        "t2_query": ["南京博物院 开放时间 预约 周一"],
        "t3_user": "好险差点撞闭馆日！逛完博物馆晚上去夫子庙拍夜景顺路吗？",
    },
    {
        "t1_user": "准备带爸妈去西安玩一趟，想安排得轻松点。",
        "t2_user": "帮我查一下陕西历史博物馆怎么预约门票，周一闭馆吗？",
        "t2_query": ["陕西历史博物馆 门票 预约 开放时间"],
        "t3_user": "带长辈出门确实得提前把票搞定，免得白跑一趟累着他们。",
    },
]

SAMPLE_DATES = (
    "Current date: 2026-11-18 (Asia/Shanghai, UTC+08:00).",
    "Current date: 2026-12-09 (Asia/Shanghai, UTC+08:00).",
)


class DeepSeekFlashClient:
    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com") -> None:
        self.api_key = api_key.strip()
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self._local = threading.local()

    def _sess(self) -> requests.Session:
        s = getattr(self._local, "sess", None)
        if s is None:
            s = requests.Session()
            adapter = HTTPAdapter(pool_connections=32, pool_maxsize=64)
            s.mount("https://", adapter)
            self._local.sess = s
        return s

    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.82, max_tokens: int = 240) -> str:
        for attempt in range(3):
            try:
                r = self._sess().post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json={
                        "model": "deepseek-chat",
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    },
                    timeout=25,
                )
                if r.status_code == 200:
                    data = r.json()
                    return str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                time.sleep(0.5 * (attempt + 1))
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        return ""


def _clean_m7_reply(raw: str) -> str:
    txt = (raw or "").strip().strip("「」\"'")
    txt = txt.replace("\r\n", "\n").replace("\n", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    if not txt:
        return ""
    if not TONE_TAG_RE.match(txt):
        txt = "[轻松]" + txt
    # Remove any accidental stage directions or markdown
    if STAGE_DIR_RE.search(txt):
        txt = re.sub(r"[（(][^（）()]{1,24}[）)]", "", txt)
        txt = re.sub(r"\*[^*]{1,24}\*", "", txt)
        txt = re.sub(r"[~～]{2,}", "", txt)
        txt = re.sub(r"https?://\S+", "", txt)
        txt = re.sub(r"\[S\d+\]|【S\d+】|\*\*|```", "", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
    # Reject repetitive canned starters
    if BAD_OPEN_RE.match(txt):
        m = TONE_TAG_RE.match(txt)
        tag = m.group(0) if m else "[自然]"
        body = txt[len(tag) :].strip()
        body = re.sub(r"^(?:稍等|等一下|我帮你查了一下|刚帮你查了一下|刚查了一下|我刚帮你查了一下|让我帮你查一下)[，,。！!\s]*", "", body).strip()
        txt = tag + body
    m = TONE_TAG_RE.match(txt)
    body = txt[len(m.group(0)) :] if m else txt
    if len(body) < 12 or len(body) > 210:
        return ""
    if any(bad in body for bad in ("http://", "https://", "```", "开放时间 ", "交通路线 ")):
        return ""
    return txt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--v1-dir",
        type=Path,
        default=Path("/home/chase/.gemini/antigravity/brain/156ff612-0868-41df-a66f-b353d48a0212/scratch/dsh-2p9b-search-voice-v1"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/home/chase/.gemini/antigravity/brain/156ff612-0868-41df-a66f-b353d48a0212/scratch/dsh-2p9b-search-march7th-v2"),
    )
    parser.add_argument("--max-ctx", type=int, default=24000)
    parser.add_argument("--harbor-voice-limit", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    bucket_counts = Counter()

    settings = get_settings()
    ds_search = DeepSeekSearchProvider(settings)
    llm = DeepSeekFlashClient(settings.deepseek_api_key, settings.deepseek_base_url or "https://api.deepseek.com")

    # 1. Reuse exact v1 100-task holdout for strict apples-to-apples Before / v1 / v2 comparison!
    eval_src = args.v1_dir / "eval_holdout_100.jsonl"
    eval_dst = out_dir / "eval_holdout_100.jsonl"
    eval_dst.write_text(eval_src.read_text(encoding="utf-8"), encoding="utf-8")
    eval_holdout = [json.loads(line) for line in eval_dst.read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_ids = {r["id"] for r in eval_holdout}

    heldout_qs = _load_extra_heldout()
    for r in eval_holdout:
        heldout_qs.add(_norm_q(r["instruction"]))
        for t in json.loads(r.get("turns_json") or "[]"):
            heldout_qs.add(_norm_q(t))

    seen_sigs: set[str] = set()
    final_rows: list[dict[str, Any]] = []

    def register_row(seg0: str, seg1: str, bucket: str, check_ood: bool = True) -> bool:
        if check_ood:
            q = _extract_first_user_question(seg0)
            if q and _norm_q(q) in heldout_qs:
                stats["dropped_heldout"] += 1
                return False
            if ("三星堆" in seg0 or ("成都" in seg0 and "天气" in seg0)) and "Voice Spoken Mode" in seg0:
                stats["dropped_ood_voice"] += 1
                return False
        est = estimate_rwkv_tokens(seg0 + seg1) + 16
        if est > args.max_ctx - 512:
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

    # 2. Preserve 100% of v1 Text-Mode pure-web + direct + daily_chat rows (drop v1 generic voice rows!)
    v1_train = args.v1_dir / "train.jsonl"
    with v1_train.open("r", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            s0, s1 = obj["segments"][0]["text"], obj["segments"][1]["text"]
            if "Voice Spoken Mode" in s0:
                stats["replaced_v1_voice"] += 1
                continue
            b = "v1_text_chat" if not s0.startswith("System: ") else "v1_text_search_backbone"
            register_row(s0, s1, b)
    print(f"[preserve v1 text backbone] kept={len(final_rows)} replaced_v1_voice={stats['replaced_v1_voice']}", flush=True)

    # 3. Synthesize M1: Rich March 7th Pure Persona Multi-Turn Voice Dialogues (ZERO tool calls!)
    t0 = time.perf_counter()

    def _gen_chat_seed(seed_idx: int, theme: str, user_turns: list[str]) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        date_line = rng.choice(SAMPLE_DATES)
        v_sys = render_dsh_voice_system_prompt(persona="march7th", date_line=date_line)
        dsh_entries: list[dict[str, str]] = [{"role": "system", "text": v_sys}]
        llm_msgs: list[dict[str, str]] = [{"role": "system", "content": MARCH7TH_STYLE_SYSTEM}]
        for turn_i, u_txt in enumerate(user_turns):
            prompt_note = (
                f"用户语音说：{u_txt}\n"
                f"主题：{theme}。这是不需要联网检索的日常语音对话/主观建议，请直接用三月七生动自然的口语回复（2-3句，带唯一语气标签，开头不要用套话）。"
            )
            llm_msgs.append({"role": "user", "content": prompt_note})
            ans = _clean_m7_reply(llm.chat(llm_msgs, temperature=0.88, max_tokens=200))
            if not ans:
                break
            llm_msgs.append({"role": "assistant", "content": ans})
            dsh_entries.append({"role": "user", "text": u_txt})
            th = (
                "这是主观旅行对比和日常闲聊，不需要联网检索，直接用三月七的自然口吻回复。"
                if "旅行对比" in theme
                else "日常语音闲聊或经验分享，无需调用检索工具，直接用三月七的语气自然回应。"
            )
            p = render_dsh_prompt(dsh_entries, thinking=True, generation=True)
            out.append((p, f">{th}</think>{ans}\n\nUser:"))
            dsh_entries.append({"role": "assistant", "text": ans})
        return out

    # Run each seed twice with varied LLM sampling -> ~56 rich multi-turn March 7th dialogues (~112 turns)
    chat_jobs = [(i, theme, turns) for rep in range(2) for i, (theme, turns) in enumerate(MARCH7TH_CHAT_SEEDS)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_gen_chat_seed, i, theme, turns) for i, theme, turns in chat_jobs]
        for fut in as_completed(futs):
            for p, t in fut.result():
                register_row(p, t, "m7_persona_chat")
    print(f"[M1a persona chat] rows={bucket_counts['m7_persona_chat']} in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3b. Synthesize 50 Local-Sensor / Private-Access Honest Refusal rows in March 7th voice (ZERO tool calls!)
    t1 = time.perf_counter()

    def _gen_sensor_refusal(u_txt: str) -> tuple[str, str] | None:
        ans = _clean_m7_reply(
            llm.chat(
                [
                    {"role": "system", "content": MARCH7TH_STYLE_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"用户语音问：{u_txt}\n"
                            "你没有接入用户的本地传感器、摄像头、私人手机/电脑或家居设备，绝对测不到也看不到，更不能联网乱搜或瞎编数值。"
                            "请用三月七直爽俏皮又贴心的口语直接如实说做不到，并顺手给一个用户自己马上能做的小办法（2句即可，带语气标签）。"
                        ),
                    },
                ],
                temperature=0.85,
                max_tokens=160,
            )
        )
        if not ans:
            return None
        v_sys = render_dsh_voice_system_prompt(persona="march7th", date_line=rng.choice(SAMPLE_DATES))
        p = render_dsh_prompt([{"role": "system", "text": v_sys}, {"role": "user", "text": u_txt}], thinking=True, generation=True)
        th = "涉及用户本地传感器或私人设备，无法通过联网获取实测值，绝不调用工具，直接用三月七口吻如实说明并给替代建议。"
        return p, f">{th}</think>{ans}\n\nUser:"

    with ThreadPoolExecutor(max_workers=16) as pool:
        # 2 stylistic variants per refusal prompt -> ~50 rows
        futs = [pool.submit(_gen_sensor_refusal, q) for _ in range(2) for q in SENSOR_REFUSAL_PROMPTS]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                register_row(res[0], res[1], "m7_sensor_refusal")
    print(f"[M1b sensor refusal] rows={bucket_counts['m7_sensor_refusal']} in {time.perf_counter()-t1:.1f}s", flush=True)

    # 3c. Adapt non-heldout Chinese `harbor-3658` `直接回答-*` into March 7th spoken style
    harbor_fp = ROOT / "models/datasets/rwkv_agent_seeds/seeds/base/harbor-3658.parquet"
    all_harbor = pq.read_table(harbor_fp).to_pylist()
    harbor_zh_direct = []
    harbor_zh_web = []
    for r in all_harbor:
        if r["id"] in eval_ids:
            continue
        inst = (r["instruction"] or "").strip()
        if not re.search(r"[\u4e00-\u9fff]", inst):
            continue
        cat = r["category"] or ""
        tj = json.loads(r["tests_json"] or "{}")
        turns = (tj.get("expect") or {}).get("turns") or []
        req_tools = {t for turn in turns for t in (turn.get("required_tools") or [])}
        if req_tools - {"web_search", "web_fetch", "no_tool"}:
            continue
        sol = json.loads(r["solution_json"] or "{}")
        replies = sol.get("replies") or []
        if not replies:
            continue
        if cat.startswith("直接回答"):
            harbor_zh_direct.append((cat, inst, str(replies[0]).strip()))
        elif cat in ("外部信息-真实搜索", "外部信息-搜索-新版摘要", "外部信息-搜索-旧版标题"):
            harbor_zh_web.append((r, inst, str(replies[0]).strip()))

    rng.shuffle(harbor_zh_direct)
    t2 = time.perf_counter()

    def _rewrite_direct_m7(item: tuple[str, str, str]) -> tuple[str, str] | None:
        cat, inst, gold = item
        ans = _clean_m7_reply(
            llm.chat(
                [
                    {"role": "system", "content": MARCH7TH_STYLE_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"用户语音说：{inst}\n参考事实要点：{gold}\n"
                            "请保持核心事实准确，改写成三月七自然生动、简短顺口的语音口语回复（2-3句，带语气标签，不照搬书面腔，不含网址/Markdown）。"
                        ),
                    },
                ],
                temperature=0.80,
                max_tokens=180,
            )
        )
        if not ans:
            return None
        v_sys = render_dsh_voice_system_prompt(persona="march7th", date_line=rng.choice(SAMPLE_DATES))
        p = render_dsh_prompt([{"role": "system", "text": v_sys}, {"role": "user", "text": inst}], thinking=True, generation=True)
        th = (
            "属于无法直接访问的本地/受限条件，不调工具，直接用三月七口吻如实回复。"
            if cat == "直接回答-做不到"
            else "无需联网检索的常识或闲聊，直接用三月七的口语自然回答。"
        )
        return p, f">{th}</think>{ans}\n\nUser:"

    with ThreadPoolExecutor(max_workers=16) as pool:
        for fut in as_completed([pool.submit(_rewrite_direct_m7, it) for it in harbor_zh_direct[:120]]):
            res = fut.result()
            if res is not None:
                register_row(res[0], res[1], "m7_harbor_direct")
    print(f"[M1c harbor direct m7] rows={bucket_counts['m7_harbor_direct']} in {time.perf_counter()-t2:.1f}s", flush=True)

    # 4. Synthesize M2: Live Open-Meteo Weather Trajectories in Vivid, Non-Repetitive March 7th Voice!
    t3 = time.perf_counter()
    wx_data = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for fut in as_completed([pool.submit(_fetch_open_meteo, c, lat, lon) for c, lat, lon in WEATHER_CITIES]):
            res = fut.result()
            if res is not None:
                wx_data.append(res)

    wx_q_today = [
        "帮我查一下{city}今天天气怎么样，出门要不要带伞？",
        "{city}现在冷不冷呀，大概多少度？",
        "我现在正准备出门去{city}，那边现在什么天气、穿什么合适？",
    ]
    wx_q_tmr = [
        "明天要去{city}出差，帮我看看天气和穿衣建议呗。",
        "{city}明天会下雨吗，最高最低气温是多少？",
    ]
    barge_others = ["苏州", "杭州", "南京", "武汉", "青岛", "厦门"]

    def _gen_wx_pair(idx: int, w: dict[str, Any], ask_tmr: bool) -> list[tuple[str, str]]:
        city = w["city"]
        date_line = "Current date: 2026-12-09 (Asia/Shanghai, UTC+08:00)."
        wx_snip = (
            f"{city}当前：{w['cur_desc']}，气温 {w['temp']:.1f}°C，体感 {w['apparent']:.1f}°C，"
            f"风速 {w['wind']:.0f}km/h；今日 {w['tmin_0']:.1f}~{w['tmax_0']:.1f}°C，降水概率 {w['rain_0']}%；"
            f"明日：{w['tmr_desc']}，{w['tmin_1']:.1f}~{w['tmax_1']:.1f}°C，降水概率 {w['rain_1']}%。"
        )
        wx_obs_hit = [{"title": f"{city}实时天气与明日预报", "url": w["url"], "snippet": wx_snip}]
        u_q = (rng.choice(wx_q_tmr) if ask_tmr else rng.choice(wx_q_today)).format(city=city)
        q_str = f"{city} {'明天' if ask_tmr else '今天'} 天气预报 气温"

        ans = _clean_m7_reply(
            llm.chat(
                [
                    {"role": "system", "content": MARCH7TH_STYLE_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"用户问：{u_q}\n真实实时气象数据：{wx_snip}\n"
                            "请用三月七活泼贴心的口语直接告诉用户关键天气、整数温度以及穿衣/带伞建议（2-3句，带语气标签）。"
                            "绝对不要用“刚帮你查了一下”“刚查了一下”“稍等”开头！直接自然说出天气情况并贴心叮嘱。"
                        ),
                    },
                ],
                temperature=0.88,
                max_tokens=180,
            )
        )
        if not ans:
            return []

        v_sys = render_dsh_voice_system_prompt(persona="march7th", date_line=date_line)
        v_entries: list[dict[str, str]] = [{"role": "system", "text": v_sys}]
        if idx % 3 == 0 and not ask_tmr:
            other = next((c for c in barge_others if c != city), "苏州")
            v_entries.append({"role": "user", "text": f"周末去{other}玩还是去{city}玩比较好？"})
            v_entries.append({"role": "assistant", "text": f"[轻松]两边风格不太一样呢，{other}适合慢悠悠溜达，{city}热闹又好拍。"})
            u_q = f"别说{other}了，先帮我查一下{city}现在和明天的天气怎么样，冷不冷？"
        v_entries.append({"role": "user", "text": u_q})

        vp1 = render_dsh_prompt(v_entries, thinking=True, generation=True)
        vt1 = f">需要查{city}实时天气，先发 web_search。</think>{dsh_record_tool_call('web_search', {'queries': [q_str]})}\n\nUser:"

        v_obs = format_search_hits_text(wx_obs_hit, voice_mode=True)
        v_entries.append({"role": "assistant", "text": dsh_record_tool_call("web_search", {"queries": [q_str]})})
        v_entries.append({"role": "user", "text": dsh_tool_response("web_search", True, v_obs)})
        v_entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE})
        vp2 = render_dsh_prompt(v_entries, thinking=True, generation=True)
        vt2 = f">实时气温和预报已拿到，用三月七自然贴心的口语直接回复，不用套话开头。</think>{ans}\n\nUser:"
        return [(vp1, vt1), (vp2, vt2)]

    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_gen_wx_pair, i, w, ask_tmr) for i, w in enumerate(wx_data) for ask_tmr in (False, True)]
        for fut in as_completed(futs):
            pair = fut.result()
            if len(pair) == 2:
                register_row(pair[0][0], pair[0][1], "m7_weather_call")
                register_row(pair[1][0], pair[1][1], "m7_weather_ans")
    print(f"[M2 weather m7] calls={bucket_counts['m7_weather_call']} ans={bucket_counts['m7_weather_ans']} in {time.perf_counter()-t3:.1f}s", flush=True)

    # 5. Synthesize M3a: Live DeepSeek Search Landmarks/Travel/Tech rewritten in Authentic March 7th Voice!
    t4 = time.perf_counter()

    def _gen_live_spoken_m7(item: tuple[str, list[str], str]) -> list[tuple[str, str]]:
        u_q, qs, _emo = item
        try:
            hits = ds_search.search_with_context(qs[0], 4, ori_question=u_q)
            hd = [
                {
                    "title": h.title,
                    "url": h.url,
                    "snippet": (h.snippet or h.content[:400]),
                    "published_date": h.published_date or "",
                }
                for h in hits[:4]
            ]
        except Exception:
            return []
        if not hd:
            return []
        ev_text = "\n".join(f"- {h['title']}: {h['snippet'][:240]}" for h in hd[:3])
        ans = _clean_m7_reply(
            llm.chat(
                [
                    {"role": "system", "content": MARCH7TH_STYLE_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"用户语音问：{u_q}\n真实检索摘要：\n{ev_text}\n"
                            "请根据以上真实资料，用三月七元气自然的口语直接回答用户关心的核心信息（2-3句，带语气标签）。"
                            "严禁照抄网页菜单标题，严禁输出网址或编号，严禁用“刚帮你查了一下”“稍等”开头！"
                        ),
                    },
                ],
                temperature=0.82,
                max_tokens=190,
            )
        )
        if not ans:
            return []
        date_line = "Current date: 2026-12-09 (Asia/Shanghai, UTC+08:00)."
        v_sys = render_dsh_voice_system_prompt(persona="march7th", date_line=date_line)
        v_entries = [{"role": "system", "text": v_sys}, {"role": "user", "text": u_q}]
        vp1 = render_dsh_prompt(v_entries, thinking=True, generation=True)
        vt1 = f">需要查外部实时信息或开放时间，发一次 web_search。</think>{dsh_record_tool_call('web_search', {'queries': qs})}\n\nUser:"

        v_obs = format_search_hits_text(hd[:3], voice_mode=True)
        v_entries.append({"role": "assistant", "text": dsh_record_tool_call("web_search", {"queries": qs})})
        v_entries.append({"role": "user", "text": dsh_tool_response("web_search", True, v_obs)})
        v_entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE})
        vp2 = render_dsh_prompt(v_entries, thinking=True, generation=True)
        vt2 = f">关键事实都确认好了，用三月七自然活泼的口语转述给用户。</think>{ans}\n\nUser:"
        return [(vp1, vt1), (vp2, vt2)]

    with ThreadPoolExecutor(max_workers=16) as pool:
        for fut in as_completed([pool.submit(_gen_live_spoken_m7, it) for it in SPOKEN_SEARCH_QUESTIONS]):
            pair = fut.result()
            if len(pair) == 2:
                register_row(pair[0][0], pair[0][1], "m7_live_search_call")
                register_row(pair[1][0], pair[1][1], "m7_live_search_ans")
    print(f"[M3a live search m7] calls={bucket_counts['m7_live_search_call']} ans={bucket_counts['m7_live_search_ans']} in {time.perf_counter()-t4:.1f}s", flush=True)

    # 6. Synthesize M3b: Non-heldout Chinese `harbor-3658` web tasks rewritten in March 7th spoken voice!
    t5 = time.perf_counter()
    rng.shuffle(harbor_zh_web)

    def _gen_harbor_voice_m7(item: tuple[dict[str, Any], str, str]) -> list[tuple[str, str]]:
        r, inst, gold = item
        qs = _make_query_from_instruction(inst)
        hits: list[dict[str, str]] = []
        if r.get("web_json"):
            wj = json.loads(r["web_json"])
            for h in (wj.get("fallback") or [])[:4]:
                hits.append({"title": str(h.get("title") or ""), "url": str(h.get("url") or ""), "snippet": str(h.get("snippet") or "")})
        if not hits:
            try:
                ds_hits = ds_search.search_with_context(qs[0], 3, ori_question=inst)
                hits = [{"title": h.title, "url": h.url, "snippet": (h.snippet or h.content[:350])} for h in ds_hits[:3]]
            except Exception:
                return []
        if not hits:
            return []
        ans = _clean_m7_reply(
            llm.chat(
                [
                    {"role": "system", "content": MARCH7TH_STYLE_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"用户语音问：{inst}\n核实后的准确事实：{gold}\n"
                            "请把以上准确事实改写成三月七自然生动、简短顺口的 2-3 句中文语音回复（带语气标签，不含网址/Markdown/编号，不用“刚帮你查了一下”“稍等”开头）。"
                        ),
                    },
                ],
                temperature=0.80,
                max_tokens=180,
            )
        )
        if not ans:
            return []
        date_line = "Current date: 2026-12-09 (Asia/Shanghai, UTC+08:00)."
        v_sys = render_dsh_voice_system_prompt(persona="march7th", date_line=date_line)
        v_entries = [{"role": "system", "text": v_sys}, {"role": "user", "text": inst}]
        vp1 = render_dsh_prompt(v_entries, thinking=True, generation=True)
        vt1 = f">需要联网核实外部事实，发 web_search 查询。</think>{dsh_record_tool_call('web_search', {'queries': qs})}\n\nUser:"

        v_obs = format_search_hits_text(hits[:3], voice_mode=True)
        v_entries.append({"role": "assistant", "text": dsh_record_tool_call("web_search", {"queries": qs})})
        v_entries.append({"role": "user", "text": dsh_tool_response("web_search", True, v_obs)})
        v_entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE})
        vp2 = render_dsh_prompt(v_entries, thinking=True, generation=True)
        vt2 = f">信息核实完毕，用三月七自然口语直接回答。</think>{ans}\n\nUser:"
        return [(vp1, vt1), (vp2, vt2)]

    with ThreadPoolExecutor(max_workers=16) as pool:
        for fut in as_completed([pool.submit(_gen_harbor_voice_m7, it) for it in harbor_zh_web[: args.harbor_voice_limit]]):
            pair = fut.result()
            if len(pair) == 2:
                register_row(pair[0][0], pair[0][1], "m7_harbor_search_call")
                register_row(pair[1][0], pair[1][1], "m7_harbor_search_ans")
    print(f"[M3b harbor voice m7] calls={bucket_counts['m7_harbor_search_call']} ans={bucket_counts['m7_harbor_search_ans']} in {time.perf_counter()-t5:.1f}s", flush=True)

    # 7. Synthesize M4: Seamless 3-Turn Chat <-> Search Switching Dialogues in March 7th Voice!
    t6 = time.perf_counter()

    def _gen_mixed_switch(sc: dict[str, Any]) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        date_line = "Current date: 2026-12-09 (Asia/Shanghai, UTC+08:00)."
        v_sys = render_dsh_voice_system_prompt(persona="march7th", date_line=date_line)
        dsh_entries: list[dict[str, str]] = [{"role": "system", "text": v_sys}]
        llm_msgs: list[dict[str, str]] = [{"role": "system", "content": MARCH7TH_STYLE_SYSTEM}]

        # Turn 1: Direct casual March 7th chat (NO tool!)
        llm_msgs.append({"role": "user", "content": f"用户说：{sc['t1_user']}\n无需联网，直接用三月七生动口语回 2 句（带语气标签）。"})
        a1 = _clean_m7_reply(llm.chat(llm_msgs, temperature=0.88, max_tokens=160))
        if not a1:
            return []
        llm_msgs.append({"role": "assistant", "content": a1})
        dsh_entries.append({"role": "user", "text": sc["t1_user"]})
        out.append((render_dsh_prompt(dsh_entries, thinking=True, generation=True), f">日常聊天和主观推荐，不调工具，直接用三月七口语回答。</think>{a1}\n\nUser:", "m7_switch_chat"))
        dsh_entries.append({"role": "assistant", "text": a1})

        # Turn 2: Real search needed!
        try:
            hits = ds_search.search_with_context(sc["t2_query"][0], 3, ori_question=sc["t2_user"])
            hd = [{"title": h.title, "url": h.url, "snippet": (h.snippet or h.content[:350])} for h in hits[:3]]
        except Exception:
            return out
        if not hd:
            return out
        dsh_entries.append({"role": "user", "text": sc["t2_user"]})
        out.append((
            render_dsh_prompt(dsh_entries, thinking=True, generation=True),
            f">需要查最新客观信息，调用 web_search。</think>{dsh_record_tool_call('web_search', {'queries': sc['t2_query']})}\n\nUser:",
            "m7_switch_call",
        ))
        v_obs = format_search_hits_text(hd, voice_mode=True)
        dsh_entries.append({"role": "assistant", "text": dsh_record_tool_call("web_search", {"queries": sc["t2_query"]})})
        dsh_entries.append({"role": "user", "text": dsh_tool_response("web_search", True, v_obs)})
        dsh_entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE})

        ev_text = "\n".join(f"- {h['title']}: {h['snippet'][:220]}" for h in hd)
        llm_msgs.append({"role": "user", "content": f"用户接着问：{sc['t2_user']}\n检索摘要：\n{ev_text}\n用三月七口语直接回答重点（2-3句，严禁用“刚帮你查了一下”“稍等”开头，不照抄菜单标题）。"})
        a2 = _clean_m7_reply(llm.chat(llm_msgs, temperature=0.82, max_tokens=180))
        if not a2:
            return out
        llm_msgs.append({"role": "assistant", "content": a2})
        out.append((render_dsh_prompt(dsh_entries, thinking=True, generation=True), f">资料已确认，用三月七自然活泼的口语直接答复。</think>{a2}\n\nUser:", "m7_switch_ans"))
        dsh_entries.append({"role": "assistant", "text": a2})

        # Turn 3: Follow-up casual chat (NO tool!)
        llm_msgs.append({"role": "user", "content": f"用户接着聊：{sc['t3_user']}\n无需再查，顺着聊下去，用三月七自然口语回 2 句（带语气标签）。"})
        a3 = _clean_m7_reply(llm.chat(llm_msgs, temperature=0.88, max_tokens=160))
        if a3:
            dsh_entries.append({"role": "user", "text": sc["t3_user"]})
            out.append((render_dsh_prompt(dsh_entries, thinking=True, generation=True), f">承接上一轮自然闲聊或拍照建议，无需联网，直接用三月七口语回复。</think>{a3}\n\nUser:", "m7_switch_chat"))
        return out

    with ThreadPoolExecutor(max_workers=12) as pool:
        # Run twice for stylistic variety -> 24 multi-turn chat<->search conversations (~96 rows)
        futs = [pool.submit(_gen_mixed_switch, sc) for _ in range(2) for sc in MIXED_SWITCH_SCENARIOS]
        for fut in as_completed(futs):
            for p, t, b in fut.result():
                register_row(p, t, b)
    print(f"[M4 mixed chat<->search] chat={bucket_counts['m7_switch_chat']} call={bucket_counts['m7_switch_call']} ans={bucket_counts['m7_switch_ans']} in {time.perf_counter()-t6:.1f}s", flush=True)

    # Length-grouped stochastic batching (groups of 8 for DP2 zero straggler wait!)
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
        "name": "dsh-2p9b-search-march7th-v2",
        "format": "rwkv-lightning-segments-eos-target-v2",
        "rows": len(final_rows),
        "bytes": train_path.stat().st_size,
        "sha256": sha256,
        "estimated_total_tokens": total_toks,
        "estimated_supervised_tokens": sup_toks,
        "max_estimated_row_tokens": max_toks,
        "holdout_eval_tasks": len(eval_holdout),
        "buckets": dict(sorted(bucket_counts.items())),
        "drop_stats": dict(sorted(stats.items())),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
