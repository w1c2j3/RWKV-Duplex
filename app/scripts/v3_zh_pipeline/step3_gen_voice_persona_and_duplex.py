#!/usr/bin/env python3
"""Step 3: Generate March 7th Core Persona Daily Chat (900), Local Refusals (300), and 3-6 Turn Duplex/ASR-Noise Dialogues (~1,500 rows)."""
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
    apply_sensevoice_asr_noise,
    dsh_record_tool_call,
    dsh_tool_response,
    format_meteo_tool_body,
    format_search_hits_text,
    norm_text_for_dedup,
    validate_voice_answer,
    validate_voice_query,
    validate_voice_think,
)
from golden_seeds import (
    GOLDEN_PERSONA_AND_REFUSAL_EXAMPLES,
    MARCH7TH_STYLE_SPEC,
    OPENING_DIVERSITY_DIRECTIVES,
    WEATHER_CITIES,
)

WORKERS_LLM = 24


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_jsonl(path: Path, row: dict[str, Any], lock: threading.Lock) -> None:
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


# ---------------------------------------------------------------------------
# Bucket 6a: March 7th Core Persona Daily Chat (900 unique turns across 10 domains)
# ---------------------------------------------------------------------------
PERSONA_DOMAINS: list[tuple[str, int, bool, str]] = [
    ("情绪共情与职场解压", 100, False, "加班疲惫、汇报紧张、改稿崩心态、周末不想动、面试焦虑、失眠烦躁等需要温暖共情和轻松安慰的日常倾诉（避开“连着加了好几天班，感觉脑子都快转不动了”）"),
    ("拍照构图与光线技巧", 95, True, "手机/相机拍风景、逆光、美食、宠物、阴天、夕阳、自拍、双人合照的实用准确技巧（必须符合物理光学常识，绝不胡说把ISO拉到最高；严格避开“夜景人像光线很暗”）"),
    ("旅行散心与城市主观推荐", 95, True, "国内各地周末游、海边/古镇/山野风格对比、独行攻略、行李精简、旅途拍照节奏（严格避开“杭州和成都”）"),
    ("美食家常菜与饮品选择", 95, False, "晚饭吃啥、点外卖纠结、咖啡奶茶搭配、简单快手菜做法、夜宵推荐、减脂餐灵感（严格避开“番茄炒蛋和红烧排骨”）"),
    ("习惯养成与学习效率", 95, False, "治拖延症、早起早睡、坚持健身、背单词、写论文开不了头、专注力保持、断舍离收拾房间"),
    ("无需联网的生活科学常识", 90, False, "冬天眼镜起雾、切洋葱流泪、微波炉忌讳、冰箱除味、羽绒服清洗、静电消除、咖啡提神原理等经典通识"),
    ("日常口算与生活小账", 85, False, "聚餐AA分账、超市满减折扣、房租水电均摊、换算公里/分钟/汇率心算、存钱计划（严格避开348块4人AA；思考中务必写清精确计算步骤保证100%算对！）"),
    ("影视动漫书单与兴趣闲聊", 85, False, "剧荒片荒推荐方向、看书听播客习惯、周末宅家仪式感、养猫养花、逛展听歌的心情分享"),
    ("社交沟通与送礼小主意", 85, False, "给朋友/长辈/同事挑生日礼物、聚会破冰、委婉拒绝不合理请求、夸人怎么说自然、异地维持联系"),
    ("三月七轻松互动与日常问候", 95, True, "早安晚安问候、聊今天心情、问三月七平时喜欢干嘛、分享旅途好心情、轻松开玩笑（可自然带一点爱拍照/记录生活的角色感，绝不浮夸油腻；避开“刚拍完照吗”）"),
]


def build_bucket6a_persona(
    client: DeepSeekV4ProClient,
    guard: LeakageGuard,
    target_total: int = 900,
) -> Path:
    meta_fp = OUT_DIR / "meta_bucket6a_persona.jsonl"
    existing = load_jsonl(meta_fp)
    seen = {norm_text_for_dedup(r["user"]) for r in existing}
    print(f"[B6a-Persona] existing={len(existing)}, target={target_total}")
    if len(existing) >= target_total:
        return meta_fp

    lock = threading.Lock()
    done_cnt = len(existing)

    def gen_batch(dom: str, allow_rp: bool, desc: str, batch_i: int, batch_n: int) -> None:
        nonlocal done_cnt
        if done_cnt >= target_total + 40:
            return
        directive = OPENING_DIVERSITY_DIRECTIVES[(batch_i + len(dom)) % len(OPENING_DIVERSITY_DIRECTIVES)]
        rp_rule = (
            "本领域允许极少数（最多 1–2 条）自然带一点喜欢拍照/本姑娘的轻梗，其余保持自然真诚好友口吻。"
            if allow_rp
            else "本领域**严禁**出现“本姑娘”“星穹列车”“帕姆”“丹恒”“姬子”等任何角色词，保持自然轻快的三月七好友声线即可。"
        )
        math_rule = (
            "特别注意：所有数字口算必须在 think 里写出算式并反复验算，确保 answer 里的得数 100% 精确无误！"
            if "口算" in dom
            else ""
        )
        sys_msg = MARCH7TH_STYLE_SPEC + "\n\n" + GOLDEN_PERSONA_AND_REFUSAL_EXAMPLES
        user_msg = (
            f"{directive}\n{rp_rule}\n{math_rule}\n\n"
            f"领域：{dom}\n说明：{desc}\n这是第 {batch_i + 1} 批，请生成 {batch_n} 条**完全不重复、场景各异、绝不用相同前两字开头**的中文语音日常对话（无需调用任何工具）。\n"
            "严格要求：\n"
            "1. 每条 user 是自然中文口语（10–42字），其中约 20% 模拟真实语音识别（可去掉标点或带“那个/呃”口语词）。\n"
            "2. 每条 think 是 16–45 字针对当轮具体话题的真实短思考（绝不复用相同模板句！）。\n"
            "3. 每条 answer 必须以 `[自然]`/`[轻松]`/`[关切]`/`[认真]` 之一开头，42–115 字顺口中文，**这批内任意两条 answer 前两个字绝对不能相同**！\n"
            "4. 禁止使用“这个/哎呀/嘿嘿”作为批量惯用开头，控制“呀”出现不超过 2 条。\n"
            '仅输出 JSON 数组：[{"user": "...", "think": "...", "answer": "[自然]..."}]'
        )
        try:
            arr = client.chat_json(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                max_tokens=4096,
                temperature=0.88,
                thinking=("口算" in dom),
                reasoning_effort="low" if ("口算" in dom) else None,
            )
        except Exception as e:
            print(f"[B6a-Persona] batch err ({dom} #{batch_i}): {e}")
            return
        if not isinstance(arr, list):
            return
        for k, it in enumerate(arr):
            if not isinstance(it, dict):
                continue
            u = str(it.get("user") or "").strip()
            th = str(it.get("think") or "").strip()
            ans = str(it.get("answer") or "").strip()
            if len(u) < 7 or len(u) > 75:
                continue
            if not validate_voice_think(th)[0]:
                continue
            if not validate_voice_answer(ans, after_tool=False, allow_roleplay=allow_rp)[0]:
                continue
            if guard.is_leaked(u + "\n" + ans, voice_mode=True)[0]:
                continue
            nk = norm_text_for_dedup(u)
            with lock:
                if nk in seen:
                    continue
                seen.add(nk)
                rec = {
                    "id": f"b6p_{done_cnt:04d}",
                    "bucket": "b6_voice_persona_chat",
                    "domain": dom,
                    "allow_roleplay": allow_rp,
                    "date_line": SAMPLE_DATES[done_cnt % len(SAMPLE_DATES)],
                    "user": u,
                    "think": th,
                    "answer": ans,
                }
                done_cnt += 1
            append_jsonl(meta_fp, rec, lock)

    jobs = []
    for dom, target_n, allow_rp, desc in PERSONA_DOMAINS:
        n_batches = max(9, (int(target_n * 1.35) + 9) // 10)
        for bi in range(n_batches):
            jobs.append((dom, allow_rp, desc, bi, 10))

    with ThreadPoolExecutor(max_workers=WORKERS_LLM) as ex:
        futs = [ex.submit(gen_batch, *j) for j in jobs]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception:
                pass
            if done_cnt >= target_total + 40:
                break

    total = len(load_jsonl(meta_fp))
    print(f"[B6a-Persona] DONE: {total} unique daily persona rows")
    return meta_fp


# ---------------------------------------------------------------------------
# Bucket 6b: Local Sensor / Private Device / Physical Action Refusals (300 unique rows)
# ---------------------------------------------------------------------------
REFUSAL_CATS: list[tuple[str, int, str]] = [
    ("室内环境传感器实测", 32, "测房间PM2.5、二氧化碳浓度、卧室温度、浴室湿度、窗边照度、书房分贝噪音（严禁提客厅湿度！）"),
    ("私人聊天与邮件读取", 32, "看微信未读消息、翻QQ群聊天记录、查手机短信验证码、读公司邮箱新邮件、听朋友发来的语音（严禁提老板微信语音！）"),
    ("实体家电与智能家居控制", 32, "帮我关客厅灯、启动扫地机器人、开热水器、拉窗帘、把电视换台、关加湿器（严禁提卧室空调调到二十六度！）"),
    ("本地电脑与手机文件操作", 30, "打开D盘Excel修改、看桌面刚写的PPT、帮我删手机相册截图、清理电脑C盘垃圾"),
    ("个人财务账户与私密订单", 30, "查银行卡余额、看支付宝账单、查医保个人账户余额、看我刚买的快递到哪了、查信用卡还剩多少额度"),
    ("现场视觉与实物状态查看", 30, "看窗外下雨没、看我家猫/狗在干嘛、看锅里汤溢出来没、看今天穿搭显不显胖、看书包拉链拉没拉"),
    ("味觉嗅觉触觉与物理体验", 28, "尝一下红烧肉咸不咸、闻闻牛奶过没过期、摸摸杯子烫不烫手、判断这件羽绒服手感厚不厚"),
    ("身体体征与穿戴设备实测", 28, "测我现在心率多少、查昨晚深度睡眠几小时、看今天走了多少步、测体温发没发烧、量血压"),
    ("物理尺寸重量与网络实测", 28, "量书桌长宽、称桌上的快递多重、测我家现在Wi-Fi下行网速多少兆、量客厅墙面多高"),
    ("现实代操作与实体代办", 28, "帮我直接下单点杯奶茶、帮我打辆网约车、帮我发条朋友圈、帮我给快递员回电话、直接设明天七点闹钟响铃"),
    ("公司内网与私有系统查询", 26, "登公司OA看审批进度、进学校教务系统查我这学期绩点、看公司内网值班表、登医院系统查我的体检报告"),
    ("楼下与周边实时微观状态", 26, "看楼下快递柜空不空、看小区地下车库还剩几个车位、看电梯现在停几楼、看楼下理发店现在排不排队"),
]


def build_bucket6b_refusal(
    client: DeepSeekV4ProClient,
    guard: LeakageGuard,
    target_total: int = 300,
) -> Path:
    meta_fp = OUT_DIR / "meta_bucket6b_refusal.jsonl"
    existing = load_jsonl(meta_fp)
    seen = {norm_text_for_dedup(r["user"]) for r in existing}
    print(f"[B6b-Refusal] existing={len(existing)}, target={target_total}")
    if len(existing) >= target_total:
        return meta_fp

    lock = threading.Lock()
    done_cnt = len(existing)

    def gen_ref_batch(cat: str, desc: str, bi: int, bn: int) -> None:
        nonlocal done_cnt
        if done_cnt >= target_total + 25:
            return
        directive = OPENING_DIVERSITY_DIRECTIVES[(bi + len(cat)) % len(OPENING_DIVERSITY_DIRECTIVES)]
        sys_msg = MARCH7TH_STYLE_SPEC + "\n\n" + GOLDEN_PERSONA_AND_REFUSAL_EXAMPLES
        user_msg = (
            f"{directive}\n\n"
            f"类别：{cat}\n说明：{desc}\n"
            f"请生成 {bn} 条用户要求语音助手做「本地传感器实测/访问私人设备/物理控制」的口语请求，以及三月七**不调工具、如实说明边界并给实用替代建议**的自然口播回复。\n"
            "严格要求：\n"
            "1. 严禁涉及：客厅湿度、老板微信语音、卧室空调调26度。\n"
            "2. **严禁**反复用“哎呀这个我可真测不了/看不了”开头！这批内每条回复开头两字必须完全不同，表达方式各异（直接说明没连传感器/没权限/看不到，加一句贴心又具体的替代办法）。\n"
            "3. 不出现“本姑娘/星穹列车/帕姆”，不调用任何工具。\n"
            "4. think 为 16–45 字针对当条请求的具体思考（明确指出该请求依赖本地设备/私有权限，联网查不到，绝不调工具）。\n"
            '仅输出 JSON 数组：[{"user": "...", "think": "...", "answer": "[自然]..."}]'
        )
        try:
            arr = client.chat_json(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                max_tokens=3200,
                temperature=0.85,
                thinking=True,
                reasoning_effort="low",
            )
        except Exception as e:
            print(f"[B6b-Refusal] err ({cat}): {e}")
            return
        if not isinstance(arr, list):
            return
        for it in arr:
            if not isinstance(it, dict):
                continue
            u = str(it.get("user") or "").strip()
            th = str(it.get("think") or "").strip()
            ans = str(it.get("answer") or "").strip()
            if len(u) < 7 or len(u) > 70:
                continue
            if not validate_voice_think(th)[0]:
                continue
            if not validate_voice_answer(ans, after_tool=False, allow_roleplay=False)[0]:
                continue
            if guard.is_leaked(u + "\n" + ans, voice_mode=True)[0]:
                continue
            nk = norm_text_for_dedup(u)
            with lock:
                if nk in seen:
                    continue
                seen.add(nk)
                rec = {
                    "id": f"b6r_{done_cnt:04d}",
                    "bucket": "b6_voice_sensor_refusal",
                    "domain": cat,
                    "allow_roleplay": False,
                    "date_line": SAMPLE_DATES[done_cnt % len(SAMPLE_DATES)],
                    "user": u,
                    "think": th,
                    "answer": ans,
                }
                done_cnt += 1
            append_jsonl(meta_fp, rec, lock)

    jobs = []
    for cat, cnt, desc in REFUSAL_CATS:
        n_b = max(2, (int(cnt * 1.25) + 14) // 15)
        for bi in range(n_b):
            jobs.append((cat, desc, bi, 15))

    with ThreadPoolExecutor(max_workers=WORKERS_LLM) as ex:
        list(ex.map(lambda j: gen_ref_batch(*j), jobs))

    total = len(load_jsonl(meta_fp))
    print(f"[B6b-Refusal] DONE: {total} unique local refusal rows")
    return meta_fp


# ---------------------------------------------------------------------------
# Bucket 5: 3-6 Turn Full-Duplex Multi-Turn Dialogues + Ellipsis + Barge-in + 25% ASR Noise (~1,500 rows)
# ---------------------------------------------------------------------------
def build_bucket5_multiturn_duplex(
    client: DeepSeekV4ProClient,
    tools: LiveToolCache,
    guard: LeakageGuard,
    b1_meta_fp: Path,
    b3_meta_fp: Path,
    target_dialogues: int = 340,
) -> Path:
    """Each 3-4 turn dialogue unfolds into 4-5 supervised step rows -> ~340 dialogues = ~1,500 rows!"""
    meta_fp = OUT_DIR / "meta_bucket5_multiturn_duplex.jsonl"
    existing = load_jsonl(meta_fp)
    existing_ids = {r["id"] for r in existing}
    print(f"[B5-MultiTurn] existing dialogues={len(existing)}, target={target_dialogues}")
    if len(existing) >= target_dialogues:
        return meta_fp

    b1_items = load_jsonl(b1_meta_fp)
    b3_items = load_jsonl(b3_meta_fp)
    rng = random.Random(20261212)
    rng.shuffle(b1_items)
    rng.shuffle(b3_items)

    # Build grounded multi-turn blueprints across all available B1 items until target reached
    blueprints = []
    for i in range(min(len(b1_items), 620)):
        b1 = b1_items[i]
        b3 = b3_items[i % len(b3_items)] if b3_items else None
        pattern = i % 3
        rid = f"b5_{i:04d}"
        if rid in existing_ids:
            continue
        blueprints.append((rid, i, pattern, b1, b3))

    lock = threading.Lock()
    done_cnt = len(existing)

    def gen_dialogue(rid: str, idx: int, pattern: int, b1: dict[str, Any], b3: dict[str, Any] | None) -> None:
        nonlocal done_cnt
        if done_cnt >= target_dialogues + 35:
            return
        local_rng = random.Random(20261212 + idx)
        directive = OPENING_DIVERSITY_DIRECTIVES[idx % len(OPENING_DIVERSITY_DIRECTIVES)]
        sys_msg = MARCH7TH_STYLE_SPEC

        if pattern == 0 or b3 is None:
            # 4-turn dialogue: T1 casual topic intro (no tool) -> T2 elliptical live search (uses b1 evidence!) -> T3 follow-up on same answer (no tool) -> T4 casual wrap-up (no tool)
            # Unfolds into 5 supervised steps: T1 ans, T2 call, T2 ans, T3 ans, T4 ans!
            prompt = (
                f"{directive}\n\n"
                f"请基于下面这条**已真实核实**的搜索素材，编写一段自然流畅的 **4 轮全双工中文语音对话**（用户与三月七聊天）：\n"
                f"真实素材主题：{b1['user']}\n"
                f"可用关键词：{json.dumps(b1['queries'], ensure_ascii=False)}\n"
                f"真实搜索结果节选：\n{b1['tool_body'][:1800]}\n\n"
                "对话结构严格如下：\n"
                "- 第 1 轮（不调工具）：用户先自然聊起相关背景/计划（不直接问检索问题），三月七轻松接话回应。\n"
                "- 第 2 轮（调用 web_search）：用户顺势提出**省略主语或自然承接的口语追问**（需要查上面素材的事实），三月七先出精炼关键词 web_search，再根据真实搜索结果自然口播答复。\n"
                "- 第 3 轮（不调工具）：用户围绕第 2 轮的答案追问一句主观建议、经验对比或情绪感叹，三月七无需再查工具，直接结合上下文自然回应。\n"
                "- 第 4 轮（不调工具）：用户轻松收尾或聊到下一步小打算，三月七温暖简短收尾。\n\n"
                "硬性规范：\n"
                "- 每一轮的 think 都必须是 16–45 字针对当轮的真实思考，绝不重复模板。\n"
                "- 4 轮的 4 个 answer 开头前两字必须互不相同，绝不出现“稍等/刚帮你查/我记得/我知道”或 URL/Markdown。\n"
                "- 严格输出 JSON：\n"
                '{"turns": [\n'
                '  {"user": "...", "need_tool": false, "think": "...", "answer": "[轻松]..."},\n'
                '  {"user": "...", "need_tool": true, "think_call": "...", "queries": ["关键词"], "think_ans": "...", "answer": "[自然]..."},\n'
                '  {"user": "...", "need_tool": false, "think": "...", "answer": "[自然]..."},\n'
                '  {"user": "...", "need_tool": false, "think": "...", "answer": "[轻松]..."}\n'
                "]}"
            )
            tool_map = {1: b1["tool_body"]}
        elif pattern == 1:
            # 4-turn barge-in dialogue: T1 casual chat -> T2 sudden barge-in to live weather (b3!) -> T3 elliptical dressing/umbrella follow-up (no tool, uses T2 weather!) -> T4 casual wrap
            # Unfolds into 5 supervised steps!
            prompt = (
                f"{directive}\n\n"
                f"请基于下面这条**真实 Open-Meteo 气象数据**，编写一段含**中途打断切题**的 **4 轮全双工中文语音对话**：\n"
                f"真实气象城市：{b3['city']}\n"
                f"真实气象数据：\n{b3['tool_body'][:1500]}\n\n"
                "对话结构严格如下：\n"
                "- 第 1 轮（不调工具）：用户先聊一个轻松的出行前准备/纠结话题（比如收拾箱子或选路线），三月七自然回复。\n"
                "- 第 2 轮（中途打断 + web_search）：用户突然打断切题（如“先别说那个了，帮我看看XX那边这两天天气怎么样”），三月七立刻发精炼关键词 web_search，然后基于真实气象数据自然口播温度和天气。\n"
                "- 第 3 轮（省略追问，不调工具）：用户顺着天气追问一句穿衣、带伞、鞋子或防风问题（如“那晚上出门穿卫衣够吗”），三月七直接基于刚查到的真实温度给出贴心建议，不再重复调工具。\n"
                "- 第 4 轮（不调工具）：用户道谢或补一句轻松吐槽，三月七自然暖心回应。\n\n"
                "硬性规范：4 轮 answer 开头两字互不相同，严禁套话、严禁“本姑娘/列车/帕姆”，每轮 think 为 16–45 字真实思考。\n"
                '仅输出 JSON：{"turns": [\n'
                '  {"user": "...", "need_tool": false, "think": "...", "answer": "[轻松]..."},\n'
                '  {"user": "...", "need_tool": true, "think_call": "...", "queries": ["城市 关键词"], "think_ans": "...", "answer": "[自然]..."},\n'
                '  {"user": "...", "need_tool": false, "think": "...", "answer": "[关切]..."},\n'
                '  {"user": "...", "need_tool": false, "think": "...", "answer": "[轻松]..."}\n'
                "]}"
            )
            tool_map = {1: b3["tool_body"]}
        else:
            # 3-turn dual-tool switch dialogue: T1 live search (b1!) -> T2 casual reaction (no tool) -> T3 topic-switch live weather (b3!)
            # Unfolds into 5 supervised steps: T1 call, T1 ans, T2 ans, T3 call, T3 ans!
            prompt = (
                f"{directive}\n\n"
                f"请结合以下两条**真实联网证据**，编写一段 **3 轮跨话题双检索中文语音对话**：\n"
                f"证据 A（知识/生活检索）：原问题「{b1['user']}」\n{b1['tool_body'][:1400]}\n\n"
                f"证据 B（{b3['city']}实时天气）：\n{b3['tool_body'][:1100]}\n\n"
                "对话结构严格如下：\n"
                "- 第 1 轮（web_search 证据 A）：用户自然口语提问证据 A 的事实，三月七发精炼关键词 web_search 后自然口播回答。\n"
                "- 第 2 轮（不调工具）：用户对第 1 轮结果随口感叹或问一句主观建议，三月七轻松自然接话。\n"
                "- 第 3 轮（切换话题 + web_search 证据 B）：用户顺手切话题问起 {b3['city']} 的天气/穿衣，三月七发精炼关键词 web_search 后基于证据 B 真实气温口播答复。\n\n"
                "硬性规范：3 轮 answer 开头两字互不相同，严禁套话、严禁“我记得/我知道”，严禁“本姑娘/列车/帕姆”，每步 think 为 16–45 字真实思考。\n"
                '仅输出 JSON：{"turns": [\n'
                '  {"user": "...", "need_tool": true, "think_call": "...", "queries": ["关键词"], "think_ans": "...", "answer": "[自然]..."},\n'
                '  {"user": "...", "need_tool": false, "think": "...", "answer": "[轻松]..."},\n'
                '  {"user": "...", "need_tool": true, "think_call": "...", "queries": ["城市 关键词"], "think_ans": "...", "answer": "[关切]..."}\n'
                "]}"
            )
            tool_map = {0: b1["tool_body"], 2: b3["tool_body"]}

        try:
            obj = client.chat_json(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
                max_tokens=3200,
                temperature=0.75,
                thinking=True,
                reasoning_effort="low",
            )
        except Exception:
            return
        if not isinstance(obj, dict) or not isinstance(obj.get("turns"), list):
            return
        turns = obj["turns"]
        expected_len = 3 if pattern == 2 else 4
        if len(turns) != expected_len:
            return

        # Validate EVERY turn strictly & apply realistic SenseVoice ASR noise to ~25% of user turns!
        cleaned_turns = []
        used_starts = set()
        for ti, tr in enumerate(turns):
            if not isinstance(tr, dict):
                return
            u = str(tr.get("user") or "").strip()
            if len(u) < 5 or len(u) > 75:
                return
            if guard.is_leaked(u, voice_mode=True)[0]:
                return
            need_t = bool(tr.get("need_tool"))
            expect_t = ti in tool_map
            if need_t != expect_t:
                return
            ans = str(tr.get("answer") or "").strip()
            ok_a, _ = validate_voice_answer(ans, after_tool=need_t, allow_roleplay=False, min_chars=22, max_chars=130)
            if not ok_a:
                return
            if guard.is_leaked(ans, voice_mode=True)[0]:
                return
            clean_a = re.sub(r"^\[[^\]]+\]\s*", "", ans)
            if clean_a[:2] in used_starts:
                return
            used_starts.add(clean_a[:2])

            # 25% realistic SenseVoice ASR noise (missing punct / spoken filler / mild homophone)
            asr_noisy = False
            if local_rng.random() < 0.25:
                u_noisy = apply_sensevoice_asr_noise(u, local_rng)
                if len(u_noisy) >= 5 and not guard.is_leaked(u_noisy, voice_mode=True)[0]:
                    u = u_noisy
                    asr_noisy = True

            if need_t:
                qs = [str(x).strip() for x in (tr.get("queries") or []) if str(x).strip()][:2]
                if not qs or not all(validate_voice_query(x)[0] for x in qs):
                    return
                tc = str(tr.get("think_call") or "").strip()
                ta = str(tr.get("think_ans") or "").strip()
                if not validate_voice_think(tc)[0] or not validate_voice_think(ta)[0]:
                    return
                cleaned_turns.append(
                    {
                        "user": u,
                        "asr_noisy": asr_noisy,
                        "need_tool": True,
                        "queries": qs,
                        "tool_body": tool_map[ti],
                        "think_call": tc,
                        "think_ans": ta,
                        "answer": ans,
                    }
                )
            else:
                th = str(tr.get("think") or "").strip()
                if not validate_voice_think(th)[0]:
                    return
                cleaned_turns.append(
                    {
                        "user": u,
                        "asr_noisy": asr_noisy,
                        "need_tool": False,
                        "think": th,
                        "answer": ans,
                    }
                )

        rec = {
            "id": rid,
            "bucket": "b5_voice_multiturn_duplex",
            "pattern": pattern,
            "date_line": SAMPLE_DATES[idx % len(SAMPLE_DATES)],
            "turns": cleaned_turns,
        }
        append_jsonl(meta_fp, rec, lock)
        with lock:
            done_cnt += 1
            if done_cnt % 50 == 0:
                print(f"[B5-MultiTurn] progress: {done_cnt}/{target_dialogues} dialogues (~{done_cnt * 5} rows)")

    with ThreadPoolExecutor(max_workers=WORKERS_LLM) as ex:
        futs = [ex.submit(gen_dialogue, *bp) for bp in blueprints]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception:
                pass
            if done_cnt >= target_dialogues + 10:
                break

    total = len(load_jsonl(meta_fp))
    print(f"[B5-MultiTurn] DONE: {total} dialogues (~{total * 5} unfolded step rows)")
    return meta_fp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "b6a", "b6b", "b5"], default="all")
    args = ap.parse_args()

    client = DeepSeekV4ProClient("deepseek-v4-pro")
    tools = LiveToolCache()
    guard = LeakageGuard(OUT_DIR / "eval_holdout_100.jsonl")

    t0 = time.time()
    if args.only in ("all", "b6a"):
        build_bucket6a_persona(client, guard, target_total=900)
    if args.only in ("all", "b6b"):
        build_bucket6b_refusal(client, guard, target_total=300)
    if args.only in ("all", "b5"):
        build_bucket5_multiturn_duplex(
            client,
            tools,
            guard,
            OUT_DIR / "meta_bucket1_1hop.jsonl",
            OUT_DIR / "meta_bucket3_weather.jsonl",
            target_dialogues=340,
        )

    print(
        f"[Step3] ALL DONE in {time.time() - t0:.1f}s | LLM calls={client.calls}, "
        f"prompt_toks={client.prompt_tokens}, comp_toks={client.completion_tokens}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
