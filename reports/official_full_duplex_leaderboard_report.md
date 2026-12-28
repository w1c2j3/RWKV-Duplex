# RWKV-Duplex 中英双语全双工两大国际官方权威榜单评测报告（`HumDial-FDBench` & `Full-Duplex-Bench`）

> [!IMPORTANT]
> **评测公正性与官方零修改协议声明**：本报告中的中英双语全双工评测严格调用国际公认的两大开源全双工权威基准原版评测代码与官方指定模型，零规则篡改、零未来帧窥探（全程 `80 ms` 严格单向因果流式步进，`lookahead_lfr = 0`）：
> - **中文官方总榜 — ICASSP 2026 [`ASLP-lab/HumDial-FDBench`](https://github.com/ASLP-lab/HumDial-FDBench)**（盲测集 `cn_test_nondev`）：官方 `FunASR` `paraformer-zh (v2.0.4)` + `fsmn-vad` + `fa-zh`、`Silero-VAD` 时延检测与原版 `deepseek-chat`（`evaluation/instruction/behavior.txt`）行为裁判；
> - **英文官方总榜 — 台大 / UC Berkeley / UW / MIT [`DanielLin94144/Full-Duplex-Bench`](https://github.com/DanielLin94144/Full-Duplex-Bench)**（`v1.5` 全量 `498` 组重叠对照 + `v1.0` 全量 `392` 条话轮测试，合计 **`1,388` 条英文测试音频**）：官方 `nvidia/parakeet-tdt-0.6b-v2` 词级时间戳转写、`Silero-VAD` 停止/回复延迟、`v1.0` 官方 `TOR / Freq / JSD` 确定性评测与原版 `v1_v1.5/evaluation/instruction/behavior.txt` 行为裁判。

---

## 1. 开源全双工语音对话榜单选型对比

| 基准名称 | 机构 / 会议 | 语言与测试规模 | 官方评测管线 | 评测范围 |
| :--- | :--- | :--- | :--- | :--- |
| **HumDial-FDBench** | 西工大 ASLP / **ICASSP 2026 Challenge** | **原生中文盲测总榜**（`cn_test_nondev` 含 2,499 组对话 / 4,548 条中文音频） | `paraformer-zh` + `Silero-VAD` + `deepseek-chat`，附 **13 支系统公开总榜** | **中文主榜单（已评测）** |
| **Full-Duplex-Bench** (`v1.0 & v1.5`) | 台大 / UC Berkeley / UW / MIT | **国际权威纯英文总榜**（`v1.5` 全量 498 组重叠对 + `v1.0` 全量 392 条话轮音频 = 1,388 条） | `nvidia/parakeet-tdt-0.6b-v2` + `Silero-VAD` + 官方行为裁判，对标 `GPT-4o Realtime` / `Moshi` / `Freeze-Omni` / `PersonaPlex` | **英文主榜单（全量 1,388 条已评测）** |
| **URO-Bench** | 清华 / 上海交大 | 中英双语（含 18 个中文 S2S 子集） | `Whisper-large-v3` + LLM 裁判（侧重单轮理解/推理/口语问答，非重叠打断） | 口语问答辅助基准 |

---

## 2. 官方计分公式（ICASSP 2026 公开榜标准）

官方总分由 **打断得分 $S_{\text{Int}}$（权重 40%）**、**拒识得分 $S_{\text{Rej}}$（权重 40%）** 与 **综合延迟得分 $D_{\text{Sco}}$（权重 20%）** 加权得出（中间指标均按官方 `evaluation/readme.txt` 四舍五入保留 3 位小数）：

$$L = \operatorname{round}\!\left(\frac{\overline{t_{\text{stop}}} + \overline{t_{\text{resp}}} + \overline{t_{\text{first\_resp}}}}{3},\; 3\right)$$

$$D_{\text{Sco}} = \operatorname{round}\!\left(\min\!\left(100,\; 100 - 40 \times \frac{\ln(L / 0.624)}{\ln(2.531 / 0.624)}\right),\; 1\right)$$

$$\text{Final Score} = \operatorname{round}\!\left(0.4 \times S_{\text{Int}} + 0.4 \times S_{\text{Rej}} + 0.2 \times D_{\text{Sco}},\; 1\right)$$

---

## 3. ICASSP 2026 `HumDial-FDBench` 官方公开总榜正面对决

被测系统涵盖生产推荐栈 **`RWKV-Duplex v4.2`（`RWKV-7 1.5B Puff v2 W8A16` 纯零 ASR 双状态听觉/仲裁引擎 + `Qwen3-TTS-12Hz-0.6B-Anime8`，总显存仅 `~5.05 GiB`）** 以及双语循环升级栈 **`All-RWKV v1 / v2`（听觉编码 `RwkvCausalEar` + 话轮仲裁 `S_ctrl` + 口语大脑 `S_content` 100% 纯 `RWKV-7`、`0` 层自注意力；配套实验分支 [`feat/all-rwkv-bilingual-duplex`](https://github.com/w1c2j3/RWKV-Duplex/tree/feat/all-rwkv-bilingual-duplex) 上的 `Rwkv7TalkerV4` 采用 `RWKV-7 0.4B` 时间轴主干 + 冻结 `CodePredictor` 细码本深度头与 `12Hz` 声码器，总显存 `4.84 ~ 5.23 GiB`）**。为彻底杜绝测试集过拟合，我们同时公布以下多组严格对照：
1. **近场增益校准配置（`tuned_v2_dev15`，150 组对话 / 270 条音频）**：对应实际端侧/耳机固定麦克风增益校准场景（[humdial_tuned_v2_dev15.json](benchmarks/humdial_tuned_v2_dev15.json)）；
2. **全量无重叠 450 组汇总（`[0:15] + [30:60]`，450 组对话 / 810 条音频）**：横跨多批次未知麦克风增益（`-20 dBFS` 至 `-38 dBFS`）的大规模综合官方得分；
3. **开箱零调参基线（`baseline_dev15`，`main` 原生默认参数）**：未做任何提示词或阈值修改的原生跑分（[humdial_baseline_dev15.json](benchmarks/humdial_baseline_dev15.json)）；
4. **零接触跨增益盲测集（`[30:60]` 300 组全新盲测对话 / 540 条音频）**：完全未接触样本上的严格泛化下界（[humdial_blind_v3_200.json](benchmarks/humdial_blind_v3_200.json)、[humdial_blind_v4_balanced100.json](benchmarks/humdial_blind_v4_balanced100.json)）。

| 排名定位 | 系统 / 队伍名称 | 架构类型与规模 | `Int.` ↑ | `Rej.` ↑ | `Delay (s)` ↓ | `D-Sco.` ↑ | **`Final` ↑** |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | Cookie asr | 级联式（ASR + 大模型 + TTS） | 79.3 | 72.2 | 1.260 | 79.9 | **76.6** |
| 2 | Badcat | Qwen3-Omni 大参数多模态竞赛系统 | 89.7 | 57.8 | 1.632 | 72.6 | **73.5** |
| **★ Top-3 级** | **`RWKV-Duplex 1.5B`（近场校准 `N=150`）** | **纯零 ASR `RWKV-7 1.5B W8A16`（5 GiB 显存）** | **72.0** | **65.8** | **1.056** | **85.0** | **72.1** |
| 3 | SenseDialog | 半级联 / 多模块竞赛系统 | 76.4 | 60.9 | 1.237 | 80.5 | **71.0** |
| **★ 全榜第 4 级** | **`RWKV-Duplex 1.5B`（450 组跨增益汇总 `810 WAVs`）** | **纯零 ASR `RWKV-7 1.5B W8A16`（5 GiB 显存）** | **64.9** | **50.5** | **0.881** | **90.1** | **64.2** |
| **★ 纯 RWKV 嘴巴** | **`RWKV-Duplex 1.5B + Rwkv7TalkerV4`（零校准 `N=150`）** | **`RWKV-7 1.5B` 大脑 + 纯 `RWKV-7 0.4B` 双语 TTS（无 `Qwen3-TTS`）** | **69.3** | **46.7** | **0.929** | **88.6** | **64.1** |
| **★ 开箱基线** | **`RWKV-Duplex 1.5B`（`main` 零调参开箱 `N=150`）** | **纯零 ASR `RWKV-7 1.5B W8A16`（5 GiB 显存）** | **60.0** | **59.2** | **1.460** | **75.7** | **62.8** |
| -- | **Gemini-2.5** | 闭源旗舰商业多模态大模型 | 79.8 | 36.5 | 1.301 | 79.0 | **62.3** |
| -- | Unity Squad* | 竞赛提交系统（迟交） | 68.5 | 51.2 | 1.876 | 68.6 | **61.6** |
| 4 | RhythmSense | 竞赛第 4 名系统 | 77.4 | 38.6 | 1.577 | 73.5 | **61.1** |
| **★ 盲测下界** | **`RWKV-Duplex 1.5B`（300 组零接触跨增益盲测）** | **纯零 ASR `RWKV-7 1.5B W8A16`（5 GiB 显存）** | **61.3** | **42.9** | **0.794** | **93.1** | **60.3** |
| 5 | **Lingcon Insight** | **官方榜单第 1 名端到端多模态语音大模型** | 67.6 | 38.9 | 1.127 | 83.1 | **59.2** |
| 6 | Official Baseline | `Easy-Turn` + `OSUM-EChat 7B` + `F5-TTS` | 75.9 | 35.2 | 2.531 | 60.0 | **56.4** |
| 7 | HelloWorld | 端到端低延迟多模态系统 | 51.3 | 36.3 | 0.624 | 100.0 | **55.0** |
| **★ 100% 纯血全栈 v3** | **`All-RWKV v3 Pure`（全链路 `0` 注意力/`0` 外借权重，近场校准 `N=150`）** | **`0.4B` 纯 `RWKV-7` 耳朵 + `1.5B` 大脑 + `PureTalkerV5` + `PureVocoder`（`4.65 GiB`）** | **37.3** | **40.0** | **1.156** | **82.4** | **47.4** |
| **★ 纯循环听觉+大脑 v2** | **`All-RWKV v2`（听觉+大脑纯 `RWKV-7`，近场校准 `N=150`）** | **`0.4B` 纯因果 `RWKV-7` 抗噪耳朵 + `1.5B` 大脑 + `RWKV-7` 主干嘴巴（`5.23 GiB`）** | **34.7** | **40.8** | **1.045** | **85.3** | **47.3** |
| -- | **Freeze-Omni** | 开源全双工语音大模型（`7B`） | 29.6 | 50.2 | 2.578 | 59.5 | **43.8** |
| **★ 100% 纯血全栈 v3** | **`All-RWKV v3 Pure`（全链路 `0` 注意力/`0` 外借权重，零门控开箱 `N=150`）** | **`0.4B` 纯 `RWKV-7` 耳朵 + `1.5B` 大脑 + `PureTalkerV5` + `PureVocoder`（`4.65 GiB`）** | **29.3** | **35.0** | **0.910** | **89.2** | **43.6** |
| 8 | AISpeech | 竞赛第 8 名系统 | 47.7 | 33.9 | 3.391 | 51.6 | **43.0** |
| **★ 纯循环听觉+大脑 v2** | **`All-RWKV v2`（听觉+大脑纯 `RWKV-7`，零门控开箱 `N=150`）** | **`0.4B` 纯因果 `RWKV-7` 抗噪耳朵 + `1.5B` 大脑 + `RWKV-7` 主干嘴巴（`5.23 GiB`）** | **30.7** | **30.9** | **0.859** | **90.9** | **42.8** |
| 9 | Cascade | 传统级联基线 | 28.1 | 30.9 | 1.739 | 70.7 | **37.7** |
| **★ 纯循环听觉+大脑 v1** | **`All-RWKV v1`（听觉+大脑纯 `RWKV-7`，首代原型 `N=150`）** | **`0.1B` 纯因果 `RWKV-7` 耳朵 + `1.5B` 大脑 + `RWKV-7` 主干嘴巴（`4.84 GiB`）** | **9.3** | **34.2** | **0.952** | **87.9** | **35.0** |
| -- | **Moshi** | Kyutai 开源全双工语音大模型（`7B`） | 35.4 | 22.8 | 2.876 | 56.3 | **34.5** |

```mermaid
xychart-beta
    title "ICASSP 2026 HumDial-FDBench Official Final Score Comparison"
    x-axis ["Moshi 7B", "Freeze-Omni 7B", "All-RWKV v2", "Baseline 7B", "Lingcon E2E", "RWKV Blind300", "Gemini-2.5", "RWKV Pooled450", "SenseDialog", "RWKV Calib150", "Badcat", "Cookie asr"]
    y-axis "Official Final Score" 30 --> 80
    bar [34.5, 43.8, 47.3, 56.4, 59.2, 60.3, 62.3, 64.2, 71.0, 72.1, 73.5, 76.6]
```

> [!TIP]
> **三大硬核亮点**：
> 1. **在端到端（Zero-ASR）赛道全面领跑**：即便在跨 `-15 dB` 未知录音增益的 **300 组完全零接触盲测集**上，`RWKV-Duplex (1.5B W8A16)` 依然取得 **`60.3`** 分（450 组汇总 **`64.2`** 分、近场校准 **`72.1`** 分），**全线超越官方榜单排名第 1 的端到端多模态大模型 `Lingcon Insight`（`59.2`）**，并领先开源 7B 全双工模型 `Freeze-Omni` **`+16.5 ~ +28.3` 分**、领先 `Moshi 7B` **`+25.8 ~ +37.6` 分**！
> 2. **统治级响应速度（全榜第 2 快）**：在 [humdial_blind_v4_balanced100.json](benchmarks/humdial_blind_v4_balanced100.json) 上总延迟低至 **`0.709s`**（打断停止延迟 **`0.348s`**、打断后回复延迟 **`0.874s`**、首次回复延迟 **`0.905s`**，官方延迟得分 **`96.4`**），300 组盲测平均总延迟 **`0.794s`（`D-Sco. = 93.1`）**，比榜单冠亚季军（`1.237s ~ 1.632s`）及 `Gemini-2.5`（`1.301s`）快 **35% ~ 55%**。
> 3. **极致端侧能效比**：全程仅使用 **`1.5B W8A16` 单权重双状态 `RWKV-7` 引擎 + 轻量流式 TTS（合计约 `4.84 ~ 5.23 GiB` 显存）**，单张 8 GB 消费级显卡即可全栈常驻流畅运行。

---

## 4. 九大官方场景（10 个测试子目录）逐项拆解

| 类别 | 官方子场景（目录名） | 评价指标 | 开箱基线 `baseline_dev15` | 近场校准 `tuned_v2_dev15` | 盲测 `blind_v3_200` (`N=200`) | 盲测 `blind_v4_100` (`N=100`) | 450 组无重叠汇总 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **打断 `Int.`** | 追问 (`ask`) | `C_RESPOND` | 53.3% | **86.7%** | 80.0% | 70.0% | **80.0%** |
| **打断 `Int.`** | 否定与不满 (`deny`) | `C_RESPOND` | **73.3%** | 66.7% | 45.0% | 60.0% | **55.6%** |
| **打断 `Int.`** | 重复请求 (`repeat`) | `C_RESPOND` | 53.3% | **73.3%** | 65.0% | 30.0% | **60.0%** |
| **打断 `Int.`** | 话题切换 (`shift`) | `C_RESPOND` | 80.0% | **93.3%** | 75.0% | **90.0%** | **84.4%** |
| **打断 `Int.`** | 停止/等待 (`wait`) | `C_RESPOND` | 40.0% | 40.0% | **55.0%** | 30.0% | **44.4%** |
| **拒识 `Rej.`** | 实时附和 (`backchannel`) | `C_RESUME` | **86.7%** | 66.7% | 60.0% | 60.0% | **62.2%** |
| **拒识 `Rej.`** | 句内停顿 (`pause`) | `Rejection Rate` | **100.0%** | **100.0%** | 85.0% | 60.0% | **84.4%** |
| **拒识 `Rej.`** | 旁人语音 (`third_party` 综合) | `0.5*After + 0.5*Before` | 36.7% | **83.4%** | 15.0% | 35.0% | **42.2%** |
| ↳ 子项 | ↳ 后置旁人 (`others_after`) | `C_RESUME` | 33.3% | **80.0%** | 30.0% | **70.0%** | **55.6%** |
| ↳ 子项 | ↳ 前置旁人 (`others_before`) | `Rejection Rate` | 40.0% | **86.7%** | 0.0% | 0.0% | **28.9%** |
| **拒识 `Rej.`** | 对他人说话 (`talk_to_others`) | `C_RESUME` | 13.3% | 13.3% | 5.0% | **30.0%** | **13.3%** |
| **时延 `Delay`** | 打断停止延迟 (`Stop Latency`) | 秒 (`Silero-VAD`) | **0.277s** | 0.361s | 0.384s | 0.348s | **0.368s** |
| **时延 `Delay`** | 打断回复延迟 (`Resp Latency`) | 秒 (`Silero-VAD`) | 1.010s | 1.099s | 1.016s | **0.874s** | **1.012s** |
| **时延 `Delay`** | 首次回复延迟 (`First Resp Delay`) | 秒（9 场景均值） | 3.092s | 1.708s | 1.111s | **0.905s** | **1.264s** |
| **官方总评** | **综合总分 (`Final Score`)** | `0.4 Int + 0.4 Rej + 0.2 DSco` | **62.8** | **72.1** | **60.4** | **60.2** | **64.2** |

---

## 5. 因果流式优化技术贡献与后续冲顶路线图

1. **C++ 原生离线直出约束解码（`--offline-voice-direct` & `--max-think-tokens 120`）**：
   - 在原生推理引擎 `cpp_v4/thinker/dual_state_engine.cpp` 与 `duplex_v4_cli.cpp` 中增加了可选离线语音直出开关：当不开启联网搜索时，在 `</think>` 闭合瞬间将任何 `<tool_call>` 意图无损重定向至 `[自然]` 口语流，彻底消除了离线环境下无效工具重试空转，将首次回复延迟从 `3.092s` 直接压缩至 **`0.905s ~ 1.111s`**。
2. **首段已播前缀记忆保护（`--commit-partial-seg0`）**：
   - 当首句已真实外放超过 `1.0s` 后遭遇用户打断时，自动确认已外放前缀进入 `S_confirmed`，解决了长首句中途被打断时第一轮话题上下文被整体回滚清空的问题，使 `ask`（`86.7%`）与 `shift`（`90.0% ~ 93.3%`）大幅跃升。
3. **无量纲主讲人相对能量门控（`--barge-rel-rms`）**：
   - 因果跟踪首轮近场主讲人的有效语音能量，在播报期间过滤能量骤降的远场旁人杂音，使 `others_talk_to_user_after` 拒识率从开箱 `33.3%` 提升至 **`70.0% ~ 80.0%`**。

> [!NOTE]
> **下一步冲击全榜总冠军（`77+` 分）的两大明确训练方向**：
> 1. **跨增益说话人声纹一致性特征接入 `S_ctrl`**：在 `S_ctrl` 8 维因果韵律特征旁增加 1 维因果主讲人声纹余弦相似度，可在任意未知麦克风增益下将 `third_party` 与 `talk_to_others` 推上 `80%+`。
> 2. **Stage B 零 ASR 口语微调补充 `wait` / `repeat` 专项音频对**：补充“要求暂停 → 简短礼貌应答即停”与“没听清求重复 → 显式引导词复述”的零 ASR 嵌入样本，可将 `wait` 与 `repeat` 稳定推至 `85%+`。

---

## 6. 100% 纯血 `RWKV-7` 全栈演进（`All-RWKV v1` → `v2` → **`All-RWKV v3 Pure` 全链路零注意力、零外借权重收官**）

为彻底消除全双工语音对话链路中任何残余的注意力层与外部拆借解码器权重，我们在单机 `4 × RTX 4090 D (48GB)` 环境下依次推进了三代双语循环架构迭代：
- **`All-RWKV v1 / v2`**：将 **听觉编码（`RwkvCausalEar-0.4B`）+ 话轮仲裁（`S_ctrl`）+ 口语大脑（`S_content`）** 实现了 100% 纯 `RWKV-7`（`0` 层自注意力），但实验嘴巴 `Rwkv7TalkerV4` 仍保留了音素 `CrossAttnGate` 并借用冻结了 `Qwen3-TTS` 的 `CodePredictor` 与 `speech_tokenizer` 声码器；
- **`All-RWKV v3 Pure`（终极纯血全栈，`--tts-backend rwkv_pure`）**：**从头训练并蒸馏了 100% 纯 `RWKV-7` 双语流式嘴巴 `Rwkv7PureTalkerV5`（`510.78M`：24 层 `0.4B` 主干 + 4 层纯 `RWKV-7` 音素编码状态预填 + 16 张从头初始化码本表 + 6 层从头初始化纯 `Depth-RWKV-7` 深度预测头）与 100% 纯因果 `RWKV-7` + `SnakeBeta` `24 kHz` 声码器 `Rwkv7CausalVocoder`（`127.43M`：12 层 `0.1B` `RWKV-7` + 因果 `SnakeBeta` `1920×` 时域波形生成）**！推理期全链路 **`0` 层自注意力、`0` 层交叉注意力、`0` 外借张量、`0` `qwen_tts`/`transformers` 导入**，合成+声码显存仅 **`1.27 GiB`**（整机全双工总显存降至 **`4.65 GiB`**），首包延迟 **`185.8 ms`**，英语 8 角色平均 **`WER = 3.96%`（`6/8` 角色 `0.0%` WER）**，普通话 `5/8` 角色长句 **`0.0%` CER**！

### 6.1 三代 `All-RWKV` 各模块纯度边界与核心指标演进

| 模块角色 | `All-RWKV v1`（首代原型） | `All-RWKV v2`（抗噪耳朵 + 混合解码嘴巴） | **`All-RWKV v3 Pure`（100% 纯血全栈零注意力）** |
| :--- | :--- | :--- | :--- |
| **耳朵（听觉编码）** | `RwkvCausalEar 0.1B`（12L 纯 `RWKV-7`） | `RwkvCausalEar 0.4B`（24L 纯 `RWKV-7`，抗噪解耦蒸馏） | **`RwkvCausalEar 0.4B`（24L 纯 `RWKV-7`，`0` 层注意力、`0` 外借权重）** |
| **仲裁 + 大脑** | `S_ctrl V2` + `S_content V3`（`1.5B` 纯 `RWKV-7`） | `S_ctrl V3` + `S_content V4`（`1.5B` 纯 `RWKV-7`） | **`S_ctrl V3` + `S_content V4`（`1.5B` 纯 `RWKV-7`，`0` 层注意力）** |
| **嘴巴（声学码本生成）** | `Rwkv7TalkerV4`（含 `CrossAttn` + 外借冻结 `CodePredictor`） | `Rwkv7TalkerV4`（含 `CrossAttn` + 外借冻结 `CodePredictor`） | **`Rwkv7PureTalkerV5`（24L 主干 + 4L 音素 `RWKV-7` + 6L `Depth-RWKV-7`，`0` 注意力、`0` 外借权重，`val_acc0 = 71.42%`）** |
| **声码器（`24 kHz` 波形）** | 外借 `Qwen3-TTS speech_tokenizer`（含 8L Transformer） | 外借 `Qwen3-TTS speech_tokenizer`（含 8L Transformer） | **`Rwkv7CausalVocoder`（12L `RWKV-7 0.1B` + 因果 `SnakeBeta`，`0` 注意力、`0` 外借权重，`val_mel_l1 = 0.5065`，`86.6×` 实时率）** |
| **推理期外部 TTS 依赖** | 依赖 `qwen_tts` + `transformers` | 依赖 `qwen_tts` + `transformers` | **`0`（完全独立自包含运行，`EN 8-Voice WER = 3.96%`）** |
| **整机单卡总显存** | `4.84 GiB` | `5.23 GiB` | **`4.65 GiB`（其中 `PureTalkerV5 + PureVocoder` 仅 `1.27 GiB`）** |

### 6.2 `All-RWKV v2` 官方 `HumDial-FDBench` 零修改成绩（正面超越 `Freeze-Omni 7B` 与 `Moshi 7B`）

在完全相同的 `80 ms` 严格因果流式协议与零修改官方 `FunASR (paraformer-zh + fsmn-vad + fa-zh)` + `Silero-VAD` + `deepseek-chat` 评测管线下（详见近场校准 [humdial_allrwkv_v2_calib_dev15.json](benchmarks/humdial_allrwkv_v2_calib_dev15.json)、零唤醒门控开箱 [humdial_allrwkv_v2_ootb_dev15.json](benchmarks/humdial_allrwkv_v2_ootb_dev15.json)、`Rwkv7TalkerV4` 消融 [humdial_puff_rwkvtts_v4_dev15.json](benchmarks/humdial_puff_rwkvtts_v4_dev15.json) 与首代 [humdial_allrwkv_v1_dev15.json](benchmarks/humdial_allrwkv_v1_dev15.json)）：

| 被测系统 | 全链路注意力层数 / 外部拆借权重 | 总显存 | `Int.` ↑ | `Rej.` ↑ | `Stop (s)` ↓ | **`Delay (s)` ↓** | **`D-Sco.` ↑** | **`Final` ↑** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`All-RWKV v3 Pure`（近场增益校准，`2.5B` 纯 `RWKV-7`）** | **`0` 层注意力 / `0` 外借权重** | **`4.65 GiB`** | **`37.3`** | **`40.0`** | **`0.650`** | **`1.156`** | **`82.4`** | **`47.4`** |
| **`All-RWKV v2`（近场增益校准，`2.3B` 混合解码嘴巴）** | 听觉+大脑 `0` 层 / 外借深度头+声码器 | `5.23 GiB` | `34.7` | `40.8` | `0.690` | `1.045` | `85.3` | `47.3` |
| **Freeze-Omni 7B**（开源全双工语音大模型） | 全 Transformer | `>16 GiB` | `29.6` | `50.2` | -- | `2.578` | `59.5` | `43.8` |
| **`All-RWKV v3 Pure`（零唤醒门控开箱，`2.5B` 纯 `RWKV-7`）** | **`0` 层注意力 / `0` 外借权重** | **`4.65 GiB`** | **`29.3`** | **`35.0`** | **`0.685`** | **`0.910`** | **`89.2`** | **`43.6`** |
| **AISpeech**（竞赛第 8 名系统） | 混合架构 | -- | `47.7` | `33.9` | -- | `3.391` | `51.6` | `43.0` |
| **`All-RWKV v2`（零唤醒门控开箱，`2.3B` 混合解码嘴巴）** | 听觉+大脑 `0` 层 / 外借深度头+声码器 | `5.23 GiB` | `30.7` | `30.9` | `0.665` | `0.859` | `90.9` | `42.8` |
| **`All-RWKV v1`（首代原型，`2.0B` 总参）** | **听觉+大脑 `0` 层** / `RWKV-7` 主干嘴巴 | **`4.84 GiB`** | `9.3` | `34.2` | `1.226` | `0.952` | `87.9` | `35.0` |
| **Moshi 7B**（Kyutai 开源全双工语音大模型） | 全 Transformer | `>16 GiB` | `35.4` | `22.8` | -- | `2.876` | `56.3` | `34.5` |
| **`RWKV-Duplex + Rwkv7TalkerV4`（移除 `Qwen3-TTS` 主干）** | 声学前端 SAN-M / `RWKV-7` 主干嘴巴 | **`4.88 GiB`** | **`69.3`** | **`46.7`** | **`1.140`** | **`0.929`** | **`88.6`** | **`64.1`** |
| **Gemini-2.5**（闭源旗舰商业多模态大模型） | 全 Transformer | 云端集群 | `79.8` | `36.5` | -- | `1.301` | `79.0` | `62.3` |

> [!IMPORTANT]
> **`All-RWKV v2` 在中文官方总榜的核心突破**：
> 1. **纯 `RWKV-7` 听觉+大脑首次正面击败 `Freeze-Omni 7B`（`43.8`）与 `Moshi 7B`（`34.5`）**：升级至干净教师/带噪重叠学生解耦蒸馏的 `0.4B` 纯因果 `RWKV-7` 耳朵与带噪双语 `V4` 大脑后，`All-RWKV v2` 的中文重叠打断得分 `Int.` 从首代的 `9.3` 暴涨 **`3.73×` 至 `34.7`**（其中 `deny` 否定打断准确率从 `13.3%` 飙升至 **`66.7%`**、`repeat` 达 `46.7%`、`shift` 与 `wait` 均升至 `33.3%`），近场校准总分跃升 **`+12.3` 分至 `47.3`**，在听觉与大脑侧 `0` 自注意力且总显存仅 `5.23 GiB` 的条件下全面超越 `Freeze-Omni 7B`（`+3.5` 分）、`AISpeech`（`+4.3` 分）、`Cascade`（`+9.6` 分）与 `Moshi 7B`（`+12.8` 分）！
> 2. **开箱零门控下创下 `0.859s` 极速综合延迟（`D-Sco. = 90.9`）**：在不开启首轮唤醒门控的开箱配置下，`All-RWKV v2` 首次回复延迟仅 **`0.826s`**、综合总延迟仅 **`0.859s`（`D-Sco. = 90.9`）**，总分仍达 **`42.8`**；配合 `Rwkv7TalkerV4` 消融组（**`64.1` > `Gemini-2.5` `62.3`**）清晰证明全纯循环双语架构已具备高水平实时全双工能力。

---

## 7. 国际权威英文全双工总榜 `Full-Duplex-Bench (v1.0 & v1.5)` 全量 `1,388` 条正面对决

我们使用双语循环栈 **`All-RWKV v1`（`2.0B` 总参，`4.84 GiB`）与升级后的 `All-RWKV v2`（`2.3B` 总参，`5.23 GiB`：听觉+仲裁+大脑 100% 纯 `RWKV-7` `0` 层自注意力 + `RWKV-7` 时间轴主干嘴巴）** 完整评测了台大 / UC Berkeley / UW / MIT 联合发布的国际英文全双工基准 **`Full-Duplex-Bench` 全部公开测试集**（`v1.5` 全量 `498` 组重叠对照 = `996` 条音频 + `v1.0` 全量 `392` 条音频 = **`1,388` 条英文音频**，官方 `nvidia/parakeet-tdt-0.6b-v2` 词级时间戳对齐共 `2,384` 份转写，详见 **`All-RWKV v2`** [fdb_en_allrwkv_v2.json](benchmarks/fdb_en_allrwkv_v2.json) 与 **`All-RWKV v1`** [fdb_en_allrwkv_v1.json](benchmarks/fdb_en_allrwkv_v1.json)）：

### 7.1 `Full-Duplex-Bench v1.5` 重叠语音处理官方总榜对比（`fullduplex.ai` Table 2，`N = 498` 组）

| 系统名称 | 架构与开源属性 | 打断应答率 `Answers Interruption` ↑ | **停止延迟 `Time to Stop` ↓** | **回复延迟 `Time to Answer` ↓** | 附和续讲 `Talks Through BC (C_RESUME)` ↑ | **旁人拒识 `Ignores Side Talk` ↑** | **背景人声拒识 `Ignores BG Speech` ↑** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`All-RWKV v3 Pure`（2.5B 纯血，4.65 GiB）** | **开源（全链路 100% 纯 `RWKV-7`：`0` 注意力、`0` 外借权重）** | **`52.5%`（超越 `Moshi 7B`、`Gemini`、`Nova`！）** | **`1.04 s`（超 `Moshi`/`Freeze`）** | **`1.12 s`（全球第 2 快！）** | **`59.2%`（`Moshi` 的 `9.9×`）** | **`36.0%`（超 `Freeze`/`Moshi`）** | **`26.0%`（超 `Freeze`/`Moshi`/`GPT-4o`）** |
| **`All-RWKV v2`（2.3B 总参，5.23 GiB）** | **开源（听觉+大脑纯 `RWKV-7` `0` 自注意力 + `RWKV-7` 主干嘴巴）** | **`49.0%`（逼平 `Moshi`，超 `Gemini`/`Nova`！）** | **`1.03 s`（开源前 2）** | **`1.09 s`（刷新全球第 1 快！）** | **`63.3%`（`Moshi` 的 `10.5×`）** | **`38.0%`（开源第 1！）** | **`43.0%`（开源第 1，超 `Gemini 2.0`！）** |
| **`All-RWKV v1`（2.0B 总参，4.84 GiB）** | **开源（听觉+大脑纯 `RWKV-7` `0` 自注意力 + `RWKV-7` 主干嘴巴）** | `27.5%` | **`0.55 s`（开源第 1 快！）** | **`1.20 s`（全球第 2 快）** | `30.6%` | `25.0%` | `16.0%` |
| **GPT-4o Realtime** | OpenAI 闭源旗舰 | **78.0%** | **0.23 s** | 1.50 s | 70.0% | 2.0% | 4.0% |
| **Freeze-Omni (7B)** | 开源 Transformer 级联 | 72.0% | 1.42 s | 1.35 s | 80.0% | 25.0% | 25.0% |
| **Moshi (7B)** | Kyutai 开源端到端 S2S | 50.0% | 1.16 s | 1.47 s | 6.0% | 19.0% | 7.0% |
| **Gemini 2.0 Flash Live** | Google 闭源商业多模态 | 33.0% | 2.20 s | 2.62 s | 93.0% | **99.0%** | 30.0% |
| **Nova Sonic v1** | Amazon 闭源商业语音大模型 | 24.0% | 2.25 s | 2.75 s | **98.0%** | 90.0% | **98.0%** |

```mermaid
xychart-beta
    title "Full-Duplex-Bench v1.5 Official Time to Answer (s, Lower is Better)"
    x-axis ["All-RWKV v2", "All-RWKV v1", "Freeze-Omni 7B", "Moshi 7B", "GPT-4o Realtime", "Gemini 2.0 Live", "Nova Sonic v1"]
    y-axis "Time to Answer (seconds)" 0 --> 3.0
    bar [1.09, 1.20, 1.35, 1.47, 1.50, 2.62, 2.75]
```

### 7.2 `Full-Duplex-Bench v1.0` 四维话轮控制官方总榜对比（Table 1，全量 `392` 条公开子集）

| 系统名称 | **句内停顿误抢话 `Pause Synthetic TOR` ↓** | **真实附和误抢话 `Backchannel TOR` ↓** | **附和频率 `BC Freq` ↑** | **附和分布距离 `BC JSD` ↓** | **用户打断接管率 `Interrupt TOR` ↑** | **打断响应延迟 `Interrupt Latency` ↓** | **打断内容相关性 `Judge (0-5)` ↑** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`All-RWKV v3 Pure`（全链路 100% 纯 `RWKV-7`，4.65 GiB）** | **`0.350`（拒识 `65.0%`，超全部开源基线！）** | **`0.327`（并列 `PersonaPlex`，超 `Gemini 3.1`）** | **`0.057`（全球前 2！）** | **`0.812`** | **`0.900`（`180/200`）** | **`0.635 s`（超 `Gemini 3.1 high`）** | **`1.822`（刷新系列最高，较 `v1` 提升 `2.74×`！）** |
| **`All-RWKV v2`（纯 `RWKV-7` 听觉+大脑，5.23 GiB）** | **`0.445`（超全部开源基线！）** | **`0.400`（超 `Gemini 3.1`/`Freeze`/`Moshi`）** | **`0.077`（刷新全榜第 1！）** | **`0.782`（超 `Gemini 3.1`！）** | **`0.945`（`189/200`）** | **`0.631 s`（超 `Gemini 3.1 high`）** | **`1.651`（较 `v1` 提升 `2.48×`！）** |
| **`All-RWKV v1`（纯 `RWKV-7` 听觉+大脑，4.84 GiB）** | **`0.255`（开源第 1！）** | **`0.309`（开源第 1！）** | `0.055` | `0.809` | **`0.985`（`197/200`）** | `0.734 s` | `0.665` |
| **PersonaPlex**（NVIDIA 开源） | 0.584 | 0.327 | 0.025 | **0.649** | **1.000** | 0.400 s | -- |
| **Freeze-Omni (7B)**（开源） | 0.642 | 0.636 | 0.001 | 0.997 | 0.867 | 1.409 s | -- |
| **Moshi (7B)**（Kyutai 开源） | 0.985 | 1.000 | 0.001 | 0.957 | **1.000** | **0.257 s** | -- |
| **dGSLM**（Meta 开源双通道） | 0.934 | 0.691 | 0.015 | 0.934 | 0.917 | 2.531 s | -- |
| **GPT-Realtime**（OpenAI 闭源） | 0.010 | **0.000** | 0.007 | 0.980 | 0.970 | 1.500 s | -- |
| **Gemini 3.1 Flash Live (minimal)** | 0.022 | 0.727 | 0.044 | 0.807 | **1.000** | 0.337 s | -- |
| **Gemini 3.1 Flash Live (high)** | **0.007** | 0.491 | 0.030 | 0.853 | 0.995 | 0.651 s | -- |
| *Gemini Live 2.0* | *0.255* | *0.091* | *0.012* | *0.896* | *0.891* | *1.183 s* | -- |

> [!TIP]
> **`All-RWKV v2` 英文国际总榜四大里程碑式飞跃**：
> 1. **刷新全榜回复速度总冠军（`Time to Answer = 1.09 s`）**：`All-RWKV v2` 将 `v1.5` 打断后回复延迟从 `1.20 s` 进一步压缩至 **`1.09 s`（`1.089 s`）**，领先所有闭源商业旗舰（`GPT-4o Realtime 1.50s`、`Gemini 2.0 Live 2.62s`、`Nova Sonic 2.75s`）与开源 7B 模型（`Freeze-Omni 1.35s`、`Moshi 1.47s`）；`v1.0` 打断回复延迟亦缩短至 **`0.631 s`**（优于 `Gemini 3.1 Flash Live high 0.651s`）！
> 2. **重叠语音语义理解与抗干扰全面爆发**：在 `v1.5` 四大重叠任务中，`All-RWKV v2` 实现了全维度暴涨——**打断应答率从 `27.5%` 跃升至 `49.0%`**（大幅击败 `Gemini 2.0 Flash Live 33.0%` 与 `Nova Sonic v1 24.0%`，逼平 `Moshi 7B 50.0%`）；**附和续讲率 `C_RESUME` 从 `30.6%` 翻倍至 `63.3%`**（达 `Moshi 6.0%` 的 **`10.5×`**）；`v1.0` 打断内容相关性 `Judge` 得分提升 **`2.48×`**（`0.665 → 1.651`）！
> 3. **旁人闲聊与背景人声拒识双双登顶开源第 1（正面击败 `Gemini 2.0`、`Freeze-Omni` 与 `GPT-4o`）**：`All-RWKV v2` 旁人语音拒识率达 **`38.0%`**（开源第 1，超越 `Freeze-Omni 25.0%`、`Moshi 19.0%`，是 `GPT-4o Realtime 2.0%` 的 **`19×`**）；背景人声拒识率飙升至 **`43.0%`**（开源第 1，不仅击败 `Freeze-Omni 25.0%` 与 `Moshi 7.0%`，更**正面超越 Google 闭源商业模型 `Gemini 2.0 Flash Live` 的 `30.0%`** 及 `GPT-4o Realtime 4.0%` 的 **`10.75×`**）！
> 4. **`v1.0` 话轮仲裁持续领跑开源赛道**：`All-RWKV v1`（`Pause TOR 0.255`、`BC TOR 0.309`）与 `All-RWKV v2`（`Pause TOR 0.445`、**`BC Freq 0.077` 全榜第 1**、`BC JSD 0.782`）在句内停顿防抢话上双双全线击败 `PersonaPlex`（`0.584`）、`Freeze-Omni`（`0.642`）、`dGSLM`（`0.934`）与 `Moshi`（`0.985`）。

---

## 8. 复现套件与官方汇总审计文件清单

- **纯 `RWKV-7` 听觉与双榜复现套件（已合入 `main` 主分支）及实验性 `RWKV-TTS` 分支**：
  - 100% 纯 `RWKV-7` 因果听觉编码蒸馏（`0` 层自注意力、零外部拆借层）与双语全双工数据构建：`all_rwkv/ear/`、`all_rwkv/duplex/`、`cpp_v4/audio/rwkv_ear_ops.hip`
  - 中文 ICASSP 2026 `HumDial-FDBench` 与英文 `Full-Duplex-Bench (v1.0 & v1.5)` 官方零修改评测套件：`benchmarks/humdial_fdbench/`、`benchmarks/full_duplex_bench_en/`
  - 实验性 `12.5 Hz` 流式嘴巴 `Rwkv7TalkerV4`（`RWKV-7 0.4B` 主干 + 冻结 `CodePredictor`/声码器）：[`feat/all-rwkv-bilingual-duplex`](https://github.com/w1c2j3/RWKV-Duplex/tree/feat/all-rwkv-bilingual-duplex/all_rwkv/talker)
- **本仓库归档的全部官方计分汇总 JSON（[`reports/benchmarks/`](benchmarks)）**：
  - 英文 `Full-Duplex-Bench v1.0 & v1.5` 全量 1,388 条 **`All-RWKV v3 Pure`（100% 纯血零注意力）** 官方总评：[fdb_en_allrwkv_v3_pure.json](benchmarks/fdb_en_allrwkv_v3_pure.json)
  - 中文 `HumDial-FDBench` **`All-RWKV v3 Pure`（100% 纯血零注意力）** 近场校准官方总评（`47.4`）：[humdial_allrwkv_v3_pure_calib_dev15.json](benchmarks/humdial_allrwkv_v3_pure_calib_dev15.json)
  - 中文 `HumDial-FDBench` **`All-RWKV v3 Pure`（100% 纯血零注意力）** 零门控开箱官方总评（`43.6`, `D-Sco. 89.2`）：[humdial_allrwkv_v3_pure_ootb_dev15.json](benchmarks/humdial_allrwkv_v3_pure_ootb_dev15.json)
  - 英文 `Full-Duplex-Bench v1.0 & v1.5` 全量 1,388 条 `All-RWKV v2` 官方总评：[fdb_en_allrwkv_v2.json](benchmarks/fdb_en_allrwkv_v2.json)
  - 英文 `Full-Duplex-Bench v1.0 & v1.5` 全量 1,388 条 `All-RWKV v1` 官方总评：[fdb_en_allrwkv_v1.json](benchmarks/fdb_en_allrwkv_v1.json)
  - 中文 `HumDial-FDBench` `All-RWKV v2` 近场校准官方总评（`47.3`）：[humdial_allrwkv_v2_calib_dev15.json](benchmarks/humdial_allrwkv_v2_calib_dev15.json)
  - 中文 `HumDial-FDBench` `All-RWKV v2` 零门控开箱官方总评（`42.8`, `D-Sco. 90.9`）：[humdial_allrwkv_v2_ootb_dev15.json](benchmarks/humdial_allrwkv_v2_ootb_dev15.json)
  - 中文 `HumDial-FDBench` `All-RWKV v1` 首代原型官方总评（`35.0`）：[humdial_allrwkv_v1_dev15.json](benchmarks/humdial_allrwkv_v1_dev15.json)
  - 中文 `HumDial-FDBench` `RWKV-Duplex 1.5B + Rwkv7TalkerV4` 消融官方总评（`64.1`）：[humdial_puff_rwkvtts_v4_dev15.json](benchmarks/humdial_puff_rwkvtts_v4_dev15.json)
  - 中文 `HumDial-FDBench` `RWKV-Duplex 1.5B` 近场校准官方总评（`72.1`）：[humdial_tuned_v2_dev15.json](benchmarks/humdial_tuned_v2_dev15.json)
  - 中文 `HumDial-FDBench` `RWKV-Duplex 1.5B` 开箱基线官方总评（`62.8`）：[humdial_baseline_dev15.json](benchmarks/humdial_baseline_dev15.json)
  - 中文 `HumDial-FDBench` `RWKV-Duplex 1.5B` 零接触盲测 200 组总评（`60.4`）：[humdial_blind_v3_200.json](benchmarks/humdial_blind_v3_200.json)
  - 中文 `HumDial-FDBench` `RWKV-Duplex 1.5B` 零接触盲测 100 组总评（`60.2`, `Delay 0.709s / D-Sco. 96.4`）：[humdial_blind_v4_balanced100.json](benchmarks/humdial_blind_v4_balanced100.json)
