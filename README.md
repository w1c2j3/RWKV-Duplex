# RWKV-Duplex (Pure Zero-ASR Full-Duplex SpeechChat)

端到端实时全双工中文语音对话系统（支持 **AMD ROCm/HIP**、**NVIDIA CUDA** 与 **Android / iOS 双模移动端**）：
- **核心引擎（`cpp_v4/`）**：纯 C++/HIP/CUDA、**0% CTC ASR**、单权重五状态循环架构（`S_ctrl` / `S_sys` / `S_confirmed` / `S_pre_turn` / `S_content`），支持句级流式解码、即时打断精确回滚（`parity = 0.000000`）与运行时热切换角色人设（`set_system_prompt`）。
- **统一运行栈（`py_duplex/` + `all_rwkv/`）**：统一配置 Profile（`1.5b-bilingual-allrwkv` **100% 纯血全栈零注意力** / `1.5b-w8a16` / `2.9b-fp16`）、单一事实来源的内置 8 角色中英双语声线与人设、4 帧块流式 `24 kHz` TTS（支持 **`--tts-backend rwkv_pure` 纯 `RWKV-7` 嘴巴与因果声码器，`0` 注意力、`0` 外借权重**）、Web 控制台与移动端 REST/WebSocket 服务。
- **全端体验（`web/` + `mobile_app/`）**：Web 实时声场控制台 + Flutter 双模 App（云端/局域网硬件 AEC + 手机本地 `rwkv_mobile_flutter` 离线推理，已验证一加 15 / SM8850 `arm64-v8a` APK）。

---

## 核心指标实测

| 维度 | 生产推荐栈（1.5B Puff v2 W8A16 + Anime8 0.6B，详见 [reports/v4_1p5b_puff_v2_training_report.md](reports/v4_1p5b_puff_v2_training_report.md)） | 基线栈（2.9B FP16，详见 [reports/v4_zero_asr_report.md](reports/v4_zero_asr_report.md)） |
| --- | --- | --- |
| **LLM 显存占用** | **`2.47 GiB`**（`2530 MiB`，W8A16 量化） | `~6.2 GiB`（FP16） |
| **TTS 显存占用** | **`2.10 GiB`**（`Qwen3-TTS-12Hz-0.6B-Anime8`，内置 8 角色） | `~4.4 GiB`（1.7B Base） |
| **整机总显存需求** | **`~4.6–5.2 GiB`（8 GB 显卡即可完整部署）** | `~11–12 GiB` |
| **流式延迟与吞吐** | 稳态首句 **`TTFS 188 ms`** / 首声 **`TTFA 397 ms`** / **`307 tok/s`** | 单步 `S_ctrl 16.0 ms` |
| **全双工控制与回滚** | `S_ctrl` 单步 **`11.4 ms`** / 打断响应 **`0.52 ms`** / 回滚误差 **`0.000000`** | AISHELL-1 零 ASR CER `4.28%–5.38%` |
| **内置 8 角色音色** | 三月七 / 芙宁娜 / 流萤 / 卡芙卡 / 银狼 / 钟离 / 丹恒 / 砂金（ECAPA Top-1 **100%**，CER **0.50%**，瞬切 `0.006 ms`） | 单参考声线克隆 |

---

## 国际权威全双工双榜官方实测（100% 零修改协议）

完整测试方法、分场景拆解、消融实验与原始计分审计文件详见 **[reports/official_full_duplex_leaderboard_report.md](reports/official_full_duplex_leaderboard_report.md)**（从因果听觉耳朵、五状态大脑到纯 `RWKV-7` 流式嘴巴与 `24 kHz` 因果声码器的 **100% 纯血零注意力全栈代码及双榜评测套件**均已合入 `main`）：

| 权威基准 | 被测模型栈 | 核心架构与单卡总显存 | 官方核心成绩与榜单定位 |
| :--- | :--- | :--- | :--- |
| **ICASSP 2026 `HumDial-FDBench`**（中文官方总榜） | **`RWKV-Duplex 1.5B`**（生产推荐栈） | `RWKV-7 1.5B W8A16` 零 ASR 双状态引擎 + `Anime8 0.6B`（`~5.05 GiB`） | 近场校准 **`Final = 72.1`（Top-3 级）**、450 组跨增益汇总 **`64.2`（全榜第 4 级，`Delay = 0.881s`）**、300 组零接触盲测 **`60.3`（`Delay = 0.794s / D-Sco. = 93.1`）**，全线超越端到端第 1 名 `Lingcon Insight (59.2)`、`Gemini-2.5 (62.3)`、`Freeze-Omni 7B (43.8)` 与 `Moshi 7B (34.5)` |
| **ICASSP 2026 `HumDial-FDBench`**（中文官方总榜） | **`All-RWKV v3 Pure`**（**100% 纯血全栈零注意力**） | **耳朵+仲裁+大脑+嘴巴+声码器全链路 `0` 层注意力、`0` 外借权重纯 `RWKV-7`**（`0.4B` 耳朵 + `1.5B` 大脑 + `0.51B` `PureTalkerV5` + `0.13B` `PureVocoder`，**`4.65 GiB`**） | 近场校准 **`Final = 47.4`（刷新纯血全栈纪录，`Int. = 37.3 / Stop = 0.650s`）**、零门控开箱 **`43.6`（`Rej. = 35.0 / Delay = 0.910s / D-Sco. = 89.2`）**，**开箱即超越 `AISpeech (43.0)`、`Cascade (37.7)` 与 `Moshi 7B (34.5)`，近场校准正面击败 `Freeze-Omni 7B (43.8)` `+3.6` 分**！ |
| **`Full-Duplex-Bench v1.5 & v1.0`**（英文国际总榜，全量 `1,388` 条） | **`All-RWKV v3 Pure` / `v2`**（双语纯血全栈） | **全链路 `0` 层注意力纯 `RWKV-7` `v3`（`4.65 GiB`，`EN WER 3.96%`）** / `v2`（`5.23 GiB`） | **`v3` 打断应答率跃升至 `52.5%`（正式超越 `Moshi 7B 50.0%`、`Gemini 2.0 Live 33.0%` 与 `Nova Sonic v1 24.0%`！）**、回复延迟 **`1.09 ~ 1.12 s`（包揽全球前 2 快！）**、附和续讲 **`59.2% ~ 63.3%`**、旁人/背景拒识 **`36.0% ~ 43.0%`（开源第 1）**；`v1.0` `v3` 句内停顿 **`TOR = 0.350`（拒识 `65.0%`）**、附和 **`TOR = 0.327`**、**打断相关性 `Judge = 1.822 / 5`（刷新系列最高！）** |

---

## 核心架构原理：为什么不是 VAD？为什么不是 CTC 转写级联？

传统语音助手采用 **`外部静音 VAD 切分 → ASR/CTC 转文字 → 文本 LLM → TTS`** 级联流水线，存在三大根本缺陷：① VAD 只看静音时长，遇到用户句中思考停顿（“我明天想……呃……”）必误抢话，遇到“嗯嗯 / uh-huh”附和或旁人说话必误打断；② CTC 转成离散文字后彻底丢失语气、叹气、笑声与重叠声场信息；③ 中途被打断时，文本 LLM 不知道扬声器实际播到了哪半句，导致多轮上下文错乱。

**`RWKV-Duplex` 彻底摒弃了外部 VAD 切轮与推理期 CTC 文字转写**，用 **单份 `RWKV-7 1.5B W8A16` 权重在显存中同时维护 5 个循环状态（`DualStateDuplexEngine`）**，全链路由连续声学浮点向量端到端直驱：

```mermaid
flowchart TD
    Mic["16 kHz / 80 ms 实时麦克风流"] --> Ear["连续声学耳朵 (0% CTC 文字解码)<br/>RwkvCausalEar-0.4B (24层纯因果 RWKV-7, 0层自注意力) | SenseVoice 连续编码层"]
    Mic --> Prosody["8 维因果声学韵律提取<br/>(基频 F0 斜率 / 清浊音 / 能量变化)"]

    Ear -->|"512维声学隐向量 + 1024维情绪/事件前缀"| CtrlProj["CtrlBranchModule (7.39M)"]
    Prosody --> CtrlProj
    CtrlProj --> S_ctrl["状态 1: S_ctrl (RWKV-7 持久控制循环态)<br/>每 360ms 输出 5 类语义+韵律全双工决策"]

    S_ctrl -->|"KEEP_LISTENING (句未说完/犹豫)"| Hold["继续倾听 · 绝不抢话"]
    S_ctrl -->|"BACKCHANNEL (嗯嗯 / uh-huh 附和)"| Duck["0.35x~0.65x 礼貌软压音 · 不中断播报"]
    S_ctrl -->|"BARGE_IN (实质打断)"| Rollback["20ms 余弦停播 + S_confirmed 精确记忆回滚<br/>(仅保留扬声器已播子句, parity = 0.000000)"]
    S_ctrl -->|"TURN_COMPLETE (语义+语调收束)"| TurnGo["触发零 ASR 口语生成"]

    Ear -->|"每 2 帧拼接 (120ms / 8.33Hz 连续向量)"| ContProj["ContentAudioProjector (9.45M)<br/>1024 -> 3072 -> 2048 直注 blocks.0.ln0"]
    ContProj --> S_content["状态 2~5: S_sys / S_confirmed / S_pre_turn / S_content<br/>单权重共享 RWKV-7 1.5B 零 ASR 口语大脑 (历史直接存连续音频嵌入)"]
    Rollback -.->|"回滚未播状态"| S_content
    TurnGo --> S_content

    S_content -->|"[情绪标签] 流式子句"| Talker["12.5 Hz 流式嘴巴 + 24 kHz 声码器<br/>纯血全栈 v3 (--tts-backend rwkv_pure): Rwkv7PureTalkerV5 + Rwkv7CausalVocoder (0注意力/0外借权重, 1.27GiB)<br/>生产推荐栈: Qwen3-TTS-0.6B-Anime8"]
    Talker -->|"played 采样点级外放确认 ACK"| S_confirmed_ack["推进 S_confirmed 已听记忆边界"]
    S_confirmed_ack -.-> S_content
```

### 1. 单权重五状态循环机制（[cpp_v4/thinker/dual_state_engine.hpp](cpp_v4/thinker/dual_state_engine.hpp)）

| 循环状态 | 物理作用 | 核心实现细节 |
| :--- | :--- | :--- |
| **`S_ctrl`** | **非 VAD 神经网络话轮与重叠仲裁器** | 跨整场通话持续演进，不随单轮重置。同时接收连续声学语义、副语言情绪事件、8 维基频 `F0` 斜率（[cpp_v4/common/prosody_features.hpp](cpp_v4/common/prosody_features.hpp)）与当前播报状态嵌入，用双声道真人重叠对话（`SmoothConv` + 双语重叠合成会话）以 Stateful TBPTT 监督训练 5 类动作头（[cpp_v4/train/duplex_train_ctrl.cpp](cpp_v4/train/duplex_train_ctrl.cpp)）。 |
| **`S_sys`** | **角色人设与工具协议常驻缓存态** | 启动或热切换角色（`set_system_prompt`）时一次性预填角色人设与联网搜索协议，`O(1)` 显存拷贝即可开启新会话。 |
| **`S_confirmed`** | **用户“真实听过”的地面真值对话记忆** | 用户轮次直接以 **`<aud_bos> [连续声学嵌入序列] <aud_eos>`** 推进状态（无文字转写）；助手轮次**仅在收到前端扬声器 `played` 外放完毕确认后**才按子句增量推进 `S_confirmed`。 |
| **`S_pre_turn`** | **单轮生成前快照态** | 每轮开口前对 `S_confirmed` 做零开销状态快照，异常或空打断时瞬时恢复。 |
| **`S_content`** | **活跃流式思考/工具/口语生成态** | 从 `S_confirmed + 本轮用户连续音频嵌入` 出发，流式生成极短思考链（或直接从音频嵌入触发 `web_search`）与带情绪标签的口语回复；若播报中途遭遇 `BARGE_IN`，立即丢弃未播尾句，从 `S_confirmed + 已播前缀` 精确重构记忆（误差 `0.000000`）。 |

### 2. 常见疑问澄清：为什么 `all_rwkv/ear/` 训练代码里有 `CTCLoss`，推理却是 `0% CTC ASR`？

如果在 [`all_rwkv/ear/`](all_rwkv/ear/) 目录查看纯 `RWKV-7` 因果耳朵（`RwkvCausalEar`）的 Stage-0 训练脚本，会看到一项辅助 `CTCLoss`——**请勿将其误认为 ASR 识别级联**：
- **训练期（干净老师 / 双人重叠带噪学生解耦蒸馏）**：我们将**干净无噪语音**喂给双向注意力老师编码器，同时将**混入 `2.5~18 dB` 第二说话人重叠干扰与房间混响的带噪语音**喂给单向因果 `RWKV-7` 耳朵学生。主损失是直接拟合老师的 **`512` 维连续声学隐状态（`loss_ac`）与 `1024` 维情绪/事件前缀向量（`loss_pref`）**；附加的 `CTCLoss` **仅作为训练期的“防时间漂移音素锚点正则项”**，强迫单向 RNN 在无未来帧前瞻（`lookahead = 0`）和强人声重叠下把每一帧连续特征精确钉在当前 `120 ms` 时刻上，防止隐状态向后拖影发糊。
- **导出与全链路推理期（`100%` 剥离 CTC 头，零文字瓶颈）**：导出权重（`export_ear_safetensors.py`）时 **`ctc_head` 被直接丢弃，不写入 `.safetensors`**；C++ 原生耳朵算子与 Stage 2/3 训练、线上推理引擎中**没有任何 CTC 词表、无文字解码、无 Beam Search**，耳朵输出的连续隐向量全程点对点直通 `RWKV-7 1.5B` 大脑与仲裁器。

---

## 一、目录结构（统一模块化架构）

```text
RWKV-SpeechChat/
├── CMakeLists.txt                   # 纯 C++/HIP/CUDA 原生构建入口（5 个目标）
├── start_web_voice.sh               # 统一一键启动脚本（自动选环境 + Profile）
├── cpp_v4/                          # 纯 C++/HIP/CUDA 零 ASR 核心推理与训练器
│   ├── audio/                       #   RwkvCausalEar 纯因果 RWKV-7 听觉算子 + SenseVoice 连续编码器
│   ├── common/                      #   分片协议 + 8 维因果声学韵律/F0 提取
│   ├── thinker/                     #   DualStateDuplexEngine + duplex_v4_cli（流式/热切人设）
│   └── train/                       #   S_ctrl / S_content 原生提取器与训练器
├── all_rwkv/                        # 100% 纯 RWKV-7 端到端全双工栈（0 层注意力 / 0 外借权重）
│   ├── ear/                         #   RwkvCausalEar (0.1B/0.4B) 干净教师/带噪重叠学生解耦蒸馏与 safetensors 导出
│   ├── duplex/                      #   中英双语 + Code-Switching 全双工大脑与双声道立体声控制语料构建
│   ├── talker/                      #   Rwkv7PureTalkerV5 (34L 纯 RWKV-7) + Rwkv7CausalVocoder (12L RWKV-7 + 因果 SnakeBeta 24kHz)
│   └── scripts/                     #   多卡特征提取、带噪双轮打断微调与 W8A16 合模量化流水线
├── benchmarks/                      # 两大国际全双工权威榜单 100% 官方零修改因果流式评测套件
│   ├── humdial_fdbench/             #   中文 ICASSP 2026 HumDial-FDBench 官方评测驱动
│   └── full_duplex_bench_en/        #   英文 Full-Duplex-Bench (v1.0 & v1.5) 全量 1,388 条官方评测驱动
├── py_duplex/                       # 统一 Python 核心运行时包（唯一入口：python -m py_duplex）
│   ├── __main__.py                  #   统一 CLI：serve / voices / export-mobile
│   ├── config.py                    #   DuplexConfig + Profile 解析（auto / 1.5b-bilingual-allrwkv / 1.5b-w8a16 / 2.9b-fp16）
│   ├── voices.py                    #   8 角色内置声线与人设 Prompt 单一事实来源
│   ├── audio_utils.py               #   16 kHz / 24 kHz DSP 与 4 ms 余弦块边界平滑
│   ├── engine_client.py             #   duplex_v4_cli 持久化 JSON-stdio 流式客户端
│   ├── tts_synth.py                 #   统一流式 TTS（纯血 RWKV-7 PureTalkerV5+PureVocoder / Qwen3-TTS Anime8 / ZipVoice INT8）
│   ├── server.py                    #   全双工 WebSocket + /api/info + /api/voices + /mobile-bundle/
│   ├── dsh_live_tools.py            #   联网天气/搜索工具执行器
│   └── tts_expressive.py            #   情绪标签解析与 PlaybackFIFO
├── web/                             # 独立零构建 Web 全双工控制台（60fps 光球 + 双轨示波器）
├── mobile_app/                      # Flutter 双模 App（Android Kotlin / iOS Swift 硬件 AEC + rwkv_mobile_flutter）
├── scripts/                         # 辅助工具与离线脚本（训练 / 离线包导出 / 离线录演）
│   ├── export_mobile_bundle.py      #   导出移动端 ONNX + 8 角色锚点 + SHA-256 manifest
│   ├── run_pure_allrwkv_demo.py     #   100% 纯 RWKV-7 全功能自动化验收与双声道交互式 HTML5 演示台生成脚本
│   ├── train_qwen3_tts_multispeaker.py  # Qwen3-TTS 多角色 SFT 训练脚本
│   ├── run_v4_vocal_demo.py         #   纯零 ASR 闭环双声道 WAV 录演脚本
│   └── run_v4_web.py                #   py_duplex.server 兼容启动入口
├── tests/                           # 单元测试（test_v4_web.py + test_v4_baseline.py）
├── reports/
│   ├── official_full_duplex_leaderboard_report.md # 中英两大国际全双工权威榜单（HumDial-FDBench & Full-Duplex-Bench）零修改官方评测报告
│   ├── v4_1p5b_puff_v2_training_report.md         # 1.5B Puff v2 (W8A16) 分阶段训练说明、参数清单与复现配置
│   └── v4_zero_asr_report.md                      # 2.9B FP16 基线架构与 MI250 全量验收报告
└── rwkv-lightning-v1.8.20/          # Lightning 推理/训练子模块（保持纯净）
```

---

## 二、快速部署与一键启动

### 0. 环境依赖（Ubuntu / Linux）

- **C++ / GPU 编译依赖**：`cmake >= 3.24`、`build-essential`（支持 C++17 的 GCC/Clang）、`libjsoncpp-dev`、`libssl-dev`、`libsqlite3-dev`、`zlib1g-dev`，以及 **NVIDIA CUDA 12+** 或 **AMD ROCm 6+（HIP）**。
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    cmake build-essential pkg-config libjsoncpp-dev libssl-dev libsqlite3-dev zlib1g-dev
  ```
- **Python 运行环境**：Python `>= 3.10`（推荐使用虚拟环境并通过 [`requirements.txt`](requirements.txt) 或 [`pyproject.toml`](pyproject.toml) 安装）。

### 1. 克隆仓库、配置 Python 环境与编译原生引擎

```bash
git clone --recurse-submodules https://github.com/w1c2j3/RWKV-Duplex.git
cd RWKV-Duplex

# 创建 Python 虚拟环境并安装运行时依赖
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# （可选）也可按需使用 PEP 621 可编辑安装：pip install -e ".[tts,search,export]"

# 编译纯 C++/CUDA 原生推理引擎（AMD MI250 / ROCm 将 CUDA 改为 HIP）
cmake -S . -B build -DRWKV_GPU_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 12 --target duplex_v4_cli
```

### 2. 下载开源权重

完整推理权重已公开托管于 Hugging Face：[`RWKV-Agent-Lab/RWKV-Duplex-OpenSource`](https://huggingface.co/RWKV-Agent-Lab/RWKV-Duplex-OpenSource)（无需申请，全量仅约 **`4.42 GiB`**，8 GB 显存即可运行）：

```bash
hf download RWKV-Agent-Lab/RWKV-Duplex-OpenSource --local-dir models
```

| 权重目录 | 体积 | 说明 |
| --- | :---: | --- |
| `puff_1p5b/` | `1.66 GiB` | RWKV-7 1.5B Puff v2 W8A16 主干 + `S_ctrl` / `S_content` 零 ASR 适配器 |
| `sensevoice_enc_12p5hz/` | `449 MiB` | SenseVoice-Small 连续声学编码器（不启用 CTC ASR） |
| `Qwen3-TTS-12Hz-0.6B-Anime8/best/` | `2.33 GiB` | 内置 8 角色 24 kHz 流式 TTS（三月七 / 芙宁娜 / 流萤 / 卡芙卡 / 银狼 / 钟离 / 丹恒 / 砂金） |

### 3. 一键启动全双工服务（Web + 手机 App 共用）

```bash
# 本机一键启动（自动识别 models/puff_1p5b 启用 1.5B W8A16 + Anime8 8 角色 TTS）
./start_web_voice.sh

# 指定 100% 纯血 RWKV-7 零注意力双语全栈 Profile（4.5~4.65 GiB 总显存）
./start_web_voice.sh --profile 1.5b-bilingual-allrwkv --tts-backend rwkv_pure --models-dir models/release_v3_pure_allrwkv --host 0.0.0.0 --port 8765

# 或指定中文生产 Profile 开放局域网给手机 App 连接
./start_web_voice.sh --profile 1.5b-w8a16 --host 0.0.0.0 --port 8765

# 远端 GPU 跑 1.5B W8A16 + 本机 GPU 跑 8 角色 TTS
./start_web_voice.sh --profile 1.5b-w8a16 --ssh-host <remote-gpu-host> --host 0.0.0.0 --port 8765

# 可选：启用访问 Token 鉴权与联网搜索（在仓库根目录 .env.local 配置 DEEPSEEK_API_KEY 后自动加载）
./start_web_voice.sh --host 0.0.0.0 --port 8765 --token your_secret --search

# 查看内置 8 角色声线 / 导出移动端离线包
python -m py_duplex voices
python -m py_duplex export-mobile
```

打开浏览器访问 `http://127.0.0.1:8765` 即可在拨号前选好角色并直接语音/文字全双工对话。

---

## 三、手机 App（云端 + 本地双模）

详见 [mobile_app/README.md](mobile_app/README.md)，移动端明确区分以下两种运行架构：
- **云端 / 局域网全双工模式（Zero-ASR `S_ctrl` + 硬件 AEC）**：手机端启用原生硬件 AEC 回声消除 + 30 ms 余弦淡出无爆音打断，通过 80 ms PCM16 音频流直连服务端 `/ws` 与 `/api/info`，由 GPU 端原生运行 **0% CTC ASR 的 `S_ctrl` 五态控制（礼貌压音、即时打断与 `S_confirmed` 状态精确回滚）+ `S_content` 音频直输理解 + 8 角色流式 TTS**。
- **本地完全离线模式（端侧级联模式）**：在手机本地离线运行 **`SenseVoice INT8`（`sherpa-onnx` 端侧 ASR）+ `RWKV-7`（`rwkv_mobile_flutter` 高通 QNN HTP v81 NPU / `llama.cpp` GGUF）+ `ZipVoice INT8`（含 `espeak-ng-data` 的 8 角色双语端侧 TTS）** 级联管线；支持在 App 内一键从局域网 `/mobile-bundle/manifest.json` 同步精简离线包并逐文件校验 SHA-256（不会下发冗余 `.pth` 训练权重）。

---

## 四、1.5B Puff v2 训练说明（纯监督 SFT，0% RL）

完整参数清单、SHA-256 血统、消融实验与复现命令详见 **[reports/v4_1p5b_puff_v2_training_report.md](reports/v4_1p5b_puff_v2_training_report.md)**（2.9B 基线见 [reports/v4_zero_asr_report.md](reports/v4_zero_asr_report.md)）。核心核对要点如下：

- **训练引擎与范式**：Duplex 1.5B Puff v2 的主干与双分支全部基于子模块 `rwkv-lightning-v1.8.20`（`rwkv_lightning_cuda` `@ 017f35e`）的纯 C++/HIP/CUDA BF16 引擎完成，**全部阶段均为纯监督学习（next-token CE / 5 类时序分类加权 CE），全流程未使用任何 RL 奖励**。
- **Stage 1（1.5B 对话/工具主干，`rwkv_nora_tune_dp`）**：在公开底座 `rwkv7-g1n-1.5b-20261212-ctx65536.pth` 上联合训练 **Ortho-LoRA `r=64`（`targets=all`, `56.62M`）+ Tier-2 RWKV-7 原生记忆控制参数（`453` 张量, `16.20M`）**，合模为 `puff-v1-merged.pth`。
- **Stage 2（`S_content` 内容分支，`duplex_train_content`）**：分两阶段纯监督 SFT——**Phase B1** 100% 冻结 `puff-v1` 主干，仅训 FP32 `ContentAudioProjector`（`1024→3072→2048`, **`9.45M`**，`val_ce=0.1783`）；**Phase B2** 热启投影器并联合训练 **Ortho-LoRA `r=16`（`targets=all`, `14.16M`）**（`val_ce=0.3006`），随后将 `r=16` 无损合模回主干并量化为 `rwkv7-g1n-1.5b-puff-v2-audio-w8a16.rwkvq`。
- **Stage 3（`S_ctrl` 控制分支，`duplex_train_ctrl`）**：在冻结 `puff-v1` 底座（`miss_rank=0`，**无外挂 `ctrl_miss` / `ctrl_nora` 适配器**，确保与 W8A16 量化主干零开销兼容）上，仅训练 FP32 `CtrlBranchModule`（**`7.39M`**，`audio_adapter` + `emo_evt_proj` + `prosody_proj` + `agent_state_emb` + `turn_head`），采用 5 类全双工动作纯监督加权 CE（`hard_pause_boost=1.50`），`G1=PASS`、`macro_active_F1=0.7011`。

---

## 五、测试验证

```bash
# 服务端协议、配置 Profile、音频边界平滑与权限测试
python -m unittest tests.test_v4_web -v

# 纯零 ASR 基线、语法与文档链接自检
python tests/test_v4_baseline.py

# CLI 角色目录、移动端离线包导出与 100% 纯 RWKV-7 全功能闭环演示台生成
python -m py_duplex voices
python -m py_duplex export-mobile --help
python scripts/run_pure_allrwkv_demo.py --models-dir models/release_v3_pure_allrwkv --out-dir demos/pure_allrwkv_v3_showcase

# Flutter 移动端单元与组件测试（首次运行需先克隆本地依赖包 rwkv_mobile_flutter）
git clone https://github.com/MollySophia/rwkv_mobile_flutter.git mobile_app/packages/rwkv_mobile_flutter && cd mobile_app && flutter pub get && flutter test
```

---

## 六、开源协议（License）

本项目源代码采用 **[Apache License 2.0](LICENSE)** 开源协议发布。
