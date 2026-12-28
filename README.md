# RWKV-Duplex (Pure Zero-ASR Full-Duplex SpeechChat)

端到端实时全双工中文语音对话系统（支持 **AMD ROCm/HIP**、**NVIDIA CUDA** 与 **Android / iOS 双模移动端**）：
- **核心引擎（`cpp_v4/`）**：纯 C++/HIP/CUDA、**0% CTC ASR**、单权重五状态循环架构（`S_ctrl` / `S_sys` / `S_confirmed` / `S_pre_turn` / `S_content`），支持句级流式解码、即时打断精确回滚（`parity = 0.000000`）与运行时热切换角色人设（`set_system_prompt`）。
- **统一运行栈（`py_duplex/`）**：统一配置 Profile（`1.5b-w8a16` / `2.9b-fp16`）、单一事实来源的内置 8 角色动漫画风声线与人设、4 帧 `333 ms` CUDA Graph 块流式 TTS（含 4 ms 余弦无爆音边界平滑）、Web 控制台与移动端 REST/WebSocket 服务。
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

完整测试方法、分场景拆解、消融实验与原始计分审计文件详见 **[reports/official_full_duplex_leaderboard_report.md](reports/official_full_duplex_leaderboard_report.md)**（100% 纯 `RWKV-7` 中英双语全栈实验代码与双榜评测脚本见独立开发分支 [`feat/all-rwkv-bilingual-duplex`](https://github.com/w1c2j3/RWKV-Duplex/tree/feat/all-rwkv-bilingual-duplex)）：

| 权威基准 | 被测模型栈 | 核心架构与单卡总显存 | 官方核心成绩与榜单定位 |
| :--- | :--- | :--- | :--- |
| **ICASSP 2026 `HumDial-FDBench`**（中文官方总榜） | **`RWKV-Duplex 1.5B`**（生产推荐栈） | `RWKV-7 1.5B W8A16` 零 ASR 双状态引擎 + `Anime8 0.6B`（`~5.05 GiB`） | 近场校准 **`Final = 72.1`（Top-3 级）**、450 组跨增益汇总 **`64.2`（全榜第 4 级，`Delay = 0.881s`）**、300 组零接触盲测 **`60.3`（`Delay = 0.794s / D-Sco. = 93.1`）**，全线超越端到端第 1 名 `Lingcon Insight (59.2)`、`Gemini-2.5 (62.3)`、`Freeze-Omni 7B (43.8)` 与 `Moshi 7B (34.5)` |
| **ICASSP 2026 `HumDial-FDBench`**（中文官方总榜） | **`All-RWKV v2`**（100% 纯 `RWKV-7` 双语实验栈） | **`0` 层 Transformer**：`0.4B` 抗噪因果耳朵 + `1.5B` 大脑/仲裁 + `0.4B` 流式嘴巴（`5.23 GiB`） | 近场校准 **`Final = 47.3`**、零门控开箱 **`42.8`（`Delay = 0.859s / D-Sco. = 90.9`）**，首次以零自注意力纯循环架构正面击败 `Freeze-Omni 7B (43.8)`、`AISpeech (43.0)` 与 `Moshi 7B (34.5)`；单独替换纯 `RWKV-7 Talker V4` 消融达 **`64.1`**（超越 `Gemini-2.5`） |
| **`Full-Duplex-Bench v1.5 & v1.0`**（英文国际总榜，全量 `1,388` 条） | **`All-RWKV v2 / v1`**（100% 纯 `RWKV-7` 双语实验栈） | **`0` 层 Transformer**：全栈纯 `RWKV-7` 80 ms 严格因果流式推理（`4.84 ~ 5.23 GiB`） | **`v1.5` 打断回复延迟 `1.09 s`（刷新全球第 1 快！）**、停止延迟 **`0.55 ~ 1.03 s`（开源前 2 快）**、打断应答率 **`49.0%`**（超 `Gemini 2.0 Live 33.0%` 与 `Nova Sonic v1 24.0%`）、**旁人拒识 `38.0%`（开源第 1）**、**背景人声拒识 `43.0%`（开源第 1，超 `Gemini 2.0 Live 30.0%`）**；`v1.0` 句内停顿误抢话 **`TOR = 0.255 ~ 0.445`（开源第 1）**、附和频率 **`Freq = 0.077`（全球第 1）** |

---

## 一、目录结构（统一模块化架构）

```text
RWKV-SpeechChat/
├── CMakeLists.txt                   # 纯 C++/HIP/CUDA 原生构建入口（5 个目标）
├── start_web_voice.sh               # 统一一键启动脚本（自动选环境 + Profile）
├── cpp_v4/                          # 纯 C++/HIP/CUDA 零 ASR 核心推理与训练器
│   ├── audio/                       #   SenseVoice-Small 连续声学编码器（HIP/CUDA Graph）
│   ├── common/                      #   分片协议 + 8 维因果声学韵律/F0 提取
│   ├── thinker/                     #   DualStateDuplexEngine + duplex_v4_cli（流式/热切人设）
│   └── train/                       #   S_ctrl / S_content 原生提取器与训练器
├── py_duplex/                       # 统一 Python 核心运行时包（唯一入口：python -m py_duplex）
│   ├── __main__.py                  #   统一 CLI：serve / voices / export-mobile
│   ├── config.py                    #   DuplexConfig + Profile 解析（auto / 1.5b-w8a16 / 2.9b-fp16）
│   ├── voices.py                    #   8 角色内置声线与人设 Prompt 单一事实来源
│   ├── audio_utils.py               #   16 kHz / 24 kHz DSP 与 4 ms 余弦块边界平滑
│   ├── engine_client.py             #   duplex_v4_cli 持久化 JSON-stdio 流式客户端
│   ├── tts_synth.py                 #   统一流式 TTS（Qwen3-TTS Anime8 / Base / ZipVoice INT8）
│   ├── server.py                    #   全双工 WebSocket + /api/info + /api/voices + /mobile-bundle/
│   ├── dsh_live_tools.py            #   联网天气/搜索工具执行器
│   └── tts_expressive.py            #   情绪标签解析与 PlaybackFIFO
├── web/                             # 独立零构建 Web 全双工控制台（60fps 光球 + 双轨示波器）
├── mobile_app/                      # Flutter 双模 App（Android Kotlin / iOS Swift 硬件 AEC + rwkv_mobile_flutter）
├── scripts/                         # 辅助工具与离线脚本（训练 / 离线包导出 / 离线录演）
│   ├── export_mobile_bundle.py      #   导出移动端 ONNX + 8 角色锚点 + SHA-256 manifest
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

# 指定 Profile 或开放局域网给手机 App 连接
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

# CLI 角色目录与移动端离线包导出参数自检
python -m py_duplex voices
python -m py_duplex export-mobile --help

# Flutter 移动端单元与组件测试（首次运行需先克隆本地依赖包 rwkv_mobile_flutter）
git clone https://github.com/MollySophia/rwkv_mobile_flutter.git mobile_app/packages/rwkv_mobile_flutter && cd mobile_app && flutter pub get && flutter test
```

---

## 六、开源协议（License）

本项目源代码采用 **[Apache License 2.0](LICENSE)** 开源协议发布。
