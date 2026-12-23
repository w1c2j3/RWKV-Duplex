# RWKV-Duplex (Pure Zero-ASR Full-Duplex SpeechChat)

端到端实时全双工中文语音对话系统（支持 **AMD ROCm/HIP**、**NVIDIA CUDA** 与 **Android / iOS 双模移动端**）：
- **核心引擎（`cpp_v4/`）**：纯 C++/HIP/CUDA、**0% CTC ASR**、单权重五状态循环架构（`S_ctrl` / `S_sys` / `S_confirmed` / `S_pre_turn` / `S_content`），支持句级流式解码、即时打断精确回滚（`parity = 0.000000`）与运行时热切换角色人设（`set_system_prompt`）。
- **统一运行栈（`py_duplex/`）**：统一配置 Profile（`1.5b-w8a16` / `2.9b-fp16`）、单一事实来源的内置 8 角色动漫画风声线与人设、4 帧 `333 ms` CUDA Graph 块流式 TTS（含 4 ms 余弦无爆音边界平滑）、Web 控制台与移动端 REST/WebSocket 服务。
- **全端体验（`web/` + `mobile_app/`）**：Web 实时声场控制台 + Flutter 双模 App（云端/局域网硬件 AEC + 手机本地 `rwkv_mobile_flutter` 离线推理，已验证一加 15 / SM8850 `arm64-v8a` APK）。

---

## 核心指标实测

| 维度 | 生产推荐栈（1.5B Puff W8A16 + Anime8 0.6B） | 基线栈（2.9B FP16，详见 [reports/v4_zero_asr_report.md](reports/v4_zero_asr_report.md)） |
| --- | --- | --- |
| **LLM 显存占用** | **`2.47 GiB`**（`2530 MiB`，W8A16 量化） | `~6.2 GiB`（FP16） |
| **TTS 显存占用** | **`2.10 GiB`**（`Qwen3-TTS-12Hz-0.6B-Anime8`，内置 8 角色） | `~4.4 GiB`（1.7B Base） |
| **整机总显存需求** | **`~4.6–5.2 GiB`（8 GB 显卡即可完整部署）** | `~11–12 GiB` |
| **流式延迟与吞吐** | 稳态首句 **`TTFS 188 ms`** / 首声 **`TTFA 397 ms`** / **`307 tok/s`** | 单步 `S_ctrl 16.0 ms` |
| **全双工控制与回滚** | `S_ctrl` 单步 **`11.4 ms`** / 打断响应 **`0.52 ms`** / 回滚误差 **`0.000000`** | AISHELL-1 零 ASR CER `4.28%–5.38%` |
| **内置 8 角色音色** | 三月七 / 芙宁娜 / 流萤 / 卡芙卡 / 银狼 / 钟离 / 丹恒 / 砂金（ECAPA Top-1 **100%**，CER **0.50%**，瞬切 `0.006 ms`） | 单参考声线克隆 |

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
├── reports/v4_zero_asr_report.md    # 架构与 MI250 全量验收报告
└── rwkv-lightning-v1.8.20/          # Lightning 推理/训练子模块（保持纯净）
```

---

## 二、快速部署与一键启动

### 1. 克隆仓库与编译原生引擎

```bash
git clone --recurse-submodules https://github.com/w1c2j3/RWKV-Duplex.git
cd RWKV-Duplex

# NVIDIA CUDA（AMD MI250 将 CUDA 改为 HIP）
cmake -S . -B build -DRWKV_GPU_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 12 --target duplex_v4_cli
```

### 2. 下载开源权重

所有开源推理权重均公开托管于 Hugging Face：[`RWKV-Agent-Lab/RWKV-Duplex-OpenSource`](https://huggingface.co/RWKV-Agent-Lab/RWKV-Duplex-OpenSource)（无需申请，可直接匿名下载）。

- **方式 A（推荐）：仅下载 `1.5B W8A16 + Anime8 0.6B` 生产推荐栈（共约 `4.45 GiB`，8 GB 显存即可运行）**

```bash
hf download RWKV-Agent-Lab/RWKV-Duplex-OpenSource \
  --include "puff_1p5b/*" \
  --include "sensevoice_enc_12p5hz/*" \
  --include "Qwen3-TTS-12Hz-0.6B-Anime8/best/*" \
  --local-dir models
```

- **方式 B：下载全量权重（含 `1.5B W8A16` 推荐栈 + `2.9B FP16` 基线栈 + `1.7B-Base` TTS，共约 `14.2 GiB`）**

```bash
hf download RWKV-Agent-Lab/RWKV-Duplex-OpenSource --local-dir models
```

| 权重目录 / 文件 | 体积 | 适用 Profile | 说明 |
| --- | :---: | :---: | --- |
| `puff_1p5b/` | `1.67 GiB` | `1.5b-w8a16`（默认推荐） | RWKV-7 1.5B Puff v2 W8A16 主干 + `S_ctrl` / `S_content` 零 ASR 适配器 |
| `sensevoice_enc_12p5hz/` | `449 MiB` | `1.5b-w8a16` / `2.9b-fp16` | SenseVoice-Small 连续声学编码器（不启用 CTC ASR） |
| `Qwen3-TTS-12Hz-0.6B-Anime8/best/` | `2.33 GiB` | `1.5b-w8a16`（默认推荐） | 内置 8 角色流式 TTS（三月七 / 芙宁娜 / 流萤 / 卡芙卡 / 银狼 / 钟离 / 丹恒 / 砂金） |
| `rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth` + `v42_ctrl_360ms_miss8/` + `v4_stage_b_content_frozen/` | `5.58 GiB` | `2.9b-fp16` | 2.9B FP16 基线主干与零 ASR 控制/内容适配权重 |
| `Qwen3-TTS-12Hz-1.7B-Base/` | `4.33 GiB` | `2.9b-fp16`（可选） | 1.7B Base 参考声线克隆 TTS |

### 3. 一键启动全双工服务（Web + 手机 App 共用）

```bash
# 本机一键启动（自动识别 models/puff_1p5b 启用 1.5B W8A16 + Anime8 8 角色 TTS）
./start_web_voice.sh

# 指定 Profile 或开放局域网给手机 App 连接
./start_web_voice.sh --profile 1.5b-w8a16 --host 0.0.0.0 --port 8765

# 远端 MI250 跑 1.5B W8A16 + 本机 GPU 跑 8 角色 TTS
./start_web_voice.sh --profile 1.5b-w8a16 --ssh-host mi250-1 --host 0.0.0.0 --port 8765

# 可选：启用访问 Token 鉴权与联网搜索（在仓库根目录 .env.local 配置 DEEPSEEK_API_KEY 后自动加载）
./start_web_voice.sh --host 0.0.0.0 --port 8765 --token your_secret --search

# 查看内置 8 角色声线 / 导出移动端离线包
python -m py_duplex voices
python -m py_duplex export-mobile
```

打开浏览器访问 `http://127.0.0.1:8765` 即可在拨号前选好角色并直接语音/文字全双工对话。

---

## 三、手机 App（云端 + 本地双模）

详见 [mobile_app/README.md](mobile_app/README.md)：
- **云端 / 局域网模式**：原生硬件 AEC 回声消除 + 30 ms 余弦淡出无爆音打断，直连上述服务的 `/ws` 与 `/api/info`。
- **本地完全离线模式**：集成 `rwkv_mobile_flutter`（高通 QNN HTP v81 NPU / `llama.cpp` GGUF），并支持在 App 内一键从局域网 `/mobile-bundle/manifest.json` 同步并校验 SHA-256 离线包。

---

## 四、测试验证

```bash
# 服务端协议、配置 Profile、音频边界平滑与权限测试
.venv-export/bin/python -m unittest tests.test_v4_web -v

# 纯零 ASR 基线、语法与文档链接自检
.venv-export/bin/python tests/test_v4_baseline.py

# Flutter 移动端单元与组件测试
cd mobile_app && flutter test
```
