# RWKV-Duplex · Fusion

基于 **RWKV-7 ("Goose")** 与 **[rwkv_lightning_cuda](https://github.com/Alic-Li/rwkv_lightning_cuda)** 的单卡消费级 GPU 实时全双工语音交互系统（**零 PyTorch 本地推理** + 浏览器 WebRTC 原生 AEC + **Phase 2 L2 原生控制脑 & L2-Hybrid 融合架构**）。

---

> Fusion 使用仓库内的 `rwkv-lightning/` 子模块构建 CUDA 推理后端。下文的 RTX 5070 Ti 跑分来自[原项目](https://github.com/Nice0o0/RWKV-Full-Duplex)，仅作历史参考。

## 核心特性

- **原生 C++/CUDA 推理桥接（`native/rwkv_duplex_bridge.dll`）**
  - 通过 C ABI 直连 `rwkv_lightning_cuda` 的 `rwkv::backend`，原生支持 **W8A16 `.rwkvq`** 量化权重（RWKV-7 2.9B 权重仅占 **2.92 GB VRAM**）、`RWKV_CUDA_GRAPH=1`、State Tuning `.pth` 加载与 Phase 2 连续音频 Embedding 输入（`forward_embeds_f16` / `lookup_raw_embeds_f16`）。
  - 本地推理端 **零 PyTorch 依赖**，单卡 RTX 5070 Ti Laptop GPU（12 GB VRAM）实测整卡显存仅 **~5.3 GB**。
- **Phase 2 L2 原生 360ms 时间片控制脑 + L2-Hybrid 双状态融合**
  - 在真实双声道中文全双工数据集 **SmoothConv（40h 双视角）** 上完成三阶段微调（Stage 2.1 投影层对齐 → Stage 2.2 LoRA `r=32` 全双工控制与回复 → Stage 2.3 `L_PID` 静音稳定正则）。
  - **L2-Hybrid 双状态架构（默认推荐）**：在同一份 2.9B W8A16 权重上仅额外开辟 **10.81 MB** 的独立控制状态 `_l2_ctrl_state` 负责 360ms 原生听/停/抢话/附和仲裁；复用本地已加载的 `SenseVoiceSmall` ONNX 编码器 + **25.3 MB 纯 NumPy CTC 线性头**实现离线中文/英文实时转写（CPU 70–145 ms，0 MB 额外显存），同时由主状态 `_state` 释放完整的 2.9B 通用中文智力。
  - 同时保留 `phase2_mode: "pure_l2"` 开关，随时切换纯端到端音频直通模式，便于后续接入更大规模音频-语义预对齐权重。
- **Zero-VRAM Pinned CPU RAM State Ring Buffer & 播放时间轴精准回滚**
  - 利用 CUDA `cudaHostAlloc` 页锁定内存与非阻塞 Copy Stream 保存 64 槽位完整 RWKV-7 状态快照（`10.81 MB/slot`，显存零额外占用），Capture **0.82 ms** / Restore **0.89–1.06 ms**，逐比特无损（`max_abs_diff == 0.0`）。
  - 快照绑定 TTS 播放时间轴（PTS）与浏览器上报 `client_played_ms`，打断时原子回滚至“用户实际听达的最后一字”。
- **双重 PID 静音状态保护（工程冻结门控 + 训练侧 `L_PID` 正则）**
  - 工程侧 `PIDSilenceGate` 在静音期冻结 `S_t = S_{t-1}` 并保留 160 ms Pre-roll 防止吞首字；训练侧引入 `L_PID` 恒等映射约束，实测连续注入 **60 切片（21.6 秒）** 静音后随机验证码依然 **100% 精准召回**。
- **浏览器 WebRTC 实时调试控制台**
  - 强制开启浏览器原生 AEC/NS/AGC，内置 FSM 状态机、PID 冻结开关、近场抗旁人门限滑块、Committed / Speculative / Rolled-Back 三态字幕、一键附和/打断测试与实时延迟/显存遥测。

---

## 三种运行模式对比

| 模式 | 配置方式 | 感知与仲裁方式 | 回复生成 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 2 L2-Hybrid**（推荐） | `configs/phase2_l2.yaml` (`phase2_mode: "hybrid"`) | L2 原生 360ms 控制头（`_l2_ctrl_state`）+ 本地离线 `SenseVoiceSmall` CTC 转写 | 同模型 2.9B 主对话状态 + `StateRingBuffer` 精准回滚 | 开箱即用：兼具 L2 原生轮次/打断控制、实时用户字幕与完整 2.9B 智能长答 |
| **Phase 2 L2-Pure** | `configs/phase2_l2.yaml` (`phase2_mode: "pure_l2"`) | 360ms 原始音频 → SenseVoice ONNX + NumPy Projector → RWKV-7 单流直通 | 直接由音频嵌入流生成控制 Token 与文本（零 ASR） | 纯端到端 L2 研究验证与大规模音频-语义对齐训练验收 |
| **Phase 1 工程基座** | `configs/default.yaml` (`phase: 1`) | Silero VAD + 流式 Zipformer / 浏览器 ASR + 轻量仲裁器 | RWKV-7 2.9B + `StateRingBuffer` 回滚 | 无 L2 权重时的轻量基线部署 |

### L2-Hybrid 实时数据流

```mermaid
flowchart LR
    Mic["浏览器 WebRTC 麦克风 (AEC 16kHz)"] --> VAD["Silero VAD + 近场门控 + PID Gate"]
    VAD -->|"360ms 切片 (含 160ms Pre-roll)"| SV["SenseVoiceSmall ONNX (CPU INT8)"]
    SV -->|"512d 特征 → NumPy CausalProjector"| Ctrl["RWKV-7 控制状态 _l2_ctrl_state (10.8MB)"]
    Ctrl -->|"<|incomplete|> / <|ignore|> / <|response|>"| Orch["DuplexOrchestrator 全双工编排器"]
    SV -->|"4-Prompt + 25MB NumPy CTC 头"| ASR["本地离线中文/英文实时字幕 (70-145ms)"]
    ASR --> Orch
    Orch -->|"主对话状态 _state (同份 2.9B W8A16)"| Chat["RWKV-7 2.9B 流式生成 + StateRingBuffer (0.8ms DMA)"]
    Chat -->|"短句流式切分"| TTS["Kokoro / Edge-TTS → WebRTC 48kHz 播放"]
    Ctrl -.->|"说话中实质抢话 → 毫秒级回滚"| Chat
```

---

## 实测基准（RTX 5070 Ti Laptop 12 GB + Colab L4 训练）

### 1. Phase 2 L2 三阶段训练进展（Colab L4, SmoothConv 39.32h 双视角）

| 阶段 / 版本 | 训练数据 | Val CE Loss | `<\|incomplete\|>` | `<\|ignore\|>` | `<\|response\|>` | `<\|interrupted\|>` | 3 分类总准确率 |
| :--- | :--- |---:|---:|---:|---:|---:|---:|
| v1 快速验证（100 clips） | 8.0h（729 窗口） | 2.0125 | 91.1% | 82.0% | 67.2% | 70.7% | 83.6% |
| Full Stage 2.1（冻结主干 300 步） | 39.32h（3,435 窗口） | 2.3048 | 92.5% | 88.0% | 50.9% | 86.7% | 86.1% |
| Full Stage 2.2（LoRA `r=32`, 600 步） | 39.32h | 1.6078 | 96.8% | 89.5% | 67.9% | 88.0% | 90.4% |
| **Full Stage 2.3（+ `L_PID`, 300 步）** | 39.32h | **1.5580** | **96.7%** | **88.9%** | **70.1%** | **82.7%** | **90.3%** |

### 2. 本地 RTX 5070 Ti（12 GB, `sm_120`）端到端量化实测（零 PyTorch）

模型：`rwkv7-g1n-2.9b-l2-w8a16.rwkvq`（2.99 GB） + INT8 `sensevoice_encoder.onnx`（214 MB）+ `audio_projector.npz`（32 MB）+ `sensevoice_ctc.npz`（25 MB）

| 测试维度 | 实测指标 | 说明 |
| :--- | :--- | :--- |
| **模型权重显存 / 整卡占用** | **2,924 MiB 权重 / ~5.32 GB 整卡** | 含 GPU Emb（320 MiB）与 10.8 MB/slot 状态 |
| **单 360ms 时间片总延迟** | **100.2 – 102.8 ms**（预算 360 ms） | CPU INT8 SenseVoice `~84 ms` + GPU RWKV 步进 `15.0 – 19.1 ms`（**3.5× 实时余量**） |
| **未见双声道对话 3 分类准确率（量化后端）** | **85.4%**（205 / 240 切片） | `<\|incomplete\|> 99.0%`、`<\|ignore\|> 78.8%`、`<\|response\|> 69.0%` |
| **本地 SenseVoice CTC 离线转写耗时** | **70 – 145 ms（CPU）** | 复用同一 ONNX 编码器，0 MB 额外 VRAM，自带标点与 ITN |
| **L2-Hybrid 真实语音多轮 TTFA** | **80.7 – 89.2 ms** | 2s 静音（关闭门控）0 误触发，多轮指代问答流畅 |
| **State Ring Buffer Capture / Restore** | **0.82 ms / 0.89–1.06 ms** | 64 槽位 Pinned CPU RAM，回滚 logits 差值严格 `0.0` |
| **`L_PID` 长静音记忆保持** | **10.8s & 21.6s 静音均 100% 召回 `936418`** | 通用算术 / 知识问答 / Python 编码无灾难性遗忘 |

---

## 目录结构

```text
RWKV-Duplex/
├── rwkv-lightning/                   # Alic-Li/rwkv_lightning_cuda 子模块
├── assets/
│   └── rwkv_vocab_v20230424.txt      # 内置 RWKV World 词表（开箱即用）
├── configs/
│   ├── default.yaml                  # Phase 1 通用便携配置（支持 ${ENV:-default}）
│   ├── phase2_l2.yaml                # Phase 2 L2-Hybrid / L2-Pure 通用便携配置
│   └── local.example.yaml            # 本机私有路径覆盖模板（复制为 local.yaml，gitignored）
├── docs/
│   ├── ARCHITECTURE.md               # 系统架构设计、双阶段协议与真卡实测基线
│   └── PHASE2_L2_GUIDE.md            # Phase 2 L2 云端训练、零 PyTorch 合并量化与本地部署手册
├── native/                           # 链接 rwkv_lightning_cuda 的 C++/CUDA 动态库
│   ├── CMakeLists.txt
│   ├── rwkv_duplex_bridge.h
│   └── rwkv_duplex_bridge.cpp
├── scripts/
│   ├── setup.py                      # 本地路径配置与环境自检（--check）
│   ├── run_server.ps1                # Windows 一键启动脚本（支持 -Config / -Model / -Mock）
│   ├── run_server.sh                 # Linux 一键启动脚本
│   ├── extract_sensevoice_ctc.py     # HTTP Range 零 PyTorch 提取 SenseVoiceSmall 25MB CTC 头
│   ├── download_speech_models.py     # 可选下载 Silero VAD / Sherpa Zipformer / Kokoro TTS
│   ├── colab_l2_job.py               # Colab L4/A100 端到端 L2 特征提取 + 三阶段训练 + 导出
│   ├── merge_l2_delta_to_pth.py      # 零 PyTorch Memmap 合并 LoRA Delta 至 BlinkDL .pth
│   ├── test_l2_local_gpu.py          # 本地 RTX GPU 360ms 延迟与 L_PID 静音召回基准
│   ├── eval_l2_local_gt.py           # 未见双声道 Ground-Truth 控制准确率与智力保持评测
│   └── test_hybrid_l2_e2e.py         # L2-Hybrid 真实语音多轮对话端到端验证
├── src/rwkv_duplex/
│   ├── config.py                     # Pydantic 配置模型
│   ├── core/                         # NativeRWKVBackend / L2TimeSliceEngine / StateRingBuffer / PIDGate / Orchestrator
│   ├── perception/                   # Silero VAD / Sherpa ASR / KaldiLfr + ONNX SenseVoice + NumPy Projector + CTC Decoder
│   ├── protocol/                     # TimeSlice 协议 (360ms / 65530..65535 控制 Token) & DataChannel 事件
│   ├── speech/                       # StreamingTextChunker / Kokoro / Edge-TTS / ToneTestTTS
│   ├── server/                       # FastAPI 信令 + aiortc WebRTC 会话与可中断音频轨
│   └── training/                     # SmoothConv 预处理 / CausalAudioProjector / L_PID / train_l2 / ONNX 导出
├── tests/                            # 21 项单元测试 + GPU 真卡基准测试
├── web/                              # 浏览器 WebRTC 实时通话与遥测调试控制台
└── pyproject.toml
```

---

## 开箱即用：从零拉取到跑起来（Windows & Linux）

> **只想先看 WebRTC 界面和全双工状态机（无需 GPU / 无需模型）？**
> 安装依赖后直接运行 `python -m rwkv_duplex.server.app --mock`，打开 `http://127.0.0.1:8765` 即可体验。

### 第 1 步：初始化子模块并安装 Python 依赖（本地零 PyTorch）

```bash
# 在 RWKV-Duplex 仓库根目录执行
git switch Fusion
git submodule update --init --recursive
python -m venv .venv

# Windows
.\.venv\Scripts\pip.exe install -e ".[dev,speech]"
# Linux
./.venv/bin/pip install -e ".[dev,speech]"
source .venv/bin/activate
```

### 第 2 步：编译原生 C++/CUDA 推理桥接库

CMake 默认从 `rwkv-lightning/` 构建并链接 `rwkv::backend`。需要 CUDA Toolkit、OpenSSL、SQLite3 和 JsonCpp 的开发文件。若要使用其他 Lightning 源码目录，可在配置时传入 `-DRWKV_LIGHTNING_ROOT=/path/to/rwkv_lightning_cuda`。

```bash
# Linux（生成 native/build/librwkv_duplex_bridge.so）
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build native/build --parallel --target rwkv_duplex_bridge

# Windows（生成 native/build/Release/rwkv_duplex_bridge.dll）
cmake -S native -B native/build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_TOOLCHAIN_FILE=/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build native/build --config Release --parallel --target rwkv_duplex_bridge
```

### 第 3 步：下载权重

以下命令在仓库根目录用 Bash 执行，需要 GNU Wget。Windows 用户可以在 WSL 中执行。`-c` 支持断点续传，`-O` 指定保存路径。已有完整文件时，跳过对应命令即可。RWKV 词表已随仓库提供。

#### L2-Hybrid 主模型和音频包（推荐）

使用 `configs/phase2_l2.yaml` 时，下载[同一版本的主模型和四个音频文件](https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex/tree/main)，合计约 3.5 GB。若已有完整的 `local_bundle/`，只需执行下面第一组命令。

```bash
mkdir -p checkpoints/g1n-2.9b-l2
wget -c -O checkpoints/g1n-2.9b-l2/rwkv7-g1n-2.9b-l2-w8a16.rwkvq \
  https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex/resolve/main/rwkv7-g1n-2.9b-l2-w8a16.rwkvq
```

```bash
mkdir -p checkpoints/g1n-2.9b-l2/local_bundle
wget -c -O checkpoints/g1n-2.9b-l2/local_bundle/audio_projector.npz \
  https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex/resolve/main/local_bundle/audio_projector.npz
wget -c -O checkpoints/g1n-2.9b-l2/local_bundle/sensevoice_encoder.onnx \
  https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex/resolve/main/local_bundle/sensevoice_encoder.onnx
wget -c -O checkpoints/g1n-2.9b-l2/local_bundle/sensevoice_frontend.npz \
  https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex/resolve/main/local_bundle/sensevoice_frontend.npz
wget -c -O checkpoints/g1n-2.9b-l2/local_bundle/sensevoice_ctc.npz \
  https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex/resolve/main/local_bundle/sensevoice_ctc.npz
```

L2-Hybrid 用 `sensevoice_ctc.npz` 做本地转写。选择 `pure_l2` 时可跳过最后一条命令。

#### 本地语音检测和语音合成（可选，两个阶段通用）

Silero VAD 和 Kokoro 分别用于检测人声和合成语音。省略时，默认配置可回退到 RMS 检测和在线 Edge-TTS。

```bash
mkdir -p models
wget -c -O models/silero_vad.onnx \
  https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx

mkdir -p models/kokoro-v1.1-zh
wget -c -O models/kokoro-multi-lang-v1_1.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2
tar -xjf models/kokoro-multi-lang-v1_1.tar.bz2 --strip-components=1 -C models/kokoro-v1.1-zh
```

#### Phase 1 通用模型和本地转写（仅使用 `configs/default.yaml` 时需要）

已经选择 L2-Hybrid 的用户可跳过本节。Phase 1 可以复用已有的 RWKV-7 权重，或下载下面的 G1n 2.9B 底座。需要本地中英文转写时再下载 Zipformer。

```bash
mkdir -p models
wget -c -O models/rwkv7-g1n-2.9b-20261212-ctx65536.pth \
  https://huggingface.co/BlinkDL/rwkv7-g1/resolve/main/rwkv7-g1n-2.9b-20261212-ctx65536.pth

mkdir -p models/sherpa-onnx-streaming-zipformer-bilingual-zh-en
wget -c -O models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2
tar -xjf models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2 \
  --strip-components=1 -C models/sherpa-onnx-streaming-zipformer-bilingual-zh-en
```

#### 检查模型路径

按所选模式执行一条自检命令。自检只检查文件是否存在，不会下载权重。若路径仍指向旧目录，请检查 `configs/*.local.yaml` 和 `RWKV_MODEL_PATH`。

```bash
# L2-Hybrid
python scripts/setup.py --check --config configs/phase2_l2.yaml

# Phase 1
python scripts/setup.py --check --config configs/default.yaml
```

**模型路径配置方式（3 选 1，无需修改仓库里被 Git 跟踪的 YAML）：**

- **方式 A · 零配置自动发现（最省事）**
  直接把任意名称的 RWKV-7 `.rwkvq` 或 `.pth` 文件丢进 `models/` 目录（Phase 2 模型丢进 `checkpoints/g1n-2.9b-l2/`），程序启动时会自动扫描并优先加载 `.rwkvq`，**一行配置都不用改**。
- **方式 B · 一条命令配置 & 环境体检（推荐，模型放在别的盘/目录时）**
  运行跨平台配置向导 `scripts/setup.py`，自动写入被 `.gitignore` 忽略的 `configs/<profile>.local.yaml` 和 `configs/local.yaml`：
  ```bash
  # Phase 1：指定外部模型路径并检查所有依赖
  python scripts/setup.py --model /path/to/rwkv7-2.9b-w8a16.rwkvq

  # Phase 2 L2-Hybrid：指定 L2 模型与完整音频包目录
  python scripts/setup.py --config configs/phase2_l2.yaml \
    --model /path/to/rwkv7-g1n-2.9b-l2-w8a16.rwkvq \
    --bundle-dir /path/to/local_bundle

  # 或者不带参数运行交互式向导 / 仅做体检
  python scripts/setup.py
  python scripts/setup.py --check --config configs/phase2_l2.yaml
  ```
- **方式 C · 命令行参数或环境变量直传（适合服务器 / 脚本 / Docker）**
  ```bash
  # 命令行直接覆盖
  python -m rwkv_duplex.server.app --config configs/phase2_l2.yaml \
    --model /path/to/model.rwkvq --bundle-dir /path/to/local_bundle

  # 或通过环境变量（优先级最高）
  # RWKV_MODEL_PATH / RWKV_VOCAB_PATH / RWKV_BRIDGE_LIB / RWKV_TUNE_CACHE / RWKV_TUNE_CACHE_DIR / RWKV_PHASE2_BUNDLE_DIR
  ```

### 第 4 步：启动 WebRTC 全双工服务

```bash
# Windows
.\scripts\run_server.ps1 -Config configs/phase2_l2.yaml   # Phase 2 L2-Hybrid（推荐）
.\scripts\run_server.ps1                                   # Phase 1
.\scripts\run_server.ps1 -Mock                             # 无 GPU 界面演示

# Linux
./scripts/run_server.sh --config configs/phase2_l2.yaml
./scripts/run_server.sh --config configs/default.yaml
./scripts/run_server.sh --mock
```

在运行服务的电脑上打开 `http://127.0.0.1:8765`，点击 **开始 WebRTC 通话 (AEC)**，允许浏览器使用麦克风。

#### 从另一台设备使用麦克风

`--host 0.0.0.0` 让服务监听所有 IPv4 网卡。通过 `http://局域网IP:8765` 打开时，浏览器通常会禁用[麦克风接口](https://developer.mozilla.org/zh-CN/docs/Web/API/MediaDevices/getUserMedia)。此时 WebRTC 数据通道仍可连接，页面仅支持文字输入。

**通过 SSH 转发现有 HTTP 服务**。在使用麦克风的电脑上执行以下命令，将 `user@server` 换成服务器的 SSH 用户名和地址。

```bash
ssh -N -L 127.0.0.1:18765:127.0.0.1:8765 user@server
```

保持 SSH 连接，打开 `http://127.0.0.1:18765`。此命令转发网页和信令，WebRTC 媒体仍需两端网络可达。

**通过 HTTPS 直接访问**。准备客户端信任且包含访问域名或 IP 的证书和配套私钥。若原 HTTP 服务占用 8765 端口，先停止它。将以下路径替换为服务器上的实际文件路径。

```bash
./scripts/run_server.sh --config configs/phase2_l2.yaml --host 0.0.0.0 --port 8765 \
  --ssl-certfile /path/to/cert.pem --ssl-keyfile /path/to/key.pem
```

在客户端打开 `https://服务器域名或IP:8765`，确认浏览器信任证书，再开始通话。私钥只保留在服务器上。服务没有登录验证，请限制在可信网络内使用。

### 第 5 步：运行测试与 GPU 基准

```bash
# 运行离线单元测试（FSM / 回滚 / 协议 / 自动发现与便携配置 / L2 运行时 / Hybrid 编排器）
pytest -q tests/test_l2_runtime.py tests/test_l2_training_pipeline.py tests/test_protocol_and_fsm.py tests/test_orchestrator_mock.py

# 本地 GPU 360ms 实时性与 L_PID 静音召回基准
python scripts/test_l2_local_gpu.py \
  --model checkpoints/g1n-2.9b-l2/rwkv7-g1n-2.9b-l2-w8a16.rwkvq \
  --bundle-dir checkpoints/g1n-2.9b-l2/local_bundle

# L2-Hybrid 真实语音多轮端到端验收
python scripts/test_hybrid_l2_e2e.py
```

---

## Phase 2 L2 训练与后续演进

完整的 Colab L4/A100 训练流程、零 PyTorch 本地 LoRA 合并（`merge_l2_delta_to_pth.py`）与 W8A16 量化步骤详见 **[docs/PHASE2_L2_GUIDE.md](docs/PHASE2_L2_GUIDE.md)**，底层架构与设计推导详见 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**。

### 已知边界与下一步规划
- **当前 40h SmoothConv 权重的能力边界**：40h 自然闲聊微调已将 **L2 原生全双工轮次/打断控制脑**（99% 语音中检测、85–90% 三分类控制、21.6s 静音不遗忘）训稳，但不足以支撑 `pure_l2` 模式下无 ASR 的复杂开放域长答；因此当前生产默认使用 **L2-Hybrid**（L2 控制脑 + 本地 SenseVoice CTC + 2.9B 主对话大脑）。
- **后续 Pure-L2 升级路径**：新增 **Stage 2.1b 大规模语音-语义对齐**（150h–500h 中文 ASR 转写 + 语音问答指令对），再与高频附和降采样后的 SmoothConv 混训，即可直接复用现有 `pure_l2` 零 PyTorch 运行时无缝升级。
