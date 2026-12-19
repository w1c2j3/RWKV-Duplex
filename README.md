# RWKV-Duplex (Pure Zero-ASR C++/HIP Dual-State Full-Duplex Engine)

端到端实时全双工中文语音对话基线（支持 **AMD MI250 ROCm/HIP** 与 **NVIDIA CUDA**），**全程 0% PyTorch 训练与核心推理、0% CTC ASR**，复用单份 `RWKV-7 2.9B DSH-ZH v3` 权重同时充当听觉语义解码器、全双工控制脑与思考/联网对话主脑。

> 历史 v3 混合 ASR 栈与早期 V4.0/V4.2 混合方案已归档至 Git 标签 `archive/v3-and-v4-hybrid-20261217`，`main` 分支仅保留当前最优的 **纯零 ASR（Pure Zero-ASR）** 生产基线。

## 核心架构与实测指标

- **单权重五状态纯零 ASR 架构（`cpp_v4/`）**：
  - 仅加载 1 份 `RWKV-7 2.9B DSH-ZH v3` 权重，并行维护 5 份独立循环状态（`S_ctrl` / `S_sys` / `S_confirmed` / `S_pre_turn` / `S_content`）。
  - **控制态 `S_ctrl`（0-ASR）**：纯 C++/HIP BF16 SenseVoice-Small（`24-LFR` 单次 HIP Graph 捕获）+ 8 维因果声学韵律/VAD/F0 基频斜率 + `S_ctrl` 专属 `MiSS-r8`（39.3 MiB）+ 附和礼貌压音（`0.65×`）与模糊抢话 `Soft Volume Ducking (0.35×)`。
  - **内容态 `S_content` & 回滚态 `S_confirmed`（0-ASR）**：仅需 **1 个 56.1 MiB `ContentAudioProjector`**（`14.69M` 参数，连续 2 帧 LFR `120ms/token` 直输 **100% 冻结 RWKV-7 2.9B**），原生保留 `<think>`、`<tool_call>` 联网搜索、三月七人设与多轮精确音频记忆回滚，**推理全程永不调用 CTC ASR**。
- **MI250 全量实测验收**（详见完整报告 [reports/v4_zero_asr_report.md](reports/v4_zero_asr_report.md)）：
  - **全量官方 7,176 句 `AISHELL-1 test` 零 ASR CER**：B1 基座 **`4.28%`**（整句 `69.2%`）/ **生产助手冠军 `v2_512` `5.38%`**（整句 `63.7%`，单句 `148.5 ms`，B2 验证 **`val_ce = 0.4312 / ppl = 1.539`**）。
  - **OOD 语义与零遗忘**：未见说话人 `ryan` 20 题纯语音 OOD 路由 **`20/20 (100%)`** / 洁净 **`20/20 (100%)`**（含英文专词 `"Python"` 精准直出）；纯文本 OOD **`20/20 (100%)`**（0.00% 遗忘）；3 轮纯音频记忆回滚（`golden-audio`）误差精确 **`0.00000000`**。
  - **全双工控制（16 路未见真实双声道 WAV）**：附和不误打断 **`100.0% (44/44)`**、句中停顿保持 **`83.1%–97.4%`**、有效打断召回 **`85.7%`**、`S_ctrl` 流式单步延迟 **`15.99–16.05 ms`**。

---

## 1. 下载代码与子模块

```bash
git clone --recurse-submodules https://github.com/w1c2j3/RWKV-Duplex.git
cd RWKV-Duplex
```

## 2. 下载必要权重（HuggingFace 开源仓库，仅权重、无数据集）

全部必要权重托管在 [`RWKV-Agent-Lab/RWKV-Duplex-OpenSource`](https://huggingface.co/RWKV-Agent-Lab/RWKV-Duplex-OpenSource)：

```bash
hf download RWKV-Agent-Lab/RWKV-Duplex-OpenSource --local-dir models
# 发声演示还需公开的 CustomVoice，用于合成测试输入和可选参考音色
hf download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local-dir models/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

下载完成后 `models/` 目录结构：
- `models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth`（5.49 GiB — 共享冻结 RWKV-7 2.9B 主干）
- `models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors`（449 MiB — SenseVoice 连续声学编码器，无 CTC）
- `models/v42_ctrl_360ms_miss8/`（39.3 MiB — 0-ASR 控制态 `S_ctrl` 适配器 + 专属 `MiSS-r8`）
- `models/v4_stage_b_content_frozen/`（56.1 MiB — 0-ASR 内容态 `ContentAudioProjector`）
- `models/Qwen3-TTS-12Hz-1.7B-Base/`（4.33 GiB — 24kHz 语音合成模型）

## 3. 编译纯 C++/HIP / CUDA 零 PyTorch 引擎（5 个原生目标）

```bash
# AMD MI250 (ROCm/HIP)
cmake -S . -B build -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target duplex_extract_ctrl duplex_train_ctrl duplex_extract_content duplex_train_content duplex_v4_cli

# NVIDIA GPU (CUDA)
cmake -S . -B build -DRWKV_GPU_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target duplex_extract_ctrl duplex_train_ctrl duplex_extract_content duplex_train_content duplex_v4_cli
```

## 4. 验收自检与 100% 零 ASR 闭环发声测试

### 浏览器实时通话

完成权重下载和 `duplex_v4_cli` 编译后，使用下方本机演示的 Python 环境，另需 `aiohttp`（已验证 3.14.5）。在仓库根目录执行以下命令。

```bash
./start_web_voice.sh
```

等待模型预热完成，打开 [本机控制台](http://127.0.0.1:8765)，点击「开始通话」并允许使用麦克风。可直接发文字，或在助手播放时插话。语音输入显示时长，保持零 ASR。静音时仍可使用文字输入。挂断会清除引擎的会话状态，前台运行时按 Ctrl+C 关闭服务。

- `web/` 是独立的静态前端，无需 Node.js。由 `scripts/run_v4_web.py` 提供同源 WebSocket，按 80 ms 接收 16 kHz 单声道 PCM16，分段返回 24 kHz 语音。浏览器播完一段后才确认这一段，打断会撤销剩余内容。
- 默认使用 GPU 0 和 Vivian 参考音色。首次运行若没有 `build/v4_inputs/vivian.wav`，会自动调用 CustomVoice 生成测试片段及参考音频。
- 服务只监听本机，同时支持一个会话。可用 `./start_web_voice.sh --gpu-id 0 --port 8765` 更换显卡和端口。远程访问时在浏览器所在电脑运行 `ssh -N -L 8765:127.0.0.1:8765 用户名@服务器`，然后打开同一本机地址。
- 默认关闭联网查询。加入 `--search` 会允许模型通过现有工具将搜索词发给外部搜索或天气服务。

### 本机 NVIDIA 快速复现

在仓库根目录执行。以下编译参数适用于 RTX PRO 6000 Blackwell、CUDA 13.5 和 GCC 15，其他显卡可将 `120` 换为 `native`。已完成上面的编译时可跳过前两条命令。

```bash
cmake -S . -B build -DRWKV_GPU_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15
cmake --build build -j 12 --target duplex_v4_cli
.venv/bin/python scripts/run_v4_vocal_demo.py --gpu-id 0
```

发声脚本使用 Python 3.12、PyTorch 2.9.1、`faster-qwen3-tts==0.3.2`、`qwen-tts==0.1.1`、`numpy` 和 `requests`。核心推理由本机 `build/duplex_v4_cli --mode serve-stdio` 完成。本机 CUDA 默认使用 `--cmix-sparse off`，避免稀疏 FFN 在音频回放时引入状态差异。原来的远端 HIP 配置可用 `--ssh-host mi250-1` 启用。

脚本用合成语音按 80 ms 分块模拟五轮对话，包含联网工具、附和与打断。时间线按音频进度和估算的首音延迟生成，不代表麦克风端到端实测。默认优先使用三月七参考录音，权重包未附带这些录音时自动用 Vivian 合成参考音频，再由 Base 发声。输出为 `demos/v4_local_mix.wav`、`demos/v4_local_stereo.wav`（左用户、右助手）和 `demos/v4_local_timeline.json`。可用 `--out-prefix` 更换前缀。

### 分项自检

```bash
# 1. G0 (S_ctrl) & G0-B (S_content) 数值梯度 + 训推一致 + 回滚自检
LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH ./build/duplex_train_ctrl \
  --model models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth --self-test-only
LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH ./build/duplex_train_content \
  --model models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth --vocab src/rwkv/rwkv_vocab_v20230424.txt --self-test-only

# 2. 生成三轮合成测试输入，随后用原生 CLI 验证音频记忆回滚
.venv/bin/python scripts/run_v4_vocal_demo.py --gpu-id 0 --prepare-only
RWKV_HIP_ADAPTER_OPT=1 LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH ./build/duplex_v4_cli \
  --mode golden-audio \
  --model models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --sensevoice models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors \
  --ctrl-adapter models/v42_ctrl_360ms_miss8/ctrl_adapter_best.pth \
  --ctrl-miss models/v42_ctrl_360ms_miss8/ctrl_miss_best.pth \
  --content-proj models/v4_stage_b_content_frozen/content_proj_best.pth \
  --json build/v4_inputs/golden_audio_3.jsonl

# 3. 运行纯零 ASR 基线验证测试
.venv/bin/python tests/test_v4_baseline.py

# 4. 运行 100% 零 ASR 全双工闭环发声测试并录制 24kHz WAV
.venv/bin/python scripts/run_v4_vocal_demo.py --gpu-id 0
```

---

## 仓库结构

```text
RWKV-Duplex/
├── CMakeLists.txt                       # 纯 C++/HIP/CUDA 零 PyTorch 构建入口
├── cpp_v4/                              # 单权重五状态纯零 ASR 音频直输引擎与原生 MI250 训练器
│   ├── audio/                           #   纯 C++/HIP SenseVoice-Small (24-LFR HIP Graph + 连续隐态提取)
│   ├── common/                          #   V4CT v2 / V4CB 分片协议 + 8 维因果声学韵律/F0 提取器
│   ├── thinker/                         #   CtrlBranchModule + ContentAudioProjector + DualStateDuplexEngine + duplex_v4_cli
│   └── train/                           #   duplex_extract/train_ctrl + duplex_extract/train_content (G0/G0-B/G1 门禁)
├── demos/
│   └── v4_stage_b_zero_asr_demo_timeline.json   # 100% 零 ASR 全双工闭环发声实测毫秒级轨迹
├── reports/v4_zero_asr_report.md        # 纯零 ASR 全双工架构与 MI250 验收报告
├── py_duplex/                           # 闭环发声测试所需最小联网工具与 TTS 辅助模块
├── scripts/run_v4_vocal_demo.py         # 纯零 ASR 闭环发声测试与录音脚本
├── src/rwkv/rwkv_vocab_v20230424.txt    # RWKV World 官方词表
├── rwkv-lightning-v1.8.20/              # Lightning 推理/训练后端子模块（CUDA / HIP，保持纯净）
├── tests/test_v4_baseline.py            # 纯零 ASR 基线验证测试
└── README.md
```
