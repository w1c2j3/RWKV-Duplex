# RWKV-Duplex (V4.2 Pure C++/HIP Dual-State + v3 Production Full-Duplex Voice Chat)

端到端实时全双工中文语音对话系统（支持 **AMD MI250 ROCm/HIP** 与 **NVIDIA CUDA**），包含两套完整能力：

- **V4.2 纯 C++/HIP 零 PyTorch 单权重双状态音频直输引擎（`cpp_v4/`）**：
  - 复用单份 `RWKV-7 2.9B DSH-ZH v3` 权重，并行维护 5 份独立循环状态（`S_ctrl` / `S_sys` / `S_confirmed` / `S_pre_turn` / `S_content`）
  - **纯 C++/HIP BF16 SenseVoice-Small 前端**（70 层 SAN-M Conformer、`24-LFR` HIP Graph 捕获、`O(chunk)` 增量流式 + Greedy CTC）+ **8 维因果声学韵律/VAD/F0 基频斜率**直输 `S_ctrl`
  - **零 PyTorch 原生 MI250 训练器**（`duplex_extract_ctrl` + `duplex_train_ctrl`，支持冻结主干或 `S_ctrl` 专属 `MiSS`、`S_content` 0 退化，内置 G0 梯度/训推一致/回滚自检与 G1 音频消融门禁）
  - **MI250 16 路未见真实双声道 WAV 实测**：附和不误打断 **`100.0% (44/44)`**、句中停顿保持 **`83.1%–97.4%`**、有效打断召回 **`85.7%`**、`S_ctrl` 单步耗时 **`15.99–16.05 ms`**、`S_confirmed` 状态回滚误差精确 **`0.00000000`**（完整设计见 [docs/V4_DUAL_STATE_AUDIO_EMBED_PROPOSAL.md](docs/V4_DUAL_STATE_AUDIO_EMBED_PROPOSAL.md)，全量实验报告见 [reports/v4_mi250_ctrl_report.md](reports/v4_mi250_ctrl_report.md)）
- **v3 生产 WebSocket 语音对话服务（`py_duplex/`）**：
  - **LLM Thinker**: `RWKV-7 2.9B DSH-ZH v3`（`<think>` 思考 + 原生联网工具调用），通过 [`rwkv-lightning-v1.8.20`](https://github.com/Alic-Li/rwkv_lightning_cuda) 原生推理服务运行
  - **Audio Ear**: `SenseVoice 12.5Hz` 流式语音理解前端（长句分段保尾、情绪感知）
  - **Expressive TTS**: `Qwen3-TTS-12Hz-1.7B-Base`（三月七零样本音色克隆，`PlaybackFIFO` 精确分句播放确认与即时打断）
  - **WebSocket UI**: FastAPI 实时全双工语音网页（会话隔离、重置确认、播放确认回滚）

---

## 1. 下载代码与子模块

```bash
git clone --recurse-submodules git@github.com:w1c2j3/RWKV-Duplex.git
cd RWKV-Duplex
```

## 2. 下载权重（HuggingFace 私有仓库）

全部 3 套生产权重与音色参考音频均托管在 `RWKV-Agent-Lab/RWKV-Duplex`：

```bash
huggingface-cli login
huggingface-cli download RWKV-Agent-Lab/RWKV-Duplex --local-dir models
```

下载完成后 `models/` 目录结构：
- `models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth` (5.5 GB)
- `models/sensevoice_enc_12p5hz/` (450 MB)
- `models/Qwen3-TTS-12Hz-1.7B-Base/` (4.3 GB)
- `models/datasets/cn_ref_candidates/march7th/` (三月七音色参考音频)

## 3. 一键启动与停止

### 启动 Lightning 推理后端（默认端口 `18430`，GPU `0`）
```bash
./start_llm.sh models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth 18430 0
```

### 启动全双工语音 Web 服务（默认端口 `18765`，GPU `1`）
```bash
./start_web_voice.sh 18430 18765 1
```

打开浏览器访问 `http://127.0.0.1:18765` 即可开始实时语音对话。

### 停止所有服务
```bash
./stop_all.sh
```

## 4. 构建与运行 V4.2 纯 C++/HIP 零 PyTorch 双状态引擎

### 编译 3 个原生二进制（MI250 HIP / NVIDIA CUDA）
```bash
# AMD MI250 (ROCm/HIP)
cmake -S . -B build -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target duplex_extract_ctrl duplex_train_ctrl duplex_v4_cli

# NVIDIA GPU (CUDA)
cmake -S . -B build -DRWKV_GPU_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target duplex_extract_ctrl duplex_train_ctrl duplex_v4_cli
```

### 运行 G0 数学自检、黄金多轮回滚与真实 WAV 评测
```bash
# 1. G0 11 切片有限差分梯度 + 训推一致 + 状态回滚自检
LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH ./build/duplex_train_ctrl \
  --model models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth --self-test-only

# 2. 黄金多轮回滚验收（S_confirmed 回滚误差 = 0.00000000）
RWKV_HIP_ADAPTER_OPT=1 LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH ./build/duplex_v4_cli \
  --mode golden \
  --model models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --sensevoice models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors \
  --ctrl-adapter models/v42_ctrl_360ms_miss8/ctrl_adapter_best.pth \
  --ctrl-miss models/v42_ctrl_360ms_miss8/ctrl_miss_best.pth \
  --cmix-sparse no-fc
```

## 5. 运行 v3 回归测试

```bash
python3 tests/test_v3_duplex.py
```

---

## 仓库结构

```text
RWKV-Duplex/
├── CMakeLists.txt                       # V4.2 纯 C++/HIP/CUDA 零 PyTorch 构建入口
├── cpp_v4/                              # V4.2 单权重双状态音频直输引擎与原生训练器
│   ├── audio/                           #   纯 C++/HIP SenseVoice-Small (24-LFR HIP Graph + CTC)
│   ├── common/                          #   V4CT v2 分片协议 + 8 维因果声学韵律/F0 提取器
│   ├── thinker/                         #   CtrlBranchModule + DualStateDuplexEngine + duplex_v4_cli
│   └── train/                           #   duplex_extract_ctrl + duplex_train_ctrl (G0/G1 自动门禁)
├── docs/V4_DUAL_STATE_AUDIO_EMBED_PROPOSAL.md   # V4 架构设计方案与落地结论
├── reports/v4_mi250_ctrl_report.md              # MI250 V4.0–V4.2 全量消融与实测报告
├── py_duplex/                           # v3 全双工语音对话服务核心（引擎、SenseVoice、TTS、工具）
├── scripts/
│   ├── run_v4_vocal_demo.py             # V4.2 闭环发声全双工测试与录音脚本
│   ├── live_pytorch_lightning_demo.py   # FastAPI WebSocket 实时语音网页服务
│   ├── deploy_mi250_fullstack.sh        # Lightning 后端启动脚本
│   ├── start_mi250_voice_demo.sh        # 语音服务启动脚本
│   └── stop_mi250_fullstack.sh          # 停止脚本
├── src/rwkv/rwkv_vocab_v20230424.txt    # RWKV World 官方词表
├── rwkv-lightning-v1.8.20/              # Lightning 推理后端子模块（CUDA / HIP，保持纯净）
├── tests/test_v3_duplex.py              # v3 生产回归测试
├── start_llm.sh / start_web_voice.sh / stop_all.sh
└── README.md
```
