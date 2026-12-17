# RWKV-Duplex (V4.2 + Stage B Pure Zero-ASR C++/HIP Dual-State Engine)

端到端实时全双工中文语音对话基线（支持 **AMD MI250 ROCm/HIP** 与 **NVIDIA CUDA**），**全程 0% PyTorch 训练与核心推理、0% CTC ASR**，复用单份 `RWKV-7 2.9B DSH-ZH v3` 权重同时充当听觉语义解码器、全双工控制脑与思考/联网对话主脑。

> 历史 v3 混合 ASR 栈与早期 V4.0/V4.2 混合轨迹已归档至 Git 标签 `archive/v3-and-v4-hybrid-20261217`，`main` 分支仅保留当前最优的 **V4.2 + Stage B 纯零 ASR** 生产基线。

## 核心架构与实测指标

- **单权重五状态纯零 ASR 架构（`cpp_v4/`）**：
  - 仅加载 1 份 `RWKV-7 2.9B DSH-ZH v3` 权重，并行维护 5 份独立循环状态（`S_ctrl` / `S_sys` / `S_confirmed` / `S_pre_turn` / `S_content`）。
  - **控制态 `S_ctrl`（V4.2 冠军）**：纯 C++/HIP BF16 SenseVoice-Small（`24-LFR` 单次 HIP Graph 捕获）+ 8 维因果声学韵律/VAD/F0 基频斜率 + `S_ctrl` 专属 `MiSS-r8`（40 MB）+ 模糊抢话 `Soft Volume Ducking (0.35×)`。
  - **内容态 `S_content` & 回滚态 `S_confirmed`（Stage B 纯零 ASR 冠军）**：仅需 **1 个 57 MB `ContentAudioProjector`**（`14.69M` 参数，连续 2 帧 LFR `120ms/token` 直输 **100% 冻结 RWKV-7 2.9B**），原生保留 `<think>`、`<tool_call>` 联网搜索、三月七人设与多轮精确音频记忆回滚，**推理全程永不调用 CTC ASR**。
- **MI250 全量实测验收**（完整消融与复现见 [reports/v4_mi250_ctrl_report.md](reports/v4_mi250_ctrl_report.md)，设计方案见 [docs/V4_DUAL_STATE_AUDIO_EMBED_PROPOSAL.md](docs/V4_DUAL_STATE_AUDIO_EMBED_PROPOSAL.md)）：
  - **全量官方 7,176 句 `AISHELL-1 test` 零 ASR CER**：B1 基座 **`4.28%`**（整句匹配 `69.2%`）/ **B2 生产助手冠军 `5.09%`**（整句匹配 `65.2%`，单句 `151.4 ms`）；在 50 条真实原始 16kHz WAV 同测中 `5.39%` 反超 SenseVoice 自身 CTC ASR（`6.58%`）**1.19 个百分点**。
  - **OOD 语义与零遗忘**：未见说话人 `ryan` 20 题纯语音 OOD 路由 **`20/20 (100%)`** / 洁净 **`20/20 (100%)`**；纯文本 OOD **`20/20 (100%)`**（0.00% 遗忘）；3 轮纯音频记忆回滚（`golden-audio`）误差精确 **`0.00000000`**。
  - **全双工控制（16 路未见真实双声道 WAV）**：附和不误打断 **`100.0% (44/44)`**、句中停顿保持 **`83.1%–97.4%`**、有效打断召回 **`85.7%`**、`S_ctrl` 流式单步延迟 **`15.99–16.05 ms`**。

---

## 1. 下载代码与子模块

```bash
git clone --recurse-submodules git@github.com:w1c2j3/RWKV-Duplex.git
cd RWKV-Duplex
```

## 2. 下载必要权重（HuggingFace 私有仓库）

全部最优基线必要权重均托管在 [`RWKV-Agent-Lab/RWKV-Duplex`](https://huggingface.co/RWKV-Agent-Lab/RWKV-Duplex)（仅含必要模型权重与音色参考音频，不含任何训练数据集）：

```bash
huggingface-cli login
huggingface-cli download RWKV-Agent-Lab/RWKV-Duplex --local-dir models
```

下载完成后 `models/` 目录结构：
- `models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth`（5.49 GiB — RWKV-7 2.9B 主干权重）
- `models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors`（449 MiB — SenseVoice 连续声学编码器）
- `models/v42_ctrl_360ms_miss8/`（40 MiB — V4.2 冠军 `S_ctrl` 适配器 + 专属 `MiSS-r8`）
- `models/v4_stage_b_content_frozen/`（57 MiB — Stage B 冠军纯零 ASR `ContentAudioProjector`）
- `models/Qwen3-TTS-12Hz-1.7B-Base/`（4.33 GiB — 三月七克隆语音合成权重）
- `models/datasets/cn_ref_candidates/march7th/`（5.5 MiB — 三月七音色参考音频）

## 3. 编译纯 C++/HIP / CUDA 零 PyTorch 引擎（5 个原生目标）

```bash
# AMD MI250 (ROCm/HIP)
cmake -S . -B build -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target duplex_extract_ctrl duplex_train_ctrl duplex_extract_content duplex_train_content duplex_v4_cli

# NVIDIA GPU (CUDA)
cmake -S . -B build -DRWKV_GPU_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target duplex_extract_ctrl duplex_train_ctrl duplex_extract_content duplex_train_content duplex_v4_cli
```

## 4. 验收自检与纯零 ASR 闭环发声测试

```bash
# 1. G0 (S_ctrl) & G0-B (Stage B S_content) 数值梯度 + 训推一致 + 回滚自检
LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH ./build/duplex_train_ctrl \
  --model models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth --self-test-only
LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH ./build/duplex_train_content \
  --model models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth --vocab src/rwkv/rwkv_vocab_v20230424.txt --self-test-only

# 2. Stage B 纯零 ASR 黄金三轮音频回滚验收（S_confirmed 回滚误差 = 0.00000000，0% CTC ASR）
RWKV_HIP_ADAPTER_OPT=1 LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH ./build/duplex_v4_cli \
  --mode golden-audio \
  --model models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --sensevoice models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors \
  --ctrl-adapter models/v42_ctrl_360ms_miss8/ctrl_adapter_best.pth \
  --ctrl-miss models/v42_ctrl_360ms_miss8/ctrl_miss_best.pth \
  --content-proj models/v4_stage_b_content_frozen/content_proj_best.pth \
  --json golden_audio_3.jsonl --cmix-sparse no-fc

# 3. 运行基线单元测试（零 ASR 轨迹审计、联网工具缓存、TTS FIFO、构建目标校验）
python3 tests/test_v4_baseline.py

# 4. 运行 100% 零 ASR 全双工闭环发声测试并录制 24kHz WAV
python3 scripts/run_v4_vocal_demo.py --gpu-id 0
```

---

## 仓库结构

```text
RWKV-Duplex/
├── CMakeLists.txt                       # V4.2 + Stage B 纯 C++/HIP/CUDA 零 PyTorch 构建入口
├── cpp_v4/                              # 单权重五状态纯零 ASR 音频直输引擎与原生 MI250 训练器
│   ├── audio/                           #   纯 C++/HIP SenseVoice-Small (24-LFR HIP Graph + 连续隐态提取)
│   ├── common/                          #   V4CT v2 / V4CB 分片协议 + 8 维因果声学韵律/F0 提取器
│   ├── thinker/                         #   CtrlBranchModule + ContentAudioProjector + DualStateDuplexEngine + duplex_v4_cli
│   └── train/                           #   duplex_extract/train_ctrl + duplex_extract/train_content (G0/G0-B/G1 门禁)
├── demos/
│   └── v4_stage_b_zero_asr_demo_timeline.json   # 100% 零 ASR 全双工闭环发声实测毫秒级轨迹
├── docs/V4_DUAL_STATE_AUDIO_EMBED_PROPOSAL.md   # V4 单权重双状态音频直输架构设计方案
├── reports/v4_mi250_ctrl_report.md              # MI250 V4.0–V4.2 & Stage B 全量消融与验收报告
├── py_duplex/                           # 闭环发声测试所需最小联网工具与三月七 TTS 辅助模块
├── scripts/run_v4_vocal_demo.py         # V4.2 + Stage B 纯零 ASR 闭环发声测试与录音脚本
├── src/rwkv/rwkv_vocab_v20230424.txt    # RWKV World 官方词表
├── rwkv-lightning-v1.8.20/              # Lightning 推理/训练后端子模块（CUDA / HIP，保持纯净）
├── tests/test_v4_baseline.py            # V4.2 + Stage B 纯零 ASR 基线验证测试
└── README.md
```
