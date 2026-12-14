# RWKV-Duplex (v3 2.9B Full-Duplex Voice Chat)

端到端实时全双工中文语音对话系统（支持 **NVIDIA CUDA** 与 **AMD MI250 ROCm/HIP**），基于：

- **LLM Thinker**: `RWKV-7 2.9B DSH-ZH v3`（BF16 合并权重，支持 `<think>` 思考与原生联网工具调用），通过 [`rwkv-lightning-v1.8.20`](https://github.com/Alic-Li/rwkv_lightning_cuda) 原生推理服务运行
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

## 4. 运行自检测试

```bash
python3 tests/test_v3_duplex.py
```

---

## 仓库结构

```text
RWKV-Duplex/
├── py_duplex/                     # 全双工语音对话核心（引擎、SenseVoice、TTS、工具调用、词表）
├── scripts/
│   ├── live_pytorch_lightning_demo.py  # FastAPI WebSocket 实时语音网页服务
│   ├── deploy_mi250_fullstack.sh       # Lightning 后端启动脚本
│   ├── start_mi250_voice_demo.sh       # 语音服务启动脚本
│   └── stop_mi250_fullstack.sh         # 停止脚本
├── src/rwkv/rwkv_vocab_v20230424.txt   # RWKV World 官方词表
├── rwkv-lightning-v1.8.20/             # Lightning 推理后端子模块（CUDA / HIP）
├── tests/test_v3_duplex.py             # v3 生产回归测试
├── start_llm.sh / start_web_voice.sh / stop_all.sh
└── README.md
```
