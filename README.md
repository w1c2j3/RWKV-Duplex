# RWKV-Duplex · V3 语音服务

本分支从 MI250 的 V3 部署整理出一个可独立运行的开发基线。麦克风每 80 ms 发送 1,280 个 16 kHz 采样点。SenseVoice 识别语音，Python 通过 Lightning HTTP 请求 RWKV-7 2.9B 中文对话模型，Qwen3-TTS 合成 24 kHz 音频，网页按每帧 1,920 个采样点播放。

这套服务支持说话时继续监听和音量触发打断。它采用级联模型，默认等待约 800 ms 静音后生成回复。每个 Web 进程同时服务一个麦克风会话。仓库不包含训练任务、权重或密钥。

## 1. 编译推理服务

使用 Linux、CMake、Ninja、C++ 编译器、Drogon、JsonCpp 及对应的 GPU SDK。依赖安装可参阅 [Lightning 构建说明](rwkv-lightning/README_zh.md) 和 [HIP 说明](rwkv-lightning/hip/README.zh-CN.md)。

```bash
git submodule update --init --recursive
./build.sh
```

脚本检测到 ROCm 时默认编译 MI250 的 gfx90a，否则使用本机 CUDA 架构。可用 `BACKEND=cuda CUDA_ARCH=120 ./build.sh` 或 `BACKEND=hip HIP_ARCH=gfx90a ./build.sh` 指定目标。后续启动时也要使用相同的 BACKEND，可复制 [.env.example](.env.example) 到本地 .env。

`rwkv-lightning/` 固定在上游 40b29e9，VERSION 为 1.8.17。服务器部署目录中的 474 个引擎源码文件逐一通过 SHA256 比对。保持该提交即可复现部署版本。

## 2. 准备 Python 环境

推荐 Python 3.12，使用与 GPU 匹配的 torch 和 torchaudio。下面两组安装命令按机器选一组。建议在系统中安装 SoX。

```bash
uv venv --python 3.12 .venv

# NVIDIA CUDA 12.8 wheel
uv pip install --python .venv/bin/python torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128

# AMD MI250，服务器使用 ROCm 6.4 wheel
uv pip install --python .venv/bin/python torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/rocm6.4
```

选好 PyTorch 后再安装其余依赖。

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

启动脚本优先使用 PYTHON_BIN，其次使用仓库里的 .venv、.venv-rocm 或系统 python3。已有可用环境时可设置 `PYTHON_BIN=/path/to/venv/bin/python`。

## 3. 准备模型

从仓库根目录运行，默认使用 rsync，也可指定 scp。请先配置 SSH 公钥。脚本只取 [校验清单](weights.sha256) 中的 17 个文件，合计约 10.16 GiB，rsync 模式支持断点续传，传输后自动检查 SHA256。

```bash
DRY_RUN=1 ./scripts/fetch_weights.sh
TRANSFER=scp ./scripts/fetch_weights.sh
```

默认源为 `rwkv@100.64.0.34` 的 `/tmp/rwkv-speechchat-mi250`。可通过两个位置参数替换主机和目录。手工复制时按下表放置，本地按用途存放在 model_weights 目录中。

| 服务器相对路径 | 本地路径 |
| --- | --- |
| `models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth` | `model_weights/llm/` |
| `models/Qwen3-TTS-12Hz-1.7B-Base/`，包含 speech_tokenizer | `model_weights/tts/Qwen3-TTS-12Hz-1.7B-Base/` |
| `app/models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors` | `model_weights/asr/sensevoice/` |
| `app/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tokens.txt` | `model_weights/asr/sensevoice/` |
| `app/models/datasets/cn_ref_candidates/march7th/` 下的 m7_08_370.wav、m7_09_442.wav、m7_13_606.wav | `model_weights/voices/march7th/` |

可运行 `sha256sum -c weights.sha256` 复查文件。合并后的 RWKV 权重已包含 NoRA 适配结果。RWKV 词表随子模块提供。

## 4. 启动和停止

在 Fish 中先执行 `source .venv/bin/activate.fish`，再直接执行下面的 Bash 脚本。用 `./start_llm.sh --check` 和 `./start_web_voice.sh --check` 可以检查启动条件，不会启动服务或加载模型。检查模式也可在 `--check` 后传入原有位置参数。

手动分两步启动时，先运行 `./start_llm.sh`，等待接口就绪后在同一个终端运行 `./start_web_voice.sh`。Lightning 在后台运行，网页进程保留在前台。网页日志同时写入 `logs/web-18765.log`。按 Ctrl+C 只结束前台网页，运行 `./stop_all.sh` 可停止两者。

```bash
# 本地单卡，按需自动启动 Lightning
./start_web_voice.sh

# 双卡 MI250，语言模型使用设备 0，语音使用设备 1
BACKEND=hip ./start_web_voice.sh 18430 18765 1
```

两种启动方式选其一。等待网页服务就绪，打开 http://127.0.0.1:18765 并允许麦克风。远程部署可用 `ssh -N -L 18765:127.0.0.1:18765 USER@HOST` 转发到本地浏览器。服务默认只监听回环地址。默认允许模型调用联网工具，纯本地运行可设置 `NO_SEARCH=1`。外部搜索凭据由环境变量提供，无需复制原服务器 .env。

远程电脑直接打开 `http://服务器IP:18765` 时，浏览器会限制麦克风。可使用上面的 SSH 转发，或按 `.env.example` 配置 `WEB_HOST`、`WEB_TLS_PORT`、`WEB_TLS_CERT` 和 `WEB_TLS_KEY` 后重启。证书需包含访问所用的 IP 或域名，并受客户端信任。启用 TLS 后，远程访问 `https://服务器IP:18766`，本机 HTTP 仍在 `127.0.0.1:18765`。两者共用一个语音会话名额。服务没有登录验证，仅在可信网络开放。

单独启动语言模型可运行 `./start_llm.sh`，日志位于 logs/llm-18430.log。默认并发批量为 1，前缀缓存 1 GiB。原服务器的配置为 `BATCH_SIZE=16 PREFIX_CACHE=vram:8G,ram:0G`。执行 `./stop_all.sh` 停止本目录记录的两个服务。自定义端口时传入相同的语言模型端口和网页端口。

### 网页对话

打开页面后点击「开始对话」。右侧会实时显示 SenseVoice 的临时转录，停顿后用整句识别结果原位修正。回复按分句显示。插话或点击「打断回复」可中止生成和播放，关闭麦克风仍可收听回复。对话记录只在当前页面保留，刷新前可导出文本。结束再开始会建立新的模型会话，清空按钮会同时清除页面记录和当前模型记忆。

网页使用 `/ws/audio?ui=1`，连接收到 `ready` 后开始发音频。每个回复音频帧前有一条 JSON，`asr` 非空时替换当前用户字幕，`asr_final` 表示定稿。`preview` 是增量回复，`text` 是替换预览的完整回复。`lat_ms` 是服务端单帧处理耗时。原始音频测试仍使用 `/ws/audio`。

### ASR 调试

点击右上角「调试」或打开 `/?debug=1`。勾选「仅转录」可暂时关闭生成与朗读。调试区显示当前识别猜测，聊天气泡采用相邻两次识别一致的前缀，停顿后以整句结果为准。长句接近编码器的上下文上限时会分段保留。滑块立即生效，刷新页面恢复默认。

| 参数 | 默认值 | 调整方法 |
| --- | --- | --- |
| 收音门限 | −44 dBFS | 安静时误触发就调高，轻声时漏字就调低。应高于静音底噪、低于说话音量。 |
| 停顿断句 | 800 ms | 说话没结束就抢答时加长，等得太久时缩短。 |
| 识别间隔 | 240 ms | 调低可加快临时转录，计算量也会增加。 |
| 打断门限 | −30 dBFS | 播放声音误触发打断时调高，正常插话无法打断时调低。 |

离线模式下，实时查询请求会得到无法联网的说明。调试面板会标出本轮处理方式。每次只能打开一个语音会话。

## 5. 验证

- **无权重测试**。安装 pytest 和 httpx 后运行 `.venv/bin/python -m pytest -q tests`，覆盖 HTTP 分派、重置、音频帧和重连。
- **真实语音回环**。先启动网页服务并保持浏览器麦克风断开，再运行 `.venv/bin/python scripts/smoke_voice.py`。默认通过 WebSocket 输入一段已有参考录音，也可传入 `--wav 文件路径`。收到文本和至少四帧非静音音频即通过。该测试不衡量识别准确率、音质或打断延迟。
- **可选评测**。运行 `./verify_all.sh` 会访问外部搜索服务并生成报告。独立的 ASR 回环评分另需 sherpa-onnx 和服务器 tokens.txt 同目录下的 model.int8.onnx，放入本地 `model_weights/asr/sensevoice/`。评测脚本会额外加载一份 TTS，建议先关闭网页进程，保留语言模型服务。

## 开发入口

| 模块 | 说明 |
| --- | --- |
| [网页界面](scripts/web/) | 实时转录、通话控制、AudioWorklet 采集与播放 |
| [WebSocket](scripts/live_pytorch_lightning_demo.py) | 浏览器麦克风和音频播放 |
| [语音引擎](py_duplex/lightning_duplex_engine.py) | 会话、打断、HTTP 流式生成及工具调度 |
| [SenseVoice](py_duplex/sensevoice_bridge.py) | 流式识别与情绪 |
| [语音合成](py_duplex/tts_expressive.py) | Qwen3 音色参考、合成和播放队列 |
| [工具协议](py_duplex/dsh_voice_protocol.py) | 对话提示和工具调用格式 |
| [推理后端](rwkv-lightning/) | 独立编译的 Lightning CUDA 或 HIP 服务 |
