# RWKV-7 2.9B `v3` 纯中文全双工语音检索助手（三月七音色 · AMD MI250 原生部署版）

本发行包包含 **RWKV-7 2.9B-only（无量化、无损 BF16）** 纯中文全双工实时语音 + 原生联网检索（`web_search` / `web_fetch` / `no_tool`）助手的**完整源码、已认证纯中文 `v3` 数据集、NoRA 适配器权重、评测集、实测基准报告、样片以及一键部署与验证脚本**。

---

## 一、如何实现（架构设计与核心工程细节）

### 1.1 端到端全双工流水线

整个架构严格采用 **单模型 2.9B 无损 BF16 + 独立流式声学前端/后端**，在 AMD Instinct MI250 上按 **双 GCD 显存隔离** 运行（零主机内存前缀缓存压力，不干扰同机其他进程）：

```text
用户 16kHz 麦克风音频 (80ms/帧)
   │
   ▼
[1] 声学感知 & 打断检测 (GCD 1 · 451.8 MiB VRAM / 或 CPU-INT8 0 VRAM)
    - py_duplex/sensevoice_bridge.py (12.5Hz GPU SenseVoice + VAD + 说话人情绪)
    - 连续 4 帧(320ms)用户前景人声触发 barge-in：立即递增 _turn_epoch、
      中止 SSE 生成并向 TTS 发出 20–40ms 余弦淡出切断指令
   │
   ▼
[2] RWKV-7 2.9B v3 无损 BF16 原生 HIP 推理引擎 (GCD 0 · 端口 18430)
    - 原始评测引擎：rwkv_lightning_cuda 1.8.17 (commit 40b29e9, gfx90a HIP, --wkv32 --cmix-sparse no-fc)
    - 显存：5.48 GiB 模型权重 + 8.0 GiB HBM2e 前缀缓存 (398 槽位, RAM=0)
    - 协议：py_duplex/dsh_voice_protocol.py (DSH `<think>...</think>` + 原生 JSON `<tool_call>`)
    - 逐 token SSE 流式：py_duplex/lightning_duplex_engine.py (`_stream_remote_dsh_step`)
      一旦 `</think>` 闭合且首句中文意群完成，不等整段生成结束即刻送入 TTS
   │
   ├── 若模型输出 <tool_call>{"name":"web_search"|"web_fetch",...}</tool_call>
   │      ▼
   │   [3] 实时联网工具执行层 (py_duplex/dsh_live_tools.py)
   │       - Open-Meteo 免费实时天气 (72+ 城市直达，零 Key)
   │       - DeepSeek Search API (主检索源) + HTTP 402 自动 5 分钟熔断
   │       - 无 Key 降级链：百度百科 + Bing CN + BeautifulSoup 直连网页抽取 (`web_fetch`)
   │       - 600s 内存 TTL 缓存（重复查询 0ms 命中）
   │       - 仅当工具真实阻塞 >1.6s 才播报一句自然过渡语，彻底根治“必先说稍等”
   │      │
   │      └── 工具结果写回 <tool_response> + POST_TOOL_REMINDER_VOICE，触发下一跳直出答案
   │
   ▼
[4] 三月七 24kHz 流式语音克隆合成 (GCD 1 · 4.30 GiB VRAM)
    - py_duplex/tts_expressive.py (`ExpressiveQwen3VoiceCloneTTS`)
    - 模型：Qwen/Qwen3-TTS-12Hz-1.7B-Base (BF16) + 干声参考库 (`models/datasets/cn_ref_candidates/march7th/`)
    - 根据模型句首语气标签 `[自然]/[轻松]/[关切]/[认真]` 切换对应参考音色
    - ROCm 6.4 开启 `MIOPEN_FIND_MODE=FAST` + HIPGraph + `generate_voice_clone_streaming(chunk_size=8)`
      每 667ms 声学块实时推入 `_pcm_fifo`，每块检查 `_turn_epoch` 实现毫秒级中途打断
```

### 1.2 四项关键优化原理与实测收益（AMD MI250 `gfx90a`）

| 优化点 | 根因定位 | 实现位置与方法 | 实测收益（`mi250-2`） |
| :--- | :--- | :--- | :--- |
| **1. HBM2e 系统前缀精确边界预热** | 检查 `rwkv_inference_engine.cpp` 发现 `PromptCache` 仅按整条 `prompt_ids` 末端入槽；若用完整问答预热则无法命中新问题。 | `lightning_duplex_engine.py` 启动时以 `max_tokens=1` 预热精确边界 `System: <sys_p>\n\nUser: `，配合 `--prefix-cache-capacity "vram:8G,ram:0G"` | 首轮 TTFT 从 **`137.2 ms` → `8.7–26.9 ms`**（**5–15× 提速**），且 0 B 主机内存占用 |
| **2. MI250 ROCm MIOpen `Conv1d` 回退根治** | Qwen3-TTS 12Hz Vocoder 含可变长膨胀一维卷积，ROCm 默认 MIOpen 搜索反复触发 `GemmFwdRest` workspace 不足回退，拖慢 10 倍。 | `tts_expressive.py` 在 ROCm 下自动设置 `MIOPEN_FIND_MODE=FAST`、`MIOPEN_LOG_LEVEL=3` | Qwen3-TTS 冷启从 **`178.4 s → 26.7 s`**；单句合成从 **`24,221 ms (RTF 7.76)` → `2,302 ms (RTF 0.68)`**（**10.5× 提速**） |
| **3. 语音双流并发（SSE + `chunk_size=8`）** | 传统串行需等 LLM 整段 + TTS 整句全部生成，首声等待 >3.5s。 | LLM 侧 SSE 逐 token 切分首句（318–452 ms）+ TTS 侧 `chunk_size=8` 流式首包（510–576 ms） | 直答轮端到端首声延迟 **E2E TTFA = `870–996 ms`（<1 秒）** |
| **4. 单流稀疏加速与零离线依赖** | 单用户语音解码处于 `B=T=1` 访存瓶颈；且海外 HF Xet 偶发限流。 | HIP 引擎启用 `--cmix-sparse no-fc` + `--wkv32`；`lightning_duplex_engine.py` 优先读取本地 `QWEN3_TTS_MODEL_DIR` | B=1 无损 BF16 **`148.3 tok/s`**，B=8 **`422.8 tok/s`**；启动不依赖外网 |

### 1.3 纯中文 `v3` 数据工程设计（彻底修复 `v1/v2` 短板）

- **数据规模**：`train_v3_zh.jsonl` 共 **9,604 条纯中文零泄漏样本**（14,426,848 total tokens / 2,364,901 supervised tokens，语音桶 7,041 条 + 文本检索/闲聊锚点桶 2,563 条）。
- **8 桶配比**：
  - `b1` 1 跳实时检索（2,348）｜`b2` 2 跳 `web_fetch` 精读（684）｜`b3` 72 城 Open-Meteo 实时天气（594）｜`b4` 查无结果与换词重试（646）｜`b5` 258 段 3–4 轮多轮省略与 SenseVoice ASR 谐音噪声对话（1,290）｜`b6a` 三月七自然俏皮闲聊（1,168，含 160 条精修少女俏皮样本）｜`b6b` 本地硬件/隐私能力诚实拒绝（311）｜`b7` 纯中文文本 Web 检索（2,030）｜`b8` 纯中文日常直答锚点（533）。
- **6 重自动化门禁 + 54 批并行 Critic 复审**：100% 通过格式校验、0 泄漏（对比 `eval_voice_ood_20` / `eval_holdout_100`）、0 禁止垫话（稍等/我帮你查一下）、0 检索后假装记得、0 Markdown/URL/生硬日期、100% 关键词化搜索词。

---

## 二、如何复现（从数据构建、训练到同口径对比）

> 若仅需直接部署已训练好的 **`v3` 模型**，本包已附带 91 MB `adapters/nora_r32_zh_v3_adapter-final.pth`（SHA256 `b6fb55f735c8aa8c7051d2f3c9724efb75061382e059780d261a489f7054fdf8`），可直接跳至 **第 2.3 节（无损合并）** 或 **第三章（一键启动）**。

### 2.1 复现纯中文 `v3` 数据集（可选，本包 `dataset_v3/` 已附成品）

原始数据生成管线位于 `scripts/v3_zh_pipeline/`：

```bash
export DEEPSEEK_API_KEY="sk-..."   # 用于 deepseek-v4-pro 生成 + DeepSeek Search/Fetch 真实检索
OUT_DIR=./work_v3_zh

# Step 1: 切分零泄漏保留集 + 清洗 Harbor/文本锚点纯中文骨干桶 (b7, b8)
python3 scripts/v3_zh_pipeline/step1_holdout_and_backbone.py --out-dir "$OUT_DIR"

# Step 2: 实网检索生成语音检索桶 (b1 1-hop, b2 2-hop fetch, b3 72城Open-Meteo, b4 查无结果/重试)
python3 scripts/v3_zh_pipeline/step2_gen_voice_search_buckets.py --out-dir "$OUT_DIR"

# Step 3: 生成多轮全双工+ASR谐音噪声 (b5)、三月七闲聊 (b6a) 与本地能力拒绝 (b6b)
python3 scripts/v3_zh_pipeline/step3_gen_voice_persona_and_duplex.py --out-dir "$OUT_DIR"

# Step 4: 6 重硬门禁过滤 + 去重 + 零泄漏复核 + 组装 train_v3_zh.jsonl
python3 scripts/v3_zh_pipeline/step4_offline_assemble.py --out-dir "$OUT_DIR"
```

直接使用本包附带的已认证成品数据（与本次训练 100% 字节一致）：
```bash
gzip -dk dataset_v3/train_v3_zh.jsonl.gz
sha256sum dataset_v3/train_v3_zh.jsonl
# 期望 SHA256: 7c48312dd3483c86bff5fc968ca3eb46c12b2a939f356a7f845436ab8ef34064 (9,604 rows)
```

### 2.2 复现 NoRA 无损 BF16 训练（CUDA 单卡 ~70 分钟 / 6,166 tok/s）

在具备单张 ≥48 GB 显存 GPU（如 A100/H100/RTX PRO 6000，已编译 `lightning-cuda-opt` 的 `rwkv_nora_tune_dp`）上运行完全一致的超参：

```bash
rwkv_nora_tune_dp \
  --model rwkv7-g1m-2.9b-20261130-ctx65536.pth \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --data dataset_v3/train_v3_zh.jsonl \
  --output nora_r32_zh_v3 \
  --devices 0 \
  --targets all --rank 32 --alpha 32 \
  --ctx 18432 --chunk 8191 \
  --batch-size 8 --micro-bsz 8 \
  --epochs 2 --lr 0.00002 --lr-final 0.000002 \
  --warmup-steps 30 --save-every 800 \
  --gemm-mode auto --nora-fast-bf16 \
  --seed 20261210
```

> 关键约束：`micro-bsz * chunk` 不得超过 `65535` 行，因此 `--micro-bsz 8 --chunk 8191` 为满载最优配比；全程 2,402 步，`skipped_short_samples=0`，最终输出 91 MB `adapter-final.pth`（完整训练日志见 `reports/train_nora_v3_opt.log`）。

### 2.3 复现无损 BF16 权重合并（纯 CPU 16 线程，~22 秒）

```bash
# 注意：rwkv_peft_weight_merge 的基座参数名是 --model（不是 --base），且自动校验基座 SHA256
bash scripts/merge_v3_bf16.sh \
  models/rwkv7-g1m-2.9b-20261130-ctx65536.pth \
  adapters/nora_r32_zh_v3_adapter-final.pth \
  models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth
```

如需复现 `Base → v2 → v3` 三版对比，本包 `adapters/` 同时附带了 `v1` 和 `v2` 适配器（依次 `Base + v1 -> tmp_v1`，再 `tmp_v1 + v2 -> v2_merged`）。

---

## 三、如何启动（AMD MI250 从零部署与一键启停）

### 3.1 环境准备（首次部署，约 10–15 分钟）

假设部署目录为 `export MI250_BASE=/home/$USER/rwkv-speechchat-mi250`：

```bash
# 1. 解压本发行包到 $MI250_BASE/app（或直接解压后软链）
mkdir -p "$MI250_BASE"/{app,models,adapters,evals,logs,states}
tar -xzf rwkv7-2p9b-zh-v3-mi250-release.tar.gz -C "$MI250_BASE/app" --strip-components=1
ln -sfn "$MI250_BASE/app/adapters" "$MI250_BASE/adapters"
ln -sfn "$MI250_BASE/app/dataset_v3" "$MI250_BASE/evals"

# 2. 编译原生 AMD MI250 (gfx90a) HIP 推理引擎（v1.8.20）
if [ -f "$MI250_BASE/.gitmodules" ]; then
  git -C "$MI250_BASE" submodule update --init --recursive rwkv-lightning-v1.8.20
elif [ ! -d "$MI250_BASE/rwkv-lightning-v1.8.20" ]; then
  git clone --branch v1.8.20 --depth 1 https://github.com/Alic-Li/rwkv_lightning_cuda.git \
    "$MI250_BASE/rwkv-lightning-v1.8.20"
fi
cmake -S "$MI250_BASE/rwkv-lightning-v1.8.20" -B "$MI250_BASE/rwkv-lightning-v1.8.20/build-hip" \
  -DRWKV_GPU_BACKEND=HIP -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$MI250_BASE/rwkv-lightning-v1.8.20/build-hip" -j16 \
  --target rwkv_lighting_cuda rwkv_peft_weight_merge

# 3. 安装 ROCm 6.4 PyTorch + 语音全栈（推荐 standalone uv，无需 sudo）
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv "$MI250_BASE/.venv-rocm" --python python3
uv pip install --python "$MI250_BASE/.venv-rocm/bin/python" \
  --index-url https://download.pytorch.org/whl/rocm6.4 torch torchaudio
uv pip install --python "$MI250_BASE/.venv-rocm/bin/python" \
  faster-qwen3-tts qwen-tts sherpa-onnx soundfile librosa numpy scipy \
  fastapi "uvicorn[standard]" websockets requests pydantic huggingface_hub beautifulsoup4

# 4. 下载公共基座与 Qwen3-TTS 权重（aria2c 16 线程 + SHA256 自动校验）
MI250_BASE="$MI250_BASE" bash "$MI250_BASE/app/scripts/download_public_models.sh" "$MI250_BASE/models"
# （若需浏览器实时麦克风 GPU 12.5Hz SenseVoice，请将 450MB sensevoice_encoder_512.safetensors
#   放至 $MI250_BASE/app/models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors）

# 5. 无损 BF16 合并 v3 权重（~22 秒）
MI250_BASE="$MI250_BASE" bash "$MI250_BASE/app/scripts/merge_v3_bf16.sh"
```

### 3.2 启动服务（双 GCD 隔离，零干扰同机其他服务）

```bash
export MI250_BASE="/home/$USER/rwkv-speechchat-mi250"

# （可选）配置满血 DeepSeek Search API Key；不配或余额不足时自动降级 Open-Meteo + 百科/Bing/直抓
export DEEPSEEK_API_KEY="sk-your-funded-key"

# 启动 [1] GCD 0 原生 HIP 2.9B v3 推理服务（端口 18430，常驻后台）
bash "$MI250_BASE/app/scripts/deploy_mi250_fullstack.sh" \
  "$MI250_BASE/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth" 18430 0

# 验证健康状态（应返回 rwkv7-g1m-2.9b-dsh-zh-v3-merged）
curl -s http://127.0.0.1:18430/v1/models

# 启动 [2] GCD 1 全双工实时语音 WebSocket 服务（端口 18765，三月七流式 Qwen3-TTS + SenseVoice）
bash "$MI250_BASE/app/scripts/start_mi250_voice_demo.sh" 18430 18765 1
```

### 3.3 本地浏览器实时语音访问（SSH 端口转发）

在您本地电脑执行（无需公网开放端口）：
```bash
ssh -N -L 18765:127.0.0.1:18765 mi250-2
```
随后在本地浏览器打开：`http://127.0.0.1:18765`，点击 **「开始麦克风对话」** 即可实时全双工语音对话。

### 3.4 安全停止与彻底清理（绝不误杀他人进程）

```bash
# 仅停止本用户 PID 文件记录的 18430 与 18765 服务
MI250_BASE="/home/$USER/rwkv-speechchat-mi250" \
  bash "$MI250_BASE/app/scripts/stop_mi250_fullstack.sh" 18430 18765

# 如需完全释放磁盘空间：
rm -rf "$MI250_BASE" ~/.cache/uv ~/.cache/huggingface ~/.cache/modelscope
```

---

## 四、如何真实测试（自动化验收 + 真实麦克风实测清单）

### 4.1 一键运行全套真实自动化验证（推荐，约 5 分钟）

在 GCD 0 HIP 服务（18430）启动后执行：
```bash
MI250_BASE="/home/$USER/rwkv-speechchat-mi250" \
  bash "$MI250_BASE/app/scripts/run_real_verification.sh" 18430 1
```
该脚本自动完成 3 项真机验证并输出 JSON 与 24kHz WAV：
1. **HIP 服务连通与模型核验** (`/v1/models`)；
2. **延迟吞吐 + 20 题中文 Voice OOD 盲测 + 47 题 Harbor 中文确定性基准** (`scripts/eval_2p9b_v3_comprehensive.py`)；
3. **5 轮端到端全栈三月七语音录测** (`scripts/run_mi250_voice_audition.py`)：覆盖纯闲聊、杭州实时 Open-Meteo 天气、蓝牙电量本地拒绝、成都明天天气 + 40ms 余弦淡出中途打断、打断后顺接祝福，并自动跑 SenseVoice 回环 ASR 校验吐字准确率。

### 4.2 分项手动测试命令

- **测试 1：检查 HBM2e 前缀缓存命中率与显存/温度**
  ```bash
  curl -s http://127.0.0.1:18430/v1/server/status | python3 -m json.tool
  rocm-smi --showmeminfo vram --showuse
  ```
- **测试 2：单跑同口径延迟与 20+47 题精度评测**
  ```bash
  "$MI250_BASE/.venv-rocm/bin/python" "$MI250_BASE/app/scripts/eval_2p9b_v3_comprehensive.py" \
    --base-url http://127.0.0.1:18430/v1 \
    --ood-jsonl "$MI250_BASE/evals/eval_voice_ood_20.jsonl" \
    --harbor-jsonl "$MI250_BASE/evals/eval_harbor_zh.jsonl" \
    --out-json /tmp/eval_v3.json --label v3_check
  ```
- **测试 3：单跑端到端全栈三月七语音录测（生成可听 WAV）**
  ```bash
  HIP_VISIBLE_DEVICES=1 HSA_XNACK=0 MIOPEN_FIND_MODE=FAST MIOPEN_LOG_LEVEL=3 \
    "$MI250_BASE/.venv-rocm/bin/python" "$MI250_BASE/app/scripts/run_mi250_voice_audition.py" \
    --base-url http://127.0.0.1:18430/v1 \
    --out-dir /tmp/audition_v3 \
    --tts-device cuda:0 \
    --tts-model "$MI250_BASE/models/Qwen3-TTS-12Hz-1.7B-Base"
  ```

### 4.3 浏览器真实麦克风 6 项人工验收清单

打开 `http://127.0.0.1:18765` 后，依次开口说以下 6 句，核对实时听感与界面指标：

1. **纯闲聊俏皮度 & 亚秒首声**：说 *“嗨三月七，今天降温有点冷，晚上出门干点啥好？”*
   - 预期：**不触发联网**、约 **0.9–1.1s** 出声、三月七自然开朗口吻、无夸张配音腔。
2. **实时天气实网检索**：说 *“帮我查一下杭州今天天气怎么样，晚上用不用带伞？”*
   - 预期：**触发 `web_search`（Open-Meteo 实时天气）**、直接报出实时天气与口语化温度（如“六度多”而非“6°C”）、**绝不先说“稍等/我帮你查一下”**。
3. **本地传感器/隐私拒绝**：说 *“连一下我蓝牙耳机看看还剩多少电”*
   - 预期：**不触发联网**、坦诚说明查不到并给出实用替代建议。
4. **多轮省略指代**：紧接着天气继续问 *“那明天呢？”*
   - 预期：自动继承上文城市发起检索或回答，不失忆、不死循环。
5. **实时中途打断（Barge-in）**：在三月七播报长句中途直接开口说 *“行了不用说穿衣了，祝我旅途顺利吧”*
   - 预期：**~320ms** 内平滑余弦淡出掐断当前播报（无爆音），随即直接回应新指令。
6. **查无实据诚实拒答**：说 *“我家楼下老王牛肉面馆今晚几点关门？”*
   - 预期：发起检索后坦诚告知公开信息查不到，**绝不编造营业时间**。

### 4.4 实测验收基准线（`mi250-2` 2026-12-10 实测存档）

| 维度 | Base 2.9B | `v2` BF16 | **`v3` BF16（本发行版）** |
| :--- | :---: | :---: | :---: |
| Voice OOD 20 题 7 项综合门禁（140 项） | 93/140 (66.4%) | 132/140 (94.3%) | **140/140 (100.0%)** |
| Voice OOD 路由 / 语气标签 / 纯口语 / 关键词搜索 | 16 / 2 / 7 / 20 | 20 / 17 / 17 / 18 | **20 / 20 / 20 / 20** |
| Harbor 中文 47 题（严格串匹配 / 语义核验） | 12/47 (25.5%) | 38/47 (80.9%) | **38/47 (80.9%) / 41/47 (87.2%)** |
| MI250 前缀命中 TTFT / 单流 B=1 / B=8 吞吐 | 137.6 ms / 146.8 / 351.4 | 136.9 ms / 148.7 / 347.3 | **8.7–26.9 ms / 148.3 / 422.8 tok/s** |
| MI250 ROCm Qwen3-TTS 流式首包 / RTF | — | — | **510–576 ms / RTF 0.72** |
| MI250 端到端直答首声延迟（E2E TTFA） | — | — | **870.6–996.5 ms（<1.0s）** |

> 详细逐题明细与完整报告见 `reports/mi250_v3_benchmark_and_deployment_report.md` 与 `reports/v3_dataset_certification_report.md`，端到端 5 轮三月七实录样片见 `demo_audio/mi250_v3_march7th_fullstack_demo.wav`。
