# RWKV-Duplex v4 技术方案：基于 MI250 全链路 C++/HIP 的单权重双状态音频直输架构

- **基线版本**：`main` 分支 `71e3676`（`RWKV-7 2.9B DSH-ZH v3` 生产全双工语音栈）
- **目标平台**：训练与核心推理均优先面向 **AMD Instinct MI250（`gfx90a` / ROCm / HIP BF16）**，同时保持 **NVIDIA CUDA（W8A16 / BF16）** 同源编译
- **文档状态**：**v4.2（已完成 Stage A 全链路零 PyTorch C++/HIP 实现、MI250 训练与 G0/G1/G2/G3 端到端实测验收，详见 [v4_mi250_ctrl_report.md](../reports/v4_mi250_ctrl_report.md)）**

---

## 1. 背景与核心目标

当前 `main` 分支上的 `v3` 已在纯中文全双工语音 + 原生联网检索场景达到较高可用度（`eval_voice_ood_20` 140/140 门禁通过、`<think>` 思考 + `<tool_call>` 联网、情绪感知、三月七音色克隆、播放确认回滚）。但在与外部全双工方案（如 `RWKV-Full-Duplex`）及真实交互痛点对照后，暴露出三大核心瓶颈：

1. **音频未真正直输 RWKV**：生产路径依赖 SenseVoice 整句转写文本，丢失韵律、停顿、犹豫、笑声与重音信息；话轮结束固定等待 640 ms 静音，抢话与附和误打断难以从根源解决。
2. **未发挥 RWKV 原生 O(1) 状态优势**：远端 HTTP 路径靠重拼 `_remote_history` 文本 + PrefixCache 实现回滚，而非设备内 O(1) Recurrent State 快照切换。
3. **运行与训练重度依赖 PyTorch**：在 AMD MI250 上 PyTorch ROCm 存在 MIOpen 回退、Triton 缓存脆弱、Python/PyTorch 主机内存开销大（受限于 62 GB RAM）等问题。

### 本方案的四个硬目标

1. **音频 Embedding 直输 RWKV**：引入**单权重双状态（Dual-State）**架构，第一步让控制态 `S_ctrl` 直接接收连续音频 Embedding 管理对话时机，并保留平滑升级到内容态 `S_content` 直输音频（Pure 零 ASR）的同一套底层接口。
2. **极少数据落地、零损保住 v3 能力**：Stage A 控制态仅需 **10–30 小时**精选+硬负样本数据，单卡 MI250 GCD 1 小时内收敛；内容态 `S_content` 保持原版 `v3-merged` 权重 0 改动，思考/联网工具/三月七人设 **0% 退化**。
3. **推理与训练主干全面摆脱 PyTorch**：基于仓库子模块 `rwkv-lightning-v1.8.20` 的原生 C++/HIP 推理引擎（`ModelBackend`）与原生 BF16 训练引擎（`rwkv_bf16_training`），实现 MI250 端到端 C++/HIP 训练与推理（仅 TTS 保留可插拔接口以平滑过渡）。
4. **严格可验证**：每阶段均设数值一致性测试、音频消融门禁（防“耳聋”与盲猜）以及同录音 A/B 验收。

---

## 2. `main` 分支现状审计（`71e3676`）

| 审计项 | 源码位置 | 现状与问题 |
| :--- | :--- | :--- |
| 生产路径音频输入 | `py_duplex/lightning_duplex_engine.py:175-212, 635-967` | 经 `decode_utterance_text()` 输出纯文本 ASR + `[用户当前语气：...]`，通过 HTTP `/v1/batch/completions` 发送，**无连续音频向量输入**。 |
| 残留 `soft_embeds` 路径 | `py_duplex/lightning_duplex_engine.py:33-35, 217-222, 1335-1361`<br>`py_duplex/sensevoice_bridge.py:86-88, 244-270` | ① 导入已被删除的 `third_party/rwkv_lightning`，在 `main` 上不可运行；② 默认 `--native-dsh-tools` 下直接跳过；③ 本质是 CTC Top-4 词表概率对 `emb_table` 加权平均（且 `lut[sid]=ids[0]` 截断多 token 子词），不是真连续音频 Embedding。 |
| `blocks.0.ln0` 折叠冲突 | `py_duplex/lightning_duplex_engine.py:226` | 本地路径直接读预折叠 `emb.weight`，未遵守连续音频注入所需的 **Unfolded `blocks.0.ln0`** 不变量。 |
| SenseVoice 特征与路径 Bug | `py_duplex/sensevoice_encoder.py:155, 343`<br>`py_duplex/sensevoice_bridge.py:42, 48` | ① `sensevoice_encoder.py:343` 使用 `parents[2]` 越出仓库根目录；② `normalize_features` 两处分别为 `True` / `False`，训练推理易漂移；③ `sensevoice_bridge.py:42` 硬编码依赖 `sherpa-onnx-sense-voice-.../tokens.txt`，不在生产权重清单内。 |
| 工具层隐式依赖 ASR | `py_duplex/dsh_live_tools.py:298-300, 324` | `ori_question=heard_text` 被用于城市提取、日期缓存键与搜索上下文；脱离 ASR 后需改由模型自身 `<tool_call>` queries / `<think>` 驱动。 |
| 播放确认回滚耦合 | `py_duplex/lightning_duplex_engine.py:1438-1439` | `completed_segments()` 仅在 `_is_remote_backend()` 下消费；本地/C++ 引擎需统一接通播放确认与 State 快照回滚。 |
| 子模块与硬编码路径 | `scripts/deploy_mi250_fullstack.sh:8-13`<br>`py_duplex/lightning_duplex_engine.py:272` | `rwkv-lightning-v1.8.20` 尚未接入构建与运行脚本，部分路径硬编码指向 `/home/chase/rwkv-speechchat-mi250`。 |

---

## 3. 路线对比与核心架构决策

### 3.1 与现状及外部方案对比

| 对比项 | 现有 `main` (v3) | 外部参考 (`RWKV-Full-Duplex`) | **本方案 v4 (MI250 C++/HIP Dual-State)** |
| :--- | :--- | :--- | :--- |
| 主模型 | G1m 2.9B DSH-ZH v3 | G1n 2.9B L2 微调 | **复用 G1m 2.9B DSH-ZH v3（内容态 0 改动）** |
| 状态管理 | 单文本历史重放 + PrefixCache | **同权重双 State（时机态 + 内容态）** | **同权重三 State（`S_ctrl` + `S_content` + `S_confirmed`）** |
| 音频处理与决策 | 80ms 帧 + 固定 640ms 静音 | 20ms VAD + 360ms 模型决策 | **20ms Silero-VAD (CPU) + 360ms SenseVoice 音频直输 `S_ctrl` + 仲裁器** |
| 音频直输 RWKV | 否（生产路径纯文本） | 控制态直收音频 Embedding | **Stage A：控制态直输（Hybrid）；Stage B：内容态直输（Pure 零 ASR）** |
| 停顿/附和/打断 | 音量 320ms + 关键词 | 模型预测 + ASR + 仲裁器 | **`S_ctrl` 5 类预测（停顿免疫/附和忽略/抢话让话）+ 20ms VAD/硬停仲裁** |
| 记忆回滚 | 播放确认后提交文本历史 | RWKV State 快照恢复 | **播放确认推进 `S_confirmed` + 打断 `<0.1ms` `copy_state_slice` 回滚** |
| 语音情绪 | 支持（SenseVoice 前缀） | 未见同等机制 | **保留并升级：SenseVoice `x[1:3]` 情绪/事件向量直输 `S_ctrl`** |
| 思考与联网工具 | 支持（DSH 原生工具） | 当前主流程无 | **100% 无损保留 v3 DSH `<think>` + 原生联网检索/天气** |
| TTS | PyTorch Qwen3-TTS 1.7B 克隆 | Kokoro / Edge-TTS | **`ITtsBackend` 可插拔：C++ ZipVoice-ONNX（零 PyTorch） / Qwen3-TTS 过渡桥接** |
| 通信 | WebSocket PCM | WebRTC | **C++ WebRTC（`libdatachannel`，原生硬件 AEC3）+ WS/WAV 测试兼容** |
| 推理与训练栈 | Lightning HTTP + PyTorch | C++ CUDA W8A16 + ONNX | **推理与训练主干 100% C++/HIP（基于 `rwkv-lightning-v1.8.20`），兼容 CUDA** |

### 3.2 为什么选择“双状态渐进”而非“一步冲单状态 12.5Hz”？

1. **数据成本差 10–30 倍**：单状态 12.5Hz 全双工需要同一份状态同时学会流式 ASR、语义问答、70%+ 静默帧抗耳聋、话轮切换、工具调用与人设，历史实验表明需数百至上千小时高质量双声道数据，且极易破坏 `v3` 的工具 JSON 与思考能力。双状态解耦后，`S_ctrl` 仅在 360ms 粒度做 5 类话轮决策，借助 SenseVoice 40 万小时预训练声学表征，**10–30 小时数据即可收敛**。
2. **风险可控、每步可证伪**：遵循历史架构审查原则（“每次只改一个变量”），Stage A 先将“话轮决策 + C++ 去 PyTorch + State 快照回滚”做到明确超越 v3，Stage B 再在同一 C++/HIP 底座上切入 Pure 零 ASR 模式，零返工。
3. **适配 MI250 硬件特性**：`rwkv-lightning-v1.8.20` 的原生 HIP 引擎已在 MI250 验证单流 **148.3 tok/s**、8 路并发 **422.8 tok/s** 且 0 B 主机内存缓存压力，远优于 PyTorch ROCm。

---

## 4. 核心系统架构设计（纯 C++/HIP 零 PyTorch）

### 4.1 端到端数据流

```text
浏览器 / 客户端 (WebRTC 20ms 音频帧 + 浏览器原生硬件 AEC3 回声消除)
   │  (同时保留 WebSocket / 离线 WAV 入口用于自动化回归测试)
   ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                     纯 C++/HIP 全双工主引擎（0 PyTorch）                       │
│                                                                              │
│  [1] 32ms(512点) 神经 VAD：Silero-VAD (CPU ONNX Runtime, 20ms包经FIFO聚合, <0.2ms)│
│       └── 毫秒级物理语音起止、能量底噪门限、硬打断保护通道                      │
│                                                                              │
│  [2] 声学编码前端：C++/HIP SenseVoice-Small (hipBLAS BF16, ~450 MiB HBM2e)    │
│       ├── 复用 models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors│
│       ├── 每 360ms (6×60ms LFR, 绝对帧号全取) 池化输出 512 维 + x[1:3] 情绪/事件│
│       └── Stage A (Hybrid)：话轮完成时 1 次 6ms 整句复算产出高精度转写          │
│                                                                              │
│  [3] 单份 2.9B 权重 + 多状态调度 (`rwkv-lightning-v1.8.20` `rwkv::backend`)    │
│       ├── 共享权重：rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth (5.48 GiB HBM2e)      │
│       ├── State 1: S_ctrl (~20.3 MiB，可选绑控制态专属 MiSS/NoRA 适配器)       │
│       │     └── [AudioAdapter(LN512(a)) + EmoEvtProj(LN512(x[1:3])) + AgentEmb]│
│       │         -> BF16→FP16 -> forward_embeds(apply_ln0=true) -> TurnHead(5) │
│       │         -> 混合仲裁器 (VAD事件驱动起声触发 + S_ctrl概率 + 硬停词)      │
│       ├── State 2: S_confirmed / S_pre_turn (~20.3 MiB × 2，纯净 v3)           │
│       │     └── 仅按连续 ACK 前缀推进；本轮收尾/打断从 S_pre_turn 重放保分词精确│
│       └── State 3: S_content (~20.3 MiB，adapter=nullptr，纯净 v3)             │
│             └── 从 S_turn 克隆，执行 <think> / <tool_call> / 流式吐字          │
│                 打断瞬间丢弃 S_content 并重置请求级状态 + 回滚 S_confirmed     │
│                                                                              │
│  [4] C++ 异步 DSH 工具层 (libcurl + nlohmann/json + 600s TTL + 402 熔断)       │
│       └── Open-Meteo 实时天气 + DeepSeek Search + 无Key降级 + 1.6s 慢垫话      │
│                                                                              │
│  [5] 可插拔 TTS 接口 `ITtsBackend` (PlaybackFIFO + 20ms 余弦淡出 + 播放确认)   │
│       ├── ZipVoiceOnnxTtsBackend (sherpa-onnx C++ CPU，克隆三月七，0 PyTorch)  │
│       └── RemoteQwen3TtsBackend  (过渡期可选本地 socket 桥接 Qwen3-TTS)        │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 4.2 单权重三状态与显存/延迟预算（MI250 单 GCD 64 GiB）

| 组件 | HBM2e 显存占用 | 主机 RAM | 典型耗时（MI250 `gfx90a`） |
| :--- | :---: | :---: | :--- |
| `RWKV-7 2.9B v3` 权重（`rwkv::backend` BF16） | 5.48 GiB | ~0.3 GiB | `B=1` 解码 `~6.7 ms/tok` |
| 4–5 份独立 Recurrent State（`S_ctrl`/`S_content`/`S_confirmed`/`S_pre_turn`/`S_sys`） | **~81–102 MiB** | 0 | `copy_state_slice` `< 0.1 ms` |
| `AudioAdapter` + `EmoEvtProj` + `AgentStateEmb` + `TurnHead`（~8.94M）+ 可选 `ctrl_miss`（`r=8`） | **< 45 MiB** | 0 | `< 0.1 ms` |
| C++/HIP SenseVoice-Small（BF16） | ~450 MiB | ~0.1 GiB | 每 360ms 步 `< 4 ms` |
| `S_ctrl` 360ms 步进（2.78 步/秒） | 复用 2.9B | 0 | `~5–6 ms / 360ms`（**GPU 占比 < 1.7%**） |
| Silero-VAD ONNX (20ms) + `libdatachannel` + `libcurl` | 0 | ~0.2 GiB | `< 0.2 ms / 20ms` |
| **合计（单用户核心引擎）** | **~6.1 GiB** | **< 1.0 GiB** | **远低于 64 GiB HBM2e 与 62 GiB RAM** |

#### 三状态精确回滚协议（“查成都 → 附和不停 → 改口重庆 → 追问后天”）

1. **初始化**：`S_confirmed` 预填充 `System: <DSH_VOICE_SYSTEM_PROMPT>\n\n` 并缓存（记为 `S_sys`）。
2. **用户发言**：`S_ctrl` 每 360ms 吸收音频 Embedding；期间用户句中停顿若判为 `KEEP_LISTENING`，不触发生成。
3. **话轮触发（`TURN_COMPLETE`）**：
   - 将本轮用户内容推进至 `S_turn`（由 `S_confirmed` 克隆，Stage A 推入 `User: <text>[情绪]\n\n`，Stage B 推入 `User: <|audio_bos|>[e_1..e_K]<|audio_eos|>\n\n`）；
   - `S_content` 从 `S_turn` 克隆，预填充 `Assistant: <think`，开始流式生成；
   - **`<think>` 推理内容与所有 `<tool_call>` / `<tool_response>` 原始网页载荷仅停留在 `S_content` 临时态，绝不写入 `S_confirmed`**。
4. **播放期间的附和 vs 打断（精确分词边界与连续 ACK 约束）**：
   - 客户端每播完一个短句 `seg_idx` 发回 `played(session, epoch, turn_id, seg_idx)` → 服务端严格只推进**从 0 开始的连续已确认前缀**（防乱序 ACK 空洞）；
   - 为避免最长匹配分词器在句末 `。` + `\n\n` 处跨段合并，每轮保留不可变快照 `S_pre_turn`，本轮收尾或打断时将本轮规范化用户输入 + 连续已播正文 + 唯一闭合分隔符统一编码并从 `S_pre_turn` 重放（仅 ~40–80 token，MI250 `< 5ms`），同时跨轮保持 O(1) 不重放历史；
   - 若用户发出“嗯/好”且 `S_ctrl` 判为 `BACKCHANNEL` → 不中断播放、不改状态；
   - 若用户说“不，改成重庆”且仲裁器触发 `BARGE_IN` → 递增 `turn_epoch`，TTS 执行 20ms 余弦淡出清队，丢弃 `S_content` 并显式清理采样器、`text_stop_tail` 等请求级状态，原子更新 `S_confirmed` 后承接新轮次。
5. **下一轮追问（“那后天呢？”）**：`S_confirmed` 中只包含用户真正听到的重庆对话，成都未播草稿与迟到工具结果因 `turn_epoch` 校验被丢弃，完全零污染。

### 4.3 声学前端、特征对齐与零扩容槽位规范

1. **为何在 MI250 上采用 C++/HIP SenseVoice 而非 ONNXRuntime MIGraphX？**
   - MI250 ROCm 上 ONNXRuntime MIGraphX EP 存在版本绑定严苛与算子回退风险；
   - `archive/full-stack-20261214` 中的 `cpp/src/sensevoice_encoder.cu` 已完整实现 70 层 SAN-M Conformer（`hipBLAS`/`cuBLAS` GEMM + LayerNorm + FSMN Depthwise Conv1d + Attention），直接读取 `models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors`，移植到 HIP 后可与 `rwkv-lightning` 共用同一 `rwkv_gpu_runtime.hpp` 兼容层，彻底摆脱 PyTorch 与 MIGraphX 依赖。
   - **回退兜底**：若需快速在 CPU 验证，也可提供 CPU ONNXRuntime `sensevoice_int8.onnx` 作为备选后端。
2. **时间对齐与单源原则**：
   - SenseVoice 内部帧率为 `LFR(m=7, n=6)` = **60 ms/帧（16.67 Hz）**；
   - **6 帧 = 360 ms**（或可配置 4 帧 = 240 ms），与 LFR 帧天然整除，避免重采样插值误差；移植 `sensevoice_encoder.cu` 时按绝对成熟帧号取全全部成熟帧（修复历史 `min(2, newly_pushed)` 截断）；
   - 控制输入采用**双分支投影相加**（便于独立消融，且维度严格匹配）：
     - `a = AudioAdapter(LN512(pool(valid_acoustic_rows)))` (`512 → 2048 → 2560`, SiLU)
     - `e = EmoEvtProj(flatten(LN512(prefix[1:3])))` (`1024 → 2560`)
     - `z = a + e + AgentStateEmb[agent_state]`（相加后经 One-Shot RMS 校准对齐 `emb_raw` 尺度，约 `0.007–0.008`）
   - **Stage A 内容转写保真**：360ms 滑窗特征只供 `S_ctrl`；`TURN_COMPLETE` 时对本轮缓存的全部 LFR 帧做 1 次整句 SenseVoice 前向（~6ms）产出高精度转写文本，保证与现网 v3 识别质量完全一致。
   - **铁律**：离线特征提取工具 `duplex_extract_ctrl` 与在线推理引擎调用**同一个 C++/HIP 特征函数**，保证比特级一致。
3. **`blocks.0.ln0` / `ln_out` 与 BF16↔FP16 精确对齐（已核查 `v1.8.20` 源码）**：
   - `rwkv_bf16_training::Model` 加载器会预折叠并删除 `blocks.0.ln0.{weight,bias}`，且 `model_forward_state_tuning_bf16(..., compute_logits=false)` 跳过 `ln_out` 返回原始末层残差流；
   - 因此训练器须通过 `llm_infer::PthArchive` 从同一 `.pth` 单独加载冻结的 `blocks.0.ln0.{weight,bias}`，前向显式执行 `LN0(z) → RWKV_blocks → ln_out(h) → TurnHead`，反向显式执行 `TurnHead_bwd → ln_out_bwd → model_backward_state_only(compute_input_gradient=true) → ln0_bwd → 三输入分支`；
   - 推理接口 `ModelBackend::forward_embeds(..., apply_ln0=true)` 收发 `half` (FP16) 且返回经 `ln_out` 的 `[B, C]`，推理端将 `z` 显式转为 FP16 传入、将输出转回 FP32/BF16 送入 `TurnHead`，保证训练与推理分布完全一致。
4. **控制槽位统一规划（零词表扩容，复用 `65530..65535`）**：

| Token ID | 符号 | 用途 | 是否训练 `head` 行 |
| :---: | :--- | :--- | :---: |
| `65530` | `<\|duplex_sil\|>` | 预留给未来全双工帧级控制 | 否 |
| `65531` | `<\|agent_bos\|>` | 预留 | 否 |
| `65532` | `<\|agent_eos\|>` | 预留 | 否 |
| `65533` | `<\|audio_bos\|>` | Stage B 音频嵌入起始标记 | **否（仅训 `emb` 行）** |
| `65534` | `<\|audio_eos\|>` | Stage B 音频嵌入结束标记 | **否（仅训 `emb` 行）** |
| `65535` | `<\|audio_pad\|>` | 音频对齐/静音占位 | 否 |

- `S_content` 采样时硬屏蔽 `logits[65530:] = -inf`，从根源消除历史审查发现的控制行污染纯文本分布的问题。

### 4.4 `S_ctrl` 5 类输出与混合仲裁器设计

`TurnHead (2560 → 5)` 输出五类概率，由确定性仲裁器（Arbiter）结合 `AgentState` 与 20ms Silero-VAD 输出最终控制信号：

| 类别 ID | 动作 | 合法 `AgentState` | 仲裁器执行规则 |
| :---: | :--- | :--- | :--- |
| `0` | `IDLE` | 全部 | 无有效人声，维持现状 |
| `1` | `KEEP_LISTENING` | `SILENT` | 用户话未说完（含句中停顿）；设安全上限（如持续静音 ≥ 2.0s 强制收尾，防死等） |
| `2` | `TURN_COMPLETE` | `SILENT` | `P(TURN_COMPLETE) > τ_end` 且 20ms VAD 确认尾部短静音（≥ 120–160ms）→ 立即触发 `S_content`（较原 640ms 提前 250–400ms） |
| `3` | `BACKCHANNEL` | `SPEAKING` / `TOOL_WAIT` | 短促附和（“嗯/好/对/笑声”）→ 继续播报，不打断、不进历史 |
| `4` | `BARGE_IN` | `SPEAKING` / `TOOL_WAIT` | 32ms Silero-VAD 检测到播报期前景人声起声后，**事件驱动**在起声后 180–240ms 立即唤醒 `S_ctrl` 判别（避免固定 360ms 相位盲等）；`P(BARGE_IN) > τ_barge` 或硬停通道命中 → 立刻 20ms 淡出停声并回滚 `S_confirmed` |

### 4.5 `ITtsBackend`、DSH 工具与通信层去 PyTorch 策略

- **`ITtsBackend` 统一抽象**：
  - `ZipVoiceOnnxTtsBackend`（**立刻 100% 零 PyTorch**）：C++ `sherpa-onnx` 运行 `ZipVoice-Distill-INT8 ONNX`，加载 `models/datasets/cn_ref_candidates/march7th/` 克隆三月七音色，纯 CPU 运行（RTF < 0.3，0 VRAM）。
  - `RemoteQwen3TtsBackend`（**高保真过渡开关**）：若主观测评发现 ZipVoice 情感表现力尚不及 `Qwen3-TTS-1.7B`，主干引擎仍保持 100% 纯 C++/HIP，仅经本机 socket 调起独立 Qwen3-TTS 服务；后续专项评估将 Qwen3-TTS Talker/Vocoder 迁移为 C++/ONNX 或替换。
- **DSH 工具层**：C++ `libcurl` + `nlohmann/json` 移植 `py_duplex/dsh_live_tools.py`（Open-Meteo、DeepSeek Search API、600s TTL 缓存、HTTP 402 5 分钟熔断、百度百科/Bing CN 降级），城市与日期缓存键直接从 `<tool_call>` 的 `queries`（及 `<think>` 摘要）提取，彻底解耦 ASR。
- **通信层**：采用轻量纯 C++ **WebRTC** 库 `libdatachannel`（提供浏览器原生 AEC3 与 20ms 低抖动音频轨），并保留 WebSocket PCM / 离线 WAV CLI 入口便于脚本化回归测试。

---

## 5. MI250 原生 C++/HIP 训练方案（少数据 + 零 PyTorch）

### 5.1 复用 `rwkv-lightning` 原生 `rwkv_bf16_training` 引擎

基于对 `rwkv-lightning` 源码（`include/rwkv/bf16_training/`）的审核，现有 C++/HIP BF16 训练引擎已原生具备音频直输训练的核心算子：

- **前向**：`model_forward_state_tuning_bf16(..., const bf16 *input, ..., bf16 *final_normalized, ..., bool compute_logits, ...)` 直接接收 GPU 端连续 `bf16 *input` 序列、维护跨 chunk 状态 `carried_states` 与 `doc_start` 边界重置，并在 `compute_logits=false` 时跳过 65,536 词表头，直接输出 `[B, T, 2560]` 隐状态。
- **反向**：`model_backward_state_only(..., bool compute_input_gradient=true)` 从第 31 层反向穿过全部 RWKV-7 Block（含 WKV、Token Shift、`v_first` 残差），直接返回输入嵌入梯度 `dL / d(input)`。
- **轻量适配器**：`rwkv_bf16_miss` 原生支持 MiSS 与 NoRA 的 HIP BF16 前向与反向梯度累加。
- **基础算子**：`ops.hpp` 原生提供 BF16 LayerNorm、Linear GEMM、Add、Cast。

因此只需新增 **~400–600 行纯 C++/HIP 代码**（`AudioAdapter` fwd/bwd、`blocks.0.ln0` fwd/bwd、`TurnHead` fwd/bwd + 加权 CE Loss、FP32 Master Weight AdamW + Cosine LR），即可构成零 PyTorch 的 MI250 原生训练二进制 `duplex_train_ctrl`：

```text
[离线特征分片: 360ms feat_512 + prefix[1:3] + agent_state + label_5 + weight]
   │
   ▼ (MI250 单 GCD 64 GiB, micro_bsz=4..16, grad_accum, T=128..256, 跨窗状态化 TBPTT)
z = AudioAdapter(LN512(a)) + EmoEvtProj(LN512(x[1:3])) + AgentStateEmb
   │
   ▼
blocks.0.ln0 (从 .pth 独立加载, 未折叠)
   │
   ▼
model_forward_state_tuning_bf16 (compute_logits=false, 可选 S_ctrl MiSS/NoRA)
   │
   ▼
ln_out (显式调用冻结 ln_out) ──► TurnHead (2560 -> 5) ──► 边界加权 CE Loss
   │
   ▼ (Backward)
TurnHead_bwd ──► ln_out_bwd ──► model_backward_state_only (compute_input_gradient=true)
   ──► ln0_bwd ──► 三输入分支 bwd ──► adam_update_state_f32
```

### 5.2 Stage A：10–30 小时少数据配方（`S_ctrl` 训练）

1. **可训练参数阶梯（由轻到重，防过拟合）**：
   - **默认档（~8.94M 参数）**：冻结 2.9B 全部权重，仅训 `AudioAdapter (512 → 2048 → 2560)` + `EmoEvtProj (1024 → 2560)` + `AgentStateEmb (3×2560)` + `TurnHead (2560 → 5)`。
   - **增强档（+~5.9M MiSS / +~11.8M NoRA，按验证集效果决定）**：叠加仅挂载在 `S_ctrl` 上的浅层/低秩 `MiSS` 或 `NoRA`（`r=8`）；推理时仅绑定 `S_ctrl`，`S_content` 不挂任何适配器。
2. **数据构造（总计 10–30 小时，~10万–30万个 360ms 步，二进制分片约 300–950 MB；注意 `SmoothConv` / `DuplexConv` 标注 `CC BY-NC 4.0`，仅限研究验证或按协议核算授权）**：
   - **10–15 小时真实双声道中文对话**：从 `SmoothConv` / `DuplexConv` 按说话人/会话先切分训练与留出盲测集，提取高信噪比 360ms 级 5 类标签（话轮结束、句中停顿、附和重叠、打断夺话），并在边界帧（`TURN_COMPLETE` / `BACKCHANNEL` / `BARGE_IN`）施加 `3×–5×` Loss 权重。
   - **5–10 小时定向硬负样本合成（严格在切分后仅对训练集扩增，零数据泄漏）**：
     - **犹豫停顿集**：在自然口语句主语/动词/连词处插入 300–900ms 静音，静音段标 `KEEP_LISTENING`，句尾标 `TURN_COMPLETE`；
     - **附和重叠集**：在助手播报音频上叠加短促真人“嗯/哦/好/对/是吗/笑声”，标 `BACKCHANNEL`；
     - **真打断/改口集**：在助手播报音频上叠加“停/等等/别说了/不对，换成重庆”等语音，起声后标 `BARGE_IN`；
     - **声学鲁棒增强**：叠加低电平回声残余（-25dB ~ -15dB）、环境噪声与 ±6dB 音量抖动。
3. **训练成本预估**：MI250 单张 GCD（64 GiB HBM2e），`micro_bsz=4..8, T=128..256` 配合梯度累积，显存 `< 25 GiB`、主机内存 `< 2 GiB`，跑 10 个 epoch 预计 **10–30 分钟**（以 Step 0 实测吞吐为准）。

### 5.3 Stage B（平滑演进）：Pure 无 ASR 模式（`S_content` 直输音频）

在 Stage A 实机验收通过后，如需进一步彻底取消 ASR 文本：

- **训练器零重构**：复用同一 `duplex_train_ctrl` 二进制，开启 `compute_logits=true`，将 `User:` 文本替换为 `<|audio_bos|> [ContentAudioProjector(SenseVoice 2×下采样至 8.33Hz)] <|audio_eos|>`，仅对 `Assistant:` 文本/工具 token 计算 CE Loss。
- **两阶段数据**：
  1. 冻结骨干对齐 `ContentAudioProjector`：~80–100h 中文/中英混说语音（AISHELL-1 / MagicData-RAMC 等）转写 + 情绪识别（门禁：CER ≤ 8%，音频消融 `ΔLoss ≥ 1.5 nats`）；
  2. 联合微调 `ContentAudioProjector` + NoRA（`r=32`）：`train_v3_zh.jsonl`（9,604 条经 ≥20 种多说话人 TTS + 混响噪声音频化，~15h）+ 30% 真人语音问答 + 10% 同文不同语气对比样本 + **20% 纯文本 `train_v3_zh.jsonl` 回放**。
- **推理切换**：同一 C++ `DualStateDuplexEngine` 通过配置开关 `content_input_mode = hybrid_text | pure_audio` 切换，无需改写状态机或通信层。

---

## 6. 验收标准与硬门禁（Promotion Gates）

所有权重与 C++ 模块合入默认路径前，必须通过以下量化门禁：

| 门禁类型 | 检查项 | 通过阈值 |
| :--- | :--- | :--- |
| **G0 · 数值一致性** | C++/HIP SenseVoice vs 现网 Python SenseVoice 特征 | 余弦相似度 `> 0.999` |
| **G0 · 梯度自检** | `duplex_train_ctrl`（`AudioAdapter` + `ln0` + `model_backward_state_only` + 可选 MiSS） | 有限差分数值梯度检验误差 `< 1e-2`（BF16 容差内） |
| **G0 · 状态回滚** | `S_confirmed -> S_draft(丢弃) -> B` vs 从头算 `A+B` | 末步 logits / WKV 最大绝对差 `== 0.0` |
| **G1 · 控制态消融（防盲猜）** | 相同历史下替换真实音频为静音 / 批内打乱音频 | 真实音频 5 类加权 Loss 显著低于静音与错配音频（`ΔLoss ≥ 0.4 nats`） |
| **G2 · 对话时机指标（同录音对比 v3）** | ① 句中 500–800ms 停顿抢话率；<br>② 播报中“嗯/好”附和误打断率；<br>③ “停/改口”真打断延迟；<br>④ 正常说完接话提前量 | ① 较 v3 下降 `≥ 60%`；<br>② 误打断率 `< 10%`；<br>③ 真打断停声 `≤ 360ms`（P95）；<br>④ 首声 TTFA 较 v3 降低 `≥ 200ms` |
| **G3 · v3 能力零回归** | `eval_voice_ood_20`（20 题）+ 黄金多轮用例（成都→附和→改重庆→追问后天 + 迟到工具不污染） | Stage A 路由/口语/零垫话 **100%（与 v3 持平）**，黄金多轮 100% 通过 |

---

## 7. 前置核验项（Step 0 Checklist）与风险对策

### 7.1 Step 0 必须先实测核实的 5 个底层假设

目前仓库中的 `rwkv-lightning-v1.8.20/` 目录尚未执行 `git submodule update --init`，开工前须在 MI250 环境先核验以下 5 项（预计半天）：

1. **`rwkv-lightning-v1.8.20`（`e218f9d`）推理接口核实**：确认 `ModelBackend::forward_embeds` 的精确入参 dtype（`half` vs `bf16`）、是否原生支持 `T > 1` 批量预填充，以及 `forward_embeds` 与 `GenerationState::adapter`（per-state MiSS/NoRA）同时启用是否已连通。
2. **`rwkv_bf16_training` 未折叠 `ln0` 与联合反传核实**：确认 `rwkv_bf16_training::Model` 加载 `.pth` 时是否保留未折叠的 `blocks.0.ln0.{weight,bias}`，并验证 `compute_input_gradient=true` 与 `rwkv_bf16_miss` 联合反向在 `gfx90a` 上的正确性。
3. **SenseVoice C++/HIP 移植精度与耗时**：验证 `sensevoice_encoder.cu` 经 HIP 编译在 MI250 上运行 70 层 SAN-M 的精度（相对 PyTorch 版 `cos > 0.999`）与单步耗时（目标 `< 4ms`）。
4. **ZipVoice-ONNX 三月七听感实测**：在 MI250 CPU 上用 `sherpa-onnx` 跑通三月七参考音频克隆，与 `Qwen3-TTS-1.7B` 做盲听对比，决定 M1 默认 TTS 是直接切零 PyTorch 的 ZipVoice，还是先挂 Qwen3-TTS 过渡。
5. **决策步长对比（240ms vs 360ms）**：在相同 10–30h 数据集上快跑一组 240ms（4×LFR）与 360ms（6×LFR）对照实验，以实测延迟与 F1 选定最终节拍。

### 7.2 主要风险与回退方案

- **风险 1：`S_ctrl` 仅靠冻结 2.9B + `AudioAdapter` 在复杂语义停顿上辨别力不足**
  - *对策*：无缝切换至增强档——启用 `S_ctrl` 专属浅层/低秩 MiSS/NoRA（利用 `ModelBackend` 原生按状态绑定能力，`S_content` 仍完全无损）。
- **风险 2：合成硬负样本与真实麦克风回声/口音存在域偏移**
  - *对策*：强制保证 ≥ 50% 真实双声道真人对话，并在 MI250 上录制 30 分钟真实 WebRTC 麦克风交互测试集作为独立盲测集。
- **风险 3：开发期间线上可用性受损**
  - *对策*：在新建开发分支（如 `v4-cpp-dual-state`）或独立 `cpp_v4/` 目录推进；现有 `main` 的 `py_duplex/`（v3 生产服务）保持原样作为回退与同口径 A/B 基线，直至 G0–G3 门禁全部通过。

---

## 8. 建议目录规划与实施里程碑

### 8.1 增量目录结构（保持 `main` 精简，不回倒旧归档包袱）

```text
RWKV-Duplex/
├── CMakeLists.txt                       # 统一构建（-DRWKV_GPU_BACKEND=HIP|CUDA）
├── rwkv-lightning-v1.8.20/              # 子模块：提供 rwkv::backend 与 rwkv_bf16_training
├── cpp_v4/
│   ├── audio/
│   │   ├── silero_vad_onnx.{hpp,cpp}    # 20ms CPU ONNX Silero-VAD
│   │   └── sensevoice_hip.{hpp,cu}      # C++/HIP BF16 SenseVoice (512d + x[1:3] + 可选CTC)
│   ├── thinker/
│   │   ├── audio_adapter_hip.{hpp,cu}   # AudioAdapter + TurnHead (训练/推理共用前向)
│   │   ├── dual_state_engine.{hpp,cpp}  # S_ctrl / S_content / S_confirmed + 仲裁器 + 状态回滚
│   │   └── dsh_tools.{hpp,cpp}          # C++ libcurl + nlohmann/json 异步联网工具与 TTL 缓存
│   ├── tts/
│   │   ├── tts_backend.hpp              # ITtsBackend + PlaybackFIFO + 20ms 余弦淡出
│   │   ├── zipvoice_onnx_tts.cpp        # 零 PyTorch sherpa-onnx TTS
│   │   └── remote_qwen3_tts.cpp         # 过渡期 Qwen3-TTS 桥接
│   ├── net/
│   │   └── webrtc_server.{hpp,cpp}      # libdatachannel WebRTC + WS/WAV 回归测试入口
│   └── train/
│       ├── duplex_extract_ctrl.cpp      # 离线特征提取（与在线 SenseVoice 同源）
│       └── duplex_train_ctrl.cpp        # MI250 原生 C++/HIP 训练器 + 自动消融门禁
├── docs/
│   └── V4_DUAL_STATE_AUDIO_EMBED_PROPOSAL.md
└── py_duplex/                           # 现网 v3 保留作基线对照，待 M2 全面达标后归档
```

### 8.2 分步里程碑

- **Step 0（核验）**：拉取 `rwkv-lightning-v1.8.20` 并在 MI250 上完成 7.1 节 5 项底层假设验证。
- **M1（C++/HIP 双状态骨架去 PyTorch）**：完成 `silero_vad_onnx` + `sensevoice_hip` + `dual_state_engine`（`S_confirmed` 状态快照回滚）+ `dsh_tools` + `ITtsBackend` + WebRTC/WAV 入口；先用 Hybrid 模式跑通并通过 G0 与 G3（0 退化）。
- **M2（少数据训出 `S_ctrl` 音频直输）**：构建 10–30h 数据集，用 `duplex_extract_ctrl` + `duplex_train_ctrl` 在 MI250 单 GCD 训练导出 `ctrl_adapter.pth`（+ 可选 `ctrl_miss.pth`），接入 `S_ctrl` + 仲裁器并通过 G1、G2 门禁。
- **M3（按需进阶）**：根据 M2 实测结果决定推进 ① TTS 最终去 PyTorch 定型（ZipVoice-ONNX 优化或 Qwen3-TTS C++/ONNX 化）；② 开启 Stage B Pure 零 ASR 模式。

---

## 9. MI250 端到端实测落地结论（2026-12-16）

本方案的 **Step 0、M1（核心引擎/状态回滚/C++ SenseVoice）与 M2（低数据纯 C++/HIP 训练 `S_ctrl`）** 已在 `mi250-1`（AMD Instinct MI250 `gfx90a`）全部实施并通过验收，完整实验数据、10 组消融对照、生产推理校准与复现命令见独立实验报告：[reports/v4_mi250_ctrl_report.md](../reports/v4_mi250_ctrl_report.md)。

### 关键交付物与实测结论

1. **零 PyTorch 全链路 C++/HIP 代码已合入仓库**：
   - 构建与子模块：[CMakeLists.txt](../CMakeLists.txt) + `rwkv-lightning-v1.8.20`（`e218f9d`）。
   - 纯 C++/HIP 音频前端（70 层 BF16 SAN-M Conformer + O(chunk) 增量流式 + CTC）：[sensevoice_hip.hpp](../cpp_v4/audio/sensevoice_hip.hpp)、[sensevoice_hip.hip](../cpp_v4/audio/sensevoice_hip.hip)。
   - 控制态直输分支与原生训练器（8.94M `CtrlBranchModule` + 可选 `S_ctrl` 专属 MiSS + 自动 G0/G1 门禁）：[ctrl_head_ops.hip](../cpp_v4/thinker/ctrl_head_ops.hip)、[duplex_extract_ctrl.cpp](../cpp_v4/train/duplex_extract_ctrl.cpp)、[duplex_train_ctrl.cpp](../cpp_v4/train/duplex_train_ctrl.cpp)。
   - 单权重五状态双工引擎与 CLI 验证工具：[dual_state_engine.cpp](../cpp_v4/thinker/dual_state_engine.cpp)、[duplex_v4_cli.cpp](../cpp_v4/thinker/duplex_v4_cli.cpp)。
2. **已回传至本地的优选权重（`models/`）**：
   - **冠军版（推荐部署，360ms + `EmoEvtProj` + `S_ctrl` 专属 MiSS rank-8）**：`models/v4_ctrl_360ms_miss8/{ctrl_adapter_best.pth, ctrl_miss_best.pth, ctrl_gate_best.json}`（`11.56M` 总可训参数，`S_content` 仍为 `adapter=nullptr` 纯净 `v3-merged`）。
   - **纯冻结 2.9B 零适配器备选版（360ms + `EmoEvtProj`）**：`models/v4_ctrl_360ms_frozen/{ctrl_adapter_best.pth, ctrl_gate_best.json}`（`8.94M` 可训参数，主干 100% 冻结）。
3. **四项门禁实测全部通过（MI250 `gfx90a`）**：
   - **G0 数值与状态一致性**：32 层 BF16 反传有限差分 9/9 分片通过；训练（BF16 `T=8`）vs 生产推理（FP16 `T=1×8`）`cos_sim=0.999622`、`argmax=8/8`，42,634 步全量验证集推理 `loss=0.2138` 零漂移；`copy_state_slice` 状态回滚最大绝对差 `0.00000000`。
   - **G1 音频消融防盲猜**：冠军版 `val_loss=0.2138`、`ΔLoss_zero=+1.040`、`ΔLoss_shuf=+1.341`（远超 `≥ 0.4` 门限），全部 10 组实验 100% 通过 G1。
   - **G2 真实未见双声道 WAV 流式对照（16 个严格留出对话 / 32 路流 / 15,334 步）**：
     - 句中犹豫停顿不抢话（0.55–1.6s）：V3 固定 640ms **`28.6%`** → V4 冠军版 **`70.1%`**（误抢话率由 `71.4%` 降至 `29.9%`）；
     - 说完接话中位延迟：V3 **`602 ms`**（命中 `70.4%`）→ V4 冠军版 **`230 ms`**（命中 `80.2%`，**提速 372 ms**）；
     - 播报中附和不误打断：V3 320ms RMS **`65.9%`**（误打断 `34.1%`）→ V4 冠军版 **`95.5%`**（**误打断仅 `4.5%`**）；
     - 有效抢话召回与延迟：V3 **`74.3%`** → V4 冠军版 **`85.7%`，中位延迟 `299 ms`**（纯冻结版召回 `90.4%` / `324 ms`）；
     - 端到端流式 `S_ctrl` 单步延迟（SenseVoice 70L + Adapter + RWKV-7 2.9B + MiSS-r8 + TurnHead）：**`p50=26.98 ms / p95=27.04 ms`**（占 360ms 节拍仅 `7.5%`）。
   - **G3 v3 能力零回归**：纯 C++/HIP `S_content` 在 20 题 OOD 语音集上路由 **`20/20 (100%)`**、口语洁净度 **`10/10 (100%)`**；挂载 `S_ctrl` 专属 MiSS-r8 后黄金三轮回滚（成都查天气打断回滚 → 乱序 ACK 忽略与连续前缀提交 → 重庆指代追问）三轮状态校验误差均为 **`0.00000000`**。
4. **节拍与结构消融定型**：**360ms（`6×LFR`）显著优于 240ms（`4×LFR`）**（`TURN_COMPLETE F1` `0.568` vs `0.453–0.500`，`macro_active_F1` `0.6998` vs `0.6482–0.6628`）；**`EmoEvtProj` 情绪/事件分支稳定增益**（360ms MiSS-r8 下 `+0.94`、240ms MiSS-r8 下 `+1.46` Macro F1）；**MiSS rank-8 为 20h 少数据最优点**（较纯冻结 `+2.4` Macro F1，rank-16 在 Ep 6 后过拟合）。
5. **V4.2 全量优化落地（2026-12-16 升级）**：新增 8 维因果声学韵律 + VAD + F0 基频斜率分支（`prosody_features.hpp`）、5 态 Agent 上下文反馈、非对称抗抢话/Logit-Adjusted 损失与 Type D 多词停顿附和增强、模糊抢话 Soft Volume Ducking（`35%`）以及 `24-LFR` SenseVoice HIP Graph + `cmix_sparse="no-fc"` + `RWKV_HIP_ADAPTER_OPT=1` 推理加速。7 路 MI250 消融全部通过 G1，冠军模型 `exp_v42_la0_clean_miss8`（`models/v42_ctrl_360ms_miss8/`）将验证损失从 `0.2138` 压降至 **`0.1777`**（`la=1` 达 **`0.1606`**），`macro_active_F1` 提升至 **`0.7096`**；16 路未见真实双声道 WAV 端到端实测达成 **附和不误打断 `100.0% (44/44)`**、**停顿保持 `83.1%–97.4%`**、**有效打断 `85.7%`**、`S_ctrl` 单步延迟从 `26.98ms` 压降至 **`15.99–16.05ms`（提速 40.7%）**；16 层 Early-Exit 消融（`0.1808 / Score 0.6480`）反超 V4.0 全 32 层冠军。详见 [reports/v4_mi250_ctrl_report.md](../reports/v4_mi250_ctrl_report.md) 第 10 节。
