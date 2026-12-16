# RWKV-Full-Duplex 系统架构与实现方案

> **版本**：v0.2（Phase 1 工程闭环 + Phase 2 L2 原生训练 & L2-Hybrid 本地部署已完成）  
> **定位**：面向单张消费级 GPU（12–24GB VRAM）的 RWKV-7 实时全双工语音对话系统  
> **演进路线**：渐进式双阶段（Phase 1 工程基座 → Phase 2 L2 360ms 时间片微调 & L2-Hybrid 零 PyTorch 本地部署）

---

## 1. 项目目标与核心设计原则

### 1.1 目标指标

本项目旨在充分释放 **RWKV-7 ("Goose")** 的纯 RNN 线性递归架构红利——`O(1)` 恒定显存与单步延迟、原生状态机跟踪能力、毫秒级零重算 State Rollback——在单张 16–24GB 消费级 GPU 上落地一套可交互、可观测、可演进的全双工语音系统，并通过 **浏览器 WebRTC** 直接体验。

| 指标维度 | Phase 1 目标（工程闭环） | Phase 2 目标（L2 原生全双工） |
| :--- | :--- | :--- |
| **端到端首声响应延迟 (TTFA)** | P50 ≤ 350ms / P95 ≤ 500ms | P50 ≤ 280ms / P95 ≤ 400ms |
| **打断级联取消 + 状态回滚耗时** | ≤ 250ms（含 VAD 确认） | ≤ 200ms（原生 `<response>` 触发） |
| **状态回滚对齐误差** | 与实际已播语音偏差 ≤ 200ms（约 1 字） | 与实际已播语音偏差 ≤ 200ms（约 1 字） |
| **附和（Backchannel）误打断率** | ≤ 15%（规则 + 轻量语义仲裁） | ≤ 5%（端到端 `<ignore>` 原生判别） |
| **长静音记忆保持（60s / 300s 静音）** | 100% 无衰减（硬门控 State Freeze） | ≥ 98%（硬门控 + 训练侧 PID 正则双保险） |
| **长时通话显存稳定性（≥ 30 分钟）** | VRAM 增长斜率为 0（严格 `O(1)`） | VRAM 增长斜率为 0（严格 `O(1)`） |
| **单卡显存占用上限** | 16GB 卡 ≤ 8GB / 24GB 卡 ≤ 16GB | 16GB 卡 ≤ 10GB / 24GB 卡 ≤ 18GB |

### 1.2 四项不可妥协的架构原则

1. **单引擎双阶段同构（Single Runtime, Two Phases）**：Phase 1（流式 ASR 文本输入）与 Phase 2（连续声学编码器特征输入）共享同一套 WebRTC 传输层、全双工编排器、State Ring Buffer、静音门控和流式 TTS 管线，仅通过可插拔的 `PerceptionFrontend` 与 `TurnArbitrator` 完成平滑升级。
2. **播放时间轴为唯一真相源（Playback Clock as Source of Truth）**：所有状态快照（State Snapshot）必须绑定到音频播放时间轴（PTS），而非 LLM token 生成时刻，从根本上解决“生成快于播放”导致的上下文污染。
3. **严守 RWKV-7 状态安全不变式**：
   - 严禁在纯静音期向 RWKV-7 持续输入占位符触发空转衰减（PID）。
   - 严禁在未 `.detach().clone()` 的情况下持有 RWKV-7 状态引用（防范 CUDA/Triton 内核 in-place 覆盖破坏快照）。
4. **训练与推理时间片协议 100% 一致**：Phase 2 离线数据合成脚本与线上流式推理引擎必须调用同一份 `TimeSliceProtocol` 实现，杜绝任何模板或切分粒度偏差。

---

## 2. 系统总体架构与实时数据流

### 2.1 分层系统拓扑

```mermaid
flowchart TB
    subgraph Client["浏览器客户端 (WebRTC + AEC)"]
        Mic["麦克风采集 (getUserMedia AEC/NS/AGC)"]
        Spk["WebAudio 播放器 (实时上报 played_ms)"]
        UI["调试与可观测面板 (FSM / 延迟 / Rollback)"]
    end

    subgraph Transport["实时传输层 (FastAPI + aiortc)"]
        WS["信令服务 (SDP / ICE)"]
        InTrack["Inbound Audio Track (48kHz Opus → 16kHz PCM 20ms)"]
        OutTrack["Outbound Audio Track (可中断队列 + PTS 计数)"]
        DC["WebRTC DataChannel (控制事件 / 字幕 / 遥测)"]
    end

    subgraph Perception["可插拔听觉感知前端"]
        VAD["Silero VAD + 能量门控 (CPU)"]
        P1["Phase 1: 流式 ASR (Sherpa-ONNX Zipformer)"]
        P2["Phase 2: 连续声学 Encoder + Causal MLP Projector"]
    end

    subgraph Core["全双工核心编排引擎 (Duplex Orchestrator)"]
        FSM["全双工状态机 (IDLE / LISTEN / SPEAK / ARBITRATE)"]
        PIDGate["PID 静音状态冻结门控 (Skip-Step)"]
        StateMgr["RWKV-7 State Manager + Pinned RAM Ring Buffer"]
        Arb["话语权仲裁器 (Barge-in / Backchannel / Noise)"]
    end

    subgraph Backbone["RWKV-7 文本领跑推理层"]
        RWKV["RWKV-7 G1 (1.5B / 2.9B) 推理后端"]
        MemHook["异步外挂记忆钩子 (可选长记忆补偿)"]
    end

    subgraph SpeechOut["轻量流式语音合成层"]
        Chunker["首句激进分句器 (Text Chunker)"]
        TTS["流式 TTS (Kokoro-82M-zh / CosyVoice2-0.5B / RWKVTTS)"]
    end

    Mic -->|"Opus 20ms"| InTrack
    OutTrack -->|"Opus 20ms"| Spk
    Spk -.->|"played_ms + 调试指令"| DC
    DC -.->|"状态 / 字幕 / 回滚轨迹"| UI

    InTrack --> VAD
    VAD -->|"有效语音帧"| P1
    VAD -->|"有效语音帧"| P2
    VAD -->|"纯静音信号"| PIDGate

    P1 -->|"Phase 1 增量文本"| Arb
    P2 -->|"Phase 2 连续 Embedding"| RWKV
    Arb <--> FSM
    PIDGate --> StateMgr
    FSM <--> StateMgr
    StateMgr <--> RWKV
    RWKV <--> MemHook

    RWKV -->|"流式文本 Token + 控制 Token"| Chunker
    Chunker -->|"短句 + snapshot_id"| TTS
    TTS -->|"24kHz PCM + 词级 PTS"| OutTrack
    TTS -.->|"绑定播放时间戳"| StateMgr
```

### 2.2 全双工状态机（Turn-Taking FSM）

系统内部维护五个核心状态，Phase 1 由外部状态机 + 轻量仲裁驱动，Phase 2 由 RWKV-7 原生预测的 `<|incomplete|>` / `<|ignore|>` / `<|response|>` 直接驱动状态转移：

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTENING: VAD 触发语音活动 (解除 State Freeze)
    IDLE --> IDLE: 静音期 (PID 门控激活, S_t = S_t_minus_1)

    LISTENING --> IDLE: 超时无有效语音 / 判定 Noise (ignore)
    LISTENING --> LISTENING: 用户未说完 (incomplete)
    LISTENING --> SPEAKING: 话轮结束或触发回复 (response)

    SPEAKING --> ARBITRATING: 播放期间检测到用户开口 (AEC 后仍有声)
    SPEAKING --> IDLE: 播放完毕且队列清空 (eot)

    ARBITRATING --> SPEAKING: 判定为附和 Backchannel / 噪声 (ignore, 丢弃扰动续播)
    ARBITRATING --> ROLLING_BACK: 判定为真抢话 Barge-in (response 或持续抢话)

    ROLLING_BACK --> LISTENING: 掐断播放 + 原子回滚至 played_ms 快照 + 注入打断语音
    ROLLING_BACK --> SPEAKING: 短打断指令已完整, 立即切入新回复
```

### 2.3 Barge-in 毫秒级级联取消与 State Rollback 时序

当模型正在播报第 6 个字（但 LLM 已超前生成到第 20 个字）时用户突然插话打断，系统必须在 **200–250ms** 内完成以下闭环：

```mermaid
sequenceDiagram
    participant User as 用户 (Browser AEC)
    participant VAD as VAD / 感知前端
    participant Orch as Duplex Orchestrator
    participant RWKV as RWKV-7 + State RingBuffer
    participant TTS as 流式 TTS + Outbound Queue

    Note over RWKV,TTS: LLM 已生成 20 字, 浏览器实际刚播到第 6 字 (PTS=1420ms)
    User->>VAD: T+0ms 用户开始抢话 ("等一下，换个方案")
    VAD->>Orch: T+60ms 检测到有效人声活动 (进入 ARBITRATING)
    Orch->>RWKV: T+120ms 影子分支校验 / 预测控制 Token
    RWKV-->>Orch: T+150ms 确认为 Barge-in (非 Backchannel/Noise)

    par 级联取消 (T+150ms ~ T+180ms)
        Orch->>TTS: 立即取消在途 TTS 合成 & 清空 WebRTC 播放缓冲
        Orch->>RWKV: 取消旧的 LLM 生成协程 (cancel task)
        Orch->>User: DataChannel 发送 flush_audio 指令 (清空前端播放缓存)
    end

    Orch->>RWKV: T+180ms 查询 actual_played_ms (1420ms) 对应快照 S_6
    RWKV->>RWKV: T+182ms 原子恢复 current_state = S_6 (< 1ms DMA)
    RWKV->>RWKV: T+185ms 注入 interrupted 截断标记与用户已缓存的 180ms 语音输入
    Note over User,TTS: T+200ms 完成无污染切换, 进入新回复或持续倾听
```

---

## 3. RWKV-7 核心机制与四大专属难点解法

### 3.1 RWKV-7 状态张量精确测算与 Ring Buffer 设计

RWKV-7 采用广义 Delta 规则更新固定大小的矩阵状态：

$$S_t = S_{t-1}(\operatorname{diag}(w_t) + a_t^\top b_t) + v_t^\top k_t$$

在推理时，每一层需要维护三个状态张量：
- `att_x_prev`：Time-Mixing 的 token-shift 向量，形状 `[C]`
- `wkv_state`：广义 Delta 规则矩阵状态，形状 `[H, N, N]`（固定 `N = head_size = 64`）
- `ffn_x_prev`：Channel-Mixing 的 token-shift 向量，形状 `[C]`

下表给出 **RWKV-7 G1 1.5B** 与 **2.9B** 的精确状态体积（为保证长流数值稳定，建议 `wkv_state` 保持 `FP32`，`x_prev` 保持 `BF16`）：

| 模型规格 | `n_layer (L)` | `n_embd (C)` | `n_head (H)` | 单快照 `wkv_state` (FP32) | 单快照 `x_prev` (BF16) | **单快照总大小** | 60 槽位 Ring Buffer 占用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RWKV-7 1.5B** | 24 | 2048 | 32 | `24×32×64×64×4B` = 12.00 MB | `24×2×2048×2B` = 0.19 MB | **12.19 MB** | **~731 MB** |
| **RWKV-7 2.9B** | 32 | 2560 | 40 | `32×40×64×64×4B` = 20.97 MB | `32×2×2560×2B` = 0.32 MB | **21.29 MB** | **~1.28 GB** |

**工程优化设计：Pinned CPU RAM 环形状态池（Zero-VRAM Ring Buffer）**
- 单卡 16GB 显存宝贵，若把 60 个快照全放显存会吃掉近 1GB VRAM。
- 改为在主机内存中预分配固定槽位（如 `capacity = 64`，覆盖最近约 12–15 秒的播放窗口）的 **页锁定内存（`pin_memory=True`）**，仅在 GPU 保留 **3 份活跃状态槽**（`active_state`、`shadow_arbitrate_state`、`staging_copy_buf`）。
- 每次存档快照时，先在 GPU 内将 `active_state` 拷贝至 `staging_copy_buf`（防止主计算流 in-place 覆盖），再通过独立 CUDA Copy Stream 以 `non_blocking=True` 异步 DMA 至 CPU Pinned Ring Buffer。
- 带宽实测估算：PCIe 4.0 x16 有效双向带宽 > 20 GB/s，传输 12.2 MB（1.5B）或 21.3 MB（2.9B）仅耗时 **0.6ms – 1.1ms**，对实时推理完全无感，且 **Ring Buffer 显存开销接近于 0**。

### 3.2 难点一：静音期“占位符空转衰减（PID）”防护

若在用户沉默期间持续向 RWKV-7 喂入 `[silence]` / `<|listen|>` 占位符，衰减项 $\operatorname{diag}(w_t)$ 会随时间步指数级冲刷历史记忆 $S_t$。本项目采用 **工程硬门控 + 训练恒等正则** 双层防线：

1. **工程侧：静音门控状态冻结（Phase 1 & Phase 2 常驻）**
   - 前端结合 RMS 能量阈值与 Silero VAD 概率（连续 `N_sil` 帧无语音，如 300ms）进入 `SILENCE_FROZEN` 子态。
   - 冻结期间**完全不调用 `rwkv.forward()`**，严格维持 $S_t = S_{t-1}$；仅由外部时钟累加 `silence_duration_ms`。
   - 只有当 VAD 再次激活（含前置 160ms pre-roll 环形音频缓存，防止切掉首音节）或外部定时器触发主动交互（如超过 15s 主动关怀提示）时，才解除冻结恢复前向步进。
2. **训练侧：静音帧恒等映射正则（Phase 2 引入）**
   - 现实环境中常存在空调声、键盘声等低幅噪声导致 VAD 偶发穿透，此时模型会收到无语义的音频时间片并预测 `<|ignore|>`。
   - 在 Phase 2 微调时，对标注为 `<|ignore|>` / 背景底噪的音频切片步长 $t \in \mathcal{T}_{\text{idle}}$，直接从 RWKV-7 Time-Mixing 模块导出衰减门 $w_t \in (0,1)^C$ 与写入键 $k_t \in \mathbb{R}^C$，施加辅助 PID 防护损失：

$$\mathcal{L}_{\text{PID}} = \frac{1}{|\mathcal{T}_{\text{idle}}|} \sum_{t \in \mathcal{T}_{\text{idle}}} \left( \lambda_w \|1 - w_t\|_2^2 + \lambda_k \|k_t\|_2^2 \right)$$

   - 物理含义：迫使模型在识别到无信息音频帧时自动把递归更新收敛为恒等变换 $S_t \approx S_{t-1}$，彻底免疫残余噪声导致的记忆漂移。

### 3.3 难点二：播放进度与 State Rollback 的精准对齐

TTS 合成速度通常是播放速度的 5–10 倍，单靠 LLM 生成进度记录快照必然导致“用户没听到的字留在记忆里”。解法如下：

1. **三级对齐时间戳机制**：
   - **Token → Text Segment**：LLM 输出文本在分句/词边界（每约 2–4 个汉字或每 200ms 估算音频时长）触发一次快照，生成 `snapshot_id`，记录截至该点的 `committed_text`。
   - **Text Segment → Audio PTS**：流式 TTS 每产出对应分段的 PCM 帧，由 `OutboundAudioTrack` 分配连续单调的音频流播放时间戳 `[start_pts_ms, end_pts_ms]`，回填到该 `snapshot_id` 的元数据中。
   - **Client Playback Ack**：浏览器端 `WebAudio` 播放节点每 100ms 通过 DataChannel 上报实际渲染游标 `client_played_ms`（自动抵消 WebRTC Jitter Buffer 带来的 40–100ms 网络缓冲偏移）；服务端用 `effective_played_ms = min(sent_pts_ms - estimated_buffer_ms, client_played_ms)` 计算真实听达位置。
2. **三种并发打断场景的精确状态策略**：
   - **Barge-in（真抢话）**：定位满足 `end_pts_ms <= effective_played_ms` 的最大 `snapshot_id`（若打断发生在首词播出前则回滚至 `turn_start_snapshot`），原子恢复 `active_state`，追加 `<|interrupted|>` 告知模型“刚才的话说到这里被用户打断”，随后写入用户打断语音。
   - **Backchannel（附和：“嗯、对、明白”）**：仲裁期间通过独立 `shadow_arbitrate_state`（从当前快照克隆）评估，一旦确认为附和，**直接丢弃影子状态**，不中断正在播放的语音，也不扰动 `active_state` 的生成连贯性。
   - **False Alarm（瞬间杂音/残余回声）**：VAD 触发但持续不足阈值或识别为空/噪声，直接丢弃输入缓冲，零状态回滚开销。

### 3.4 难点三：超长对话精确回忆补偿（轻量外挂钩子）

针对 RWKV-7 固定状态容量在 20–30 分钟以上长对话中对早期数字、专有名词精确召回偏弱的问题：
- 架构预留异步 `EpisodicMemoryHook`（运行在后台独立协程/CPU，不阻塞实时对话线程）：
  - 在每轮对话结束后，异步抽取关键实体/数字/偏好写入本地轻量键值/BM25 索引。
  - 当检测到用户询问“刚才那个手机号/前面提到的预算”等回溯意图时，在下一轮输入前缀无感注入一行极简事实提示。
- 同时在 `RWKVBackend` 层保持模型结构抽象，后续可直接无缝迁移至具备混合注意力/ROSA 无损记忆能力的 **RWKV-8** 底座。

### 3.5 难点四：训练与推理时间片严格对齐（Time-Slice Alignment）

为彻底消灭帧率小数漂移，本项目强制规定所有时间片长度必须是 **WebRTC 帧长（20ms）** 与 **声学编码器下采样后帧长** 的公倍数：

| 声学前端方案 | 原始输出帧率 | Projector 因果下采样 | 下采样后帧率 | **锁定时间片窗口** | 每时间片 WebRTC 帧数 | 每时间片音频 Token 数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SenseVoiceSmall（推荐）** | 16.67 Hz (60ms/帧) | `stride=2` | **8.33 Hz (120ms/tok)** | **360 ms** | 18 帧 | 严格 **3 tokens** |
| **Whisper-small（备选）** | 50.00 Hz (20ms/帧) | `stride=5` | **10.00 Hz (100ms/tok)** | **400 ms** | 20 帧 | 严格 **4 tokens** |

> Phase 1 虽然输入的是 ASR 文本，但其编排循环依然以相同的 **360ms / 400ms 时间片心跳（Tick）** 驱动事件聚合与状态采样，保证向 Phase 2 迁移时整套调度时序零改动。

---

## 4. 双阶段演进详细方案

### 4.1 Phase 1：L0/L1 工程闭环与状态基座（零训练快速落地）

Phase 1 的核心价值是 **在不消耗训练算力的前提下，先验证 RWKV-7 的全双工实时工程优势**（恒定显存、State Rollback 精度、PID 静音冻结、WebRTC AEC 实测体验）。

- **底座模型**：`BlinkDL/rwkv7-g1-1.5b`（16GB 卡首选）或 `BlinkDL/rwkv7-g1-2.9b`（24GB 卡首选），直接加载官方权重，可叠加轻量 **State Tuning** 初始状态文件定制口语化短句回复风格（引导模型回复简短自然、避免 Markdown 列表与冗长书面语）。
- **听觉前端（全 CPU，0 VRAM 占用）**：
  - `Silero VAD v5`（ONNX，单帧 < 1ms）负责语音端点检测与 PID 静音冻结触发。
  - `sherpa-onnx` 流式 `Zipformer-Bilingual-ZH-EN`（CPU 实时因子 RTF < 0.15，输出流式 Partial 文本延迟 < 80ms）。
- **两级快速话语权仲裁（Phase 1 过渡实现）**：
  1. **快路径（< 100ms）**：静音期间，依据 Silero VAD 尾静音时长（动态阈值：句末有疑问/完整语义 320ms 抢答，句中停顿放宽至 650ms）触发响应；播放期间，语音活动需持续 ≥ 160ms 且能量高于动态门限才进入 `ARBITRATING`，滤除咳嗽/按键声。
  2. **语义校验（100–200ms）**：在 `ARBITRATING` 期间，将流式 ASR 吐出的前 1–3 个字送入轻量仲裁器（优先匹配中文/英文附和短词表如“嗯/哦/对/好的/没错/uh-huh”且无后续新词 → 判定 Backchannel；否则或用户持续发声超过 400ms → 立即触发 Barge-in 并执行 State Rollback）。
- **文本领跑与首句激进分句**：
  - 首句策略：生成满 4–6 个汉字遇到逗号/语气词立即送入流式 TTS 抢首包（TTFA）；
  - 续句策略：按句号/问号/感叹号或 12–18 字语义边界送入 TTS，兼顾自然韵律与细粒度 Snapshot 锚点。

### 4.2 Phase 2：L2 时间片交错单主干原生全双工

当 Phase 1 工程闭环稳定运行后，进入 Phase 2：移除外部 ASR 与启发式打断规则，让 **RWKV-7 直接“听”连续声学特征并原生输出控制 Token**。

#### 4.2.1 模型结构改造

1. **连续声学编码器（推荐 `SenseVoiceSmall` SAN-M Encoder）**：
   - 参数量 ~230M，输出维度 `d_enc = 512`，帧率 `16.67 Hz`，在中文语音、中英混读、情感及非人声事件（笑声、掌声、环境噪声）上表现极强，天然有助于模型区分噪声与人声。
   - **流式分块适配**：采用 **滑动左上下文窗口（Chunked Look-back Streaming）**——每次步进 360ms（6 帧），拼接过去 1.44s（24 帧）历史音频作为左上下文输入 Encoder（无右侧未来帧，零前瞻延迟），只截取当前最新 360ms 对应的 6 帧隐状态送入下游投影层。
2. **因果音频投影层（`CausalAudioProjector`）**：
   - 结构：`CausalConv1d(512, 512, kernel_size=2, stride=2)` → `LayerNorm(512)` → `Linear(512, d_rwkv)` → `GELU` → `Linear(d_rwkv, d_rwkv)`。
   - 参数量仅 ~6M–8M，将 360ms 语音压缩为严格 **3 个连续向量**，直接与 RWKV-7 的 Embedding 空间拼接送入第 0 层。
3. **全双工控制词表扩展**：
   - 复用或新增 7 个专用特殊 Token（保持词表大小对齐 65536 或最小化扩充）：
     - `<|a_start|>`, `<|a_end|>`：包裹单个时间片的连续音频特征向量
     - `<|incomplete|>`：用户话未说完，继续倾听
     - `<|ignore|>`：背景噪声、第三方语音或纯附和（Backchannel），忽略并不中断当前输出
     - `<|response|>`：切入回复，或在说话中途立即响应抢话打断
     - `<|interrupted|>`：显式标记上一句助手输出在此处被用户打断截断
     - `<|eot|>`：本轮助手发言自然结束

#### 4.2.2 时间片交错序列格式（训练与推理 100% 同构）

在每个 360ms 时间片 $k$ 中，模型按严格固定的交错协议运行：

- **场景 A：用户连续说话（模型保持倾听）**
  ```text
  <|a_start|> [e_1, e_2, e_3] <|a_end|> <|incomplete|>
  <|a_start|> [e_4, e_5, e_6] <|a_end|> <|incomplete|>
  <|a_start|> [e_7, e_8, e_9] <|a_end|> <|response|> 好的，我马上帮你查一下 <|eot|>
  ```
- **场景 B：助手说话期间，用户插话附和（“嗯嗯”）→ 模型不中断，无缝续说**
  ```text
  ... <|response|> 这套方案的核心优势在于
  <|a_start|> [e_uh1, e_uh2, e_uh3] <|a_end|> <|ignore|>
  显存占用恒定且支持毫秒级状态回滚。 <|eot|>
  ```
- **场景 C：助手说话期间，用户抢话打断（“等等，换 1.5B 的”）→ 状态回滚后切入新回复**
  ```text
  ... <|response|> 建议先部署 2.9B 模型 <|interrupted|>
  <|a_start|> [e_b1, e_b2, e_b3] <|a_end|> <|incomplete|>
  <|a_start|> [e_b4, e_b5, e_b6] <|a_end|> <|response|> 没问题，那我们直接以 1.5B 版本为准。 <|eot|>
  ```

> **关键设计**：在场景 B 与场景 C 中，线上推理引擎每推进一个 360ms 播放窗口，就会将同步到达的 3 个用户音频特征向量插入文本流；若此时处于静音冻结态，则直接跳过音频片注入，避免 PID 衰减。

#### 4.2.3 单卡 16–24GB 三阶段微调方案

利用 `rwkv-fla`（Flash Linear Attention）的 chunked Triton 训练内核 + BF16 混合精度 + Gradient Checkpointing，单张 24GB 显卡（或 16GB 显卡配合 1.5B 模型与 `batch_size=1` 梯度累积）即可完成全部微调：

| 训练阶段 | 可训练参数 | 核心数据与任务 | 损失函数 | 预估单卡 24GB 显存 |
| :--- | :--- | :--- | :--- | :---: |
| **Stage 2.1 声学对齐** | 仅 `CausalAudioProjector` (~7M) | 中文/双语语音 ASR 转写 + 语音问答（如 WenetSpeech 子集 + 合成对话，约 100–300 小时） | 文本 Next-Token CE Loss | ~9 GB (1.5B) / ~14 GB (2.9B) |
| **Stage 2.2 轮次状态判别** | `Projector` + RWKV-7 LoRA (`r=32`) | 时间片切分对话，学习预测 `<|incomplete|>` / `<|ignore|>` / `<|response|>` | 加权 CE Loss（提高控制 Token 权重 2–3×） | ~13 GB (1.5B) / ~19 GB (2.9B) |
| **Stage 2.3 全双工重叠与抗 PID 精调** | `Projector` + RWKV-7 LoRA (`r=32`) | 重叠抢话、附和插话、背景人声干扰、长静音底噪插槽混合数据 | $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{PID}}$（见 3.2 节） | ~14 GB (1.5B) / ~20 GB (2.9B) |

#### 4.2.4 低成本全双工合成数据管线

由于公开的高质量中文全双工双声道语料极度稀缺，本项目内置自动化数据合成流水线（基于开源中文多轮对话 + 多音色 TTS + 开源噪声/附和集）：
1. **脚本改写**：用强文本 LLM 将普通多轮对话改写为口语短句风格，并标注预期插话点（`barge_in_offset`）和附和点（`backchannel_offset`）。
2. **双轨音频合成与强制对齐**：分别用不同音色合成 User 轨和 Assistant 轨音频，提取精确的字级时间戳（借助 MFA 或 WhisperX/SenseVoice CTC 对齐）。
3. **四类交互场景混音与时间片序列化**：
   - **Normal Turn-taking (40%)**：正常轮换，句中切片标 `<|incomplete|>`，句末标 `<|response|>`。
   - **Barge-in Interruption (25%)**：在 Assistant 播放至第 $k$ 个字时叠入 User 抢话音频，精确在 $k$ 字处截断 Assistant 文本并插入 `<|interrupted|>`。
   - **Backchannel Overlap (20%)**：在 Assistant 播放中途叠入 0.3–0.8s 的“嗯/对/是的”附和音频，标注 `<|ignore|>` 并保持 Assistant 后续文本不断裂。
   - **Noise & Third-Party Chatter (15%)**：叠加 DNS Challenge 环境噪声或低音量第三方对话，标注 `<|ignore|>` 并加入 PID 恒等约束掩码。

---

## 5. 关键模块选型对比与资源预算

### 5.1 核心组件横向选型与默认推荐

| 模块 | 候选方案 | 显存占用 | 延迟表现 | 核心优缺点 | **本项目选型策略** |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **RWKV-7 推理引擎** | `RWKV-LM` 官方 CUDA / `rwkv-fla` (Triton) | 模型本体 | 单步 3–6ms (1.5B) | `RWKV-LM` 原生 CUDA 单步极快；`rwkv-fla` 同时支持高速 chunk 训练与递归推理 | 抽象统一 `RWKVBackend`：**Phase 1/2 推理优先原生 CUDA 或 `rwkv-fla` fused recurrent，训练统一 `rwkv-fla`** |
| **Phase 1 流式 ASR** | `sherpa-onnx` Zipformer vs `FunASR` Paraformer | **0 GB (CPU)** vs ~1.2 GB | **< 80ms** vs ~120ms | `sherpa-onnx` 纯 CPU、零显存、Windows/Linux 跨平台极稳 | **默认 `sherpa-onnx` 流式双语 Zipformer** |
| **Phase 2 连续音频编码器** | `SenseVoiceSmall` vs `Whisper-small` | ~0.6 GB vs ~0.4 GB | ~15ms/chunk vs ~20ms/chunk | `SenseVoiceSmall` 中文+情感+声学事件更强且 16.67Hz 更紧凑 | **默认 `SenseVoiceSmall`（保留 `Whisper-small` 适配器）** |
| **流式 TTS** | `Kokoro-82M-v1.1-zh` | **~0.8 GB** | **TTFA 30–100ms** | 极低显存与延迟，支持中英混读，音色较少 | **16GB GPU 与极速默认档** |
| **流式 TTS** | `CosyVoice2-0.5B` | ~4.5–6.0 GB | TTFA 150–250ms | 中文自然度与情感韵律顶级、支持零样本克隆 | **24GB GPU 高品质档** |
| **流式 TTS** | `RWKVTTS` (`yynil/RWKVTTS`) | ~1.5–2.5 GB | TTFA ~150–250ms | 纯 RWKV 生态同构、长流稳定 | **生态探索可插拔档** |
| **WebRTC 服务端** | `FastAPI + aiortc` vs `LiveKit` | CPU 极低 | 局域网 < 20ms | `aiortc` 纯 Python 零外部依赖、极易调试；LiveKit 适合多用户生产集群 | **首期默认 `FastAPI + aiortc`**，预留 MediaTransport 抽象 |

### 5.2 单卡 16GB vs 24GB 精确显存预算表（推理态）

> 所有方案均启用 **Pinned CPU RAM Ring Buffer**（64 槽位快照存主机内存，显存仅留 3 份活跃工作区）。

| 组件 | 档位 A：16GB 甜点版（1.5B + Kokoro） | 档位 B：24GB 高质量版（2.9B + CosyVoice2） |
| :--- | :---: | :---: |
| **RWKV-7 主干权重 (BF16)** | 3.05 GB (`1.5B`) | 5.90 GB (`2.9B`) |
| **RWKV-7 活跃状态区 (3 槽位 FP32)** | 0.04 GB | 0.07 GB |
| **音频前端** | Phase 1: 0 GB (CPU) / Phase 2: 0.55 GB (`SenseVoice` FP16) | Phase 1: 0 GB (CPU) / Phase 2: 0.55 GB (`SenseVoice` FP16) |
| **Audio Projector (Phase 2)** | 0.02 GB | 0.03 GB |
| **流式 TTS 模型** | 0.85 GB (`Kokoro-82M-zh`) | 5.20 GB (`CosyVoice2-0.5B` FP16) |
| **PyTorch CUDA 上下文与峰值激活** | ~1.50 GB | ~2.20 GB |
| **合计推理显存占用** | **~5.46 GB (Phase 1) / ~6.03 GB (Phase 2)** | **~13.37 GB (Phase 1) / ~13.95 GB (Phase 2)** |
| **显存安全余量** | **> 9.5 GB（16GB 卡极其充裕）** | **> 9.5 GB（24GB 卡游刃有余）** |

### 5.3 端到端延迟拆解预算

#### A. 正常对话首声响应（TTFA，用户停顿结束 → 浏览器出首声）
| 环节 | Phase 1 预算 | Phase 2 预算 | 说明 |
| :--- | :---: | :---: | :--- |
| 浏览器采集 + Opus 编码 + 上行传输 | 30 ms | 30 ms | 20ms 打包 + 局域网 10ms |
| VAD / 感知前端处理 | 75 ms | 25 ms | Phase 1 为 Zipformer 解码；Phase 2 为 Encoder+MLP 单次前向 |
| RWKV-7 判定 + 生成首句前 6 个 Token | 65 ms | 55 ms | 1.5B 单步 ~5ms + 控制 Token 步进 |
| 流式 TTS 首块音频合成 | 80 ms | 80 ms | Kokoro-82M GPU 实测区间（CosyVoice2 约 160–220ms） |
| Opus 打包 + 下行传输 + 浏览器 Jitter Buffer | 60 ms | 60 ms | 低延迟 WebRTC Audio Track 配置 |
| **合计端到端 TTFA** | **~310 ms** | **~250 ms** | 处于人类自然对话响应区间（200–350ms） |

#### B. 说话中途打断响应（Barge-in → 停播 + 状态回滚完成）
| 环节 | 延迟预算 | 说明 |
| :--- | :---: | :--- |
| WebRTC 上行音频到达 | 30 ms | 20ms 帧 |
| VAD 激活 + 持续防抖窗口 / 仲裁决策 | 140–160 ms | 避免瞬间敲击声误打断，兼顾附和识别 |
| 级联取消（停 TTS + 清 Outbound + 下发前端 `flush_audio`） | 15 ms | 异步事件广播 |
| RWKV-7 State Ring Buffer DMA 原子回滚 | < 2 ms | Pinned CPU RAM → GPU 拷贝 |
| **合计打断切换耗时** | **~190–210 ms** | 听感接近真人即时收声 |

---

## 6. WebRTC 浏览器交互与可观测调试台

浏览器 Demo 不仅用于体验对话，更是全双工时序调试的核心仪器：

1. **浏览器侧音频约束（原生免费 AEC）**：
   ```javascript
   const stream = await navigator.mediaDevices.getUserMedia({
     audio: {
       channelCount: 1,
       sampleRate: 48000,
       echoCancellation: true,
       noiseSuppression: true,
       autoGainControl: true,
     }
   });
   ```
   - 页面提供 **外放 AEC 自检指示** 与 **当前回放进度上报（每 100ms 通过 DataChannel 上报 `client_played_ms`）**。
   - 收到服务端 `flush_audio` 控制帧时，前端立即重置/静音抖动缓冲区，消除打断后长达数百毫秒的“余音拖尾”。
2. **DataChannel 实时遥测协议（JSON Events）**：
   - `state_transition`：实时高亮当前 FSM 状态（`IDLE / LISTEN / SPEAK / ARBITRATE / ROLLBACK`）与 PID 静音冻结指示灯（`FROZEN`）。
   - `transcript_stream`：区分展示“已听达的助手文本（实色）”、“已生成但未播出的超前文本（半透明）”以及“被 Barge-in 截断并回滚丢弃的文本（删除线）”，直观验证 State Rollback 精度。
   - `latency_metrics`：实时曲线展示每轮 TTFA、打断延迟、RWKV 单步耗时与 Ring Buffer 槽位占用。
   - `debug_controls`：支持在线一键开关 **PID 静音冻结**（方便直观对比开启/关闭静音门控在长静音后的记忆保持差异）、切换仲裁灵敏度与导出会话时序日志（JSONL）。

---

## 7. 推荐代码仓库结构与核心接口契约

### 7.1 项目目录树

```text
RWKV-Full-Duplex/
├── configs/
│   ├── phase1_1.5b_kokoro.yaml       # 16GB 单卡默认配置
│   ├── phase1_2.9b_cosyvoice.yaml    # 24GB 高品质配置
│   └── phase2_l2_sensevoice.yaml     # Phase 2 原生微调与推理配置
├── docs/
│   └── ARCHITECTURE.md               # 本架构设计文档
├── src/
│   └── rwkv_duplex/
│       ├── protocol/
│       │   ├── timeslice.py          # 训练与推理共享的 Time-Slice 格式与控制 Token 定义
│       │   └── events.py             # 内部异步事件与 DataChannel JSON 协议
│       ├── core/
│       │   ├── rwkv_backend.py       # RWKV-7 推理抽象 (CUDA / rwkv-fla 适配器)
│       │   ├── state_ring_buffer.py  # Pinned RAM 环形状态快照队列与毫秒级回滚
│       │   ├── pid_gate.py           # 静音门控状态冻结 (Skip-Step) 模块
│       │   ├── fsm.py                # 全双工 Turn-Taking 状态机
│       │   ├── arbitrator.py         # Phase 1 轻量仲裁 / Phase 2 原生控制 Token 仲裁
│       │   └── orchestrator.py       # 全双工总编排器 (级联取消 + 播放进度对齐)
│       ├── perception/
│       │   ├── vad.py                # Silero VAD + Pre-roll 环形缓冲
│       │   ├── asr_sherpa.py         # Phase 1 流式 Zipformer ASR
│       │   └── audio_encoder.py      # Phase 2 SenseVoice/Whisper 连续编码器 + CausalProjector
│       ├── speech/
│       │   ├── text_chunker.py       # 首句激进 + 后续语义流式分句器
│       │   ├── tts_base.py           # 流式 TTS 统一接口
│       │   ├── tts_kokoro.py         # Kokoro-82M-zh 适配器
│       │   └── tts_cosyvoice.py      # CosyVoice2-0.5B 适配器
│       ├── server/
│       │   ├── app.py                # FastAPI 信令入口与静态页面托管
│       │   └── webrtc_session.py     # aiortc PeerConnection / 可中断 AudioTrack / DataChannel
│       └── training/                 # Phase 2 专属：数据合成与三阶段微调
│           ├── synth_duplex_data.py  # 双轨重叠/抢话/附和/底噪数据合成管线
│           ├── pid_loss.py           # 静音帧恒等映射正则损失 L_PID
│           └── train_l2.py           # Stage 2.1 ~ 2.3 微调脚本 (rwkv-fla)
├── web/                              # 浏览器 WebRTC 客户端 + 调试可视化台
│   ├── index.html
│   ├── app.js
│   └── styles.css
├── tests/
│   ├── test_state_rollback.py        # 状态快照克隆安全与精确回滚单测
│   ├── test_pid_silence.py           # 60s/300s 静音空转记忆保持对比实验
│   └── test_timeslice_consistency.py # 训练与推理格式 100% 一致性测试
└── pyproject.toml
```

### 7.2 核心 Python 接口契约

为保证 Phase 1 到 Phase 2 的平滑演进，三个底层核心契约在项目启动时即锁定：

```python
from dataclasses import dataclass
from typing import Protocol, Sequence
import torch

@dataclass(frozen=True)
class StateSnapshotMeta:
    snapshot_id: int
    turn_id: int
    token_count: int
    committed_text: str
    start_pts_ms: float | None = None
    end_pts_ms: float | None = None

class RWKVStateHandle:
    """封装单次推理的 RWKV-7 状态张量，强制隔离 in-place 写入风险。"""
    att_x_prev: torch.Tensor   # [L, C] BF16
    ffn_x_prev: torch.Tensor   # [L, C] BF16
    wkv_state: torch.Tensor    # [L, H, 64, 64] FP32

class RWKVBackend(Protocol):
    def alloc_state(self) -> RWKVStateHandle: ...
    def forward_tokens(
        self, token_ids: Sequence[int], state: RWKVStateHandle
    ) -> torch.Tensor:
        """Phase 1 & 2 文本/控制 Token 前向，返回末尾 logits [V]。"""
        ...
    def forward_embeds(
        self, embeds: torch.Tensor, state: RWKVStateHandle
    ) -> torch.Tensor:
        """Phase 2 连续音频特征前向，embeds 形状 [T, C]，返回末尾 logits [V]。"""
        ...

class StateRingBuffer(Protocol):
    def capture(self, state: RWKVStateHandle, meta: StateSnapshotMeta) -> int:
        """深拷贝并异步 DMA 至 Pinned CPU RAM，返回 snapshot_id。"""
        ...
    def bind_audio_pts(self, snapshot_id: int, start_pts_ms: float, end_pts_ms: float) -> None:
        """由 OutboundAudioTrack 回填实际播放时间区间。"""
        ...
    def rollback_to_pts(self, played_ms: float, target_state: RWKVStateHandle) -> StateSnapshotMeta:
        """定位已播出的最后合法快照并原子恢复至 target_state。"""
        ...
```

---

## 8. 评测基准与分阶段实施里程碑

### 8.1 核心评测与回归套件

1. **PID 静音退化基准测试（`tests/test_pid_silence.py`）**：
   - 在对话开头注入 5 组随机数字/事实（Needle-in-Voice），随后插入 30s / 60s / 300s 模拟静音（分别对比“无门控喂入占位符”、“开启工程 State Freeze”、“Phase 2 + $\mathcal{L}_{\text{PID}}$ 底噪穿透”三种模式），评测事实召回准确率。
2. **State Rollback 精确度回归（`tests/test_state_rollback.py`）**：
   - 模拟播放至第 $k$ 字被抢话打断后，向模型追问“你刚才说到哪里停下了？”与新问题，验证模型不会泄漏第 $k+1$ 字之后的未播出内容，且状态张量与“只喂入前 $k$ 字的基线状态”完全数值一致（`max_abs_diff == 0`）。
3. **全双工对话自动仿真评测（离线双工压测）**：
   - 使用固定测试音频集（含正常轮换、中途抢话、附和、多人背景噪声）自动回放，统计 TTFA (P50/P95)、Barge-in 响应耗时、附和误打断率与 30 分钟连续压测显存曲线。

### 8.2 实施里程碑（Milestones）

| 里程碑 | 核心目标 | 关键交付物 | 验收标准 |
| :--- | :--- | :--- | :--- |
| **M1：RWKV-7 状态基座与离线仿真** | 打通 RWKV-7 1.5B/2.9B 推理、`StateRingBuffer` 与 `PIDGate` | `rwkv_backend.py`、`state_ring_buffer.py`、`pid_gate.py` 及自动化测试集 | 单次快照/回滚 < 2ms；回滚状态 `max_abs_diff == 0`；60s 静音事实召回率 100% |
| **M2：Phase 1 WebRTC 端到端实时全双工 Demo** | 集成 WebRTC (AEC)、Silero VAD、Sherpa-ONNX 流式 ASR、Kokoro 流式 TTS 与调试面板 | 可运行的 FastAPI + `aiortc` 后端与浏览器可视化前端 | 浏览器直连实时通话；TTFA ≤ 350ms；说话中途随时打断无回声死循环，面板可见精准截断回滚 |
| **M3：Phase 2 连续声学接入与数据/微调管线** | 接入 `SenseVoiceSmall` 流式编码器 + `CausalAudioProjector`，完成双工数据合成与三阶段微调 | `audio_encoder.py`、`synth_duplex_data.py`、`train_l2.py`、`pid_loss.py` | 单卡 24GB 跑通 Stage 2.1–2.3；`<incomplete>/<ignore>/<response>` 离线准确率 ≥ 90% |
| **M4：Phase 2 原生 L2 上线与性能闭环** | 无缝替换 Phase 1 前端，完成全双工对比消融评测与长时压测 | L2 模型权重与配置、Phase 1 vs Phase 2 完整评测报告、快慢双脑异步扩展接口 | 附和误打断率 ≤ 5%；TTFA ≤ 280ms；连续 30 分钟通话 VRAM 零增长 |

---

## 9. 未来演进预留（Post-M4）

- **“快慢双脑”异步委派**：在 `orchestrator.py` 预留 `AsyncToolWorker` 钩子，当 RWKV-7 前台识别到搜索/复杂推理/工具调用意图时，立即口头稳场（如“稍等，我帮你查一下”），后台异步调用强模型或外部 Tool，结果返回后作为系统事件安全注入当前状态并在自然停顿处播报。
- **RWKV-8 底座平滑升级**：待 RWKV-8 混合注意力/ROSA 权重成熟后，仅需新增一个 `RWKVBackend` 实现类即可无损提升超长通话精确回忆能力。

---

## 10. 实际落地实现与真卡基线实测（RWKV-Infer4CUDA）

实际工程已将推理后端直接对接本地 **[RWKV-Infer4CUDA](https://github.com/Nice0o0/RWKV-Infer4CUDA)**（通过 `native/rwkv_duplex_bridge.dll` C ABI 直连 `rwkv_infer_core.lib`），无需额外 PyTorch 推理显存开销，并在 **RTX 5070 Ti Laptop GPU（12 GB GDDR7, `sm_120`, CUDA 13.0）+ `rwkv7-g1m-2.9b-w8a16.rwkvq`** 上完成 M1 + M2 全量验证：

| 验证项 | 实测结果 | 备注 |
| :--- | :--- | :--- |
| **模型权重显存（2.9B W8A16）** | **2,924 MiB**（+ 320 MiB GPU Emb） | 系统整卡已用约 5.0 GB / 12.2 GB，剩余 > 7.2 GB VRAM |
| **单步 Decode 速度 (`RWKV_CUDA_GRAPH=1`)** | **5.84 ms/tok（171.1 tok/s）** | 远超实时语音播报速率，首句 6 tok 仅 ~35ms |
| **Pinned CPU RAM Ring Buffer 槽位大小** | **10.81 MB / slot**（FP16 WKV） | 64 槽位全驻留主机页锁定内存，GPU 额外显存为 0 |
| **State Snapshot / Rollback DMA 耗时** | Capture **0.82 ms** / Restore **0.89–1.06 ms** | 立即回滚 logits 差值严格 **`0.0`（逐比特无损）** |
| **60 秒静音 PID 记忆保持测试** | 跳过 3,000 静音帧，安全码 `847291` **100% 精准召回** | 无门控 60s 占位空转导致 logits 漂移高达 `5.914` |
| **Phase 2 `forward_embeds_f16` 对齐** | `argmax` 100% 一致，`max_abs_err = 0.031` | 已为后续 SenseVoice/Whisper 连续声学特征接入打通零拷贝通路 |
| **端到端全双工打断与附和实测** | 附和“嗯，对”不断播；Barge-in `0.89ms` 回滚至已播截断点并无缝续答 | 全部 14 项 `pytest` 测试通过 |

---

## 11. Phase 2 L2 实训落地、零 PyTorch 部署与 L2-Hybrid 双状态架构

基于上述基座，项目已完整落地 Phase 2 L2 训练与本地零 PyTorch 推理闭环（详见 [docs/PHASE2_L2_GUIDE.md](PHASE2_L2_GUIDE.md)）：

### 11.1 40h SmoothConv 三阶段云端微调（Colab L4）
- **底座模型**：`rwkv7-g1n-2.9b-20261212-ctx65536`（`L=32, C=2560, V=65536`），复用预留词表尾部 6 个控制 Token（`65530..65535`：`AUDIO_START`、`AUDIO_END`、`INCOMPLETE`、`IGNORE`、`RESPONSE`、`INTERRUPTED`）及 `EOT=0`。
- **数据集与预处理（`prepare_smoothconv.py`）**：500 条真实双声道中文对话（`qualialabsAI/SmoothConv`，`19.66h` 立体声 × 双视角 = **`39.32h`**，切分为 `3,435` 训练 / `180` 验证窗口），采用 1.80s 严格因果左窗口（zero lookahead）提取冻结 `SenseVoiceSmall` 512d 声学特征。
- **关键训练稳定化策略（`train_l2.py`）**：
  - 类别均衡交叉熵权重（`IGNORE=2.0, INCOMPLETE=2.5, RESPONSE=6.0, INTERRUPTED=8.0, EOT=2.0`），缓解对话中长段 `<|incomplete|>` 类别偏斜；
  - `emb.weight` / `head.weight` 仅对控制行 `65530..65535` 启用梯度并设置 `weight_decay=0.0`，确保 `0..65529` 原始文本词表零漂移；
  - Stage 2.3 引入 `L_PID` 静音状态恒等正则（`0.1302 → 0.1181`），最终验证集 `val_loss=1.5580`、`ctrl3_overall=90.3%`（`<|incomplete|> 96.7%`, `<|ignore|> 88.9%`, `<|response|> 70.1%`, `<|interrupted|> 82.7%`）。

### 11.2 零 PyTorch 本地合并、W8A16 量化与推理前端
- **紧凑增量合并（`scripts/merge_l2_delta_to_pth.py`）**：云端仅回传 `90.25 MB` 的 `l2_delta.npz`（192 个 LoRA 矩阵 + 6 个控制 Token 嵌入/输出行），本地纯 NumPy Memmap 直接合并进原始 BlinkDL 单共享存储 `.pth`，与云端 PyTorch 合并权重逐张量校验误差 **`max_mean_err = 7.35e-10`、`max_std_err = 8.85e-09`**，再经 `rwkv_quantize.exe --format w8a16` 量化为 `2.99 GB` `.rwkvq`。
- **零 PyTorch 本地音频前端（`perception/audio_encoder.py`）**：
  - `KaldiLfrFrontend`（纯 NumPy 80-mel + LFR(7,6) + CMVN，与 FunASR 余弦相似度 `0.9981`）
  - INT8 量化 `sensevoice_encoder.onnx`（`214.48 MB`，与 FP32 余弦相似度 `0.9878`）
  - `NumpyCausalAudioProjector`（`32.03 MB`，与 PyTorch 最大绝对误差 `5.9e-5`）
  - `SenseVoiceCtcDecoder`（`25.33 MB` `sensevoice_ctc.npz`，经 HTTP Range 从官方权重提取，复用同一 ONNX 编码器实现 70–145ms 本地离线中文/英文带标点 ASR）。

### 11.3 L2-Hybrid 双状态全双工融合架构
针对 40h 纯闲聊数据在开放域语义长答上的客观数据量边界，本地运行时在 `L2-Pure` 之外默认提供 **L2-Hybrid** 模式：
- 在**同一份 2.9B W8A16 权重**上仅额外分配 1 个 `10.81 MB` 控制状态 `_l2_ctrl_state`：
  - `_l2_ctrl_state` 专注执行训练好的 360ms 原生控制流（`<|incomplete|> / <|ignore|> / <|response|>`），单时间片耗时 **100–103 ms / 360 ms 预算**（3.5× 实时余量），未见真实双声道音频 3 分类控制准确率 **85.4%**（`<|incomplete|> 99.0%`）；
  - 主状态 `_state` 承接本地 `SenseVoiceSmall` CTC 转写文本与完整 2.9B 中文对话能力，并配合 `StateRingBuffer` 实现播放进度对齐的 **< 1 ms** 打断回滚与附和免疫；
  - 实测 RTX 5070 Ti 端到端多轮真实语音对话 `TTFA = 80.7 – 89.2 ms`，静音期 `0` 误触发，`L_PID` 21.6 秒连续静音后随机验证码 `936418` 依然 100% 召回，全部 21 项单元测试通过。

