# RWKV-SpeechChat × `RWKV-LM-V7-CUDA` × `rwkv_lightning_cuda` 融合架构与下一步实施路线图

> **内部协作文档**（面向 `w1c2j3` 与 `Alic-Li`）  
> 目标：把 **大规模多卡全参数训练底座 (`Alic-Li/RWKV-LM-V7-CUDA`)**、**低延迟推理内核 (`Alic-Li/rwkv_lightning_cuda`)** 与 **上层非纯 C++ 实时语音服务层（Python / Rust）** 融合成一套可真正训出高质量中英全双工语音对话、且易于工程落地的系统。

---

## 1. 当前版本诊断：为什么实测会出现「噗滋噗滋」与乱吐英文碎片？

通过端到端实测与逐行代码核查，定位出 4 个根因（前 3 个推理侧工程问题已先修复，核心效果突破取决于第 4 项规模化训练升级）：

| # | 问题根因 | 代码位置 | 状态与解决方式 |
| :--- | :--- | :--- | :--- |
| **1** | **Talker 状态机误重置（最直接的“噗滋”脉冲源）**：词级对齐数据在发言轮次中（`<\|agent_bos\|>` 到 `<\|agent_eos\|>` 之间）用 `<\|duplex_sil\|>` 填充发音时长，但旧版 `LightningRwkvMimiTalker::step` 一遇到单个 `<\|duplex_sil\|>` 就淡出并硬清零 Talker/Mimi 因果缓存，把连续语音切成 80 ms 脉冲 | `cpp/src/rwkv_mimi_talker.cu` | **已修复**：改为有状态 Turn 状态机，发言轮次内跨越 `<\|duplex_sil\|>` 持续解码，仅在 `<\|agent_eos\|>` 或超过 `max_in_turn_sil_frames`（默认 16 帧 = 1.28s）时才淡出并重置 |
| **2** | **Talker 训推条件不匹配**：旧版 `make_talker_sample_from_duplex()` 训练时 `thinker_hidden_fp16` 全为 0，导致 `w_proj` 从未在真实 Thinker 隐状态上训练过，而推理时却喂了非零 2.9B `d_hidden_out`（注入随机噪声） | `cpp/src/talker_depth_trainer.cu`、`cpp/src/rwkv_mimi_talker.cu` | **推理临时兜底已加**（`--talker-ignore-thinker-hidden`）；**根治**：在 Stage-3 训练前/训练中提取并灌入真实 `Thinker d_hidden_out` |
| **3** | **Talker Depth Head 贪心 `argmax` 塌缩 + `smoke` 严重欠训练**：Mimi 8×2048 声学码本在贪心 argmax 下易塌缩成高频重复码（实测过零率 `zcr=0.151`，为人声 `0.037` 的 4 倍） | `cpp/src/rwkv_mimi_talker.cu` | **已加入** `--talker-temp` + `--talker-top-k` 采样（默认 `0.8 / 250`）；**根治**：用 `RWKV-LM-V7-CUDA` 全参数充分训练 Talker + Depth Head |
| **4** | **数据量与训练容量不足**：当前 `thinker_2_9b_dailytalk_full.pth` 跳过了 Stage-1 双语 ASR 对齐，仅用 ~20h 纯英文 DailyTalk 训了单卡 `batch=1` MiSS (`r=16`)；`talker_0_1b_dailytalk_smoke.pth` 仅跑了冒烟步数 | `cpp/tools/duplex_train_cli.cpp`、`duplex_talker_train_cli.cpp` | **核心下一步**：融合 `Alic-Li/RWKV-LM-V7-CUDA` 实现多卡大 Batch 全参训练，严格按 Stage-1 $\rightarrow$ Stage-2 $\rightarrow$ Stage-3 推进 |

---

## 2. 总体融合架构（三层解耦，告别纯 C++ 写业务）

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  Layer 3: 实时语音业务与实验编排层（Python 或 Rust `rwkv-rs` — 零纯 C++ 业务） │
│  - WebRTC / LiveKit 音频接入 + 真 WebRTC AEC3                               │
│  - 多路会话调度、Tool Calling (MCP/HTTP)、采样调优、WandB/自动化评测          │
└───────────────────────────────┬───────────────────────────────┬────────────┘
                                │ (In-Process nanobind / C-ABI) │ (Launcher / Data Pipeline)
                                ▼                               ▼
┌──────────────────────────────────────────┐   ┌──────────────────────────────────────────┐
│  Layer 2A: 推理内核层 (T=1 极速低显存)      │   │  Layer 2B: 大规模训练层 (多卡全参 BF16)    │
│  `Alic-Li/rwkv_lightning_cuda`           │   │  `Alic-Li/RWKV-LM-V7-CUDA`               │
│  - 复用 `feat/multimodal-embed-forward`  │   │  - 复用 `cuda/rwkv7_training_ops.hpp`     │
│  - 离线合并 MiSS / 直接加载全参权重        │   │    & `hip/rwkv7_training_ops.hpp`        │
│  - W8A16 + Unfolded LN0 + `d_hidden_out` │   │  - 多卡 NCCL / AMD MI250 RCCL + 激活重算  │
│  - Mimi Codec + Talker + Depth (22ms/f)  │   │  - 接入我们的 AudioAdapter / Fusion /     │
│  - 暴露极薄 C-ABI / Python `nanobind`    │   │    Weighted CE / 4L SwiGLU Depth Head    │
└──────────────────────────────────────────┘   └──────────────────────────────────────────┘
```

### 为什么这样融合最稳？
1. **训推彻底各司其职**：
   * `RWKV-LM-V7-CUDA` 专注**多卡高吞吐全参数 BF16 训练**（同时吃透 NVIDIA H100/Blackwell 与低成本 AMD MI250/MI300 集群）。
   * `rwkv_lightning_cuda` 专注 **`T=1` 12.5 Hz 极速单步推理**（W8A16 仅 ~6.2 GiB 显存、~25 ms/帧）。
   * 只要全参训练（或离线合并 MiSS 后）导出标准 `.pth`，推理端甚至**不再需要复杂的动态 PEFT 运行时**。
2. **业务层彻底脱离纯 C++**：
   * 只把推理核心包成 1 个极薄的 C-ABI / `nanobind` 共享库（5 个函数：`load`, `create_session`, `step_frame`, `reset_session`, `set_sampling`）。
   * WebRTC、AEC3、工具调用、多路网关、可视化评测全交给 **Python** 或你们自己的 **Rust (`rwkv-rs`)**。

---

## 3. 融合 `Alic-Li/RWKV-LM-V7-CUDA` 的精确代码改造清单

### 3.1 仓库集成方式
将 `Alic-Li/RWKV-LM-V7-CUDA` 以 CMake 子模块/外部目录引入（`-DRWKV_V7_TRAIN_DIR=...`），直接链接其独立的算子静态库：
* NVIDIA：`cuda/rwkv7_training_ops.hpp`（含 `wkv_forward_v3 / wkv_backward_v3`、`mix6`、`key_prepare`、`norm_gate`、`cmix`、`head_loss`）
* AMD ROCm：`hip/rwkv7_training_ops.hpp`（对应 9 个 `.hip` 算子）

### 3.2 对 `RWKV-LM-V7-CUDA` 需做的 3 处最小侵入扩展（建议与 Alic 协同合入或放 `duplex_pretrain/`）

#### 扩展 A：支持连续多模态输入 `accumulate_from_embed(...)`
当前 `pretrain/model.hpp` 中的 `MicroBatch` 仅支持离散 `input`（`token_id`）经 `embedding -> ln0` 进入 Layer 0。
* **改动**：在 `rwkv::Model` 中新增可选的连续前向/反向入口：
  ```cpp
  // 外部已完成 AudioAdapter + ModalityFusion + Unfolded LN0 得到 BF16 x0 [B*T, C]
  // 反向时把 dx0 [B*T, C] 写回给调用方，用于回传 AudioAdapter / alpha,beta,gamma / emb_raw
  void accumulate_from_embed(
      const __nv_bfloat16* d_x0_bt_c,
      const MicroBatch& batch_meta,     // active_rows, labels, frame_weights
      std::size_t total_targets,
      __nv_bfloat16* d_dx0_bt_c_out     // 可选：反传给模态融合层的梯度
  );
  ```
* **复用现有算子**：我们已写好并通过 GradCheck 的 [duplex_train_ops.cu](file:///home/chase/GitHub/RWKV-SpeechChat/cpp/cuda/duplex_train_ops.cu)（`AudioAdapter` + `ModalityFusion` + `Unfolded LN0` 前反向）直接对接 `d_x0` 与 `d_dx0`！

#### 扩展 B：全双工帧加权 Cross-Entropy（防静音坍缩）+ 可选 `tool_head`
当前 `cuda/rwkv7_head_l2wrap_ce_bf16_v4.cu` 的 `head_loss` 对每个有效 token 等权（`inv_tokens`）。
* **改动**：增加 `const float* token_weights` 参数（为 `nullptr` 时退化为原等权逻辑，100% 兼容文本预训练）：
  * `<|duplex_sil|>`：权重 `0.15`
  * 普通发言文本 token：权重 `1.0`
  * 轮次边界 `<|agent_bos|>` / `<|agent_eos|>`：权重 `2.0 ~ 5.0`

#### 扩展 C：Stage-3 全参数 Talker + 4L SwiGLU Depth Head 联合训练
* **初始化**：直接用 `rwkv7_init`（或 `rwkv7-g1d-0.1b` / `0.4b` 权重）做 Talker 底座，**全参数微调**（不再只用 MiSS）。
* **真实 Thinker 隐状态对齐（根治 Bug #2）**：
  * 新增离线的 `duplex_extract_hidden` 工具（或在线冻结 Thinker 前向）：用训好的 Stage-2 Thinker 跑一遍 `.duplex` 分片，把每帧 post-`ln_out` 的 `d_hidden_out [T, D_thinker]`（FP16）写入分片缓存。
  * Stage-3 Talker 训练器读取真实 `thinker_hidden_fp16`，将 `rwkv::Model` 暴露的 `d_hidden_out` 接上我们已有的 [talker_depth_train_ops.cu](file:///home/chase/GitHub/RWKV-SpeechChat/cpp/cuda/talker_depth_train_ops.cu) 4L SwiGLU Depth Head（联合反传 `w_proj`、`acoustic_emb`、Talker 全部 12 层、Depth Head 4 层 + 8 个 2048 码本头）。

---

## 4. 推理端极薄封装设计（给 Python / `rwkv-rs` 调用）

将现有 `duplex_core` 的推理链路收口为单一 C-ABI 头文件 `duplex_c_api.h`（可同时被 Python `ctypes`/`nanobind` 与 Rust `bindgen` 零拷贝调用）：

```c
typedef struct DuplexEngine DuplexEngine;

typedef struct {
    const char* mimi_path;
    const char* thinker_path;
    const char* thinker_ckpt_path;   // 全参导出后可为空
    const char* talker_path;
    const char* talker_ckpt_path;
    const char* vocab_path;
    float text_temp, text_top_p, text_rep_penalty;
    float code_temp;
    int   code_top_k;
    int   max_in_turn_sil_frames;
} DuplexInitConfig;

typedef struct {
    int32_t text_token;
    int32_t tool_token;
    float   latency_ms;
    uint8_t is_silent;
    uint8_t trigger_fade_out;
    char    text_utf8[64];
} DuplexStepMeta;

DuplexEngine* duplex_create(const DuplexInitConfig* cfg);
void          duplex_destroy(DuplexEngine* eng);
void          duplex_reset(DuplexEngine* eng);
int           duplex_step_80ms(
    DuplexEngine* eng,
    const float*  in_pcm_1280_16k,   // 16kHz 80ms
    float*        out_pcm_1920_24k,  // 24kHz 80ms
    DuplexStepMeta* meta_out
);
```

> **开发效率收益**：一旦这 4 个 C 函数封好，后续所有 WebRTC（LiveKit / Pipecat / `webrtc-rs`）、真实 AEC3、多路会话管理、Tool Calling 插件、前端页面全部在 Python/Rust 里迭代，**再也不用为业务改一行 C++/CUDA**。

---

## 5. 分阶段执行计划（从“噗滋”到真正能聊的清晰全双工语音）

### Milestone 1（本周 · 1–2 天）：打通「真实清晰发声」最小闭环
1. **验证 Talker 完整训练（先出清晰人声）**：
   * 在现有 `dt_full_0..3.duplex`（DailyTalk 2,541 条对话）上，用 `duplex_talker_train_cli` 跑足步数（先跑 12k–24k steps，而非此前的 smoke 步数），并同步补上 **Thinker 真实 `d_hidden_out` 特征提取**，验证 `val2450` 输出从“滋滋声”变成**清晰可懂的人声**。
2. **同步接入 `RWKV-LM-V7-CUDA` 算子库**：
   * 和 Alic 对齐 `accumulate_from_embed` 与 `token_weights` 接口签名，在单机多卡 / MI250 上跑通多卡全参 Stage-1/2/3 训练基准。

### Milestone 2（服务器阶段）：大规模中文数据 + 「多说话人输入 / 单一精品音色输出」正式训练

> **核心数据原则（Moshi / VoiceChat 同款关键设计）**：
> * **User 声道（听觉输入）**：必须保持**大规模真实多说话人、多口音、多环境**，确保 Thinker 听懂任意用户。
> * **Agent 声道（Talker 发声目标）**：必须统一为**单一固定精品音色**！如果不统一音色，无说话人条件的 0.1B/0.4B Talker 会在男女老少不同音色间平均化/漂移，极难收敛出清晰自然的人声。

1. **Stage-1 大规模中文 ASR 听觉预对齐（目标 500–1,000+ 小时）**：
   * **免申请直接下载**：`yuekai/aishell`（AISHELL-1，178h）、`EaseZh/magicdata_ramc`（180h 自然手机口语）。
   * **点同意秒批（`gated=auto`）**：`Wenetspeech4TTS/WenetSpeech4TTS`（数千小时清洗中文）、`amphion/Emilia-Dataset`（大规模中英自然口语）。
   * 用融合 `RWKV-LM-V7-CUDA` 的多卡全参训练器训 `AudioAdapter + Thinker`，验收指标：真实中文麦克风听觉转写准确。
2. **Stage-2 & Stage-3 大规模中文全双工对话 + 单一音色 Agent 管线（目标 200–2,000 小时）**：
   * **对话底座**：`qualialabsAI/SmoothConv`（100h 人工精标中文多通道全双工）+ 其 2,000 小时姐妹集 **`qualialabsAI/DuplexConv`** + `BAAI/RealTalk-CN`（150h 中文多轮口语对话）。
   * **Agent 声道统一单一音色（两种方案互补）**：
     * **首选（保留 100% 真实韵律与帧级打断对齐）**：用开源 **Voice Conversion（如 Seed-VC）**，选定 1 条高质量中文目标音色参考音频，将双声道对话中 **Agent 声道** 批量转换为同一固定音色（完整保留原说话人的停顿、语速、笑声、打断节奏，无需重新对齐时间戳），**User 声道保持原真实多说话人录音不变**。
     * **补充（纯净高质量问答对话）**：用 **CosyVoice2 / F5-TTS / Fish-Speech** 固定同一参考音色，基于大规模中文多轮对话文本合成高清晰 Agent 声道，与真实/多样化 User 声道拼装为 12.5 Hz 双声道样本。
   * **Stage-3 全参数单一音色 Talker（0.4B 推荐）+ 4L Depth Head**：
     * 基于 Stage-2 Thinker 的真实 `d_hidden_out`，在单一固定音色的数百小时 Agent 声道上做多卡全参训练，配 `code_temp=0.8, top_k=250`，验收指标：固定精品音色、吐字清晰自然、打断 20 ms 平滑淡出。

### Milestone 3（第 3 周）：产品化实时推理服务
1. 封装 `duplex_c_api.h` + Python `nanobind` / Rust FFI 绑定。
2. 用 **LiveKit / Pipecat (Python)** 或 **`rwkv-rs` + `webrtc-rs` (Rust)** 接管 WebRTC 音视频流、真实 AEC3 与并发会话，替代当前的临时测试脚本 `scripts/live_win_audio_demo.py`。
