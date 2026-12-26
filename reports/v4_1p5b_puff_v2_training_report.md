# RWKV-Duplex 1.5B Puff v2（W8A16）训练说明、参数清单与复现配置

- **发布权重**：[`RWKV-Agent-Lab/RWKV-Duplex-OpenSource`](https://huggingface.co/RWKV-Agent-Lab/RWKV-Duplex-OpenSource)（`models/puff_1p5b/`）
- **核心训练/推理底座**：纯 C++/HIP/CUDA（**0% PyTorch** 核心训练与推理、**0% CTC ASR**），直接构建于本仓库锁定的子模块 `rwkv-lightning-v1.8.20`（[`Alic-Li/rwkv_lightning_cuda`](https://github.com/Alic-Li/rwkv_lightning_cuda) `@ 017f35e`）的 BF16 训练引擎（`rwkv_bf16_training` / `rwkv_nora_tune_dp`）与 W8A16 量化运行时之上。
- **2.9B 基线对照报告**：参见 [v4_zero_asr_report.md](v4_zero_asr_report.md)（`RWKV-7 2.9B DSH-ZH v3` FP16 基线）。

---

## 1. 一页结论：训练范式与各分支可训练参数总览

> **关于监督学习 vs. 强化学习（SFT vs. RL）的明确结论**：
> **Duplex 1.5B Puff v2 的全部三个阶段（Stage 1 文本/人设底座、Stage 2 `S_content` 内容分支 B1/B2、Stage 3 `S_ctrl` 控制分支）均 100% 采用监督学习（下一 token 交叉熵 / 5 类全双工动作加权交叉熵）；全流程未使用任何强化学习（RL / GRPO / PPO / RLVR）奖励。**

| 阶段 / 分支 | 训练入口（Lightning CUDA/HIP） | 监督目标（0% RL） | 冻结参数 | 实际训练参数（精确张量与参数量） | 产出与合模流向 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 1：1.5B 对话/工具主干** (`stage1_ortho_tier2_r64`) | `rwkv_nora_tune_dp`（8× MI250，BF16） | 纯监督 SFT（多轮中文口语与 DSH 联网工具轨迹，next-token CE） | 1.5B G1n 其余主干权重（`emb`、`head`、各层 `ln1/ln2` 等） | 1. **Ortho-LoRA（NoRA）`r=64, α=64`**（`targets=all`，24L × 6 线性投影 = `144` 矩阵 / `288` 个 `(B,A)` 张量，**`56,623,104` 参数**）<br>2. **Tier-2 RWKV-7 原生记忆控制补丁**（`native_vecs=all, native_gates=av`：`w0/a0/v0/k_k/k_a/r_k/x_*/ln_x/a1/a2/v1/v2`，`453` 张量，**`16,201,728` 参数**） | 离线无损合模（`rwkv_peft_weight_merge` + `.patch.pth`）→ `rwkv7-g1n-1.5b-puff-v1-merged.pth` |
| **Stage 2-B1：`S_content` 听觉对齐** (`stage2_b1_h3072`) | [duplex_train_content.cpp](../cpp_v4/train/duplex_train_content.cpp)（单卡 BF16） | 纯监督 SFT（AISHELL-1 + SmoothConv 音频直输听写，next-token CE） | `puff-v1-merged.pth` **100% 冻结**（`miss_rank=0`） + SenseVoice 编码器冻结 | 仅训练 FP32 **`ContentAudioProjector`**（`stack_k=2`, `1024→3072→2048` + `aud_bos/aud_eos`，`6` 张量，**`9,446,400` 参数 / `36.0 MiB`**） | 产出 B1 初始投影器 `stage2_b1_h3072/content_proj_best.pth`（`val_ce=0.1783, ppl=1.195`） |
| **Stage 2-B2：`S_content` 多轮对话与工具联调** (`stage2_b2_h3072_ortho16`) | [duplex_train_content.cpp](../cpp_v4/train/duplex_train_content.cpp)（单卡 BF16） | 纯监督 SFT（多轮音频对话、情绪标签、联网工具调用 + 听写回放，next-token CE） | `puff-v1-merged.pth` 其余底座权重 + SenseVoice 编码器冻结 | 联合训练两项：<br>1. FP32 **`ContentAudioProjector`**（由 B1 热启，`6` 张量，**`9,446,400` 参数**）<br>2. **Ortho-LoRA（NoRA）`r=16, α=16`**（`targets=all`，`144` 矩阵 / `288` 个 `(B,A)` 张量，**`14,155,776` 参数**） | 1. 导出 **`puff_1p5b/content_proj_best.pth`**<br>2. 将 `content_nora_best.pth` 无损合模回 `puff-v1-merged.pth` → `puff-v2-audio-merged.pth`，再 W8A16 量化 → **`rwkv7-g1n-1.5b-puff-v2-audio-w8a16.rwkvq`** |
| **Stage 3：`S_ctrl` 全双工控制分支** (`stage3_ctrl_frozen_qcompat`) | [duplex_train_ctrl.cpp](../cpp_v4/train/duplex_train_ctrl.cpp)（单卡 BF16 Stateful TBPTT） | 纯监督 5 类时序分类（SmoothConv 双声道 360ms 步进标签：`IDLE / KEEP_LISTENING / TURN_COMPLETE / BACKCHANNEL / BARGE_IN`，加权 CE + `hard_pause_boost=1.50`） | `puff-v1-merged.pth` **100% 冻结**（`miss_rank=0`，**无 `ctrl_miss` / `ctrl_nora` 适配器**，保证与 W8A16 量化共享底座完全兼容） + SenseVoice 冻结 | 仅训练 FP32 **`CtrlBranchModule`**（`audio_adapter` `512→2048→2048` + `emo_evt_proj` `1024→2048` + `prosody_proj` `8→2048` + `agent_state_emb` `5×2048` + `turn_head` `2048→5`，`11` 张量，**`7,385,093` 参数 / `28.2 MiB`**） | 直接导出 **`puff_1p5b/ctrl_adapter_best.pth`**（部署时 `ctrl_miss=""`、`content_miss=""`） |

> **与 2.9B 基线的关键差异**：2.9B 基线在 `S_content` 采用纯冻结底座（仅训 56 MiB 投影器），而在 `S_ctrl` 额外挂载了运行时 `MiSS-r8` 适配器（`ctrl_miss_best.pth`）。1.5B Puff v2 则针对 **8 GB 显存 W8A16 量化部署**做了反向收敛：将 `S_content` B2 的 `Ortho-LoRA r=16` 直接离线合模进主干后再量化为 `.rwkvq`，同时 `S_ctrl` 在 1.5B 上验证冻结底座已匹配/优于外挂 `MiSS/NoRA`，因此生产采用 `stage3_ctrl_frozen_qcompat`（零运行时适配器挂载，W8A16 共享单权重同时驱动 `S_ctrl` 与 `S_content`）。

> **附：独立语音合成模块说明**：配套的 8 角色流式 TTS（`Qwen3-TTS-12Hz-0.6B-Anime8`）由独立的 PyTorch 监督微调脚本 [scripts/train_qwen3_tts_multispeaker.py](../scripts/train_qwen3_tts_multispeaker.py) 训练，不属于 Lightning CUDA/HIP 训练链路。

---

## 2. 权重血统与 SHA-256 校验链

所有中间产物与公开发布权重均通过 SHA-256 严格绑定，且已逐张量数值核验 `rwkv7-g1n-1.5b-puff-v2-audio-merged.pth` 相对 `puff-v1-merged.pth` 仅更新了 24 层 × 6 线性投影共 `144 / 798` 个权重矩阵（与 `v1 + B @ A` 的最大绝对误差 `0.000000e+00`，非目标张量如 `blocks.0.att.w0` 比特一致）。

| 产物 | 角色 | SHA-256 | 对应父底座指纹（`base_fingerprint` / `source_sha256`） |
| :--- | :--- | :--- | :--- |
| `rwkv7-g1n-1.5b-20261212-ctx65536.pth` | 官方公开 RWKV-7 G1n 1.5B 底座（`L=24, C=2048, H=32, V=65536`） | `060aabe067d97bfd085f14f36fb13f23610b6fecee994ab629d4950a4e7789c3` | 官方基模 |
| `rwkv7-g1n-1.5b-puff-v1-merged.pth` | Stage 1 合模后主干（Ortho-LoRA `r=64` + Tier-2 453 张量，`emb_raw_rms=0.006426`） | `dd6c3586f665d3bdca1e68bd48d1a7f138b35c2d140954e842ad2f2c6e834de4` | `060aabe067d97bfd…` |
| `rwkv7-g1n-1.5b-puff-v2-audio-merged.pth` | Stage 2-B2 合模后 BF16 主干（`puff-v1` + `content_nora_best.pth` `r=16`） | `9d74098b129b6e8fa3b62f335b2592e1e21eee17314aa48bb64a6a45bc17d19d` | `dd6c3586f665d3bd…` |
| **`puff_1p5b/rwkv7-g1n-1.5b-puff-v2-audio-w8a16.rwkvq`** | **公开发布 W8A16 量化共享主干（`1.60 GiB`）** | `bd0c3fb694f53fcc869473107df1b4f35630d5912953d2396aca9efe7efc351e` | `source_sha256 = 9d74098b129b6e8f…`（见 `.rwkvq.source.json`） |
| **`puff_1p5b/content_proj_best.pth`** | **公开发布 `S_content` 听觉投影器（`36.0 MiB`）** | `a00304296d70e71f2dfec8225c6c5fae539431f8e7ec43fce8cee56e13391044` | `base_sha256 = dd6c3586f665d3bd…` |
| **`puff_1p5b/ctrl_adapter_best.pth`** | **公开发布 `S_ctrl` 全双工控制模块（`28.2 MiB`）** | `9c4664718f589eeb0862bc9184e6b77291acbbb9362d8376ddd8a59c06877b8f` | `base_sha256 = dd6c3586f665d3bd…` |

> **工程细节说明**：`stage3_ctrl_frozen_qcompat` 是在 `puff-v1-merged.pth`（`dd6c3586…`）上与 Stage 2 并行训练的冻结底座控制模块；线上推理时直接与合模并量化后的 `rwkv7-g1n-1.5b-puff-v2-audio-w8a16.rwkvq` 共享运行（见 [py_duplex/config.py](../py_duplex/config.py) 的 `1.5b-w8a16` Profile，配合实测标定的端点阈值 `--tc-fast 0.48 --tc-confirm 0.26 --min-tc-sil 0.20 --max-pause-timeout 1.25`）。

---

## 3. 各阶段详细配置与实测消融

### 3.1 Stage 1：1.5B 主干多轮对话与工具调用 SFT（`stage1_ortho_tier2_r64`）

- **硬件与引擎**：8× AMD MI250（ROCm HIP），`rwkv_lightning_cuda` 原生分布式训练器 `rwkv_nora_tune_dp`（`dp_world_size=8`, `dp_micro_bsz=4`, `batch_size=32`, `dp_partition=packed_cost_v1`, `dp_bf16_allreduce=true`）。
- **核心超参**（来自实训 `checkpoint.json`）：
  - `method=nora`, `initialization=nora_init`, `lora_init=ortho`, `rank=64`, `alpha=64`, `targets=all`, `nora_fast_bf16=true`
  - `native_vecs=all`, `native_gates=av`（`453` 张量，`16,201,728` 参数）
  - `ctx=16384`, `chunk=2048`, `epochs=3`, `planned_steps=1023`, `warmup_steps=50`, `seed=20261220`
  - `lr=1.6e-4 → 1.5e-5`, `lr_a_mult=1.5`, `adam_eps=1e-10`, `max_grad_norm=1.0`
  - Tier-2 分层学习率倍率：`lr_w0_mult=0.10`, `lr_vec_mult=0.50`, `lr_gate_a_mult=0.25`, `lr_gate_v_mult=0.35`
- **数据与收敛**：`10,888` 条多轮中文口语与联网工具对话轨迹（纯监督 next-token CE，0% RL）；单机 8 卡约 22 分钟完成 3 个 epoch，吞吐 `~31,020 tok/s`，最终 Ortho-LoRA 健康度 `||dA||/||A0||=17.27%`, `BF16_active_A=98.80%`, `||B||=1.0071`, `gB/gA=4.8x`。

### 3.2 Stage 2：`S_content` 内容分支（纯零 ASR 听觉语义与多轮对话，0% RL）

使用纯 C++/HIP/CUDA 训练器 [duplex_train_content.cpp](../cpp_v4/train/duplex_train_content.cpp)（依托 `rwkv_bf16_training` + `rwkv_bf16_nora`），两阶段均采用纯监督 next-token CE 损失：

- **Phase B1（听觉对齐）**：`136,481` 训练样本（14 shards，AISHELL-1 + SmoothConv） / `16,505` 验证样本（3 shards）；`100%` 冻结 `puff-v1-merged.pth`，仅训 `ContentAudioProjector`（`stack_k=2`, `epochs=2`, `accum=2`, `total_opt_steps=8438`, `lr=6.0e-4`）。
- **Phase B2（多轮对话 + 情绪 + 工具 + 回放）**：`4,311` 训练样本（2 shards，含 `S_sys` 627-token 系统状态预填与听写回放） / `163` 验证样本；从 B1 投影器热启动，`lr=2.0e-4`, `accum=4`, `epochs=3`（`807` 步），联合开启 **Ortho-LoRA `r=16` (`targets=all`, `lora_init=ortho`, `lr_a_mult=2.0`, `adam_eps=1e-10`, `nora_fast_bf16=1`)**。

| 实验目录 | 阶段 | Projector `hidden_dim` | 主干可训练适配器 | 训练 / 验证样本 | 有效步数 | 最优 `Val CE` ↓ | 最优 `Val PPL` ↓ | 选用结论 |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `stage2_b1_h2048` | B1 | `2048` | 100% 冻结（`rank=0`） | `136,481 / 16,505` | `8,438` | `0.1799` | `1.1971` | B1 对照 |
| `stage2_b1_h3072` | B1 | `3072` | 100% 冻结（`rank=0`） | `136,481 / 16,505` | `8,438` | **`0.1783`** | **`1.1952`** | **B1 胜出（作为 B2 初始投影器）** |
| `stage2_b2_h2048_frozen` | B2 | `2048` | 100% 冻结（`rank=0`） | `4,311 / 163` | `1,080` | `0.3305` | `1.3917` | 冻结对照 |
| `stage2_b2_h3072_frozen` | B2 | `3072` | 100% 冻结（`rank=0`） | `4,311 / 163` | `1,080` | `0.3306` | `1.3918` | 冻结对照 |
| **`stage2_b2_h3072_ortho16` 🏆** | **B2** | **`3072`** | **Ortho-LoRA `r=16` (`targets=all`, `14.16M`)** | **`4,311 / 163`** | **`807`** | **`0.3006`** | **`1.3506`** | **最终晋级（`Val CE -0.0300`，合模进 `puff-v2-audio`）** |

*注：`stage2_b2_h3072_ortho16` 终态 Ortho-LoRA 健康度 `||dA||/||A0||=7.54%`, `BF16_active_A=97.45%`, `||B||=0.1159`, `gB/gA=27.5x`，`bad_steps=0`，峰值显存 `15.55 GiB`。*

### 3.3 Stage 3：`S_ctrl` 全双工控制分支（纯监督 5 类时序分类，0% RL）

使用纯 C++/HIP/CUDA 训练器 [duplex_train_ctrl.cpp](../cpp_v4/train/duplex_train_ctrl.cpp)（Stateful TBPTT）：
- **数据与监督标签**：`7,158` 条训练序列（`501,065` 步） / `128` 条留出验证序列（`42,634` 步），帧步长 `hop=360 ms`，每步输入 `SenseVoice 24-LFR` 声学与情绪事件特征 + `8` 维因果韵律/VAD/F0 + `5` 态系统上下文，监督目标为 5 类动作加权交叉熵（`hard_pause_boost=1.50`, `asym_tc=0.0`, `logit_adj_tau=0.0`，**0% RL**），`G1` 门禁强制要求 `val_delta_zero >= 0.40` 且 `val_delta_shuf >= 0.40`（验证控制头真正依赖真实声学流而非先验捷径）。

| 实验目录 | `S_ctrl` 主干适配 | 额外主干参数 | Best Ep (Step) | `val_loss` ↓ | `Δzero` ↑ | `Δshuf` ↑ | `macro_active_F1` ↑ | `kl_premature_end` ↓ | `hard_pause_err` ↓ | 选用结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`stage3_ctrl_frozen_qcompat` 🏆** | **100% 冻结（`rank=0`）** | **`0`** | **7 (1717)** | **`0.1756`** | `0.923` | `1.101` | **`0.7011`** | `0.032` | `0.160` | **最终晋级（W8A16 原生兼容、零适配器切换开销）** |
| `stage3_ctrl_miss_r8` | MiSS `r=8` (`att.*`) | `1.57M` | 2 (490) | `0.1877` | `0.985` | `1.236` | `0.6927` | `0.029` | `0.132` | 消融对照 |
| `stage3_ctrl_ortho_r8` | Ortho-LoRA `r=8` (`all`) | `7.08M` | 7 (1716) | `0.1741` | `0.572` | `1.114` | `0.6921` | `0.021` | `0.114` | 消融对照 |
| `stage3_ctrl_ortho_r16` | Ortho-LoRA `r=16` (`all`) | `14.16M` | 5 (1226) | `0.1695` | `0.656` | `0.935` | `0.6852` | `0.025` | `0.117` | 消融对照 |
| `stage3_ctrl_ortho_r8_att` | Ortho-LoRA `r=8` (`att.*`) | `3.15M` | 8 (1963) | `0.1813` | `3.075` | `1.253` | `0.6985` | `0.033` | `0.152` | 消融对照 |
| `stage3_ctrl_ortho_r8_reg` | Ortho-LoRA `r=8` (`all`, reg) | `7.08M` | 5 (1231) | `0.1800` | `0.833` | `1.248` | `0.7114` | `0.035` | `0.168` | 需运行期外挂适配器，放弃 |

`stage3_ctrl_frozen_qcompat` 最优检查点（Epoch 7, `G1=PASS`, 显存 `8.79 GiB`）各类指标：
- `IDLE`: `P=0.982 / R=0.871 / F1=0.923`
- `KEEP_LISTENING`: `P=0.885 / R=0.956 / F1=0.919`
- `BARGE_IN`: `P=0.851 / R=0.973 / F1=0.908`
- `TURN_COMPLETE`: `P=0.494 / R=0.668 / F1=0.568`
- `BACKCHANNEL`: `P=0.465 / R=0.365 / F1=0.409`

---

## 4. 关键复现命令（CUDA / HIP 同源编译）

```bash
# 0. 编译纯 C++/CUDA（AMD MI250 将 CUDA 改为 HIP）全部训练、推理、PEFT 合模与 W8A16 量化目标
cmake -S . -B build -DRWKV_GPU_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 12 --target \
  duplex_extract_ctrl duplex_train_ctrl duplex_extract_content duplex_train_content \
  duplex_v4_cli rwkv_peft_weight_merge rwkv_quantize

# 1. Stage 1（在 rwkv-lightning-v1.8.20 对应构建中运行原生分布式 Ortho-LoRA r=64 + Tier-2 SFT）
#    方法: method=nora, lora_init=ortho, rank=64, alpha=64, targets=all,
#          native_vecs=all, native_gates=av, ctx=16384, chunk=2048,
#          batch=32 (8x micro_bsz=4), epochs=3, lr=1.6e-4 -> 1.5e-5, lr_a_mult=1.5, adam_eps=1e-10
#    完成后用 ./build/rwkv-lightning-v1.8.20/rwkv_peft_weight_merge 合并 adapter-final.pth + .patch.pth -> rwkv7-g1n-1.5b-puff-v1-merged.pth

# 2. Stage 2-B1（冻结 puff-v1 底座，训练 9.45M ContentAudioProjector）
./build/duplex_train_content \
  --model rwkv7-g1n-1.5b-puff-v1-merged.pth \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --train-shards "<b1_train_shards_csv>" \
  --val-shards "<b1_val_shards_csv>" \
  --out-dir runs/puff_1p5b/stage2_b1_h3072 \
  --hidden-dim 3072 --stack-k 2 --batch-size 16 --accum-steps 2 \
  --epochs 2 --lr 6e-4 --miss-rank 0

# 3. Stage 2-B2（导出单一事实来源的三月七系统人设 march7th_sys.txt，热启 B1 投影器 + 联合训练 Ortho-LoRA r=16 targets=all）
python -c "from pathlib import Path; from py_duplex.voices import build_persona_system_prompt; Path('march7th_sys.txt').write_text(build_persona_system_prompt('march7th'), encoding='utf-8')"

./build/duplex_train_content \
  --model rwkv7-g1n-1.5b-puff-v1-merged.pth \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --sys-prompt-file march7th_sys.txt \
  --init-projector runs/puff_1p5b/stage2_b1_h3072/content_proj_best.pth \
  --train-shards "<b2_train_shards_csv>" \
  --val-shards "<b2_val_shards_csv>" \
  --out-dir runs/puff_1p5b/stage2_b2_h3072_ortho16 \
  --hidden-dim 3072 --stack-k 2 --batch-size 4 --accum-steps 4 --max-seq-len 512 \
  --epochs 3 --lr 2e-4 --nora-rank 16 --adapter-targets all \
  --lora-init ortho --lr-a-mult 2.0 --adam-eps 1e-10 --nora-fast-bf16

# 4. 合并 Stage 2-B2 NoRA 适配器并通过 rwkv_quantize 量化目标导出 W8A16 (.rwkvq)
./build/rwkv-lightning-v1.8.20/rwkv_peft_weight_merge --method nora \
  --model rwkv7-g1n-1.5b-puff-v1-merged.pth \
  --adapter runs/puff_1p5b/stage2_b2_h3072_ortho16/content_nora_best.pth \
  --output rwkv7-g1n-1.5b-puff-v2-audio-merged.pth

./build/rwkv-lightning-v1.8.20/rwkv_quantize --format w8a16 \
  rwkv7-g1n-1.5b-puff-v2-audio-merged.pth \
  rwkv7-g1n-1.5b-puff-v2-audio-w8a16.rwkvq

# 5. Stage 3（冻结底座 + 训练 7.39M CtrlBranchModule，纯监督 5 类加权 CE，兼容 W8A16）
./build/duplex_train_ctrl \
  --model rwkv7-g1n-1.5b-puff-v1-merged.pth \
  --train train_360ms.v4ctrl --val val_360ms.v4ctrl \
  --out-dir runs/puff_1p5b/stage3_ctrl_frozen_qcompat \
  --hidden-dim 2048 --miss-rank 0 --epochs 10 --lr 4e-4 \
  --hard-pause-boost 1.5 --asym-tc 0.0 --logit-adj-tau 0.0
```
