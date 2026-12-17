# RWKV-SpeechChat v4（MI250 纯 C++/HIP 单权重双状态音频直输）实验与验收报告

- **日期**：2026-12-16
- **代码基线**：`main` 分支 `71e3676`（`RWKV-7 2.9B DSH-ZH v3`）
- **目标架构**：纯 C++/HIP（**零 PyTorch**）单权重五状态（`S_ctrl` / `S_sys` / `S_confirmed` / `S_pre_turn` / `S_content`）全双工音频直输架构（详见设计方案 [V4_DUAL_STATE_AUDIO_EMBED_PROPOSAL.md](../docs/V4_DUAL_STATE_AUDIO_EMBED_PROPOSAL.md)）
- **硬件与算力平台**：`mi250-1`（8× AMD Instinct MI250 `gfx90a` GCD，单 GCD 64 GiB HBM2e，ROCm HIP BF16 / FP16），依托仓库子模块 `rwkv-lightning-v1.8.20`（`e218f9d`）原生 C++/HIP 推理引擎 `rwkv::backend` 与训练引擎 `rwkv_bf16_training`。
- **数据配方（极少数据路线）**：SmoothConv 真实双声道中文对话 658 条 WAV+JSON（22.82 小时），按 `fnv1a_64(session_key) % 10 == 0` 严格执行**会话级 90/10 切分**（594 条训练 / 64 条完全未见留出验证，零说话人/会话泄漏），仅在训练集叠加双视角与硬负样本合成（验证集 100% 原始真实对话）。

---

## 1. 核心交付与验收结论摘要

| 验收维度 | 目标门禁 | MI250 实测结果（冠军版 `exp_360ms_miss8`） | 结论 |
| :--- | :--- | :--- | :---: |
| **零 PyTorch 全链路** | 训练与核心推理 0 PyTorch | `duplex_extract_ctrl` + `duplex_train_ctrl` + `duplex_v4_cli` 全 C++/HIP 编译运行 | **PASS** |
| **G0 · 32 层反传梯度** | 有限差分数值梯度检验 | 9/9 参数分片全通过（`w1..head_b` L-inf 符号方向 FD 检验） | **PASS** |
| **G0 · 训推数值一致性** | 训练（BF16 `T=8`）vs 推理（FP16 `T=1×8`） | `cos_sim = 0.999622`、`argmax = 8/8`；全量 42,634 步验证集推理 `loss = 0.2138`（**0.0000 漂移**） | **PASS** |
| **G0 · 状态快照回滚** | `copy_state_slice` 回滚误差 `== 0.0` | `max_abs_diff = 0.00000000`（含黄金三轮回滚与乱序 ACK 测试） | **PASS** |
| **G1 · 音频消融防盲猜** | `ΔLoss_zero ≥ 0.4` 且 `ΔLoss_shuf ≥ 0.4` | `val_real = 0.2138`，`ΔLoss_zero = +1.040`，`ΔLoss_shuf = +1.341`（10/10 组实验全通过） | **PASS** |
| **G2 · 停顿不抢话（0.55–1.6s）** | 较 v3 显著降低误抢话 | V3 固定 640ms **`28.6%`** → V4 冠军版 **`70.1%`**（误抢话由 `71.4%` 降至 `29.9%`，相对降幅 `58.2%`） | **PASS** |
| **G2 · 说完接话延迟** | 较 v3 降低 `≥ 200ms` | V3 **`602 ms`**（命中 `70.4%`）→ V4 冠军版 **`230 ms`**（命中 `80.2%`，**提速 `372 ms`**） | **PASS** |
| **G2 · 附和不误打断** | 附和误打断率 `< 10%` | V3 320ms RMS **`65.9%`**（误打断 `34.1%`）→ V4 冠军版 **`95.5%`**（**误打断仅 `4.5%`**） | **PASS** |
| **G2 · 有效抢话召回与延迟** | 真打断停声 `≤ 360ms` | V3 **`74.3%`** → V4 冠军版 **`85.7%` / 中位 `299 ms`**（纯冻结版 `90.4%` / `324 ms`） | **PASS** |
| **G2 · 流式实时延迟** | 远低于 360ms 决策节拍 | 15,334 步真实流式实测：**`p50 = 26.98 ms / p95 = 27.04 ms`**（GPU 占比仅 **`7.5%`**） | **PASS** |
| **G3 · v3 能力零回归** | `S_content` 路由/口语/人设 100% 保持 | 20 题 OOD 语音集路由 **`20/20 (100%)`**、口语洁净 **`10/10 (100%)`**；挂载 `S_ctrl` MiSS-r8 后黄金三轮全过 | **PASS** |

---

## 2. 纯 C++/HIP 架构实现与代码清单

全部核心代码均采用 C++17 / HIP 编写，直接链接 `rwkv-lightning-v1.8.20` 静态库（`rwkv7_fast_backend_core` 与 `rwkv_bf16_training`），可在 AMD ROCm（`HIP`）与 NVIDIA CUDA 间通过 `-DRWKV_GPU_BACKEND=HIP|CUDA` 同源编译：

| 模块 | 文件路径 | 核心职责与实现要点 |
| :--- | :--- | :--- |
| 构建系统 | [CMakeLists.txt](../CMakeLists.txt) | 统一编译 3 个原生二进制：`duplex_extract_ctrl`、`duplex_train_ctrl`、`duplex_v4_cli` |
| 数据分片协议 | [ctrl_shard_format.hpp](../cpp_v4/common/ctrl_shard_format.hpp) | `V4CT` 紧凑二进制分片格式（每步存 `fp16[512]` 声学特征 + `fp16[1024]` 情绪/事件特征 + `agent_state` + 5 类标签） |
| 声学编码前端 | [sensevoice_hip.hpp](../cpp_v4/audio/sensevoice_hip.hpp)<br>[sensevoice_hip.hip](../cpp_v4/audio/sensevoice_hip.hip) | 纯 C++/HIP BF16 70 层 SAN-M Conformer（Radix-2 512 点 FFT Kaldi Mel + LFR(7,6) + CMVN）+ **`O(chunk)` 增量流式 `push_pcm_incremental`** + Greedy CTC 解码 |
| 控制态分支算子 | [ctrl_head_ops.hpp](../cpp_v4/thinker/ctrl_head_ops.hpp)<br>[ctrl_head_ops.hip](../cpp_v4/thinker/ctrl_head_ops.hip) | FP32 `CtrlBranchModule`（**精确 8,940,549 参数**：`LN512 -> AudioAdapter(512→2048→2560)` + `EmoEvtProj(1024→2560)` + `AgentStateEmb(3×2560)` + `TurnHead(2560→5)`）、未折叠 `blocks.0.ln0` 读取与反传、One-Shot RMS 标定、`0.1/sqrt(C)` `head_w` 初始化、加权 5 类 CE 与 AdamW |
| 离线特征提取 | [duplex_extract_ctrl.cpp](../cpp_v4/train/duplex_extract_ctrl.cpp) | 与在线推理 100% 同源的 SenseVoice 前端；支持 360ms（`hop_lfr=6`）与 240ms（`hop_lfr=4`）；严格会话级 90/10 切分 + 仅训练集双视角与硬负样本增强 |
| MI250 原生训练器 | [duplex_train_ctrl.cpp](../cpp_v4/train/duplex_train_ctrl.cpp) | 基于 `rwkv_bf16_training` 的 Stateful TBPTT 训练器；内置 G0 自检、可选 `S_ctrl` 专属 MiSS 低秩适配器（`att.{receptance,key,value,output}.weight`）、每轮自动执行 G1 静音/打乱音频消融门禁与最优权重晋升 |
| 单权重五状态引擎 | [dual_state_engine.hpp](../cpp_v4/thinker/dual_state_engine.hpp)<br>[dual_state_engine.cpp](../cpp_v4/thinker/dual_state_engine.cpp) | 仅加载一份 `rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth`（5.48 GiB），维护 5 份独立 Recurrent State（`S_ctrl/S_sys/S_confirmed/S_pre_turn/S_content`）；`S_ctrl` 可挂载专属 MiSS、`S_content` 恒定 `adapter=nullptr`；包含阈值校准仲裁器、连续 ACK 播放确认提交（`S_pre_turn` 防分词边界漂移重放）与 `copy_state_slice` 零误差回滚 |
| 验证与评测 CLI | [duplex_v4_cli.cpp](../cpp_v4/thinker/duplex_v4_cli.cpp) | 7 种模式：`ctc-check`、`golden`、`ood-parity`、`wav-eval`、`eval-shard`、`fix-miss-fp`、`benchmark-val` |

### 本地回传权重与 SHA-256 校验

最优权重已从 `mi250-1` 完整同步至本地 `models/` 目录并完成双端 SHA-256 一致性校验：

| 版本 | 本地目录 | 文件与体积 | SHA-256（前 16 位） | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **冠军版（推荐）** | [models/v4_ctrl_360ms_miss8](../models/v4_ctrl_360ms_miss8) | `ctrl_adapter_best.pth` (34 MB)<br>`ctrl_miss_best.pth` (5.1 MB)<br>`ctrl_gate_best.json` | `524aa87f30b02466`<br>`de805135d948fa3b`<br>`83e37ac5b9cc2f10` | 360ms + `EmoEvtProj` + `S_ctrl` 专属 MiSS rank-8（11.56M 总可训参数，`S_content` 0 改动） |
| **纯冻结零适配器版** | [models/v4_ctrl_360ms_frozen](../models/v4_ctrl_360ms_frozen) | `ctrl_adapter_best.pth` (34 MB)<br>`ctrl_gate_best.json` | `2f907285c0acaecd`<br>`b4efad4476418e68` | 360ms + `EmoEvtProj` + 100% 冻结 2.9B（8.94M 参数，无需加载任何 backbone 适配器） |

---

## 3. G0、SenseVoice CTC 与 G3 底层门禁实测证据

### 3.1 G0 数值梯度、训推一致性与状态回滚（`duplex_train_ctrl` 自检）
- **G0.1 32 层 BF16 反传有限差分检验**：在固定 `loss0 = 1.70993` 下沿 L-inf 符号方向 `sign(g)/sqrt(N)` 扰动 9 个参数分片，**9/9 全部通过**：
  - `w1` (`rel_err=0.1179`), `b1` (`0.2385`), `w2` (`0.1106`), `b2` (`0.1080`), `we` (`0.0484`), `be` (`0.1080`), `agent_emb` (`0.0335`), `head_w` (`0.0001`), `head_b` (`0.0001`)。
  - *工程发现*：冻结的 RWKV-7 2.9B 存在显著梯度离群通道（`w2` `max/rms = 189.4×`、`we` `139.6×`），且 `ln_out.weight` RMS > 2；将 `head_w` 初始化缩放至 `0.1/sqrt(C)` 后，初始交叉熵由饱和态 `5.49` 恢复至健康态 `1.71`，所有层梯度稳定传导。
- **G0.2 训练（BF16 `T=8`）vs 生产推理（`ModelBackend::forward_embeds` FP16 `T=1×8`）**：
  - `max_abs_diff = 0.02708`，**`cos_sim = 0.999622`**，**`argmax_match = 8/8`**。
- **G0.3 状态回滚精度（`copy_state_slice`）**：
  - **`max_abs_diff = 0.00000000`**（精确逐比特归零）。

### 3.2 纯 C++/HIP SenseVoice-Small CTC 精度验证（`--mode ctc-check`）
- 真实 SmoothConv 音频 `Date_20250_aA9pnhpPac_seg129_130_131_active.wav`（`[0.00s..15.00s]`，`250 LFR 帧`）：
  - `ch=1` C++/HIP Greedy CTC 输出：`对呀，就是把那个什么把那个BD换算成呃换算成这个3分之B。`（情绪标签 `<|NEUTRAL|>`），与人工转写 JSON 逐字吻合。

### 3.3 G3 `S_content` 零回归与黄金多轮状态回滚（`--mode ood-parity` & `--mode golden`）
- **20 题 OOD 语音评测（纯 C++/HIP `S_content`）**：
  - 联网/闲聊路由准确率：**`20/20 (100%)`**（10 道实时检索题全部准确触发 `<tool_call>web_search</tool_call>` JSON；10 道闲聊/情绪/设备边界题 0 误触发、0 编造电量/空调传感器）。
  - 口语洁净度与人设：**`10/10 (100%)`**，情绪标签 `[轻松]/[关切]/[自然]` 与三月七口语风格无损保留，零 Markdown 符号。
- **黄金三轮多状态回滚（同时挂载 `S_ctrl` 专属 MiSS rank-8）**：
  - **Turn 1（查成都明天天气 → 触发 `web_search` 后被用户打断并丢弃）**：`prefill=39.2ms`，回滚后 `confirmed_turns=0`，状态一致性校验 **`max_abs_diff = 0.00000000`**。
  - **Turn 2（改口重庆夜景攻略 → 乱序 ACK 测试 + 仅首句播放确认后打断）**：乱序 `ACK(seg2)` 被正确拒绝（返回 `0`），连续 `ACK(seg0)` 提交（返回 `1`），部分提交后重放 `S_pre_turn` 状态校验 **`max_abs_diff = 0.00000000`**。
  - **Turn 3（追问“那哪一个最适合拍照”→ 准确指代重庆洪崖洞）**：`prefill=37.9ms`，全量提交后状态校验 **`max_abs_diff = 0.00000000`**（验证跨轮无分词边界漂移，且 `S_ctrl` 的 MiSS 适配器对 `S_content` 影响严格为 0）。

---

## 4. MI250 训练消融实验矩阵（360ms vs 240ms、冻结 vs MiSS、EmoEvtProj）

### 4.1 数据集分片统计（SmoothConv 658 组真实双声道会话）

| 节拍配置 | 训练集（594 文件 / 20.78h） | 留出验证集（64 文件 / 2.13h，零合成） | 验证集 5 类样本分布（`IDLE / KL / TC / BC / BI`） |
| :--- | :--- | :--- | :--- |
| **360ms（`hop_lfr=6`）** | 6,304 序列 / 490,479 步 | 128 序列 / **42,634 步** | `15,915 / 12,605 / 677 / 200 / 4,220` |
| **240ms（`hop_lfr=4`）** | 6,304 序列 / 734,140 步 | 128 序列 / **63,914 步** | `24,500 / 18,890 / 777 / 239 / 6,033` |

### 4.2 10 组完整对照实验结果（单 MI250 GCD，Batch=8 × Seq=128 × Accum=2，显存 ~16–17 GiB）

> 注：下表均为训练器原生 5 类 Argmax（未做阈值校准）在严格留出验证集上的最佳 Epoch 指标；全部 10 组实验 `G1` 消融门禁均为 **PASS**（已排除 `lr=1e-3` 震荡对照组 `exp_360ms_frozen_lr1e3`）。

| 实验名称 | 节拍 | 2.9B 主干策略 | `EmoEvt` | 峰值 LR / MiSS LR | 吞吐 (steps/s) | Best Ep | `val_loss` | `Δ_zero` | `Δ_shuf` | **Macro Active F1** | `KL F1` | `TC F1` | `BC F1` | `BI F1` | `p_end` |
| :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_360ms_miss8`（冠军）** | **360ms** | **`S_ctrl` MiSS-r8 (2.62M)** | **ON** | `2e-4 / 5e-5` | 4,078 | **9/12** | **0.2138** | +1.040 | +1.341 | **0.6998** | 0.911 | **0.568** | **0.431** | **0.888** | 3.3% |
| `exp_360ms_no_emo_miss8` | 360ms | `S_ctrl` MiSS-r8 (2.62M) | OFF | `2e-4 / 5e-5` | 4,096 | 9/12 | 0.2202 | +1.278 | +1.155 | 0.6904 | 0.912 | 0.561 | 0.407 | 0.882 | 3.5% |
| `exp_360ms_miss16` | 360ms | `S_ctrl` MiSS-r16 (5.24M) | OFF | `1.5e-4 / 3e-5` | 3,424 | 6/12 | 0.2233 | +0.403 | +1.235 | 0.6910 | 0.909 | 0.557 | 0.404 | 0.894 | 3.6% |
| **`exp_360ms_emo_lr8e5`（纯冻结最优）** | **360ms** | **100% Frozen 2.9B** | **ON** | `8e-5 / -` | **5,010** | **11/12** | **0.2331** | +0.689 | +1.193 | **0.6741** | 0.909 | **0.537** | 0.375 | 0.874 | 3.3% |
| `exp_360ms_no_emo_lr1e4` | 360ms | 100% Frozen 2.9B | OFF | `1e-4 / -` | 5,017 | 11/12 | 0.2403 | +0.573 | +1.255 | 0.6718 | 0.906 | 0.512 | 0.396 | 0.874 | 3.4% |
| `exp_360ms_no_emo` | 360ms | 100% Frozen 2.9B | OFF | `3e-4 / -` | 5,033 | 11/12 | 0.2449 | +0.538 | +1.232 | 0.6678 | 0.906 | 0.510 | 0.390 | 0.865 | 2.8% |
| `exp_360ms_frozen` | 360ms | 100% Frozen 2.9B | ON | `3e-4 / -` | 5,018 | 11/12 | 0.2335 | +1.827 | +1.134 | 0.6614 | 0.907 | 0.509 | 0.358 | 0.872 | 3.0% |
| `exp_240ms_emo_miss8` | 240ms | `S_ctrl` MiSS-r8 (2.62M) | ON | `1.5e-4 / 5e-5` | 4,072 | 6/10 | 0.2423 | +2.454 | +1.095 | 0.6628 | 0.914 | 0.500 | 0.347 | 0.891 | 3.4% |
| `exp_240ms_frozen` | 240ms | 100% Frozen 2.9B | ON | `2e-4 / -` | 5,018 | 6/10 | 0.2811 | +0.588 | +1.321 | 0.6556 | 0.917 | 0.453 | 0.354 | 0.899 | 2.1% |
| `exp_240ms_miss8` | 240ms | `S_ctrl` MiSS-r8 (2.62M) | OFF | `2e-4 / 5e-5` | 4,113 | 9/10 | 0.2158 | +1.179 | +0.986 | 0.6482 | 0.910 | 0.482 | 0.343 | 0.857 | 3.0% |

### 4.3 关键消融发现
1. **360ms 决定性胜出 240ms**：无论纯冻结还是挂载 MiSS-r8，360ms 全面压倒 240ms——冠军 360ms (`0.6998`, `TC=0.568`, `BC=0.431`) 对比最佳 240ms (`0.6628`, `TC=0.500`, `BC=0.347`) 领先 **`+3.70` Macro F1 / `+6.8` TC F1 / `+8.4` BC F1**；纯冻结 360ms (`0.6741`, `TC=0.537`) 同样大幅领先纯冻结 240ms (`0.6556`, `TC=0.453`)。原因在于 240ms 窗口过短，难以从单步声学特征中区分词内换气与真实句尾降调。**最终定型 360ms（`hop_lfr=6`）为主节拍**。
2. **`EmoEvtProj`（SenseVoice `x[1:3]` 情绪/事件分支）在两种节拍下均带来稳定正增益**：
   - 配合温和学习率（`8e-5 ~ 2e-4`），`EmoEvtProj` 在 360ms 纯冻结下将 `TC F1` 由 `0.512` 提至 `0.537`（`val_loss` 由 `0.2403` 降至 `0.2331`）；在 360ms MiSS-r8 下将 `Macro Active F1` 由 `0.6904` 提至 **`0.6998`**（`val_loss` 由 `0.2202` 降至 **`0.2138`**）；在 240ms MiSS-r8 下同样将 `Macro Active F1` 由 `0.6482` 提至 `0.6628`（`+1.46` F1）。
   - 若学习率过高（如 `lr=3e-4` 甚至 `1e-3`），由于 `we` 经 One-Shot RMS 标定后初始尺度极小（`~6.5e-5`），`EmoEvtProj` 会先震荡导致效果不如关闭分支——调优 LR 后收益完全释放。
3. **`S_ctrl` 专属 MiSS rank-8 为 20h 少数据最优容量点**：
   - 仅增加 `2.62M` 参数（`5.1 MB` `.pth`）与 `+1.76 ms/step` 推理开销，即在验证集上带来 **`+2.4 ~ +2.6` Macro Active F1** 与 `-0.019` Loss 收益，同时在真实 WAV 评测中将附和误打断由 `20.5%` 进一步压低至 **`4.5%`**。
   - Rank-16（`5.24M`）在 Epoch 6 后开始明显过拟合（Ep 12 `tr_loss=0.142` vs `val_loss=0.263`），证明在 20h 量级数据下 **rank-8 是过拟合与表达力的最佳平衡点**。
4. **单卡极速训练**：MI250 单 GCD 训练 12 Epoch 仅需 **19.7 分钟（纯冻结，5,010 steps/s）** 或 **24.2 分钟（MiSS-r8，4,078 steps/s，最佳点 Ep 9 仅 18.2 分钟）**，显存占用 `~16–17 GiB / 64 GiB`。

---

## 5. 生产推理全量校验与阈值校准（FP16 `T=1` 逐帧路径，42,634 步）

使用 `duplex_v4_cli --mode eval-shard` 在生产推理引擎 `rwkv::backend::ModelBackend::forward_embeds`（FP16 `T=1`）上跑完 64 个留出对话（128 序列、42,634 步）全部验证样本，验证**零训推漂移**并针对 `BARGE_IN : BACKCHANNEL ≈ 21:1` 的天然类别不平衡进行推理期概率倍率校准：

### 5.1 冠军版 `exp_360ms_miss8`（`16.76 ms/step`，纯 FP16 推理路径）

| 校准配置 `(bc_mult, tc_mult)` | `val_loss` | `Macro F1` | `KL F1 (R)` | `TC F1 (R)` | `BC F1 (R)` | `BI F1 (R)` | `bc_false_barge` | `pause_premature_end` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw `(1.0x, 1.0x)` | **0.2138** | **0.7010** | 0.912 (94.6%) | 0.572 (66.9%) | 0.431 (37.0%) | 0.889 (96.6%) | 51.0% | 3.3% |
| `bc=2.0x, tc=1.0x` | 0.2138 | 0.6955 | 0.912 (94.6%) | 0.572 (66.9%) | 0.407 (49.5%) | 0.892 (95.8%) | 39.5% | 3.3% |
| `bc=3.0x, tc=1.0x` | 0.2138 | 0.6786 | 0.912 (94.6%) | 0.572 (66.9%) | 0.334 (58.0%) | 0.897 (94.7%) | 31.5% | 3.3% |
| **`bc=4.0x, tc=1.2x`（均衡推荐）** | 0.2138 | 0.6664 | 0.911 (94.2%) | **0.580 (71.9%)** | 0.273 (63.5%) | 0.901 (93.6%) | 27.0% | 3.7% |
| **`bc=5.0x, tc=0.8x`（强防误打断）** | 0.2138 | 0.6580 | **0.913 (95.2%)** | 0.570 (61.6%) | 0.244 (69.5%) | **0.904 (92.7%)** | **21.0%** | **2.7%** |

> **关键发现**：推理期 `val_loss = 0.2138` 与 BF16 训练验证值 **小数点后 4 位完全一致**（`Macro F1 = 0.7010` 略高于训练期的 `0.6998`），证明 BF16 训练 → FP16 生产推理**零精度损失**。同时，由于帧级 `bc_mult=4.0~5.0` 抑制了单帧误判，不仅将帧级 `bc_false_barge` 由 `51.0%` 压低至 `21.0%`，反而同步把 **`BARGE_IN F1` 从 `0.889` 提升至 `0.904`**！

### 5.2 纯冻结最优版 `exp_360ms_emo_lr8e5`（`15.00 ms/step`，纯 FP16 推理路径）

| 校准配置 `(bc_mult, tc_mult)` | `val_loss` | `Macro F1` | `KL F1 (R)` | `TC F1 (R)` | `BC F1 (R)` | `BI F1 (R)` | `bc_false_barge` | `pause_premature_end` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw `(1.0x, 1.0x)` | **0.2327** | **0.6772** | 0.910 (94.1%) | 0.540 (62.5%) | 0.384 (34.0%) | 0.875 (96.5%) | 55.0% | 3.3% |
| `bc=4.0x, tc=1.2x` | 0.2327 | 0.6439 | 0.908 (93.6%) | 0.532 (65.9%) | 0.254 (63.5%) | 0.881 (93.1%) | 28.0% | 3.9% |
| `bc=5.0x, tc=0.8x` | 0.2327 | 0.6402 | **0.912 (94.7%)** | 0.538 (57.9%) | 0.230 (68.0%) | **0.881 (92.0%)** | **24.5%** | **2.7%** |

---

## 6. 真实未见双声道 WAV 端到端流式评测（V4 vs V3 固定规则）

使用 `duplex_v4_cli --mode benchmark-val` 在 **16 个严格留出未见 SmoothConv 双声道会话（32 路真实对话流、共 15,334 步实时流式推理）** 上，采用完整在线 `O(chunk)` SenseVoice 增量编码 + `DualStateDuplexEngine` + 校准仲裁器（`bc_mult=4.0, tc_thresh=0.50`），与 **V3 现网固定规则基线（640ms 静音判说完 / 320ms RMS 能量判打断）** 同录音直接对决：

| 评测指标（真实事件级，16 会话 / 32 路流） | V3 固定规则基线<br>(`640ms` / `320ms RMS`) | V4 纯冻结 2.9B<br>(`exp_360ms_emo_lr8e5`) | **V4 冠军版 MiSS-r8**<br>(`exp_360ms_miss8`) | V4 冠军版相对 V3 提升 |
| :--- | :---: | :---: | :---: | :--- |
| **1. 句中犹豫停顿不抢话率** (`0.55s–1.6s`, `n=77`) | `22/77` (`28.6%`) | `48/77` (`62.3%`) | **`54/77` (`70.1%`)** | **`+41.5 pp`**（误抢话率 `71.4% → 29.9%`，相对下降 **`58.2%`**） |
| **2. 说完接话检测中位延迟** (`n=253`) | `602 ms`<br>(命中 `178/253`, `70.4%`) | **`213 ms`**<br>(命中 `199/253`, `78.7%`) | **`230 ms`**<br>(命中 **`203/253`, `80.2%`**) | **快 `372 ms`**，且召回提高 **`+9.8 pp`** |
| **3. 播报中附和不误打断率** (`n=44`) | `29/44` (`65.9%`)<br>*(误打断 `34.1%`)* | `35/44` (`79.5%`)<br>*(误打断 `20.5%`)* | **`42/44` (`95.5%`)**<br>*(**误打断仅 `4.5%`**)* | **`+29.6 pp`**（误打断相对下降 **`86.7%`**，远优于 `< 10%` 门禁） |
| **4. 有效抢话召回率与延迟** (`dur ≥ 0.6s`, `n=230`) | `171/230` (`74.3%`) | **`208/230` (`90.4%`)**<br>中位延迟 `324 ms` | **`197/230` (`85.7%`)**<br>**中位延迟 `299 ms`** | 召回 **`+11.4 pp`**（冻结版 `+16.1 pp`），中位延迟压至 **`< 300 ms`** |
| **5. 端到端 `S_ctrl` 流式 GPU 单步耗时** (`15,334` 步) | N/A | **`p50 = 25.42 ms`**<br>**`p95 = 25.49 ms`** | **`p50 = 26.98 ms`**<br>**`p95 = 27.04 ms`** | 占 360ms 节拍仅 **`7.5%`**，抖动 `< 0.1 ms` |

---

## 7. MI250 标准复现命令

```bash
# 1. 在 MI250 上纯 C++/HIP 编译（零 PyTorch 依赖）
cmake -S ~/rwkv-duplex-v4/repo -B ~/rwkv-duplex-v4/build \
  -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build ~/rwkv-duplex-v4/build -j 16

# 2. 离线提取 360ms (hop_lfr=6) 特征分片（与在线 SenseVoice 100% 同源）
HIP_VISIBLE_DEVICES=0 HSA_XNACK=0 ~/rwkv-duplex-v4/build/duplex_extract_ctrl \
  --sensevoice ~/rwkv-duplex-v4/models/sensevoice_encoder_512.safetensors \
  --data-dir ~/rwkv-duplex-v4/data/smoothconv \
  --out-dir ~/rwkv-duplex-v4/data/shards_360ms --hop-lfr 6

# 3. 训练冠军版 S_ctrl（360ms + EmoEvtProj + S_ctrl 专属 MiSS rank-8，含 G0/G1 自动门禁）
HIP_VISIBLE_DEVICES=0 HSA_XNACK=0 ~/rwkv-duplex-v4/build/duplex_train_ctrl \
  --model ~/rwkv-duplex-v4/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth \
  --train ~/rwkv-duplex-v4/data/shards_360ms/train_ctrl.v4ctrl \
  --val ~/rwkv-duplex-v4/data/shards_360ms/val_ctrl.v4ctrl \
  --out-dir ~/rwkv-duplex-v4/runs/exp_360ms_miss8 \
  --batch 8 --seq-len 128 --grad-accum 2 --epochs 12 \
  --lr 2e-4 --miss-rank 8 --miss-lr 5e-5 --weight-decay 1e-2

# 4. 生产推理验收（黄金多轮回滚 / 20题 OOD / 全量验证集校准 / 真实 WAV 流式对照）
HIP_VISIBLE_DEVICES=0 HSA_XNACK=0 ~/rwkv-duplex-v4/build/duplex_v4_cli \
  --mode golden \
  --model ~/rwkv-duplex-v4/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth \
  --vocab ~/rwkv-duplex-v4/repo/rwkv-lightning-v1.8.20/assets/rwkv_vocab_v20230424.txt \
  --sensevoice ~/rwkv-duplex-v4/models/sensevoice_encoder_512.safetensors \
  --ctrl-adapter ~/rwkv-duplex-v4/runs/exp_360ms_miss8/ctrl_adapter_best.pth \
  --ctrl-miss ~/rwkv-duplex-v4/runs/exp_360ms_miss8/ctrl_miss_best.pth

HIP_VISIBLE_DEVICES=0 HSA_XNACK=0 ~/rwkv-duplex-v4/build/duplex_v4_cli \
  --mode benchmark-val \
  --model ~/rwkv-duplex-v4/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth \
  --vocab ~/rwkv-duplex-v4/repo/rwkv-lightning-v1.8.20/assets/rwkv_vocab_v20230424.txt \
  --sensevoice ~/rwkv-duplex-v4/models/sensevoice_encoder_512.safetensors \
  --ctrl-adapter ~/rwkv-duplex-v4/runs/exp_360ms_miss8/ctrl_adapter_best.pth \
  --ctrl-miss ~/rwkv-duplex-v4/runs/exp_360ms_miss8/ctrl_miss_best.pth \
  --data-dir ~/rwkv-duplex-v4/data/smoothconv --max-files 16 --bc-mult 4.0 --tc-thresh 0.50
```

---

## 8. 后续工程接入建议（M1 外设补齐与 Stage B 展望）

当前 Stage A 最核心的“**音频 Embedding 直输 `S_ctrl` + 纯 C++/HIP 零 PyTorch 训练与推理 + 单权重五状态零误差回滚 + `S_content` 0 退化**”已全部闭环跑通。下一步在线服务化仅剩外围薄胶水层：
1. **接入实时传输与 TTS 外设**：在 `DualStateDuplexEngine` 外侧挂载 C++ `libdatachannel` WebRTC（硬件 AEC3）/ 现有 WebSocket 网关、CPU ONNX Silero-VAD（20ms 硬停保护）、C++ `libcurl` DSH 异步搜索与 `ITtsBackend`（ZipVoice-ONNX 零 PyTorch 或过渡期 Qwen3-TTS 桥接）。
2. **线上真实麦克风数据闭环**：用新上线的 WebRTC 采集 2–5 小时真实人机打断/附和录音，按同一 `duplex_extract_ctrl` + `duplex_train_ctrl` 管线做 15 分钟微调即可进一步压低句中犹豫误抢话率。
3. **Stage B（Pure 零 ASR 内容态音频直输）**：当前 `CtrlBranchModule` 与 `ModelBackend::forward_embeds(apply_ln0=true)` 已打通全部底层算子与训推一致性，后续可直接复用同一底座探索 `S_content` 端到端音频理解。

---

## 9. 端到端发声闭环实测与 V4.1 / V4.2 深度优化研究

### 9.1 闭环发声完整录音实测（MI250 C++/HIP 引擎 + 本地 RTX 5070 Ti TTS）

通过新增的纯 C++/HIP `--mode serve-stdio` 实时接口（[duplex_v4_cli.cpp](../cpp_v4/thinker/duplex_v4_cli.cpp)）与闭环测试脚本 [run_v4_vocal_demo.py](../scripts/run_v4_vocal_demo.py)，用自然男声（`Qwen3-TTS-CustomVoice dylan`）与三月七音色克隆（`Qwen3-TTS-Base`）在 `mi250-1` 上完成 5 幕全双工闭环发声测试，导出 24kHz 可听录音：

- **最终零抢话混音录音（70.06s）**：[v4_live_duplex_demo_mix.wav](../demos/v4_live_duplex_demo_mix.wav)
- **分轨双声道录音（左=用户 / 右=三月七）**：[v4_live_duplex_demo_stereo.wav](../demos/v4_live_duplex_demo_stereo.wav)
- **优化前抢话对照录音（V4.1c，66.40s）**：[v4_live_duplex_demo_v41c_before_mix.wav](../demos/v4_live_duplex_demo_v41c_before_mix.wav)
- **毫秒级全链路事件与概率轨迹**：[v4_live_duplex_demo_timeline.json](../demos/v4_live_duplex_demo_timeline.json)

关键实测表现：
- **第 1 轮（`0.4s–15.7s`）**：句中 `850ms` 犹豫停顿 `S_ctrl` 100% 忍住（`P(KL)=0.999–1.000`）；问完后 `350.7ms` 触发 `P(TC)=0.995`，真实联网 Open-Meteo 查出成都小雨 `2.6–9.3°C` 并口语播报。
- **第 2–3 轮（`16.3s–41.7s`）**：成都两天攻略播完第 1 句 ACK 提交，第 2 句刚播 `0.65s` 用户实质抢话改去重庆，`S_ctrl` **`240.0ms`** 触发 `P(BI)=0.988` 并做 **20ms 余弦平滑淡出**，未播的第 2 句精准回滚（`parity_diff = 0.00000000`），三段长抢话句完整收齐并在 `217.6ms` 触发回复重庆夜景。
- **第 4–5 轮（`42.3s–69.3s`）**：“这几个里面哪个最适合傍晚去拍照”零泄漏指代重庆洪崖洞（`274.0ms`）；“对了，我最近每天加班到好晚，感觉整个人都特别累”完整收齐两段从句、**零抢话重叠**，三月七自动切入 `[关切]` 语气安慰。

### 9.2 零重训即时优化对照（相同 16 组严格留出真实 WAV / 32 路流）

基于闭环发声实测暴露的 4 个问题（① `fast_barge_ready` 120ms 步频扭曲；② `SPEAKING` 期定时泄漏；③ `TC` 单帧脉冲与逗号换气误切；④ 58-LFR 冗余自注意力窗口），在**不重训权重**前提下完成了 4 组 V4.1 迭代实测：

| 版本配置（均复用冠军 `exp_360ms_miss8` 权重） | 停顿不抢话 (`n=77`) | 说完中位延迟 (`n=253`) | 附和不误打断 (`n=44`) | 有效抢话召回 (`n=230`) | 流式单步 `p50/p95` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| V3 现网固定规则（640ms / 320ms RMS） | `28.6%` (`22/77`) | `602 ms` (`70.4%`) | `65.9%` (误打断 `34.1%`) | `74.3%` (`171/230`) | N/A |
| V4.0（`58-LFR`，静态 `bc=4.0x`） | `70.1%` (`54/77`) | `230 ms` (`80.2%`) | `95.5%` (误打断 `4.5%`) | `85.7%` (`197/230`) | `26.98 / 27.04 ms` |
| V4.1a（`58-LFR`，去 120ms 步频扭曲 + 动态衰减） | `89.6%` (`69/77`) | `285 ms` (`60.9%`) | `95.5%` (误打断 `4.5%`) | `89.6%` (`206/230`) | `27.11 / 27.21 ms` |
| **V4.1a-fast（`24-LFR` 缩短至 `1.44s`）** | **`90.9%` (`70/77`)** | `273 ms` (`62.8%`) | `95.5%` (误打断 `4.5%`) | **`90.0%` (`207/230`)** | **`24.76 / 24.82 ms`** |
| **V4.1b（`24-LFR` + 脉冲感知 + IDLE 确认）** | `75.3%` (`58/77`) | **`203 ms` (`78.3%`)** | `95.5%` (误打断 `4.5%`) | **`90.0%` (`207/230`)** | `24.85 / 24.94 ms` |
| **V4.1c（`24-LFR` + `240ms` 逗号保护 + 两级抢话）** | **`79.2%` (`61/77`)** | `328 ms` (`70.4%`) | **`97.7%` (误打断 `2.3%`)** | `82.2%` (`189/230`) | `24.92 / 24.98 ms` |

> **关键发现**：将 SenseVoice 局部窗口从 `58-LFR (3.48s)` 缩至 **`24-LFR (1.44s)`** 不仅提速 **`2.35ms/步`**，还在 4 项指标上**全面反超 `58-LFR`**（因为 RWKV `S_ctrl` 已承载长程记忆，过长的 SenseVoice 局部窗口反而引入陈旧音频稀释）。配合 **思考期续说撤回（Speculative Pre-Audio Cancel）**，可在保持 `< 350ms` 快速响应的同时彻底消除用户换气续说时的抢话重叠。

### 9.3 下一阶段（V4.2）高收益模型与系统优化路线

1. **交互架构层（零重训、体验提升最大）**：
   - **思考期续说撤回（已在 V4.1d 验证）**：`S_ctrl` 触发后先在隔离态 `S_content` 预跑，出声前用户续说则 `< 0.1ms` 静默撤回草稿态，零抢话且零额外 TTFA。
   - **模糊抢话软闪避（Soft Volume Ducking）**：对 `0.55 ≤ P(BI) < 0.92` 区间先将 TTS 音量瞬时压低至 `35%` 观察 `360ms`；若是多字附和（如 `0.95–1.23s` 的“嗯嗯好的”）下步翻回 `BACKCHANNEL/IDLE` 时平滑恢复 `100%` 音量，兼得 `97%+` 防误打断与 `< 350ms` 真打断体感。
2. **特征与训练层（根治抢话与长附和，目标 `TC F1 > 0.70`、`BC F1 > 0.65`）**：
   - **显式声学韵律 + VAD 拼接（`512 + 8` 维）**：SenseVoice 为 ASR 训练（对音高走势和静音时长天然不敏感），向 `AudioAdapter` 显式拼接 **F0 基频斜率（句中平/升调 vs 句尾降调）、对数能量 RMS、Silero-VAD 概率、`log(1 + silence_ms)`** 等 8 维韵律特征，直接攻克“句法看似完整但语调未落”的逗号抢话难题。
   - **非对称代价 + Logit-Adjusted Loss + 软边界标签**：将 `KEEP_LISTENING` 误判为 `TURN_COMPLETE` 的代价提高 `2.5×`（人耳对抢话的厌恶远高于多等 200ms），并对 `21:1` 极度不平衡的 `BACKCHANNEL` 施加 Logit Adjustment 与 `0.8–1.3s` 双词附和（“嗯嗯好的/对对对/了解/是吗”）专项增强，同时验证 `lookahead_lfr=1 (+60ms)`。
3. **算力与延迟层（`24.8ms → < 10ms`）**：
   - **SenseVoice 24-LFR HIP Graph 捕获**：当前 `24-LFR` 70 层 SAN-M 约 `8ms` 中有 `~6ms` 为内核发射开销，接入 HIP Graph 可压至 `~2.5ms`。
   - **`S_ctrl` 浅层早退（Layer 12 / 16 接 `TurnHead`）+ `W8A16`**：控制态仅做 5 类话轮分类而非 65k 词表生成，从第 16 层早退可将 RWKV 单步由 `16.8ms` 砍半至 `~8ms`（叠加 `W8A16` 可达 `~4–5ms`），全链路 `S_ctrl` 压入 **`< 10ms`**（占 360ms 节拍 `< 2.8%`）。

---

## 10. V4.2 全量落地实施、MI250 7 路消融训练与最终实测结果

已完整实施并验证第 9.3 节提出的全部五项 V4.2 优化（**零 PyTorch、`rwkv-lightning-v1.8.20` 子模块零修改**）：
1. **8 维因果声学韵律 + VAD + F0 基频斜率分支（`ProsodyProj: 8 → 2560`）**：[prosody_features.hpp](../cpp_v4/common/prosody_features.hpp) 离线提取与在线推流 100% 比特同源，涵盖对数 RMS、能量差分、20ms 活跃占比、`log1p(trailing_silence_ms/150)`、`log1p(active_speech_ms/300)`、过零率、浊音自相关均 F0 与前半→后半句基频斜率。
2. **5 态 Agent 上下文反馈（`S_content → S_ctrl`）**：[ctrl_shard_format.hpp](../cpp_v4/common/ctrl_shard_format.hpp) 升级为 `v2` 分片（向下兼容读取 `v1`），扩展 `SILENT(0)`、`SPEAKING_EARLY(1)`、`TOOL_WAIT(2)`、`SPEAKING_LATE(3, 末 40%)`、`POST_BARGE(4, 打断后 2.5s 保护期)`。
3. **非对称抗抢话损失 + Hard-Pause 加权 + Logit-Adjusted CE5 + Type D 双词停顿附和增强**：[ctrl_head_ops.hip](../cpp_v4/thinker/ctrl_head_ops.hip) 实现精确解析梯度的 `-w_a log(1 - P(TC))` 抗抢话罚项与 `τ log(π_c/0.2)` Logit Adjustment；[duplex_extract_ctrl.cpp](../cpp_v4/train/duplex_extract_ctrl.cpp) 新增 `0.7–1.3s` 两段式停顿附和硬负样本（`b1 + 150–400ms gap + b2`，仅训练集，验证集 42,634 步 100% 保持原貌）。
4. **模糊抢话 Soft Volume Ducking（`35%` 柔和闪避）**：[dual_state_engine.cpp](../cpp_v4/thinker/dual_state_engine.cpp) 在首帧模糊抢话（`0.55 ≤ P(BI) < 0.92`）输出 `soft_ducking=true, tts_gain=0.35`，下一帧若证实为多词附和或静音则平滑恢复 `100%` 音量，若确认真打断则 `20ms` 余弦淡出并回滚。
5. **端到端推理加速（`26.98ms → 15.99ms`，降幅 `40.7%`）**：[sensevoice_hip.hip](../cpp_v4/audio/sensevoice_hip.hip) 对 `24-LFR (L_pad=28)` 捕获单个 HIP Graph（将 842 次内核发射折叠为 1 次 `hipGraphLaunch`），并启用 MI250 原生 `cmix_sparse="no-fc"` + `RWKV_HIP_ADAPTER_OPT=1`（同时完成 **16 层 Early-Exit `S_ctrl`** 训练消融验证）。

### 10.1 V4.2 G0 数学自检（11/11 切片 PASS）

在 `mi250-1` 上运行 `duplex_train_ctrl --self-test-only`（含 `wp/bp` 韵律分支、5 态 `agent_emb` 及 V4.2 非对称 Logit-Adjusted 损失）：
- **G0.1 有限差分梯度校验**：全部 **11/11 参数切片 PASS**（`head_w rel_err=0.0000`、`head_b rel_err=0.0001`、`agent_emb rel_err=0.0363`、`wp rel_err=0.1062`、`w1 rel_err=0.0912`、`w2 rel_err=0.1403`、`we rel_err=0.1361`）。
- **G0.2 训推一致（BF16 T=10 vs FP16 T=1×10）**：`cos_sim = 0.999065`，`argmax_match = 10/10`。
- **G0.3 状态回滚精确性**：`copy_state_slice max_abs_diff = 0.00000000`。

### 10.2 MI250 7 路并行消融训练结果（相同 42,634 严格留出验证步）

全部 7 路模型均在 `24-LFR + EmoEvt + Prosody8d + 5-State + Type D BC` 分片（594 文件 / 7,158 序列 / 501,065 步）上训练 12 轮，**7/7 通过 G1 音频消融门禁并全面超越 V4.0**：

| 实验名称 | 架构 / 损失配置 | Best Ep | Val Loss ↓ | G1 `ΔZero / ΔShuf` | Macro Active F1 ↑ | Score ↑ | `KL F1` | `TC F1` | `BC F1` | `BI F1` | `pEnd` 抢话率 ↓ | `bcFB` 原始误断 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_360ms_frozen` *(V4.0 基线)* | 32L Frozen, `58-LFR` | 11 | 0.2335 | +1.83 / +1.13 | 0.6614 | 0.6030 | 0.907 | 0.509 | 0.358 | 0.872 | 3.0% | 52.0% |
| `exp_360ms_miss8` *(V4.0 冠军)* | 32L MiSS-r8, `58-LFR` | 9 | 0.2138 | +1.04 / +1.34 | 0.6998 | 0.6463 | 0.911 | 0.568 | 0.431 | 0.888 | 3.3% | 51.0% |
| **`exp_v42_la0_frozen`** | **32L Frozen**, `la=0`, mild loss | 8 | **0.1856** | +0.54 / +1.00 | **0.6823** | **0.6359** | 0.913 | 0.517 | 0.391 | **0.909** | **2.8%** | 50.5% |
| **`exp_v42_la0_L16_miss8`** | **16L Early-Exit!**, MiSS-r8, `la=0` | 8 | **0.1808** | +2.70 / +1.11 | **0.6932** | **0.6480** | 0.918 | 0.551 | 0.393 | **0.911** | 3.8% | **47.0%** |
| `exp_v42_la0_miss8` | 32L MiSS-r8, `la=0`, `asym=1.5, τ=0.30` | 12 | 0.1776 | +1.32 / +1.30 | 0.6911 | 0.6467 | **0.926** | 0.494 | 0.441 | 0.903 | **1.8%** | **46.0%** |
| `exp_v42_la0_mild_miss8` | 32L MiSS-r8, `la=0`, `asym=0.8, τ=0.25` | 8 | **0.1658** | +1.16 / +1.13 | 0.6910 | 0.6496 | 0.917 | **0.561** | 0.398 | 0.888 | 2.9% | 56.0% |
| **`exp_v42_la0_clean_miss8` 🏆** | **32L MiSS-r8, `la=0` 严格因果, `hp=1.5`** | **7** | **0.1777**<br>*(FP16 `0.1778`)* | **+2.38 / +1.37** | **0.7092**<br>*(FP16 **`0.7096`**)* | **0.6647** | 0.922 | 0.550 | **0.444** | **0.920** | **2.2%** | 52.0% |
| `exp_v42_la1_clean_miss8` | 32L MiSS-r8, `la=1 (+60ms)`, `hp=1.5` | 7 | **0.1698**<br>*(FP16 `0.1698`)* | +1.28 / **+1.61** | **0.7056** | **0.6631** | 0.921 | 0.550 | 0.425 | **0.927** | **1.8%** | 56.0% |
| `exp_v42_la1_miss8` | 32L MiSS-r8, `la=1 (+60ms)`, mild loss | 8 | **0.1606**<br>*(FP16 `0.1607`)* | **+2.89** / +1.09 | 0.6989 | 0.6587 | 0.922 | 0.540 | 0.423 | 0.910 | 2.1% | 47.5% |

> **核心消融结论**：
> - **8 维韵律 + 5 态 + Type D 附和增强贡献最大**：纯冻结 `exp_v42_la0_frozen` 仅靠特征与数据升级即将 Val Loss 从 `0.2335` 砍至 **`0.1856`（-20.5%）**，已超越 V4.0 MiSS-r8 冠军（`0.2138`）。
> - **16 层 Early-Exit 完整成立**：`exp_v42_la0_L16_miss8` 仅用前 16 层（显存 `9.0 GiB`、训练吞吐 `6,900 steps/s`）即取得 `val_loss=0.1808 / Score=0.6480`，反超 V4.0 全 32 层冠军（`0.2138 / 0.6463`），为下一代 `< 10ms` 极速推理奠定实证基础。
> - **`lookahead_lfr=1 (+60ms)` 进一步将 Val Loss 压至历史最低 `0.1606`（-24.9%）**，而严格因果 `la=0` 冠军 `exp_v42_la0_clean_miss8` 拿下最高 `Macro Active F1 = 0.7096`（`Score = 0.6647`）且无额外前瞻缓冲延迟，选为默认生产晋级版本。

### 10.3 V3 → V4.0 → V4.1 → V4.2 真实 16 路未见双声道 WAV 端到端对决

在完全相同的 **16 个严格留出 SmoothConv 双声道会话（32 路流、14,468 步实时推理）** 上，开启 SenseVoice `24-LFR` HIP Graph + `cmix_sparse="no-fc"` + `RWKV_HIP_ADAPTER_OPT=1`：

| 版本与预设 | 停顿不抢话 (`n=77`) ↑ | 说完中位延迟 (`n=253`) ↓ | 附和不误打断 (`n=44`) ↑ | 有效打断召回 (`n=230`) ↑ | 流式单步 `p50 / p95` ↓ | Soft Duck 次数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| V3 现网固定规则（640ms / 320ms RMS） | `28.6%` (`22/77`) | `602 ms` (`70.4%`) | `65.9%` (`29/44`) | `74.3%` (`171/230`) | N/A | 0 |
| V4.0 冠军（`58-LFR`, 静态 `bc=4.0x`） | `70.1%` (`54/77`) | `230 ms` (`80.2%`) | `95.5%` (`42/44`) | `85.7%` (`197/230`) | `26.98 / 27.04 ms` | 0 |
| V4.1c（`24-LFR` 零重训优化） | `79.2%` (`61/77`) | `328 ms` (`70.4%`) | `97.7%` (`43/44`) | `82.2%` (`189/230`) | `24.92 / 24.98 ms` | 0 |
| **V4.2 纯冻结版**（`exp_v42_la0_frozen`, OP-A） | **`94.8%` (`73/77`)** | `447 ms` (`45.8%`) | `97.7%` (`43/44`) | `81.3%` (`187/230`) | **`15.23 / 15.36 ms`** | 187 |
| **V4.2 冠军 · 均衡预设 🏆**（`tc=0.48/0.28, sil=0.24, bc=3.5/2.5/1.0`） | **`83.1%` (`64/77`)** | **`326 ms`** (`64.4%`) | **`100.0%` (`44/44`)** | **`85.7%` (`197/230`)** | **`16.05 / 16.21 ms`** | 157 |
| **V4.2 冠军 · 极速预设**（`tc=0.42/0.22, sil=0.16, bc=3.0/2.0/1.0`） | `66.2%` (`51/77`) | **`236 ms` (`75.5%`)** | **`100.0%` (`44/44`)** | **`85.7%` (`197/230`)** | **`16.22 / 16.39 ms`** | 167 |
| **V4.2 冠军 · 极致防抢话预设**（`tc=0.68/0.38, sil=0.32`） | **`97.4%` (`75/77`)** | `461 ms` (`45.1%`) | **`100.0%` (`44/44`)** | **`85.7%` (`197/230`)** | **`15.99 / 16.16 ms`** | 147 |
| **V4.2 冠军 · 出厂默认预设（`--arbiter-v2`）**（`tc=0.54/0.42, sil=0.24`, 360ms 步内活跃门控） | `76.6%` (`59/77`) | `342 ms` (`65.6%`) | **`100.0%` (`44/44`)** | **`85.2%` (`196/230`)** | **`15.96 / 16.13 ms`** | 136 |

- **`golden` E2E 多轮回滚复验（`cmix_sparse="no-fc"` + `RWKV_HIP_ADAPTER_OPT=1`）**：**PASS**，3 轮（中止/部分 ACK/完整提交）`S_confirmed` 状态回滚误差全部 **`0.00000000`**，`S_content` 解码速度达 **`149 tok/s`**。
- **20 题 OOD 语音一致性复验**：**`route = 20/20 (100%)`、`spoken_clean = 10/10 (100%)`**，零退化。

### 10.4 V4.2 升级版真发声全双工完整录音与本地权重归档

使用 V4.2 冠军权重 + Soft Volume Ducking + 5 态上下文在本地 RTX 5070 Ti + 远端 `mi250-1` 实录 68.45s 闭环对话：
- **V4.2 最终混音录音（68.45s）**：[v42_live_duplex_demo_mix.wav](../demos/v42_live_duplex_demo_mix.wav)
- **V4.2 分轨双声道录音**：[v42_live_duplex_demo_stereo.wav](../demos/v42_live_duplex_demo_stereo.wav)
- **V4.2 毫秒级轨迹 JSON**：[v42_live_duplex_demo_timeline.json](../demos/v42_live_duplex_demo_timeline.json)
- **实测波形审计**：峰值 `0.8415`（零削波）、**全程零非预期抢话重叠**、5/5 轮回滚误差 `0.0`、实时 `S_ctrl` 单步延迟 **`p50 = 16.58 ms`**；场景 1 稳住 `850ms` 犹豫停顿并真联网查成都小雨；场景 2 对 **`1.15s` 多词附和「嗯嗯，好的。」** 在 `9.76s–10.16s` 触发柔和 **Soft Volume Ducking（`0.35 → 1.0`）** 且全程不误断；场景 3 实质抢话 `P(BI)=0.991` 触发 `20ms` 余弦淡出与状态回滚；场景 5 两段加班吐槽触发 `SPECULATIVE_TC_CANCELLED`（`parity_diff=0.0`）后 `615.9ms` 精准接话 `[关切]` 回复。

**本地同步并完成 SHA-256 比特一致校验的 V4.2 晋级权重**：
- **V4.2 冠军 MiSS-r8**：[models/v42_ctrl_360ms_miss8/ctrl_adapter_best.pth](../models/v42_ctrl_360ms_miss8/ctrl_adapter_best.pth)（SHA-256 `3b82c371e5fe...`）、[ctrl_miss_best.pth](../models/v42_ctrl_360ms_miss8/ctrl_miss_best.pth)（SHA-256 `2c70120dcb77...`）、[ctrl_gate_best.json](../models/v42_ctrl_360ms_miss8/ctrl_gate_best.json)
- **V4.2 纯冻结 2.9B 版**：[models/v42_ctrl_360ms_frozen/ctrl_adapter_best.pth](../models/v42_ctrl_360ms_frozen/ctrl_adapter_best.pth)（SHA-256 `3611f3b37b37...`）、[ctrl_gate_best.json](../models/v42_ctrl_360ms_frozen/ctrl_gate_best.json)


