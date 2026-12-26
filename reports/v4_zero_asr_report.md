# RWKV-Duplex 纯零 ASR（Pure Zero-ASR）单权重双状态架构与 MI250 验收报告

> [!NOTE]
> **历史基线归档说明（Superseded Baseline Notice）**
> 本文档完整保留了早期 **RWKV-7 2.9B FP16 主干 + Qwen3-TTS 1.7B** 基线栈的架构设计与 MI250 验收记录。在公开发布仓库 [`RWKV-Agent-Lab/RWKV-Duplex-OpenSource`](https://huggingface.co/RWKV-Agent-Lab/RWKV-Duplex-OpenSource) 主线中，上述旧版 2.9B FP16 / 1.7B TTS 权重已被更轻量、8 GB 显卡即可完整部署的生产推荐栈 **`1.5B Puff v2 (W8A16) + Qwen3-TTS-12Hz-0.6B-Anime8`（总计仅 `4.42 GiB`，内置 8 角色声线）** 正式取代。生产部署与最新训练复现请直接参阅 **[v4_1p5b_puff_v2_training_report.md](v4_1p5b_puff_v2_training_report.md)**。

- **日期**：2026-12-17
- **版本范围**：本文记录 **RWKV-7 2.9B FP16 基线栈** 的全量验收；当前推荐的 **1.5B Puff v2（W8A16）** 分阶段训练说明、控制/内容分支参数清单与复现配置请见 [v4_1p5b_puff_v2_training_report.md](v4_1p5b_puff_v2_training_report.md)。
- **架构定位**：纯 C++/HIP（**0% PyTorch 训练与核心推理、0% CTC ASR**）单权重五状态（`S_ctrl` / `S_sys` / `S_confirmed` / `S_pre_turn` / `S_content`）全双工语音直输系统
- **共享底座**：单份 `RWKV-7 2.9B DSH-ZH v3`（`5.49 GiB`）+ `SenseVoice-Small` 70 层 SAN-M 连续声学编码器（`449 MiB`，**永不调用 CTC 头**），依托未修改的子模块 `rwkv-lightning-v1.8.20`（`e218f9d`）在 AMD MI250（`gfx90a`, ROCm HIP）与 NVIDIA CUDA 上同源编译。

---

## 1. 核心验收总览（全部 0% CTC ASR）

| 验收维度 | 实测成绩（最终冠军基线） | 结论 |
| :--- | :--- | :---: |
| **零 PyTorch & 零 ASR 全链路** | `S_ctrl`、`S_content`、`S_confirmed` 全部直接由连续音频 Embedding 驱动，推理全程 `CTC ASR = 0` 次 | **PASS** |
| **G0 / G0-B 数值梯度与训推一致** | `S_ctrl` 11/11 FD 全通（`cos=0.999065`）；`S_content` 投影器 6/6 + 32L 端到端 6/6 FD 全通，BF16 训 vs FP16 推 **`cos_sim = 0.999996`** | **PASS** |
| **官方全量 `AISHELL-1 test`（7,176 句 / 104,765 字）** | 100% 冻结 2.9B + 单 56 MiB 投影器：B1 基座 **`4.28%` CER**（整句 `69.2%`）；**生产助手冠军 `v2_512` `5.38%` CER**（整句 `63.7%`，`148.5 ms/句`，B2 验证 **`val_ce = 0.4312 / ppl = 1.539`**） | **PASS** |
| **原始 16kHz WAV 端到端一致性 & 对比 CTC** | 50 条真实原始 WAV 离线分片 vs 在线 `batch=1` 逐字 **100% 比特一致（`5.39%`）**，**反超 SenseVoice 自身 CTC ASR（`6.58%`）`1.19 pp`**（相对降错 `18.1%`） | **PASS** |
| **20 题未见说话人（`ryan`）纯语音 OOD** | 联网/闲聊路由 **`20/20 (100%)`**，口语洁净 **`20/20 (100%)`**（`Python`、`崩坏星穹铁道`、`雷峰塔`、`[关切]` 安慰与拒答边界全部准确） | **PASS** |
| **20 题纯文本 OOD（零遗忘校验）** | **`20/20 (100%)`**（因 `S_content` 主干 100% 冻结，数学意义上 **0.00% 遗忘**） | **PASS** |
| **3 轮纯音频记忆回滚（`golden-audio`）** | 乱序 ACK 拒绝、部分播放提交、跨轮纯音频指代零成都/未播句泄漏，`copy_state_slice` 误差精确 **`0.00000000`** | **PASS** |
| **16 路未见真实双声道 WAV 全双工控制（`S_ctrl`）** | 附和不误打断 **`100.0% (44/44)`**（含 `0.65×` 即时礼貌压音）、停顿保持 **`83.1%–97.4%`**、真打断召回 **`85.7%`**、流式单步延迟 **`15.99–16.05 ms`**（对比 V3 固定规则 `65.9%` / `28.6%` / `74.3%`） | **PASS** |
| **74.55s 实录 100% 零 ASR 全双工闭环发声** | `SENSEVOICE_HIP_ASR = 0`、`STAGE_B_ZERO_ASR_CONTENT_GEN = 5`、5/5 轮回滚误差 `0.0`、`S_ctrl p50 = 16.25 ms`、跨句声纹 `>0.9905` & 基频差 `0.0 Hz`、全程零硬切与零非预期抢话 | **PASS** |

---

## 2. 纯 C++/HIP 零 ASR 架构与代码清单

| 模块 | 文件路径 | 核心职责 |
| :--- | :--- | :--- |
| 构建入口 | [CMakeLists.txt](../CMakeLists.txt) | 统一编译 5 个零 PyTorch 原生目标：`duplex_extract_ctrl`、`duplex_train_ctrl`、`duplex_extract_content`、`duplex_train_content`、`duplex_v4_cli` |
| 声学编码前端 | [sensevoice_hip.hpp](../cpp_v4/audio/sensevoice_hip.hpp)<br>[sensevoice_hip.hip](../cpp_v4/audio/sensevoice_hip.hip) | 纯 C++/HIP BF16 70 层 SAN-M Conformer；支持 `24-LFR` 单次 HIP Graph 流式捕获（供 `S_ctrl`）与全序列 `valid_mask` 批量特征提取（供 `S_content`，**不调用 CTC 头**） |
| 协议与韵律特征 | [ctrl_shard_format.hpp](../cpp_v4/common/ctrl_shard_format.hpp)<br>[content_shard_format.hpp](../cpp_v4/common/content_shard_format.hpp)<br>[prosody_features.hpp](../cpp_v4/common/prosody_features.hpp) | `V4CT v2`（`S_ctrl` 5 态 + 8 维因果声学韵律/VAD/F0）与 `V4CB`（`S_content` `mode=0/1` 多轮音频+工具分片）紧凑二进制协议 |
| `S_ctrl` 控制分支 | [ctrl_head_ops.hpp](../cpp_v4/thinker/ctrl_head_ops.hpp)<br>[ctrl_head_ops.hip](../cpp_v4/thinker/ctrl_head_ops.hip) | `AudioAdapter(512→2048→2560)` + `EmoEvtProj(1024→2560)` + `ProsodyProj(8→2560)` + 5 态 `AgentStateEmb` + `TurnHead(2560→5)` + 非对称抗抢话/Logit-Adjusted 损失 |
| `S_content` 听觉投影 | [content_audio_ops.hpp](../cpp_v4/thinker/content_audio_ops.hpp)<br>[content_audio_ops.hip](../cpp_v4/thinker/content_audio_ops.hip) | FP32 `ContentAudioProjector`（**精确 14,691,840 参数，单文件 56 MiB**）：连续 2 帧 LFR（`120ms/token`, `8.33 Hz`）拼接 `LN512‖LN512 [1024] → Linear 4096 → SiLU → Linear 2560` + 可学习 `aud_bos/aud_eos[2560]` |
| 单权重五状态引擎 | [dual_state_engine.hpp](../cpp_v4/thinker/dual_state_engine.hpp)<br>[dual_state_engine.cpp](../cpp_v4/thinker/dual_state_engine.cpp)<br>[duplex_v4_cli.cpp](../cpp_v4/thinker/duplex_v4_cli.cpp) | 单权重维护 5 态；`S_ctrl` 挂专属 `MiSS-r8`（含 `Soft Volume Ducking`），`S_content` 恒定 `adapter=nullptr` 零改动，支持 `begin_turn_audio`、`ConfirmedTurn::user_audio_embeds_f16` 零误差音频回滚及 `cer-eval` / `ood-audio` / `golden-audio` |
| MI250 原生训练器 | [duplex_extract_ctrl.cpp](../cpp_v4/train/duplex_extract_ctrl.cpp) / [duplex_train_ctrl.cpp](../cpp_v4/train/duplex_train_ctrl.cpp)<br>[duplex_extract_content.cpp](../cpp_v4/train/duplex_extract_content.cpp) / [duplex_train_content.cpp](../cpp_v4/train/duplex_train_content.cpp) | 依托 `rwkv_bf16_training` 实现全 C++/HIP Stateful TBPTT（`S_ctrl`）与长桶批 `S_sys` 预填训练（`S_content`），内置 G0 / G0-B / G1 自动化门禁 |

---

## 3. `S_content` 零 ASR 听觉语义与多轮对话消融（MI250）

- **Phase B1（听觉对齐）**：官方全量 `AISHELL-1 train`（120,098 条真人普通话，~150h）+ `SmoothConv train`（16,383 条真人自然口语，11.69h）；严格隔离 `AISHELL-1 test`（7,176 句 / 9.98h）仅用于终测。
- **Phase B2（对话 + 思考 + 工具 + 多轮 + 28% 回放）**：3,111 条纯净 `v3-merged` 标准目标多轮对话（实时 `web_search`、情绪/拒答、工具后总结、跨轮指代/半句打断、1,398 条 SmoothConv 真人语音，5 说话人 `dylan/vivian/serena/uncle_fu/eric`）+ **1,200 条（28%）Phase B1 真人听写回放**；20 题 OOD 语音与 3 轮黄金音频采用**严格未见说话人 `ryan`**。

| 实验名称 | 阶段 | 2.9B 主干 | 训练规模 | Val CE / PPL ↓ | `AISHELL-1 test` 零 ASR CER ↓ (500 句 / **全量 7,176 句**) | 未见人 `ryan` 20 题语音 OOD | 20 题纯文本 OOD | 3 轮音频回滚 | 单句耗时 |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_stageb_b1_miss16_w1` | B1 | MiSS-r16 冷启动 | 36.4k | `3.2903 / 26.85` (停滞) | — | — | — | — | — |
| `exp_stageb_b1_frozen_w1` (Ep 2) | B1 | 100% Frozen | 36.4k | `0.2939 / 1.342` | `7.06%` (exact 57.0%) | — | `20/20` | — | 150.2 ms |
| `exp_stageb_b1_frozen_w2` | B1 | 100% Frozen | 66.4k | `0.2641 / 1.302` | `5.24%` (exact 64.8%) | — | `20/20` | — | 151.0 ms |
| **`exp_stageb_b1_frozen_w3`** (B1 最优) | B1 | 100% Frozen | 116.4k | `0.2564 / 1.292` | `4.66%` / **`4.28%`** *(exact **69.2%**, 4,967/7,176)* | — | **`20/20`** | — | **151.2 ms** |
| `exp_stageb_b1_warm_miss16_w3` | B1 | Warm MiSS-r16 | 116.4k | **`0.2289 / 1.257`** | **`3.77%`** *(exact **70.6%**)* | — | `10/20` (严重遗忘) | — | 174.0 ms |
| `exp_stageb_b2_pilot` (0% 回放) | B2 | 100% Frozen | 3.1k B2 | `0.4690 / 1.598` | `266.68%` (听写遗忘) | `20/20` / `20/20` | `20/20` | PASS (`0.0`) | ~150 ms |
| `exp_stageb_b2_miss16_w2` | B2 | Warm MiSS-r16 | 3.1k B2 + 1.2k B1 | `0.5346 / 1.707` | `5.28%` (exact 62.2%) | `20/20` (实体漂移/串轮) | `20/20` | CHECK | 173.3 ms |
| `exp_stageb_b2_champion_w3` (v1) | B2 | 100% Frozen | 3.1k B2 (`max_len=384`) + 1.2k B1 | `0.4579 / 1.581` | `5.41%` / **`5.09%`** *(exact **65.2%**, 4,681/7,176)* | `20/20` / `20/20` (`Python`漂移) | `20/20` | PASS (`0.0`) | 151.4 ms |
| **`exp_stageb_b2_clean_v2_512` 🏆** | **B2** | **100% Frozen** | **3.1k 清洗 B2 (`max_len=512`, 0 丢弃) + 1.2k B1** | **`0.4312 / 1.539`** | `5.64%` / **`5.38%`** *(exact **63.7%**, 4,574/7,176)* | **`20/20` / `20/20` (`Python` 精准)** | **`20/20` (0% 遗忘)** | **PASS (`0.00000000`)** | **148.5 ms** |

**核心结论**：
1. **100% 冻结 2.9B + 56 MiB 投影器完胜主干微调**：Warm-MiSS16 虽能把纯听写 CER 压到 `3.77%`，但会破坏 `v3-merged` 对话/推理能力（纯文本 OOD 暴跌至 `10/20`），B2 恢复后仍在未见语音上出现实体幻觉与跨轮自问自答；纯冻结方案数学上 **0% 遗忘**，B2 验证 CE 创纪录（`0.4312` vs `0.5346`），单句推理快 `15%`，且只需额外 1 个 56 MiB 文件。
2. **28% 真人听写回放 + 干净多轮格式缺一不可**：无回放会遗忘听写模式（`266.68%` CER）；修正 B2 样本尾部重复 `\n\n\n\n`（1,989 条）与工具响应空字段 `"tool":""`（296 条）并放宽 `--max-seq-len 512` 回收全部 224 条长多轮样本后，B2 `val_ce` 从 `0.4579` 降至 **`0.4312`**，且未见说话人语音 OOD 连 `"Python"` 也实现 100% 精准识别。

---

## 4. `S_ctrl` 零 ASR 全双工控制实测（16 路未见真实双声道 WAV）

在严格会话级留出的 **16 组 SmoothConv 真实双声道会话（32 路对话流、14,468 步实时推理）** 上，开启 SenseVoice `24-LFR` HIP Graph + `8 维因果声学韵律/VAD/F0` + `5 态上下文` + `Soft Volume Ducking (0.35×)` + `cmix_sparse="no-fc"`：

| 方案配置 | 停顿不抢话 (`n=77`) ↑ | 说完中位延迟 (`n=253`) ↓ | 附和不误打断 (`n=44`) ↑ | 有效打断召回 (`n=230`) ↑ | 流式单步 `p50 / p95` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| V3 传统固定规则（640ms / 320ms RMS） | `28.6%` (`22/77`) | `602 ms` (`70.4%`) | `65.9%` (`29/44`) | `74.3%` (`171/230`) | N/A |
| **V4.2 `S_ctrl` 冠军 · 均衡预设 🏆** | **`83.1%` (`64/77`)** | **`326 ms`** (`64.4%`) | **`100.0%` (`44/44`)** | **`85.7%` (`197/230`)** | **`16.05 / 16.21 ms`** |
| V4.2 `S_ctrl` 冠军 · 极速预设 | `66.2%` (`51/77`) | **`236 ms` (`75.5%`)** | **`100.0%` (`44/44`)** | **`85.7%` (`197/230`)** | `16.22 / 16.39 ms` |
| V4.2 `S_ctrl` 冠军 · 极致防抢话预设 | **`97.4%` (`75/77`)** | `461 ms` (`45.1%`) | **`100.0%` (`44/44`)** | **`85.7%` (`197/230`)** | **`15.99 / 16.16 ms`** |

---

## 5. 100% 零 ASR 全双工闭环发声完整录音审计（74.55s）

使用 [run_v4_vocal_demo.py](../scripts/run_v4_vocal_demo.py) 连接远端 MI250 纯 C++/HIP 引擎（`v42_ctrl_360ms_miss8` + `exp_stageb_b2_clean_v2_512`）+ 本地 RTX 5070 Ti `Qwen3-TTS`（单干净 Archive 锚点 `m7_09_442.wav` + 锁低 `PredictorGraph T=0.45` + 跨句 ICL 声学尾音续接 + `12ms` 余弦淡入淡出 + `220ms` 自然呼吸停顿）实录 5 幕完整对话，毫秒级轨迹已归档至 [v4_stage_b_zero_asr_demo_timeline.json](../demos/v4_stage_b_zero_asr_demo_timeline.json)：

- **零 ASR 硬验证**：`SENSEVOICE_HIP_ASR = 0` 次、`STAGE_B_ZERO_ASR_CONTENT_GEN = 5` 轮，全部 5 轮 `S_confirmed` 音频记忆回滚误差均为 **`0.00000000`**（上下文历史直接存 `<audio:42tok>` 等连续嵌入）。
- **声色一致性与无硬切审计**：同轮相邻切句基频差 **`0.0 Hz`**（重庆夜游 `269.7 -> 269.7 Hz`、拍照推荐 `285.7 -> 285.7 Hz`），跨轮声纹余弦相似度全部 **`> 0.9905`**，句间自然呼吸停顿 `300–360 ms`，全程零硬切与响度突变。
- **流式性能与波形**：203 步在线 `S_ctrl` **`p50 = 16.25 ms / p95 = 17.16 ms`**；场景 2 多词附和「嗯嗯，好的。」在 `9.04s–9.76s` 即时触发 `0.65×` 礼貌压音并零误断；场景 3 实质抢话（`320.0ms` `P(BI)=0.987` + `20ms` 余弦淡出）后仅 `289.2ms` 完成尾句切轮；**全程零非预期抢话重叠**。
- **端到端语音语义贯通**：第 1 轮稳住 `850ms` 犹豫停顿并直接从 42 个音频 token 触发 `web_search` 实查成都小阵雨 `4–8°C`；第 2 轮规划成都两日避雨行程、被抢话后精确回滚未播句；第 3–4 轮直接听懂改去重庆并从纯音频记忆零泄漏指代南山月亮湾与洪崖洞傍晚拍照（附带三脚架建议）；第 5 轮倾诉加班自动切换 `[关切]` 语气安慰。

---

## 6. HuggingFace 晋级必要权重（`RWKV-Agent-Lab/RWKV-Duplex-OpenSource`）与复现命令

| 权重路径 | 体积 | SHA-256（前 16 位） | 用途 |
| :--- | :---: | :---: | :--- |
| `rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth` | 5.49 GiB | `1bb7c246302f0123` | 冻结共享 RWKV-7 2.9B 主干 |
| `sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors` | 449 MiB | `fcc3d3e36b2a035f` | SenseVoice 连续声学编码器（无 CTC） |
| `v42_ctrl_360ms_miss8/ctrl_adapter_best.pth` + `ctrl_miss_best.pth` | 39.3 MiB | `3b82c371e5fe7a79` / `2c70120dcb7758ab` | 0-ASR 全双工控制态 `S_ctrl` |
| `v4_stage_b_content_frozen/content_proj_best.pth` | 56.1 MiB | `9e3246adf45b50c4` | 0-ASR 内容态 `S_content` 听觉投影器（`clean_v2_512`） |
| `Qwen3-TTS-12Hz-1.7B-Base/` | 4.33 GiB | — | 24kHz 语音合成模型 |

```bash
# 1. 下载全部必要权重（无任何训练数据）
hf download RWKV-Agent-Lab/RWKV-Duplex-OpenSource --local-dir models

# 2. 编译纯 C++/HIP (或 -DRWKV_GPU_BACKEND=CUDA) 零 PyTorch 二进制
cmake -S . -B build -DRWKV_GPU_BACKEND=HIP -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target duplex_extract_ctrl duplex_train_ctrl duplex_extract_content duplex_train_content duplex_v4_cli

# 3. G0 / G0-B 数值梯度与训推一致自检
LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH ./build/duplex_train_ctrl \
  --model models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth --self-test-only
LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH ./build/duplex_train_content \
  --model models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth --vocab src/rwkv/rwkv_vocab_v20230424.txt --self-test-only

# 4. 3 轮纯零 ASR 音频记忆回滚验收 & 全量 7,176 句 AISHELL-1 test 评测
RWKV_HIP_ADAPTER_OPT=1 LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH ./build/duplex_v4_cli \
  --mode golden-audio \
  --model models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --sensevoice models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors \
  --ctrl-adapter models/v42_ctrl_360ms_miss8/ctrl_adapter_best.pth \
  --ctrl-miss models/v42_ctrl_360ms_miss8/ctrl_miss_best.pth \
  --content-proj models/v4_stage_b_content_frozen/content_proj_best.pth \
  --json golden_audio_3.jsonl --cmix-sparse no-fc
```
