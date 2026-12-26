# RWKV-7 0.4B 12Hz 流式 Talker（Active Research / 正在研究的方向）

> [!WARNING]
> **🚧 正在研究的方向（Work in Progress · 实验分支，非生产推荐栈）**
>
> 本目录属于实验研究分支 `research/rwkv7-12hz-talker`，探索使用 **纯线性 $O(1)$ 状态 RWKV-7 0.4B** 替换 `Qwen3-TTS-12Hz-0.6B`，以进一步压低流式 TTS 显存（W8A16 下总计 `0.77 GiB`）并消除自回归音频 KV Cache 随长度线性增长的问题。
>
> **当前结论（如实披露）**：V3 基座版相比早期 25h V1 PoC 已有质的飞跃（CER 从 `23.42%` 降至 `4.05%–4.95%`，彻底解决了发紧/力竭感，ECAPA 达 `0.9925–0.9932`），但**在主观听感纯净度、高频丝滑度与语义断句演技上，仍落后于原版 `Qwen3-TTS-12Hz-0.6B-Anime8`（同测试集 CER `0.90%`）**。
>
> 如需稳定生产部署与当前最高音质，请使用 `main` 分支默认的 `Qwen3-TTS-12Hz-0.6B-Anime8` 栈。

---

## 一、研究背景与核心架构（V3 Foundation Talker）

在 `RWKV-Duplex` 生产栈中，LLM 主干已压缩至 `2.47 GiB`（1.5B W8A16），而外部 `Qwen3-TTS-12Hz-0.6B-Anime8` 仍占 `2.10 GiB`。本实验探索将 12Hz 16-RVQ 流式声学建模迁移到 **RWKV-7 0.4B**：

1. **主干（`RWKV-7 0.4B`, 24L, `D=1024`, `H=16`, `N=64`）**：恒定 $O(1)$ 音频循环状态，无音频 KV Cache 增长；推理时可裁剪未使用的 65K 文本词表，部署参数量 **`487.1M`**。
2. **拼音音素对齐 + 6 层 Cached-KV Cross-Attention**：使用扁平子音节 `[声母, 韵母, 声调]` + 中英数字/标点词表（`g2p_zh.py`），经 3 层 `PinyinEncoder` 送入 `(2, 6, 10, 14, 18, 22)` 层的 `CrossAttnGate`，并从 Step 1 引入 10% Classifier-Free Guidance（CFG）文本丢弃。
3. **通用 ECAPA 说话人条件 + 角色残差槽**：支持连续 1024 维 L2 归一化 ECAPA 向量（Zero-Shot 克隆）及 Stage 2 可选 8 角色残差嵌入（`anime_spk_delta`）。
4. **复用预训练 5 层 `CodePredictor`（`D=1024`, `141.6M`）**：直接加载 `Qwen3-TTS-12Hz-0.6B-Anime8` 的 5 层声学残差预测器与 16-RVQ 声学嵌入，避免 V1 PoC 从零训练小深度头带来的底噪发闷与力竭感。
5. **Lightning 激进全量训练配方（`train_v3_ddp.py`）**：
   - **Muon**（5 步五次 Newton-Schulz 正交化 Nesterov 动量，FP32 预归一化，Q/K/V 拼接投影独立正交化，覆盖 `338.6M` 2D 隐藏矩阵）+ **Decoupled AdamW**（`148.4M`，`att.w0` 采用 2× LR，预训练 `CodePredictor` 低 LR）。
   - **WSD `1-sqrt` 退火调度**（Warmup → Constant Plateau 自动落盘 `stable_end.pt` → `1 - sqrt(prog)` 冷却）+ **Spike Guard**（分离 `optimizer_step` 与 `global_step`，自动拦截异常脏 batch）。
6. **V3.1 审计修复（100% 兼容既有 V3 `.pt` 权重加载）**：
   - **`ue -> ve` 韵母恢复与前端规范化（`g2p_zh.py`）**：在不改变 `VOCAB_SIZE`（`106`）的前提下将 `jue/que/xue/yue` 共 228 个常用汉字从 `<F_other>` 恢复至 `F_ve`，启用 `tone_sandhi=True` 三声变调，并修复四位年份（`2026 -> 二零二六`）、前导零（`05 -> 零五`）、负数（`-3 -> 负三`）与英文连字符（`Wi-Fi` 不误拆为逗号）处理。
   - **平移不变对数概率 CFG 与条件 EOS 保真（`model_v3.py`, `model.py`）**：先做 `log_softmax` 再进行 CFG 外推，并通过语音 `logsumexp` 精确保持条件结束概率 $P_c(\text{EOS})$ 不随 CFG 缩放或对数均值偏移失真。
   - **`7.05×` `talker.model.norm` 桥接对齐（`model_v3.py`）**：从 Qwen3-TTS 预训练权重读取 `talker.model.norm.weight`（RMS $\approx 7.05$）初始化 `cp_in_ln.weight`（`bias=0`），并兼容 `small_to_mtp_projection`。
   - **Stage 2 跨卡去重分片与 Zero-Shot 保持（`train_v3_ddp.py`）**：每个 epoch 先对单副本语料确定性洗牌并按 `rank::world_size` 分片后再分趟重复（彻底消除同一 microbatch 内重复样本碰撞），默认开启 `--anime-spk-drop 0.20` 随机置零角色残差 ID 以保持 `spk_proj` 的纯 ECAPA Zero-Shot 泛化。

---

## 二、阶段性实测进展（同 8 条 OOD 句子 A/B 对比）

测试集为 8 角色完全 OOD 中文/中英混合/数字句（三月七 / 芙宁娜 / 流萤 / 卡芙卡 / 银狼 / 钟离 / 丹恒 / 砂金，222 字，涵盖 `4.5G`、`300毫秒`、小数温度、古风与情绪对白）：

| 方案版本 | 训练数据 | SenseVoice CER | Pinyin PER | ECAPA Top-1 / Cos | 显存（含 12Hz ST） | 主观听感审计结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **V1 PoC（25h，2L 小深度头）** | 25h 合成 + 3.4h Anime8 | `23.42%` | `15.94%` | `8/8 (0.9884)` | `1.12 GiB` BF16 | 发紧、力竭喘不上气、底噪发闷 |
| **V3 Stage 1 终版（纯 Zero-Shot）** | **1,368h Emilia-ZH**（0s Anime） | `18.92%` | `15.07%` | **`8/8 (0.9887)`** | `1.23 GiB` BF16 / **`0.77 GiB` W8A16** | 力竭感彻底消失，卡芙卡 `0%` CER，偶发尾词 EOS 抖动 |
| **V3 Stage 2A（`temp_rest=0.85`）** | Stage 1 + 3.4h 棚录 Anime8 (50/50) | `4.95%` (`11/222`) | `5.51%` | `8/8 (0.9925)` | 同上 | 8/8 无重复/无卡顿，4/8 角色 `0.0%` CER，但仍带轻微颗粒感 |
| **V3 Stage 2A（Qwen 同款 `temp_rest=0.45`）** | 同上 | **`4.05%` (`9/222`)** | `5.80%` | `8/8 (0.9908)` | 同上 | 高频更通透（`>4kHz: 5.2% → 6.6%`），但顺滑度仍弱于原版 Qwen |
| **V3 Stage 2B（WSD `1-sqrt` 冷却双模）** | Stage 1 + 3.4h 棚录 Anime8 (25/75) | **`4.05%`** / Zero-Shot `8.11%` | `5.94%` | **`8/8 (0.9931)`**（Zero-Shot `0.9930`） | 同上 | 兼顾 Anime8 与 Zero-Shot，偶发轻气音 |
| **原版 `Qwen3-TTS-12Hz-0.6B-Anime8`（对照）** | 百万小时级预训练 + 3.4h Anime8 | **`0.90%` (`2/222`)** | **`4.35%`** | `8/8 (0.9902)` | `2.10 GiB` | **当前音质天花板**：24-bit 棚录级丝滑质感、自然演技与完美断句 |

### RTX 5070 Ti 全链路 CUDA-Graph 推理基准（`bench_v3_rtx5070ti.py`）

将 `RWKV-7 0.4B (24L) + 6L Cached-KV XAttn + 静态 KV 5L CodePredictor (15 步)` 融进单次 CUDA Graph，与原生 HF `DynamicCache` 16 层 RVQ 码字校验 **`exact_16_codes_match = True, max_x_diff = 0.000000`**：

| 推理模式（RTX 5070 Ti, BF16） | Eager 单帧耗时 | **CUDA-Graph 单帧耗时** | 加速比 | RTF（1 帧 = 80 ms） | 4 帧首包 TTFA（含 12Hz ST `22.1 ms`） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No-CFG (`B=1`)** | `114.89 ms/f` | **`12.60 ms/f`** | **9.12×** | `0.1575`（6.35× 实时） | **`72.5 ms`** |
| **CFG (`B=2`)** | `108.73 ms/f` | **`14.64 ms/f`** | **7.43×** | `0.1830`（5.46× 实时） | **`80.7 ms`** |

---

## 三、差距复盘与下一阶段 V4 研究路线（Planned）

经同屏盲听与声学诊断，当前 V3 与原版 `Qwen3-TTS-0.6B-Anime8` 之间的核心差距来自三个明确根因，也是本分支下一步 **V4** 的攻关方向：

1. **Emilia-ZH MP3 音质污染了预训练 `CodePredictor`**：Stage 1 解冻 `CodePredictor` 训练 1,368h 播客/视频 MP3，将原版百万小时棚录级声学头“洗糙”，后续 3.4h Anime8 无法完全恢复 → **V4 方案：100% 冻结原版 `Qwen3-TTS-0.6B-Anime8` 的 `CodePredictor`，不碰脏 MP3**。
2. **纯拼音编码器丢失汉字语义（语义盲）**：V3 冻结并绕过了 RWKV-7 0.4B 预训练的 65K 中文词表，只靠从零训的 3 层拼音编码器读音，导致偶发机械断词与情绪张力不足 → **V4 方案：激活 RWKV-7 原生 24 层中文语义 Prefill，与 `[I, F, T]` 拼音双轨融合进 Cross-Attention**。
3. **纯净领域数据不足且未对齐老师隐空间**：→ **V4 方案：在 MI250 上用原版 `Qwen3-TTS-0.6B-Anime8` 批量合成 80–100h 棚录级多句式语料（混合 3.4h 真实 `anime8_curated`），训练时并行跑冻结 Qwen 老师进行 `Hidden-State (MSE+Cosine)` + `g0 Soft-Logit KL` 联合蒸馏，把 RWKV-7 输出精准对齐进冻结原版 `CodePredictor` 的输入流形**。

---

## 四、目录文件说明

| 文件 | 用途 |
| :--- | :--- |
| `model_v3.py` | V3 基座模型：`RWKV7FoundationTalker12Hz`（RWKV-7 0.4B + 6L XAttn + ECAPA + 预训练 5L `CodePredictor`） |
| `train_v3_ddp.py` | 4× MI250 XGMI DDP 全量训练器（Muon + Decoupled AdamW + WSD `1-sqrt` + Spike Guard + 分片低内存加载） |
| `tokenize_emilia_mi250.py` | 8× MI250 并行流式编码 `Emilia-ZH`（内存 MP3 解码 + `DNSMOS>=3.15` 过滤 + 12Hz 16-RVQ + ECAPA 打包） |
| `eval_v3.py` | V3 OOD 8 角色合成与声学指标评测（`pause%` / `dyn_dB` / `>4kHz%`，支持 `--use-anime-delta` 与纯 Zero-Shot） |
| `bench_v3_rtx5070ti.py` | RTX 5070 Ti 全链路 CUDA-Graph（含静态 KV 15 步 `CodePredictor`）精度校验与延迟/显存基准 |
| `g2p_zh.py` | 中文扁平 `[声母, 韵母, 声调]` 拼音 + 中英数字/标点音素化器 |
| `wkv7_hip_op.py` | AMD MI250 ROCm/HIP 原生 WKV-7 前向/反向自定义算子 |
| `eval_cer_local.py` / `eval_ecapa_local.py` | 本地 SenseVoice CER / Pinyin PER 与 ECAPA-TDNN 说话人相似度自动评测脚本 |
| `model.py` / `train_talker.py` / `eval_talker.py` / `synth_distill_codes.py` / `tokenizer.py` | 早期 V1/V2 PoC 基线模型、训练、评测与教师码本合成脚本（保留作消融对照） |

---

## 五、复现命令参考（4× MI250 + 本地 RTX 5070 Ti）

```bash
# 1. 8x MI250 流式编码 Emilia-ZH（每张卡并行处理 3 个 shard）
python scripts/rwkv7_talker/tokenize_emilia_mi250.py --help

# 2. 4x MI250 Stage 1 基座预训练（Muon+AdamW + WSD 1-sqrt + Spike Guard）
HIP_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/rwkv7_talker/train_v3_ddp.py \
  --emilia-dir ~/rwkv-talker-poc/data/emilia_12hz \
  --out-dir ~/rwkv-talker-poc/runs/v3_foundation_s1 \
  --epochs 1 --batch-size 18 --grad-accum 2 --opt-mode muon_adamw \
  --lr-muon-bb 6.0e-4 --lr-muon-new 1.2e-3 --lr-adam-bb 1.5e-4 --lr-adam-new 4.0e-4 --lr-cp 1.5e-4

# 3. 4x MI250 Stage 2 棚录 Anime8 SFT（混合 Emilia 回放）
HIP_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/rwkv7_talker/train_v3_ddp.py \
  --init-ckpt ~/rwkv-talker-poc/runs/v3_foundation_s1/best.pt \
  --anime-train ~/rwkv-talker-poc/data/anime8_curated/train_codes.jsonl --anime-repeat 8 \
  --emilia-dir ~/rwkv-talker-poc/data/emilia_12hz --max-emilia-shards 1 \
  --out-dir ~/rwkv-talker-poc/runs/v3_anime8_s2 \
  --epochs 2 --batch-size 16 --grad-accum 2 --opt-mode muon_adamw \
  --lr-muon-bb 1.8e-4 --lr-muon-new 3.6e-4 --lr-adam-bb 5.0e-5 --lr-adam-new 1.5e-4 --lr-cp 4.0e-5 \
  --audio-drop-fine 0.0

# 4. 本地 RTX 5070 Ti CUDA-Graph 单帧耗时与静态 KV 精度验证
.venv-export/bin/python -u scripts/rwkv7_talker/bench_v3_rtx5070ti.py
```
