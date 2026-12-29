# `all_rwkv/` — 100% Pure `RWKV-7` End-to-End Bilingual Full-Duplex Stack (`0` Attention Layers, `0` Borrowed Weights)

本目录实现了从 **`16 kHz` 麦克风波形输入** 到 **`24 kHz` 扬声器波形输出** 全链路 **`0` 层自注意力、`0` 层交叉注意力、`0` 转置卷积棋盘格上采样、`0` 外部拆借权重、推理期 `0` `qwen_tts` / `transformers` 导入** 的 **100% 纯血 `RWKV-7` 双语全双工语音对话系统（`All-RWKV v4 Pure`，整机单卡总显存 `< 4.0 GiB`）**：

- **纯 `RWKV-7` 听觉与全双工大脑侧**：
  - `all_rwkv/ear/` + [../cpp_v4/audio/rwkv_ear_ops.hip](../cpp_v4/audio/rwkv_ear_ops.hip)：24 层 `0.4B`（及 12 层 `0.1B`）纯因果抗噪 `RWKV-7` 听觉编码器 `RwkvCausalEar`（`0` 层自注意力、`0` 外部拆借层、`0% CTC` 文字解码）；
  - `all_rwkv/duplex/` + `all_rwkv/scripts/`：双语 + 双人重叠打断全双工大脑（`S_content`）与双声道立体声 5 态仲裁器（`S_ctrl`）训练流水线。
- **100% 纯 `RWKV-7` 单调时长对齐流匹配声学模型与频谱逆变换 `24 kHz` 声码器（`all_rwkv/talker/`，`All-RWKV v4 Pure`）**：
  - **[talker/pure_rwkv_melflow.py](talker/pure_rwkv_melflow.py)**（`Rwkv7MelFlowTTS` V6，`134.57M` 纯 `RWKV-7` 参数）：
    - 采用 **连续 `100-bin Log-Mel (93.75 Hz)` + 单调对齐搜索（C++ OpenMP `MAS` Viterbi 动态规划）+ 累加时长取整（`100%` 音素硬保证 `dur_i >= 1` 帧，物理上 `0%` 提前截断可能）+ 共享先验条件流匹配（`Shared-Prior OT-CFM`）**；
    - 由 **6 层双向纯 `RWKV-7` 音素编码器 + 3 层双向纯 `RWKV-7` 时长预测器 + 12 层 U-Net `AdaLN-Zero` 双向纯 `RWKV-7` 速度场网络** 组成（`0` 层自注意力、`0` 层交叉注意力、`0` 外借权重）；训练期采用末段加密采样（`t = sin(0.5*pi*u)`）直通 `24 kHz` 原生无损录音棚波形梅尔分片，推理期采用 **FP32 二阶中点（`Midpoint`）求解器 + 反向余弦细分时间网格**，消除末步欧拉跳跃与静音段呼吸底噪。
  - **[talker/pure_rwkv_vocos.py](talker/pure_rwkv_vocos.py)**（`Rwkv7VocosVocoder` V2，`48.0M` 纯 `RWKV-7` + `ConvNeXt` 相位旋转 `iSTFT` 参数）：
    - 彻底摒弃时域 `ConvTranspose1d` 上采样与传统 `iSTFT` 声码器的静态相位直出头，采用 **平移等变瞬时角频率旋转积分器（`dphi = omega_bin + pi*tanh(if_head)` 连续累加 + 有界群延迟偏移 `gd_head`，全 FP32 谐波头）+ 解析 `torch.istft`**，从物理结构上根除 `hop=256 (93.75 Hz)` 帧率周期脉冲电音与 `2-12 kHz` 随机相位沙沙底噪；
    - 配合五尺度（`128..2048`）复数谱损失、反卷绕瞬时频率/群延迟（`Anti-Wrapping IAF/GD`）相位导数损失、重叠相加自洽损失，以及 **三维真复数谱判别器（`Complex MS-STFTD`）+ 扩展多周期判别器（`MPD 2..23`）Hinge-GAN** 在原生 `24 kHz` 无损录音棚波形上训练，实测 `93.75 Hz` 调制峰从 `23.08 dB` 压低至 **`4.39 dB`**（与真人原版录音棚 `6.33 dB` 同级），高频谱平坦度噪声降至真人基线水平；
    - 同时保留 [talker/pure_rwkv_talker.py](talker/pure_rwkv_talker.py)（`Rwkv7PureTalkerV5`）与 [talker/pure_rwkv_vocoder.py](talker/pure_rwkv_vocoder.py)（`Rwkv7CausalVocoder`）向后兼容支持。

> [!IMPORTANT]
> **架构核心说明：本系统既不是外部 VAD 切轮，也不是 CTC ASR 文字转写级联！**
> 1. **为何在 `ear/train_stage0_ear_ddp.py` 中能看到 `CTCLoss`？**
>    - `RwkvCausalEar` 在 Stage-0 采用 **“干净语音喂双向老师、双人重叠带噪语音喂单向因果 `RWKV-7` 学生”** 的抗噪解耦特征蒸馏：核心监督目标是直接蒸馏 **`512` 维连续声学隐向量（`loss_ac`）** 与 **`1024` 维副语言情绪/声学事件前缀向量（`loss_pref`）**。
>    - 训练期的 `ctc_head`（`loss_ctc_seq`）**仅作为防止单向 RNN 隐状态在强人声重叠下发生时间轴向后漂移的辅助音素时间锚点正则项**。
>    - 在运行 [ear/export_ear_safetensors.py](ear/export_ear_safetensors.py) 导出部署权重时，**`ctc_head` 被直接剥离丢弃**！C++ 原生算子 [../cpp_v4/audio/rwkv_ear_ops.hip](../cpp_v4/audio/rwkv_ear_ops.hip) 与推理引擎 [../cpp_v4/thinker/dual_state_engine.cpp](../cpp_v4/thinker/dual_state_engine.cpp) 中**不存在任何 CTC 分类头、无文字解码、无词表转写**，耳朵输出的连续浮点向量直接注入 `RWKV-7 1.5B` 第 0 层。
> 2. **全双工重叠、附和压音与打断精确回滚在哪里训练与执行？**
>    - 真正的全双工五状态控制（`S_ctrl`）与零 ASR 连续音频口语大脑（`S_content`）由 `duplex/` 与 `scripts/` 构建双声道立体声重叠会话与双轮打断语料后，交由 **C++ 原生 `rwkv-lightning` BF16 训练引擎**（[../cpp_v4/train/duplex_train_ctrl.cpp](../cpp_v4/train/duplex_train_ctrl.cpp) 与 [../cpp_v4/train/duplex_train_content.cpp](../cpp_v4/train/duplex_train_content.cpp)）完成端到端训练。

---

## 纯 `RWKV-7` 听觉与全双工大脑训练全景

```mermaid
flowchart LR
    subgraph S0["Stage 0: 100% 纯 RWKV-7 抗噪因果耳朵 (all_rwkv/ear/)"]
        CleanWav["干净双语音频"] --> Teacher["双向教师编码器 (仅训练期离线算 Loss)"]
        NoisyWav["82% 双人重叠 (2.5~18dB)<br/>+ 房间混响带噪音频"] --> Ear04B["RwkvCausalEar-0.4B<br/>(24层 1024D 纯因果 RWKV-7, 0层自注意力)"]
        Teacher -->|"蒸馏 512D 连续声学 + 1024D 情绪前缀<br/>(+ 训练期辅助时间锚点, 导出即剥离)"| Ear04B
    end

    subgraph S23["Stage 2 & 3: 100% 纯 RWKV-7 零 ASR 大脑与 5 态仲裁 (cpp_v4/train/)"]
        Ear04B -->|"导出无 CTC 头 .safetensors<br/>提取连续嵌入分片 (.v4cb / .v4ctrl)"| Brain["RWKV-7 1.5B 单权重五状态引擎 (0层自注意力)"]
        Brain --> S_ctrl["Stage 3: S_ctrl 5类全双工仲裁器<br/>(双声道真人重叠 + 8维因果 F0 韵律, Stateful TBPTT)"]
        Brain --> S_content["Stage 2-B1/B2: S_content 零 ASR 口语大脑<br/>(ContentAudioProjector + 双轮带噪打断 Ortho-LoRA r=32)"]
    end
```

---

## 目录模块与核心代码索引

| 子目录 / 脚本 | 模块职责 | 关键技术设计 |
| :--- | :--- | :--- |
| **[ear/model.py](ear/model.py)**<br>**[ear/wkv7_cuda.py](ear/wkv7_cuda.py)** | 100% 纯因果 `RWKV-7` 听觉编码器（`0.1B` 12L / `0.4B` 24L `1024D`） | `80-bin Log-Mel` + `LFR (m=7, n=6, 60ms/帧)` → 线性 `Stem` → 24 层单向 `RWKV-7`（原生 CUDA `wkv7` 算子，`lookahead = 0`，`0` 层自注意力）→ 输出 `512D` 连续声学流与 `1024D` 情绪/事件前缀向量。 |
| **[ear/bilingual_audio_dataset.py](ear/bilingual_audio_dataset.py)**<br>**[ear/train_stage0_ear_ddp.py](ear/train_stage0_ear_ddp.py)** | 干净教师 / 双人重叠学生抗噪解耦蒸馏 | 同时产出配对的 `lfr_clean_560`（喂教师）与 `lfr_560`（`82%` 概率叠加 `2.5~18 dB` 竞争说话人重叠、早期反射混响与 `-34~-1 dBFS` 跨增益，喂学生），让单向 `RWKV-7` 状态直接具备循环人声分离与降噪能力。 |
| **[ear/export_ear_safetensors.py](ear/export_ear_safetensors.py)**<br>**[../cpp_v4/audio/rwkv_ear_ops.hip](../cpp_v4/audio/rwkv_ear_ops.hip)** | 剥离训练辅助头并对接 C++ 原生 GPU 流式推理 | 导出时彻底丢弃 `ctc_head`，写出带 `ear.arch_version` 元数据的紧凑 BF16 `.safetensors`，由 C++ `RwkvCausalEarGpu` 按 `80 ms` 增量状态流式执行。 |
| **[duplex/build_bilingual_duplex_data.py](duplex/build_bilingual_duplex_data.py)** | 中英/混语全双工大脑与双声道控制数据集构建 | 构建：① `S_content` 零 ASR 听写（B1）与多轮口语/联网搜索/`wait`/`repeat` 恢复（B2）清单；② `S_ctrl` 双声道立体声 `16 kHz` 会话（融合 `SmoothConv` 真人重叠对话与双语附和/硬停顿/打断/背景人声拒识立体声会话）。 |
| **[scripts/build_v4_noisy_overlap_bilingual.py](scripts/build_v4_noisy_overlap_bilingual.py)**<br>**[scripts/run_4gpu_v4_allrwkv_duplex.sh](scripts/run_4gpu_v4_allrwkv_duplex.sh)** | `All-RWKV v2` 带噪重叠与双轮打断端到端微调脚本 | 解包 `Puff-v2 1.5B` BF16 底座 → 合成 `9,600` 条带竞争人声重叠的单轮与**双轮中途打断切题/否定/追问**音频 → 4 卡并行通过 `RwkvCausalEar-0.4B` 提取 `.v4cb` 连续特征 → C++ 训练 `S_content V4`（`Ortho-LoRA r=32` 合模并 W8A16 量化）与 `S_ctrl V3`。 |
| **[talker/pure_rwkv_melflow.py](talker/pure_rwkv_melflow.py)**<br>**[talker/train_pure_melflow_ddp.py](talker/train_pure_melflow_ddp.py)**<br>**[talker/extract_melflow_shards_ddp.py](talker/extract_melflow_shards_ddp.py)** | 100% 纯 `RWKV-7` 单调时长对齐流匹配声学模型 `Rwkv7MelFlowTTS` V6（`134.57M`，`0` 注意力、`0` 外借权重、`0%` 截断） | 6L 双向纯 `RWKV-7` 音素编码器 + C++ OpenMP `MAS` 单调对齐 + 3L 双向纯 `RWKV-7` 时长预测器 + 12L U-Net `AdaLN-Zero` 双向纯 `RWKV-7` `Prior-Centered OT-CFM`（`DNSMOS >= 3.35` 净化语料 + FP32 `EMA=0.9985` 微调）。 |
| **[talker/pure_rwkv_vocos.py](talker/pure_rwkv_vocos.py)**<br>**[talker/train_pure_vocos_ddp.py](talker/train_pure_vocos_ddp.py)** | 100% 纯 `RWKV-7` + `ConvNeXt` 频谱逆变换 `24 kHz` 声码器 `Rwkv7VocosVocoder`（`47.68M`，`0` `ConvTranspose1d`） | `93.75 Hz` `100-bin` Slaney Log-Mel → 8 层双向纯 `RWKV-7` + `ConvNeXt1d` → 对数幅度与瞬时相位解析 `torch.istft` 波形合成 + `MPD/MRD` 对抗精修（`val_mel_l1 = 0.2139`，根除金属电音）。 |
| **[talker/pure_rwkv_talker.py](talker/pure_rwkv_talker.py)**<br>**[talker/pure_rwkv_vocoder.py](talker/pure_rwkv_vocoder.py)** | `V5` 离散 RVQ 纯因果 `RWKV-7` 声学与时域声码器参考实现 | 24L + 4L + 6L 纯因果 `Rwkv7PureTalkerV5` 与 12L 因果 `SnakeBeta` `Rwkv7CausalVocoder`。 |
| **[talker/pure_data_optim.py](talker/pure_data_optim.py)** | 零外部依赖 `Muon` 优化器与双语声学数据加载组件 | 不依赖任何外部 TTS 库，提供 8 角色 ECAPA 声纹库加载与纯血从头训练基础设施。 |
