# `all_rwkv/` — Pure `RWKV-7` Causal Ear (`0` Self-Attention Layers) & Bilingual Full-Duplex Training Pipeline

本目录实现了 **100% 纯 `RWKV-7`（`0` 层自注意力、零外部拆借神经网络层）中英双语（普通话 + 英语 + 中英混杂 Code-Switching）因果听觉编码器 `RwkvCausalEar`** 与 **双语全双工五状态大脑/仲裁数据构建管线**。

- **`main` 主分支已正式合入部分（100% 纯 `RWKV-7` 听觉与全双工大脑侧）**：
  - `all_rwkv/ear/` + [../cpp_v4/audio/rwkv_ear_ops.hip](../cpp_v4/audio/rwkv_ear_ops.hip)：24 层 `0.4B`（及 12 层 `0.1B`）纯因果 `RWKV-7` 听觉编码器，推理期 **`0` 层自注意力、`0` 外部拆借层、`0% CTC` 文字解码**；
  - `all_rwkv/duplex/` + `all_rwkv/scripts/`：双语 + 双人重叠打断全双工大脑（`S_content`）与双声道立体声 5 态仲裁器（`S_ctrl`）训练流水线。
- **`feat/all-rwkv-bilingual-duplex` 实验分支专属部分（实验性混合解码嘴巴 `Rwkv7TalkerV4`）**：
  - [`all_rwkv/talker/`](https://github.com/w1c2j3/RWKV-Duplex/tree/feat/all-rwkv-bilingual-duplex/all_rwkv/talker)：将 TTS 时间轴主干替换为 24 层 `RWKV-7 0.4B`（配合双 `CUDAGraph` 流式生成），但当前版本仍保留 6 层音素 `CrossAttnGate` 并复用冻结了 `Qwen3-TTS` 的 5 层 `CodePredictor`（RVQ `1..15` 细码本深度解码头）与 `12.5 Hz` `speech_tokenizer` 声码器；完全不借助外部解码器与声码器的纯 `RWKV-7` 语音合成器正在独立研发中，因此暂不合入 `main`。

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
| **[`talker/`（实验分支）](https://github.com/w1c2j3/RWKV-Duplex/tree/feat/all-rwkv-bilingual-duplex/all_rwkv/talker)** | `Rwkv7TalkerV4`（实验性 `12.5 Hz` 双语 8 角色流式合成器） | 24 层 `RWKV-7 0.4B` 时间轴主干 + 6 层 `CrossAttnGate` + 冻结 `Qwen3-TTS CodePredictor` 细码本深度头与 `12Hz` 声码器（纯 `RWKV-7` 深度头与声码器研发分支）。 |
