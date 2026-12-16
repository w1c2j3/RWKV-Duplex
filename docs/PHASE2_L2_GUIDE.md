# Phase 2 L2 训练、量化与本地部署手册

本手册记录 **RWKV-7 G1n 2.9B** 从 SmoothConv 双声道中文对话数据预处理、Colab L4/A100 三阶段微调、零 PyTorch 本地合并量化，到本地 RTX 消费级 GPU 实时运行的完整复现流程。

---

只运行推理时，按 [README 的下载步骤](../README.md#第-3-步下载权重) 获取成品模型和音频包即可，无需重新训练、合并或量化。

## 1. 训练架构与时间片协议

Phase 2 L2 使用严格一致的 **360 ms 时间片交错协议**（定义于 `src/rwkv_duplex/protocol/timeslice.py`）：

- **声学前端**：冻结 `FunAudioLLM/SenseVoiceSmall` SAN-M 编码器（16.67 Hz，60 ms/帧，512 维），采用 1.80 s 严格因果左窗口（4 个历史片 + 1 个当前片，零未来前瞻）。
- **因果投影层（`CausalAudioProjector`）**：步长 2 的因果 Conv1d（6 原始帧 → 3 音频 Token @ 8.33 Hz）+ LayerNorm + GELU MLP（512 → 2560），含可学习 `out_scale` 缩放因子直接对齐 RWKV-7 `emb.weight` 范数（pre-`ln0` 注入）。
- **词表尾部控制 Token（`65530..65535`）**：
  - `65530`: `<|a_start|>`、`65531`: `<|a_end|>`
  - `65532`: `<|incomplete|>`（用户说话未完 / 抢话）
  - `65533`: `<|ignore|>`（静音 / 背景噪声 / 附和）
  - `65534`: `<|response|>`（轮到助手开口回复）
  - `65535`: `<|interrupted|>`（回复被用户打断）
  - `0`: `<|eot|>`（正常说完结束）
- **单切片 Token 排列**：
  ```text
  <|a_start|> [audio_tok_0, audio_tok_1, audio_tok_2] <|a_end|> <ctrl_token> [assistant_text_tokens...]
  ```

---

## 2. 云端三阶段微调（Colab L4 / A100）

入口脚本：`scripts/colab_l2_job.py`（底层调用 `prepare_smoothconv.py`、`train_l2.py`、`export_l2_bundle.py`）。

### 推荐训练配方（已在 Colab L4 24 GB 验证，峰值显存 10.6 GB）

```bash
python scripts/colab_l2_job.py \
  --work-dir /content/rwkv_l2_work \
  --run-name run_l2_full \
  --max-clips 500 \
  --stage1-steps 300 \
  --stage2-steps 600 \
  --stage3-steps 300 \
  --micro-batch-size 4 \
  --grad-accum 4 \
  --lora-rank 32 \
  --lr-stage1 2e-4 \
  --lr-lora-stage2 2e-5 \
  --lr-proj-stage2 5e-5 \
  --lr-lora-stage3 1e-5 \
  --lr-proj-stage3 2e-5
```

- **Stage 2.1（冻结主干）**：仅训练 `CausalAudioProjector` 与 6 个控制 Token 嵌入/输出行，快速完成模态对齐。
- **Stage 2.2（LoRA `r=32`）**：联合微调主干低秩适配器与投影层，控制准确率从 86.1% 提升至 90.4%。
- **Stage 2.3（+ `L_PID` 正则）**：对静音 `<|ignore|>` 切片施加状态恒等正则（`pid_loss.py`），在保持 90.3% 控制准确率的同时防止长静音冲刷 RWKV-7 递归记忆。

> **工程避坑提示（Colab）**：
> - `emb.weight` 与 `head.weight` 的控制行参数组必须设 `weight_decay=0.0`，否则 AdamW 会对冻结词表 `0..65529` 产生权重衰减漂移。
> - 训练脚本会自动将 `rwkv_duplex` 权重增量导出为紧凑的 `l2_delta.npz`（~90 MB），避免直接下载 5.5 GB 完整 `.pth` 触发 Colab Jupyter 内存溢出。

---

## 3. 零 PyTorch 本地合并与 W8A16 量化

只在需要自行合并时执行本节。以下命令从仓库根目录下载 G1n 2.9B 底座和作者发布的 L2 增量。已有底座或自己训练的增量时，跳过对应的 `wget` 命令，并在合并时指定实际文件路径。

```bash
mkdir -p models checkpoints/g1n-2.9b-l2
wget -c -O models/rwkv7-g1n-2.9b-20261212-ctx65536.pth \
  https://huggingface.co/BlinkDL/rwkv7-g1/resolve/main/rwkv7-g1n-2.9b-20261212-ctx65536.pth
wget -c -O checkpoints/g1n-2.9b-l2/l2_delta.npz \
  https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex/resolve/main/l2_delta.npz
```

```bash
# 1. 将云端导出的 90MB l2_delta.npz 精确合并入底座 .pth（误差 < 1e-8）
python scripts/merge_l2_delta_to_pth.py \
  --base-pth "models/rwkv7-g1n-2.9b-20261212-ctx65536.pth" \
  --delta-npz "checkpoints/g1n-2.9b-l2/l2_delta.npz" \
  --out-pth "checkpoints/g1n-2.9b-l2/rwkv7_l2_duplex_merged.pth"

# 2. 使用 Fusion 的 Lightning 子模块量化为 W8A16（Linux）
git submodule update --init --recursive
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build native/build --target rwkv_quantize --parallel
native/build/lightning/rwkv_quantize \
  checkpoints/g1n-2.9b-l2/rwkv7_l2_duplex_merged.pth \
  checkpoints/g1n-2.9b-l2/rwkv7-g1n-2.9b-l2-w8a16.rwkvq
```

---

## 4. 下载 SenseVoiceSmall CTC 识别头（L2-Hybrid 必需）

如果已按 README 下载完整音频包，可跳过本节。单独补齐本地转写所需的 CTC 识别头和词表时，在仓库根目录执行以下命令。

```bash
mkdir -p checkpoints/g1n-2.9b-l2/local_bundle
wget -c -O checkpoints/g1n-2.9b-l2/local_bundle/sensevoice_ctc.npz \
  https://huggingface.co/Nice0o0/RWKV7-G1n-2.9B-L2-FullDuplex/resolve/main/local_bundle/sensevoice_ctc.npz
```

最终 `checkpoints/g1n-2.9b-l2/local_bundle/` 目录应包含：
- `sensevoice_encoder.onnx`（INT8 量化，~214 MB）
- `sensevoice_frontend.npz`（Kaldi CMVN + LFR 参数，~10 KB）
- `audio_projector.npz`（纯 NumPy 因果投影层，~32 MB）
- `sensevoice_ctc.npz`（纯 NumPy CTC 线性头与词表，~25 MB）

---

## 5. 本地 GPU 验收与模式切换

```powershell
# 1. 360ms 时间片实时性 + 10.8s L_PID 静音召回测试
.\.venv\Scripts\python.exe scripts\test_l2_local_gpu.py `
  --model checkpoints\g1n-2.9b-l2\rwkv7-g1n-2.9b-l2-w8a16.rwkvq `
  --bundle-dir checkpoints\g1n-2.9b-l2\local_bundle

# 2. 未见双声道对话 Ground-Truth 3 分类控制准确率 + 21.6s 静音召回 + 通用智力检验
.\.venv\Scripts\python.exe scripts\eval_l2_local_gt.py

# 3. L2-Hybrid 真实语音多轮对话端到端验收
.\.venv\Scripts\python.exe scripts\test_hybrid_l2_e2e.py
```

在 `configs/phase2_l2.yaml` 中可通过 `duplex.phase2_mode` 一键切换：
- `"hybrid"`（默认）：L2 原生控制头（`_l2_ctrl_state`）+ SenseVoice CTC 离线字幕 + 2.9B 主对话状态 + `StateRingBuffer` 精准回滚。
- `"pure_l2"`：纯音频 Embedding 单流端到端直通（适合后续接入大规模 Stage 2.1b 音频-语义对齐权重后验证）。
