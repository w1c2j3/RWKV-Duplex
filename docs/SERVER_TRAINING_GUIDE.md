# RWKV-SpeechChat Pure C++/CUDA Server Training Guide

100% Pure C++/CUDA (zero PyTorch, zero ONNXRuntime) 12.5 Hz Native Full-Duplex All-RWKV7 Speech-to-Speech training & inference pipeline.

---

## 1. Tested Hardware & Resource Footprint (RTX 5070 Ti 16 GiB)

| Workload | Models | VRAM | Speed / Latency |
| --- | --- | ---: | --- |
| **Thinker Training (BF16 + MiSS r=16)** | RWKV-7 G1m 2.9B (`32L, C=2560`) | ~9.2 GiB | ~110–130 ms / 128-frame window |
| **Talker Training (BF16 + MiSS r=16 + 4L Depth)** | RWKV-7 G1d 0.1B (`12L, C=768`) | ~2.5 GiB | ~45–60 ms / 128-frame window |
| **Mimi GPU Packing (`duplex_wav_pack`)** | Kyutai Mimi (`385 MB`) | ~0.8 GiB | ~3.75 ms / 80ms frame (~21x RT per worker) |
| **Full S2S Inference (`duplex_s2s_cli`)** | 2.9B Thinker + 0.1B Talker + Mimi | ~6.2 GiB | **22.36 ms/f avg, 26.07 ms/f p95** (vs 80 ms budget) |

---

## 2. Build & Download Base Weights

```bash
# Configure & build (point RWKV_LIGHTNING_DIR to your rwkv-lightning checkout)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DWITH_RWKV_LIGHTNING_CUDA=ON \
  -DRWKV_LIGHTNING_DIR=/path/to/rwkv-lightning
cmake --build build -j

# Download base weights (gitignored under models/)
hf download kyutai/mimi model.safetensors config.json --local-dir models/mimi
hf download BlinkDL/rwkv7-g1 rwkv7-g1d-0.1b-20260129-ctx8192.pth --local-dir models
# Plus your Thinker base model, e.g. models/rwkv7-g1m-2.9b-20261130-ctx65536.pth
```

---

## 3. Three-Stage Production Training Recipe

### Stage 1 — Bilingual ASR Auditory Alignment (Recommended: 200–1,000h CN/EN)

Aligns the `AudioAdapter` MLP and Thinker MiSS adapters so the 2.9B Thinker accurately transcribes spoken audio before full-duplex dialogue fine-tuning.

1. Prepare a UTF-8 TSV manifest (`asr_train.tsv` and `asr_val.tsv`):
   ```text
   sample_id<TAB>/abs/path/to/audio.wav<TAB>transcript text (English or 中文)
   ```
2. Pack into `.duplex` shards (run multiple workers in parallel on GPU if desired):
   ```bash
   ./build/duplex_wav_pack \
     --mimi models/mimi/model.safetensors \
     --asr-manifest data/asr_train_0.tsv \
     --vocab src/rwkv/rwkv_vocab_v20230424.txt \
     --max-frames 512 \
     --out-shard models/datasets/asr_train_0.duplex
   ```
3. Train Stage-1 Thinker (`duplex_train_cli` accepts comma-separated multi-shard lists):
   ```bash
   ./build/duplex_train_cli \
     --base-model models/rwkv7-g1m-2.9b-20261130-ctx65536.pth \
     --shard models/datasets/asr_train_0.duplex,models/datasets/asr_train_1.duplex \
     --eval-shard models/datasets/asr_val.duplex \
     --eval-every 2000 --save-every 2000 \
     --steps 50000 --warmup-steps 500 --min-lr-ratio 0.05 --shuffle \
     --miss-rank 16 --adapter-hidden 2048 \
     --lr 4e-4 --miss-lr 8e-5 --max-grad-norm 5.0 \
     --out-ckpt models/checkpoints/thinker_2_9b_stage1_asr.pth
   ```

---

### Stage 2 — Full-Duplex Multi-Turn Thinker Fine-Tuning

Fine-tunes the Stage-1 checkpoint on real stereo full-duplex conversations (e.g., `kyutai/DailyTalkContiguous` or bilingual dual-channel dialogue) for turn-taking, silence control, and barge-in.

1. Pack stereo conversations (`--stereo-dir` for Kyutai JSON+WAV, or `--manifest` for 4-column TSV):
   ```bash
   ./build/duplex_wav_pack \
     --mimi models/mimi/model.safetensors \
     --stereo-dir models/datasets/dailytalk_stereo/data_stereo \
     --vocab src/rwkv/rwkv_vocab_v20230424.txt \
     --window-frames 128 --start-index 0 --max-files 610 \
     --out-shard models/datasets/dt_full_0.duplex
   ```
2. Resume from Stage-1 ASR checkpoint and fine-tune:
   ```bash
   ./build/duplex_train_cli \
     --base-model models/rwkv7-g1m-2.9b-20261130-ctx65536.pth \
     --resume models/checkpoints/thinker_2_9b_stage1_asr.pth \
     --shard models/datasets/dt_full_0.duplex,models/datasets/dt_full_1.duplex,models/datasets/dt_full_2.duplex,models/datasets/dt_full_3.duplex \
     --eval-shard models/datasets/dt_full_val.duplex \
     --eval-every 2000 --save-every 2000 \
     --steps 16000 --warmup-steps 200 --min-lr-ratio 0.05 --shuffle \
     --miss-rank 16 --adapter-hidden 2048 \
     --lr 2e-4 --miss-lr 5e-5 --max-grad-norm 5.0 \
     --out-ckpt models/checkpoints/thinker_2_9b_stage2_duplex.pth
   ```

---

### Stage 3 — Talker + 4L SwiGLU Depth Head Acoustic Training

Trains the 0.1B (or 0.4B) RWKV-7 Talker + 4-layer SwiGLU Depth Head to predict 8-codebook Mimi RVQ tokens from Thinker hidden states + emitted text tokens.

```bash
./build/duplex_talker_train_cli \
  --talker-model models/rwkv7-g1d-0.1b-20260129-ctx8192.pth \
  --shard models/datasets/dt_full_0.duplex,models/datasets/dt_full_1.duplex,models/datasets/dt_full_2.duplex,models/datasets/dt_full_3.duplex \
  --eval-shard models/datasets/dt_full_val.duplex \
  --eval-every 2000 --save-every 2000 --log-every 100 \
  --steps 24000 --warmup-steps 300 --min-lr-ratio 0.05 --shuffle \
  --thinker-dim 2560 --depth-dim 512 --depth-ffn 1024 --depth-layers 4 \
  --miss-rank 16 --lr 1e-3 --miss-lr 2e-4 --max-grad-norm 5.0 \
  --out-ckpt models/checkpoints/talker_0_1b_dailytalk.pth
```

---

## 4. End-to-End 12.5 Hz Speech-to-Speech Inference

```bash
./build/duplex_s2s_cli \
  --mimi models/mimi/model.safetensors \
  --thinker models/rwkv7-g1m-2.9b-20261130-ctx65536.pth \
  --thinker-ckpt models/checkpoints/thinker_2_9b_stage2_duplex.pth \
  --talker models/rwkv7-g1d-0.1b-20260129-ctx8192.pth \
  --talker-ckpt models/checkpoints/talker_0_1b_dailytalk.pth \
  --in-wav test_user.wav \
  --out-wav test_agent_24k.wav \
  --temperature 0.7 --top-p 0.9 --rep-penalty 1.15 --seed 42
```
