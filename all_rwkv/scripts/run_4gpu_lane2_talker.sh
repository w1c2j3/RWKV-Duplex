#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/.local/bin:/usr/local/cuda/bin:${PATH}"
WORK="${ALL_RWKV_WORK:-$PWD/work}"
export TORCH_EXTENSIONS_DIR="${WORK}/.torch_ext_lane2"
export NLTK_DATA="${WORK}/nltk_data"
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=2,3

DATA="${WORK}/data"

cd "${WORK}/repo"
source "${WORK}/.venv/bin/activate"
mkdir -p "${WORK}/.torch_ext_lane2" "${DATA}/runs"/{talker_v4_bilingual_s1,talker_v4_bilingual_s2}

echo "[4-GPU Lane 2 | GPUs 2,3] Step 6B: Training RWKV-7 0.4B 12Hz Talker V4 Stage 1 Bilingual Foundation (Emilia-ZH + LibriTTS-EN)..."
torchrun --standalone --nproc_per_node=2 --master_port=29512 \
  -m all_rwkv.talker.train_talker_v4_ddp \
  --stage 1 \
  --backbone-pth "${DATA}/models/rwkv7-g1d-0.4b-20260210-ctx8192.pth" \
  --qwen-dir "${DATA}/models/duplex_opensource/Qwen3-TTS-12Hz-0.6B-Anime8/best" \
  --ecapa-pt "${DATA}/datasets_raw/anime8_meta/speaker_init_embeds.pt" \
  --emilia-dir "${DATA}/shards/emilia_12hz" \
  --libritts-dir "${DATA}/shards/libritts_12hz" \
  --out-dir "${DATA}/runs/talker_v4_bilingual_s1" \
  --epochs 1 --batch-size 16 --grad-accum 2 --cp-chunk-frames 512 --opt-mode muon_adamw \
  --lr-muon-bb 5.0e-4 --lr-muon-new 1.0e-3 --lr-adam-bb 1.5e-4 --lr-adam-new 3.5e-4 \
  --eval-every 300 --log-every 25

echo "[4-GPU Lane 2 | GPUs 2,3] Step 6C: Training RWKV-7 0.4B 12Hz Talker V4 Stage 2 Bilingual 8-Voice Studio Hidden+KL Distillation..."
torchrun --standalone --nproc_per_node=2 --master_port=29512 \
  -m all_rwkv.talker.train_talker_v4_ddp \
  --stage 2 \
  --init-ckpt "${DATA}/runs/talker_v4_bilingual_s1/best.pt" \
  --backbone-pth "${DATA}/models/rwkv7-g1d-0.4b-20260210-ctx8192.pth" \
  --qwen-dir "${DATA}/models/duplex_opensource/Qwen3-TTS-12Hz-0.6B-Anime8/best" \
  --ecapa-pt "${DATA}/datasets_raw/anime8_meta/speaker_init_embeds.pt" \
  --anime-zh-train "${DATA}/datasets_raw/anime8_meta/train_codes.jsonl" \
  --anime-zh-val "${DATA}/datasets_raw/anime8_meta/val_codes.jsonl" \
  --anime-en-cs-dir "${DATA}/shards/anime8_en_cs" \
  --emilia-dir "${DATA}/shards/emilia_12hz" \
  --libritts-dir "${DATA}/shards/libritts_12hz" \
  --foundation-replay-ratio 0.15 --anime-repeats 4 \
  --out-dir "${DATA}/runs/talker_v4_bilingual_s2" \
  --epochs 2 --batch-size 14 --grad-accum 2 --cp-chunk-frames 512 --opt-mode muon_adamw \
  --lr-muon-bb 1.8e-4 --lr-muon-new 3.6e-4 --lr-adam-bb 5.0e-5 --lr-adam-new 1.5e-4 \
  --audio-drop-fine 0.0 --w-hidden 0.25 --w-g0-kl 0.50 \
  --eval-every 200 --log-every 20

echo "[4-GPU Lane 2 | GPUs 2,3] TALKER V4 BILINGUAL TRAINING COMPLETE!"
