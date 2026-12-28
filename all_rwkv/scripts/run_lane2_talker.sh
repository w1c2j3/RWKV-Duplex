#!/usr/bin/env bash
set -euo pipefail
WORK="${ALL_RWKV_WORK:-$PWD/work}"
export PATH="${WORK}/_sysroot/usr/bin:${HOME}/.local/bin:/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="${WORK}/_sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="${WORK}/.torch_ext_lane2"
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=2,3

NAS="${ALL_RWKV_DATA_ROOT:-${WORK}/data}"
cd "${WORK}/repo"
source "${WORK}/.venv/bin/activate"

echo "[Lane 2 | GPUs 2,3] Step 6A: Synthesizing 8-Voice Bilingual EN & Code-Switch Teacher Hidden+RVQ Shards..."
torchrun --standalone --nproc_per_node=2 --master_port=29502 \
  -m all_rwkv.talker.synth_bilingual_teacher_ddp \
  --task teacher \
  --base-model-dir "${NAS}/models/Qwen3-TTS-12Hz-0.6B-Base" \
  --speaker-embeds-pt "${NAS}/datasets_raw/anime8_meta/speaker_init_embeds.pt" \
  --voices-dir "${WORK}/repo/voices_studio_refs" \
  --anime-curated-dir "${NAS}/datasets_raw/anime8_meta" \
  --datasets-raw-dir "${NAS}/datasets_raw" \
  --teacher-out-dir "${NAS}/shards/anime8_en_cs" \
  --target-utterances 2400 --teacher-batch-size 24 --utts-per-shard 400

echo "[Lane 2 | GPUs 2,3] Step 6B: Training RWKV-7 0.4B 12Hz Talker V4 Stage 1 Bilingual Foundation (Emilia-ZH + LibriTTS-EN)..."
torchrun --standalone --nproc_per_node=2 --master_port=29502 \
  -m all_rwkv.talker.train_talker_v4_ddp \
  --stage 1 \
  --backbone-pth "${NAS}/models/rwkv7-g1d-0.4b-20260210-ctx8192.pth" \
  --qwen-dir "${NAS}/models/duplex_opensource/Qwen3-TTS-12Hz-0.6B-Anime8/best" \
  --ecapa-pt "${NAS}/datasets_raw/anime8_meta/speaker_init_embeds.pt" \
  --emilia-dir "${NAS}/shards/emilia_12hz" \
  --libritts-dir "${NAS}/shards/libritts_12hz" \
  --out-dir "${NAS}/runs/talker_v4_bilingual_s1" \
  --epochs 1 --batch-size 24 --grad-accum 2 --opt-mode muon_adamw \
  --lr-muon-bb 5.0e-4 --lr-muon-new 1.0e-3 --lr-adam-bb 1.5e-4 --lr-adam-new 3.5e-4 \
  --eval-every 300 --log-every 25

echo "[Lane 2 | GPUs 2,3] Step 6C: Training RWKV-7 0.4B 12Hz Talker V4 Stage 2 Bilingual 8-Voice Studio Hidden+KL Distillation..."
torchrun --standalone --nproc_per_node=2 --master_port=29502 \
  -m all_rwkv.talker.train_talker_v4_ddp \
  --stage 2 \
  --init-ckpt "${NAS}/runs/talker_v4_bilingual_s1/best.pt" \
  --backbone-pth "${NAS}/models/rwkv7-g1d-0.4b-20260210-ctx8192.pth" \
  --qwen-dir "${NAS}/models/duplex_opensource/Qwen3-TTS-12Hz-0.6B-Anime8/best" \
  --ecapa-pt "${NAS}/datasets_raw/anime8_meta/speaker_init_embeds.pt" \
  --anime-zh-train "${NAS}/datasets_raw/anime8_meta/train_codes.jsonl" \
  --anime-zh-val "${NAS}/datasets_raw/anime8_meta/val_codes.jsonl" \
  --anime-en-cs-dir "${NAS}/shards/anime8_en_cs" \
  --emilia-dir "${NAS}/shards/emilia_12hz" \
  --libritts-dir "${NAS}/shards/libritts_12hz" \
  --foundation-replay-ratio 0.15 --anime-repeats 4 \
  --out-dir "${NAS}/runs/talker_v4_bilingual_s2" \
  --epochs 2 --batch-size 20 --grad-accum 2 --opt-mode muon_adamw \
  --lr-muon-bb 1.8e-4 --lr-muon-new 3.6e-4 --lr-adam-bb 5.0e-5 --lr-adam-new 1.5e-4 \
  --audio-drop-fine 0.0 --w-hidden 0.25 --w-g0-kl 0.50 \
  --eval-every 200 --log-every 20

echo "[Lane 2 | GPUs 2,3] TALKER V4 BILINGUAL TRAINING COMPLETE!"
