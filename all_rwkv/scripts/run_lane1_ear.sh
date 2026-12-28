#!/usr/bin/env bash
set -euo pipefail
WORK="${ALL_RWKV_WORK:-$PWD/work}"
export PATH="${WORK}/_sysroot/usr/bin:${HOME}/.local/bin:/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="${WORK}/_sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="${WORK}/.torch_ext_lane1"
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0,1

NAS="${ALL_RWKV_DATA_ROOT:-${WORK}/data}"
cd "${WORK}/repo"
source "${WORK}/.venv/bin/activate"

RESUME_ARG=()
if [ -f "${NAS}/runs/stage0_ear_bilingual/latest_ear_ckpt.pt" ]; then
  RESUME_ARG=(--resume "${NAS}/runs/stage0_ear_bilingual/latest_ear_ckpt.pt")
elif [ -f "${NAS}/runs/stage0_ear_bilingual/best_ear_ckpt.pt" ]; then
  RESUME_ARG=(--resume "${NAS}/runs/stage0_ear_bilingual/best_ear_ckpt.pt")
fi

echo "[Lane 1 | GPUs 0,1] Starting Utterance-Balanced (40% ZH : 40% EN : 20% CS) Stage 0 Bilingual RwkvCausalEar Distillation..."
torchrun --standalone --nproc_per_node=2 --master_port=29501 \
  -m all_rwkv.ear.train_stage0_ear_ddp \
  --data-root "${NAS}/datasets_raw" \
  --rwkv7-pth "${NAS}/models/rwkv7-g1d-0.1b-20260129-ctx8192.pth" \
  --sensevoice-safetensors "${NAS}/models/duplex_opensource/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors" \
  --sensevoice-small-pt "${NAS}/models/SenseVoiceSmall/model.pt" \
  --out-dir "${NAS}/runs/stage0_ear_bilingual" \
  "${RESUME_ARG[@]}" \
  --batch-size 24 --grad-accum 1 --num-workers 4 \
  --max-steps 2700 --warmup-steps 150 --lr 4e-4 --head-lr-mult 2.5 \
  --val-every 300 --save-every 600 --log-every 25

echo "[Lane 1 | GPUs 0,1] STAGE 0 BILINGUAL EAR COMPLETE!"
