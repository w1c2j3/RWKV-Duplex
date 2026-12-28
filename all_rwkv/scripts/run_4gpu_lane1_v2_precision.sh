#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/.local/bin:/usr/local/cuda/bin:${PATH}"
WORK="${ALL_RWKV_WORK:-$PWD/work}"
export TORCH_EXTENSIONS_DIR="${WORK}/.torch_ext_lane1"
export NLTK_DATA="${WORK}/nltk_data"
export OMP_NUM_THREADS=4

DATA="${WORK}/data"
HOT="${WORK}/hot_duplex_v4"

cd "${WORK}/repo"
source "${WORK}/.venv/bin/activate"
mkdir -p "${WORK}/.torch_ext_lane1" "${WORK}/logs"

# 1. Stage 0 Bilingual Pure RWKV-7 Causal Ear V2 (Alignment-Free Per-Frame CTCLoss + 120ms Causal Lag) on GPUs 0,1
export CUDA_VISIBLE_DEVICES=0,1
EAR_V2_DIR="${DATA}/runs/stage0_ear_bilingual_v2"
mkdir -p "${EAR_V2_DIR}"

INIT_EAR="${DATA}/runs/stage0_ear_bilingual_v2_probe/best_ear_ckpt.pt"
if [ ! -f "${INIT_EAR}" ]; then
  INIT_EAR="${DATA}/runs/stage0_ear_bilingual/best_ear_ckpt.pt"
fi

echo "[4-GPU Lane 1 V2 | GPUs 0,1] 1/4 Training High-Precision Bilingual Pure RWKV-7 Causal Ear V2 (2,400 steps)..."
torchrun --standalone --nproc_per_node=2 --master_port=29521 \
  -m all_rwkv.ear.train_stage0_ear_ddp \
  --data-root "${DATA}/datasets_raw" \
  --rwkv7-pth "${DATA}/models/rwkv7-g1d-0.1b-20260129-ctx8192.pth" \
  --sensevoice-safetensors "${DATA}/models/duplex_opensource/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors" \
  --sensevoice-small-pt "${DATA}/models/SenseVoiceSmall/model.pt" \
  --resume "${INIT_EAR}" \
  --reset-schedule \
  --out-dir "${EAR_V2_DIR}" \
  --batch-size 16 --grad-accum 2 --num-workers 4 \
  --max-steps 2400 --warmup-steps 120 --lr 6e-4 --head-lr-mult 2.0 --grad-clip 2.0 \
  --w-acoustic 0.8 --w-prefix 0.4 --w-ctc 0.0 --w-ctc-seq 3.0 --causal-lag 2 --ctc-temp 1.0 \
  --val-every 300 --save-every 600 --log-every 25

EAR_ST="${EAR_V2_DIR}/best_rwkv7_ear_bilingual.safetensors"
if [ ! -f "${EAR_ST}" ]; then
  EAR_ST="${EAR_V2_DIR}/rwkv7_ear_bilingual.safetensors"
fi
echo "[4-GPU Lane 1 V2] Stage 0 Bilingual Ear V2 COMPLETE -> ${EAR_ST}"

BASE_1P5B="${DATA}/models/rwkv7-g1n-1.5b-20261212-ctx65536.pth"
SHARDS="${DATA}/shards/duplex_allrwkv_bilingual_v2"
OUT="${DATA}/runs/duplex_allrwkv_1p5b_v2"
REL="${DATA}/runs/duplex_allrwkv_1p5b/release"
mkdir -p "${SHARDS}" "${OUT}"/{stage2_b1,stage2_b2_ortho32,stage3_ctrl} "${REL}"

python -c "
from pathlib import Path
from py_duplex.voices import build_persona_system_prompt
Path('${OUT}/march7th_bilingual_sys.txt').write_text(build_persona_system_prompt('march7th'), encoding='utf-8')
"

# 2. Build Clean Bilingual B1 & B2 V2 Manifests via Parallel GPU 0+1 On-Policy March 7th `teacher-gen`
echo "[4-GPU Lane 1 V2 | GPUs 0,1] 2/4 Building Clean On-Policy Bilingual B1 & B2 V2 Manifests..."
python all_rwkv/scripts/build_clean_bilingual_b2.py \
  --hot-dir "${HOT}" \
  --data-dir "${DATA}" \
  --cli-bin "${WORK}/repo/build/duplex_v4_cli" \
  --model-pth "${BASE_1P5B}" \
  --vocab-txt "${WORK}/repo/src/rwkv/rwkv_vocab_v20230424.txt" \
  --sys-prompt-file "${OUT}/march7th_bilingual_sys.txt"

# 3A. GPU 0: Bilingual S_content V2 (Extract -> B1 3ep -> CER check -> B2 2ep Ortho-LoRA r=32 -> Merge -> W8A16)
(
  set -euo pipefail
  export CUDA_VISIBLE_DEVICES=0
  echo "[4-GPU GPU 0 | S_content V2] 1/6 Extracting Bilingual B1 & B2 .v4cb shards via Pure RWKV-7 Causal Ear V2..."
  ./build/duplex_extract_content \
    --manifest "${HOT}/manifest_b1_train_v2.jsonl" \
    --sensevoice "${EAR_ST}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --out "${SHARDS}/b1_train.v4cb" --batch-size 64
  ./build/duplex_extract_content \
    --manifest "${HOT}/manifest_b1_val_2400.jsonl" \
    --sensevoice "${EAR_ST}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --out "${SHARDS}/b1_val.v4cb" --batch-size 64
  ./build/duplex_extract_content \
    --manifest "${HOT}/manifest_b2_train_v2.jsonl" \
    --sensevoice "${EAR_ST}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --out "${SHARDS}/b2_train.v4cb" --batch-size 64
  ./build/duplex_extract_content \
    --manifest "${HOT}/manifest_b2_val_v2.jsonl" \
    --sensevoice "${EAR_ST}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --out "${SHARDS}/b2_val.v4cb" --batch-size 64

  echo "[4-GPU GPU 0 | S_content V2] 2/6 Training Stage 2-B1 Bilingual Audio Projector (3 epochs, lr=8e-4)..."
  ./build/duplex_train_content \
    --model "${BASE_1P5B}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --train-shards "${SHARDS}/b1_train.v4cb" \
    --val-shards "${SHARDS}/b1_val.v4cb" \
    --out-dir "${OUT}/stage2_b1" \
    --hidden-dim 3072 --stack-k 2 --batch-size 8 --accum-steps 2 \
    --epochs 3 --lr 8e-4 --miss-rank 0

  echo "[4-GPU GPU 0 | S_content V2] 3/6 Evaluating Stage 2-B1 Zero-ASR Dictation CER..."
  ./build/duplex_v4_cli --mode cer-eval \
    --model "${BASE_1P5B}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --sensevoice "${EAR_ST}" \
    --content-proj "${OUT}/stage2_b1/content_proj_best.pth" \
    --shard "${SHARDS}/b1_val.v4cb" \
    --max-files 40 || true

  echo "[4-GPU GPU 0 | S_content V2] 4/6 Training Stage 2-B2 On-Policy Bilingual Spoken Dialogue + Ortho-LoRA r=32..."
  ./build/duplex_train_content \
    --model "${BASE_1P5B}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --sys-prompt-file "${OUT}/march7th_bilingual_sys.txt" \
    --init-projector "${OUT}/stage2_b1/content_proj_best.pth" \
    --train-shards "${SHARDS}/b2_train.v4cb" \
    --val-shards "${SHARDS}/b2_val.v4cb" \
    --out-dir "${OUT}/stage2_b2_ortho32" \
    --hidden-dim 3072 --stack-k 2 --batch-size 4 --accum-steps 4 --max-seq-len 512 \
    --epochs 2 --lr 2e-4 --nora-rank 32 --adapter-targets all \
    --lora-init ortho --lr-a-mult 2.0 --adam-eps 1e-10 --nora-fast-bf16

  echo "[4-GPU GPU 0 | S_content V2] 5/6 Merging Ortho-LoRA r=32 into BF16 Backbone..."
  ./build/rwkv-lightning-v1.8.20/rwkv_peft_weight_merge --method nora \
    --model "${BASE_1P5B}" \
    --adapter "${OUT}/stage2_b2_ortho32/content_nora_best.pth" \
    --output "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-merged.pth"

  echo "[4-GPU GPU 0 | S_content V2] 6/6 Quantizing Merged Bilingual Backbone to W8A16 (.rwkvq)..."
  ./build/rwkv-lightning-v1.8.20/rwkv_quantize --format w8a16 \
    "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-merged.pth" \
    "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-w8a16.rwkvq"
  cp "${OUT}/stage2_b2_ortho32/content_proj_best.pth" "${REL}/content_proj_best.pth"
  cp "${EAR_ST}" "${REL}/rwkv7_ear_bilingual.safetensors"
  echo "[4-GPU GPU 0 | S_content V2] ALL S_CONTENT V2 STAGES COMPLETE!"
) > "${WORK}/logs/v2_gpu0_content.log" 2>&1 &
PID_S2=$!

# 3B. GPU 1: Bilingual S_ctrl V2 (Extract 480 Stereo 2ch Sessions via V2 Ear -> Train 5-Class Full-Duplex Arbiter)
(
  set -euo pipefail
  export CUDA_VISIBLE_DEVICES=1
  echo "[4-GPU GPU 1 | S_ctrl V2] 1/2 Extracting ALL 480 Bilingual Stereo 360ms .v4ctrl shards via Pure RWKV-7 Causal Ear V2..."
  ./build/duplex_extract_ctrl \
    --sensevoice "${EAR_ST}" \
    --data-dir "${HOT}/ctrl_2ch" \
    --out-dir "${SHARDS}" \
    --hop-lfr 6 --lookahead-lfr 0 --sv-left-ctx 24

  echo "[4-GPU GPU 1 | S_ctrl V2] 2/2 Training Stage 3 Bilingual 5-Class Full-Duplex Arbiter..."
  ./build/duplex_train_ctrl \
    --skip-self-test \
    --model "${BASE_1P5B}" \
    --train "${SHARDS}/train_ctrl.v4ctrl" \
    --val "${SHARDS}/val_ctrl.v4ctrl" \
    --out-dir "${OUT}/stage3_ctrl" \
    --hidden-dim 2048 --miss-rank 0 --epochs 8 --lr 4e-4 \
    --hard-pause-boost 1.5 --asym-tc 0.0 --logit-adj-tau 0.0
  cp "${OUT}/stage3_ctrl/ctrl_adapter_best.pth" "${REL}/ctrl_adapter_best.pth"
  echo "[4-GPU GPU 1 | S_ctrl V2] ALL S_CTRL V2 STAGES COMPLETE!"
) > "${WORK}/logs/v2_gpu1_ctrl.log" 2>&1 &
PID_S3=$!

echo "[4-GPU Lane 1 V2] Launched GPU 0 (S_content V2 PID=${PID_S2}) & GPU 1 (S_ctrl V2 PID=${PID_S3}) in parallel!"
wait "${PID_S2}"
wait "${PID_S3}"
echo "[4-GPU Lane 1 V2] ALL V2 EAR + BRAIN + ARBITER PRECISION TRAINING COMPLETE!"
