#!/usr/bin/env bash
set -euo pipefail
WORK="${ALL_RWKV_WORK:-$PWD/work}"
export PATH="${WORK}/_sysroot/usr/bin:${HOME}/.local/bin:/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="${WORK}/_sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

NAS="${ALL_RWKV_DATA_ROOT:-${WORK}/data}"
HOT="${WORK}/hot_duplex_v4"
BASE_1P5B="${ALL_RWKV_MODEL_DIR:-${NAS}/models}/rwkv7-g1n-1.5b-20261212-ctx65536.pth"
EAR_ST="${NAS}/runs/stage0_ear_bilingual/best_rwkv7_ear_bilingual.safetensors"
if [ ! -f "${EAR_ST}" ]; then
  EAR_ST="${NAS}/runs/stage0_ear_bilingual/rwkv7_ear_bilingual.safetensors"
fi

cd "${WORK}/repo"
source "${WORK}/.venv/bin/activate"

echo "[Step 5] Using Pure RWKV-7 Bilingual Causal Ear: ${EAR_ST}"
echo "[Step 5] Using Official RWKV-7 G1n 1.5B Base:    ${BASE_1P5B}"
mkdir -p "${NAS}/shards/duplex_allrwkv_bilingual"
mkdir -p "${NAS}/runs/duplex_allrwkv_1p5b"/{stage2_b1,stage2_b2_ortho32,stage3_ctrl,release}

# Export single-source-of-truth bilingual March 7th system prompt
python -c "from pathlib import Path; from py_duplex.voices import build_persona_system_prompt; Path('${NAS}/runs/duplex_allrwkv_1p5b/march7th_bilingual_sys.txt').write_text(build_persona_system_prompt('march7th'), encoding='utf-8')"

# Sub-lane 0 (GPU 0): Extract Bilingual Content Shards -> Train Stage 2-B1 -> Train Stage 2-B2 (Ortho-LoRA r=32) -> Merge -> W8A16 Quantize
(
  set -euo pipefail
  export CUDA_VISIBLE_DEVICES=0
  SHARDS="${NAS}/shards/duplex_allrwkv_bilingual"
  OUT="${NAS}/runs/duplex_allrwkv_1p5b"

  echo "[GPU 0 | S_content] 1/5 Extracting Bilingual B1 & B2 .v4cb shards via Pure RWKV-7 Causal Ear..."
  python -c "
import random
from pathlib import Path
lines = Path('${HOT}/manifest_b1_val.jsonl').read_text(encoding='utf-8').splitlines()
random.Random(20261227).shuffle(lines)
Path('${HOT}/manifest_b1_val_2500.jsonl').write_text('\n'.join(lines[:2500]) + '\n', encoding='utf-8')
"
  ./build/duplex_extract_content \
    --manifest "${HOT}/manifest_b1_train.jsonl" \
    --sensevoice "${EAR_ST}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --out "${SHARDS}/b1_train.v4cb" --batch-size 64
  ./build/duplex_extract_content \
    --manifest "${HOT}/manifest_b1_val_2500.jsonl" \
    --sensevoice "${EAR_ST}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --out "${SHARDS}/b1_val.v4cb" --batch-size 64
  ./build/duplex_extract_content \
    --manifest "${HOT}/manifest_b2_train.jsonl" \
    --sensevoice "${EAR_ST}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --out "${SHARDS}/b2_train.v4cb" --batch-size 64
  ./build/duplex_extract_content \
    --manifest "${HOT}/manifest_b2_val.jsonl" \
    --sensevoice "${EAR_ST}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --out "${SHARDS}/b2_val.v4cb" --batch-size 64

  echo "[GPU 0 | S_content] 2/5 Training Stage 2-B1 Bilingual Audio Projector (Frozen 1.5B, h=3072, stack_k=2)..."
  ./build/duplex_train_content \
    --model "${BASE_1P5B}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --train-shards "${SHARDS}/b1_train.v4cb" \
    --val-shards "${SHARDS}/b1_val.v4cb" \
    --out-dir "${OUT}/stage2_b1" \
    --hidden-dim 3072 --stack-k 2 --batch-size 16 --accum-steps 2 \
    --epochs 2 --lr 6e-4 --miss-rank 0

  echo "[GPU 0 | S_content] 3/5 Training Stage 2-B2 Bilingual Spoken Dialogue + Wait/Repeat + Ortho-LoRA r=32..."
  ./build/duplex_train_content \
    --model "${BASE_1P5B}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --sys-prompt-file "${OUT}/march7th_bilingual_sys.txt" \
    --init-projector "${OUT}/stage2_b1/content_proj_best.pth" \
    --train-shards "${SHARDS}/b2_train.v4cb" \
    --val-shards "${SHARDS}/b2_val.v4cb" \
    --out-dir "${OUT}/stage2_b2_ortho32" \
    --hidden-dim 3072 --stack-k 2 --batch-size 8 --accum-steps 2 --max-seq-len 512 \
    --epochs 3 --lr 2e-4 --nora-rank 32 --adapter-targets all \
    --lora-init ortho --lr-a-mult 2.0 --adam-eps 1e-10 --nora-fast-bf16

  echo "[GPU 0 | S_content] 4/5 Merging Ortho-LoRA r=32 into BF16 Backbone..."
  ./build/rwkv-lightning-v1.8.20/rwkv_peft_weight_merge --method nora \
    --model "${BASE_1P5B}" \
    --adapter "${OUT}/stage2_b2_ortho32/content_nora_best.pth" \
    --output "${OUT}/release/rwkv7-g1n-1.5b-bilingual-allrwkv-merged.pth"

  echo "[GPU 0 | S_content] 5/5 Quantizing Merged Bilingual Backbone to W8A16 (.rwkvq)..."
  ./build/rwkv-lightning-v1.8.20/rwkv_quantize --format w8a16 \
    "${OUT}/release/rwkv7-g1n-1.5b-bilingual-allrwkv-merged.pth" \
    "${OUT}/release/rwkv7-g1n-1.5b-bilingual-allrwkv-w8a16.rwkvq"
  cp "${OUT}/stage2_b2_ortho32/content_proj_best.pth" "${OUT}/release/content_proj_best.pth"
  cp "${EAR_ST}" "${OUT}/release/rwkv7_ear_bilingual.safetensors"
  echo "[GPU 0 | S_content] ALL S_CONTENT STAGES COMPLETE!"
) > "${NAS}/logs/step5_gpu0_content.log" 2>&1 &
PID_S2=$!

# Sub-lane 1 (GPU 1): Extract Bilingual Stereo 2ch .v4ctrl Shards -> Train Stage 3 Bilingual Full-Duplex Arbiter
(
  set -euo pipefail
  export CUDA_VISIBLE_DEVICES=1
  SHARDS="${NAS}/shards/duplex_allrwkv_bilingual"
  OUT="${NAS}/runs/duplex_allrwkv_1p5b"

  echo "[GPU 1 | S_ctrl] 1/2 Extracting Bilingual Stereo 360ms .v4ctrl shards via Pure RWKV-7 Causal Ear..."
  ./build/duplex_extract_ctrl \
    --sensevoice "${EAR_ST}" \
    --data-dir "${HOT}/ctrl_2ch" \
    --out-dir "${SHARDS}" \
    --hop-lfr 6 --lookahead-lfr 0 --sv-left-ctx 24

  echo "[GPU 1 | S_ctrl] 2/2 Training Stage 3 Bilingual 5-Class Full-Duplex Arbiter (Frozen 1.5B, W8A16-compatible)..."
  ./build/duplex_train_ctrl \
    --model "${BASE_1P5B}" \
    --train "${SHARDS}/train_ctrl.v4ctrl" \
    --val "${SHARDS}/val_ctrl.v4ctrl" \
    --out-dir "${OUT}/stage3_ctrl" \
    --hidden-dim 2048 --miss-rank 0 --epochs 8 --lr 4e-4 \
    --hard-pause-boost 1.5 --asym-tc 0.0 --logit-adj-tau 0.0
  cp "${OUT}/stage3_ctrl/ctrl_adapter_best.pth" "${OUT}/release/ctrl_adapter_best.pth"
  echo "[GPU 1 | S_ctrl] ALL S_CTRL STAGES COMPLETE!"
) > "${NAS}/logs/step5_gpu1_ctrl.log" 2>&1 &
PID_S3=$!

echo "[Step 5] Launched GPU 0 (S_content PID=${PID_S2}) & GPU 1 (S_ctrl PID=${PID_S3}) in parallel!"
wait "${PID_S2}"
wait "${PID_S3}"
echo "[Step 5] BOTH BILINGUAL S_CONTENT & S_CTRL TRAINING COMPLETE!"
