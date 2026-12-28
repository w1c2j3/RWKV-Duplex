#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/.local/bin:/usr/local/cuda/bin:${PATH}"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4

WORK="${ALL_RWKV_WORK:-$PWD/work}"
DATA="${WORK}/data"
HOT="${WORK}/hot_duplex_v4"
EAR_ST="${DATA}/runs/duplex_allrwkv_1p5b/release/rwkv7_ear_bilingual.safetensors"
BASE_1P5B="${DATA}/models/rwkv7-g1n-1.5b-20261212-ctx65536.pth"
INIT_PROJ="${DATA}/runs/duplex_allrwkv_1p5b_v2/stage2_b1/content_proj_best.pth"
SYS_TXT="${DATA}/runs/duplex_allrwkv_1p5b_v2/march7th_bilingual_sys.txt"
SHARDS="${DATA}/shards/duplex_allrwkv_bilingual_v3"
OUT="${DATA}/runs/duplex_allrwkv_1p5b_v3"
REL="${DATA}/runs/duplex_allrwkv_1p5b/release"

cd "${WORK}/repo"
source "${WORK}/.venv/bin/activate"
mkdir -p "${SHARDS}" "${OUT}"/{stage2_b1,stage2_b2_ortho32} "${REL}" "${WORK}/logs"

echo "[GPU 0 | S_content V3] 1/6 Building V3 Balanced Studio-Mandarin + Code-Switching + English Manifests..."
python all_rwkv/scripts/build_v3_balanced_bilingual.py \
  --hot-dir "${HOT}" \
  --data-dir "${DATA}" \
  --cli-bin "${WORK}/repo/build/duplex_v4_cli" \
  --model-pth "${BASE_1P5B}" \
  --vocab-txt "${WORK}/repo/src/rwkv/rwkv_vocab_v20230424.txt" \
  --sys-prompt-file "${SYS_TXT}" \
  --gpus "0"

echo "[GPU 0 | S_content V3] 2/6 Extracting Bilingual B1 & B2 V3 .v4cb shards via Pure RWKV-7 Causal Ear V2..."
./build/duplex_extract_content \
  --manifest "${HOT}/manifest_b1_train_v3.jsonl" \
  --sensevoice "${EAR_ST}" \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --out "${SHARDS}/b1_train_v3.v4cb" --batch-size 64
./build/duplex_extract_content \
  --manifest "${HOT}/manifest_b1_val_v3.jsonl" \
  --sensevoice "${EAR_ST}" \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --out "${SHARDS}/b1_val_v3.v4cb" --batch-size 64
./build/duplex_extract_content \
  --manifest "${HOT}/manifest_b2_train_v3.jsonl" \
  --sensevoice "${EAR_ST}" \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --out "${SHARDS}/b2_train_v3.v4cb" --batch-size 64
./build/duplex_extract_content \
  --manifest "${HOT}/manifest_b2_val_v3.jsonl" \
  --sensevoice "${EAR_ST}" \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --out "${SHARDS}/b2_val_v3.v4cb" --batch-size 64

echo "[GPU 0 | S_content V3] 3/6 Training Stage 2-B1 Bilingual Audio Projector V3 (warm-started, 2 epochs, lr=6e-4)..."
./build/duplex_train_content \
  --model "${BASE_1P5B}" \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --init-projector "${INIT_PROJ}" \
  --train-shards "${SHARDS}/b1_train_v3.v4cb" \
  --val-shards "${SHARDS}/b1_val_v3.v4cb" \
  --out-dir "${OUT}/stage2_b1" \
  --hidden-dim 3072 --stack-k 2 --batch-size 8 --accum-steps 2 \
  --epochs 2 --lr 6e-4 --miss-rank 0

echo "[GPU 0 | S_content V3] 4/6 Evaluating Stage 2-B1 V3 Bilingual Zero-ASR Dictation CER..."
./build/duplex_v4_cli --mode cer-eval \
  --model "${BASE_1P5B}" \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --sensevoice "${EAR_ST}" \
  --content-proj "${OUT}/stage2_b1/content_proj_best.pth" \
  --shard "${SHARDS}/b1_val_v3.v4cb" \
  --max-files 60 || true

echo "[GPU 0 | S_content V3] 5/6 Training Stage 2-B2 Balanced Bilingual Spoken Dialogue + Ortho-LoRA r=32..."
./build/duplex_train_content \
  --model "${BASE_1P5B}" \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --sys-prompt-file "${SYS_TXT}" \
  --init-projector "${OUT}/stage2_b1/content_proj_best.pth" \
  --train-shards "${SHARDS}/b2_train_v3.v4cb" \
  --val-shards "${SHARDS}/b2_val_v3.v4cb" \
  --out-dir "${OUT}/stage2_b2_ortho32" \
  --hidden-dim 3072 --stack-k 2 --batch-size 4 --accum-steps 4 --max-seq-len 512 \
  --epochs 2 --lr 2e-4 --nora-rank 32 --adapter-targets all \
  --lora-init ortho --lr-a-mult 2.0 --adam-eps 1e-10 --nora-fast-bf16

echo "[GPU 0 | S_content V3] 6/6 Merging Ortho-LoRA r=32 & Quantizing to W8A16..."
rm -f "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-merged.pth" "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-w8a16.rwkvq"
./build/rwkv-lightning-v1.8.20/rwkv_peft_weight_merge --method nora \
  --model "${BASE_1P5B}" \
  --adapter "${OUT}/stage2_b2_ortho32/content_nora_best.pth" \
  --output "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-merged.pth"
./build/rwkv-lightning-v1.8.20/rwkv_quantize --format w8a16 \
  "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-merged.pth" \
  "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-w8a16.rwkvq"
cp "${OUT}/stage2_b2_ortho32/content_proj_best.pth" "${REL}/content_proj_best.pth"

echo "[GPU 0 | S_content V3] ALL S_CONTENT V3 STAGES COMPLETE!"
