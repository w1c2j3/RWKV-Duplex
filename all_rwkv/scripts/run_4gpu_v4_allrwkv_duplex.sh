#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/.local/bin:/usr/local/cuda/bin:${PATH}"
export OMP_NUM_THREADS=4

WORK="${ALL_RWKV_WORK:-$PWD/work}"
DATA="${WORK}/data"
HOT="${WORK}/hot_duplex_v4"

EAR_S2="${DATA}/runs/stage0_ear_0p4b_noisy_s2"
EAR_ST="${EAR_S2}/best_rwkv7_ear_0p4b_bilingual.safetensors"
if [ ! -f "${EAR_ST}" ]; then
  EAR_ST="${EAR_S2}/rwkv7_ear_0p4b_bilingual.safetensors"
fi

RAW_G1N="${DATA}/models/rwkv7-g1n-1.5b-20261212-ctx65536.pth"
PUFF_DIR="${DATA}/models/duplex_opensource/puff_1p5b"
PUFF_BF16="${DATA}/models/rwkv7-g1n-1.5b-puff-v2-dequant-bf16.pth"
INIT_PROJ="${PUFF_DIR}/content_proj_best.pth"
SYS_TXT="${DATA}/runs/duplex_allrwkv_1p5b_v2/march7th_bilingual_sys.txt"

SHARDS="${DATA}/shards/duplex_allrwkv_bilingual_v4"
OUT="${DATA}/runs/duplex_allrwkv_1p5b_v4"
REL="${ALL_RWKV_RELEASE_DIR:-${DATA}/runs/duplex_allrwkv_1p5b/release_v4_pure_melflow}"

cd "${WORK}/repo"
source "${WORK}/.venv/bin/activate"
mkdir -p "${SHARDS}" "${OUT}"/{stage2_b1,stage2_b2_ortho8,stage3_ctrl} "${REL}" "${WORK}/logs"

python -c 'from pathlib import Path; from py_duplex.voices import build_persona_system_prompt; p=Path("'"${SYS_TXT}"'"); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(build_persona_system_prompt("march7th"), encoding="utf-8")'

echo "=== [1/5] Unpacking Puff-v2 1.5B W8A16 (.rwkvq) -> Exact BF16 .pth Backbone ==="
if [ ! -f "${PUFF_BF16}" ]; then
  python all_rwkv/scripts/unpack_rwkvq_to_bf16_pth.py \
    --rwkvq "${PUFF_DIR}/rwkv7-g1n-1.5b-puff-v2-audio-w8a16.rwkvq" \
    --ref-pth "${RAW_G1N}" \
    --out-pth "${PUFF_BF16}"
fi

echo "=== [2/5] Building V4 Noisy-Overlap & 2-Turn Barge-In Bilingual Manifests (16 CPU workers) ==="
python all_rwkv/scripts/build_v4_noisy_overlap_bilingual.py \
  --hot-dir "${HOT}" --workers 16

echo "=== [3/5] 4-GPU Parallel Feature Extraction via Pure RWKV-7 0.4B Causal Ear (${EAR_ST}) ==="
PIDS=()
for G in 0 1 2 3; do
  (
    set -euo pipefail
    export CUDA_VISIBLE_DEVICES="${G}"
    ./build/duplex_extract_content \
      --manifest "${HOT}/manifest_b1_train_v4_s${G}.jsonl" \
      --sensevoice "${EAR_ST}" \
      --vocab src/rwkv/rwkv_vocab_v20230424.txt \
      --out "${SHARDS}/b1_train_s${G}.v4cb" --batch-size 64
    ./build/duplex_extract_content \
      --manifest "${HOT}/manifest_b2_train_v4_s${G}.jsonl" \
      --sensevoice "${EAR_ST}" \
      --vocab src/rwkv/rwkv_vocab_v20230424.txt \
      --out "${SHARDS}/b2_train_s${G}.v4cb" --batch-size 64
  ) > "${WORK}/logs/v4_extract_g${G}.log" 2>&1 &
  PIDS+=($!)
done
for PID in "${PIDS[@]}"; do
  wait "${PID}"
done

CUDA_VISIBLE_DEVICES=0 ./build/duplex_extract_content \
  --manifest "${HOT}/manifest_b1_val_v4.jsonl" \
  --sensevoice "${EAR_ST}" \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --out "${SHARDS}/b1_val.v4cb" --batch-size 64 &
P_V1=$!
CUDA_VISIBLE_DEVICES=1 ./build/duplex_extract_content \
  --manifest "${HOT}/manifest_b2_val_v4.jsonl" \
  --sensevoice "${EAR_ST}" \
  --vocab src/rwkv/rwkv_vocab_v20230424.txt \
  --out "${SHARDS}/b2_val.v4cb" --batch-size 64 &
P_V2=$!
wait "${P_V1}"
wait "${P_V2}"

B1_CSV="${SHARDS}/b1_train_s0.v4cb,${SHARDS}/b1_train_s1.v4cb,${SHARDS}/b1_train_s2.v4cb,${SHARDS}/b1_train_s3.v4cb"
B2_CSV="${SHARDS}/b2_train_s0.v4cb,${SHARDS}/b2_train_s1.v4cb,${SHARDS}/b2_train_s2.v4cb,${SHARDS}/b2_train_s3.v4cb"

echo "=== [4/5] Parallel GPU 0 (S_content V4 B1 -> B2 Ortho-LoRA r=8 -> W8A16) & GPU 1 (S_ctrl V3 Arbiter) ==="
(
  set -euo pipefail
  export CUDA_VISIBLE_DEVICES=0
  ./build/duplex_train_content \
    --model "${PUFF_BF16}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --init-projector "${INIT_PROJ}" \
    --train-shards "${B1_CSV}" \
    --val-shards "${SHARDS}/b1_val.v4cb" \
    --out-dir "${OUT}/stage2_b1" \
    --hidden-dim 3072 --stack-k 2 --batch-size 12 --accum-steps 2 \
    --epochs 2 --lr 5e-4 --miss-rank 0

  ./build/duplex_v4_cli --mode cer-eval \
    --model "${PUFF_BF16}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --sensevoice "${EAR_ST}" \
    --content-proj "${OUT}/stage2_b1/content_proj_best.pth" \
    --shard "${SHARDS}/b1_val.v4cb" \
    --max-files 60 || true

  ./build/duplex_train_content \
    --model "${PUFF_BF16}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --sys-prompt-file "${SYS_TXT}" \
    --init-projector "${OUT}/stage2_b1/content_proj_best.pth" \
    --train-shards "${B2_CSV}" \
    --val-shards "${SHARDS}/b2_val.v4cb" \
    --out-dir "${OUT}/stage2_b2_ortho8" \
    --hidden-dim 3072 --stack-k 2 --batch-size 4 --accum-steps 4 --max-seq-len 1024 \
    --epochs 2 --lr 8.5e-5 --nora-rank 8 --adapter-targets all \
    --lora-init ortho --lr-a-mult 2.0 --adam-eps 1e-10 --nora-fast-bf16

  rm -f \
    "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-v2-merged.pth" \
    "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-v2-w8a16.rwkvq" \
    "${REL}/content_proj_best.pth" \
    "${REL}/rwkv7_ear_0p4b_bilingual.safetensors"
  ./build/rwkv-lightning-v1.8.20/rwkv_peft_weight_merge --method nora \
    --model "${PUFF_BF16}" \
    --adapter "${OUT}/stage2_b2_ortho8/content_nora_best.pth" \
    --output "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-v2-merged.pth"
  ./build/rwkv-lightning-v1.8.20/rwkv_quantize --format w8a16 \
    "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-v2-merged.pth" \
    "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-v2-w8a16.rwkvq"
  rm -f "${REL}/rwkv7-g1n-1.5b-bilingual-allrwkv-v2-merged.pth"
  cp "${OUT}/stage2_b2_ortho8/content_proj_best.pth" "${REL}/content_proj_best.pth"
  cp "${EAR_ST}" "${REL}/rwkv7_ear_0p4b_bilingual.safetensors"
) > "${WORK}/logs/v4_gpu0_scontent.log" 2>&1 &
PID_S2=$!

(
  set -euo pipefail
  export CUDA_VISIBLE_DEVICES=1
  ./build/duplex_extract_ctrl \
    --sensevoice "${EAR_ST}" \
    --data-dir "${HOT}/ctrl_2ch" \
    --out-dir "${SHARDS}" \
    --hop-lfr 6 --lookahead-lfr 0 --sv-left-ctx 24

  ./build/duplex_train_ctrl \
    --skip-self-test \
    --model "${PUFF_BF16}" \
    --train "${SHARDS}/train_ctrl.v4ctrl" \
    --val "${SHARDS}/val_ctrl.v4ctrl" \
    --out-dir "${OUT}/stage3_ctrl" \
    --hidden-dim 2048 --miss-rank 0 --epochs 8 --lr 4e-4 \
    --hard-pause-boost 1.5 --asym-tc 0.0 --logit-adj-tau 0.0
  rm -f "${REL}/ctrl_adapter_best.pth"
  cp "${OUT}/stage3_ctrl/ctrl_adapter_best.pth" "${REL}/ctrl_adapter_best.pth"
) > "${WORK}/logs/v4_gpu1_sctrl.log" 2>&1 &
PID_S3=$!

wait "${PID_S2}"
wait "${PID_S3}"
echo "=== [5/5] ALL-RWKV V2 (0.4B EAR + PUFF-V2 BILINGUAL BRAIN + ARBITER + TALKER V4) RELEASE READY -> ${REL} ==="
ls -lh "${REL}"
