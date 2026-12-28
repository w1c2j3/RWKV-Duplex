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
mkdir -p "${WORK}/.torch_ext_lane1"

# 1. Finish final 900 steps (Step 1800 -> 2700) of Stage 0 Bilingual Pure RWKV-7 Causal Ear on GPUs 0,1
export CUDA_VISIBLE_DEVICES=0,1
RESUME_ARG=()
if [ -f "${DATA}/runs/stage0_ear_bilingual/latest_ear_ckpt.pt" ]; then
  RESUME_ARG=(--resume "${DATA}/runs/stage0_ear_bilingual/latest_ear_ckpt.pt")
elif [ -f "${DATA}/runs/stage0_ear_bilingual/best_ear_ckpt.pt" ]; then
  RESUME_ARG=(--resume "${DATA}/runs/stage0_ear_bilingual/best_ear_ckpt.pt")
fi

echo "[4-GPU Lane 1 | GPUs 0,1] Resuming Stage 0 Bilingual RwkvCausalEar (Step 1800 -> 2700)..."
torchrun --standalone --nproc_per_node=2 --master_port=29511 \
  -m all_rwkv.ear.train_stage0_ear_ddp \
  --data-root "${DATA}/datasets_raw" \
  --rwkv7-pth "${DATA}/models/rwkv7-g1d-0.1b-20260129-ctx8192.pth" \
  --sensevoice-safetensors "${DATA}/models/duplex_opensource/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors" \
  --sensevoice-small-pt "${DATA}/models/SenseVoiceSmall/model.pt" \
  --out-dir "${DATA}/runs/stage0_ear_bilingual" \
  "${RESUME_ARG[@]}" \
  --batch-size 16 --grad-accum 2 --num-workers 4 \
  --max-steps 2700 --warmup-steps 150 --lr 4e-4 --head-lr-mult 2.5 \
  --val-every 300 --save-every 450 --log-every 25

EAR_ST="${DATA}/runs/stage0_ear_bilingual/best_rwkv7_ear_bilingual.safetensors"
if [ ! -f "${EAR_ST}" ]; then
  EAR_ST="${DATA}/runs/stage0_ear_bilingual/rwkv7_ear_bilingual.safetensors"
fi
echo "[4-GPU Lane 1] Stage 0 Bilingual Ear COMPLETE -> ${EAR_ST}"

# Re-point SmoothConv symlinks in hot_duplex_v4/ctrl_2ch/real_zh to local NVMe path
python -c "
from pathlib import Path
import os
real_zh = Path('${HOT}/ctrl_2ch/real_zh')
sc_local = Path('${DATA}/datasets_raw/smoothconv_2ch')
if real_zh.is_dir() and sc_local.is_dir():
    by_name = {p.name: p for p in sc_local.rglob('*') if p.is_file() and not p.name.endswith('.done')}
    fixed = 0
    for p in list(real_zh.rglob('*')):
        if p.is_symlink() or (not p.is_dir() and not p.exists()):
            tgt = by_name.get(p.name)
            if tgt is not None:
                p.unlink(missing_ok=True)
                os.symlink(tgt, p)
                fixed += 1
    print(f'[4-GPU Lane 1] Re-pointed {fixed} real_zh SmoothConv symlinks to local NVMe!')
"

BASE_1P5B="${DATA}/models/rwkv7-g1n-1.5b-20261212-ctx65536.pth"
SHARDS="${DATA}/shards/duplex_allrwkv_bilingual"
OUT="${DATA}/runs/duplex_allrwkv_1p5b"
mkdir -p "${SHARDS}" "${OUT}"/{stage2_b1,stage2_b2_ortho32,stage3_ctrl,release}

python -c "
from pathlib import Path
from py_duplex.voices import build_persona_system_prompt
Path('${OUT}/march7th_bilingual_sys.txt').write_text(build_persona_system_prompt('march7th'), encoding='utf-8')
"

# 2A. GPU 0: Bilingual S_content (Extract -> B1 -> B2 Ortho-LoRA r=32 -> Merge -> W8A16 Quantize)
(
  set -euo pipefail
  export CUDA_VISIBLE_DEVICES=0
  python -c "
import random
from pathlib import Path
lines = Path('${HOT}/manifest_b1_val.jsonl').read_text(encoding='utf-8').splitlines()
random.Random(20261227).shuffle(lines)
Path('${HOT}/manifest_b1_val_2500.jsonl').write_text('\n'.join(lines[:2500]) + '\n', encoding='utf-8')
"
  echo "[4-GPU GPU 0 | S_content] 1/5 Extracting Bilingual B1 & B2 .v4cb shards via Pure RWKV-7 Causal Ear..."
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

  echo "[4-GPU GPU 0 | S_content] 2/5 Training Stage 2-B1 Bilingual Audio Projector (Frozen 1.5B, h=3072, stack_k=2)..."
  ./build/duplex_train_content \
    --model "${BASE_1P5B}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --train-shards "${SHARDS}/b1_train.v4cb" \
    --val-shards "${SHARDS}/b1_val.v4cb" \
    --out-dir "${OUT}/stage2_b1" \
    --hidden-dim 3072 --stack-k 2 --batch-size 16 --accum-steps 2 \
    --epochs 2 --lr 6e-4 --miss-rank 0

  echo "[4-GPU GPU 0 | S_content] 3/5 Training Stage 2-B2 Bilingual Spoken Dialogue + Wait/Repeat + Ortho-LoRA r=32..."
  ./build/duplex_train_content \
    --model "${BASE_1P5B}" \
    --vocab src/rwkv/rwkv_vocab_v20230424.txt \
    --sys-prompt-file "${OUT}/march7th_bilingual_sys.txt" \
    --init-projector "${OUT}/stage2_b1/content_proj_best.pth" \
    --train-shards "${SHARDS}/b2_train.v4cb" \
    --val-shards "${SHARDS}/b2_val.v4cb" \
    --out-dir "${OUT}/stage2_b2_ortho32" \
    --hidden-dim 3072 --stack-k 2 --batch-size 4 --accum-steps 4 --max-seq-len 512 \
    --epochs 3 --lr 2e-4 --nora-rank 32 --adapter-targets all \
    --lora-init ortho --lr-a-mult 2.0 --adam-eps 1e-10 --nora-fast-bf16

  echo "[4-GPU GPU 0 | S_content] 4/5 Merging Ortho-LoRA r=32 into BF16 Backbone..."
  ./build/rwkv-lightning-v1.8.20/rwkv_peft_weight_merge --method nora \
    --model "${BASE_1P5B}" \
    --adapter "${OUT}/stage2_b2_ortho32/content_nora_best.pth" \
    --output "${OUT}/release/rwkv7-g1n-1.5b-bilingual-allrwkv-merged.pth"

  echo "[4-GPU GPU 0 | S_content] 5/5 Quantizing Merged Bilingual Backbone to W8A16 (.rwkvq)..."
  ./build/rwkv-lightning-v1.8.20/rwkv_quantize --format w8a16 \
    "${OUT}/release/rwkv7-g1n-1.5b-bilingual-allrwkv-merged.pth" \
    "${OUT}/release/rwkv7-g1n-1.5b-bilingual-allrwkv-w8a16.rwkvq"
  cp "${OUT}/stage2_b2_ortho32/content_proj_best.pth" "${OUT}/release/content_proj_best.pth"
  cp "${EAR_ST}" "${OUT}/release/rwkv7_ear_bilingual.safetensors"
  echo "[4-GPU GPU 0 | S_content] ALL S_CONTENT STAGES COMPLETE!"
) > "${WORK}/logs/step5_gpu0_content.log" 2>&1 &
PID_S2=$!

# 2B. GPU 1: Bilingual S_ctrl (Extract 480 Stereo 2ch Sessions -> Train 5-Class Full-Duplex Arbiter)
(
  set -euo pipefail
  export CUDA_VISIBLE_DEVICES=1
  echo "[4-GPU GPU 1 | S_ctrl] 1/2 Extracting Bilingual Stereo 360ms .v4ctrl shards via Pure RWKV-7 Causal Ear..."
  ./build/duplex_extract_ctrl \
    --sensevoice "${EAR_ST}" \
    --data-dir "${HOT}/ctrl_2ch" \
    --out-dir "${SHARDS}" \
    --hop-lfr 6 --lookahead-lfr 0 --sv-left-ctx 24

  echo "[4-GPU GPU 1 | S_ctrl] 2/2 Training Stage 3 Bilingual 5-Class Full-Duplex Arbiter..."
  ./build/duplex_train_ctrl \
    --skip-self-test \
    --model "${BASE_1P5B}" \
    --train "${SHARDS}/train_ctrl.v4ctrl" \
    --val "${SHARDS}/val_ctrl.v4ctrl" \
    --out-dir "${OUT}/stage3_ctrl" \
    --hidden-dim 2048 --miss-rank 0 --epochs 8 --lr 4e-4 \
    --hard-pause-boost 1.5 --asym-tc 0.0 --logit-adj-tau 0.0
  cp "${OUT}/stage3_ctrl/ctrl_adapter_best.pth" "${OUT}/release/ctrl_adapter_best.pth"
  echo "[4-GPU GPU 1 | S_ctrl] ALL S_CTRL STAGES COMPLETE!"
) > "${WORK}/logs/step5_gpu1_ctrl.log" 2>&1 &
PID_S3=$!

echo "[4-GPU Lane 1] Launched GPU 0 (S_content PID=${PID_S2}) & GPU 1 (S_ctrl PID=${PID_S3}) in parallel!"
wait "${PID_S2}"
wait "${PID_S3}"
echo "[4-GPU Lane 1] ALL EAR + BRAIN + ARBITER TRAINING COMPLETE!"
