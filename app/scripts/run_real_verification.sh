#!/usr/bin/env bash
# End-to-End Real Verification Suite for RWKV-7 2.9B v3 on AMD MI250.
# Runs:
#   1. Native HIP health & HBM2e prefix cache check (port 18430)
#   2. Latency/throughput bench + 20-case Chinese Voice OOD + 47-case Harbor deterministic suite
#   3. 5-turn full-stack March 7th voice audition (GCD 0 HIP LLM + GCD 1 ROCm Qwen3-TTS + SenseVoice round-trip ASR)
set -euo pipefail

BASE="${MI250_BASE:-/home/chase/rwkv-speechchat-mi250}"
APP_DIR="${APP_DIR:-$BASE/app}"
LLM_PORT="${1:-18430}"
TTS_GPU="${2:-1}"
PY="${ROCM_PYTHON:-$BASE/.venv-rocm/bin/python}"
OUT_DIR="$BASE/verify_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"

echo "=== [1/3] Verifying HIP server on http://127.0.0.1:${LLM_PORT}/v1 ==="
curl -sf "http://127.0.0.1:${LLM_PORT}/v1/models"
echo ""

echo "=== [2/3] Running Latency + 20-Case Chinese Voice OOD + 47-Case Harbor Benchmark ==="
"$PY" "$APP_DIR/scripts/eval_2p9b_v3_comprehensive.py" \
  --base-url "http://127.0.0.1:${LLM_PORT}/v1" \
  --ood-jsonl "$BASE/evals/eval_voice_ood_20.jsonl" \
  --harbor-jsonl "$BASE/evals/eval_harbor_zh.jsonl" \
  --out-json "$OUT_DIR/eval_v3_real_verify.json" \
  --label "v3_verify"

echo "=== [3/3] Running 5-Turn Full-Stack March 7th Voice Audition (GCD 0 + GCD ${TTS_GPU}) ==="
HIP_VISIBLE_DEVICES="$TTS_GPU" \
HSA_XNACK=0 \
MIOPEN_FIND_MODE=FAST \
MIOPEN_LOG_LEVEL=3 \
  "$PY" "$APP_DIR/scripts/run_mi250_voice_audition.py" \
  --base-url "http://127.0.0.1:${LLM_PORT}/v1" \
  --out-dir "$OUT_DIR/audition" \
  --tts-device "cuda:0" \
  --tts-model "$BASE/models/Qwen3-TTS-12Hz-1.7B-Base"

echo "=== VERIFICATION COMPLETE ==="
echo "Eval JSON : $OUT_DIR/eval_v3_real_verify.json"
echo "Demo WAV  : $OUT_DIR/audition/mi250_v3_march7th_fullstack_demo.wav"
echo "Metrics   : $OUT_DIR/audition/mi250_voice_audition_metrics.json"
