#!/usr/bin/env bash
# Standby MI250 Full-Stack Voice Web UI Launcher (start ONLY after user confirms audition).
# - Ensures GCD 0 runs native HIP RWKV-7 2.9B v3 BF16 on port 18430
# - Starts GCD 1 ROCm Qwen3-TTS (March 7th, MIOPEN_FIND_MODE=FAST, chunk_size=8 streaming)
#   + GPU SenseVoice 12.5Hz + FastAPI WebSocket mic UI on port 18765 (SSH forward: ssh -L 18765:127.0.0.1:18765 mi250-2)
# NEVER touches ports 8001-8008 or other users' processes.
set -euo pipefail

BASE="${MI250_BASE:-/home/chase/rwkv-speechchat-mi250}"
APP_DIR="${APP_DIR:-$BASE/app}"
LLM_PORT="${1:-18430}"
WEB_PORT="${2:-18765}"
TTS_GPU="${3:-1}"

mkdir -p "$BASE/logs"
if ! curl -sf "http://127.0.0.1:${LLM_PORT}/v1/models" >/dev/null 2>&1; then
  "$APP_DIR/scripts/deploy_mi250_fullstack.sh" "$BASE/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth" "$LLM_PORT" 0
fi

export HIP_VISIBLE_DEVICES="$TTS_GPU"
export HSA_XNACK=0
export MIOPEN_FIND_MODE=FAST
export MIOPEN_LOG_LEVEL=3
export QWEN3_TTS_MODEL_DIR="${QWEN3_TTS_MODEL_DIR:-$BASE/models/Qwen3-TTS-12Hz-1.7B-Base}"

echo $$ > "$BASE/logs/web_demo_${WEB_PORT}.pid"
exec "$BASE/.venv-rocm/bin/python" "$APP_DIR/scripts/live_pytorch_lightning_demo.py" \
  --host 127.0.0.1 \
  --port "$WEB_PORT" \
  --tts-backend qwen3_clone \
  --persona march7th \
  --native-dsh-tools \
  --rwkv-base-url "http://127.0.0.1:${LLM_PORT}/v1"
