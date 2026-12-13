#!/usr/bin/env bash
set -euo pipefail
export MI250_BASE="/tmp/rwkv-speechchat-mi250"
[ -f "/tmp/rwkv-speechchat-mi250/.env" ] && source "/tmp/rwkv-speechchat-mi250/.env"
export APP_DIR="$MI250_BASE/app"
export QWEN3_TTS_MODEL_DIR="$MI250_BASE/models/Qwen3-TTS-12Hz-1.7B-Base"
exec "$MI250_BASE/app/scripts/start_mi250_voice_demo.sh" "${1:-18430}" "${2:-18765}" "${3:-1}"
