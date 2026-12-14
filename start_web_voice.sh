#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export MI250_BASE="${MI250_BASE:-$ROOT}"
[ -f "$MI250_BASE/.env" ] && source "$MI250_BASE/.env"
export APP_DIR="$ROOT"
export QWEN3_TTS_MODEL_DIR="${QWEN3_TTS_MODEL_DIR:-$MI250_BASE/models/Qwen3-TTS-12Hz-1.7B-Base}"
exec "$ROOT/scripts/start_mi250_voice_demo.sh" "${1:-18430}" "${2:-18765}" "${3:-1}"
