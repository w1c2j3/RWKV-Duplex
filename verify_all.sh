#!/usr/bin/env bash
set -euo pipefail
export MI250_BASE="/tmp/rwkv-speechchat-mi250"
[ -f "/tmp/rwkv-speechchat-mi250/.env" ] && source "/tmp/rwkv-speechchat-mi250/.env"
export APP_DIR="$MI250_BASE/app"
exec "$MI250_BASE/app/scripts/run_real_verification.sh" "${1:-18430}" "${2:-1}"
