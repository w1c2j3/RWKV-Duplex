#!/usr/bin/env bash
set -euo pipefail
export MI250_BASE="/tmp/rwkv-speechchat-mi250"
exec "$MI250_BASE/app/scripts/stop_mi250_fullstack.sh" "${1:-18430}" "${2:-18765}"
