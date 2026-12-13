#!/usr/bin/env bash
set -euo pipefail
export MI250_BASE="/tmp/rwkv-speechchat-mi250"
exec "$MI250_BASE/app/scripts/deploy_mi250_fullstack.sh" \
  "${1:-$MI250_BASE/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth}" \
  "${2:-18430}" \
  "${3:-0}"
