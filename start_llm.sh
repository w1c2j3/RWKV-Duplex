#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export MI250_BASE="${MI250_BASE:-$ROOT}"
export APP_DIR="$ROOT"
exec "$ROOT/scripts/deploy_mi250_fullstack.sh" \
  "${1:-$MI250_BASE/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth}" \
  "${2:-18430}" \
  "${3:-0}"
