#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export MI250_BASE="${MI250_BASE:-$ROOT}"
[ -f "$MI250_BASE/.env" ] && source "$MI250_BASE/.env"
export APP_DIR="$ROOT"
exec "$ROOT/scripts/run_real_verification.sh" "${1:-18430}" "${2:-1}"
