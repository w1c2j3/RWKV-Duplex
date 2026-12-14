#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export MI250_BASE="${MI250_BASE:-$ROOT}"
exec "$ROOT/scripts/stop_mi250_fullstack.sh" "${1:-18430}" "${2:-18765}"
