#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

for envf in ".env.local" ".env"; do
  if [[ -f "$envf" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$envf"
    set +a
  fi
done

pick_python() {
  for py in ".venv-export/bin/python" ".venv/bin/python" "python3"; do
    if command -v "$py" >/dev/null 2>&1 && "$py" -c "import aiohttp, torch" >/dev/null 2>&1; then
      echo "$py"
      return 0
    fi
  done
  echo ".venv/bin/python"
}

PY="$(pick_python)"
exec "$PY" -u -m py_duplex serve "$@"
