#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Safely load key=value defaults without arbitrary shell execution.
# Precedence: existing exported CLI env vars > .env.local > .env
load_env_file() {
  local file="$1"
  [[ -f "$file" ]] || return 0
  local line key val
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" || "${line:0:1}" == "#" ]] && continue
    if [[ "$line" == export[[:space:]]* ]]; then
      line="${line#export}"
      line="${line#"${line%%[![:space:]]*}"}"
    fi
    [[ "$line" == *=* ]] || continue
    key="${line%%=*}"
    val="${line#*=}"
    key="${key%"${key##*[![:space:]]}"}"
    val="${val#"${val%%[![:space:]]*}"}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    if [[ ${#val} -ge 2 ]]; then
      if [[ "${val:0:1}" == '"' && "${val: -1}" == '"' ]] || [[ "${val:0:1}" == "'" && "${val: -1}" == "'" ]]; then
        val="${val:1:${#val}-2}"
      fi
    fi
    if [[ -z "${!key+x}" ]]; then
      export "$key=$val"
    fi
  done < "$file"
}

load_env_file ".env.local"
load_env_file ".env"

pick_python() {
  for py in ".venv-export/bin/python" ".venv/bin/python" "python3"; do
    if command -v "$py" >/dev/null 2>&1 && "$py" -c "import aiohttp, torch, numpy" >/dev/null 2>&1; then
      echo "$py"
      return 0
    fi
  done
  return 1
}

if ! PY="$(pick_python)"; then
  echo "[ERROR] Could not find a Python interpreter with 'aiohttp', 'torch', and 'numpy' installed." >&2
  echo "        Checked: .venv-export/bin/python, .venv/bin/python, python3" >&2
  echo "        Install dependencies first, e.g.: .venv/bin/pip install aiohttp torch numpy requests" >&2
  exit 1
fi

exec "$PY" -u -m py_duplex serve "$@"
