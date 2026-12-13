#!/usr/bin/env bash
# Safely stop ONLY our own RWKV-SpeechChat MI250 processes (recorded in PID files owned by $USER).
# Guaranteed NEVER to touch other users' services (e.g., ports 8001-8008).
set -euo pipefail

BASE="${MI250_BASE:-/home/chase/rwkv-speechchat-mi250}"
LLM_PORT="${1:-18430}"
WEB_PORT="${2:-18765}"
ME="$(whoami)"

stop_pid_file() {
  local pf="$1"
  local label="$2"
  if [ -f "$pf" ]; then
    local pid
    pid="$(cat "$pf" 2>/dev/null || true)"
    if [ -n "$pid" ] && ps -o user= -p "$pid" 2>/dev/null | grep -qx "$ME"; then
      echo "[stop_mi250] Stopping $label (PID=$pid, user=$ME)..."
      kill "$pid" 2>/dev/null || true
      sleep 2
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pf"
  fi
}

stop_pid_file "$BASE/logs/web_demo_${WEB_PORT}.pid" "Web Voice UI (port $WEB_PORT)"
stop_pid_file "$BASE/logs/hip_srv_${LLM_PORT}.pid" "HIP RWKV-7 2.9B server (port $LLM_PORT)"
echo "[stop_mi250] Cleanly stopped our services on ports $LLM_PORT / $WEB_PORT."
