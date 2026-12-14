#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/scripts/env.sh"
check_port "${1:-18430}"
check_port "${2:-18765}"
stop_service() {
    local file="logs/$1-$2.pid" pid
    [[ -f $file ]] || return 0
    pid=$(cat "$file")
    if [[ $pid =~ ^[1-9][0-9]*$ && -O /proc/$pid ]] &&
       grep -zFq "$3" "/proc/$pid/cmdline" && grep -zxFq "$2" "/proc/$pid/cmdline"; then
        kill "$pid"
        echo "Stopped $1 on $2 (PID $pid)"
    fi
    rm -f "$file"
}
stop_service web "${2:-18765}" live_pytorch_lightning_demo.py
stop_service llm "${1:-18430}" rwkv_lighting_cuda
