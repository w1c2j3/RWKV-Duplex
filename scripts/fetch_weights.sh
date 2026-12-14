#!/usr/bin/env bash
# Copy only the 17 files referenced by the V3 service.
set -euo pipefail
cd "$(dirname "$0")/.."
server="${1:-rwkv@100.64.0.34}"
base="${2:-/tmp/rwkv-speechchat-mi250}"
opts=(-rt --partial --info=progress2)
if [[ ${DRY_RUN:-0} == 1 ]]; then opts+=(-n --stats); fi
awk '$2 ~ /^models\/(Qwen3-|rwkv7-)/ {print $2}' weights.sha256 |
    rsync "${opts[@]}" --files-from=- "$server:$base/" ./
awk '$2 !~ /^models\/(Qwen3-|rwkv7-)/ {print $2}' weights.sha256 |
    rsync "${opts[@]}" --files-from=- "$server:$base/app/" ./
if [[ ${DRY_RUN:-0} != 1 ]]; then sha256sum -c weights.sha256; fi
