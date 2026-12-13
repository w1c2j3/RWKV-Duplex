#!/usr/bin/env bash
# Lossless BF16 C++ NoRA weight merge: Base 2.9B + nora_r32_zh_v3_adapter-final.pth -> rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth
set -euo pipefail

BASE="${MI250_BASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MERGE_BIN="${MERGE_BIN:-$BASE/rwkv-lightning-v1.8.20/build-hip/rwkv_peft_weight_merge}"
BASE_PTH="${1:-$BASE/models/rwkv7-g1m-2.9b-20261130-ctx65536.pth}"
ADAPTER_PTH="${2:-$BASE/adapters/nora_r32_zh_v3_adapter-final.pth}"
OUT_PTH="${3:-$BASE/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth}"
THREADS="${THREADS:-16}"

if [ ! -x "$MERGE_BIN" ]; then
  echo "ERROR: rwkv_peft_weight_merge not found at $MERGE_BIN (set MERGE_BIN=... or build rwkv-lightning-v1.8.20 first)" >&2
  exit 1
fi
if [ -f "$OUT_PTH" ]; then
  echo "[merge_v3_bf16] Output already exists: $OUT_PTH (remove first to re-merge)"
  exit 0
fi

echo "[merge_v3_bf16] Merging lossless BF16 NoRA (--threads $THREADS)..."
"$MERGE_BIN" \
  --method nora \
  --threads "$THREADS" \
  --model "$BASE_PTH" \
  --adapter "$ADAPTER_PTH" \
  --output "$OUT_PTH"

ls -lh "$OUT_PTH"
echo "[merge_v3_bf16] MERGE_DONE"
