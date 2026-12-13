#!/usr/bin/env bash
# Native AMD Instinct MI250 (CDNA2 gfx90a / ROCm 7.x) Full-Stack Launcher
# - GCD 0: Lossless BF16 RWKV-7 2.9B v3 via native HIP rwkv_lighting_cuda (port 18430, prefix cache vram:8G,ram:0G)
# - GCD 1: Qwen3-TTS-12Hz-1.7B-Base (March 7th voice clone, BF16 + ROCm SDPA + startup warmup) + SenseVoice
# NEVER touches other users' processes or ports (e.g. 8001-8008).
set -euo pipefail

BASE="${MI250_BASE:-/home/chase/rwkv-speechchat-mi250}"
HIP_BIN="${HIP_BIN:-$BASE/rwkv-lightning-v1.8.20/build-hip/rwkv_lighting_cuda}"
VOCAB="${VOCAB_PATH:-$BASE/rwkv-lightning-v1.8.20/assets/rwkv_vocab_v20230424.txt}"
if [ ! -f "$VOCAB" ] && [ -f "$BASE/app/src/rwkv/rwkv_vocab_v20230424.txt" ]; then
  VOCAB="$BASE/app/src/rwkv/rwkv_vocab_v20230424.txt"
fi
MODEL="${1:-$BASE/models/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth}"
PORT="${2:-18430}"
LLM_GPU="${3:-0}"

mkdir -p "$BASE/logs" "$BASE/states"

# Stop ONLY our previous instance on this port if running
PID_FILE="$BASE/logs/hip_srv_${PORT}.pid"
if [ -f "$PID_FILE" ]; then
  OLD_PID=$(cat "$PID_FILE")
  if kill -0 "$OLD_PID" 2>/dev/null; then
    echo "[mi250] Stopping previous HIP server PID=$OLD_PID on port $PORT..."
    kill "$OLD_PID" 2>/dev/null || true
    sleep 2
    kill -9 "$OLD_PID" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
fi

echo "[mi250] Starting native HIP RWKV-7 2.9B on GCD $LLM_GPU (port $PORT, BF16 lossless, prefix-cache vram:8G,ram:0G)..."
env \
  LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}" \
  HIP_VISIBLE_DEVICES="$LLM_GPU" \
  HSA_XNACK=0 \
  HSA_NO_SCRATCH_RECLAIM=1 \
  HSA_FORCE_FINE_GRAIN_PCIE=1 \
  HIP_FORCE_DEV_KERNARG=1 \
  nohup "$HIP_BIN" \
    --model-path "$MODEL" \
    --vocab-path "$VOCAB" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --decode-batch-size 16 \
    --chunk-size 512 \
    --wkv32 \
    --chunk-load \
    --cmix-sparse no-fc \
    --prefix-cache-capacity "vram:8G,ram:0G" \
    --state-db-path "$BASE/states/states-${PORT}.db" \
    > "$BASE/logs/hip_srv_${PORT}.log" 2>&1 < /dev/null &

NEW_PID=$!
echo "$NEW_PID" > "$PID_FILE"
echo "[mi250] Launched PID=$NEW_PID; waiting for /v1/models..."
for i in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[mi250] READY: $(curl -s "http://127.0.0.1:${PORT}/v1/models")"
    exit 0
  fi
  sleep 1
done
echo "[mi250] ERROR: server did not become ready in 90s; log tail:"
tail -n 30 "$BASE/logs/hip_srv_${PORT}.log"
exit 1
