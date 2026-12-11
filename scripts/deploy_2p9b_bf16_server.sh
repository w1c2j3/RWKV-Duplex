#!/usr/bin/env bash
set -euo pipefail

# Deploy the unified lossless BF16 RWKV-7 2.9B DSH Search-Voice model on `rwkv-125` GPU 0
# via `rwkv_lighting_cuda` v1.8.18 and set up persistent SSH port forwarding to localhost:18430.
# Both `RWKV-SearchReader` and `RWKV-SpeechChat` connect to http://127.0.0.1:18430/v1 (zero quantization!).

REMOTE_HOST="${RWKV_REMOTE_HOST:-rwkv-125}"
REMOTE_GPU="${RWKV_REMOTE_GPU:-0}"
REMOTE_PORT="${RWKV_REMOTE_PORT:-18430}"
LOCAL_PORT="${RWKV_LOCAL_PORT:-18430}"
MODEL_PATH="${RWKV_REMOTE_MODEL_PATH:-/home/rwkv/search_2p9b/rwkv7-g1m-2.9b-dsh-march7th-v2-merged.pth}"
LIGHTNING_BIN="${RWKV_REMOTE_LIGHTNING_BIN:-/home/rwkv/bench-g1m/lightning-v1.8.18/rwkv_lighting_cuda}"
VOCAB_PATH="${RWKV_REMOTE_VOCAB_PATH:-/home/rwkv/bench-g1m/lightning-v1.8.18/rwkv_vocab_v20230424.txt}"

echo "[deploy] Starting BF16 2.9B rwkv_lighting_cuda on ${REMOTE_HOST} GPU ${REMOTE_GPU} (port ${REMOTE_PORT})..."
ssh "${REMOTE_HOST}" "
  set -euo pipefail
  if [ -f /home/rwkv/search_2p9b/srv_${REMOTE_PORT}.pid ]; then
    kill \$(cat /home/rwkv/search_2p9b/srv_${REMOTE_PORT}.pid) 2>/dev/null || true
    rm -f /home/rwkv/search_2p9b/srv_${REMOTE_PORT}.pid
    sleep 1
  fi
  mkdir -p /home/rwkv/search_2p9b/states
  nohup env CUDA_VISIBLE_DEVICES=${REMOTE_GPU} ${LIGHTNING_BIN} \
    --model-path ${MODEL_PATH} \
    --vocab-path ${VOCAB_PATH} \
    --host 127.0.0.1 --port ${REMOTE_PORT} \
    --decode-batch-size 64 --chunk-size 512 --wkv32 --chunk-load \
    --state-db-path /home/rwkv/search_2p9b/states/states-${REMOTE_PORT}.db \
    >/home/rwkv/search_2p9b/srv_${REMOTE_PORT}.log 2>&1 </dev/null &
  echo \$! > /home/rwkv/search_2p9b/srv_${REMOTE_PORT}.pid
  for i in \$(seq 1 120); do
    if curl -sf http://127.0.0.1:${REMOTE_PORT}/v1/models >/dev/null 2>&1; then
      echo '[deploy] Remote BF16 2.9B server is READY!'
      exit 0
    fi
    sleep 1
  done
  tail -n 30 /home/rwkv/search_2p9b/srv_${REMOTE_PORT}.log
  exit 1
"

echo "[forward] Opening SSH tunnel 127.0.0.1:${LOCAL_PORT} -> ${REMOTE_HOST}:127.0.0.1:${REMOTE_PORT}..."
OLD_FWD="$(pgrep -f "[s]sh .* -L ${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT} ${REMOTE_HOST}" || true)"
if [[ -n "${OLD_FWD}" ]]; then
  kill ${OLD_FWD} 2>/dev/null || true
  sleep 1
fi
ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L "${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" "${REMOTE_HOST}" </dev/null >/dev/null 2>&1

sleep 1
curl -sf "http://127.0.0.1:${LOCAL_PORT}/v1/models" && echo ""
echo "[ready] Unified 2.9B BF16 endpoint live at http://127.0.0.1:${LOCAL_PORT}/v1"
