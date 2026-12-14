#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/scripts/env.sh"
MODEL="${1:-$ROOT/model_weights/llm/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth}"
PORT="${2:-18430}"
check_port "$PORT"
select_gpu "${3:-${LLM_GPU:-0}}"
BIN="${LIGHTNING_BIN:-$ROOT/build-$BACKEND/rwkv_lighting_cuda}"
VOCAB="$ROOT/rwkv-lightning/assets/rwkv_vocab_v20230424.txt"
[[ -x $BIN ]] || { echo "Missing $BIN. Run ./build.sh" >&2; exit 1; }
for f in "$MODEL" "$VOCAB"; do [[ -s $f ]] || { echo "Missing $f" >&2; exit 1; }; done
mkdir -p logs states
log="logs/llm-$PORT.log"
pidfile="logs/llm-$PORT.pid"
if curl -s --max-time 2 "http://127.0.0.1:$PORT/" >/dev/null; then
    echo "Port $PORT already in use" >&2
    exit 1
fi
nohup "$BIN" --model-path "$MODEL" --vocab-path "$VOCAB" --host 127.0.0.1 --port "$PORT" \
    --decode-batch-size "${BATCH_SIZE:-1}" --chunk-size 512 --wkv32 --chunk-load --cmix-sparse no-fc \
    --prefix-cache-capacity "${PREFIX_CACHE:-vram:1G,ram:0G}" --state-db-path "$ROOT/states/states-$PORT.db" \
    > "$log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$pidfile"
for _ in {1..120}; do
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    if curl -sf --max-time 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
        echo "Lightning ready on http://127.0.0.1:$PORT/v1 (PID $pid)"
        exit 0
    fi
    sleep 1
done
kill "$pid" 2>/dev/null || true
rm -f "$pidfile"
tail -25 "$log" >&2
exit 1
