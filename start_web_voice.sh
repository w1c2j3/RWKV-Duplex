#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/scripts/env.sh"
LLM_PORT="${1:-18430}"
WEB_PORT="${2:-18765}"
check_port "$LLM_PORT"
check_port "$WEB_PORT"
web_gpu="${3:-${TTS_GPU:-0}}"
missing=0
while read -r hash file; do
    if [[ ! -s $file ]]; then echo "Missing $file" >&2; missing=1; fi
done < weights.sha256
if ((missing)); then echo 'Run ./scripts/fetch_weights.sh' >&2; exit 1; fi
mkdir -p logs
if ! curl -sf --max-time 2 "http://127.0.0.1:$LLM_PORT/v1/models" >/dev/null; then
    ./start_llm.sh "" "$LLM_PORT"
fi
select_gpu "$web_gpu"
export QWEN3_TTS_MODEL_DIR="$ROOT/model_weights/tts/Qwen3-TTS-12Hz-1.7B-Base"
echo $$ > "logs/web-$WEB_PORT.pid"
exec "$PYTHON" scripts/live_pytorch_lightning_demo.py --host "${WEB_HOST:-127.0.0.1}" --port "$WEB_PORT" \
    --rwkv-base-url "http://127.0.0.1:$LLM_PORT/v1"
