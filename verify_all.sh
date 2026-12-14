#!/usr/bin/env bash
# Optional V3 evaluation. The evaluation cases can use external search services.
set -euo pipefail
source "$(dirname "$0")/scripts/env.sh"
port="${1:-18430}"
check_port "$port"
select_gpu "${2:-${TTS_GPU:-0}}"
out="$ROOT/verify_$(date +%Y%m%d_%H%M%S)"
url="http://127.0.0.1:$port/v1"
curl -fsS --max-time 5 "$url/models" >/dev/null
mkdir -p "$out"
"$PYTHON" scripts/eval_2p9b_v3_comprehensive.py --base-url "$url" \
    --ood-jsonl evals/eval_voice_ood_20.jsonl --harbor-jsonl evals/eval_harbor_zh.jsonl \
    --out-json "$out/eval_v3_real_verify.json" --label v3_verify
"$PYTHON" scripts/run_mi250_voice_audition.py --base-url "$url" \
    --out-dir "$out/audition" --tts-device cuda:0 --tts-model "$ROOT/model_weights/tts/Qwen3-TTS-12Hz-1.7B-Base"
echo "Evaluation results in $out"
