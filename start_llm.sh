#!/usr/bin/env bash
set -euo pipefail

# 环境变量和默认配置（依次可传入权重路径、端口、GPU 编号）
source "$(dirname "$0")/scripts/env.sh"
source "$ROOT/scripts/launch.sh"
CHECK_ONLY=0
if [[ ${1:-} == --check ]]; then CHECK_ONLY=1; shift; fi

export LLM_GPU="${3:-${LLM_GPU:-0}}"
export LLM_PORT="${2:-${LLM_PORT:-18430}}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export PREFIX_CACHE="${PREFIX_CACHE:-vram:1G,ram:0G}"
export LIGHTNING_BIN="${LIGHTNING_BIN:-$ROOT/build-$BACKEND/rwkv_lighting_cuda}"
export LLM_MODEL="${1:-${LLM_MODEL:-$ROOT/model_weights/llm/rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth}}"
VOCAB="$ROOT/rwkv-lightning/assets/rwkv_vocab_v20230424.txt"
LLM_URL="http://127.0.0.1:$LLM_PORT/v1"
LOG_FILE="$ROOT/logs/llm-$LLM_PORT.log"
PID_FILE="$ROOT/logs/llm-$LLM_PORT.pid"

# 检查运行环境
check_port "$LLM_PORT"
select_gpu "$LLM_GPU"
[[ -x $LIGHTNING_BIN ]] || fail "找不到推理程序 $LIGHTNING_BIN，请先运行 ./build.sh"
command -v "$PYTHON" >/dev/null || fail "找不到 Python：$PYTHON"
require_file "$LLM_MODEL"
require_file "$VOCAB"
mkdir -p logs states
if llm_ready; then
    echo "语言模型接口已就绪 $LLM_URL，跳过重复启动。"
    exit 0
fi
check_listener 127.0.0.1 "$LLM_PORT"
echo "Lightning 检查通过，后端 $BACKEND，GPU $LLM_GPU，端口 $LLM_PORT"
if (( CHECK_ONLY )); then exit 0; fi

# 后台启动，等待模型加载完成
echo "正在加载 $LLM_MODEL，日志见 $LOG_FILE"
date '+--- %F %T ---' >> "$LOG_FILE"
nohup setsid "$LIGHTNING_BIN" \
    --model-path "$LLM_MODEL" \
    --vocab-path "$VOCAB" \
    --host 127.0.0.1 \
    --port "$LLM_PORT" \
    --decode-batch-size "$BATCH_SIZE" \
    --chunk-size 512 \
    --wkv32 \
    --chunk-load \
    --cmix-sparse no-fc \
    --prefix-cache-capacity "$PREFIX_CACHE" \
    --state-db-path "$ROOT/states/states-$LLM_PORT.db" \
    >> "$LOG_FILE" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$PID_FILE"
wait_for_llm "$pid"
