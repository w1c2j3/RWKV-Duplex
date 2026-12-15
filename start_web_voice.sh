#!/usr/bin/env bash
set -euo pipefail

# 环境变量和默认配置（依次可传入模型端口、网页端口、GPU 编号）
source "$(dirname "$0")/scripts/env.sh"
source "$ROOT/scripts/launch.sh"
CHECK_ONLY=0
if [[ ${1:-} == --check ]]; then CHECK_ONLY=1; shift; fi

export LLM_PORT="${1:-${LLM_PORT:-18430}}"
export WEB_PORT="${2:-${WEB_PORT:-18765}}"
export WEB_HOST="${WEB_HOST:-127.0.0.1}"
export WEB_TLS_PORT="${WEB_TLS_PORT:-0}"
export TTS_GPU="${3:-${TTS_GPU:-0}}"
export QWEN3_TTS_MODEL_DIR="$ROOT/model_weights/tts/Qwen3-TTS-12Hz-1.7B-Base"
export PYTHONUNBUFFERED=1
export NO_SEARCH="${NO_SEARCH:-0}"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-},${no_proxy:-}"
export no_proxy="$NO_PROXY"
LLM_URL="http://127.0.0.1:$LLM_PORT/v1"
LOG_FILE="$ROOT/logs/web-$WEB_PORT.log"
PID_FILE="$ROOT/logs/web-$WEB_PORT.pid"

# 检查权重、Python 环境和监听地址
check_port "$LLM_PORT"
check_port "$WEB_PORT"
command -v "$PYTHON" >/dev/null || fail "找不到 Python：$PYTHON"
mkdir -p logs
check_voice_files_and_ports
echo "语音服务检查通过，Python $PYTHON，GPU $TTS_GPU，HTTP $WEB_PORT，HTTPS $WEB_TLS_PORT"
if (( CHECK_ONLY )); then
    "$PYTHON" scripts/live_pytorch_lightning_demo.py --help >/dev/null
    ./start_llm.sh --check "" "$LLM_PORT"
    exit 0
fi

# 按需启动语言模型，再在前台运行语音服务
if ! llm_ready; then
    ./start_llm.sh "" "$LLM_PORT"
fi
select_gpu "$TTS_GPU"
echo "正在加载语音模型，日志见 $LOG_FILE"
echo "$$" > "$PID_FILE"
exec "$PYTHON" scripts/live_pytorch_lightning_demo.py \
    --host "$WEB_HOST" \
    --port "$WEB_PORT" \
    --rwkv-base-url "$LLM_URL" \
    > >(tee -a "$LOG_FILE") 2>&1
