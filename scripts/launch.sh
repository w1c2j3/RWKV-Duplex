# Shared startup checks. Source after scripts/env.sh.
fail() {
    printf '启动检查失败：%s\n' "$*" >&2
    exit 1
}

require_file() {
    [[ -f $1 && -r $1 && -s $1 ]] || fail "文件不存在、为空或不可读：$1"
}

check_listener() {
    "$PYTHON" - "$1" "$2" <<'PY'
import socket
import sys

host, port = sys.argv[1], int(sys.argv[2])
try:
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
except OSError as exc:
    sys.exit(f"无法绑定 {host}:{port}，请检查地址和端口占用。{exc}")
PY
}

llm_ready() {
    curl --noproxy '*' -fs --max-time 2 "$LLM_URL/models" |
        "$PYTHON" -c 'import json,sys; sys.exit(not json.load(sys.stdin).get("data"))' 2>/dev/null
}

wait_for_llm() {
    local pid=$1
    for _ in {1..120}; do
        kill -0 "$pid" 2>/dev/null || break
        if llm_ready; then
            echo "Lightning 已就绪 $LLM_URL (PID $pid)"
            return 0
        fi
        sleep 1
    done
    kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
    tail -n 25 "$LOG_FILE" >&2
    fail "Lightning 已退出或就绪超时，完整日志见 $LOG_FILE"
}

check_voice_files_and_ports() {
    local file HTTP_HOST="$WEB_HOST"
    require_file weights.sha256
    while read -r _ file; do
        require_file "$file"
    done < weights.sha256
    if [[ $WEB_TLS_PORT != 0 ]]; then
        check_port "$WEB_TLS_PORT"
        HTTP_HOST=127.0.0.1
        [[ -n ${WEB_TLS_CERT:-} && -n ${WEB_TLS_KEY:-} ]] || fail "请在 .env 设置 WEB_TLS_CERT 和 WEB_TLS_KEY"
        require_file "$WEB_TLS_CERT"
        require_file "$WEB_TLS_KEY"
        "$PYTHON" -c 'import ssl,sys; ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(*sys.argv[1:])' "$WEB_TLS_CERT" "$WEB_TLS_KEY"
        check_listener "$WEB_HOST" "$WEB_TLS_PORT"
    fi
    [[ $LLM_PORT != "$WEB_PORT" && $WEB_TLS_PORT != "$WEB_PORT" && $WEB_TLS_PORT != "$LLM_PORT" ]] || fail "三个端口不能重复"
    check_listener "$HTTP_HOST" "$WEB_PORT"
}
