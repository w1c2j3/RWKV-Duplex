# Shared by the launchers. Paths are relative to the repository, not the caller.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi
if [[ -z "${BACKEND:-}" ]]; then
    if command -v hipcc >/dev/null || [[ -d /opt/rocm ]]; then BACKEND=hip; else BACKEND=cuda; fi
fi
case "$BACKEND" in
    hip)
        export LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
        export HSA_XNACK=0 MIOPEN_FIND_MODE=FAST
        ;;
    cuda) ;;
    *) echo "Use BACKEND=cuda or BACKEND=hip" >&2; exit 2 ;;
esac
PYTHON="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
if [[ -z "${PYTHON_BIN:-}" && ! -x "$PYTHON" ]]; then
    if [[ -x .venv-rocm/bin/python ]]; then PYTHON="$ROOT/.venv-rocm/bin/python"; else PYTHON=python3; fi
fi
select_gpu() {
    if [[ $BACKEND == hip ]]; then export HIP_VISIBLE_DEVICES="$1"; else export CUDA_VISIBLE_DEVICES="$1"; fi
}
check_port() {
    [[ $1 =~ ^[1-9][0-9]{0,4}$ ]] && (( $1 <= 65535 )) || { echo "Invalid port $1" >&2; exit 2; }
}
