#!/usr/bin/env bash
# Unified NVIDIA (CUDA) + AMD (ROCm/HIP) Stage 2 Dual-Clock 2.9B Thinker Launcher
# Uses the exact same `fla-core` Triton `chunk_rwkv7` kernel & PyTorch DDP/RCCL code on both platforms.
# Usage: ./launch_stage2_any_gpu.sh [NGPU=4] [EXTRA_ARGS...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NGPU="${1:-4}"
shift || true

PYTHON="${PYTHON_BIN:-python3}"
TORCHRUN="${TORCHRUN_BIN:-torchrun}"

# Auto-detect AMD ROCm vs NVIDIA CUDA
IS_ROCM="$("$PYTHON" -c 'import torch; print(1 if getattr(torch.version, "hip", None) else 0)')"
if [ "$IS_ROCM" = "1" ]; then
  export HSA_XNACK="${HSA_XNACK:-0}"
  export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"
  export MIOPEN_LOG_LEVEL="${MIOPEN_LOG_LEVEL:-3}"
  echo "[launch_stage2] Detected AMD ROCm/HIP (RCCL + Triton fla-core, NGPU=$NGPU)"
else
  echo "[launch_stage2] Detected NVIDIA CUDA (NCCL + Triton fla-core, NGPU=$NGPU)"
fi

# Verify `fla.ops.rwkv7.chunk_rwkv7` is available (install pure `fla-core --no-deps` to avoid transformers conflicts)
if ! "$PYTHON" -c "from fla.ops.rwkv7 import chunk_rwkv7" >/dev/null 2>&1; then
  echo "[launch_stage2] ERROR: fla-core not found in PYTHONPATH. Install with:" >&2
  echo "  uv pip install --python $PYTHON --target $ROOT/.pydeps --no-deps fla-core" >&2
  echo "  export PYTHONPATH=$ROOT/.pydeps:\$PYTHONPATH" >&2
  exit 1
fi

export PYTHONPATH="${ROOT}/.pydeps:${ROOT}:${ROOT}/pure_rwkv_v2:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

exec "$TORCHRUN" --standalone --nproc_per_node="$NGPU" \
  "$ROOT/pure_rwkv_v2/train/train_stage2_dual_clock.py" "$@"
