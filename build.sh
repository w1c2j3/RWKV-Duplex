#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/scripts/env.sh"
if [[ ! -f rwkv-lightning/CMakeLists.txt ]]; then git submodule update --init --recursive; fi
if [[ $BACKEND == hip ]]; then
    export CMAKE_PREFIX_PATH="/opt/rocm${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
    arch="-DCMAKE_HIP_ARCHITECTURES=${HIP_ARCH:-gfx90a}"
else
    arch="-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-native}"
fi
cmake -S rwkv-lightning -B "build-$BACKEND" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DRWKV_GPU_BACKEND="${BACKEND^^}" "$arch" -DRWKV7_STATE_TUNING=OFF \
    -DRWKV7_FAST_BUILD_TESTS=OFF -DRWKV_BUILD_PEFT_MERGE=OFF
cmake --build "build-$BACKEND" --target rwkv_lighting_cuda -j "${JOBS:-6}"
