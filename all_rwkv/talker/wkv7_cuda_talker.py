"""NVIDIA CUDA (`nvcc`, `sm_89` / `sm_90` / `sm_120` Blackwell compatible) Exact WKV-7 Autograd Operator.

Upgrades over V3 `wkv7_hip_op.py`:
  1. Pure NVIDIA CUDA (`cuda_runtime.h`, `cuda_bf16.h`, `cuda_fp16.h`, `ATen/cuda/CUDAContext.h`)
     self-contained exact FP32-state / BF16-or-FP16-IO checkpointed WKV-7 forward + backward kernel.
  2. Zero `-ffast-math` / `--use_fast_math` NaN traps and zero ROCm-only `--offload-arch` flags.
  3. Auto-detects active GPU compute capability (`sm_89`, `sm_90`, `sm_120`, etc.) and isolates build cache
     per architecture so multi-rank DDP builds never collide.
  4. Fast single-step `wkv7_step_single` (`T == 1` streaming decode) and exact `wkv7_ref` fallback.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.autograd import Function

_WKV_SCALE = -math.exp(-0.5)  # -0.6065306597126334
_EXT = None
_EXT_TRIED = False

ROOT = Path(__file__).resolve().parents[2]

_STANDALONE_CUDA_HPP = r"""
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace rwkv7_state_tuning {

enum class IoType : std::uint8_t { F16, BF16 };

struct WkvShape {
  int batch = 0;
  int time = 0;
  int heads = 0;
  int head_size = 64;
  const int *offsets = nullptr;
  const std::uint8_t *doc_start = nullptr;
  const float *doc_initial_state = nullptr;
};

constexpr int kWkvCheckpointInterval = 16;

struct WkvTapeView {
  float *data = nullptr;
  std::size_t elements = 0;
};

std::size_t wkv_checkpoint_elements(const WkvShape &shape);
std::size_t wkv_tape_elements(const WkvShape &shape);

void wkv_forward(cudaStream_t stream, IoType io_type, const WkvShape &shape,
                 const float *initial_state, const void *r, const void *w,
                 const void *k, const void *v, const void *a, const void *b,
                 void *y, float *final_state, WkvTapeView tape);

void wkv_backward_input(cudaStream_t stream, IoType io_type,
                        const WkvShape &shape, const void *r, const void *w,
                        const void *k, const void *v, const void *a,
                        const void *b, const void *dy, const float *ds_final,
                        WkvTapeView tape, float *ds_initial, void *dr, void *dw,
                        void *dk, void *dv, void *da, void *db,
                        float *ds_doc_accum = nullptr);

} // namespace rwkv7_state_tuning
"""

_TAPE_HELPER_CPP = r"""
#include "wkv7_standalone_cuda.hpp"

#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace rwkv7_state_tuning {
namespace {

std::size_t product(std::initializer_list<std::size_t> values) {
  std::size_t result = 1;
  for (std::size_t value : values) {
    if (value > std::numeric_limits<std::size_t>::max() / result) {
      throw std::overflow_error("WKV7 tape size overflow");
    }
    result *= value;
  }
  return result;
}

void check(const WkvShape &shape) {
  if (shape.batch <= 0 || shape.time <= 0 || shape.heads <= 0 ||
      shape.head_size != 64) {
    throw std::invalid_argument("WKV7 requires B,T,H > 0 and head_size == 64");
  }
}

} // namespace

std::size_t wkv_checkpoint_elements(const WkvShape &shape) {
  check(shape);
  const std::size_t rows = product({static_cast<std::size_t>(
                                        shape.offsets ? 1 : shape.batch),
                                    static_cast<std::size_t>(shape.time)});
  const std::size_t slots =
      (rows + kWkvCheckpointInterval - 1) / kWkvCheckpointInterval +
      static_cast<std::size_t>(shape.batch) - 1;
  return product({slots, static_cast<std::size_t>(shape.heads),
                  static_cast<std::size_t>(shape.head_size),
                  static_cast<std::size_t>(shape.head_size)});
}

std::size_t wkv_tape_elements(const WkvShape &shape) {
  const std::size_t scratch = product(
      {static_cast<std::size_t>(shape.batch),
       static_cast<std::size_t>(shape.heads),
       static_cast<std::size_t>(kWkvCheckpointInterval),
       static_cast<std::size_t>(shape.head_size),
       static_cast<std::size_t>(shape.head_size)});
  const std::size_t checkpoints = wkv_checkpoint_elements(shape);
  if (checkpoints > std::numeric_limits<std::size_t>::max() - scratch)
    throw std::overflow_error("WKV7 tape size overflow");
  return checkpoints + scratch;
}

} // namespace rwkv7_state_tuning
"""

_CUDA_KERNEL_CU = r"""
#include "wkv7_standalone_cuda.hpp"

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace rwkv7_state_tuning {
namespace {

constexpr int kN = 64;
constexpr int kPad = kN + 1;
constexpr int kCheckpointInterval = kWkvCheckpointInterval;
constexpr float kWScale = -0.6065306597126334f; // -exp(-0.5)

template <typename T> __device__ __forceinline__ float as_float(T value);
template <> __device__ __forceinline__ float as_float(half value) {
  return __half2float(value);
}
template <> __device__ __forceinline__ float as_float(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename T> __device__ __forceinline__ T from_float(float value);
template <> __device__ __forceinline__ half from_float(float value) {
  return __float2half_rn(value);
}
template <> __device__ __forceinline__ __nv_bfloat16 from_float(float value) {
  return __float2bfloat16_rn(value);
}

__device__ __forceinline__ float effective_w(float raw) {
  const float sigmoid = 1.0f / (1.0f + expf(-raw));
  return expf(kWScale * sigmoid);
}

__device__ __forceinline__ float next_state(float s, float w, float sa,
                                            float b, float k, float v) {
  return s * w + sa * b + k * v;
}

__device__ __forceinline__ long long checkpoint_slot(int t, int batch) {
  return t / kCheckpointInterval + batch;
}

template <typename IO> struct RowInputs {
  IO r, w, k, v, a, b;
};

template <typename IO>
__global__ __launch_bounds__(kN, 2) void exact_forward_kernel(
    int T, int H, const int *__restrict__ offsets,
    const std::uint8_t *__restrict__ doc_start,
    const float *__restrict__ doc_initial_state,
    const float *__restrict__ initial_state,
    const IO *__restrict__ r_ptr, const IO *__restrict__ w_ptr,
    const IO *__restrict__ k_ptr, const IO *__restrict__ v_ptr,
    const IO *__restrict__ a_ptr, const IO *__restrict__ b_ptr,
    IO *__restrict__ y_ptr, float *__restrict__ final_state,
    float *__restrict__ checkpoints) {
  const int batch = blockIdx.y;
  const int head = blockIdx.x;
  const int value = threadIdx.x;
  const long long bh = static_cast<long long>(batch) * H + head;
  const long long state_base = bh * kN * kN;
  const long long doc_base = static_cast<long long>(head) * kN * kN;
  float state[kN];
#pragma unroll
  for (int key = 0; key < kN; ++key) {
    state[key] = initial_state[state_base + key * kN + value];
  }

  __shared__ float r[kN], w[kN], k[kN], a[kN], b[kN];
  const int begin = offsets ? offsets[batch] : batch * T;
  const int end = offsets ? offsets[batch + 1] : begin + T;
  const auto load_row = [&](int t) {
    const long long i = (static_cast<long long>(t) * H + head) * kN + value;
    return RowInputs<IO>{r_ptr[i], w_ptr[i], k_ptr[i],
                         v_ptr[i], a_ptr[i], b_ptr[i]};
  };
  RowInputs<IO> next{};
  if (begin < end)
    next = load_row(begin);
  for (int t = begin; t < end; ++t) {
    const long long token = (static_cast<long long>(t) * H + head) * kN;
    const RowInputs<IO> row = next;
    if (t + 1 < end)
      next = load_row(t + 1);
    if (doc_start && doc_start[t]) {
#pragma unroll
      for (int key = 0; key < kN; ++key) {
        state[key] = doc_initial_state
                         ? doc_initial_state[doc_base + key * kN + value]
                         : 0.0f;
      }
    }
    if (checkpoints && (t - begin) % kCheckpointInterval == 0) {
      const long long slot =
          (checkpoint_slot(t, batch) * H + head) * kN * kN;
#pragma unroll
      for (int key = 0; key < kN; ++key)
        checkpoints[slot + key * kN + value] = state[key];
    }
    __syncthreads();
    r[value] = as_float(row.r);
    w[value] = effective_w(as_float(row.w));
    k[value] = as_float(row.k);
    a[value] = as_float(row.a);
    b[value] = as_float(row.b);
    __syncthreads();

    float sa = 0.0f;
#pragma unroll
    for (int key = 0; key < kN; ++key)
      sa += state[key] * a[key];
    const float vv = as_float(row.v);
    float yy = 0.0f;
#pragma unroll
    for (int key = 0; key < kN; ++key) {
      state[key] = next_state(state[key], w[key], sa, b[key], k[key], vv);
      yy += state[key] * r[key];
    }
    y_ptr[token + value] = from_float<IO>(yy);
  }
#pragma unroll
  for (int key = 0; key < kN; ++key) {
    final_state[state_base + key * kN + value] = state[key];
  }
}

template <typename IO>
__global__ __launch_bounds__(kN, 1) void exact_backward_kernel(
    int lane_base, int T, int H, const int *__restrict__ offsets,
    const std::uint8_t *__restrict__ doc_start,
    const float *__restrict__ doc_initial_state,
    const IO *__restrict__ r_ptr, const IO *__restrict__ w_ptr,
    const IO *__restrict__ k_ptr, const IO *__restrict__ v_ptr,
    const IO *__restrict__ a_ptr, const IO *__restrict__ b_ptr,
    const IO *__restrict__ dy_ptr, const float *__restrict__ ds_final,
    const float *__restrict__ checkpoints, float *__restrict__ scratch,
    float *__restrict__ ds_initial, float *__restrict__ ds_doc_accum,
    IO *__restrict__ dr_ptr, IO *__restrict__ dw_ptr, IO *__restrict__ dk_ptr,
    IO *__restrict__ dv_ptr, IO *__restrict__ da_ptr, IO *__restrict__ db_ptr) {
  const int local_batch = blockIdx.y;
  const int batch = lane_base + local_batch;
  const int head = blockIdx.x;
  const int value = threadIdx.x;
  const long long bh = static_cast<long long>(batch) * H + head;
  const long long local_bh = static_cast<long long>(local_batch) * H + head;
  const long long state_base = bh * kN * kN;
  const long long doc_base = static_cast<long long>(head) * kN * kN;
  float dstate[kN];
  float doc_accum[kN];
#pragma unroll
  for (int key = 0; key < kN; ++key) {
    dstate[key] = ds_final ? ds_final[state_base + key * kN + value] : 0.0f;
    doc_accum[key] = ds_doc_accum
                         ? ds_doc_accum[state_base + key * kN + value]
                         : 0.0f;
  }

  __shared__ float r[kN], w[kN], w_sig[kN], k[kN], v[kN], a[kN], b[kN], dy[kN];
  __shared__ float dsa[kN];
  __shared__ float sa_history[kCheckpointInterval * kN];
  __shared__ float dnew[kN * kPad];
  __shared__ float previous[kN * kPad];
  float *history = scratch + local_bh * kCheckpointInterval * kN * kN;

  const int begin = offsets ? offsets[batch] : batch * T;
  const int end = offsets ? offsets[batch + 1] : begin + T;
  const int last = end > begin
                       ? begin + (end - begin - 1) / kCheckpointInterval *
                                     kCheckpointInterval
                       : begin - kCheckpointInterval;
  for (int first = last; first >= begin; first -= kCheckpointInterval) {
    const int stop = min(first + kCheckpointInterval, end);
    {
      float state[kN];
      const long long slot =
          (checkpoint_slot(first, batch) * H + head) * kN * kN;
#pragma unroll
      for (int key = 0; key < kN; ++key)
        state[key] = checkpoints[slot + key * kN + value];
      for (int t = first; t < stop; ++t) {
        if (t > first && doc_start && doc_start[t]) {
#pragma unroll
          for (int key = 0; key < kN; ++key) {
            state[key] = doc_initial_state
                             ? doc_initial_state[doc_base + key * kN + value]
                             : 0.0f;
          }
        }
        float *before = history + (t - first) * kN * kN;
#pragma unroll
        for (int key = 0; key < kN; ++key)
          before[key * kN + value] = state[key];
        const long long token = (static_cast<long long>(t) * H + head) * kN;
        __syncthreads();
        w[value] = effective_w(as_float(w_ptr[token + value]));
        k[value] = as_float(k_ptr[token + value]);
        a[value] = as_float(a_ptr[token + value]);
        b[value] = as_float(b_ptr[token + value]);
        __syncthreads();
        float state_sa = 0.0f;
#pragma unroll
        for (int key = 0; key < kN; ++key)
          state_sa += state[key] * a[key];
        sa_history[(t - first) * kN + value] = state_sa;
        if (t + 1 == stop)
          break;
        const float vv = as_float(v_ptr[token + value]);
#pragma unroll
        for (int key = 0; key < kN; ++key)
          state[key] =
              next_state(state[key], w[key], state_sa, b[key], k[key], vv);
      }
    }

    for (int t = stop - 1; t >= first; --t) {
      const long long token = (static_cast<long long>(t) * H + head) * kN;
      const float *before = history + (t - first) * kN * kN;
      const float *sa = sa_history + (t - first) * kN;
      __syncthreads();
#pragma unroll
      for (int key = 0; key < kN; ++key)
        previous[key * kPad + value] = before[key * kN + value];
      r[value] = as_float(r_ptr[token + value]);
      const float raw_w = as_float(w_ptr[token + value]);
      w_sig[value] = 1.0f / (1.0f + expf(-raw_w));
      w[value] = expf(kWScale * w_sig[value]);
      k[value] = as_float(k_ptr[token + value]);
      v[value] = as_float(v_ptr[token + value]);
      a[value] = as_float(a_ptr[token + value]);
      b[value] = as_float(b_ptr[token + value]);
      dy[value] = as_float(dy_ptr[token + value]);
      __syncthreads();

      float local_dsa = 0.0f;
#pragma unroll
      for (int key = 0; key < kN; ++key) {
        const float d = dstate[key] + r[key] * dy[value];
        dnew[key * kPad + value] = d;
        local_dsa += d * b[key];
      }
      dsa[value] = local_dsa;
      __syncthreads();

      float dr = 0.0f;
      float dw_eff = 0.0f;
      float dk = 0.0f;
      float db = 0.0f;
      float da = 0.0f;
      float dv = 0.0f;
#pragma unroll
      for (int q = 0; q < kN; ++q) {
        const float previous_row = previous[value * kPad + q];
        const float updated_row =
            next_state(previous_row, w[value], sa[q], b[value], k[value], v[q]);
        const float row_grad = dnew[value * kPad + q];
        dr += updated_row * dy[q];
        dw_eff += row_grad * previous_row;
        dk += row_grad * v[q];
        db += row_grad * sa[q];
        da += previous_row * dsa[q];
        dv += dnew[q * kPad + value] * k[q];
      }
      const float sig = w_sig[value];
      dr_ptr[token + value] = from_float<IO>(dr);
      dw_ptr[token + value] =
          from_float<IO>(kWScale * dw_eff * w[value] * sig * (1.0f - sig));
      dk_ptr[token + value] = from_float<IO>(dk);
      dv_ptr[token + value] = from_float<IO>(dv);
      da_ptr[token + value] = from_float<IO>(da);
      db_ptr[token + value] = from_float<IO>(db);

#pragma unroll
      for (int key = 0; key < kN; ++key) {
        dstate[key] = dnew[key * kPad + value] * w[key] + a[key] * dsa[value];
      }
      if (doc_start && doc_start[t]) {
        if (ds_doc_accum) {
#pragma unroll
          for (int key = 0; key < kN; ++key)
            doc_accum[key] += dstate[key];
        }
#pragma unroll
        for (int key = 0; key < kN; ++key)
          dstate[key] = 0.0f;
      }
    }
  }
#pragma unroll
  for (int key = 0; key < kN; ++key) {
    ds_initial[state_base + key * kN + value] = dstate[key];
    if (ds_doc_accum)
      ds_doc_accum[state_base + key * kN + value] = doc_accum[key];
  }
}

template <typename IO>
void launch_forward(cudaStream_t stream, const WkvShape &s, const float *s0,
                    const void *r, const void *w, const void *k, const void *v,
                    const void *a, const void *b, void *y, float *sT,
                    WkvTapeView tape) {
  exact_forward_kernel<IO><<<dim3(s.heads, s.batch), kN, 0, stream>>>(
      s.time, s.heads, s.offsets, s.doc_start, s.doc_initial_state, s0,
      static_cast<const IO *>(r), static_cast<const IO *>(w),
      static_cast<const IO *>(k), static_cast<const IO *>(v),
      static_cast<const IO *>(a), static_cast<const IO *>(b),
      static_cast<IO *>(y), sT, tape.data);
}

struct HwCaps {
  int l2_bytes = 40 * 1024 * 1024;
  int sm_count = 108;
};

HwCaps query_hw_caps() {
  static thread_local int cached_dev = -1;
  static thread_local HwCaps cached{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess)
    dev = 0;
  if (dev != cached_dev) {
    int l2 = 0, sms = 0;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) !=
            cudaSuccess ||
        l2 <= 0)
      l2 = 40 * 1024 * 1024;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) !=
            cudaSuccess ||
        sms <= 0)
      sms = 108;
    cached_dev = dev;
    cached = {l2, sms};
  }
  return cached;
}

int next_optimal_subwave(int rem_lanes, int heads, int max_l2_lanes,
                         int sm_count) {
  if (rem_lanes <= max_l2_lanes)
    return rem_lanes;
  auto waves_of = [&](int b) {
    return (b * heads + sm_count - 1) / sm_count;
  };
  constexpr int kMaxB = 64;
  if (rem_lanes <= kMaxB) {
    int dp[kMaxB + 1];
    int choice[kMaxB + 1];
    dp[0] = 0;
    choice[0] = 0;
    for (int r = 1; r <= rem_lanes; ++r) {
      dp[r] = 1 << 28;
      choice[r] = std::min(r, max_l2_lanes);
      const int lim = std::min(r, max_l2_lanes);
      for (int s = lim; s >= 1; --s) {
        const int cost = waves_of(s) * 64 + 1 + dp[r - s];
        if (cost < dp[r]) {
          dp[r] = cost;
          choice[r] = s;
        }
      }
    }
    return choice[rem_lanes];
  }
  return max_l2_lanes;
}

template <typename IO>
void launch_backward(cudaStream_t stream, const WkvShape &s, const void *r,
                     const void *w, const void *k, const void *v, const void *a,
                     const void *b, const void *dy, const float *dsT,
                     WkvTapeView tape, float *ds0, void *dr, void *dw, void *dk,
                     void *dv, void *da, void *db, float *ds_doc_accum) {
  float *scratch = tape.data + wkv_checkpoint_elements(s);
  const HwCaps hw = query_hw_caps();
  const std::size_t per_lane =
      static_cast<std::size_t>(s.heads) * kCheckpointInterval * kN * kN * 4;
  const std::size_t budget =
      (static_cast<std::size_t>(hw.l2_bytes) * 7) / 8;
  const int max_l2_lanes = std::clamp(
      static_cast<int>(budget / (per_lane ? per_lane : 1)), 2, 16);
  for (int lane_base = 0; lane_base < s.batch;) {
    const int count = next_optimal_subwave(s.batch - lane_base, s.heads,
                                           max_l2_lanes, hw.sm_count);
    exact_backward_kernel<IO><<<dim3(s.heads, count), kN, 0, stream>>>(
        lane_base, s.time, s.heads, s.offsets, s.doc_start, s.doc_initial_state,
        static_cast<const IO *>(r), static_cast<const IO *>(w),
        static_cast<const IO *>(k), static_cast<const IO *>(v),
        static_cast<const IO *>(a), static_cast<const IO *>(b),
        static_cast<const IO *>(dy), dsT, tape.data, scratch, ds0, ds_doc_accum,
        static_cast<IO *>(dr), static_cast<IO *>(dw), static_cast<IO *>(dk),
        static_cast<IO *>(dv), static_cast<IO *>(da), static_cast<IO *>(db));
    lane_base += count;
  }
}

void validate(const WkvShape &shape, WkvTapeView tape) {
  const std::size_t required = wkv_tape_elements(shape);
  if (!tape.data || tape.elements < required) {
    throw std::invalid_argument("WKV7 tape is null or too small");
  }
}

} // namespace

void wkv_forward(cudaStream_t stream, IoType io_type, const WkvShape &shape,
                 const float *initial_state, const void *r, const void *w,
                 const void *k, const void *v, const void *a, const void *b,
                 void *y, float *final_state, WkvTapeView tape) {
  if (tape.data || tape.elements)
    validate(shape, tape);
  else
    (void)wkv_tape_elements(shape);
  if (!initial_state || !r || !w || !k || !v || !a || !b || !y ||
      !final_state) {
    throw std::invalid_argument("null WKV7 forward pointer");
  }
  if (io_type == IoType::F16) {
    launch_forward<half>(stream, shape, initial_state, r, w, k, v, a, b, y,
                         final_state, tape);
  } else {
    launch_forward<__nv_bfloat16>(stream, shape, initial_state, r, w, k, v, a,
                                  b, y, final_state, tape);
  }
}

void wkv_backward_input(cudaStream_t stream, IoType io_type,
                        const WkvShape &shape, const void *r, const void *w,
                        const void *k, const void *v, const void *a,
                        const void *b, const void *dy, const float *ds_final,
                        WkvTapeView tape, float *ds_initial, void *dr, void *dw,
                        void *dk, void *dv, void *da, void *db,
                        float *ds_doc_accum) {
  validate(shape, tape);
  if (!r || !w || !k || !v || !a || !b || !dy || !ds_initial || !dr || !dw ||
      !dk || !dv || !da || !db) {
    throw std::invalid_argument("null WKV7 backward pointer");
  }
  if (io_type == IoType::F16) {
    launch_backward<half>(stream, shape, r, w, k, v, a, b, dy, ds_final, tape,
                          ds_initial, dr, dw, dk, dv, da, db, ds_doc_accum);
  } else {
    launch_backward<__nv_bfloat16>(stream, shape, r, w, k, v, a, b, dy,
                                   ds_final, tape, ds_initial, dr, dw, dk, dv,
                                   da, db, ds_doc_accum);
  }
}

} // namespace rwkv7_state_tuning
"""

_WRAPPER_CUDA_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/DeviceGuard.h>
#include "wkv7_standalone_cuda.hpp"

using namespace rwkv7_state_tuning;

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> wkv7_cuda_fwd(
    torch::Tensor r,
    torch::Tensor w,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor s0,
    bool save_tape) {
  TORCH_CHECK(r.is_cuda() && r.is_contiguous(), "r must be contiguous CUDA tensor");
  TORCH_CHECK(r.scalar_type() == torch::kBFloat16 || r.scalar_type() == torch::kFloat16,
              "r/w/k/v/a/b must be bf16 or fp16");
  TORCH_CHECK(s0.is_cuda() && s0.is_contiguous() && s0.scalar_type() == torch::kFloat32,
              "s0 must be contiguous fp32 CUDA tensor");
  const int B = static_cast<int>(r.size(0));
  const int T = static_cast<int>(r.size(1));
  const int H = static_cast<int>(r.size(2));
  const int N = static_cast<int>(r.size(3));
  TORCH_CHECK(N == 64, "head_size must be 64");

  c10::DeviceGuard guard(r.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(r.device().index()).stream();

  WkvShape shape;
  shape.batch = B;
  shape.time = T;
  shape.heads = H;
  shape.head_size = N;

  auto y = torch::empty_like(r);
  auto sT = torch::empty_like(s0);
  torch::Tensor tape;
  WkvTapeView tv;
  if (save_tape) {
    const std::size_t elems = wkv_tape_elements(shape);
    tape = torch::empty({static_cast<int64_t>(elems)},
                        torch::TensorOptions().dtype(torch::kFloat32).device(r.device()));
    tv.data = tape.data_ptr<float>();
    tv.elements = elems;
  } else {
    tape = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32).device(r.device()));
  }

  IoType io = (r.scalar_type() == torch::kFloat16) ? IoType::F16 : IoType::BF16;
  wkv_forward(stream, io, shape,
              s0.data_ptr<float>(),
              r.data_ptr(), w.data_ptr(), k.data_ptr(), v.data_ptr(),
              a.data_ptr(), b.data_ptr(),
              y.data_ptr(), sT.data_ptr<float>(), tv);
  return {y, sT, tape};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor> wkv7_cuda_bwd(
    torch::Tensor r,
    torch::Tensor w,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor dy,
    torch::Tensor dsT,
    torch::Tensor tape) {
  TORCH_CHECK(r.is_cuda() && dy.is_contiguous() && tape.is_contiguous(), "contiguous CUDA tensors required");
  const int B = static_cast<int>(r.size(0));
  const int T = static_cast<int>(r.size(1));
  const int H = static_cast<int>(r.size(2));
  const int N = static_cast<int>(r.size(3));

  c10::DeviceGuard guard(r.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(r.device().index()).stream();

  WkvShape shape;
  shape.batch = B;
  shape.time = T;
  shape.heads = H;
  shape.head_size = N;

  auto dr = torch::empty_like(r);
  auto dw = torch::empty_like(w);
  auto dk = torch::empty_like(k);
  auto dv = torch::empty_like(v);
  auto da = torch::empty_like(a);
  auto db = torch::empty_like(b);
  auto ds0 = torch::empty({B, H, N, N}, torch::TensorOptions().dtype(torch::kFloat32).device(r.device()));

  WkvTapeView tv;
  tv.data = tape.data_ptr<float>();
  tv.elements = static_cast<std::size_t>(tape.numel());

  const float* dsT_ptr = (dsT.numel() > 0) ? dsT.data_ptr<float>() : nullptr;
  IoType io = (r.scalar_type() == torch::kFloat16) ? IoType::F16 : IoType::BF16;
  wkv_backward_input(stream, io, shape,
                     r.data_ptr(), w.data_ptr(), k.data_ptr(), v.data_ptr(),
                     a.data_ptr(), b.data_ptr(), dy.data_ptr(), dsT_ptr, tv,
                     ds0.data_ptr<float>(),
                     dr.data_ptr(), dw.data_ptr(), dk.data_ptr(), dv.data_ptr(),
                     da.data_ptr(), db.data_ptr(), nullptr);
  return {dr, dw, dk, dv, da, db, ds0};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &wkv7_cuda_fwd, "CUDA exact WKV7 forward");
  m.def("backward", &wkv7_cuda_bwd, "CUDA exact WKV7 backward");
}
"""


def _detect_cuda_arch() -> Tuple[int, int, str]:
    dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    major, minor = torch.cuda.get_device_capability(dev_idx)
    return major, minor, f"sm_{major}{minor}"


def _compile_direct_nvcc(
    ext_name: str,
    build_dir: Path,
    cpp_sources: list[Path],
    cu_source: Path,
    major: int,
    minor: int,
):
    """Zero-Ninja direct `nvcc + c++ -shared` builder (caches `.so` by source SHA-256)."""
    import hashlib
    import importlib.machinery
    import importlib.util
    import shutil
    import subprocess
    import sysconfig
    from torch.utils import cpp_extension

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = build_dir / f"{ext_name}{ext_suffix}"
    sig_path = build_dir / f"{ext_name}.sha256"

    h = hashlib.sha256()
    for p in [*cpp_sources, cu_source, build_dir / "wkv7_standalone_cuda.hpp"]:
        h.update(p.read_bytes())
    h.update(f"{torch.__version__}_{major}.{minor}".encode("utf-8"))
    digest = h.hexdigest()

    if not (so_path.is_file() and sig_path.is_file() and sig_path.read_text().strip() == digest):
        nvcc_bin = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        cxx_bin = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or "g++"
        abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 1))
        py_inc = sysconfig.get_path("include")
        inc_dirs = [str(build_dir), *cpp_extension.include_paths(device_type="cuda")]
        if py_inc:
            inc_dirs.append(py_inc)
        lib_dirs = cpp_extension.library_paths(device_type="cuda")

        inc_flags = [f"-I{d}" for d in inc_dirs]
        common_defs = [
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
            f"-DTORCH_EXTENSION_NAME={ext_name}",
            f"-DTORCH_API_INCLUDE_EXTENSION_H",
        ]

        # 1. Compile CUDA kernel with nvcc (try native sm_XX first, fallback to compute_89 PTX JIT if older nvcc)
        cu_obj = build_dir / "wkv7_statepassing_clampw.cuda.o"
        arch_candidates = [f"-arch=sm_{major}{minor}", "-arch=compute_90", "-arch=compute_89"]
        compiled_cu = False
        last_err = ""
        for arch_flag in arch_candidates:
            cmd_cu = [
                nvcc_bin,
                "-O3",
                "-std=c++17",
                arch_flag,
                "--compiler-options",
                "-fPIC",
                *common_defs,
                *inc_flags,
                "-c",
                str(cu_source),
                "-o",
                str(cu_obj),
            ]
            res = subprocess.run(cmd_cu, capture_output=True, text=True)
            if res.returncode == 0:
                compiled_cu = True
                break
            last_err = res.stderr
        if not compiled_cu:
            raise RuntimeError(f"nvcc compile failed: {last_err}")

        # 2. Compile C++ sources (PyTorch >= 2.10 requires C++20; fall back to C++17 on older toolchains)
        objs = [str(cu_obj)]
        for cs in cpp_sources:
            obj_p = build_dir / f"{cs.stem}.o"
            compiled_cpp = False
            last_cpp_err = ""
            for std_flag in ("-std=c++20", "-std=c++17"):
                cmd_cpp = [
                    cxx_bin,
                    "-O3",
                    std_flag,
                    "-fPIC",
                    *common_defs,
                    *inc_flags,
                    "-c",
                    str(cs),
                    "-o",
                    str(obj_p),
                ]
                res_cpp = subprocess.run(cmd_cpp, capture_output=True, text=True)
                if res_cpp.returncode == 0:
                    compiled_cpp = True
                    break
                last_cpp_err = res_cpp.stderr
            if not compiled_cpp:
                raise RuntimeError(f"C++ compile failed for {cs.name}: {last_cpp_err}")
            objs.append(str(obj_p))

        # 3. Link shared PyBind11 extension
        tmp_so = build_dir / f"{ext_name}.tmp{ext_suffix}"
        lib_flags = []
        for ld in lib_dirs:
            lib_flags.extend([f"-L{ld}", f"-Wl,-rpath,{ld}"])
        cmd_link = [
            cxx_bin,
            "-shared",
            "-O3",
            *objs,
            *lib_flags,
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-ltorch_python",
            "-lc10",
            "-lc10_cuda",
            "-lcudart",
            "-o",
            str(tmp_so),
        ]
        subprocess.run(cmd_link, check=True, capture_output=True, text=True)
        os.replace(tmp_so, so_path)
        sig_path.write_text(digest, encoding="utf-8")

    loader = importlib.machinery.ExtensionFileLoader(ext_name, str(so_path))
    spec = importlib.util.spec_from_loader(ext_name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def get_wkv7_cuda_ext():
    """Compiles and caches the exact NVIDIA CUDA `nvcc` WKV-7 extension (`sm_89` / `sm_120` safe)."""
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    _EXT_TRIED = True

    if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
        return None
    if os.environ.get("RWKV_DISABLE_WKV7_CUDA_EXT", "0") == "1":
        return None

    try:
        import shutil
        from torch.utils.cpp_extension import load

        major, minor, sm_tag = _detect_cuda_arch()
        if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

        build_dir = Path(
            os.environ.get("WKV7_CUDA_BUILD_DIR", str(ROOT / ".cache" / f"wkv7_cuda_talker_{sm_tag}"))
        )
        build_dir.mkdir(parents=True, exist_ok=True)

        files = {
            "wkv7_standalone_cuda.hpp": _STANDALONE_CUDA_HPP,
            "wkv7_tape_helper.cpp": _TAPE_HELPER_CPP,
            "wkv7_statepassing_clampw.cu": _CUDA_KERNEL_CU,
            "wkv7_cuda_torch.cpp": _WRAPPER_CUDA_CPP,
        }
        for fn, content in files.items():
            fp = build_dir / fn
            if not fp.is_file() or fp.read_text(encoding="utf-8") != content:
                fp.write_text(content, encoding="utf-8")

        ext_name = f"wkv7_cuda_talker_{sm_tag}_ext"
        if shutil.which("ninja") is not None:
            # Strictly no -ffast-math / --use_fast_math so expf() and FP32 state recurrence stay NaN-free!
            _EXT = load(
                name=ext_name,
                sources=[
                    str(build_dir / "wkv7_cuda_torch.cpp"),
                    str(build_dir / "wkv7_tape_helper.cpp"),
                    str(build_dir / "wkv7_statepassing_clampw.cu"),
                ],
                extra_include_paths=[str(build_dir)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3"],
                build_directory=str(build_dir),
                verbose=False,
            )
        else:
            _EXT = _compile_direct_nvcc(
                ext_name=ext_name,
                build_dir=build_dir,
                cpp_sources=[build_dir / "wkv7_cuda_torch.cpp", build_dir / "wkv7_tape_helper.cpp"],
                cu_source=build_dir / "wkv7_statepassing_clampw.cu",
                major=major,
                minor=minor,
            )
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[wkv7_cuda_talker] nvcc extension unavailable ({exc}); falling back to wkv7_ref.", flush=True)
        _EXT = None

    return _EXT


class _WKV7CudaFn(Function):
    @staticmethod
    def forward(ctx, r, w, k, v, a, b, s0):
        ext = get_wkv7_cuda_ext()
        ctx.in_dtypes = (r.dtype, w.dtype, k.dtype, v.dtype, a.dtype, b.dtype, s0.dtype)
        dt = r.dtype
        r_c = r.contiguous()
        w_c = w.to(dt).contiguous()
        k_c = k.to(dt).contiguous()
        v_c = v.to(dt).contiguous()
        a_c = a.to(dt).contiguous()
        b_c = b.to(dt).contiguous()
        s0_c = s0.contiguous().float()
        need_grad = any(ctx.needs_input_grad)
        y, sT, tape = ext.forward(r_c, w_c, k_c, v_c, a_c, b_c, s0_c, need_grad)
        if need_grad:
            ctx.save_for_backward(r_c, w_c, k_c, v_c, a_c, b_c, tape)
        return y, sT

    @staticmethod
    def backward(ctx, dy, dsT):
        ext = get_wkv7_cuda_ext()
        r_c, w_c, k_c, v_c, a_c, b_c, tape = ctx.saved_tensors
        dy_c = dy.contiguous().to(r_c.dtype)
        if dsT is None:
            dsT_c = torch.empty(0, dtype=torch.float32, device=r_c.device)
        else:
            dsT_c = dsT.contiguous().float()
        dr, dw, dk, dv, da, db, ds0 = ext.backward(r_c, w_c, k_c, v_c, a_c, b_c, dy_c, dsT_c, tape)
        d0, d1, d2, d3, d4, d5, d6 = ctx.in_dtypes
        return dr.to(d0), dw.to(d1), dk.to(d2), dv.to(d3), da.to(d4), db.to(d5), ds0.to(d6)


def wkv7_step_single(
    r: torch.Tensor,
    w_raw: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    s0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast single-frame (`T == 1`) exact FP32 WKV-7 recurrence for low-latency streaming decode."""
    B, _, H, N = r.shape
    dtype = r.dtype
    state = torch.zeros(B, H, N, N, dtype=torch.float32, device=r.device) if s0 is None else s0.float()
    rt = r[:, 0].float()
    wt = torch.exp(_WKV_SCALE * torch.sigmoid(w_raw[:, 0].float()))
    kt = k[:, 0].float()
    vt = v[:, 0].float()
    at = a[:, 0].float()
    bt = b[:, 0].float()
    sa = torch.matmul(at.unsqueeze(-2), state).squeeze(-2)
    next_state = (
        state * wt.unsqueeze(-1)
        + bt.unsqueeze(-1) * sa.unsqueeze(-2)
        + kt.unsqueeze(-1) * vt.unsqueeze(-2)
    )
    yt = torch.matmul(rt.unsqueeze(-2), next_state).squeeze(-2).unsqueeze(1).to(dtype)
    return yt, next_state


def wkv7_ref(
    r: torch.Tensor,
    w_raw: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    s0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference WKV-7 recurrence. Shapes: `[B, T, H, N]`, `s0`: `[B, H, K, V]`."""
    B, T, H, N = r.shape
    if T == 1:
        return wkv7_step_single(r, w_raw, k, v, a, b, s0)
    dtype = r.dtype
    state = torch.zeros(B, H, N, N, dtype=torch.float32, device=r.device) if s0 is None else s0.float().clone()
    w = torch.exp(_WKV_SCALE * torch.sigmoid(w_raw.float()))
    rf, kf, vf, af, bf = r.float(), k.float(), v.float(), a.float(), b.float()
    ys = []
    for t in range(T):
        rt = rf[:, t]
        wt = w[:, t]
        kt = kf[:, t]
        vt = vf[:, t]
        at = af[:, t]
        bt = bf[:, t]
        sa = torch.einsum("bhkv,bhk->bhv", state, at)
        state = (
            state * wt.unsqueeze(-1)
            + bt.unsqueeze(-1) * sa.unsqueeze(-2)
            + kt.unsqueeze(-1) * vt.unsqueeze(-2)
        )
        yt = torch.einsum("bhkv,bhk->bhv", state, rt)
        ys.append(yt)
    y = torch.stack(ys, dim=1).to(dtype)
    return y, state


def wkv7_run(
    r: torch.Tensor,
    w_raw: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    s0: Optional[torch.Tensor] = None,
    use_cuda_kernel: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dispatches to NVIDIA CUDA `nvcc` WKV-7 kernel when `T > 1`, `N == 64`, BF16/FP16 on CUDA; exact FP32 otherwise."""
    B, T, H, N = r.shape
    if T == 1:
        return wkv7_step_single(r, w_raw, k, v, a, b, s0)
    if s0 is None:
        s0 = torch.zeros(B, H, N, N, dtype=torch.float32, device=r.device)
    if (
        use_cuda_kernel
        and r.is_cuda
        and T > 1
        and N == 64
        and r.dtype in (torch.bfloat16, torch.float16)
        and get_wkv7_cuda_ext() is not None
    ):
        return _WKV7CudaFn.apply(r, w_raw, k, v, a, b, s0)
    return wkv7_ref(r, w_raw, k, v, a, b, s0)
