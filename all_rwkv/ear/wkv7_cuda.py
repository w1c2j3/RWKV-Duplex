"""JIT-compiled NVIDIA CUDA C++ forward + backward WKV-7 kernel (`HEAD_SIZE=64`) with PyTorch fallback.

Adapted cleanly from `research/rwkv7-12hz-talker:scripts/rwkv7_talker/wkv7_hip_op.py` and
`rwkv7_statepassing_clampw` for NVIDIA CUDA `nvcc` (no ROCm-only flags), supporting FP32, BF16,
and FP16 I/O with exact IEEE FP32 `[B, H, 64, 64]` (`[B, H, V, K]`) state recurrence:

    decay = exp(-exp(w_log))
    sa    = (S * a_vec.unsqueeze(-2)).sum(-1)
    S     = S * decay.unsqueeze(-2) + sa.unsqueeze(-1) * b_vec.unsqueeze(-2) + v.unsqueeze(-1) * k_mod.unsqueeze(-2)
    y     = (S * r.unsqueeze(-2)).sum(-1)
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
from typing import Optional, Tuple
from unittest.mock import patch

import torch
from torch.autograd import Function

HEAD_SIZE = 64
_EXT = None
_EXT_TRIED = False
_EXT_ERR: Optional[str] = None

_CPP_SRC = r"""
#include <torch/extension.h>
#include <tuple>

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> wkv7_cuda_fwd(
    torch::Tensor r,
    torch::Tensor w_log,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor s0,
    bool save_tape);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor> wkv7_cuda_bwd(
    torch::Tensor r,
    torch::Tensor w_log,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor dy,
    torch::Tensor dsT,
    torch::Tensor tape);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <tuple>

namespace {

constexpr int kN = 64;
constexpr int kHalf = 32;
constexpr int kHalfPad = kHalf + 1;  // 33: bank-conflict-free on 32-bank shared memory
constexpr int kCheckpointInterval = 4;

template <typename T>
__device__ __forceinline__ float as_float(T value);

template <>
__device__ __forceinline__ float as_float(float value) {
  return value;
}
template <>
__device__ __forceinline__ float as_float(__half value) {
  return __half2float(value);
}
template <>
__device__ __forceinline__ float as_float(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T from_float(float value);

template <>
__device__ __forceinline__ float from_float(float value) {
  return value;
}
template <>
__device__ __forceinline__ __half from_float(float value) {
  return __float2half_rn(value);
}
template <>
__device__ __forceinline__ __nv_bfloat16 from_float(float value) {
  return __float2bfloat16(value);
}

__device__ __forceinline__ float decay_from_wlog(float wlog) {
  if (wlog > 88.0f) return 0.0f;
  return expf(-expf(wlog));
}

__device__ __forceinline__ float next_state(float s, float w, float sa,
                                            float b, float k, float v) {
  return s * w + sa * b + k * v;
}

// 256-thread (64 x 4) exact FP32-state WKV-7 forward kernel for NVIDIA CUDA.
// External state s0 / sT layout: [B, H, V=64, K=64] (row = value, col = key).
template <typename IO>
__global__ void wkv7_forward_kernel_w4(
    int T,
    int H,
    int num_chk,
    const float* __restrict__ initial_state,
    const IO* __restrict__ r_ptr,
    const IO* __restrict__ w_ptr,
    const IO* __restrict__ k_ptr,
    const IO* __restrict__ v_ptr,
    const IO* __restrict__ a_ptr,
    const IO* __restrict__ b_ptr,
    IO* __restrict__ y_ptr,
    float* __restrict__ final_state,
    float* __restrict__ checkpoints) {
  constexpr int kWaves = 4;
  constexpr int kSlice = kN / kWaves;  // 16
  const int batch = blockIdx.y;
  const int head = blockIdx.x;
  const int value = threadIdx.x;  // 0..63 (V index)
  const int wy = threadIdx.y;     // 0..3
  const int k0 = wy * kSlice;     // K slice base

  const long long bh = static_cast<long long>(batch) * H + head;
  const long long state_base = bh * kN * kN;
  const int chk_lane_off = k0 * kN + value;  // coalesced [K, V] inside internal tape

  float state[kSlice];
  #pragma unroll
  for (int j = 0; j < kSlice; ++j) {
    state[j] = initial_state[state_base + value * kN + (k0 + j)];
  }

  __shared__ float r_h[kCheckpointInterval][kN], w_h[kCheckpointInterval][kN];
  __shared__ float k_h[kCheckpointInterval][kN], v_h[kCheckpointInterval][kN];
  __shared__ float a_h[kCheckpointInterval][kN], b_h[kCheckpointInterval][kN];
  __shared__ float red[2][kWaves][kN];

  const int begin = batch * T;
  const int end = begin + T;

  for (int first_local = 0; first_local < T; first_local += kCheckpointInterval) {
    const int first = begin + first_local;
    const int len = min(kCheckpointInterval, end - first);
    if (wy < len) {
      const long long tok = (static_cast<long long>(first + wy) * H + head) * kN;
      r_h[wy][value] = as_float(r_ptr[tok + value]);
      w_h[wy][value] = decay_from_wlog(as_float(w_ptr[tok + value]));
      k_h[wy][value] = as_float(k_ptr[tok + value]);
      v_h[wy][value] = as_float(v_ptr[tok + value]);
      a_h[wy][value] = as_float(a_ptr[tok + value]);
      b_h[wy][value] = as_float(b_ptr[tok + value]);
    }
    __syncthreads();

    for (int step = 0; step < len; ++step) {
      const int t = first + step;
      if (checkpoints && step == 0) {
        const long long slot =
            ((static_cast<long long>(batch) * num_chk + (first_local / kCheckpointInterval)) * H + head) * kN * kN;
        float* chk_ptr = checkpoints + slot + chk_lane_off;
        #pragma unroll
        for (int j = 0; j < kSlice; ++j) {
          chk_ptr[j * kN] = state[j];
        }
      }

      const float* r = r_h[step];
      const float* w = w_h[step];
      const float* k = k_h[step];
      const float* a = a_h[step];
      const float* b = b_h[step];
      const float vv = v_h[step][value];

      float sa0 = 0.0f, sa1 = 0.0f;
      #pragma unroll
      for (int j = 0; j < kSlice; j += 2) {
        sa0 += state[j] * a[k0 + j];
        sa1 += state[j + 1] * a[k0 + j + 1];
      }
      red[0][wy][value] = sa0 + sa1;
      __syncthreads();

      const float sa = red[0][0][value] + red[0][1][value] +
                       red[0][2][value] + red[0][3][value];
      float yy0 = 0.0f, yy1 = 0.0f;
      #pragma unroll
      for (int j = 0; j < kSlice; j += 2) {
        const int key0 = k0 + j;
        const int key1 = k0 + j + 1;
        state[j] = next_state(state[j], w[key0], sa, b[key0], k[key0], vv);
        state[j + 1] = next_state(state[j + 1], w[key1], sa, b[key1], k[key1], vv);
        yy0 += state[j] * r[key0];
        yy1 += state[j + 1] * r[key1];
      }
      red[1][wy][value] = yy0 + yy1;
      __syncthreads();

      if (wy == 0) {
        const long long token = (static_cast<long long>(t) * H + head) * kN;
        const float yy = red[1][0][value] + red[1][1][value] +
                         red[1][2][value] + red[1][3][value];
        y_ptr[token + value] = from_float<IO>(yy);
      }
    }
  }

  #pragma unroll
  for (int j = 0; j < kSlice; ++j) {
    final_state[state_base + value * kN + (k0 + j)] = state[j];
  }
}

// 256-thread (64 x 4) exact checkpoint-recomputed WKV-7 backward kernel (~31.5 KB shared mem).
template <typename IO>
__global__ void wkv7_backward_kernel_w4(
    int T,
    int H,
    int num_chk,
    const IO* __restrict__ r_ptr,
    const IO* __restrict__ w_ptr,
    const IO* __restrict__ k_ptr,
    const IO* __restrict__ v_ptr,
    const IO* __restrict__ a_ptr,
    const IO* __restrict__ b_ptr,
    const IO* __restrict__ dy_ptr,
    const float* __restrict__ ds_final,
    const float* __restrict__ checkpoints,
    float* __restrict__ ds_initial,
    IO* __restrict__ dr_ptr,
    IO* __restrict__ dw_ptr,
    IO* __restrict__ dk_ptr,
    IO* __restrict__ dv_ptr,
    IO* __restrict__ da_ptr,
    IO* __restrict__ db_ptr) {
  constexpr int kWaves = 4;
  constexpr int kSlice = kN / kWaves;  // 16
  const int batch = blockIdx.y;
  const int head = blockIdx.x;
  const int value = threadIdx.x;  // 0..63
  const int wy = threadIdx.y;     // 0..3
  const int k0 = wy * kSlice;

  const long long bh = static_cast<long long>(batch) * H + head;
  const long long state_base = bh * kN * kN;
  const int chk_lane_off = k0 * kN + value;

  float dstate[kSlice];
  #pragma unroll
  for (int j = 0; j < kSlice; ++j) {
    dstate[j] = ds_final ? ds_final[state_base + value * kN + (k0 + j)] : 0.0f;
  }

  float h1[kSlice], h2[kSlice];
  __shared__ float r_h[kCheckpointInterval][kN], w_h[kCheckpointInterval][kN];
  __shared__ float wd_h[kCheckpointInterval][kN], k_h[kCheckpointInterval][kN];
  __shared__ float v_h[kCheckpointInterval][kN], a_h[kCheckpointInterval][kN];
  __shared__ float b_h[kCheckpointInterval][kN], dy_h[kCheckpointInterval][kN];
  __shared__ float sa_hist[kCheckpointInterval][kN];
  __shared__ float dsa[kN];
  __shared__ float dnew_h[kN * kHalfPad];
  __shared__ float prev_h[kN * kHalfPad];
  __shared__ float red[5][kWaves][kN];

  const int begin = batch * T;
  const int last_local = (T > 0) ? ((T - 1) / kCheckpointInterval) * kCheckpointInterval : -kCheckpointInterval;

  for (int first_local = last_local; first_local >= 0; first_local -= kCheckpointInterval) {
    const int first = begin + first_local;
    const int len = min(kCheckpointInterval, T - first_local);
    const long long slot =
        ((static_cast<long long>(batch) * num_chk + (first_local / kCheckpointInterval)) * H + head) * kN * kN;
    const float* chk_ptr = checkpoints + slot + chk_lane_off;

    float pref[kSlice];
    if (first_local != last_local) {
      __syncthreads();
    }
    if (wy < len) {
      const long long tok = (static_cast<long long>(first + wy) * H + head) * kN;
      r_h[wy][value] = as_float(r_ptr[tok + value]);
      const float wlog = as_float(w_ptr[tok + value]);
      if (wlog > 88.0f) {
        w_h[wy][value] = 0.0f;
        wd_h[wy][value] = 0.0f;
      } else {
        const float u = expf(wlog);
        const float dec = expf(-u);
        w_h[wy][value] = dec;
        wd_h[wy][value] = -u * dec;
      }
      k_h[wy][value] = as_float(k_ptr[tok + value]);
      v_h[wy][value] = as_float(v_ptr[tok + value]);
      a_h[wy][value] = as_float(a_ptr[tok + value]);
      b_h[wy][value] = as_float(b_ptr[tok + value]);
      dy_h[wy][value] = as_float(dy_ptr[tok + value]);
    }
    #pragma unroll
    for (int j = 0; j < kSlice; ++j) {
      pref[j] = chk_ptr[j * kN];
    }
    __syncthreads();

    // Replay forward within the 4-step checkpoint chunk
    for (int step = 0; step < len; ++step) {
      if (step == 1 && step + 1 < len) {
        #pragma unroll
        for (int j = 0; j < kSlice; ++j) h1[j] = pref[j];
      } else if (step == 2 && step + 1 < len) {
        #pragma unroll
        for (int j = 0; j < kSlice; ++j) h2[j] = pref[j];
      }
      const float* at = a_h[step];
      float sa0 = 0.0f, sa1 = 0.0f;
      #pragma unroll
      for (int j = 0; j < kSlice; j += 2) {
        sa0 += pref[j] * at[k0 + j];
        sa1 += pref[j + 1] * at[k0 + j + 1];
      }
      const int rb = step & 1;
      red[rb][wy][value] = sa0 + sa1;
      __syncthreads();

      const float state_sa = red[rb][0][value] + red[rb][1][value] +
                             red[rb][2][value] + red[rb][3][value];
      if (wy == 0) {
        sa_hist[step][value] = state_sa;
      }
      if (step + 1 == len) {
        break;
      }
      const float* wt = w_h[step];
      const float* bt = b_h[step];
      const float* kt = k_h[step];
      const float vv = v_h[step][value];
      #pragma unroll
      for (int j = 0; j < kSlice; ++j) {
        pref[j] = next_state(pref[j], wt[k0 + j], state_sa, bt[k0 + j], kt[k0 + j], vv);
      }
    }

    // Reverse pass across the 4-step chunk
    for (int step = len - 1; step >= 0; --step) {
      const int t = first + step;
      const long long token = (static_cast<long long>(t) * H + head) * kN;
      const float* r = r_h[step];
      const float* w = w_h[step];
      const float* wd = wd_h[step];
      const float* k = k_h[step];
      const float* v = v_h[step];
      const float* a = a_h[step];
      const float* b = b_h[step];
      const float* dy = dy_h[step];
      const float* sa = sa_hist[step];

      if (step + 1 < len) {
        if (step == 2) {
          #pragma unroll
          for (int j = 0; j < kSlice; ++j) pref[j] = h2[j];
        } else if (step == 1) {
          #pragma unroll
          for (int j = 0; j < kSlice; ++j) pref[j] = h1[j];
        } else {
          #pragma unroll
          for (int j = 0; j < kSlice; ++j) pref[j] = chk_ptr[j * kN];
        }
      }
      __syncthreads();

      constexpr int half_slice = kSlice / 2;  // 8
      const int vh = (value / kSlice) * half_slice + (value % half_slice);
      const float dy_val = dy[value];
      float local_dsa0 = 0.0f, local_dsa1 = 0.0f;
      float local_dv0 = 0.0f, local_dv1 = 0.0f;

      #pragma unroll
      for (int j = 0; j < kSlice; j += 2) {
        const int key0 = k0 + j;
        const int key1 = k0 + j + 1;
        const float d0 = dstate[j] + r[key0] * dy_val;
        const float d1 = dstate[j + 1] + r[key1] * dy_val;
        dstate[j] = d0;
        dstate[j + 1] = d1;
        if (value % kSlice < half_slice) {
          prev_h[key0 * kHalfPad + vh] = pref[j];
          prev_h[key1 * kHalfPad + vh] = pref[j + 1];
          dnew_h[key0 * kHalfPad + vh] = d0;
          dnew_h[key1 * kHalfPad + vh] = d1;
        }
        local_dsa0 += d0 * b[key0];
        local_dsa1 += d1 * b[key1];
        local_dv0 += d0 * k[key0];
        local_dv1 += d1 * k[key1];
      }
      red[0][wy][value] = local_dsa0 + local_dsa1;
      red[1][wy][value] = local_dv0 + local_dv1;
      __syncthreads();

      if (wy == 0) {
        dsa[value] = red[0][0][value] + red[0][1][value] +
                     red[0][2][value] + red[0][3][value];
      } else if (wy == 1) {
        const float dv_tot = red[1][0][value] + red[1][1][value] +
                             red[1][2][value] + red[1][3][value];
        dv_ptr[token + value] = from_float<IO>(dv_tot);
      }
      __syncthreads();

      const float wv = w[value], bv = b[value], kv = k[value];
      float dr0 = 0.0f, dr1 = 0.0f, dw0 = 0.0f, dw1 = 0.0f;
      float dk0 = 0.0f, dk1 = 0.0f, db0 = 0.0f, db1 = 0.0f;
      float da0 = 0.0f, da1 = 0.0f;
      const float* prev_row = prev_h + value * kHalfPad;
      const float* dnew_row = dnew_h + value * kHalfPad;
      const int h0_base = wy * half_slice;

      #pragma unroll
      for (int j = 0; j < half_slice; j += 2) {
        const int l0 = h0_base + j;
        const int l1 = l0 + 1;
        const int q0 = k0 + j;
        const int q1 = q0 + 1;
        const float pr0 = prev_row[l0];
        const float pr1 = prev_row[l1];
        const float ur0 = next_state(pr0, wv, sa[q0], bv, kv, v[q0]);
        const float ur1 = next_state(pr1, wv, sa[q1], bv, kv, v[q1]);
        const float rg0 = dnew_row[l0];
        const float rg1 = dnew_row[l1];
        dr0 += ur0 * dy[q0];
        dr1 += ur1 * dy[q1];
        dw0 += rg0 * pr0;
        dw1 += rg1 * pr1;
        dk0 += rg0 * v[q0];
        dk1 += rg1 * v[q1];
        db0 += rg0 * sa[q0];
        db1 += rg1 * sa[q1];
        da0 += pr0 * dsa[q0];
        da1 += pr1 * dsa[q1];
      }
      __syncthreads();

      if (value % kSlice >= half_slice) {
        #pragma unroll
        for (int j = 0; j < kSlice; ++j) {
          prev_h[(k0 + j) * kHalfPad + vh] = pref[j];
          dnew_h[(k0 + j) * kHalfPad + vh] = dstate[j];
        }
      }
      __syncthreads();

      #pragma unroll
      for (int j = 0; j < half_slice; j += 2) {
        const int l0 = h0_base + j;
        const int l1 = l0 + 1;
        const int q0 = k0 + half_slice + j;
        const int q1 = q0 + 1;
        const float pr0 = prev_row[l0];
        const float pr1 = prev_row[l1];
        const float ur0 = next_state(pr0, wv, sa[q0], bv, kv, v[q0]);
        const float ur1 = next_state(pr1, wv, sa[q1], bv, kv, v[q1]);
        const float rg0 = dnew_row[l0];
        const float rg1 = dnew_row[l1];
        dr0 += ur0 * dy[q0];
        dr1 += ur1 * dy[q1];
        dw0 += rg0 * pr0;
        dw1 += rg1 * pr1;
        dk0 += rg0 * v[q0];
        dk1 += rg1 * v[q1];
        db0 += rg0 * sa[q0];
        db1 += rg1 * sa[q1];
        da0 += pr0 * dsa[q0];
        da1 += pr1 * dsa[q1];
      }
      red[0][wy][value] = dr0 + dr1;
      red[1][wy][value] = dw0 + dw1;
      red[2][wy][value] = dk0 + dk1;
      red[3][wy][value] = db0 + db1;
      red[4][wy][value] = da0 + da1;
      __syncthreads();

      if (wy == 0) {
        const float dr_tot = red[0][0][value] + red[0][1][value] +
                             red[0][2][value] + red[0][3][value];
        const float dw_eff = red[1][0][value] + red[1][1][value] +
                             red[1][2][value] + red[1][3][value];
        dr_ptr[token + value] = from_float<IO>(dr_tot);
        dw_ptr[token + value] = from_float<IO>(dw_eff * wd[value]);
      } else if (wy == 1) {
        const float dk_tot = red[2][0][value] + red[2][1][value] +
                             red[2][2][value] + red[2][3][value];
        dk_ptr[token + value] = from_float<IO>(dk_tot);
      } else if (wy == 2) {
        const float db_tot = red[3][0][value] + red[3][1][value] +
                             red[3][2][value] + red[3][3][value];
        db_ptr[token + value] = from_float<IO>(db_tot);
      } else {
        const float da_tot = red[4][0][value] + red[4][1][value] +
                             red[4][2][value] + red[4][3][value];
        da_ptr[token + value] = from_float<IO>(da_tot);
      }

      const float dsa_v = dsa[value];
      #pragma unroll
      for (int j = 0; j < kSlice; ++j) {
        const int key = k0 + j;
        dstate[j] = dstate[j] * w[key] + a[key] * dsa_v;
      }
    }
  }

  #pragma unroll
  for (int j = 0; j < kSlice; ++j) {
    ds_initial[state_base + value * kN + (k0 + j)] = dstate[j];
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> wkv7_cuda_fwd(
    torch::Tensor r,
    torch::Tensor w_log,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor s0,
    bool save_tape) {
  TORCH_CHECK(r.is_cuda() && r.is_contiguous(), "r must be contiguous CUDA tensor");
  TORCH_CHECK(w_log.is_cuda() && w_log.is_contiguous() && w_log.scalar_type() == r.scalar_type(), "w_log mismatch");
  TORCH_CHECK(k.is_cuda() && k.is_contiguous() && k.scalar_type() == r.scalar_type(), "k mismatch");
  TORCH_CHECK(v.is_cuda() && v.is_contiguous() && v.scalar_type() == r.scalar_type(), "v mismatch");
  TORCH_CHECK(a.is_cuda() && a.is_contiguous() && a.scalar_type() == r.scalar_type(), "a mismatch");
  TORCH_CHECK(b.is_cuda() && b.is_contiguous() && b.scalar_type() == r.scalar_type(), "b mismatch");
  TORCH_CHECK(s0.is_cuda() && s0.is_contiguous() && s0.scalar_type() == torch::kFloat32, "s0 must be contiguous FP32 CUDA tensor");

  const int B = static_cast<int>(r.size(0));
  const int T = static_cast<int>(r.size(1));
  const int H = static_cast<int>(r.size(2));
  const int N = static_cast<int>(r.size(3));
  TORCH_CHECK(N == kN, "WKV-7 head_size must be 64");

  c10::cuda::CUDAGuard guard(r.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(r.device().index()).stream();

  auto y = torch::empty_like(r);
  if (B == 0 || T == 0) {
    return {y, s0.clone(), torch::empty({0}, s0.options())};
  }
  auto sT = torch::empty_like(s0);
  const int num_chk = (T + kCheckpointInterval - 1) / kCheckpointInterval;
  torch::Tensor tape;
  float* tape_ptr = nullptr;
  if (save_tape) {
    const int64_t elems = static_cast<int64_t>(B) * num_chk * H * kN * kN;
    tape = torch::empty({elems}, s0.options());
    tape_ptr = tape.data_ptr<float>();
  } else {
    tape = torch::empty({0}, s0.options());
  }

  const dim3 grid(H, B);
  const dim3 block(kN, 4);
  if (r.scalar_type() == torch::kFloat32) {
    wkv7_forward_kernel_w4<float><<<grid, block, 0, stream>>>(
        T, H, num_chk, s0.data_ptr<float>(),
        r.data_ptr<float>(), w_log.data_ptr<float>(), k.data_ptr<float>(),
        v.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(),
        y.data_ptr<float>(), sT.data_ptr<float>(), tape_ptr);
  } else if (r.scalar_type() == torch::kBFloat16) {
    wkv7_forward_kernel_w4<__nv_bfloat16><<<grid, block, 0, stream>>>(
        T, H, num_chk, s0.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(r.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_log.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
        sT.data_ptr<float>(), tape_ptr);
  } else if (r.scalar_type() == torch::kFloat16) {
    wkv7_forward_kernel_w4<__half><<<grid, block, 0, stream>>>(
        T, H, num_chk, s0.data_ptr<float>(),
        reinterpret_cast<const __half*>(r.data_ptr()),
        reinterpret_cast<const __half*>(w_log.data_ptr()),
        reinterpret_cast<const __half*>(k.data_ptr()),
        reinterpret_cast<const __half*>(v.data_ptr()),
        reinterpret_cast<const __half*>(a.data_ptr()),
        reinterpret_cast<const __half*>(b.data_ptr()),
        reinterpret_cast<__half*>(y.data_ptr()),
        sT.data_ptr<float>(), tape_ptr);
  } else {
    TORCH_CHECK(false, "Unsupported dtype for wkv7_cuda_fwd");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, sT, tape};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor> wkv7_cuda_bwd(
    torch::Tensor r,
    torch::Tensor w_log,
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

  c10::cuda::CUDAGuard guard(r.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(r.device().index()).stream();

  auto dr = torch::empty_like(r);
  auto dw = torch::empty_like(w_log);
  auto dk = torch::empty_like(k);
  auto dv = torch::empty_like(v);
  auto da = torch::empty_like(a);
  auto db = torch::empty_like(b);
  auto ds0 = torch::empty({B, H, N, N}, torch::TensorOptions().dtype(torch::kFloat32).device(r.device()));

  if (B == 0 || T == 0) {
    if (dsT.numel() > 0) ds0.copy_(dsT);
    else ds0.zero_();
    return {dr, dw, dk, dv, da, db, ds0};
  }

  const int num_chk = (T + kCheckpointInterval - 1) / kCheckpointInterval;
  const float* dsT_ptr = (dsT.numel() > 0) ? dsT.data_ptr<float>() : nullptr;
  const float* tape_ptr = tape.data_ptr<float>();

  const dim3 grid(H, B);
  const dim3 block(kN, 4);
  if (r.scalar_type() == torch::kFloat32) {
    wkv7_backward_kernel_w4<float><<<grid, block, 0, stream>>>(
        T, H, num_chk,
        r.data_ptr<float>(), w_log.data_ptr<float>(), k.data_ptr<float>(),
        v.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(),
        dy.data_ptr<float>(), dsT_ptr, tape_ptr, ds0.data_ptr<float>(),
        dr.data_ptr<float>(), dw.data_ptr<float>(), dk.data_ptr<float>(),
        dv.data_ptr<float>(), da.data_ptr<float>(), db.data_ptr<float>());
  } else if (r.scalar_type() == torch::kBFloat16) {
    wkv7_backward_kernel_w4<__nv_bfloat16><<<grid, block, 0, stream>>>(
        T, H, num_chk,
        reinterpret_cast<const __nv_bfloat16*>(r.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_log.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
        dsT_ptr, tape_ptr, ds0.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dr.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dw.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dk.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(da.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(db.data_ptr()));
  } else if (r.scalar_type() == torch::kFloat16) {
    wkv7_backward_kernel_w4<__half><<<grid, block, 0, stream>>>(
        T, H, num_chk,
        reinterpret_cast<const __half*>(r.data_ptr()),
        reinterpret_cast<const __half*>(w_log.data_ptr()),
        reinterpret_cast<const __half*>(k.data_ptr()),
        reinterpret_cast<const __half*>(v.data_ptr()),
        reinterpret_cast<const __half*>(a.data_ptr()),
        reinterpret_cast<const __half*>(b.data_ptr()),
        reinterpret_cast<const __half*>(dy.data_ptr()),
        dsT_ptr, tape_ptr, ds0.data_ptr<float>(),
        reinterpret_cast<__half*>(dr.data_ptr()),
        reinterpret_cast<__half*>(dw.data_ptr()),
        reinterpret_cast<__half*>(dk.data_ptr()),
        reinterpret_cast<__half*>(dv.data_ptr()),
        reinterpret_cast<__half*>(da.data_ptr()),
        reinterpret_cast<__half*>(db.data_ptr()));
  } else {
    TORCH_CHECK(false, "Unsupported dtype for wkv7_cuda_bwd");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dr, dw, dk, dv, da, db, ds0};
}
"""


def get_wkv7_cuda_ext():
    """JIT-compile and cache the NVIDIA CUDA WKV-7 extension via `load_inline`, or return None on CPU/no-nvcc."""
    global _EXT, _EXT_TRIED, _EXT_ERR
    if _EXT is not None:
        return _EXT
    if _EXT_TRIED:
        return None
    _EXT_TRIED = True

    if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
        _EXT_ERR = "CUDA GPU not available"
        return None

    # Ensure venv bin dir (containing ninja) is on PATH even when sys.executable is a symlink
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for cand_bin in (str(Path(sys.prefix) / "bin"), str(Path(sys.executable).parent)):
        if os.path.isdir(cand_bin) and cand_bin not in path_parts:
            os.environ["PATH"] = cand_bin + os.pathsep + os.environ.get("PATH", "")
            path_parts.insert(0, cand_bin)

    import torch.utils.cpp_extension as ce

    nvcc_bin = shutil.which("nvcc") or (os.path.join(ce.CUDA_HOME, "bin", "nvcc") if ce.CUDA_HOME else None)
    if not nvcc_bin or not os.path.exists(nvcc_bin):
        _EXT_ERR = "nvcc not found"
        return None

    try:
        major, minor = torch.cuda.get_device_capability()
        arch_tag = f"sm_{major}{minor}"
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        if not prev_arch:
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

        repo_root = Path(__file__).resolve().parents[2]
        build_dir = Path(
            os.environ.get(
                "WKV7_CUDA_BUILD_DIR",
                str(repo_root / ".cache" / f"wkv7_cuda_ear_{arch_tag}"),
            )
        )
        build_dir.mkdir(parents=True, exist_ok=True)

        # Bypass strict major-version equality check (e.g. nvcc 12.8 compiling for sm_120 under torch+cu132)
        with patch.object(ce, "_check_cuda_version", lambda *args, **kwargs: None):
            _EXT = ce.load_inline(
                name=f"wkv7_cuda_ear_{arch_tag}",
                cpp_sources=[_CPP_SRC],
                cuda_sources=[_CUDA_SRC],
                functions=["wkv7_cuda_fwd", "wkv7_cuda_bwd"],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "--use_fast_math" if False else "-Xptxas=-O3"],
                build_directory=str(build_dir),
                with_cuda=True,
                verbose=False,
            )
        if not prev_arch:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        return _EXT
    except Exception as exc:
        _EXT_ERR = str(exc)
        return None


def has_wkv7_cuda() -> bool:
    return get_wkv7_cuda_ext() is not None


def get_wkv7_cuda_error() -> Optional[str]:
    return _EXT_ERR


class _WKV7CudaAutogradFn(Function):
    @staticmethod
    def forward(ctx, r, w_log, k, v, a, b, s0):
        ext = get_wkv7_cuda_ext()
        r_c = r.contiguous()
        w_c = w_log.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        a_c = a.contiguous()
        b_c = b.contiguous()
        s0_c = s0.contiguous().to(torch.float32)
        need_grad = any(ctx.needs_input_grad)
        y, sT, tape = ext.wkv7_cuda_fwd(r_c, w_c, k_c, v_c, a_c, b_c, s0_c, need_grad)
        if need_grad:
            ctx.save_for_backward(r_c, w_c, k_c, v_c, a_c, b_c, tape)
        return y, sT

    @staticmethod
    def backward(ctx, dy, dsT):
        ext = get_wkv7_cuda_ext()
        r_c, w_c, k_c, v_c, a_c, b_c, tape = ctx.saved_tensors
        dy_c = (torch.zeros_like(r_c) if dy is None else dy.to(r_c.dtype)).contiguous()
        if dsT is None:
            dsT_c = torch.empty(0, dtype=torch.float32, device=r_c.device)
        else:
            dsT_c = dsT.contiguous().to(torch.float32)
        dr, dw, dk, dv, da, db, ds0 = ext.wkv7_cuda_bwd(r_c, w_c, k_c, v_c, a_c, b_c, dy_c, dsT_c, tape)
        return dr, dw, dk, dv, da, db, ds0


def wkv7_torch_ref(
    r: torch.Tensor,
    w_log: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    s0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-state PyTorch reference WKV-7 recurrence.

    Shapes:
      r, w_log, k, v, a, b: `[B, T, H, N]`
      s0 / return state `S`: `[B, H, N, N]` (`[B, H, V, K]`) in `torch.float32`.
    """
    B, T, H, N = r.shape
    orig_dtype = r.dtype
    S = (
        torch.zeros((B, H, N, N), dtype=torch.float32, device=r.device)
        if s0 is None
        else s0.to(torch.float32).clone()
    )
    if T == 0:
        return torch.empty_like(r), S

    rf = r.to(torch.float32)
    decay = torch.exp(-torch.exp(w_log.to(torch.float32)))
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    af = a.to(torch.float32)
    bf = b.to(torch.float32)

    ys = []
    for t in range(T):
        rt = rf[:, t]        # [B, H, N]
        dt = decay[:, t]     # [B, H, N]
        kt = kf[:, t]        # [B, H, N]
        vt = vf[:, t]        # [B, H, N]
        at = af[:, t]        # [B, H, N]
        bt = bf[:, t]        # [B, H, N]

        sa = (S * at.unsqueeze(-2)).sum(dim=-1)  # [B, H, V]
        S = (
            S * dt.unsqueeze(-2)
            + sa.unsqueeze(-1) * bt.unsqueeze(-2)
            + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        )
        yt = (S * rt.unsqueeze(-2)).sum(dim=-1)  # [B, H, V]
        ys.append(yt.to(orig_dtype))

    y = torch.stack(ys, dim=1)
    return y, S


def wkv7_cuda(
    r: torch.Tensor,
    w_log: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    s0: Optional[torch.Tensor] = None,
    use_cuda: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run WKV-7 recurrence via JIT CUDA kernel when on CUDA (`N=64`), with automatic PyTorch fallback."""
    B, T, H, N = r.shape
    if s0 is None:
        s0 = torch.zeros((B, H, N, N), dtype=torch.float32, device=r.device)
    if (
        use_cuda
        and r.is_cuda
        and N == HEAD_SIZE
        and r.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and get_wkv7_cuda_ext() is not None
    ):
        return _WKV7CudaAutogradFn.apply(r, w_log, k, v, a, b, s0)
    return wkv7_torch_ref(r, w_log, k, v, a, b, s0)


wkv7_run = wkv7_cuda

