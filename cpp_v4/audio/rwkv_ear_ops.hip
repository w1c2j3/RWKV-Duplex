#include "audio/rwkv_ear_ops.hpp"

#include "rwkv/bf16_training/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace v4 {
static_assert(sizeof(bf16) == sizeof(uint16_t), "Expected 16-bit BF16 storage");

namespace {

using rwkv_bf16_training::DeviceBuffer;
using rwkv_bf16_training::gpu_check;
using rwkv_bf16_training::rwkv7_v3a_linear_bf16_orig_launch;

constexpr float kEarLnEps = 1.0e-5f;
constexpr float kEarGnEps = 64.0e-5f;

inline float f16_to_f32_host(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x03ffu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03ffu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

template <typename T>
void upload_vec_ear(DeviceBuffer<T>& dst, const std::vector<T>& src, const char* lbl) {
  dst.resize(src.size(), lbl);
  if (!src.empty()) {
    gpu_check(cudaMemcpy(dst.p, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice), lbl);
  }
}

inline int blocks_256(size_t n) {
  return static_cast<int>((n + 255ULL) / 256ULL);
}

// ---------------------------------------------------------------------------
// Portable CUDA / HIP Kernels for RWKV-7 Causal Ear
// ---------------------------------------------------------------------------

// Builds causal 3-frame concatenated input `u_cat[b, t] = concat(lfr[t-2], lfr[t-1], lfr[t])`
// in BF16 `[B * T, 1680]`, with `0.0f` for `t-1 < 0` or `t-2 < 0` and `0.0f` for `t >= lens[b]`.
__global__ void ear_build_ucat_bf16_kernel(
    const float* __restrict__ lfr_f32,     // [B, T, 560]
    const int32_t* __restrict__ d_lens,    // [B]
    bf16* __restrict__ ucat_bf16,          // [B * T, 1680]
    int B,
    int T) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(B) * static_cast<size_t>(T) * kEarStemInDim;
  if (idx >= total) return;

  const int c = static_cast<int>(idx % kEarStemInDim);
  const size_t row = idx / kEarStemInDim;
  const int b = static_cast<int>(row / static_cast<size_t>(T));
  const int t = static_cast<int>(row % static_cast<size_t>(T));

  if (t >= d_lens[b]) {
    ucat_bf16[idx] = to_bf16(0.0f);
    return;
  }

  const int slot = c / kEarLfrDim;  // 0 -> t-2, 1 -> t-1, 2 -> t
  const int feat = c % kEarLfrDim;
  const int src_t = t - 2 + slot;
  if (src_t < 0) {
    ucat_bf16[idx] = to_bf16(0.0f);
  } else {
    const size_t src_idx =
        (static_cast<size_t>(b) * static_cast<size_t>(T) + static_cast<size_t>(src_t)) * kEarLfrDim +
        static_cast<size_t>(feat);
    ucat_bf16[idx] = to_bf16(lfr_f32[src_idx]);
  }
}

__global__ void ear_bias_silu_bf16_kernel(
    const bf16* __restrict__ src,
    const float* __restrict__ bias,
    const int32_t* __restrict__ d_lens,
    bf16* __restrict__ dst,
    int B,
    int T,
    int C) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(B) * static_cast<size_t>(T) * static_cast<size_t>(C);
  if (idx >= total) return;
  const int c = static_cast<int>(idx % static_cast<size_t>(C));
  const size_t row = idx / static_cast<size_t>(C);
  const int b = static_cast<int>(row / static_cast<size_t>(T));
  const int t = static_cast<int>(row % static_cast<size_t>(T));
  if (t >= d_lens[b]) {
    dst[idx] = to_bf16(0.0f);
    return;
  }
  const float u = to_float(src[idx]) + bias[c];
  const float s = u / (1.0f + expf(-u));
  dst[idx] = to_bf16(s);
}

// Adds `fc2_bias` to `src [B*T, C]` (BF16) and applies `LayerNorm(ln0_w, ln0_b, eps=1e-5)` -> FP32 `dst_x`.
__global__ void ear_stem_bias_ln0_to_f32_kernel(
    const bf16* __restrict__ src,
    const float* __restrict__ fc2_bias,
    const float* __restrict__ ln0_w,
    const float* __restrict__ ln0_b,
    const int32_t* __restrict__ d_lens,
    float* __restrict__ dst_x,
    int T,
    int C) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int b = row / T;
  const int t = row % T;
  float* yr = dst_x + static_cast<size_t>(row) * static_cast<size_t>(C);

  if (t >= d_lens[b]) {
    for (int c = tid; c < C; c += blockDim.x) yr[c] = 0.0f;
    return;
  }

  const bf16* xr = src + static_cast<size_t>(row) * static_cast<size_t>(C);
  __shared__ float s_buf[256];

  float sum = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) {
    sum += to_float(xr[c]) + fc2_bias[c];
  }
  s_buf[tid] = sum;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float mean = s_buf[0] / static_cast<float>(C);

  float var = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) {
    const float d = (to_float(xr[c]) + fc2_bias[c]) - mean;
    var += d * d;
  }
  s_buf[tid] = var;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float inv_std = rsqrtf(s_buf[0] / static_cast<float>(C) + kEarLnEps);
  for (int c = tid; c < C; c += blockDim.x) {
    const float v = (to_float(xr[c]) + fc2_bias[c] - mean) * inv_std * ln0_w[c] + ln0_b[c];
    yr[c] = v;
  }
}

// FP32 LayerNorm: `dst_ln = LayerNorm(src_x, w, b, eps=1e-5)`.
__global__ void ear_ln_f32_kernel(
    const float* __restrict__ src_x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const int32_t* __restrict__ d_lens,
    float* __restrict__ dst_ln,
    int T,
    int C) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int b = row / T;
  const int t = row % T;
  float* yr = dst_ln + static_cast<size_t>(row) * static_cast<size_t>(C);

  if (t >= d_lens[b]) {
    for (int c = tid; c < C; c += blockDim.x) yr[c] = 0.0f;
    return;
  }

  const float* xr = src_x + static_cast<size_t>(row) * static_cast<size_t>(C);
  __shared__ float s_buf[256];

  float sum = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) sum += xr[c];
  s_buf[tid] = sum;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float mean = s_buf[0] / static_cast<float>(C);

  float var = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) {
    const float d = xr[c] - mean;
    var += d * d;
  }
  s_buf[tid] = var;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float inv_std = rsqrtf(s_buf[0] / static_cast<float>(C) + kEarLnEps);
  for (int c = tid; c < C; c += blockDim.x) {
    yr[c] = (xr[c] - mean) * inv_std * w[c] + bias[c];
  }
}

// Fused residual add `x_f32 += to_float(res_bf16)` + FP32 LayerNorm `dst_ln = LN(x_f32, w, bias)`.
__global__ void ear_res_add_and_ln_f32_kernel(
    float* __restrict__ x_f32,
    const bf16* __restrict__ res_bf16,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const int32_t* __restrict__ d_lens,
    float* __restrict__ dst_ln,
    int T,
    int C) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int b = row / T;
  const int t = row % T;
  float* xr = x_f32 + static_cast<size_t>(row) * static_cast<size_t>(C);
  float* yr = dst_ln + static_cast<size_t>(row) * static_cast<size_t>(C);

  if (t >= d_lens[b]) {
    for (int c = tid; c < C; c += blockDim.x) {
      xr[c] = 0.0f;
      yr[c] = 0.0f;
    }
    return;
  }

  const bf16* rr = res_bf16 + static_cast<size_t>(row) * static_cast<size_t>(C);
  __shared__ float s_buf[256];

  float sum = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) {
    const float v = xr[c] + to_float(rr[c]);
    xr[c] = v;
    sum += v;
  }
  s_buf[tid] = sum;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float mean = s_buf[0] / static_cast<float>(C);

  float var = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) {
    const float d = xr[c] - mean;
    var += d * d;
  }
  s_buf[tid] = var;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float inv_std = rsqrtf(s_buf[0] / static_cast<float>(C) + kEarLnEps);
  for (int c = tid; c < C; c += blockDim.x) {
    yr[c] = (xr[c] - mean) * inv_std * w[c] + bias[c];
  }
}

// Final LayerNorm from FP32 `x_f32` directly into BF16 `dst_bf16` for output heads.
__global__ void ear_ln_f32_to_bf16_kernel(
    const float* __restrict__ src_x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const int32_t* __restrict__ d_lens,
    bf16* __restrict__ dst_bf16,
    int T,
    int C) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int b = row / T;
  const int t = row % T;
  bf16* yr = dst_bf16 + static_cast<size_t>(row) * static_cast<size_t>(C);

  if (t >= d_lens[b]) {
    for (int c = tid; c < C; c += blockDim.x) yr[c] = to_bf16(0.0f);
    return;
  }

  const float* xr = src_x + static_cast<size_t>(row) * static_cast<size_t>(C);
  __shared__ float s_buf[256];

  float sum = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) sum += xr[c];
  s_buf[tid] = sum;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float mean = s_buf[0] / static_cast<float>(C);

  float var = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) {
    const float d = xr[c] - mean;
    var += d * d;
  }
  s_buf[tid] = var;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float inv_std = rsqrtf(s_buf[0] / static_cast<float>(C) + kEarLnEps);
  for (int c = tid; c < C; c += blockDim.x) {
    yr[c] = to_bf16((xr[c] - mean) * inv_std * w[c] + bias[c]);
  }
}

// Causal 6-way RWKV-7 TimeMix token shift (`x_prev = 0` at `t == 0`).
__global__ void ear_tmix6_f32_to_bf16_kernel(
    const float* __restrict__ ln1_f32,
    const float* __restrict__ x_r,
    const float* __restrict__ x_w,
    const float* __restrict__ x_k,
    const float* __restrict__ x_v,
    const float* __restrict__ x_a,
    const float* __restrict__ x_g,
    const int32_t* __restrict__ d_lens,
    bf16* __restrict__ out_xr,
    bf16* __restrict__ out_xw,
    bf16* __restrict__ out_xk,
    bf16* __restrict__ out_xv,
    bf16* __restrict__ out_xa,
    bf16* __restrict__ out_xg,
    int B,
    int T,
    int C) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(B) * static_cast<size_t>(T) * static_cast<size_t>(C);
  if (idx >= total) return;

  const int c = static_cast<int>(idx % static_cast<size_t>(C));
  const size_t row = idx / static_cast<size_t>(C);
  const int b = static_cast<int>(row / static_cast<size_t>(T));
  const int t = static_cast<int>(row % static_cast<size_t>(T));

  if (t >= d_lens[b]) {
    const bf16 z = to_bf16(0.0f);
    out_xr[idx] = z;
    out_xw[idx] = z;
    out_xk[idx] = z;
    out_xv[idx] = z;
    out_xa[idx] = z;
    out_xg[idx] = z;
    return;
  }

  const float cur = ln1_f32[idx];
  const float prev = (t > 0) ? ln1_f32[idx - static_cast<size_t>(C)] : 0.0f;
  const float xx = prev - cur;

  out_xr[idx] = to_bf16(cur + xx * x_r[c]);
  out_xw[idx] = to_bf16(cur + xx * x_w[c]);
  out_xk[idx] = to_bf16(cur + xx * x_k[c]);
  out_xv[idx] = to_bf16(cur + xx * x_v[c]);
  out_xa[idx] = to_bf16(cur + xx * x_a[c]);
  out_xg[idx] = to_bf16(cur + xx * x_g[c]);
}

// Causal RWKV-7 ChannelMix token shift (`x_prev = 0` at `t == 0`).
__global__ void ear_cmix_f32_to_bf16_kernel(
    const float* __restrict__ ln2_f32,
    const float* __restrict__ x_k,
    const int32_t* __restrict__ d_lens,
    bf16* __restrict__ out_xk,
    int B,
    int T,
    int C) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(B) * static_cast<size_t>(T) * static_cast<size_t>(C);
  if (idx >= total) return;

  const int c = static_cast<int>(idx % static_cast<size_t>(C));
  const size_t row = idx / static_cast<size_t>(C);
  const int b = static_cast<int>(row / static_cast<size_t>(T));
  const int t = static_cast<int>(row % static_cast<size_t>(T));

  if (t >= d_lens[b]) {
    out_xk[idx] = to_bf16(0.0f);
    return;
  }

  const float cur = ln2_f32[idx];
  const float prev = (t > 0) ? ln2_f32[idx - static_cast<size_t>(C)] : 0.0f;
  out_xk[idx] = to_bf16(cur + (prev - cur) * x_k[c]);
}

__global__ void ear_tanh_bf16_inplace_kernel(bf16* data, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  data[i] = to_bf16(tanhf(to_float(data[i])));
}

__global__ void ear_sigmoid_bf16_inplace_kernel(bf16* data, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = to_float(data[i]);
  data[i] = to_bf16(1.0f / (1.0f + expf(-v)));
}

__global__ void ear_relu_sq_bf16_inplace_kernel(bf16* data, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = to_float(data[i]);
  const float r = (v > 0.0f) ? v : 0.0f;
  data[i] = to_bf16(r * r);
}

__global__ void ear_res_add_bf16_to_f32_kernel(
    float* __restrict__ x_f32,
    const bf16* __restrict__ res_bf16,
    const int32_t* __restrict__ d_lens,
    int B,
    int T,
    int C) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(B) * static_cast<size_t>(T) * static_cast<size_t>(C);
  if (idx >= total) return;
  const size_t row = idx / static_cast<size_t>(C);
  const int b = static_cast<int>(row / static_cast<size_t>(T));
  const int t = static_cast<int>(row % static_cast<size_t>(T));
  if (t >= d_lens[b]) {
    x_f32[idx] = 0.0f;
    return;
  }
  x_f32[idx] += to_float(res_bf16[idx]);
}

// Register-resident FP32 WKV-7 recurrence + GroupNorm(H, C, eps=64e-5) + r_k bonus + gate `g`.
// Grid: dim3(H, B), Block: 64 threads (thread `i` in 0..63 owns `S[b, h, i, 0..63]` in 64 FP32 registers).
// Uses pure 64-thread shared-memory tree reductions (zero 32-lane warp assumptions -> portable CUDA & MI250 HIP!).
__global__ __launch_bounds__(64) void ear_wkv7_gn_bonus_gate_kernel(
    int layer_id,
    int T,
    int C,
    const int32_t* __restrict__ d_lens,
    const bf16* __restrict__ d_r,
    const bf16* __restrict__ d_k,
    const bf16* __restrict__ d_v_base,
    const bf16* __restrict__ d_w12,
    const bf16* __restrict__ d_a12,
    const bf16* __restrict__ d_v12,       // nullptr for layer_id == 0
    const bf16* __restrict__ d_g,
    const float* __restrict__ w0,
    const float* __restrict__ a0,
    const float* __restrict__ v0,         // nullptr for layer_id == 0
    const float* __restrict__ k_k,
    const float* __restrict__ k_a,
    const float* __restrict__ r_k,
    const float* __restrict__ ln_x_w,
    const float* __restrict__ ln_x_b,
    float* __restrict__ d_v_first_f32,    // [B * T, C] written at layer 0, read at layer >= 1
    bf16* __restrict__ d_att_post) {      // [B * T, C] output before att.output projection
  const int h = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(threadIdx.x);
  const int c = h * 64 + i;
  const int L_b = d_lens[b];

  float S_reg[64];
#pragma unroll
  for (int j = 0; j < 64; ++j) {
    S_reg[j] = 0.0f;
  }

  const float w0_c = w0[c];
  const float a0_c = a0[c];
  const float v0_c = (layer_id > 0 && v0 != nullptr) ? v0[c] : 0.0f;
  const float kk_c = k_k[c];
  const float ka_c = k_a[c];
  const float rk_c = r_k[c];
  const float gnw_c = ln_x_w[c];
  const float gnb_c = ln_x_b[c];

  __shared__ float s_r[64];
  __shared__ float s_kmod[64];
  __shared__ float s_a[64];
  __shared__ float s_b[64];
  __shared__ float s_decay[64];
  __shared__ float s_red1[64];
  __shared__ float s_red2[64];

  const size_t b_row_base = static_cast<size_t>(b) * static_cast<size_t>(T);

  for (int t = 0; t < L_b; ++t) {
    const size_t idx = (b_row_base + static_cast<size_t>(t)) * static_cast<size_t>(C) +
                       static_cast<size_t>(c);

    const float r_i = to_float(d_r[idx]);
    const float k_i = to_float(d_k[idx]);
    const float vb_i = to_float(d_v_base[idx]);
    float v_i = vb_i;
    if (layer_id == 0) {
      d_v_first_f32[idx] = vb_i;
    } else {
      const float vf_i = d_v_first_f32[idx];
      const float vg_i = 1.0f / (1.0f + expf(-(v0_c + to_float(d_v12[idx]))));
      v_i = vb_i + (vf_i - vb_i) * vg_i;
    }

    const float w_raw_i = w0_c + to_float(d_w12[idx]);
    const float softplus_neg_w =
        (w_raw_i >= 0.0f) ? log1pf(expf(-w_raw_i)) : (-w_raw_i + log1pf(expf(w_raw_i)));
    const float w_log_i = -softplus_neg_w - 0.5f;
    const float decay_i = expf(-expf(w_log_i));

    const float a_i = 1.0f / (1.0f + expf(-(a0_c + to_float(d_a12[idx]))));
    const float g_i = to_float(d_g[idx]);

    // Head-wise L2 normalization: kk = normalize_l2_64(k * k_k, eps=1e-12f)
    const float u_i = k_i * kk_c;
    s_red1[i] = u_i * u_i;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
      if (i < st) s_red1[i] += s_red1[i + st];
      __syncthreads();
    }
    const float inv_u_norm = 1.0f / fmaxf(sqrtf(s_red1[0]), 1.0e-12f);
    const float kk_norm_i = u_i * inv_u_norm;
    const float k_mod_i = k_i * (1.0f + (a_i - 1.0f) * ka_c);

    s_r[i] = r_i;
    s_kmod[i] = k_mod_i;
    s_a[i] = -kk_norm_i;
    s_b[i] = kk_norm_i * a_i;
    s_decay[i] = decay_i;
    __syncthreads();

    float sa = 0.0f;
#pragma unroll
    for (int j = 0; j < 64; ++j) {
      sa += S_reg[j] * s_a[j];
    }

    float y_i = 0.0f;
#pragma unroll
    for (int j = 0; j < 64; ++j) {
      const float s_next = S_reg[j] * s_decay[j] + sa * s_b[j] + v_i * s_kmod[j];
      S_reg[j] = s_next;
      y_i += s_next * s_r[j];
    }

    // GroupNorm(H, C, eps=64e-5f) mean & r_k dot product across 64 channels of head h
    s_red1[i] = y_i;
    s_red2[i] = r_i * k_mod_i * rk_c;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
      if (i < st) {
        s_red1[i] += s_red1[i + st];
        s_red2[i] += s_red2[i + st];
      }
      __syncthreads();
    }
    const float y_mean = s_red1[0] * (1.0f / 64.0f);
    const float rk_dot = s_red2[0];

    const float yd = y_i - y_mean;
    s_red1[i] = yd * yd;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
      if (i < st) s_red1[i] += s_red1[i + st];
      __syncthreads();
    }
    const float y_inv_std = rsqrtf(s_red1[0] * (1.0f / 64.0f) + kEarGnEps);
    const float gn_i = yd * y_inv_std * gnw_c + gnb_c;
    const float rk_bonus_i = rk_dot * v_i;
    d_att_post[idx] = to_bf16((gn_i + rk_bonus_i) * g_i);
  }

  for (int t = L_b; t < T; ++t) {
    const size_t idx = (b_row_base + static_cast<size_t>(t)) * static_cast<size_t>(C) +
                       static_cast<size_t>(c);
    d_att_post[idx] = to_bf16(0.0f);
  }
}

// Adds head bias in FP32, storing exact FP32 into `dst_f32` (for pooling) and BF16 into `dst_bf16` (optional).
__global__ void ear_head_add_bias_kernel(
    const bf16* __restrict__ gemm_bf16,
    const float* __restrict__ bias_f32,
    const int32_t* __restrict__ d_lens,
    float* __restrict__ dst_f32,
    bf16* __restrict__ dst_bf16,  // optional (may alias gemm_bf16 safely ONLY if separate; we pass distinct or nullptr)
    int B,
    int T,
    int D) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(B) * static_cast<size_t>(T) * static_cast<size_t>(D);
  if (idx >= total) return;

  const int d = static_cast<int>(idx % static_cast<size_t>(D));
  const size_t row = idx / static_cast<size_t>(D);
  const int b = static_cast<int>(row / static_cast<size_t>(T));
  const int t = static_cast<int>(row % static_cast<size_t>(T));

  if (t >= d_lens[b]) {
    dst_f32[idx] = 0.0f;
    if (dst_bf16) dst_bf16[idx] = to_bf16(0.0f);
    return;
  }

  const float val = to_float(gemm_bf16[idx]) + bias_f32[d];
  dst_f32[idx] = val;
  if (dst_bf16) dst_bf16[idx] = to_bf16(val);
}

// Mean-pools `acoustic_f32[p_lo..p_hi)` -> `d_acoustic_out[512]` and
// `prefix_f32[p_lo..p_hi)` -> `d_prefix_out[1024]` directly on GPU without CPU roundtrip.
__global__ void ear_pool_window_to_bf16_kernel(
    const float* __restrict__ d_acoustic_f32,  // [L, 512]
    const float* __restrict__ d_prefix_f32,    // [L, 1024]
    int p_lo,
    int p_hi,
    bf16* __restrict__ d_acoustic_out,         // [512]
    bf16* __restrict__ d_prefix_out) {         // [1024]
  const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= kEarPrefixDim) return;

  const int cnt = (p_hi > p_lo) ? (p_hi - p_lo) : 1;
  const float inv_cnt = 1.0f / static_cast<float>(cnt);

  if (c < kEarAcousticDim) {
    float acc_a = 0.0f;
    for (int pos = p_lo; pos < p_hi; ++pos) {
      acc_a += d_acoustic_f32[static_cast<size_t>(pos) * kEarAcousticDim + c];
    }
    d_acoustic_out[c] = to_bf16(acc_a * inv_cnt);
  }

  float acc_p = 0.0f;
  for (int pos = p_lo; pos < p_hi; ++pos) {
    acc_p += d_prefix_f32[static_cast<size_t>(pos) * kEarPrefixDim + c];
  }
  d_prefix_out[c] = to_bf16(acc_p * inv_cnt);
}

}  // namespace

// ---------------------------------------------------------------------------
// SafeTensorsReader Implementation
// ---------------------------------------------------------------------------

SafeTensorsReader::SafeTensorsReader(const std::string& p) : path(p) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    throw std::runtime_error("SenseVoiceHipEncoder: cannot open " + path);
  }
  const auto end_pos = f.tellg();
  if (end_pos < 8) {
    throw std::runtime_error("SenseVoiceHipEncoder: safetensors file too small: " + path);
  }
  file_size = static_cast<uint64_t>(end_pos);
  f.seekg(0, std::ios::beg);
  if (!f) {
    throw std::runtime_error("SenseVoiceHipEncoder: seekg failed on " + path);
  }
  uint64_t hdr_len = 0;
  f.read(reinterpret_cast<char*>(&hdr_len), 8);
  if (!f || f.gcount() != 8 || hdr_len == 0 || hdr_len > (64ULL << 20) ||
      hdr_len > file_size - 8ULL) {
    throw std::runtime_error("SenseVoiceHipEncoder: invalid safetensors header: " + path);
  }
  std::string hdr(static_cast<size_t>(hdr_len), '\0');
  f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
  if (!f || static_cast<uint64_t>(f.gcount()) != hdr_len) {
    throw std::runtime_error("SenseVoiceHipEncoder: truncated safetensors header: " + path);
  }
  base_offset = 8ULL + hdr_len;
  parse_header(hdr);
}

void SafeTensorsReader::parse_header(const std::string& s) {
  size_t i = 0;
  auto skip_ws = [&]() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  };
  auto read_str = [&]() -> std::string {
    skip_ws();
    if (i >= s.size() || s[i] != '"') throw std::runtime_error("safetensors JSON: expected string");
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\' && i + 1 < s.size()) {
        ++i;
        out.push_back(s[i++]);
      } else {
        out.push_back(s[i++]);
      }
    }
    if (i >= s.size()) throw std::runtime_error("safetensors JSON: unterminated string");
    ++i;
    return out;
  };
  auto read_u64 = [&]() -> uint64_t {
    skip_ws();
    const size_t start = i;
    uint64_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
      const uint64_t d = static_cast<uint64_t>(s[i++] - '0');
      if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) {
        throw std::runtime_error("safetensors JSON: integer overflow in " + path);
      }
      v = v * 10ULL + d;
    }
    if (i == start) {
      throw std::runtime_error("safetensors JSON: expected integer in " + path);
    }
    return v;
  };
  std::function<void()> skip_val = [&]() {
    skip_ws();
    if (i >= s.size()) return;
    if (s[i] == '"') {
      (void)read_str();
    } else if (s[i] == '{') {
      ++i;
      skip_ws();
      while (i < s.size() && s[i] != '}') {
        (void)read_str();
        skip_ws();
        if (i < s.size() && s[i] == ':') ++i;
        skip_val();
        skip_ws();
        if (i < s.size() && s[i] == ',') ++i;
        skip_ws();
      }
      if (i < s.size()) ++i;
    } else if (s[i] == '[') {
      ++i;
      skip_ws();
      while (i < s.size() && s[i] != ']') {
        const size_t before = i;
        skip_val();
        skip_ws();
        if (i < s.size() && s[i] == ',') ++i;
        skip_ws();
        if (i == before) throw std::runtime_error("safetensors JSON: malformed array");
      }
      if (i < s.size()) ++i;
    } else {
      const size_t before = i;
      while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
      if (i == before) throw std::runtime_error("safetensors JSON: unexpected token");
    }
  };

  skip_ws();
  if (i >= s.size() || s[i] != '{') throw std::runtime_error("safetensors JSON: expected '{'");
  ++i;
  skip_ws();
  while (i < s.size() && s[i] != '}') {
    std::string key = read_str();
    skip_ws();
    if (i < s.size() && s[i] == ':') ++i;
    skip_ws();
    if (key == "__metadata__") {
      skip_val();
    } else {
      if (i >= s.size() || s[i] != '{') throw std::runtime_error("safetensors JSON: expected tensor obj");
      ++i;
      StTensorMeta m;
      skip_ws();
      while (i < s.size() && s[i] != '}') {
        std::string fk = read_str();
        skip_ws();
        if (i < s.size() && s[i] == ':') ++i;
        skip_ws();
        if (fk == "dtype") {
          m.dtype = read_str();
        } else if (fk == "shape") {
          if (i >= s.size() || s[i] != '[') {
            throw std::runtime_error("safetensors JSON: expected '[' for shape");
          }
          ++i;
          skip_ws();
          while (i < s.size() && s[i] != ']') {
            const uint64_t dim_u = read_u64();
            if (dim_u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
              throw std::runtime_error("safetensors JSON: shape dimension overflow");
            }
            m.shape.push_back(static_cast<int64_t>(dim_u));
            skip_ws();
            if (i < s.size() && s[i] == ',') ++i;
            skip_ws();
          }
          if (i >= s.size() || s[i] != ']') {
            throw std::runtime_error("safetensors JSON: unterminated shape array");
          }
          ++i;
        } else if (fk == "data_offsets") {
          if (i >= s.size() || s[i] != '[') {
            throw std::runtime_error("safetensors JSON: expected '[' for data_offsets");
          }
          ++i;
          m.begin = read_u64();
          skip_ws();
          if (i >= s.size() || s[i] != ',') {
            throw std::runtime_error("safetensors JSON: expected ',' in data_offsets");
          }
          ++i;
          m.end = read_u64();
          skip_ws();
          if (i >= s.size() || s[i] != ']') {
            throw std::runtime_error("safetensors JSON: expected ']' in data_offsets");
          }
          ++i;
        } else {
          skip_val();
        }
        skip_ws();
        if (i < s.size() && s[i] == ',') ++i;
        skip_ws();
      }
      if (i < s.size()) ++i;
      entries[std::move(key)] = std::move(m);
    }
    skip_ws();
    if (i < s.size() && s[i] == ',') ++i;
    skip_ws();
  }
}

bool SafeTensorsReader::has(const std::string& name) const {
  return entries.find(name) != entries.end();
}

const std::vector<int64_t>& SafeTensorsReader::shape_of(const std::string& name) const {
  auto it = entries.find(name);
  if (it == entries.end()) {
    throw std::runtime_error("SenseVoice safetensors missing tensor: " + name);
  }
  return it->second.shape;
}

size_t SafeTensorsReader::validate_and_calc_numel(const std::string& name,
                                                  const StTensorMeta& m,
                                                  size_t elem_bytes) const {
  if (m.end < m.begin) {
    throw std::runtime_error("SenseVoice safetensors invalid data_offsets (end < begin) for " + name);
  }
  if (base_offset > file_size || m.end > file_size - base_offset) {
    throw std::runtime_error("SenseVoice safetensors data_offsets exceed file_size for " + name);
  }
  const uint64_t nbytes64 = m.end - m.begin;
  if (elem_bytes == 0 || (nbytes64 % static_cast<uint64_t>(elem_bytes)) != 0ULL) {
    throw std::runtime_error("SenseVoice safetensors unaligned byte length for " + name);
  }
  if (nbytes64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
      nbytes64 > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    throw std::runtime_error("SenseVoice safetensors tensor too large for " + name);
  }
  uint64_t numel = 1;
  for (int64_t dim : m.shape) {
    if (dim < 0) {
      throw std::runtime_error("SenseVoice safetensors negative shape dim for " + name);
    }
    const uint64_t udim = static_cast<uint64_t>(dim);
    if (udim == 0ULL) {
      numel = 0ULL;
      break;
    }
    if (numel > std::numeric_limits<uint64_t>::max() / udim) {
      throw std::runtime_error("SenseVoice safetensors shape product overflow for " + name);
    }
    numel *= udim;
  }
  if (numel != nbytes64 / static_cast<uint64_t>(elem_bytes)) {
    throw std::runtime_error("SenseVoice safetensors shape/byte count mismatch for " + name);
  }
  return static_cast<size_t>(numel);
}

std::vector<float> SafeTensorsReader::load_f32(const std::string& name) const {
  auto it = entries.find(name);
  if (it == entries.end()) {
    throw std::runtime_error("SenseVoice safetensors missing tensor: " + name);
  }
  const auto& m = it->second;
  size_t elem_bytes = 0;
  if (m.dtype == "F32") {
    elem_bytes = 4;
  } else if (m.dtype == "F16" || m.dtype == "BF16") {
    elem_bytes = 2;
  } else {
    throw std::runtime_error("Unsupported safetensors dtype " + m.dtype + " for " + name);
  }
  const size_t numel = validate_and_calc_numel(name, m, elem_bytes);
  const size_t nbytes = numel * elem_bytes;

  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("SenseVoice safetensors cannot open " + path + " for " + name);
  }
  f.seekg(static_cast<std::streamoff>(base_offset + m.begin), std::ios::beg);
  if (!f) {
    throw std::runtime_error("SenseVoice safetensors seekg failed for " + name);
  }
  if (m.dtype == "F32") {
    std::vector<float> out(numel);
    if (nbytes > 0) {
      f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
      if (!f || static_cast<size_t>(f.gcount()) != nbytes) {
        throw std::runtime_error("SenseVoice safetensors short read for " + name);
      }
    }
    return out;
  }
  if (m.dtype == "F16") {
    std::vector<uint16_t> raw(numel);
    if (nbytes > 0) {
      f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
      if (!f || static_cast<size_t>(f.gcount()) != nbytes) {
        throw std::runtime_error("SenseVoice safetensors short read for " + name);
      }
    }
    std::vector<float> out(raw.size());
    for (size_t k = 0; k < raw.size(); ++k) out[k] = f16_to_f32_host(raw[k]);
    return out;
  }
  std::vector<uint16_t> raw(numel);
  if (nbytes > 0) {
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
    if (!f || static_cast<size_t>(f.gcount()) != nbytes) {
      throw std::runtime_error("SenseVoice safetensors short read for " + name);
    }
  }
  std::vector<float> out(raw.size());
  for (size_t k = 0; k < raw.size(); ++k) {
    bf16 b{};
    std::memcpy(&b, &raw[k], sizeof(b));
    out[k] = to_float(b);
  }
  return out;
}

std::vector<bf16> SafeTensorsReader::load_bf16(const std::string& name) const {
  auto it = entries.find(name);
  if (it == entries.end()) {
    throw std::runtime_error("SenseVoice safetensors missing tensor: " + name);
  }
  const auto& m = it->second;
  if (m.dtype == "BF16") {
    const size_t numel = validate_and_calc_numel(name, m, 2);
    const size_t nbytes = numel * 2;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
      throw std::runtime_error("SenseVoice safetensors cannot open " + path + " for " + name);
    }
    f.seekg(static_cast<std::streamoff>(base_offset + m.begin), std::ios::beg);
    if (!f) {
      throw std::runtime_error("SenseVoice safetensors seekg failed for " + name);
    }
    std::vector<bf16> out(numel);
    if (nbytes > 0) {
      f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
      if (!f || static_cast<size_t>(f.gcount()) != nbytes) {
        throw std::runtime_error("SenseVoice safetensors short read for " + name);
      }
    }
    return out;
  }
  auto f = load_f32(name);
  std::vector<bf16> out(f.size());
  for (size_t k = 0; k < f.size(); ++k) out[k] = to_bf16(f[k]);
  return out;
}

// ---------------------------------------------------------------------------
// RwkvCausalEarGpu Implementation
// ---------------------------------------------------------------------------

namespace {

struct RwkvEarBlockGpu {
  int rank_w = 64;
  int rank_a = 64;
  int rank_g = 128;
  int rank_v = 32;
  int d_ffn = 3072;
  bool has_v_res = false;

  DeviceBuffer<float> ln1_w, ln1_b, ln2_w, ln2_b;
  DeviceBuffer<float> x_r, x_w, x_k, x_v, x_a, x_g;
  DeviceBuffer<float> w0, a0, v0;
  // Transposed on load from `[in, out]` -> `[out, in]` for `rwkv7_v3a_linear_bf16_orig_launch`!
  DeviceBuffer<bf16> w1_t, w2_t;
  DeviceBuffer<bf16> a1_t, a2_t;
  DeviceBuffer<bf16> g1_t, g2_t;
  DeviceBuffer<bf16> v1_t, v2_t;

  DeviceBuffer<float> k_k, k_a, r_k;
  DeviceBuffer<bf16> receptance_w, key_w, value_w, output_w;
  DeviceBuffer<float> ln_x_w, ln_x_b;

  DeviceBuffer<float> ffn_x_k;
  DeviceBuffer<bf16> ffn_key_w, ffn_val_w;
};

void load_f32_vec_checked(const SafeTensorsReader& st,
                          const std::string& key,
                          size_t expected_numel,
                          DeviceBuffer<float>& dst,
                          const char* lbl) {
  auto v = st.load_f32(key);
  if (v.size() != expected_numel) {
    throw std::runtime_error("RwkvCausalEarGpu: tensor " + key + " numel mismatch (got " +
                             std::to_string(v.size()) + ", expected " +
                             std::to_string(expected_numel) + ")");
  }
  upload_vec_ear(dst, v, lbl);
}

void load_linear_bf16_checked(const SafeTensorsReader& st,
                              const std::string& key,
                              int out_dim,
                              int in_dim,
                              DeviceBuffer<bf16>& dst,
                              const char* lbl) {
  const auto& shp = st.shape_of(key);
  if (shp.size() != 2 || shp[0] != out_dim || shp[1] != in_dim) {
    throw std::runtime_error("RwkvCausalEarGpu: linear tensor " + key + " shape mismatch");
  }
  auto v = st.load_bf16(key);
  upload_vec_ear(dst, v, lbl);
}

// Loads PyTorch low-rank pair `m1 [C, R]` and `m2 [R, C]` (`x @ m1`, `h @ m2`) and transposes
// both to `[out, in]` (`m1_t [R, C]`, `m2_t [C, R]`) for `rwkv7_v3a_linear_bf16_orig_launch`.
int load_lowrank_pair_transposed(const SafeTensorsReader& st,
                                 const std::string& key1,
                                 const std::string& key2,
                                 int C,
                                 DeviceBuffer<bf16>& dst1_t,
                                 DeviceBuffer<bf16>& dst2_t,
                                 const char* lbl1,
                                 const char* lbl2) {
  const auto& s1 = st.shape_of(key1);
  const auto& s2 = st.shape_of(key2);
  if (s1.size() != 2 || s2.size() != 2 || s1[0] != C || s2[1] != C || s1[1] != s2[0] ||
      s1[1] <= 0 || (s1[1] % 8) != 0) {
    throw std::runtime_error("RwkvCausalEarGpu: invalid low-rank shapes for " + key1 + " / " + key2);
  }
  const int R = static_cast<int>(s1[1]);
  const auto m1 = st.load_bf16(key1);  // [C, R]
  const auto m2 = st.load_bf16(key2);  // [R, C]

  std::vector<bf16> m1_t(static_cast<size_t>(R) * static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    for (int r = 0; r < R; ++r) {
      m1_t[static_cast<size_t>(r) * C + c] = m1[static_cast<size_t>(c) * R + r];
    }
  }
  std::vector<bf16> m2_t(static_cast<size_t>(C) * static_cast<size_t>(R));
  for (int r = 0; r < R; ++r) {
    for (int c = 0; c < C; ++c) {
      m2_t[static_cast<size_t>(c) * R + r] = m2[static_cast<size_t>(r) * C + c];
    }
  }
  upload_vec_ear(dst1_t, m1_t, lbl1);
  upload_vec_ear(dst2_t, m2_t, lbl2);
  return R;
}

}  // namespace

struct RwkvCausalEarGpu::Impl {
  int max_batch = 64;
  int n_layers = 12;
  int d_model = 768;
  int head_size = 64;
  int n_heads = 12;
  int max_lowrank = 128;
  int max_ffn = 3072;

  // Stem (`1680 -> C -> C` + `blocks.0.ln0`)
  DeviceBuffer<bf16> stem_fc1_w, stem_fc2_w;
  DeviceBuffer<float> stem_fc1_b, stem_fc2_b;
  DeviceBuffer<float> ln0_w, ln0_b;

  // 12-layer RWKV-7 backbone
  std::vector<RwkvEarBlockGpu> blocks;

  // Output LN + Dual Heads
  DeviceBuffer<float> ln_out_w, ln_out_b;
  DeviceBuffer<bf16> head_acoustic_w, head_prefix_w;
  DeviceBuffer<float> head_acoustic_b, head_prefix_b;

  // Dynamic GPU workspace buffers (sized on demand)
  size_t cap_B = 0;
  size_t cap_rows = 0;
  DeviceBuffer<float> d_lfr_f32;
  DeviceBuffer<int32_t> d_lens;
  DeviceBuffer<bf16> d_ucat_bf16;
  DeviceBuffer<float> d_x_f32;
  DeviceBuffer<float> d_ln_f32;
  DeviceBuffer<float> d_v_first_f32;

  DeviceBuffer<bf16> d_xr, d_xw, d_xk, d_xv, d_xa, d_xg;
  DeviceBuffer<bf16> d_r, d_k, d_v_base, d_w12, d_a12, d_v12, d_g;
  DeviceBuffer<bf16> d_low_bf16;
  DeviceBuffer<bf16> d_att_post;
  DeviceBuffer<bf16> d_tmp_c_bf16;
  DeviceBuffer<bf16> d_ffn_bf16;

  DeviceBuffer<bf16> d_ac_gemm_bf16, d_pr_gemm_bf16;
  DeviceBuffer<bf16> d_ac_out_bf16;
  DeviceBuffer<float> d_ac_out_f32, d_pr_out_f32;

  // Tiny persistent buffers for `encode_single_window`
  DeviceBuffer<bf16> d_single_ac_512, d_single_pr_1024;

  Impl(const SafeTensorsReader& st, int max_b) : max_batch(std::max(1, max_b)) {
    const auto arch = st.load_f32("ear.arch_version");
    if (arch.size() < 4) {
      throw std::runtime_error("RwkvCausalEarGpu: ear.arch_version must have 4 floats");
    }
    const int ver = static_cast<int>(std::lround(arch[0]));
    n_layers = static_cast<int>(std::lround(arch[1]));
    d_model = static_cast<int>(std::lround(arch[2]));
    head_size = static_cast<int>(std::lround(arch[3]));

    if (ver != 1) {
      throw std::runtime_error("RwkvCausalEarGpu: unsupported ear.arch_version " + std::to_string(ver));
    }
    if (n_layers < 1 || n_layers > 128) {
      throw std::runtime_error("RwkvCausalEarGpu: invalid n_layers " + std::to_string(n_layers));
    }
    if (head_size != 64 || d_model < 64 || (d_model % 64) != 0) {
      throw std::runtime_error("RwkvCausalEarGpu: expected head_size==64 and d_model divisible by 64");
    }
    n_heads = d_model / head_size;

    const int C = d_model;
    load_linear_bf16_checked(st, "stem.fc1.weight", C, kEarStemInDim, stem_fc1_w, "ear stem.fc1.w");
    load_f32_vec_checked(st, "stem.fc1.bias", static_cast<size_t>(C), stem_fc1_b, "ear stem.fc1.b");
    load_linear_bf16_checked(st, "stem.fc2.weight", C, C, stem_fc2_w, "ear stem.fc2.w");
    load_f32_vec_checked(st, "stem.fc2.bias", static_cast<size_t>(C), stem_fc2_b, "ear stem.fc2.b");
    load_f32_vec_checked(st, "blocks.0.ln0.weight", static_cast<size_t>(C), ln0_w, "ear ln0.w");
    load_f32_vec_checked(st, "blocks.0.ln0.bias", static_cast<size_t>(C), ln0_b, "ear ln0.b");

    max_lowrank = 64;
    max_ffn = C * 4;
    blocks.resize(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      auto& blk = blocks[static_cast<size_t>(l)];
      const std::string p = "blocks." + std::to_string(l) + ".";

      load_f32_vec_checked(st, p + "ln1.weight", static_cast<size_t>(C), blk.ln1_w, "ear ln1.w");
      load_f32_vec_checked(st, p + "ln1.bias", static_cast<size_t>(C), blk.ln1_b, "ear ln1.b");
      load_f32_vec_checked(st, p + "ln2.weight", static_cast<size_t>(C), blk.ln2_w, "ear ln2.w");
      load_f32_vec_checked(st, p + "ln2.bias", static_cast<size_t>(C), blk.ln2_b, "ear ln2.b");

      load_f32_vec_checked(st, p + "att.x_r", static_cast<size_t>(C), blk.x_r, "ear att.x_r");
      load_f32_vec_checked(st, p + "att.x_w", static_cast<size_t>(C), blk.x_w, "ear att.x_w");
      load_f32_vec_checked(st, p + "att.x_k", static_cast<size_t>(C), blk.x_k, "ear att.x_k");
      load_f32_vec_checked(st, p + "att.x_v", static_cast<size_t>(C), blk.x_v, "ear att.x_v");
      load_f32_vec_checked(st, p + "att.x_a", static_cast<size_t>(C), blk.x_a, "ear att.x_a");
      load_f32_vec_checked(st, p + "att.x_g", static_cast<size_t>(C), blk.x_g, "ear att.x_g");

      load_f32_vec_checked(st, p + "att.w0", static_cast<size_t>(C), blk.w0, "ear att.w0");
      load_f32_vec_checked(st, p + "att.a0", static_cast<size_t>(C), blk.a0, "ear att.a0");

      blk.rank_w = load_lowrank_pair_transposed(
          st, p + "att.w1", p + "att.w2", C, blk.w1_t, blk.w2_t, "ear w1_t", "ear w2_t");
      blk.rank_a = load_lowrank_pair_transposed(
          st, p + "att.a1", p + "att.a2", C, blk.a1_t, blk.a2_t, "ear a1_t", "ear a2_t");
      blk.rank_g = load_lowrank_pair_transposed(
          st, p + "att.g1", p + "att.g2", C, blk.g1_t, blk.g2_t, "ear g1_t", "ear g2_t");
      max_lowrank = std::max({max_lowrank, blk.rank_w, blk.rank_a, blk.rank_g});

      if (l >= 1) {
        blk.has_v_res = true;
        load_f32_vec_checked(st, p + "att.v0", static_cast<size_t>(C), blk.v0, "ear att.v0");
        blk.rank_v = load_lowrank_pair_transposed(
            st, p + "att.v1", p + "att.v2", C, blk.v1_t, blk.v2_t, "ear v1_t", "ear v2_t");
        max_lowrank = std::max(max_lowrank, blk.rank_v);
      }

      load_f32_vec_checked(st, p + "att.k_k", static_cast<size_t>(C), blk.k_k, "ear att.k_k");
      load_f32_vec_checked(st, p + "att.k_a", static_cast<size_t>(C), blk.k_a, "ear att.k_a");
      load_f32_vec_checked(st, p + "att.r_k", static_cast<size_t>(C), blk.r_k, "ear att.r_k");

      load_linear_bf16_checked(st, p + "att.receptance.weight", C, C, blk.receptance_w, "ear rec.w");
      load_linear_bf16_checked(st, p + "att.key.weight", C, C, blk.key_w, "ear key.w");
      load_linear_bf16_checked(st, p + "att.value.weight", C, C, blk.value_w, "ear val.w");
      load_linear_bf16_checked(st, p + "att.output.weight", C, C, blk.output_w, "ear out.w");

      load_f32_vec_checked(st, p + "att.ln_x.weight", static_cast<size_t>(C), blk.ln_x_w, "ear ln_x.w");
      load_f32_vec_checked(st, p + "att.ln_x.bias", static_cast<size_t>(C), blk.ln_x_b, "ear ln_x.b");

      load_f32_vec_checked(st, p + "ffn.x_k", static_cast<size_t>(C), blk.ffn_x_k, "ear ffn.x_k");
      const auto& fk_shape = st.shape_of(p + "ffn.key.weight");
      if (fk_shape.size() != 2 || fk_shape[1] != C || fk_shape[0] <= 0 || (fk_shape[0] % 8) != 0) {
        throw std::runtime_error("RwkvCausalEarGpu: invalid ffn.key.weight shape at layer " +
                                 std::to_string(l));
      }
      blk.d_ffn = static_cast<int>(fk_shape[0]);
      max_ffn = std::max(max_ffn, blk.d_ffn);
      load_linear_bf16_checked(st, p + "ffn.key.weight", blk.d_ffn, C, blk.ffn_key_w, "ear ffn.key.w");
      load_linear_bf16_checked(st, p + "ffn.value.weight", C, blk.d_ffn, blk.ffn_val_w, "ear ffn.val.w");
    }

    load_f32_vec_checked(st, "ln_out.weight", static_cast<size_t>(C), ln_out_w, "ear ln_out.w");
    load_f32_vec_checked(st, "ln_out.bias", static_cast<size_t>(C), ln_out_b, "ear ln_out.b");

    load_linear_bf16_checked(
        st, "head_acoustic.weight", kEarAcousticDim, C, head_acoustic_w, "ear head_ac.w");
    load_f32_vec_checked(
        st, "head_acoustic.bias", static_cast<size_t>(kEarAcousticDim), head_acoustic_b, "ear head_ac.b");

    load_linear_bf16_checked(
        st, "head_prefix.weight", kEarPrefixDim, C, head_prefix_w, "ear head_pr.w");
    load_f32_vec_checked(
        st, "head_prefix.bias", static_cast<size_t>(kEarPrefixDim), head_prefix_b, "ear head_pr.b");

    d_single_ac_512.resize(kEarAcousticDim, "ear single_ac_512");
    d_single_pr_1024.resize(kEarPrefixDim, "ear single_pr_1024");
    ensure_workspace(1, 64);
  }

  void ensure_workspace(int B, int T) {
    if (B <= 0 || T <= 0) return;
    const size_t uB = static_cast<size_t>(B);
    const size_t rows = uB * static_cast<size_t>(T);
    const size_t C = static_cast<size_t>(d_model);

    if (uB > cap_B) {
      d_lens.resize(uB, "ear d_lens");
      cap_B = uB;
    }
    if (rows <= cap_rows) return;

    d_lfr_f32.resize(rows * kEarLfrDim, "ear d_lfr_f32");
    d_ucat_bf16.resize(rows * kEarStemInDim, "ear d_ucat_bf16");
    d_x_f32.resize(rows * C, "ear d_x_f32");
    d_ln_f32.resize(rows * C, "ear d_ln_f32");
    d_v_first_f32.resize(rows * C, "ear d_v_first_f32");

    d_xr.resize(rows * C, "ear d_xr");
    d_xw.resize(rows * C, "ear d_xw");
    d_xk.resize(rows * C, "ear d_xk");
    d_xv.resize(rows * C, "ear d_xv");
    d_xa.resize(rows * C, "ear d_xa");
    d_xg.resize(rows * C, "ear d_xg");

    d_r.resize(rows * C, "ear d_r");
    d_k.resize(rows * C, "ear d_k");
    d_v_base.resize(rows * C, "ear d_v_base");
    d_w12.resize(rows * C, "ear d_w12");
    d_a12.resize(rows * C, "ear d_a12");
    d_v12.resize(rows * C, "ear d_v12");
    d_g.resize(rows * C, "ear d_g");

    d_low_bf16.resize(rows * static_cast<size_t>(max_lowrank), "ear d_low_bf16");
    d_att_post.resize(rows * C, "ear d_att_post");
    d_tmp_c_bf16.resize(rows * C, "ear d_tmp_c_bf16");
    d_ffn_bf16.resize(rows * static_cast<size_t>(max_ffn), "ear d_ffn_bf16");

    d_ac_gemm_bf16.resize(rows * kEarAcousticDim, "ear d_ac_gemm");
    d_pr_gemm_bf16.resize(rows * kEarPrefixDim, "ear d_pr_gemm");
    d_ac_out_bf16.resize(rows * kEarAcousticDim, "ear d_ac_out_bf16");
    d_ac_out_f32.resize(rows * kEarAcousticDim, "ear d_ac_out_f32");
    d_pr_out_f32.resize(rows * kEarPrefixDim, "ear d_pr_out_f32");

    cap_rows = rows;
  }

  void run_forward(cudaStream_t stream,
                   int B,
                   int T,
                   const float* h_lfr_f32,
                   const int32_t* h_lens,
                   bool compute_prefix) {
    if (B <= 0 || T <= 0) {
      throw std::invalid_argument("RwkvCausalEarGpu: B and T must be > 0");
    }
    if (B > 65535) {
      throw std::invalid_argument("RwkvCausalEarGpu: B exceeds 65535 gridDim.y limit");
    }
    const bool prev_consistent = rwkv_bf16_training::consistent_forward_enabled();
    if (!prev_consistent) {
      rwkv_bf16_training::set_consistent_forward(/*enabled=*/true, /*tensor_cores=*/true);
    }
    struct RestoreConsistent {
      bool was_enabled;
      ~RestoreConsistent() {
        if (!was_enabled) {
          rwkv_bf16_training::set_consistent_forward(false);
        }
      }
    } restore_consistent{prev_consistent};

    ensure_workspace(B, T);

    const int BT = B * T;
    const int C = d_model;
    const size_t n_bt_c = static_cast<size_t>(BT) * static_cast<size_t>(C);

    gpu_check(cudaMemcpyAsync(d_lfr_f32.p,
                              h_lfr_f32,
                              static_cast<size_t>(BT) * kEarLfrDim * sizeof(float),
                              cudaMemcpyHostToDevice,
                              stream),
              "ear upload lfr");
    gpu_check(cudaMemcpyAsync(d_lens.p,
                              h_lens,
                              static_cast<size_t>(B) * sizeof(int32_t),
                              cudaMemcpyHostToDevice,
                              stream),
              "ear upload lens");

    // 1. Causal 3-frame Stem (`1680 -> C -> C` + `blocks.0.ln0`)
    const size_t n_ucat = static_cast<size_t>(BT) * kEarStemInDim;
    ear_build_ucat_bf16_kernel<<<blocks_256(n_ucat), 256, 0, stream>>>(
        d_lfr_f32.p, d_lens.p, d_ucat_bf16.p, B, T);
    gpu_check(cudaGetLastError(), "ear build_ucat");

    rwkv7_v3a_linear_bf16_orig_launch(
        stream, BT, kEarStemInDim, C, d_ucat_bf16.p, stem_fc1_w.p, d_tmp_c_bf16.p);
    gpu_check(cudaGetLastError(), "ear stem fc1");

    ear_bias_silu_bf16_kernel<<<blocks_256(n_bt_c), 256, 0, stream>>>(
        d_tmp_c_bf16.p, stem_fc1_b.p, d_lens.p, d_att_post.p, B, T, C);
    gpu_check(cudaGetLastError(), "ear stem silu");

    rwkv7_v3a_linear_bf16_orig_launch(
        stream, BT, C, C, d_att_post.p, stem_fc2_w.p, d_tmp_c_bf16.p);
    gpu_check(cudaGetLastError(), "ear stem fc2");

    ear_stem_bias_ln0_to_f32_kernel<<<BT, 256, 0, stream>>>(
        d_tmp_c_bf16.p, stem_fc2_b.p, ln0_w.p, ln0_b.p, d_lens.p, d_x_f32.p, T, C);
    gpu_check(cudaGetLastError(), "ear stem ln0");

    // 2. 12-Layer Causal RWKV-7 Backbone
    for (int l = 0; l < n_layers; ++l) {
      const auto& blk = blocks[static_cast<size_t>(l)];

      ear_ln_f32_kernel<<<BT, 256, 0, stream>>>(
          d_x_f32.p, blk.ln1_w.p, blk.ln1_b.p, d_lens.p, d_ln_f32.p, T, C);
      gpu_check(cudaGetLastError(), "ear ln1");

      ear_tmix6_f32_to_bf16_kernel<<<blocks_256(n_bt_c), 256, 0, stream>>>(
          d_ln_f32.p,
          blk.x_r.p, blk.x_w.p, blk.x_k.p, blk.x_v.p, blk.x_a.p, blk.x_g.p,
          d_lens.p,
          d_xr.p, d_xw.p, d_xk.p, d_xv.p, d_xa.p, d_xg.p,
          B, T, C);
      gpu_check(cudaGetLastError(), "ear tmix6");

      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, C, C, d_xr.p, blk.receptance_w.p, d_r.p);
      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, C, C, d_xk.p, blk.key_w.p, d_k.p);
      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, C, C, d_xv.p, blk.value_w.p, d_v_base.p);

      // w_low = tanh(xw @ w1) @ w2
      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, C, blk.rank_w, d_xw.p, blk.w1_t.p, d_low_bf16.p);
      const size_t n_rw = static_cast<size_t>(BT) * static_cast<size_t>(blk.rank_w);
      ear_tanh_bf16_inplace_kernel<<<blocks_256(n_rw), 256, 0, stream>>>(d_low_bf16.p, n_rw);
      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, blk.rank_w, C, d_low_bf16.p, blk.w2_t.p, d_w12.p);

      // a_low = (xa @ a1) @ a2
      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, C, blk.rank_a, d_xa.p, blk.a1_t.p, d_low_bf16.p);
      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, blk.rank_a, C, d_low_bf16.p, blk.a2_t.p, d_a12.p);

      // g = sigmoid(xg @ g1) @ g2
      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, C, blk.rank_g, d_xg.p, blk.g1_t.p, d_low_bf16.p);
      const size_t n_rg = static_cast<size_t>(BT) * static_cast<size_t>(blk.rank_g);
      ear_sigmoid_bf16_inplace_kernel<<<blocks_256(n_rg), 256, 0, stream>>>(d_low_bf16.p, n_rg);
      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, blk.rank_g, C, d_low_bf16.p, blk.g2_t.p, d_g.p);

      // v_low = (xv @ v1) @ v2 (for l >= 1)
      if (blk.has_v_res) {
        rwkv7_v3a_linear_bf16_orig_launch(stream, BT, C, blk.rank_v, d_xv.p, blk.v1_t.p, d_low_bf16.p);
        rwkv7_v3a_linear_bf16_orig_launch(stream, BT, blk.rank_v, C, d_low_bf16.p, blk.v2_t.p, d_v12.p);
      }
      gpu_check(cudaGetLastError(), "ear tmix linears");

      // Register-resident FP32 WKV-7 + GroupNorm(H, C, eps=64e-5) + r_k bonus + gate g
      const dim3 wkv_grid(static_cast<unsigned int>(n_heads), static_cast<unsigned int>(B));
      ear_wkv7_gn_bonus_gate_kernel<<<wkv_grid, 64, 0, stream>>>(
          l, T, C, d_lens.p,
          d_r.p, d_k.p, d_v_base.p, d_w12.p, d_a12.p,
          blk.has_v_res ? d_v12.p : nullptr,
          d_g.p,
          blk.w0.p, blk.a0.p,
          blk.has_v_res ? blk.v0.p : nullptr,
          blk.k_k.p, blk.k_a.p, blk.r_k.p,
          blk.ln_x_w.p, blk.ln_x_b.p,
          d_v_first_f32.p,
          d_att_post.p);
      gpu_check(cudaGetLastError(), "ear wkv7_gn_bonus_gate");

      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, C, C, d_att_post.p, blk.output_w.p, d_tmp_c_bf16.p);
      gpu_check(cudaGetLastError(), "ear att.output");

      // Residual add + ln2
      ear_res_add_and_ln_f32_kernel<<<BT, 256, 0, stream>>>(
          d_x_f32.p, d_tmp_c_bf16.p, blk.ln2_w.p, blk.ln2_b.p, d_lens.p, d_ln_f32.p, T, C);
      gpu_check(cudaGetLastError(), "ear res_add_ln2");

      // ChannelMix (`relu(key(xk))^2 @ value.T`)
      ear_cmix_f32_to_bf16_kernel<<<blocks_256(n_bt_c), 256, 0, stream>>>(
          d_ln_f32.p, blk.ffn_x_k.p, d_lens.p, d_xk.p, B, T, C);
      gpu_check(cudaGetLastError(), "ear cmix");

      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, C, blk.d_ffn, d_xk.p, blk.ffn_key_w.p, d_ffn_bf16.p);
      const size_t n_ffn = static_cast<size_t>(BT) * static_cast<size_t>(blk.d_ffn);
      ear_relu_sq_bf16_inplace_kernel<<<blocks_256(n_ffn), 256, 0, stream>>>(d_ffn_bf16.p, n_ffn);
      rwkv7_v3a_linear_bf16_orig_launch(stream, BT, blk.d_ffn, C, d_ffn_bf16.p, blk.ffn_val_w.p, d_tmp_c_bf16.p);
      gpu_check(cudaGetLastError(), "ear ffn linears");

      ear_res_add_bf16_to_f32_kernel<<<blocks_256(n_bt_c), 256, 0, stream>>>(
          d_x_f32.p, d_tmp_c_bf16.p, d_lens.p, B, T, C);
      gpu_check(cudaGetLastError(), "ear ffn res_add");
    }

    // 3. Final LayerNorm + Acoustic (512) & Prefix (1024) Heads
    ear_ln_f32_to_bf16_kernel<<<BT, 256, 0, stream>>>(
        d_x_f32.p, ln_out_w.p, ln_out_b.p, d_lens.p, d_tmp_c_bf16.p, T, C);
    gpu_check(cudaGetLastError(), "ear ln_out");

    rwkv7_v3a_linear_bf16_orig_launch(
        stream, BT, C, kEarAcousticDim, d_tmp_c_bf16.p, head_acoustic_w.p, d_ac_gemm_bf16.p);
    const size_t n_ac = static_cast<size_t>(BT) * kEarAcousticDim;
    ear_head_add_bias_kernel<<<blocks_256(n_ac), 256, 0, stream>>>(
        d_ac_gemm_bf16.p, head_acoustic_b.p, d_lens.p, d_ac_out_f32.p, d_ac_out_bf16.p,
        B, T, kEarAcousticDim);
    gpu_check(cudaGetLastError(), "ear head_acoustic");

    if (compute_prefix) {
      rwkv7_v3a_linear_bf16_orig_launch(
          stream, BT, C, kEarPrefixDim, d_tmp_c_bf16.p, head_prefix_w.p, d_pr_gemm_bf16.p);
      const size_t n_pr = static_cast<size_t>(BT) * kEarPrefixDim;
      ear_head_add_bias_kernel<<<blocks_256(n_pr), 256, 0, stream>>>(
          d_pr_gemm_bf16.p, head_prefix_b.p, d_lens.p, d_pr_out_f32.p, nullptr,
          B, T, kEarPrefixDim);
      gpu_check(cudaGetLastError(), "ear head_prefix");
    }
  }
};

RwkvCausalEarGpu::RwkvCausalEarGpu(const SafeTensorsReader& st, int max_batch)
    : impl_(std::make_unique<Impl>(st, max_batch)) {}

RwkvCausalEarGpu::~RwkvCausalEarGpu() = default;

int RwkvCausalEarGpu::n_layers() const noexcept { return impl_->n_layers; }
int RwkvCausalEarGpu::d_model() const noexcept { return impl_->d_model; }
int RwkvCausalEarGpu::head_size() const noexcept { return impl_->head_size; }
int RwkvCausalEarGpu::n_heads() const noexcept { return impl_->n_heads; }

void RwkvCausalEarGpu::forward_batch_gpu(cudaStream_t stream,
                                         int B,
                                         int max_T,
                                         const float* h_lfr_f32,
                                         const int32_t* h_lens,
                                         bool compute_prefix) {
  impl_->run_forward(stream, B, max_T, h_lfr_f32, h_lens, compute_prefix);
}

void RwkvCausalEarGpu::encode_window_to_device(cudaStream_t stream,
                                               const std::array<float, kEarLfrDim>* lfr_ptr,
                                               int num_lfr,
                                               int p_lo,
                                               int p_hi,
                                               bf16* d_acoustic_out,
                                               bf16* d_prefix_out) {
  static_assert(sizeof(std::array<float, kEarLfrDim>) == kEarLfrDim * sizeof(float),
                "Expected contiguous std::array<float, 560>");
  const int32_t len_one = num_lfr;
  impl_->run_forward(stream, 1, num_lfr, lfr_ptr[0].data(), &len_one, /*compute_prefix=*/true);
  ear_pool_window_to_bf16_kernel<<<(kEarPrefixDim + 255) / 256, 256, 0, stream>>>(
      impl_->d_ac_out_f32.p, impl_->d_pr_out_f32.p, p_lo, p_hi, d_acoustic_out, d_prefix_out);
  gpu_check(cudaGetLastError(), "ear pool_window_to_bf16");
}

bf16* RwkvCausalEarGpu::single_acoustic_buf() noexcept { return impl_->d_single_ac_512.p; }
bf16* RwkvCausalEarGpu::single_prefix_buf() noexcept { return impl_->d_single_pr_1024.p; }

const bf16* RwkvCausalEarGpu::d_acoustic_bf16() const noexcept { return impl_->d_ac_out_bf16.p; }
const float* RwkvCausalEarGpu::d_acoustic_f32() const noexcept { return impl_->d_ac_out_f32.p; }
const float* RwkvCausalEarGpu::d_prefix_f32() const noexcept { return impl_->d_pr_out_f32.p; }

}  // namespace v4
