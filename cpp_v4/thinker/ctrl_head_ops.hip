#include "thinker/ctrl_head_ops.hpp"

#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/training.hpp"
#include "rwkv/io/fingerprint.hpp"
#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/io/pth_writer.hpp"

#ifdef RWKV_USE_HIP
#include <hipblas/hipblas.h>
using v4BlasHandle = hipblasHandle_t;
constexpr auto kV4BlasOk = HIPBLAS_STATUS_SUCCESS;
constexpr auto kV4OpN = HIPBLAS_OP_N;
constexpr auto kV4OpT = HIPBLAS_OP_T;
inline hipblasStatus_t v4_blas_create(v4BlasHandle* h) { return hipblasCreate(h); }
inline void v4_blas_destroy(v4BlasHandle h) { hipblasDestroy(h); }
inline hipblasStatus_t v4_blas_set_stream(v4BlasHandle h, cudaStream_t s) { return hipblasSetStream(h, s); }
inline hipblasStatus_t v4_sgemm(v4BlasHandle h, hipblasOperation_t ta, hipblasOperation_t tb,
                                int m, int n, int k, const float* alpha,
                                const float* a, int lda, const float* b, int ldb,
                                const float* beta, float* c, int ldc) {
  return hipblasSgemm(h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
#else
#include <cublas_v2.h>
using v4BlasHandle = cublasHandle_t;
constexpr auto kV4BlasOk = CUBLAS_STATUS_SUCCESS;
constexpr auto kV4OpN = CUBLAS_OP_N;
constexpr auto kV4OpT = CUBLAS_OP_T;
inline cublasStatus_t v4_blas_create(v4BlasHandle* h) { return cublasCreate(h); }
inline void v4_blas_destroy(v4BlasHandle h) { cublasDestroy(h); }
inline cublasStatus_t v4_blas_set_stream(v4BlasHandle h, cudaStream_t s) { return cublasSetStream(h, s); }
inline cublasStatus_t v4_sgemm(v4BlasHandle h, cublasOperation_t ta, cublasOperation_t tb,
                               int m, int n, int k, const float* alpha,
                               const float* a, int lda, const float* b, int ldb,
                               const float* beta, float* c, int ldc) {
  return cublasSgemm(h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
#endif

#include <json/json.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace v4 {
namespace {

using rwkv_bf16_training::AdamConfig;
using rwkv_bf16_training::DeviceBuffer;
using rwkv_bf16_training::adam_update_state_f32;
using rwkv_bf16_training::gpu_check;
using rwkv_bf16_training::gradient_norm_and_check_f32;
using rwkv_bf16_training::rwkv7_v3a_linear_bf16_orig_launch;

inline void blas_check(decltype(kV4BlasOk) st, const char* what) {
  if (st != kV4BlasOk) {
    throw std::runtime_error(std::string("v4 BLAS error (") + what + "): " +
                             std::to_string(static_cast<int>(st)));
  }
}

struct ScopedBlasHandle {
  v4BlasHandle h = nullptr;
  ScopedBlasHandle() = default;
  ~ScopedBlasHandle() {
    if (h) v4_blas_destroy(h);
  }
  ScopedBlasHandle(const ScopedBlasHandle&) = delete;
  ScopedBlasHandle& operator=(const ScopedBlasHandle&) = delete;
  void init() {
    if (!h) blas_check(v4_blas_create(&h), "blas_create");
  }
  operator v4BlasHandle() const noexcept { return h; }
};

// ---------------------------------------------------------------------------
// GPU Kernels (FP32 / BF16 / FP16)
// ---------------------------------------------------------------------------

// Parameter-free LayerNorm over 512-dim chunks (works on acoustic [rows, 512] and prefix [rows*2, 512])
__global__ void ln512_from_bf16_kernel(
    const bf16* __restrict__ src,
    float* __restrict__ dst,
    bool zero_out) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const bf16* sr = src + static_cast<size_t>(row) * 512;
  float* dr = dst + static_cast<size_t>(row) * 512;

  if (zero_out) {
    for (int c = tid; c < 512; c += blockDim.x) dr[c] = 0.0f;
    return;
  }

  __shared__ float s_buf[256];
  float sum = 0.0f;
  for (int c = tid; c < 512; c += blockDim.x) sum += to_float(sr[c]);
  s_buf[tid] = sum;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float mean = s_buf[0] * (1.0f / 512.0f);

  float var = 0.0f;
  for (int c = tid; c < 512; c += blockDim.x) {
    const float d = to_float(sr[c]) - mean;
    var += d * d;
  }
  s_buf[tid] = var;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float inv_std = rsqrtf(s_buf[0] * (1.0f / 512.0f) + 1.0e-5f);
  for (int c = tid; c < 512; c += blockDim.x) {
    dr[c] = (to_float(sr[c]) - mean) * inv_std;
  }
}

__global__ void ln512_bf16_to_bf16_kernel(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst,
    bool zero_out) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const bf16* sr = src + static_cast<size_t>(row) * 512;
  bf16* dr = dst + static_cast<size_t>(row) * 512;

  if (zero_out) {
    for (int c = tid; c < 512; c += blockDim.x) dr[c] = to_bf16(0.0f);
    return;
  }

  __shared__ float s_buf[256];
  float sum = 0.0f;
  for (int c = tid; c < 512; c += blockDim.x) sum += to_float(sr[c]);
  s_buf[tid] = sum;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float mean = s_buf[0] * (1.0f / 512.0f);

  float var = 0.0f;
  for (int c = tid; c < 512; c += blockDim.x) {
    const float d = to_float(sr[c]) - mean;
    var += d * d;
  }
  s_buf[tid] = var;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float inv_std = rsqrtf(s_buf[0] * (1.0f / 512.0f) + 1.0e-5f);
  for (int c = tid; c < 512; c += blockDim.x) {
    dr[c] = to_bf16((to_float(sr[c]) - mean) * inv_std);
  }
}

__global__ void ctrl_add_bias_silu_bf16_inplace_kernel(
    bf16* __restrict__ data,
    const float* __restrict__ bias,
    size_t total,
    int cols) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const float x = to_float(data[i]) + bias[i % cols];
  const float s = 1.0f / (1.0f + expf(-x));
  data[i] = to_bf16(x * s);
}

__global__ void ctrl_finalize_inputs_f16_kernel(
    const bf16* __restrict__ z_ac,
    const bf16* __restrict__ z_em,   // nullptr if !use_emo_branch
    const float* __restrict__ wp,    // [C, prosody_dim] or nullptr
    const float* __restrict__ pros,  // [rows, prosody_dim] or nullptr
    const float* __restrict__ b2,
    const float* __restrict__ be,    // nullptr if !use_emo_branch
    const float* __restrict__ bp,    // nullptr if !use_prosody_branch
    const float* __restrict__ agent_emb,
    const uint8_t* __restrict__ agent_states,
    half* __restrict__ dst_f16,
    int rows,
    int C,
    int prosody_dim,
    int num_agent_states) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * C;
  if (i >= total) return;
  const int r = static_cast<int>(i / C);
  const int c = static_cast<int>(i % C);
  int st = static_cast<int>(agent_states[r]);
  if (st < 0 || st >= num_agent_states) st = 0;
  float v = to_float(z_ac[i]) + b2[c] + agent_emb[static_cast<size_t>(st) * C + c];
  if (z_em) v += to_float(z_em[i]);
  if (be) v += be[c];
  if (wp && pros) {
    const float* wr = wp + static_cast<size_t>(c) * prosody_dim;
    const float* pr = pros + static_cast<size_t>(r) * prosody_dim;
    for (int d = 0; d < prosody_dim; ++d) v += wr[d] * pr[d];
  }
  if (bp) v += bp[c];
  dst_f16[i] = __float2half_rn(v);
}

// Grid: (rows, num_classes), Block: 256 threads (avoids 65535 maxGridDimY limit on large rows!)
__global__ void ctrl_head_dot_f16_kernel(
    const half* __restrict__ h_norm_f16,  // [rows, C]
    const float* __restrict__ hw_f32,     // [num_classes, C]
    const float* __restrict__ hb_f32,     // [num_classes]
    float* __restrict__ logits_f32,       // [rows, num_classes]
    int rows,
    int C,
    int num_classes) {
  const int row = static_cast<int>(blockIdx.x);
  const int cls = static_cast<int>(blockIdx.y);
  if (row >= rows || cls >= num_classes) return;
  const int tid = threadIdx.x;
  const half* hr = h_norm_f16 + static_cast<size_t>(row) * C;
  const float* wr = hw_f32 + static_cast<size_t>(cls) * C;
  __shared__ float s_buf[256];
  float acc = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) {
    acc += __half2float(hr[c]) * wr[c];
  }
  s_buf[tid] = acc;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  if (tid == 0) {
    logits_f32[static_cast<size_t>(row) * num_classes + cls] = s_buf[0] + hb_f32[cls];
  }
}

__global__ void add_bias_silu_f32_kernel(
    float* __restrict__ pre_act,
    const float* __restrict__ bias,
    float* __restrict__ post_act,
    size_t total,
    int cols) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const float x = pre_act[i] + bias[i % cols];
  pre_act[i] = x;
  const float s = 1.0f / (1.0f + expf(-x));
  post_act[i] = x * s;
}

__global__ void silu_backward_f32_kernel(
    const float* __restrict__ pre_act,
    const float* __restrict__ d_post,
    float* __restrict__ d_pre,
    size_t total) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const float x = pre_act[i];
  const float s = 1.0f / (1.0f + expf(-x));
  const float dsilu = s * (1.0f + x * (1.0f - s));
  d_pre[i] = d_post[i] * dsilu;
}

__global__ void add_biases_and_agent_emb_kernel(
    float* __restrict__ z,
    const float* __restrict__ b2,
    const float* __restrict__ be,  // nullptr if !use_emo_branch
    const float* __restrict__ bp,  // nullptr if !use_prosody_branch
    const float* __restrict__ agent_emb,
    const uint8_t* __restrict__ agent_states,
    int rows,
    int C,
    int num_agent_states) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * C;
  if (i >= total) return;
  const int r = static_cast<int>(i / C);
  const int c = static_cast<int>(i % C);
  int st = static_cast<int>(agent_states[r]);
  if (st < 0 || st >= num_agent_states) st = 0;
  float v = z[i] + b2[c] + agent_emb[static_cast<size_t>(st) * C + c];
  if (be) v += be[c];
  if (bp) v += bp[c];
  z[i] = v;
}

__global__ void add_bias_rows_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int rows,
    int cols) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(rows) * cols;
  if (i >= total) return;
  y[i] += bias[i % cols];
}

__global__ void reduce_cols_sum_f32_kernel(
    const float* __restrict__ dy,
    float* __restrict__ g_bias,
    int rows,
    int cols) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  float sum = 0.0f;
  for (int r = 0; r < rows; ++r) {
    sum += dy[static_cast<size_t>(r) * cols + c];
  }
  g_bias[c] += sum;
}

__global__ void scatter_add_agent_grad_f32_kernel(
    const float* __restrict__ dz,
    const uint8_t* __restrict__ agent_states,
    float* __restrict__ g_agent_emb,
    int rows,
    int C,
    int num_agent_states) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int r = 0; r < rows; ++r) {
    int st = static_cast<int>(agent_states[r]);
    if (st < 0 || st >= num_agent_states) st = 0;
    acc[st] += dz[static_cast<size_t>(r) * C + c];
  }
  for (int st = 0; st < num_agent_states; ++st) {
    g_agent_emb[static_cast<size_t>(st) * C + c] += acc[st];
  }
}

__global__ void weighted_ce5_f32_kernel(
    const float* __restrict__ logits,
    const int8_t* __restrict__ labels,
    const float* __restrict__ weights,
    const uint8_t* __restrict__ flags,
    int rows,
    int num_classes,
    float inv_weight_norm,
    float la0, float la1, float la2, float la3, float la4,
    float asym_tc_penalty,
    float hard_pause_boost,
    float* __restrict__ d_loss_sum,
    float* __restrict__ d_logits) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const int y = static_cast<int>(labels[r]);
  float w = weights[r];
  float* dl = d_logits + static_cast<size_t>(r) * num_classes;
  if (y < 0 || y >= num_classes || w <= 0.0f) {
    for (int c = 0; c < num_classes; ++c) dl[c] = 0.0f;
    return;
  }
  const uint8_t flg = flags ? flags[r] : 0;
  if ((flg & kFlagHardPause) && hard_pause_boost > 1.0f) {
    w *= hard_pause_boost;
  }
  const float la[5] = {la0, la1, la2, la3, la4};
  const float* lg = logits + static_cast<size_t>(r) * num_classes;
  float adj[8];
  for (int c = 0; c < num_classes; ++c) adj[c] = lg[c] + (c < 5 ? la[c] : 0.0f);
  float mx = adj[0];
  for (int c = 1; c < num_classes; ++c) {
    if (adj[c] > mx) mx = adj[c];
  }
  float exps[8];
  float denom = 0.0f;
  for (int c = 0; c < num_classes; ++c) {
    exps[c] = expf(adj[c] - mx);
    denom += exps[c];
  }
  const float inv_d = 1.0f / fmaxf(denom, 1.0e-12f);
  float probs[8];
  for (int c = 0; c < num_classes; ++c) probs[c] = exps[c] * inv_d;
  const float py = fmaxf(probs[y], 1.0e-12f);
  float row_loss = -w * logf(py);

  // Optional asymmetric anti-抢话 penalty on KEEP_LISTENING: -w_a * log(1 - p_TC)
  // Exact analytical gradient: for c==TC -> +p_TC; for c!=TC -> -p_TC * p_c / (1 - p_TC)
  float asym_w = 0.0f;
  if (y == kCtrlKeepListening && asym_tc_penalty > 0.0f && num_classes > kCtrlTurnComplete) {
    asym_w = w * asym_tc_penalty;
    const float one_minus_q = fmaxf(1.0f - probs[kCtrlTurnComplete], 1.0e-6f);
    row_loss += -asym_w * logf(one_minus_q);
  }
  atomicAdd(d_loss_sum, row_loss);

  const float scale = w * inv_weight_norm;
  const float asym_scale = asym_w * inv_weight_norm;
  const float q_tc = (num_classes > kCtrlTurnComplete) ? probs[kCtrlTurnComplete] : 0.0f;
  const float inv_1mq = 1.0f / fmaxf(1.0f - q_tc, 1.0e-6f);
  for (int c = 0; c < num_classes; ++c) {
    float g = scale * (probs[c] - (c == y ? 1.0f : 0.0f));
    if (asym_scale > 0.0f) {
      if (c == kCtrlTurnComplete) {
        g += asym_scale * q_tc;
      } else {
        g -= asym_scale * q_tc * probs[c] * inv_1mq;
      }
    }
    dl[c] = g;
  }
}

__global__ void cast_f32_to_bf16_k(const float* src, bf16* dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = to_bf16(src[i]);
}

__global__ void cast_bf16_to_f32_k(const bf16* src, float* dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = to_float(src[i]);
}

__global__ void cast_f32_to_f16_k(const float* src, half* dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void cast_f16_to_f32_k(const half* src, float* dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void cast_bf16_to_f16_k(const bf16* src, half* dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(to_float(src[i]));
}

__global__ void cast_f16_to_bf16_k(const half* src, bf16* dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = to_bf16(__half2float(src[i]));
}

__global__ void scale_f32_k(float* x, float scale, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= scale;
}

inline int grid_for(size_t n, int blk = 256) {
  return static_cast<int>((n + static_cast<size_t>(blk) - 1) / static_cast<size_t>(blk));
}

}  // namespace

void cast_bf16_to_f16_gpu(cudaStream_t stream, const bf16* src, half* dst, size_t n) {
  if (n == 0) return;
  cast_bf16_to_f16_k<<<grid_for(n), 256, 0, stream>>>(src, dst, n);
  gpu_check(cudaGetLastError(), "cast_bf16_to_f16_gpu");
}

void cast_f16_to_bf16_gpu(cudaStream_t stream, const half* src, bf16* dst, size_t n) {
  if (n == 0) return;
  cast_f16_to_bf16_k<<<grid_for(n), 256, 0, stream>>>(src, dst, n);
  gpu_check(cudaGetLastError(), "cast_f16_to_bf16_gpu");
}

void scale_f32_buffer_gpu(cudaStream_t stream, float* d_ptr, size_t n, float scale) {
  if (!d_ptr || n == 0 || std::abs(scale - 1.0f) <= 1.0e-7f) return;
  scale_f32_k<<<grid_for(n), 256, 0, stream>>>(d_ptr, scale, n);
  gpu_check(cudaGetLastError(), "scale_f32_buffer_gpu");
}

// ---------------------------------------------------------------------------
// Unfolded `blocks.0.ln0` & raw `emb.weight` RMS loader
// ---------------------------------------------------------------------------

UnfoldedLn0Params load_unfolded_ln0_from_pth(const std::string& pth_path) {
  auto arch_res = llm_infer::PthArchive::open(pth_path, /*chunk_load=*/true);
  if (!arch_res.ok()) {
    throw std::runtime_error("load_unfolded_ln0_from_pth open failed: " + arch_res.status().message());
  }
  const auto& arch = arch_res.value();
  auto recs_res = llm_infer::parse_pth_tensor_records(arch);
  if (!recs_res.ok()) {
    throw std::runtime_error("load_unfolded_ln0_from_pth parse failed: " + recs_res.status().message());
  }

  std::map<std::string, llm_infer::TensorRecord> rec_map;
  for (const auto& r : recs_res.value()) rec_map[r.name] = r;

  auto load_bf16_vec = [&](const std::string& key, DeviceBuffer<bf16>& dst) -> int {
    auto it = rec_map.find(key);
    if (it == rec_map.end()) {
      throw std::runtime_error("Missing tensor in base .pth: " + key);
    }
    auto td = llm_infer::load_tensor_select(arch, it->second, /*bf16=*/true, false, false);
    if (!td.ok()) throw std::runtime_error("Failed loading " + key + ": " + td.status().message());
    const auto& bits = td.value().values_bf16;
    dst.resize(bits.size(), key.c_str());
    gpu_check(cudaMemcpy(dst.p, bits.data(), bits.size() * sizeof(bf16), cudaMemcpyHostToDevice),
              key.c_str());
    return static_cast<int>(bits.size());
  };

  UnfoldedLn0Params out;
  const int c_w = load_bf16_vec("blocks.0.ln0.weight", out.ln0_weight);
  const int c_b = load_bf16_vec("blocks.0.ln0.bias", out.ln0_bias);
  if (c_w != c_b || c_w <= 0) {
    throw std::runtime_error("Invalid blocks.0.ln0 dimensions");
  }
  out.channels = c_w;

  // Measure channel-centered RMS of raw `emb.weight[:65530]`
  auto emb_it = rec_map.find("emb.weight");
  if (emb_it != rec_map.end()) {
    auto td = llm_infer::load_tensor_select(arch, emb_it->second, false, false, /*float=*/true);
    if (td.ok()) {
      const auto& vals = td.value().values;
      const int V = std::min(65530, static_cast<int>(vals.size() / static_cast<size_t>(c_w)));
      double sum_sq = 0.0;
      for (int v = 0; v < V; ++v) {
        const float* row = vals.data() + static_cast<size_t>(v) * c_w;
        double mean = 0.0;
        for (int c = 0; c < c_w; ++c) mean += row[c];
        mean /= static_cast<double>(c_w);
        for (int c = 0; c < c_w; ++c) {
          const double d = static_cast<double>(row[c]) - mean;
          sum_sq += d * d;
        }
      }
      const double denom = static_cast<double>(V) * static_cast<double>(c_w);
      out.emb_raw_centered_rms = static_cast<float>(std::sqrt(std::max(sum_sq / std::max(1.0, denom), 1e-12)));
    }
  }
  out.base_fingerprint = rwkv7_miss::fingerprint_file(pth_path);
  return out;
}

// ---------------------------------------------------------------------------
// CtrlBranchModule Implementation
// ---------------------------------------------------------------------------

struct CtrlBranchModule::Impl {
  CtrlHeadConfig cfg;
  ScopedBlasHandle blas;
  cudaStream_t blas_stream = nullptr;
  bool last_active_prosody = false;

  // Flat contiguous FP32 master parameter buffer + gradient + AdamW moments
  size_t off_w1 = 0, len_w1 = 0;
  size_t off_b1 = 0, len_b1 = 0;
  size_t off_w2 = 0, len_w2 = 0;
  size_t off_b2 = 0, len_b2 = 0;
  size_t off_we = 0, len_we = 0;
  size_t off_be = 0, len_be = 0;
  size_t off_ag = 0, len_ag = 0;
  size_t off_hw = 0, len_hw = 0;
  size_t off_hb = 0, len_hb = 0;
  size_t off_wp = 0, len_wp = 0;
  size_t off_bp = 0, len_bp = 0;
  size_t total_params = 0;

  DeviceBuffer<float> params, grads, m1, m2;
  DeviceBuffer<double> d_norm_sq;
  DeviceBuffer<int> d_bad_flag;

  // Inference-only BF16 large weights + tiny FP32 vectors/head (~8x less VRAM, zero cuBLAS handle!)
  DeviceBuffer<bf16> w1_bf16, w2_bf16, we_bf16;
  DeviceBuffer<float> b1_f32, b2_f32, be_f32, ag_f32, wp_f32, bp_f32, hw_f32, hb_f32;
  DeviceBuffer<bf16> a_ln_bf16, p_ln_bf16, h1_bf16, z_ac_bf16, z_em_bf16;

  // Forward saved activations for backward (resized on demand)
  DeviceBuffer<float> a_ln, p_ln, h1_pre, h1_post, z_f32, h_norm_f32;
  DeviceBuffer<float> d_z_f32, d_h1_post, d_h1_pre, d_h_norm_f32;

  explicit Impl(const CtrlHeadConfig& c, uint64_t seed) : cfg(c) {
    if (cfg.acoustic_dim != 512) {
      throw std::invalid_argument("CtrlBranchModule: acoustic_dim must be 512");
    }
    if (cfg.prefix_dim != 1024) {
      throw std::invalid_argument("CtrlBranchModule: prefix_dim must be 1024");
    }
    if (cfg.hidden_dim <= 0 || cfg.model_dim <= 0) {
      throw std::invalid_argument("CtrlBranchModule: hidden_dim and model_dim must be > 0");
    }
    if (cfg.num_agent_states < 1 || cfg.num_agent_states > 8) {
      throw std::invalid_argument("CtrlBranchModule: num_agent_states must be in 1..8");
    }
    if (cfg.num_classes < 1 || cfg.num_classes > 8) {
      throw std::invalid_argument("CtrlBranchModule: num_classes must be in 1..8");
    }
    if (cfg.use_prosody_branch && cfg.prosody_dim <= 0) {
      throw std::invalid_argument("CtrlBranchModule: prosody_dim must be > 0 when use_prosody_branch is true");
    }

    auto alloc_slice = [&](size_t& off, size_t& len, size_t n) {
      off = total_params;
      len = n;
      total_params += n;
    };
    alloc_slice(off_w1, len_w1, static_cast<size_t>(cfg.hidden_dim) * cfg.acoustic_dim);
    alloc_slice(off_b1, len_b1, static_cast<size_t>(cfg.hidden_dim));
    alloc_slice(off_w2, len_w2, static_cast<size_t>(cfg.model_dim) * cfg.hidden_dim);
    alloc_slice(off_b2, len_b2, static_cast<size_t>(cfg.model_dim));
    alloc_slice(off_we, len_we, static_cast<size_t>(cfg.model_dim) * cfg.prefix_dim);
    alloc_slice(off_be, len_be, static_cast<size_t>(cfg.model_dim));
    alloc_slice(off_ag, len_ag, static_cast<size_t>(cfg.num_agent_states) * cfg.model_dim);
    alloc_slice(off_hw, len_hw, static_cast<size_t>(cfg.num_classes) * cfg.model_dim);
    alloc_slice(off_hb, len_hb, static_cast<size_t>(cfg.num_classes));
    if (cfg.use_prosody_branch && cfg.prosody_dim > 0) {
      alloc_slice(off_wp, len_wp, static_cast<size_t>(cfg.model_dim) * cfg.prosody_dim);
      alloc_slice(off_bp, len_bp, static_cast<size_t>(cfg.model_dim));
    }

    if (!cfg.training_mode) {
      w1_bf16.resize(len_w1, "ctrl w1_bf16");
      w2_bf16.resize(len_w2, "ctrl w2_bf16");
      w1_bf16.zero("ctrl w1_bf16 zero");
      w2_bf16.zero("ctrl w2_bf16 zero");
      if (cfg.use_emo_branch) {
        we_bf16.resize(len_we, "ctrl we_bf16");
        we_bf16.zero("ctrl we_bf16 zero");
        be_f32.resize(len_be, "ctrl be_f32");
        be_f32.zero("ctrl be_f32 zero");
      }
      b1_f32.resize(len_b1, "ctrl b1_f32");
      b2_f32.resize(len_b2, "ctrl b2_f32");
      ag_f32.resize(len_ag, "ctrl ag_f32");
      hw_f32.resize(len_hw, "ctrl hw_f32");
      hb_f32.resize(len_hb, "ctrl hb_f32");
      b1_f32.zero("ctrl b1_f32 zero");
      b2_f32.zero("ctrl b2_f32 zero");
      ag_f32.zero("ctrl ag_f32 zero");
      hw_f32.zero("ctrl hw_f32 zero");
      hb_f32.zero("ctrl hb_f32 zero");
      if (len_wp > 0) {
        wp_f32.resize(len_wp, "ctrl wp_f32");
        bp_f32.resize(len_bp, "ctrl bp_f32");
        wp_f32.zero("ctrl wp_f32 zero");
        bp_f32.zero("ctrl bp_f32 zero");
      }
      return;
    }

    blas.init();
    params.resize(total_params, "ctrl params");
    grads.resize(total_params, "ctrl grads");
    m1.resize(total_params, "ctrl adam m1");
    m2.resize(total_params, "ctrl adam m2");
    d_norm_sq.resize(1, "ctrl norm_sq");
    d_bad_flag.resize(1, "ctrl bad_flag");

    grads.zero("ctrl grads zero");
    m1.zero("ctrl m1 zero");
    m2.zero("ctrl m2 zero");

    // Deterministic Kaiming + RMS-matched initialization
    std::mt19937_64 rng(seed);
    std::vector<float> h_init(total_params, 0.0f);
    auto fill_normal = [&](size_t off, size_t len, float std_dev) {
      std::normal_distribution<float> dist(0.0f, std_dev);
      for (size_t i = 0; i < len; ++i) h_init[off + i] = dist(rng);
    };
    // w1: Kaiming normal
    fill_normal(off_w1, len_w1, std::sqrt(2.0f / static_cast<float>(cfg.acoustic_dim)));
    // w2: scaled so output lands near emb_raw RMS (~0.007)
    const float target_rms = 0.007f;
    fill_normal(off_w2, len_w2, target_rms / std::sqrt(static_cast<float>(cfg.hidden_dim) * 0.5f));
    // we: scaled smaller initially (~0.3x of acoustic branch); leave zeroed if !use_emo_branch!
    if (cfg.use_emo_branch) {
      fill_normal(off_we, len_we, (0.3f * target_rms) / std::sqrt(static_cast<float>(cfg.prefix_dim)));
    }
    // agent_emb: distinct small signal (~0.3x of target_rms)
    fill_normal(off_ag, len_ag, 0.3f * target_rms);
    // head_w: small scaled init (`0.1 / sqrt(C)`) so initial logits stay near 0 (CE ~ ln(5) = 1.61)
    // even when frozen RWKV-7 `ln_out.weight` has RMS > 2.0!
    fill_normal(off_hw, len_hw, 0.1f / std::sqrt(static_cast<float>(cfg.model_dim)));
    if (len_wp > 0) {
      fill_normal(off_wp, len_wp, (0.35f * target_rms) / std::sqrt(static_cast<float>(cfg.prosody_dim)));
    }

    gpu_check(cudaMemcpy(params.p, h_init.data(), total_params * sizeof(float), cudaMemcpyHostToDevice),
              "ctrl upload init");
  }

  ~Impl() = default;

  void set_stream(cudaStream_t s) {
    if (blas.h && blas_stream != s) {
      blas_check(v4_blas_set_stream(blas.h, s), "blas_set_stream");
      blas_stream = s;
    }
  }

  void ensure_acts(int rows) {
    const size_t ra = static_cast<size_t>(rows) * cfg.acoustic_dim;
    const size_t rp = static_cast<size_t>(rows) * cfg.prefix_dim;
    const size_t rh = static_cast<size_t>(rows) * cfg.hidden_dim;
    const size_t rc = static_cast<size_t>(rows) * cfg.model_dim;
    if (!cfg.training_mode) {
      if (a_ln_bf16.n < ra) a_ln_bf16.resize(ra, "ctrl a_ln_bf16");
      if (cfg.use_emo_branch && p_ln_bf16.n < rp) p_ln_bf16.resize(rp, "ctrl p_ln_bf16");
      if (h1_bf16.n < rh) h1_bf16.resize(rh, "ctrl h1_bf16");
      if (z_ac_bf16.n < rc) z_ac_bf16.resize(rc, "ctrl z_ac_bf16");
      if (cfg.use_emo_branch && z_em_bf16.n < rc) z_em_bf16.resize(rc, "ctrl z_em_bf16");
      return;
    }
    if (a_ln.n < ra) a_ln.resize(ra, "ctrl a_ln");
    if (p_ln.n < rp) p_ln.resize(rp, "ctrl p_ln");
    if (h1_pre.n < rh) h1_pre.resize(rh, "ctrl h1_pre");
    if (h1_post.n < rh) h1_post.resize(rh, "ctrl h1_post");
    if (z_f32.n < rc) z_f32.resize(rc, "ctrl z_f32");
    if (h_norm_f32.n < rc) h_norm_f32.resize(rc, "ctrl h_norm_f32");
    if (d_z_f32.n < rc) d_z_f32.resize(rc, "ctrl d_z_f32");
    if (d_h1_post.n < rh) d_h1_post.resize(rh, "ctrl d_h1_post");
    if (d_h1_pre.n < rh) d_h1_pre.resize(rh, "ctrl d_h1_pre");
    if (d_h_norm_f32.n < rc) d_h_norm_f32.resize(rc, "ctrl d_h_norm_f32");
  }

  void run_forward_inputs_f32(cudaStream_t stream,
                              const bf16* d_acoustic_bf16,
                              const bf16* d_prefix_bf16,
                              const uint8_t* d_agent_states,
                              int rows,
                              bool zero_acoustic,
                              bool zero_prefix,
                              const float* d_prosody_f32) {
    if (rows <= 0) return;
    set_stream(stream);
    ensure_acts(rows);

    // 1. Parameter-free LN512 on acoustic [rows, 512] and prefix [rows*2, 512]
    ln512_from_bf16_kernel<<<rows, 256, 0, stream>>>(d_acoustic_bf16, a_ln.p, zero_acoustic);
    gpu_check(cudaGetLastError(), "ctrl ln512 acoustic");
    if (cfg.use_emo_branch) {
      ln512_from_bf16_kernel<<<rows * 2, 256, 0, stream>>>(d_prefix_bf16, p_ln.p, zero_prefix);
      gpu_check(cudaGetLastError(), "ctrl ln512 prefix");
    }

    const float alpha = 1.0f;
    const float beta0 = 0.0f;
    const float beta1 = 1.0f;

    // 2. h1_pre[rows, H] = a_ln[rows, 512] @ w1[H, 512]^T
    blas_check(v4_sgemm(blas, kV4OpT, kV4OpN,
                        cfg.hidden_dim, rows, cfg.acoustic_dim,
                        &alpha,
                        params.p + off_w1, cfg.acoustic_dim,
                        a_ln.p, cfg.acoustic_dim,
                        &beta0,
                        h1_pre.p, cfg.hidden_dim),
               "fwd w1");

    const size_t n_h = static_cast<size_t>(rows) * cfg.hidden_dim;
    add_bias_silu_f32_kernel<<<grid_for(n_h), 256, 0, stream>>>(
        h1_pre.p, params.p + off_b1, h1_post.p, n_h, cfg.hidden_dim);
    gpu_check(cudaGetLastError(), "ctrl add_bias_silu");

    // 3. z_f32[rows, C] = h1_post[rows, H] @ w2[C, H]^T
    blas_check(v4_sgemm(blas, kV4OpT, kV4OpN,
                        cfg.model_dim, rows, cfg.hidden_dim,
                        &alpha,
                        params.p + off_w2, cfg.hidden_dim,
                        h1_post.p, cfg.hidden_dim,
                        &beta0,
                        z_f32.p, cfg.model_dim),
               "fwd w2");

    // 4. z_f32 += p_ln[rows, 1024] @ we[C, 1024]^T
    if (cfg.use_emo_branch) {
      blas_check(v4_sgemm(blas, kV4OpT, kV4OpN,
                          cfg.model_dim, rows, cfg.prefix_dim,
                          &alpha,
                          params.p + off_we, cfg.prefix_dim,
                          p_ln.p, cfg.prefix_dim,
                          &beta1,
                          z_f32.p, cfg.model_dim),
                 "fwd we");
    }

    // 4b. z_f32 += prosody[rows, 8] @ wp[C, 8]^T (when enabled and not zero-audio ablated)
    const bool active_prosody = (cfg.use_prosody_branch && len_wp > 0 && d_prosody_f32 != nullptr && !zero_acoustic);
    last_active_prosody = active_prosody;
    if (active_prosody) {
      blas_check(v4_sgemm(blas, kV4OpT, kV4OpN,
                          cfg.model_dim, rows, cfg.prosody_dim,
                          &alpha,
                          params.p + off_wp, cfg.prosody_dim,
                          d_prosody_f32, cfg.prosody_dim,
                          &beta1,
                          z_f32.p, cfg.model_dim),
                 "fwd wp");
    }

    // 5. z_f32 += b2 (+ be) (+ bp when active_prosody) + agent_emb[agent_state]
    const size_t n_c = static_cast<size_t>(rows) * cfg.model_dim;
    add_biases_and_agent_emb_kernel<<<grid_for(n_c), 256, 0, stream>>>(
        z_f32.p,
        params.p + off_b2,
        cfg.use_emo_branch ? (params.p + off_be) : nullptr,
        (active_prosody && len_bp > 0) ? (params.p + off_bp) : nullptr,
        params.p + off_ag,
        d_agent_states,
        rows,
        cfg.model_dim,
        cfg.num_agent_states);
    gpu_check(cudaGetLastError(), "ctrl add_biases_and_agent_emb");
  }
};

CtrlBranchModule::CtrlBranchModule(const CtrlHeadConfig& cfg, uint64_t seed)
    : cfg_(cfg), impl_(std::make_unique<Impl>(cfg, seed)) {}

CtrlBranchModule::~CtrlBranchModule() = default;

size_t CtrlBranchModule::num_parameters() const noexcept { return impl_->total_params; }
float* CtrlBranchModule::param_data() noexcept { return impl_->params.p; }
float* CtrlBranchModule::grad_data() noexcept { return impl_->grads.p; }

float CtrlBranchModule::calibrate_output_rms(cudaStream_t stream,
                                             const bf16* d_acoustic_bf16,
                                             const bf16* d_prefix_bf16,
                                             const uint8_t* d_agent_states,
                                             int rows,
                                             float target_rms,
                                             const float* d_prosody_f32) {
  if (!cfg_.training_mode) {
    throw std::logic_error("CtrlBranchModule::calibrate_output_rms requires training_mode == true");
  }
  if (rows <= 0 || target_rms <= 0.0f) return 1.0f;
  impl_->run_forward_inputs_f32(stream, d_acoustic_bf16, d_prefix_bf16, d_agent_states,
                                rows, false, false, d_prosody_f32);
  const size_t n = static_cast<size_t>(rows) * cfg_.model_dim;
  std::vector<float> hz(n);
  gpu_check(cudaMemcpyAsync(hz.data(), impl_->z_f32.p, n * sizeof(float), cudaMemcpyDeviceToHost, stream),
            "calib copy z");
  gpu_check(cudaStreamSynchronize(stream), "calib sync");

  // Compute channel-centered RMS consistent with `emb_raw_centered_rms`!
  double sum_sq = 0.0;
  for (int r = 0; r < rows; ++r) {
    const float* row = hz.data() + static_cast<size_t>(r) * cfg_.model_dim;
    double mean = 0.0;
    for (int c = 0; c < cfg_.model_dim; ++c) mean += static_cast<double>(row[c]);
    mean /= static_cast<double>(cfg_.model_dim);
    for (int c = 0; c < cfg_.model_dim; ++c) {
      const double d = static_cast<double>(row[c]) - mean;
      sum_sq += d * d;
    }
  }
  const float cur_rms = static_cast<float>(std::sqrt(std::max(sum_sq / static_cast<double>(n), 1e-12)));
  const float scale = target_rms / cur_rms;

  // Scale w2, b2, we, be, wp, bp, agent_emb uniformly so channel-centered z scales cleanly by `scale`
  auto do_scale = [&](size_t off, size_t len) {
    if (len == 0) return;
    scale_f32_k<<<grid_for(len), 256, 0, stream>>>(impl_->params.p + off, scale, len);
    gpu_check(cudaGetLastError(), "ctrl calib scale");
  };
  do_scale(impl_->off_w2, impl_->len_w2);
  do_scale(impl_->off_b2, impl_->len_b2);
  if (cfg_.use_emo_branch) {
    do_scale(impl_->off_we, impl_->len_we);
    do_scale(impl_->off_be, impl_->len_be);
  }
  do_scale(impl_->off_wp, impl_->len_wp);
  do_scale(impl_->off_bp, impl_->len_bp);
  do_scale(impl_->off_ag, impl_->len_ag);
  gpu_check(cudaStreamSynchronize(stream), "calib scale sync");
  return scale;
}

void CtrlBranchModule::forward_inputs_bf16(cudaStream_t stream,
                                           const bf16* d_acoustic_bf16,
                                           const bf16* d_prefix_bf16,
                                           const uint8_t* d_agent_states,
                                           int rows,
                                           bf16* d_z_bf16,
                                           bool zero_acoustic,
                                           bool zero_prefix,
                                           const float* d_prosody_f32) {
  if (!cfg_.training_mode) {
    throw std::logic_error("CtrlBranchModule::forward_inputs_bf16 requires training_mode == true");
  }
  if (rows <= 0) return;
  impl_->run_forward_inputs_f32(stream, d_acoustic_bf16, d_prefix_bf16, d_agent_states,
                                rows, zero_acoustic, zero_prefix, d_prosody_f32);
  const size_t n = static_cast<size_t>(rows) * cfg_.model_dim;
  cast_f32_to_bf16_k<<<grid_for(n), 256, 0, stream>>>(impl_->z_f32.p, d_z_bf16, n);
  gpu_check(cudaGetLastError(), "ctrl cast_f32_to_bf16");
}

void CtrlBranchModule::forward_inputs_f16(cudaStream_t stream,
                                          const bf16* d_acoustic_bf16,
                                          const bf16* d_prefix_bf16,
                                          const uint8_t* d_agent_states,
                                          int rows,
                                          half* d_z_f16,
                                          bool zero_acoustic,
                                          bool zero_prefix,
                                          const float* d_prosody_f32) {
  if (rows <= 0) return;
  if (!cfg_.training_mode) {
    impl_->ensure_acts(rows);
    ln512_bf16_to_bf16_kernel<<<rows, 256, 0, stream>>>(d_acoustic_bf16, impl_->a_ln_bf16.p, zero_acoustic);
    gpu_check(cudaGetLastError(), "ctrl inf ln512 acoustic");
    rwkv7_v3a_linear_bf16_orig_launch(
        stream, rows, cfg_.acoustic_dim, cfg_.hidden_dim,
        impl_->a_ln_bf16.p, impl_->w1_bf16.p, impl_->h1_bf16.p);
    gpu_check(cudaGetLastError(), "ctrl inf w1");
    const size_t n_h = static_cast<size_t>(rows) * cfg_.hidden_dim;
    ctrl_add_bias_silu_bf16_inplace_kernel<<<grid_for(n_h), 256, 0, stream>>>(
        impl_->h1_bf16.p, impl_->b1_f32.p, n_h, cfg_.hidden_dim);
    gpu_check(cudaGetLastError(), "ctrl inf silu");
    rwkv7_v3a_linear_bf16_orig_launch(
        stream, rows, cfg_.hidden_dim, cfg_.model_dim,
        impl_->h1_bf16.p, impl_->w2_bf16.p, impl_->z_ac_bf16.p);
    gpu_check(cudaGetLastError(), "ctrl inf w2");

    const bf16* z_em_ptr = nullptr;
    if (cfg_.use_emo_branch) {
      ln512_bf16_to_bf16_kernel<<<rows * 2, 256, 0, stream>>>(d_prefix_bf16, impl_->p_ln_bf16.p, zero_prefix);
      gpu_check(cudaGetLastError(), "ctrl inf ln512 prefix");
      rwkv7_v3a_linear_bf16_orig_launch(
          stream, rows, cfg_.prefix_dim, cfg_.model_dim,
          impl_->p_ln_bf16.p, impl_->we_bf16.p, impl_->z_em_bf16.p);
      gpu_check(cudaGetLastError(), "ctrl inf we");
      z_em_ptr = impl_->z_em_bf16.p;
    }
    const bool active_prosody =
        (cfg_.use_prosody_branch && impl_->len_wp > 0 && d_prosody_f32 != nullptr && !zero_acoustic);
    impl_->last_active_prosody = active_prosody;
    const size_t n_c = static_cast<size_t>(rows) * cfg_.model_dim;
    ctrl_finalize_inputs_f16_kernel<<<grid_for(n_c), 256, 0, stream>>>(
        impl_->z_ac_bf16.p,
        z_em_ptr,
        active_prosody ? impl_->wp_f32.p : nullptr,
        active_prosody ? d_prosody_f32 : nullptr,
        impl_->b2_f32.p,
        cfg_.use_emo_branch ? impl_->be_f32.p : nullptr,
        (active_prosody && impl_->len_bp > 0) ? impl_->bp_f32.p : nullptr,
        impl_->ag_f32.p,
        d_agent_states,
        d_z_f16,
        rows,
        cfg_.model_dim,
        cfg_.prosody_dim,
        cfg_.num_agent_states);
    gpu_check(cudaGetLastError(), "ctrl finalize_inputs_f16");
    return;
  }
  impl_->run_forward_inputs_f32(stream, d_acoustic_bf16, d_prefix_bf16, d_agent_states,
                                rows, zero_acoustic, zero_prefix, d_prosody_f32);
  const size_t n = static_cast<size_t>(rows) * cfg_.model_dim;
  cast_f32_to_f16_k<<<grid_for(n), 256, 0, stream>>>(impl_->z_f32.p, d_z_f16, n);
  gpu_check(cudaGetLastError(), "ctrl cast_f32_to_f16");
}

void CtrlBranchModule::forward_head_from_bf16(cudaStream_t stream,
                                              const bf16* d_h_norm_bf16,
                                              int rows,
                                              float* d_logits_f32) {
  if (!cfg_.training_mode) {
    throw std::logic_error("CtrlBranchModule::forward_head_from_bf16 requires training_mode == true");
  }
  if (rows <= 0) return;
  impl_->set_stream(stream);
  impl_->ensure_acts(rows);
  const size_t n_c = static_cast<size_t>(rows) * cfg_.model_dim;
  cast_bf16_to_f32_k<<<grid_for(n_c), 256, 0, stream>>>(d_h_norm_bf16, impl_->h_norm_f32.p, n_c);
  gpu_check(cudaGetLastError(), "ctrl cast_bf16_to_f32");
  const float alpha = 1.0f, beta0 = 0.0f;
  blas_check(v4_sgemm(impl_->blas, kV4OpT, kV4OpN,
                      cfg_.num_classes, rows, cfg_.model_dim,
                      &alpha,
                      impl_->params.p + impl_->off_hw, cfg_.model_dim,
                      impl_->h_norm_f32.p, cfg_.model_dim,
                      &beta0,
                      d_logits_f32, cfg_.num_classes),
             "fwd head");
  const size_t n_l = static_cast<size_t>(rows) * cfg_.num_classes;
  add_bias_rows_f32_kernel<<<grid_for(n_l), 256, 0, stream>>>(
      d_logits_f32, impl_->params.p + impl_->off_hb, rows, cfg_.num_classes);
  gpu_check(cudaGetLastError(), "ctrl add_bias_rows");
}

void CtrlBranchModule::forward_head_from_f16(cudaStream_t stream,
                                             const half* d_h_norm_f16,
                                             int rows,
                                             float* d_logits_f32) {
  if (rows <= 0) return;
  if (!cfg_.training_mode) {
    const dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(cfg_.num_classes));
    ctrl_head_dot_f16_kernel<<<grid, 256, 0, stream>>>(
        d_h_norm_f16, impl_->hw_f32.p, impl_->hb_f32.p, d_logits_f32,
        rows, cfg_.model_dim, cfg_.num_classes);
    gpu_check(cudaGetLastError(), "ctrl_head_dot_f16");
    return;
  }
  impl_->set_stream(stream);
  impl_->ensure_acts(rows);
  const size_t n_c = static_cast<size_t>(rows) * cfg_.model_dim;
  cast_f16_to_f32_k<<<grid_for(n_c), 256, 0, stream>>>(d_h_norm_f16, impl_->h_norm_f32.p, n_c);
  gpu_check(cudaGetLastError(), "ctrl cast_f16_to_f32");
  const float alpha = 1.0f, beta0 = 0.0f;
  blas_check(v4_sgemm(impl_->blas, kV4OpT, kV4OpN,
                      cfg_.num_classes, rows, cfg_.model_dim,
                      &alpha,
                      impl_->params.p + impl_->off_hw, cfg_.model_dim,
                      impl_->h_norm_f32.p, cfg_.model_dim,
                      &beta0,
                      d_logits_f32, cfg_.num_classes),
             "fwd head f16");
  const size_t n_l = static_cast<size_t>(rows) * cfg_.num_classes;
  add_bias_rows_f32_kernel<<<grid_for(n_l), 256, 0, stream>>>(
      d_logits_f32, impl_->params.p + impl_->off_hb, rows, cfg_.num_classes);
  gpu_check(cudaGetLastError(), "ctrl add_bias_rows f16");
}

void CtrlBranchModule::weighted_ce5_forward_backward(cudaStream_t stream,
                                                     const float* d_logits_f32,
                                                     const int8_t* d_labels,
                                                     const float* d_weights,
                                                     int rows,
                                                     float inv_weight_normalizer,
                                                     float* d_loss_sum_out,
                                                     float* d_dlogits_f32,
                                                     const uint8_t* d_flags,
                                                     const CtrlLossConfig& loss_cfg) {
  if (!cfg_.training_mode) {
    throw std::logic_error("CtrlBranchModule::weighted_ce5_forward_backward requires training_mode == true");
  }
  if (d_loss_sum_out) {
    gpu_check(cudaMemsetAsync(d_loss_sum_out, 0, sizeof(float), stream), "zero ce5 loss");
  }
  if (rows <= 0) return;
  weighted_ce5_f32_kernel<<<grid_for(static_cast<size_t>(rows)), 256, 0, stream>>>(
      d_logits_f32, d_labels, d_weights, d_flags, rows, cfg_.num_classes,
      inv_weight_normalizer,
      loss_cfg.logit_adj[0], loss_cfg.logit_adj[1], loss_cfg.logit_adj[2],
      loss_cfg.logit_adj[3], loss_cfg.logit_adj[4],
      loss_cfg.asym_tc_penalty, loss_cfg.hard_pause_boost,
      d_loss_sum_out, d_dlogits_f32);
  gpu_check(cudaGetLastError(), "weighted_ce5_f32");
}

void CtrlBranchModule::backward_head_to_bf16(cudaStream_t stream,
                                             const float* d_dlogits_f32,
                                             const bf16* d_h_norm_bf16,
                                             int rows,
                                             bf16* d_dh_norm_bf16) {
  if (!cfg_.training_mode) {
    throw std::logic_error("CtrlBranchModule::backward_head_to_bf16 requires training_mode == true");
  }
  if (rows <= 0) return;
  impl_->set_stream(stream);
  impl_->ensure_acts(rows);
  const size_t n_c = static_cast<size_t>(rows) * cfg_.model_dim;
  cast_bf16_to_f32_k<<<grid_for(n_c), 256, 0, stream>>>(d_h_norm_bf16, impl_->h_norm_f32.p, n_c);
  gpu_check(cudaGetLastError(), "ctrl bwd cast h_norm");

  const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
  // g_head_w[5, C] += d_logits[rows, 5]^T @ h_norm[rows, C]
  blas_check(v4_sgemm(impl_->blas, kV4OpN, kV4OpT,
                      cfg_.model_dim, cfg_.num_classes, rows,
                      &alpha,
                      impl_->h_norm_f32.p, cfg_.model_dim,
                      d_dlogits_f32, cfg_.num_classes,
                      &beta1,
                      impl_->grads.p + impl_->off_hw, cfg_.model_dim),
             "bwd head_w");
  reduce_cols_sum_f32_kernel<<<grid_for(static_cast<size_t>(cfg_.num_classes)), 256, 0, stream>>>(
      d_dlogits_f32, impl_->grads.p + impl_->off_hb, rows, cfg_.num_classes);
  gpu_check(cudaGetLastError(), "ctrl bwd head_b");

  // d_h_norm_f32[rows, C] = d_logits[rows, 5] @ head_w[5, C]
  blas_check(v4_sgemm(impl_->blas, kV4OpN, kV4OpN,
                      cfg_.model_dim, rows, cfg_.num_classes,
                      &alpha,
                      impl_->params.p + impl_->off_hw, cfg_.model_dim,
                      d_dlogits_f32, cfg_.num_classes,
                      &beta0,
                      impl_->d_h_norm_f32.p, cfg_.model_dim),
             "bwd d_h_norm");

  cast_f32_to_bf16_k<<<grid_for(n_c), 256, 0, stream>>>(impl_->d_h_norm_f32.p, d_dh_norm_bf16, n_c);
  gpu_check(cudaGetLastError(), "ctrl bwd cast dh_norm");
}

void CtrlBranchModule::backward_inputs_from_bf16(cudaStream_t stream,
                                                 const bf16* d_dz_bf16,
                                                 const uint8_t* d_agent_states,
                                                 int rows,
                                                 const float* d_prosody_f32) {
  if (!cfg_.training_mode) {
    throw std::logic_error("CtrlBranchModule::backward_inputs_from_bf16 requires training_mode == true");
  }
  if (rows <= 0) return;
  impl_->set_stream(stream);
  impl_->ensure_acts(rows);
  const size_t n_c = static_cast<size_t>(rows) * cfg_.model_dim;
  const size_t n_h = static_cast<size_t>(rows) * cfg_.hidden_dim;
  cast_bf16_to_f32_k<<<grid_for(n_c), 256, 0, stream>>>(d_dz_bf16, impl_->d_z_f32.p, n_c);
  gpu_check(cudaGetLastError(), "ctrl bwd cast dz");

  const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;

  // 1. b2, be, bp, agent_emb gradients
  reduce_cols_sum_f32_kernel<<<grid_for(static_cast<size_t>(cfg_.model_dim)), 256, 0, stream>>>(
      impl_->d_z_f32.p, impl_->grads.p + impl_->off_b2, rows, cfg_.model_dim);
  gpu_check(cudaGetLastError(), "ctrl bwd b2");
  if (cfg_.use_emo_branch) {
    reduce_cols_sum_f32_kernel<<<grid_for(static_cast<size_t>(cfg_.model_dim)), 256, 0, stream>>>(
        impl_->d_z_f32.p, impl_->grads.p + impl_->off_be, rows, cfg_.model_dim);
    gpu_check(cudaGetLastError(), "ctrl bwd be");
    // g_we[C, 1024] += d_z[rows, C]^T @ p_ln[rows, 1024]
    blas_check(v4_sgemm(impl_->blas, kV4OpN, kV4OpT,
                        cfg_.prefix_dim, cfg_.model_dim, rows,
                        &alpha,
                        impl_->p_ln.p, cfg_.prefix_dim,
                        impl_->d_z_f32.p, cfg_.model_dim,
                        &beta1,
                        impl_->grads.p + impl_->off_we, cfg_.prefix_dim),
               "bwd we");
  }
  if (impl_->last_active_prosody && cfg_.use_prosody_branch && impl_->len_wp > 0 && d_prosody_f32 != nullptr) {
    reduce_cols_sum_f32_kernel<<<grid_for(static_cast<size_t>(cfg_.model_dim)), 256, 0, stream>>>(
        impl_->d_z_f32.p, impl_->grads.p + impl_->off_bp, rows, cfg_.model_dim);
    gpu_check(cudaGetLastError(), "ctrl bwd bp");
    // g_wp[C, 8] += d_z[rows, C]^T @ prosody[rows, 8]
    blas_check(v4_sgemm(impl_->blas, kV4OpN, kV4OpT,
                        cfg_.prosody_dim, cfg_.model_dim, rows,
                        &alpha,
                        d_prosody_f32, cfg_.prosody_dim,
                        impl_->d_z_f32.p, cfg_.model_dim,
                        &beta1,
                        impl_->grads.p + impl_->off_wp, cfg_.prosody_dim),
               "bwd wp");
  }
  scatter_add_agent_grad_f32_kernel<<<grid_for(static_cast<size_t>(cfg_.model_dim)), 256, 0, stream>>>(
      impl_->d_z_f32.p, d_agent_states, impl_->grads.p + impl_->off_ag,
      rows, cfg_.model_dim, cfg_.num_agent_states);
  gpu_check(cudaGetLastError(), "ctrl bwd agent_emb");

  // 2. g_w2[C, H] += d_z[rows, C]^T @ h1_post[rows, H]
  blas_check(v4_sgemm(impl_->blas, kV4OpN, kV4OpT,
                      cfg_.hidden_dim, cfg_.model_dim, rows,
                      &alpha,
                      impl_->h1_post.p, cfg_.hidden_dim,
                      impl_->d_z_f32.p, cfg_.model_dim,
                      &beta1,
                      impl_->grads.p + impl_->off_w2, cfg_.hidden_dim),
             "bwd w2");

  // 3. d_h1_post[rows, H] = d_z[rows, C] @ w2[C, H]
  blas_check(v4_sgemm(impl_->blas, kV4OpN, kV4OpN,
                      cfg_.hidden_dim, rows, cfg_.model_dim,
                      &alpha,
                      impl_->params.p + impl_->off_w2, cfg_.hidden_dim,
                      impl_->d_z_f32.p, cfg_.model_dim,
                      &beta0,
                      impl_->d_h1_post.p, cfg_.hidden_dim),
             "bwd d_h1_post");

  // 4. d_h1_pre = d_h1_post * dSiLU(h1_pre)
  silu_backward_f32_kernel<<<grid_for(n_h), 256, 0, stream>>>(
      impl_->h1_pre.p, impl_->d_h1_post.p, impl_->d_h1_pre.p, n_h);
  gpu_check(cudaGetLastError(), "ctrl bwd silu");

  // 5. g_b1 & g_w1[H, 512] += d_h1_pre[rows, H]^T @ a_ln[rows, 512]
  reduce_cols_sum_f32_kernel<<<grid_for(static_cast<size_t>(cfg_.hidden_dim)), 256, 0, stream>>>(
      impl_->d_h1_pre.p, impl_->grads.p + impl_->off_b1, rows, cfg_.hidden_dim);
  gpu_check(cudaGetLastError(), "ctrl bwd b1");
  blas_check(v4_sgemm(impl_->blas, kV4OpN, kV4OpT,
                      cfg_.acoustic_dim, cfg_.hidden_dim, rows,
                      &alpha,
                      impl_->a_ln.p, cfg_.acoustic_dim,
                      impl_->d_h1_pre.p, cfg_.hidden_dim,
                      &beta1,
                      impl_->grads.p + impl_->off_w1, cfg_.acoustic_dim),
             "bwd w1");
}

void CtrlBranchModule::zero_grad(cudaStream_t stream) {
  if (!cfg_.training_mode) {
    throw std::logic_error("CtrlBranchModule::zero_grad requires training_mode == true");
  }
  gpu_check(cudaMemsetAsync(impl_->grads.p, 0, impl_->total_params * sizeof(float), stream),
            "ctrl zero_grad");
}

std::pair<float, bool> CtrlBranchModule::compute_grad_norm(cudaStream_t stream) {
  if (!cfg_.training_mode) {
    throw std::logic_error("CtrlBranchModule::compute_grad_norm requires training_mode == true");
  }
  gradient_norm_and_check_f32(stream, impl_->grads.p, impl_->total_params,
                              impl_->d_norm_sq.p, impl_->d_bad_flag.p);
  double h_norm_sq = 0.0;
  int h_bad = 0;
  gpu_check(cudaMemcpyAsync(&h_norm_sq, impl_->d_norm_sq.p, sizeof(double), cudaMemcpyDeviceToHost, stream),
            "ctrl copy norm");
  gpu_check(cudaMemcpyAsync(&h_bad, impl_->d_bad_flag.p, sizeof(int), cudaMemcpyDeviceToHost, stream),
            "ctrl copy bad");
  gpu_check(cudaStreamSynchronize(stream), "ctrl sync grad check");

  const float norm = static_cast<float>(std::sqrt(std::max(0.0, h_norm_sq)));
  const bool finite_ok = (h_bad == 0) && std::isfinite(h_norm_sq) && std::isfinite(norm);
  return {norm, finite_ok};
}

void CtrlBranchModule::scale_grad(cudaStream_t stream, float scale) {
  if (!cfg_.training_mode) {
    throw std::logic_error("CtrlBranchModule::scale_grad requires training_mode == true");
  }
  scale_f32_buffer_gpu(stream, impl_->grads.p, impl_->total_params, scale);
}

std::pair<float, bool> CtrlBranchModule::clip_and_adamw_step(cudaStream_t stream,
                                                             uint64_t step,
                                                             float lr,
                                                             float weight_decay,
                                                             float max_grad_norm) {
  if (!cfg_.training_mode) {
    throw std::logic_error("CtrlBranchModule::clip_and_adamw_step requires training_mode == true");
  }
  const auto [norm, finite_ok] = compute_grad_norm(stream);
  if (!finite_ok) {
    zero_grad(stream);
    return {norm, false};
  }
  float gscale = 1.0f;
  if (max_grad_norm > 0.0f && norm > max_grad_norm) {
    gscale = max_grad_norm / norm;
  }
  AdamConfig cfg{};
  cfg.learning_rate = lr;
  cfg.beta1 = 0.9f;
  cfg.beta2 = 0.999f;
  cfg.epsilon = 1.0e-8f;
  cfg.weight_decay = weight_decay;
  cfg.grad_scale = gscale;
  adam_update_state_f32(stream, impl_->params.p, impl_->grads.p, impl_->m1.p, impl_->m2.p,
                        impl_->total_params, step, cfg, /*zero_gradient=*/true);
  gpu_check(cudaGetLastError(), "ctrl adam_update_state_f32");
  return {norm, true};
}

void CtrlBranchModule::save_pth(const std::string& path, const std::string& base_fingerprint) const {
  if (!cfg_.training_mode) {
    throw std::logic_error("CtrlBranchModule::save_pth requires training_mode == true");
  }
  gpu_check(cudaDeviceSynchronize(), "save_pth sync");
  std::vector<float> h_params(impl_->total_params);
  gpu_check(cudaMemcpy(h_params.data(), impl_->params.p, impl_->total_params * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "ctrl save copy");

  auto make_f32 = [&](const std::string& name, std::vector<int> shape, size_t off, size_t len) {
    llm_infer::WriteTensor t;
    t.name = name;
    t.shape = std::move(shape);
    t.fp16 = false;
    t.bf16 = false;
    t.data.resize(len * sizeof(float));
    std::memcpy(t.data.data(), h_params.data() + off, len * sizeof(float));
    return t;
  };

  std::vector<llm_infer::WriteTensor> tensors;
  tensors.push_back(make_f32("ctrl.audio_adapter.w1", {cfg_.hidden_dim, cfg_.acoustic_dim}, impl_->off_w1, impl_->len_w1));
  tensors.push_back(make_f32("ctrl.audio_adapter.b1", {cfg_.hidden_dim}, impl_->off_b1, impl_->len_b1));
  tensors.push_back(make_f32("ctrl.audio_adapter.w2", {cfg_.model_dim, cfg_.hidden_dim}, impl_->off_w2, impl_->len_w2));
  tensors.push_back(make_f32("ctrl.audio_adapter.b2", {cfg_.model_dim}, impl_->off_b2, impl_->len_b2));
  if (cfg_.use_emo_branch) {
    tensors.push_back(make_f32("ctrl.emo_evt_proj.weight", {cfg_.model_dim, cfg_.prefix_dim}, impl_->off_we, impl_->len_we));
    tensors.push_back(make_f32("ctrl.emo_evt_proj.bias", {cfg_.model_dim}, impl_->off_be, impl_->len_be));
  }
  tensors.push_back(make_f32("ctrl.agent_state_emb", {cfg_.num_agent_states, cfg_.model_dim}, impl_->off_ag, impl_->len_ag));
  tensors.push_back(make_f32("ctrl.turn_head.weight", {cfg_.num_classes, cfg_.model_dim}, impl_->off_hw, impl_->len_hw));
  tensors.push_back(make_f32("ctrl.turn_head.bias", {cfg_.num_classes}, impl_->off_hb, impl_->len_hb));
  const bool has_prosody = (cfg_.use_prosody_branch && impl_->len_wp > 0);
  if (has_prosody) {
    tensors.push_back(make_f32("ctrl.prosody_proj.weight", {cfg_.model_dim, cfg_.prosody_dim}, impl_->off_wp, impl_->len_wp));
    tensors.push_back(make_f32("ctrl.prosody_proj.bias", {cfg_.model_dim}, impl_->off_bp, impl_->len_bp));
  }

  Json::Value meta(Json::objectValue);
  meta["format"] = "rwkv_duplex_v4_ctrl";
  if (!base_fingerprint.empty()) {
    meta["base_sha256"] = base_fingerprint;
  }
  meta["use_emo_branch"] = cfg_.use_emo_branch;
  meta["use_prosody_branch"] = has_prosody;
  meta["num_agent_states"] = cfg_.num_agent_states;
  meta["hidden_dim"] = cfg_.hidden_dim;
  meta["model_dim"] = cfg_.model_dim;
  meta["num_classes"] = cfg_.num_classes;
  Json::StreamWriterBuilder wb;
  wb["indentation"] = "";
  const std::string manifest = Json::writeString(wb, meta);
  llm_infer::write_pth(path, tensors, manifest, "archive/v4_ctrl.json");
}

CtrlHeadConfig CtrlBranchModule::peek_pth_config(const std::string& path) {
  auto arch_res = llm_infer::PthArchive::open(path, false);
  if (!arch_res.ok()) {
    throw std::runtime_error("CtrlBranchModule::peek_pth_config failed: " + arch_res.status().message());
  }
  auto recs_res = llm_infer::parse_pth_tensor_records(arch_res.value());
  if (!recs_res.ok()) {
    throw std::runtime_error("CtrlBranchModule::peek_pth_config parse failed: " + recs_res.status().message());
  }
  CtrlHeadConfig cfg{};
  bool has_emo_tensor = false;
  bool has_prosody_tensor = false;
  int ag_rows_from_tensor = 0;
  for (const auto& r : recs_res.value()) {
    if (r.name == "ctrl.audio_adapter.w1" && r.shape.size() == 2) {
      cfg.hidden_dim = static_cast<int>(r.shape[0]);
      cfg.acoustic_dim = static_cast<int>(r.shape[1]);
    } else if (r.name == "ctrl.audio_adapter.w2" && r.shape.size() == 2) {
      cfg.model_dim = static_cast<int>(r.shape[0]);
      cfg.hidden_dim = static_cast<int>(r.shape[1]);
    } else if (r.name == "ctrl.emo_evt_proj.weight" && r.shape.size() == 2) {
      has_emo_tensor = true;
      cfg.prefix_dim = static_cast<int>(r.shape[1]);
    } else if (r.name == "ctrl.prosody_proj.weight" && r.shape.size() == 2) {
      has_prosody_tensor = true;
      cfg.prosody_dim = static_cast<int>(r.shape[1]);
    } else if (r.name == "ctrl.agent_state_emb" && r.shape.size() == 2 && r.shape[0] > 0) {
      ag_rows_from_tensor = static_cast<int>(r.shape[0]);
    } else if (r.name == "ctrl.turn_head.weight" && r.shape.size() == 2) {
      cfg.num_classes = static_cast<int>(r.shape[0]);
    }
  }
  cfg.use_emo_branch = has_emo_tensor;
  cfg.use_prosody_branch = has_prosody_tensor;
  if (ag_rows_from_tensor > 0) {
    cfg.num_agent_states = ag_rows_from_tensor;
  }

  if (const auto* ent = arch_res.value().find_entry("archive/v4_ctrl.json")) {
    auto bytes_res = arch_res.value().read_stored_entry(*ent);
    if (bytes_res.ok() && !bytes_res.value().empty()) {
      Json::CharReaderBuilder rb;
      Json::Value meta;
      std::string errs;
      std::istringstream iss(std::string(
          reinterpret_cast<const char*>(bytes_res.value().data()), bytes_res.value().size()));
      if (Json::parseFromStream(rb, iss, &meta, &errs) && meta.isObject()) {
        if (meta.isMember("use_emo_branch") && meta["use_emo_branch"].isBool()) {
          cfg.use_emo_branch = meta["use_emo_branch"].asBool() && has_emo_tensor;
        }
        if (meta.isMember("use_prosody_branch") && meta["use_prosody_branch"].isBool()) {
          cfg.use_prosody_branch = meta["use_prosody_branch"].asBool() && has_prosody_tensor;
        }
        if (meta.isMember("num_agent_states") && meta["num_agent_states"].isInt()) {
          const int nag = meta["num_agent_states"].asInt();
          if (nag >= 1 && nag <= 8) cfg.num_agent_states = nag;
        }
      }
    }
  }
  return cfg;
}

void CtrlBranchModule::load_pth(const std::string& path) {
  auto arch_res = llm_infer::PthArchive::open(path, false);
  if (!arch_res.ok()) throw std::runtime_error("CtrlBranchModule::load_pth failed: " + arch_res.status().message());
  auto recs_res = llm_infer::parse_pth_tensor_records(arch_res.value());
  if (!recs_res.ok()) throw std::runtime_error("CtrlBranchModule::load_pth parse failed: " + recs_res.status().message());
  std::map<std::string, llm_infer::TensorRecord> rec_map;
  for (const auto& r : recs_res.value()) rec_map[r.name] = r;

  bool file_use_emo = (rec_map.count("ctrl.emo_evt_proj.weight") > 0 &&
                       rec_map.count("ctrl.emo_evt_proj.bias") > 0);
  bool file_use_prosody = (rec_map.count("ctrl.prosody_proj.weight") > 0 &&
                           rec_map.count("ctrl.prosody_proj.bias") > 0);
  if (const auto* ent = arch_res.value().find_entry("archive/v4_ctrl.json")) {
    auto bytes_res = arch_res.value().read_stored_entry(*ent);
    if (bytes_res.ok() && !bytes_res.value().empty()) {
      Json::CharReaderBuilder rb;
      Json::Value meta;
      std::string errs;
      std::istringstream iss(std::string(
          reinterpret_cast<const char*>(bytes_res.value().data()), bytes_res.value().size()));
      if (Json::parseFromStream(rb, iss, &meta, &errs) && meta.isObject()) {
        if (meta.isMember("use_emo_branch") && meta["use_emo_branch"].isBool() &&
            !meta["use_emo_branch"].asBool()) {
          file_use_emo = false;
        }
        if (meta.isMember("use_prosody_branch") && meta["use_prosody_branch"].isBool() &&
            !meta["use_prosody_branch"].asBool()) {
          file_use_prosody = false;
        }
      }
    }
  }

  std::vector<float> h_params(impl_->total_params, 0.0f);
  auto load_slice = [&](const std::string& name, size_t off, size_t len, bool allow_prefix = false) {
    auto it = rec_map.find(name);
    if (it == rec_map.end()) throw std::runtime_error("Missing tensor in ctrl .pth: " + name);
    auto td = llm_infer::load_tensor_as_float(arch_res.value(), it->second);
    if (!td.ok() || (!allow_prefix && td.value().values.size() != len) ||
        (allow_prefix && td.value().values.size() > len)) {
      throw std::runtime_error("Bad tensor shape/load in ctrl .pth: " + name);
    }
    std::memcpy(h_params.data() + off, td.value().values.data(), td.value().values.size() * sizeof(float));
  };
  load_slice("ctrl.audio_adapter.w1", impl_->off_w1, impl_->len_w1);
  load_slice("ctrl.audio_adapter.b1", impl_->off_b1, impl_->len_b1);
  load_slice("ctrl.audio_adapter.w2", impl_->off_w2, impl_->len_w2);
  load_slice("ctrl.audio_adapter.b2", impl_->off_b2, impl_->len_b2);
  // Never load random untrained `emo_evt_proj` weights when `use_emo_branch` was disabled!
  if (cfg_.use_emo_branch && file_use_emo) {
    load_slice("ctrl.emo_evt_proj.weight", impl_->off_we, impl_->len_we);
    load_slice("ctrl.emo_evt_proj.bias", impl_->off_be, impl_->len_be);
  }
  load_slice("ctrl.agent_state_emb", impl_->off_ag, impl_->len_ag, /*allow_prefix=*/true);
  {
    auto it = rec_map.find("ctrl.agent_state_emb");
    if (it != rec_map.end()) {
      auto td = llm_infer::load_tensor_as_float(arch_res.value(), it->second);
      const size_t C_sz = static_cast<size_t>(cfg_.model_dim);
      if (td.ok() && td.value().values.size() == 3 * C_sz && cfg_.num_agent_states >= 5) {
        // Backward-compat: map v1 3-state embeddings to v2 5-state (LATE <- SPEAKING, POST_BARGE <- SILENT)
        std::memcpy(h_params.data() + impl_->off_ag + 3 * C_sz,
                    h_params.data() + impl_->off_ag + 1 * C_sz, C_sz * sizeof(float));
        std::memcpy(h_params.data() + impl_->off_ag + 4 * C_sz,
                    h_params.data() + impl_->off_ag + 0 * C_sz, C_sz * sizeof(float));
      }
    }
  }
  load_slice("ctrl.turn_head.weight", impl_->off_hw, impl_->len_hw);
  load_slice("ctrl.turn_head.bias", impl_->off_hb, impl_->len_hb);
  if (cfg_.use_prosody_branch && impl_->len_wp > 0 && file_use_prosody) {
    load_slice("ctrl.prosody_proj.weight", impl_->off_wp, impl_->len_wp);
    load_slice("ctrl.prosody_proj.bias", impl_->off_bp, impl_->len_bp);
  }

  gpu_check(cudaDeviceSynchronize(), "ctrl load_pth pre-sync");
  if (!cfg_.training_mode) {
    auto upload_bf16 = [&](DeviceBuffer<bf16>& dst, size_t off, size_t len, const char* nm) {
      std::vector<bf16> b(len);
      for (size_t i = 0; i < len; ++i) b[i] = to_bf16(h_params[off + i]);
      gpu_check(cudaMemcpy(dst.p, b.data(), len * sizeof(bf16), cudaMemcpyHostToDevice), nm);
    };
    auto upload_f32 = [&](DeviceBuffer<float>& dst, size_t off, size_t len, const char* nm) {
      gpu_check(cudaMemcpy(dst.p, h_params.data() + off, len * sizeof(float), cudaMemcpyHostToDevice), nm);
    };
    upload_bf16(impl_->w1_bf16, impl_->off_w1, impl_->len_w1, "ctrl load w1_bf16");
    upload_f32(impl_->b1_f32, impl_->off_b1, impl_->len_b1, "ctrl load b1_f32");
    upload_bf16(impl_->w2_bf16, impl_->off_w2, impl_->len_w2, "ctrl load w2_bf16");
    upload_f32(impl_->b2_f32, impl_->off_b2, impl_->len_b2, "ctrl load b2_f32");
    if (cfg_.use_emo_branch) {
      upload_bf16(impl_->we_bf16, impl_->off_we, impl_->len_we, "ctrl load we_bf16");
      upload_f32(impl_->be_f32, impl_->off_be, impl_->len_be, "ctrl load be_f32");
    }
    upload_f32(impl_->ag_f32, impl_->off_ag, impl_->len_ag, "ctrl load ag_f32");
    upload_f32(impl_->hw_f32, impl_->off_hw, impl_->len_hw, "ctrl load hw_f32");
    upload_f32(impl_->hb_f32, impl_->off_hb, impl_->len_hb, "ctrl load hb_f32");
    if (impl_->len_wp > 0) {
      upload_f32(impl_->wp_f32, impl_->off_wp, impl_->len_wp, "ctrl load wp_f32");
      upload_f32(impl_->bp_f32, impl_->off_bp, impl_->len_bp, "ctrl load bp_f32");
    }
    gpu_check(cudaDeviceSynchronize(), "ctrl load_pth post-sync");
    return;
  }

  gpu_check(cudaMemcpy(impl_->params.p, h_params.data(), impl_->total_params * sizeof(float),
                       cudaMemcpyHostToDevice),
            "ctrl load upload");
  gpu_check(cudaDeviceSynchronize(), "ctrl load_pth post-sync");
}

}  // namespace v4
