#include "thinker/content_audio_ops.hpp"

#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/training.hpp"
#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/io/pth_writer.hpp"

#ifdef RWKV_USE_HIP
#include <hipblas/hipblas.h>
using v4CBlasHandle = hipblasHandle_t;
constexpr auto kV4CBlasOk = HIPBLAS_STATUS_SUCCESS;
constexpr auto kV4COpN = HIPBLAS_OP_N;
constexpr auto kV4COpT = HIPBLAS_OP_T;
inline hipblasStatus_t v4c_blas_create(v4CBlasHandle* h) { return hipblasCreate(h); }
inline void v4c_blas_destroy(v4CBlasHandle h) { hipblasDestroy(h); }
inline hipblasStatus_t v4c_blas_set_stream(v4CBlasHandle h, cudaStream_t s) { return hipblasSetStream(h, s); }
inline hipblasStatus_t v4c_sgemm(v4CBlasHandle h, hipblasOperation_t ta, hipblasOperation_t tb,
                                 int m, int n, int k, const float* alpha,
                                 const float* a, int lda, const float* b, int ldb,
                                 const float* beta, float* c, int ldc) {
  return hipblasSgemm(h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
#else
#include <cublas_v2.h>
using v4CBlasHandle = cublasHandle_t;
constexpr auto kV4CBlasOk = CUBLAS_STATUS_SUCCESS;
constexpr auto kV4COpN = CUBLAS_OP_N;
constexpr auto kV4COpT = CUBLAS_OP_T;
inline cublasStatus_t v4c_blas_create(v4CBlasHandle* h) { return cublasCreate(h); }
inline void v4c_blas_destroy(v4CBlasHandle h) { cublasDestroy(h); }
inline cublasStatus_t v4c_blas_set_stream(v4CBlasHandle h, cudaStream_t s) { return cublasSetStream(h, s); }
inline cublasStatus_t v4c_sgemm(v4CBlasHandle h, cublasOperation_t ta, cublasOperation_t tb,
                                int m, int n, int k, const float* alpha,
                                const float* a, int lda, const float* b, int ldb,
                                const float* beta, float* c, int ldc) {
  return cublasSgemm(h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace v4 {
static_assert(sizeof(bf16) == sizeof(uint16_t), "Expected 16-bit BF16 storage");

namespace {

using rwkv_bf16_training::AdamConfig;
using rwkv_bf16_training::DeviceBuffer;
using rwkv_bf16_training::adam_update_state_f32;
using rwkv_bf16_training::gpu_check;
using rwkv_bf16_training::gradient_norm_and_check_f32;
using rwkv_bf16_training::rwkv7_v3a_linear_bf16_orig_launch;

inline void cblas_check(decltype(kV4CBlasOk) st, const char* what) {
  if (st != kV4CBlasOk) {
    throw std::runtime_error(std::string("v4 ContentAudioProjector BLAS error (") + what + "): " +
                             std::to_string(static_cast<int>(st)));
  }
}

struct ScopedCBlasHandle {
  v4CBlasHandle h = nullptr;
  ScopedCBlasHandle() = default;
  ~ScopedCBlasHandle() {
    if (h) v4c_blas_destroy(h);
  }
  ScopedCBlasHandle(const ScopedCBlasHandle&) = delete;
  ScopedCBlasHandle& operator=(const ScopedCBlasHandle&) = delete;
  void init() {
    if (!h) cblas_check(v4c_blas_create(&h), "create");
  }
  operator v4CBlasHandle() const noexcept { return h; }
};

inline int cgrid_for(size_t n, int block = 256) {
  return static_cast<int>((n + static_cast<size_t>(block) - 1) / static_cast<size_t>(block));
}

// Parameter-free LayerNorm over 512-dim chunks (runs independently on each frame inside a stacked row).
__global__ void cproj_ln512_from_bf16_kernel(
    const bf16* __restrict__ src,
    float* __restrict__ dst) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const bf16* sr = src + static_cast<size_t>(row) * 512;
  float* dr = dst + static_cast<size_t>(row) * 512;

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

__global__ void cproj_ln512_to_bf16_kernel(
    const bf16* __restrict__ src,
    bf16* __restrict__ dst) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const bf16* sr = src + static_cast<size_t>(row) * 512;
  bf16* dr = dst + static_cast<size_t>(row) * 512;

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

__global__ void cproj_add_bias_silu_bf16_inplace_kernel(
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

__global__ void cproj_assemble_utterance_from_bf16_to_f16_kernel(
    const float* __restrict__ aud_bos,
    const float* __restrict__ aud_eos,
    const bf16* __restrict__ z_body_nobias,
    const float* __restrict__ b2,
    half* __restrict__ dst_f16,
    int num_stacks,
    int C) {
  const size_t total = static_cast<size_t>(num_stacks + 2) * C;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int row = static_cast<int>(i / C);
  const int col = static_cast<int>(i % C);
  float v = 0.0f;
  if (row == 0) {
    v = aud_bos[col];
  } else if (row == num_stacks + 1) {
    v = aud_eos[col];
  } else {
    v = to_float(z_body_nobias[static_cast<size_t>(row - 1) * C + col]) + b2[col];
  }
  dst_f16[i] = __float2half(v);
}

__global__ void cproj_add_bias_silu_f32_kernel(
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

__global__ void cproj_silu_backward_f32_kernel(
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

__global__ void cproj_add_bias_to_bf16_kernel(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    bf16* __restrict__ dst,
    size_t total,
    int cols) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  dst[i] = to_bf16(src[i] + bias[i % cols]);
}

__global__ void cproj_assemble_utterance_f16_kernel(
    const float* __restrict__ aud_bos,
    const float* __restrict__ aud_eos,
    const float* __restrict__ z_body_nobias,
    const float* __restrict__ b2,
    half* __restrict__ dst_f16,
    int num_stacks,
    int C) {
  const size_t total = static_cast<size_t>(num_stacks + 2) * C;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int row = static_cast<int>(i / C);
  const int col = static_cast<int>(i % C);
  float v = 0.0f;
  if (row == 0) {
    v = aud_bos[col];
  } else if (row == num_stacks + 1) {
    v = aud_eos[col];
  } else {
    v = z_body_nobias[static_cast<size_t>(row - 1) * C + col] + b2[col];
  }
  dst_f16[i] = __float2half(v);
}

__global__ void cproj_pack_audio_slots_bf16_kernel(
    const bf16* __restrict__ z_body,
    const float* __restrict__ aud_bos,
    const float* __restrict__ aud_eos,
    const int32_t* __restrict__ aud_src_idx,
    bf16* __restrict__ z_compact,
    int num_aud_slots,
    int num_stacks,
    int C) {
  const size_t total = static_cast<size_t>(num_aud_slots) * C;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int slot = static_cast<int>(i / C);
  const int col = static_cast<int>(i % C);
  const int src = aud_src_idx[slot];
  if (src == -2) {
    z_compact[i] = to_bf16(aud_bos[col]);
  } else if (src == -3) {
    z_compact[i] = to_bf16(aud_eos[col]);
  } else if (src >= 0 && src < num_stacks && z_body != nullptr) {
    z_compact[i] = z_body[static_cast<size_t>(src) * C + col];
  } else {
    z_compact[i] = to_bf16(0.0f);
  }
}

__global__ void cproj_scatter_x0_bf16_kernel(
    const bf16* __restrict__ x0_compact,
    const int32_t* __restrict__ aud_row_idx,
    bf16* __restrict__ x0_full,
    int num_aud_slots,
    int C) {
  const size_t total = static_cast<size_t>(num_aud_slots) * C;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int slot = static_cast<int>(i / C);
  const int col = static_cast<int>(i % C);
  const int row = aud_row_idx[slot];
  x0_full[static_cast<size_t>(row) * C + col] = x0_compact[i];
}

__global__ void cproj_gather_dx0_bf16_kernel(
    const bf16* __restrict__ dx0_full,
    const int32_t* __restrict__ aud_row_idx,
    bf16* __restrict__ dx0_compact,
    int num_aud_slots,
    int C) {
  const size_t total = static_cast<size_t>(num_aud_slots) * C;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int slot = static_cast<int>(i / C);
  const int col = static_cast<int>(i % C);
  const int row = aud_row_idx[slot];
  dx0_compact[i] = dx0_full[static_cast<size_t>(row) * C + col];
}

// Unpacks `dz_compact [num_aud_slots, C]` BF16 -> accumulates `g_aud_bos`, `g_aud_eos`, and `dz_body [num_stacks, C]` FP32.
__global__ void cproj_unpack_grad_kernel(
    const bf16* __restrict__ dz_compact,
    const int32_t* __restrict__ aud_src_idx,
    float* __restrict__ g_aud_bos,
    float* __restrict__ g_aud_eos,
    float* __restrict__ dz_body_f32,
    int num_aud_slots,
    int num_stacks,
    int C) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= C) return;
  float sum_bos = 0.0f;
  float sum_eos = 0.0f;
  for (int slot = 0; slot < num_aud_slots; ++slot) {
    const float v = to_float(dz_compact[static_cast<size_t>(slot) * C + col]);
    const int src = aud_src_idx[slot];
    if (src == -2) {
      sum_bos += v;
    } else if (src == -3) {
      sum_eos += v;
    } else if (src >= 0 && src < num_stacks) {
      dz_body_f32[static_cast<size_t>(src) * C + col] += v;
    }
  }
  g_aud_bos[col] += sum_bos;
  g_aud_eos[col] += sum_eos;
}

__global__ void cproj_reduce_cols_sum_f32_kernel(
    const float* __restrict__ mat,
    float* __restrict__ out_sum,
    int rows,
    int cols) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  float acc = 0.0f;
  for (int r = 0; r < rows; ++r) {
    acc += mat[static_cast<size_t>(r) * cols + c];
  }
  out_sum[c] += acc;
}

__global__ void cproj_scale_slice_f32_kernel(float* __restrict__ p, size_t n, float scale) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) p[i] *= scale;
}

__global__ void broadcast_sys_state_f32_kernel(
    int layers,
    int batch,
    size_t state_lane,
    const float* __restrict__ src,
    float* __restrict__ dst) {
  const size_t total = static_cast<size_t>(layers) * batch * state_lane;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const size_t layer_stride = static_cast<size_t>(batch) * state_lane;
  const size_t layer = i / layer_stride;
  const size_t rem = i % layer_stride;
  const size_t elem = rem % state_lane;
  dst[i] = src[layer * state_lane + elem];
}

__global__ void broadcast_sys_shifts_bf16_kernel(
    int layers,
    int batch,
    int channels,
    const bf16* __restrict__ src,
    bf16* __restrict__ dst) {
  // Layout of shifts: [layers, 2, batch, channels], src is [layers, 2, 1, channels]
  const size_t total = static_cast<size_t>(layers) * 2 * batch * channels;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const size_t bc = static_cast<size_t>(batch) * channels;
  const size_t pair_idx = i / bc;  // layer * 2 + {0=att, 1=ffn}
  const size_t c = (i % bc) % static_cast<size_t>(channels);
  dst[i] = src[pair_idx * channels + c];
}

}  // namespace

struct ContentAudioProjector::Impl {
  ContentProjectorConfig cfg;
  ScopedCBlasHandle blas;
  cudaStream_t blas_stream = nullptr;
  int in_dim = 0;

  // Contiguous FP32 parameter slab: [w1, b1, w2, b2, aud_bos, aud_eos]
  size_t off_w1 = 0, len_w1 = 0;
  size_t off_b1 = 0, len_b1 = 0;
  size_t off_w2 = 0, len_w2 = 0;
  size_t off_b2 = 0, len_b2 = 0;
  size_t off_bos = 0, len_bos = 0;
  size_t off_eos = 0, len_eos = 0;
  size_t total_params = 0;

  DeviceBuffer<float> params, grads, m1, m2;
  DeviceBuffer<double> d_norm_sq;
  DeviceBuffer<int> d_bad_flag;

  // Inference-only BF16 weights + tiny FP32 biases/tokens (8x less VRAM, zero cuBLAS handle!)
  DeviceBuffer<bf16> w1_bf16, w2_bf16;
  DeviceBuffer<float> b1_f32, b2_f32, bos_f32, eos_f32;

  // Forward/backward workspace (resized lazily)
  int cap_stacks = 0;
  int last_num_stacks = 0;
  DeviceBuffer<float> x_ln, h1_pre, h1_post, z_f32;
  DeviceBuffer<float> dz_f32, d_h1_post, d_h1_pre;
  DeviceBuffer<bf16> x_ln_bf16, h1_bf16, z_bf16;

  Impl(const ContentProjectorConfig& c, uint64_t seed) : cfg(c) {
    if (cfg.frame_dim != 512) {
      throw std::invalid_argument("ContentAudioProjector requires frame_dim == 512");
    }
    if (cfg.stack_k <= 0 || cfg.hidden_dim <= 0 || cfg.model_dim <= 0) {
      throw std::invalid_argument("ContentAudioProjector requires stack_k, hidden_dim, model_dim > 0");
    }
    in_dim = cfg.stack_k * cfg.frame_dim;

    size_t cur = 0;
    auto reg = [&](size_t& off, size_t& len, size_t n) {
      off = cur;
      len = n;
      cur += n;
    };
    reg(off_w1, len_w1, static_cast<size_t>(cfg.hidden_dim) * in_dim);
    reg(off_b1, len_b1, static_cast<size_t>(cfg.hidden_dim));
    reg(off_w2, len_w2, static_cast<size_t>(cfg.model_dim) * cfg.hidden_dim);
    reg(off_b2, len_b2, static_cast<size_t>(cfg.model_dim));
    reg(off_bos, len_bos, static_cast<size_t>(cfg.model_dim));
    reg(off_eos, len_eos, static_cast<size_t>(cfg.model_dim));
    total_params = cur;

    if (!cfg.training_mode) {
      w1_bf16.resize(len_w1, "cproj w1_bf16");
      w2_bf16.resize(len_w2, "cproj w2_bf16");
      b1_f32.resize(len_b1, "cproj b1_f32");
      b2_f32.resize(len_b2, "cproj b2_f32");
      bos_f32.resize(len_bos, "cproj bos_f32");
      eos_f32.resize(len_eos, "cproj eos_f32");
      w1_bf16.zero("cproj w1_bf16 zero");
      w2_bf16.zero("cproj w2_bf16 zero");
      b1_f32.zero("cproj b1_f32 zero");
      b2_f32.zero("cproj b2_f32 zero");
      bos_f32.zero("cproj bos_f32 zero");
      eos_f32.zero("cproj eos_f32 zero");
      return;
    }

    blas.init();
    params.resize(total_params, "cproj params");
    grads.resize(total_params, "cproj grads");
    m1.resize(total_params, "cproj m1");
    m2.resize(total_params, "cproj m2");
    grads.zero("cproj grads zero");
    m1.zero("cproj m1 zero");
    m2.zero("cproj m2 zero");
    d_norm_sq.resize(1, "cproj norm_sq");
    d_bad_flag.resize(1, "cproj bad_flag");

    // Deterministic Xavier/He initialization pre-scaled to ~0.007 RMS before LN0
    std::mt19937_64 rng(seed);
    std::vector<float> h_init(total_params, 0.0f);
    auto fill_norm = [&](size_t off, size_t len, float std_dev) {
      std::normal_distribution<float> dist(0.0f, std_dev);
      for (size_t i = 0; i < len; ++i) h_init[off + i] = dist(rng);
    };
    fill_norm(off_w1, len_w1, std::sqrt(2.0f / static_cast<float>(in_dim)));
    fill_norm(off_w2, len_w2, 0.007f / std::sqrt(static_cast<float>(cfg.hidden_dim)));
    fill_norm(off_bos, len_bos, 0.007f);
    fill_norm(off_eos, len_eos, 0.007f);

    gpu_check(cudaMemcpy(params.p, h_init.data(), total_params * sizeof(float),
                         cudaMemcpyHostToDevice),
              "cproj init upload");
  }

  ~Impl() = default;

  void ensure_ws(int num_stacks) {
    if (num_stacks <= cap_stacks) return;
    cap_stacks = std::max(num_stacks, cap_stacks * 2);
    if (!cfg.training_mode) {
      x_ln_bf16.resize(static_cast<size_t>(cap_stacks) * in_dim, "cproj x_ln_bf16");
      h1_bf16.resize(static_cast<size_t>(cap_stacks) * cfg.hidden_dim, "cproj h1_bf16");
      z_bf16.resize(static_cast<size_t>(cap_stacks) * cfg.model_dim, "cproj z_bf16");
      return;
    }
    x_ln.resize(static_cast<size_t>(cap_stacks) * in_dim, "cproj x_ln");
    h1_pre.resize(static_cast<size_t>(cap_stacks) * cfg.hidden_dim, "cproj h1_pre");
    h1_post.resize(static_cast<size_t>(cap_stacks) * cfg.hidden_dim, "cproj h1_post");
    z_f32.resize(static_cast<size_t>(cap_stacks) * cfg.model_dim, "cproj z_f32");
    dz_f32.resize(static_cast<size_t>(cap_stacks) * cfg.model_dim, "cproj dz_f32");
    d_h1_post.resize(static_cast<size_t>(cap_stacks) * cfg.hidden_dim, "cproj dh1_post");
    d_h1_pre.resize(static_cast<size_t>(cap_stacks) * cfg.hidden_dim, "cproj dh1_pre");
  }

  void set_stream(cudaStream_t stream) {
    if (blas.h && blas_stream != stream) {
      cblas_check(v4c_blas_set_stream(blas.h, stream), "set_stream");
      blas_stream = stream;
    }
  }
};

ContentAudioProjector::ContentAudioProjector(const ContentProjectorConfig& cfg, uint64_t seed)
    : cfg_(cfg), impl_(std::make_unique<Impl>(cfg, seed)) {}

ContentAudioProjector::~ContentAudioProjector() = default;

size_t ContentAudioProjector::num_parameters() const noexcept { return impl_->total_params; }
float* ContentAudioProjector::param_data() noexcept { return impl_->params.p; }
float* ContentAudioProjector::grad_data() noexcept { return impl_->grads.p; }

int ContentAudioProjector::pack_utterance_stacks(const uint16_t* frames_bf16,
                                                 int total_frames,
                                                 int stack_k,
                                                 std::vector<bf16>& append_dst) {
  if (!frames_bf16 || total_frames < 2 || stack_k <= 0) return 0;
  const int n_ac = total_frames - 2;
  const int n_ac_stacks = (n_ac > 0) ? ((n_ac + stack_k - 1) / stack_k) : 0;
  const int n_stacks = 1 + n_ac_stacks;
  const size_t row_elems = static_cast<size_t>(stack_k) * 512;
  const size_t base = append_dst.size();
  append_dst.resize(base + static_cast<size_t>(n_stacks) * row_elems);

  auto copy_frame = [&](size_t dst_row, int slot_j, int src_frame_idx) {
    bf16* dst = append_dst.data() + base + dst_row * row_elems + static_cast<size_t>(slot_j) * 512;
    const uint16_t* src = frames_bf16 + static_cast<size_t>(src_frame_idx) * 512;
    std::memcpy(dst, src, 512 * sizeof(bf16));
  };

  // Row 0: emotion x[1] + acoustic event x[2] (edge-clamped if stack_k > 2)
  for (int j = 0; j < stack_k; ++j) {
    copy_frame(0, j, std::min(j, 1));
  }
  // Rows 1..n_ac_stacks: consecutive acoustic frames (edge-clamped on final partial stack)
  for (int k = 0; k < n_ac_stacks; ++k) {
    for (int j = 0; j < stack_k; ++j) {
      const int ac_idx = std::min(k * stack_k + j, n_ac - 1);
      copy_frame(static_cast<size_t>(1 + k), j, 2 + ac_idx);
    }
  }
  return n_stacks;
}

void ContentAudioProjector::forward_stacks_bf16(cudaStream_t stream,
                                                const bf16* d_stacked_bf16,
                                                int num_stacks,
                                                bf16* d_z_body_bf16) {
  if (!cfg_.training_mode) {
    throw std::logic_error("ContentAudioProjector::forward_stacks_bf16 requires training_mode == true");
  }
  if (num_stacks <= 0) {
    impl_->last_num_stacks = 0;
    return;
  }
  impl_->ensure_ws(num_stacks);
  impl_->last_num_stacks = num_stacks;
  impl_->set_stream(stream);

  // 1. Independent LN512 on every 512-dim frame inside [num_stacks, stack_k, 512]
  cproj_ln512_from_bf16_kernel<<<num_stacks * cfg_.stack_k, 256, 0, stream>>>(
      d_stacked_bf16, impl_->x_ln.p);
  gpu_check(cudaGetLastError(), "cproj ln512");

  const float alpha = 1.0f, beta0 = 0.0f;
  // 2. h1_pre[M, H] = x_ln[M, D_in] @ w1[H, D_in]^T
  cblas_check(v4c_sgemm(impl_->blas, kV4COpT, kV4COpN,
                        cfg_.hidden_dim, num_stacks, impl_->in_dim,
                        &alpha,
                        impl_->params.p + impl_->off_w1, impl_->in_dim,
                        impl_->x_ln.p, impl_->in_dim,
                        &beta0,
                        impl_->h1_pre.p, cfg_.hidden_dim),
              "fwd w1");

  const size_t n_h = static_cast<size_t>(num_stacks) * cfg_.hidden_dim;
  cproj_add_bias_silu_f32_kernel<<<cgrid_for(n_h), 256, 0, stream>>>(
      impl_->h1_pre.p, impl_->params.p + impl_->off_b1, impl_->h1_post.p, n_h, cfg_.hidden_dim);
  gpu_check(cudaGetLastError(), "cproj add_bias_silu");

  // 3. z_f32[M, C] = h1_post[M, H] @ w2[C, H]^T
  cblas_check(v4c_sgemm(impl_->blas, kV4COpT, kV4COpN,
                        cfg_.model_dim, num_stacks, cfg_.hidden_dim,
                        &alpha,
                        impl_->params.p + impl_->off_w2, cfg_.hidden_dim,
                        impl_->h1_post.p, cfg_.hidden_dim,
                        &beta0,
                        impl_->z_f32.p, cfg_.model_dim),
              "fwd w2");

  const size_t n_c = static_cast<size_t>(num_stacks) * cfg_.model_dim;
  cproj_add_bias_to_bf16_kernel<<<cgrid_for(n_c), 256, 0, stream>>>(
      impl_->z_f32.p, impl_->params.p + impl_->off_b2, d_z_body_bf16, n_c, cfg_.model_dim);
  gpu_check(cudaGetLastError(), "cproj add_bias_to_bf16");
}

void ContentAudioProjector::pack_audio_slots_bf16(cudaStream_t stream,
                                                  const bf16* d_z_body_bf16,
                                                  const int32_t* d_aud_src_idx,
                                                  int num_aud_slots,
                                                  bf16* d_z_compact_bf16,
                                                  int num_stacks) const {
  if (!cfg_.training_mode) {
    throw std::logic_error("ContentAudioProjector::pack_audio_slots_bf16 requires training_mode == true");
  }
  if (num_aud_slots <= 0) return;
  const int eff_stacks = (num_stacks >= 0) ? num_stacks : impl_->last_num_stacks;
  if (eff_stacks < 0 || (eff_stacks > 0 && eff_stacks > impl_->cap_stacks)) {
    throw std::out_of_range("ContentAudioProjector::pack_audio_slots_bf16: num_stacks exceeds cap_stacks");
  }
  const size_t total = static_cast<size_t>(num_aud_slots) * cfg_.model_dim;
  cproj_pack_audio_slots_bf16_kernel<<<cgrid_for(total), 256, 0, stream>>>(
      d_z_body_bf16,
      impl_->params.p + impl_->off_bos,
      impl_->params.p + impl_->off_eos,
      d_aud_src_idx,
      d_z_compact_bf16,
      num_aud_slots,
      eff_stacks,
      cfg_.model_dim);
  gpu_check(cudaGetLastError(), "cproj pack_audio_slots_bf16");
}

void ContentAudioProjector::scatter_audio_x0_bf16(cudaStream_t stream,
                                                  const bf16* d_x0_aud_compact,
                                                  const int32_t* d_aud_row_idx,
                                                  int num_aud_slots,
                                                  int model_dim,
                                                  bf16* d_x0_full) {
  if (num_aud_slots <= 0 || model_dim <= 0) return;
  const size_t total = static_cast<size_t>(num_aud_slots) * model_dim;
  cproj_scatter_x0_bf16_kernel<<<cgrid_for(total), 256, 0, stream>>>(
      d_x0_aud_compact, d_aud_row_idx, d_x0_full, num_aud_slots, model_dim);
  gpu_check(cudaGetLastError(), "cproj scatter_x0_bf16");
}

void ContentAudioProjector::gather_audio_dx0_bf16(cudaStream_t stream,
                                                  const bf16* d_x0_grad_full,
                                                  const int32_t* d_aud_row_idx,
                                                  int num_aud_slots,
                                                  int model_dim,
                                                  bf16* d_dx0_aud_compact) {
  if (num_aud_slots <= 0 || model_dim <= 0) return;
  const size_t total = static_cast<size_t>(num_aud_slots) * model_dim;
  cproj_gather_dx0_bf16_kernel<<<cgrid_for(total), 256, 0, stream>>>(
      d_x0_grad_full, d_aud_row_idx, d_dx0_aud_compact, num_aud_slots, model_dim);
  gpu_check(cudaGetLastError(), "cproj gather_dx0_bf16");
}

void ContentAudioProjector::backward_from_compact_bf16(cudaStream_t stream,
                                                       const bf16* d_dz_compact_bf16,
                                                       const int32_t* d_aud_src_idx,
                                                       int num_aud_slots,
                                                       int num_stacks) {
  if (!cfg_.training_mode) {
    throw std::logic_error("ContentAudioProjector::backward_from_compact_bf16 requires training_mode == true");
  }
  if (num_aud_slots <= 0) return;
  if (num_stacks < 0 || (num_stacks > 0 && num_stacks > impl_->cap_stacks)) {
    throw std::out_of_range("ContentAudioProjector::backward_from_compact_bf16: num_stacks exceeds cap_stacks");
  }
  impl_->set_stream(stream);
  if (num_stacks > 0) {
    gpu_check(cudaMemsetAsync(impl_->dz_f32.p, 0,
                              static_cast<size_t>(num_stacks) * cfg_.model_dim * sizeof(float),
                              stream),
              "cproj zero dz");
  }

  cproj_unpack_grad_kernel<<<cgrid_for(static_cast<size_t>(cfg_.model_dim)), 256, 0, stream>>>(
      d_dz_compact_bf16,
      d_aud_src_idx,
      impl_->grads.p + impl_->off_bos,
      impl_->grads.p + impl_->off_eos,
      impl_->dz_f32.p,
      num_aud_slots,
      num_stacks,
      cfg_.model_dim);
  gpu_check(cudaGetLastError(), "cproj unpack_grad");

  if (num_stacks <= 0) return;
  const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;

  // g_b2 += sum_rows(dz_f32)
  cproj_reduce_cols_sum_f32_kernel<<<cgrid_for(static_cast<size_t>(cfg_.model_dim)), 256, 0, stream>>>(
      impl_->dz_f32.p, impl_->grads.p + impl_->off_b2, num_stacks, cfg_.model_dim);
  gpu_check(cudaGetLastError(), "cproj bwd b2");

  // g_w2[C, H] += dz_f32[M, C]^T @ h1_post[M, H]
  cblas_check(v4c_sgemm(impl_->blas, kV4COpN, kV4COpT,
                        cfg_.hidden_dim, cfg_.model_dim, num_stacks,
                        &alpha,
                        impl_->h1_post.p, cfg_.hidden_dim,
                        impl_->dz_f32.p, cfg_.model_dim,
                        &beta1,
                        impl_->grads.p + impl_->off_w2, cfg_.hidden_dim),
              "bwd w2");

  // d_h1_post[M, H] = dz_f32[M, C] @ w2[C, H]
  cblas_check(v4c_sgemm(impl_->blas, kV4COpN, kV4COpN,
                        cfg_.hidden_dim, num_stacks, cfg_.model_dim,
                        &alpha,
                        impl_->params.p + impl_->off_w2, cfg_.hidden_dim,
                        impl_->dz_f32.p, cfg_.model_dim,
                        &beta0,
                        impl_->d_h1_post.p, cfg_.hidden_dim),
              "bwd dh1_post");

  const size_t n_h = static_cast<size_t>(num_stacks) * cfg_.hidden_dim;
  cproj_silu_backward_f32_kernel<<<cgrid_for(n_h), 256, 0, stream>>>(
      impl_->h1_pre.p, impl_->d_h1_post.p, impl_->d_h1_pre.p, n_h);
  gpu_check(cudaGetLastError(), "cproj bwd silu");

  // g_b1 & g_w1[H, D_in] += d_h1_pre[M, H]^T @ x_ln[M, D_in]
  cproj_reduce_cols_sum_f32_kernel<<<cgrid_for(static_cast<size_t>(cfg_.hidden_dim)), 256, 0, stream>>>(
      impl_->d_h1_pre.p, impl_->grads.p + impl_->off_b1, num_stacks, cfg_.hidden_dim);
  gpu_check(cudaGetLastError(), "cproj bwd b1");

  cblas_check(v4c_sgemm(impl_->blas, kV4COpN, kV4COpT,
                        impl_->in_dim, cfg_.hidden_dim, num_stacks,
                        &alpha,
                        impl_->x_ln.p, impl_->in_dim,
                        impl_->d_h1_pre.p, cfg_.hidden_dim,
                        &beta1,
                        impl_->grads.p + impl_->off_w1, impl_->in_dim),
              "bwd w1");
}

void ContentAudioProjector::forward_utterance_f16(cudaStream_t stream,
                                                  const bf16* d_stacked_bf16,
                                                  int num_stacks,
                                                  half* d_out_embeds_f16) {
  if (num_stacks <= 0) return;
  impl_->ensure_ws(num_stacks);
  if (!cfg_.training_mode) {
    cproj_ln512_to_bf16_kernel<<<num_stacks * cfg_.stack_k, 256, 0, stream>>>(
        d_stacked_bf16, impl_->x_ln_bf16.p);
    gpu_check(cudaGetLastError(), "cproj inf ln512");
    rwkv7_v3a_linear_bf16_orig_launch(
        stream, num_stacks, impl_->in_dim, cfg_.hidden_dim,
        impl_->x_ln_bf16.p, impl_->w1_bf16.p, impl_->h1_bf16.p);
    gpu_check(cudaGetLastError(), "cproj inf w1");
    const size_t n_h = static_cast<size_t>(num_stacks) * cfg_.hidden_dim;
    cproj_add_bias_silu_bf16_inplace_kernel<<<cgrid_for(n_h), 256, 0, stream>>>(
        impl_->h1_bf16.p, impl_->b1_f32.p, n_h, cfg_.hidden_dim);
    gpu_check(cudaGetLastError(), "cproj inf silu");
    rwkv7_v3a_linear_bf16_orig_launch(
        stream, num_stacks, cfg_.hidden_dim, cfg_.model_dim,
        impl_->h1_bf16.p, impl_->w2_bf16.p, impl_->z_bf16.p);
    gpu_check(cudaGetLastError(), "cproj inf w2");
    const size_t total = static_cast<size_t>(num_stacks + 2) * cfg_.model_dim;
    cproj_assemble_utterance_from_bf16_to_f16_kernel<<<cgrid_for(total), 256, 0, stream>>>(
        impl_->bos_f32.p, impl_->eos_f32.p, impl_->z_bf16.p, impl_->b2_f32.p,
        d_out_embeds_f16, num_stacks, cfg_.model_dim);
    gpu_check(cudaGetLastError(), "cproj inf assemble_f16");
    return;
  }
  impl_->set_stream(stream);

  cproj_ln512_from_bf16_kernel<<<num_stacks * cfg_.stack_k, 256, 0, stream>>>(
      d_stacked_bf16, impl_->x_ln.p);
  gpu_check(cudaGetLastError(), "cproj infer f32 ln512");

  const float alpha = 1.0f, beta0 = 0.0f;
  cblas_check(v4c_sgemm(impl_->blas, kV4COpT, kV4COpN,
                        cfg_.hidden_dim, num_stacks, impl_->in_dim,
                        &alpha,
                        impl_->params.p + impl_->off_w1, impl_->in_dim,
                        impl_->x_ln.p, impl_->in_dim,
                        &beta0,
                        impl_->h1_pre.p, cfg_.hidden_dim),
              "infer w1");

  const size_t n_h = static_cast<size_t>(num_stacks) * cfg_.hidden_dim;
  cproj_add_bias_silu_f32_kernel<<<cgrid_for(n_h), 256, 0, stream>>>(
      impl_->h1_pre.p, impl_->params.p + impl_->off_b1, impl_->h1_post.p, n_h, cfg_.hidden_dim);
  gpu_check(cudaGetLastError(), "cproj infer f32 silu");

  cblas_check(v4c_sgemm(impl_->blas, kV4COpT, kV4COpN,
                        cfg_.model_dim, num_stacks, cfg_.hidden_dim,
                        &alpha,
                        impl_->params.p + impl_->off_w2, cfg_.hidden_dim,
                        impl_->h1_post.p, cfg_.hidden_dim,
                        &beta0,
                        impl_->z_f32.p, cfg_.model_dim),
              "infer w2");

  const size_t total = static_cast<size_t>(num_stacks + 2) * cfg_.model_dim;
  cproj_assemble_utterance_f16_kernel<<<cgrid_for(total), 256, 0, stream>>>(
      impl_->params.p + impl_->off_bos,
      impl_->params.p + impl_->off_eos,
      impl_->z_f32.p,
      impl_->params.p + impl_->off_b2,
      d_out_embeds_f16,
      num_stacks,
      cfg_.model_dim);
  gpu_check(cudaGetLastError(), "cproj infer f32 assemble_f16");
}

float ContentAudioProjector::calibrate_output_rms(cudaStream_t stream,
                                                  const bf16* d_stacked_bf16,
                                                  int num_stacks,
                                                  float target_rms) {
  if (!cfg_.training_mode) {
    throw std::logic_error("ContentAudioProjector::calibrate_output_rms requires training_mode == true");
  }
  if (num_stacks <= 0 || target_rms <= 0.0f) return target_rms;
  DeviceBuffer<bf16> d_tmp;
  d_tmp.resize(static_cast<size_t>(num_stacks) * cfg_.model_dim, "cproj cal tmp");
  forward_stacks_bf16(stream, d_stacked_bf16, num_stacks, d_tmp.p);
  std::vector<bf16> h_z(static_cast<size_t>(num_stacks) * cfg_.model_dim);
  std::vector<float> h_bos(impl_->len_bos);
  std::vector<float> h_eos(impl_->len_eos);
  gpu_check(cudaMemcpyAsync(h_z.data(), d_tmp.p, h_z.size() * sizeof(bf16),
                            cudaMemcpyDeviceToHost, stream),
            "cproj cal copy");
  gpu_check(cudaMemcpyAsync(h_bos.data(), impl_->params.p + impl_->off_bos,
                            h_bos.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
            "cproj cal copy bos");
  gpu_check(cudaMemcpyAsync(h_eos.data(), impl_->params.p + impl_->off_eos,
                            h_eos.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
            "cproj cal copy eos");
  gpu_check(cudaStreamSynchronize(stream), "cproj cal sync");

  double sum_sq = 0.0;
  for (int r = 0; r < num_stacks; ++r) {
    double mean = 0.0;
    const bf16* row = h_z.data() + static_cast<size_t>(r) * cfg_.model_dim;
    for (int c = 0; c < cfg_.model_dim; ++c) mean += to_float(row[c]);
    mean /= static_cast<double>(cfg_.model_dim);
    for (int c = 0; c < cfg_.model_dim; ++c) {
      const double d = to_float(row[c]) - mean;
      sum_sq += d * d;
    }
  }
  const float cur_rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(h_z.size())));
  if (cur_rms > 1.0e-7f) {
    const float sc = target_rms / cur_rms;
    cproj_scale_slice_f32_kernel<<<cgrid_for(impl_->len_w2), 256, 0, stream>>>(
        impl_->params.p + impl_->off_w2, impl_->len_w2, sc);
    gpu_check(cudaGetLastError(), "cproj cal scale w2");
    cproj_scale_slice_f32_kernel<<<cgrid_for(impl_->len_b2), 256, 0, stream>>>(
        impl_->params.p + impl_->off_b2, impl_->len_b2, sc);
    gpu_check(cudaGetLastError(), "cproj cal scale b2");
  }

  auto centered_rms_vec = [](const std::vector<float>& v) -> float {
    if (v.empty()) return 0.0f;
    double mean = 0.0;
    for (float x : v) mean += static_cast<double>(x);
    mean /= static_cast<double>(v.size());
    double sq = 0.0;
    for (float x : v) {
      const double d = static_cast<double>(x) - mean;
      sq += d * d;
    }
    return static_cast<float>(std::sqrt(sq / static_cast<double>(v.size())));
  };
  const float bos_rms = centered_rms_vec(h_bos);
  if (bos_rms > 1.0e-7f) {
    cproj_scale_slice_f32_kernel<<<cgrid_for(impl_->len_bos), 256, 0, stream>>>(
        impl_->params.p + impl_->off_bos, impl_->len_bos, target_rms / bos_rms);
    gpu_check(cudaGetLastError(), "cproj cal scale bos");
  }
  const float eos_rms = centered_rms_vec(h_eos);
  if (eos_rms > 1.0e-7f) {
    cproj_scale_slice_f32_kernel<<<cgrid_for(impl_->len_eos), 256, 0, stream>>>(
        impl_->params.p + impl_->off_eos, impl_->len_eos, target_rms / eos_rms);
    gpu_check(cudaGetLastError(), "cproj cal scale eos");
  }
  gpu_check(cudaStreamSynchronize(stream), "cproj cal scale sync");
  return cur_rms;
}

void ContentAudioProjector::zero_grad(cudaStream_t stream) {
  if (!cfg_.training_mode) {
    throw std::logic_error("ContentAudioProjector::zero_grad requires training_mode == true");
  }
  gpu_check(cudaMemsetAsync(impl_->grads.p, 0, impl_->total_params * sizeof(float), stream),
            "cproj zero_grad");
}

std::pair<float, bool> ContentAudioProjector::compute_grad_norm(cudaStream_t stream) {
  if (!cfg_.training_mode) {
    throw std::logic_error("ContentAudioProjector::compute_grad_norm requires training_mode == true");
  }
  gradient_norm_and_check_f32(stream, impl_->grads.p, impl_->total_params,
                              impl_->d_norm_sq.p, impl_->d_bad_flag.p);
  double h_norm_sq = 0.0;
  int h_bad = 0;
  gpu_check(cudaMemcpyAsync(&h_norm_sq, impl_->d_norm_sq.p, sizeof(double), cudaMemcpyDeviceToHost, stream),
            "cproj copy norm");
  gpu_check(cudaMemcpyAsync(&h_bad, impl_->d_bad_flag.p, sizeof(int), cudaMemcpyDeviceToHost, stream),
            "cproj copy bad");
  gpu_check(cudaStreamSynchronize(stream), "cproj sync grad check");

  const float norm = static_cast<float>(std::sqrt(std::max(0.0, h_norm_sq)));
  const bool finite_ok = (h_bad == 0) && std::isfinite(h_norm_sq) && std::isfinite(norm);
  return {norm, finite_ok};
}

void ContentAudioProjector::scale_grad(cudaStream_t stream, float scale) {
  if (!cfg_.training_mode) {
    throw std::logic_error("ContentAudioProjector::scale_grad requires training_mode == true");
  }
  if (impl_->total_params == 0 || std::abs(scale - 1.0f) <= 1.0e-7f) return;
  cproj_scale_slice_f32_kernel<<<cgrid_for(impl_->total_params), 256, 0, stream>>>(
      impl_->grads.p, impl_->total_params, scale);
  gpu_check(cudaGetLastError(), "cproj scale_grad");
}

std::pair<float, bool> ContentAudioProjector::clip_and_adamw_step(cudaStream_t stream,
                                                                  uint64_t step,
                                                                  float lr,
                                                                  float weight_decay,
                                                                  float max_grad_norm) {
  if (!cfg_.training_mode) {
    throw std::logic_error("ContentAudioProjector::clip_and_adamw_step requires training_mode == true");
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
  gpu_check(cudaGetLastError(), "cproj adam_update_state_f32");
  return {norm, true};
}

void ContentAudioProjector::save_pth(const std::string& path, const std::string& base_fingerprint) const {
  if (!cfg_.training_mode) {
    throw std::logic_error("ContentAudioProjector::save_pth requires training_mode == true");
  }
  gpu_check(cudaDeviceSynchronize(), "save_pth sync");
  std::vector<float> h_params(impl_->total_params);
  gpu_check(cudaMemcpy(h_params.data(), impl_->params.p, impl_->total_params * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "cproj save copy");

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
  tensors.push_back(make_f32("content.audio_proj.w1", {cfg_.hidden_dim, impl_->in_dim}, impl_->off_w1, impl_->len_w1));
  tensors.push_back(make_f32("content.audio_proj.b1", {cfg_.hidden_dim}, impl_->off_b1, impl_->len_b1));
  tensors.push_back(make_f32("content.audio_proj.w2", {cfg_.model_dim, cfg_.hidden_dim}, impl_->off_w2, impl_->len_w2));
  tensors.push_back(make_f32("content.audio_proj.b2", {cfg_.model_dim}, impl_->off_b2, impl_->len_b2));
  tensors.push_back(make_f32("content.audio_proj.aud_bos", {cfg_.model_dim}, impl_->off_bos, impl_->len_bos));
  tensors.push_back(make_f32("content.audio_proj.aud_eos", {cfg_.model_dim}, impl_->off_eos, impl_->len_eos));

  const std::string manifest =
      "{\"format\":\"rwkv_duplex_v4_stage_b_content_proj\",\"base_sha256\":\"" + base_fingerprint +
      "\",\"frame_dim\":" + std::to_string(cfg_.frame_dim) +
      ",\"stack_k\":" + std::to_string(cfg_.stack_k) +
      ",\"hidden_dim\":" + std::to_string(cfg_.hidden_dim) +
      ",\"model_dim\":" + std::to_string(cfg_.model_dim) + "}";
  llm_infer::write_pth(path, tensors, manifest, "archive/v4_content_proj.json");
}

ContentProjectorConfig ContentAudioProjector::peek_pth_config(const std::string& path) {
  auto arch_res = llm_infer::PthArchive::open(path, false);
  if (!arch_res.ok()) {
    throw std::runtime_error("ContentAudioProjector::peek_pth_config failed: " + arch_res.status().message());
  }
  auto recs_res = llm_infer::parse_pth_tensor_records(arch_res.value());
  if (!recs_res.ok()) {
    throw std::runtime_error("ContentAudioProjector::peek_pth_config parse failed: " + recs_res.status().message());
  }
  ContentProjectorConfig cfg{};
  for (const auto& r : recs_res.value()) {
    if (r.name == "content.audio_proj.w1" && r.shape.size() == 2) {
      cfg.hidden_dim = static_cast<int>(r.shape[0]);
      if (r.shape[1] > 0 && (r.shape[1] % cfg.frame_dim) == 0) {
        cfg.stack_k = static_cast<int>(r.shape[1] / cfg.frame_dim);
      }
    } else if (r.name == "content.audio_proj.w2" && r.shape.size() == 2) {
      cfg.model_dim = static_cast<int>(r.shape[0]);
      cfg.hidden_dim = static_cast<int>(r.shape[1]);
    }
  }
  return cfg;
}

void ContentAudioProjector::load_pth(const std::string& path) {
  auto arch_res = llm_infer::PthArchive::open(path, false);
  if (!arch_res.ok()) {
    throw std::runtime_error("ContentAudioProjector::load_pth failed: " + arch_res.status().message());
  }
  auto recs_res = llm_infer::parse_pth_tensor_records(arch_res.value());
  if (!recs_res.ok()) {
    throw std::runtime_error("ContentAudioProjector::load_pth parse failed: " + recs_res.status().message());
  }
  std::map<std::string, llm_infer::TensorRecord> rec_map;
  for (const auto& r : recs_res.value()) rec_map[r.name] = r;

  auto read_f32 = [&](const std::string& name, size_t expected_len) -> std::vector<float> {
    auto it = rec_map.find(name);
    if (it == rec_map.end()) throw std::runtime_error("Missing tensor in content_proj .pth: " + name);
    auto td = llm_infer::load_tensor_as_float(arch_res.value(), it->second);
    if (!td.ok() || td.value().values.size() != expected_len) {
      throw std::runtime_error("Bad tensor shape/load in content_proj .pth: " + name);
    }
    return td.value().values;
  };

  gpu_check(cudaDeviceSynchronize(), "cproj load_pth pre-sync");
  if (!cfg_.training_mode) {
    auto upload_bf16 = [&](const std::string& name, DeviceBuffer<bf16>& dst, size_t len) {
      const auto vals = read_f32(name, len);
      std::vector<bf16> b(len);
      for (size_t i = 0; i < len; ++i) b[i] = to_bf16(vals[i]);
      gpu_check(cudaMemcpy(dst.p, b.data(), len * sizeof(bf16), cudaMemcpyHostToDevice), name.c_str());
    };
    auto upload_f32 = [&](const std::string& name, DeviceBuffer<float>& dst, size_t len) {
      const auto vals = read_f32(name, len);
      gpu_check(cudaMemcpy(dst.p, vals.data(), len * sizeof(float), cudaMemcpyHostToDevice), name.c_str());
    };
    upload_bf16("content.audio_proj.w1", impl_->w1_bf16, impl_->len_w1);
    upload_f32("content.audio_proj.b1", impl_->b1_f32, impl_->len_b1);
    upload_bf16("content.audio_proj.w2", impl_->w2_bf16, impl_->len_w2);
    upload_f32("content.audio_proj.b2", impl_->b2_f32, impl_->len_b2);
    upload_f32("content.audio_proj.aud_bos", impl_->bos_f32, impl_->len_bos);
    upload_f32("content.audio_proj.aud_eos", impl_->eos_f32, impl_->len_eos);
    gpu_check(cudaDeviceSynchronize(), "cproj load_pth post-sync");
    return;
  }

  std::vector<float> h_params(impl_->total_params, 0.0f);
  auto load_slice = [&](const std::string& name, size_t off, size_t len) {
    const auto vals = read_f32(name, len);
    std::memcpy(h_params.data() + off, vals.data(), len * sizeof(float));
  };
  load_slice("content.audio_proj.w1", impl_->off_w1, impl_->len_w1);
  load_slice("content.audio_proj.b1", impl_->off_b1, impl_->len_b1);
  load_slice("content.audio_proj.w2", impl_->off_w2, impl_->len_w2);
  load_slice("content.audio_proj.b2", impl_->off_b2, impl_->len_b2);
  load_slice("content.audio_proj.aud_bos", impl_->off_bos, impl_->len_bos);
  load_slice("content.audio_proj.aud_eos", impl_->off_eos, impl_->len_eos);

  gpu_check(cudaMemcpy(impl_->params.p, h_params.data(), impl_->total_params * sizeof(float),
                       cudaMemcpyHostToDevice),
            "cproj load upload");
  gpu_check(cudaDeviceSynchronize(), "cproj load_pth post-sync");
}

void broadcast_sys_state_f32(cudaStream_t stream,
                             int layers,
                             int batch,
                             size_t state_lane,
                             const float* d_sys_state,
                             float* d_carried_states) {
  if (layers <= 0 || batch <= 0 || state_lane == 0) return;
  const size_t total = static_cast<size_t>(layers) * static_cast<size_t>(batch) * state_lane;
  broadcast_sys_state_f32_kernel<<<cgrid_for(total), 256, 0, stream>>>(
      layers, batch, state_lane, d_sys_state, d_carried_states);
  gpu_check(cudaGetLastError(), "broadcast_sys_state_f32");
}

void broadcast_sys_shifts_bf16(cudaStream_t stream,
                               int layers,
                               int batch,
                               int channels,
                               const bf16* d_sys_shifts,
                               bf16* d_shifts) {
  if (layers <= 0 || batch <= 0 || channels <= 0) return;
  const size_t total = static_cast<size_t>(layers) * 2 * static_cast<size_t>(batch) * static_cast<size_t>(channels);
  broadcast_sys_shifts_bf16_kernel<<<cgrid_for(total), 256, 0, stream>>>(
      layers, batch, channels, d_sys_shifts, d_shifts);
  gpu_check(cudaGetLastError(), "broadcast_sys_shifts_bf16");
}

}  // namespace v4
