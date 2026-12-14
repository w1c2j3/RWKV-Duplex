#include "talker_depth_train_ops.cuh"

#include <math.h>

namespace duplex {
namespace cuda {

namespace {

constexpr int kBlockThreads = 256;
constexpr int kMaxWarps = 32;

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* s_warp) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) s_warp[warp_id] = val;
    __syncthreads();
    float out = 0.0f;
    if (warp_id == 0) {
        out = (lane < num_warps) ? s_warp[lane] : 0.0f;
        out = warp_reduce_sum(out);
    }
    return out;
}

__device__ __forceinline__ float block_reduce_max(float val, float* s_warp) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) s_warp[warp_id] = val;
    __syncthreads();
    float out = -INFINITY;
    if (warp_id == 0) {
        out = (lane < num_warps) ? s_warp[lane] : -INFINITY;
        out = warp_reduce_max(out);
    }
    return out;
}

__global__ void talker_cond_fusion_ln0_fwd_kernel(
    const float* __restrict__ d_proj_hidden,
    const uint16_t* __restrict__ d_emb_base_bf16,
    const float* __restrict__ d_acoustic_emb,
    const int32_t* __restrict__ d_text_tokens,
    const int32_t* __restrict__ d_prev_codes,
    int32_t vocab_size,
    int32_t num_codebooks,
    int32_t codebook_size,
    const float* __restrict__ d_ln0_w,
    const float* __restrict__ d_ln0_b,
    float* __restrict__ d_pre_ln_u,
    float* __restrict__ d_save_mean,
    float* __restrict__ d_save_inv_std,
    float* __restrict__ d_out,
    int32_t D,
    float eps,
    bool apply_ln0,
    float text_scale,
    float acoustic_scale
) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(D);

    __shared__ float s_warp[kMaxWarps];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    const int32_t text_tok = d_text_tokens ? d_text_tokens[t] : -1;
    const bool use_text = (d_emb_base_bf16 != nullptr) && (text_tok >= 0) && (text_tok < vocab_size);
    const uint16_t* text_row = use_text
        ? (d_emb_base_bf16 + static_cast<size_t>(text_tok) * static_cast<size_t>(D))
        : nullptr;
    const int32_t* prev_q = (d_prev_codes != nullptr && num_codebooks > 0)
        ? (d_prev_codes + static_cast<size_t>(t) * static_cast<size_t>(num_codebooks))
        : nullptr;

    float local_sum = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float u = d_proj_hidden ? d_proj_hidden[row_off + i] : 0.0f;
        if (use_text) {
            u += text_scale * bf16_bits_to_f32(text_row[i]);
        }
        if (d_acoustic_emb != nullptr && prev_q != nullptr) {
            float ac_sum = 0.0f;
            for (int32_t q = 0; q < num_codebooks; ++q) {
                const int32_t c = prev_q[q];
                if (c >= 0 && c < codebook_size) {
                    const size_t emb_row =
                        static_cast<size_t>(q) * static_cast<size_t>(codebook_size) +
                        static_cast<size_t>(c);
                    ac_sum += d_acoustic_emb[emb_row * static_cast<size_t>(D) + i];
                }
            }
            u += acoustic_scale * ac_sum;
        }
        d_pre_ln_u[row_off + i] = u;
        local_sum += u;
    }

    if (!apply_ln0) {
        for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
            d_out[row_off + i] = d_pre_ln_u[row_off + i];
        }
        if (threadIdx.x == 0) {
            d_save_mean[t] = 0.0f;
            d_save_inv_std[t] = 1.0f;
        }
        return;
    }

    const float sum_all = block_reduce_sum(local_sum, s_warp);
    if (threadIdx.x == 0) {
        s_mean = sum_all / static_cast<float>(D);
    }
    __syncthreads();

    const float mean = s_mean;
    float local_var = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float diff = d_pre_ln_u[row_off + i] - mean;
        local_var += diff * diff;
    }
    const float var_all = block_reduce_sum(local_var, s_warp);
    if (threadIdx.x == 0) {
        const float inv_std = rsqrtf((var_all / static_cast<float>(D)) + eps);
        s_inv_std = inv_std;
        d_save_mean[t] = mean;
        d_save_inv_std[t] = inv_std;
    }
    __syncthreads();

    const float inv_std = s_inv_std;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float y = (d_pre_ln_u[row_off + i] - mean) * inv_std;
        if (d_ln0_w != nullptr) y *= d_ln0_w[i];
        if (d_ln0_b != nullptr) y += d_ln0_b[i];
        d_out[row_off + i] = y;
    }
}

__global__ void talker_cond_fusion_ln0_bwd_kernel(
    const float* __restrict__ d_grad_out,
    const int32_t* __restrict__ d_prev_codes,
    int32_t num_codebooks,
    int32_t codebook_size,
    const float* __restrict__ d_ln0_w,
    const float* __restrict__ d_pre_ln_u,
    const float* __restrict__ d_save_mean,
    const float* __restrict__ d_save_inv_std,
    float* __restrict__ d_grad_proj_hidden,
    float* __restrict__ d_grad_acoustic_emb,
    int32_t D,
    bool apply_ln0,
    float acoustic_scale,
    const int32_t* __restrict__ d_text_tokens,
    int32_t vocab_size,
    float* __restrict__ d_grad_text_emb,
    float text_scale
) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(D);

    __shared__ float s_warp1[kMaxWarps];
    __shared__ float s_warp2[kMaxWarps];
    __shared__ float s_sum_dyw;
    __shared__ float s_sum_dyw_xhat;

    const float mean = apply_ln0 ? d_save_mean[t] : 0.0f;
    const float inv_std = apply_ln0 ? d_save_inv_std[t] : 1.0f;

    if (apply_ln0) {
        float l_sum1 = 0.0f;
        float l_sum2 = 0.0f;
        for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float dy = d_grad_out[row_off + i];
            const float w = d_ln0_w ? d_ln0_w[i] : 1.0f;
            const float xhat = (d_pre_ln_u[row_off + i] - mean) * inv_std;
            const float dyw = dy * w;
            l_sum1 += dyw;
            l_sum2 += dyw * xhat;
        }
        const float sum1 = block_reduce_sum(l_sum1, s_warp1);
        const float sum2 = block_reduce_sum(l_sum2, s_warp2);
        if (threadIdx.x == 0) {
            s_sum_dyw = sum1;
            s_sum_dyw_xhat = sum2;
        }
        __syncthreads();
    }

    const float inv_D = 1.0f / static_cast<float>(D);
    const float sum_dyw = apply_ln0 ? s_sum_dyw : 0.0f;
    const float sum_dyw_xhat = apply_ln0 ? s_sum_dyw_xhat : 0.0f;
    const int32_t* prev_q = (d_prev_codes != nullptr && num_codebooks > 0)
        ? (d_prev_codes + static_cast<size_t>(t) * static_cast<size_t>(num_codebooks))
        : nullptr;

    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float du = d_grad_out[row_off + i];
        if (apply_ln0) {
            const float w = d_ln0_w ? d_ln0_w[i] : 1.0f;
            const float xhat = (d_pre_ln_u[row_off + i] - mean) * inv_std;
            const float dyw = du * w;
            du = (inv_std * inv_D) * (static_cast<float>(D) * dyw - sum_dyw - xhat * sum_dyw_xhat);
        }
        if (d_grad_proj_hidden != nullptr) {
            d_grad_proj_hidden[row_off + i] = du;
        }
        if (d_grad_text_emb != nullptr && d_text_tokens != nullptr) {
            const int32_t tok = d_text_tokens[t];
            if (tok >= 0 && tok < vocab_size) {
                atomicAdd(&d_grad_text_emb[static_cast<size_t>(tok) * static_cast<size_t>(D) + i], du * text_scale);
            }
        }
        if (d_grad_acoustic_emb != nullptr && prev_q != nullptr) {
            for (int32_t q = 0; q < num_codebooks; ++q) {
                const int32_t c = prev_q[q];
                if (c >= 0 && c < codebook_size) {
                    const size_t emb_row =
                        static_cast<size_t>(q) * static_cast<size_t>(codebook_size) +
                        static_cast<size_t>(c);
                    atomicAdd(&d_grad_acoustic_emb[emb_row * static_cast<size_t>(D) + i], du * acoustic_scale);
                }
            }
        }
    }
}

__global__ void layernorm_fwd_f32_kernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_w,
    const float* __restrict__ d_b,
    float* __restrict__ d_out,
    float* __restrict__ d_save_mean,
    float* __restrict__ d_save_inv_std,
    int32_t D,
    float eps
) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(D);

    __shared__ float s_warp[kMaxWarps];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    float local_sum = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        local_sum += d_x[row_off + i];
    }
    const float sum_all = block_reduce_sum(local_sum, s_warp);
    if (threadIdx.x == 0) {
        s_mean = sum_all / static_cast<float>(D);
    }
    __syncthreads();

    const float mean = s_mean;
    float local_var = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float diff = d_x[row_off + i] - mean;
        local_var += diff * diff;
    }
    const float var_all = block_reduce_sum(local_var, s_warp);
    if (threadIdx.x == 0) {
        const float inv_std = rsqrtf((var_all / static_cast<float>(D)) + eps);
        s_inv_std = inv_std;
        d_save_mean[t] = mean;
        d_save_inv_std[t] = inv_std;
    }
    __syncthreads();

    const float inv_std = s_inv_std;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float y = (d_x[row_off + i] - mean) * inv_std;
        if (d_w != nullptr) y *= d_w[i];
        if (d_b != nullptr) y += d_b[i];
        d_out[row_off + i] = y;
    }
}

__global__ void layernorm_bwd_f32_kernel(
    const float* __restrict__ d_grad_out,
    const float* __restrict__ d_x,
    const float* __restrict__ d_w,
    const float* __restrict__ d_save_mean,
    const float* __restrict__ d_save_inv_std,
    float* __restrict__ d_grad_x,
    float* __restrict__ d_grad_w,
    float* __restrict__ d_grad_b,
    int32_t D
) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(D);

    __shared__ float s_warp1[kMaxWarps];
    __shared__ float s_warp2[kMaxWarps];
    __shared__ float s_sum_dyw;
    __shared__ float s_sum_dyw_xhat;

    const float mean = d_save_mean[t];
    const float inv_std = d_save_inv_std[t];

    float l_sum1 = 0.0f;
    float l_sum2 = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float dy = d_grad_out[row_off + i];
        const float w = d_w ? d_w[i] : 1.0f;
        const float xhat = (d_x[row_off + i] - mean) * inv_std;
        const float dyw = dy * w;
        l_sum1 += dyw;
        l_sum2 += dyw * xhat;
    }
    const float sum1 = block_reduce_sum(l_sum1, s_warp1);
    const float sum2 = block_reduce_sum(l_sum2, s_warp2);
    if (threadIdx.x == 0) {
        s_sum_dyw = sum1;
        s_sum_dyw_xhat = sum2;
    }
    __syncthreads();

    const float inv_D = 1.0f / static_cast<float>(D);
    const float sum_dyw = s_sum_dyw;
    const float sum_dyw_xhat = s_sum_dyw_xhat;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float dy = d_grad_out[row_off + i];
        const float w = d_w ? d_w[i] : 1.0f;
        const float xhat = (d_x[row_off + i] - mean) * inv_std;
        const float dyw = dy * w;
        d_grad_x[row_off + i] =
            (inv_std * inv_D) * (static_cast<float>(D) * dyw - sum_dyw - xhat * sum_dyw_xhat);
        if (d_grad_w != nullptr) {
            atomicAdd(&d_grad_w[i], dy * xhat);
        }
        if (d_grad_b != nullptr) {
            atomicAdd(&d_grad_b[i], dy);
        }
    }
}

__global__ void swiglu_fwd_f32_kernel(
    const float* __restrict__ d_gate,
    const float* __restrict__ d_up,
    float* __restrict__ d_out,
    size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = d_gate[i];
        const float u = d_up[i];
        const float sig = 1.0f / (1.0f + expf(-g));
        d_out[i] = (g * sig) * u;
    }
}

__global__ void swiglu_bwd_f32_kernel(
    const float* __restrict__ d_grad_out,
    const float* __restrict__ d_gate,
    const float* __restrict__ d_up,
    float* __restrict__ d_grad_gate,
    float* __restrict__ d_grad_up,
    size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float dy = d_grad_out[i];
        const float g = d_gate[i];
        const float u = d_up[i];
        const float sig = 1.0f / (1.0f + expf(-g));
        const float silu = g * sig;
        const float dsilu_dg = sig * (1.0f + g * (1.0f - sig));
        d_grad_gate[i] = dy * u * dsilu_dg;
        d_grad_up[i] = dy * silu;
    }
}

__global__ void add_code_emb_fwd_f32_kernel(
    const float* __restrict__ d_in,
    const float* __restrict__ d_code_emb,
    const int32_t* __restrict__ d_codes,
    int32_t q,
    int32_t codebook_size,
    float* __restrict__ d_out,
    int32_t D
) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(D);
    const int32_t c = d_codes ? d_codes[t] : -1;
    const bool valid = (d_code_emb != nullptr) && (c >= 0) && (c < codebook_size);
    const float* emb_row = valid
        ? (d_code_emb +
           (static_cast<size_t>(q) * static_cast<size_t>(codebook_size) + static_cast<size_t>(c)) *
               static_cast<size_t>(D))
        : nullptr;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        d_out[row_off + i] = d_in[row_off + i] + (valid ? emb_row[i] : 0.0f);
    }
}

__global__ void add_code_emb_bwd_f32_kernel(
    const float* __restrict__ d_grad_out,
    const int32_t* __restrict__ d_codes,
    int32_t q,
    int32_t codebook_size,
    float* __restrict__ d_grad_code_emb,
    int32_t D
) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t c = d_codes ? d_codes[t] : -1;
    if (c < 0 || c >= codebook_size || d_grad_code_emb == nullptr) {
        return;
    }
    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(D);
    float* emb_grad_row =
        d_grad_code_emb +
        (static_cast<size_t>(q) * static_cast<size_t>(codebook_size) + static_cast<size_t>(c)) *
            static_cast<size_t>(D);
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        atomicAdd(&emb_grad_row[i], d_grad_out[row_off + i]);
    }
}

__global__ void masked_ce_fwd_bwd_f32_kernel(
    const float* __restrict__ d_logits,
    const int32_t* __restrict__ d_targets,
    float loss_scale,
    float* __restrict__ d_loss_sum,
    float* __restrict__ d_grad_logits,
    int32_t K
) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(K);
    const int32_t tgt = d_targets[t];

    if (tgt < 0 || tgt >= K) {
        for (int32_t k = threadIdx.x; k < K; k += blockDim.x) {
            d_grad_logits[row_off + k] = 0.0f;
        }
        return;
    }

    __shared__ float s_warp[kMaxWarps];
    __shared__ float s_max;
    __shared__ float s_sum;

    float local_max = -INFINITY;
    for (int32_t k = threadIdx.x; k < K; k += blockDim.x) {
        local_max = fmaxf(local_max, d_logits[row_off + k]);
    }
    const float max_v = block_reduce_max(local_max, s_warp);
    if (threadIdx.x == 0) {
        s_max = max_v;
    }
    __syncthreads();

    const float row_max = s_max;
    float local_sum = 0.0f;
    for (int32_t k = threadIdx.x; k < K; k += blockDim.x) {
        local_sum += expf(d_logits[row_off + k] - row_max);
    }
    const float sum_exp = block_reduce_sum(local_sum, s_warp);
    if (threadIdx.x == 0) {
        s_sum = sum_exp;
        const float log_z = row_max + logf(sum_exp);
        const float loss_t = log_z - d_logits[row_off + tgt];
        atomicAdd(d_loss_sum, loss_t * loss_scale);
    }
    __syncthreads();

    const float inv_sum = 1.0f / s_sum;
    for (int32_t k = threadIdx.x; k < K; k += blockDim.x) {
        const float prob = expf(d_logits[row_off + k] - row_max) * inv_sum;
        const float g = (prob - (k == tgt ? 1.0f : 0.0f)) * loss_scale;
        d_grad_logits[row_off + k] = g;
    }
}

__global__ void add_f32_kernel(float* dst, const float* src, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += src[i];
    }
}

} // namespace

cudaError_t launch_talker_cond_fusion_ln0_fwd_f32(
    const float* d_proj_hidden,
    const uint16_t* d_emb_base_bf16,
    const float* d_acoustic_emb,
    const int32_t* d_text_tokens,
    const int32_t* d_prev_codes,
    int32_t vocab_size,
    int32_t num_codebooks,
    int32_t codebook_size,
    const float* d_ln0_w,
    const float* d_ln0_b,
    float* d_pre_ln_u,
    float* d_save_mean,
    float* d_save_inv_std,
    float* d_out,
    int32_t T,
    int32_t D,
    float eps,
    bool apply_ln0,
    cudaStream_t stream,
    float text_scale,
    float acoustic_scale
) {
    if (T <= 0 || D <= 0) return cudaErrorInvalidValue;
    talker_cond_fusion_ln0_fwd_kernel<<<T, kBlockThreads, 0, stream>>>(
        d_proj_hidden, d_emb_base_bf16, d_acoustic_emb, d_text_tokens, d_prev_codes,
        vocab_size, num_codebooks, codebook_size, d_ln0_w, d_ln0_b,
        d_pre_ln_u, d_save_mean, d_save_inv_std, d_out, D, eps, apply_ln0,
        text_scale, acoustic_scale
    );
    return cudaGetLastError();
}

cudaError_t launch_talker_cond_fusion_ln0_bwd_f32(
    const float* d_grad_out,
    const int32_t* d_prev_codes,
    int32_t num_codebooks,
    int32_t codebook_size,
    const float* d_ln0_w,
    const float* d_pre_ln_u,
    const float* d_save_mean,
    const float* d_save_inv_std,
    float* d_grad_proj_hidden,
    float* d_grad_acoustic_emb,
    int32_t T,
    int32_t D,
    bool apply_ln0,
    cudaStream_t stream,
    float acoustic_scale,
    const int32_t* d_text_tokens,
    int32_t vocab_size,
    float* d_grad_text_emb,
    float text_scale
) {
    if (T <= 0 || D <= 0) return cudaErrorInvalidValue;
    talker_cond_fusion_ln0_bwd_kernel<<<T, kBlockThreads, 0, stream>>>(
        d_grad_out, d_prev_codes, num_codebooks, codebook_size, d_ln0_w,
        d_pre_ln_u, d_save_mean, d_save_inv_std, d_grad_proj_hidden, d_grad_acoustic_emb,
        D, apply_ln0, acoustic_scale, d_text_tokens, vocab_size, d_grad_text_emb, text_scale
    );
    return cudaGetLastError();
}

cudaError_t launch_layernorm_fwd_f32(
    const float* d_x,
    const float* d_w,
    const float* d_b,
    float* d_out,
    float* d_save_mean,
    float* d_save_inv_std,
    int32_t T,
    int32_t D,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0 || D <= 0) return cudaErrorInvalidValue;
    layernorm_fwd_f32_kernel<<<T, kBlockThreads, 0, stream>>>(
        d_x, d_w, d_b, d_out, d_save_mean, d_save_inv_std, D, eps
    );
    return cudaGetLastError();
}

cudaError_t launch_layernorm_bwd_f32(
    const float* d_grad_out,
    const float* d_x,
    const float* d_w,
    const float* d_save_mean,
    const float* d_save_inv_std,
    float* d_grad_x,
    float* d_grad_w,
    float* d_grad_b,
    int32_t T,
    int32_t D,
    cudaStream_t stream
) {
    if (T <= 0 || D <= 0) return cudaErrorInvalidValue;
    layernorm_bwd_f32_kernel<<<T, kBlockThreads, 0, stream>>>(
        d_grad_out, d_x, d_w, d_save_mean, d_save_inv_std,
        d_grad_x, d_grad_w, d_grad_b, D
    );
    return cudaGetLastError();
}

cudaError_t launch_swiglu_fwd_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int32_t T,
    int32_t D_ffn,
    cudaStream_t stream
) {
    if (T <= 0 || D_ffn <= 0) return cudaErrorInvalidValue;
    const size_t n = static_cast<size_t>(T) * static_cast<size_t>(D_ffn);
    const int grid = static_cast<int>((n + kBlockThreads - 1) / kBlockThreads);
    swiglu_fwd_f32_kernel<<<grid, kBlockThreads, 0, stream>>>(d_gate, d_up, d_out, n);
    return cudaGetLastError();
}

cudaError_t launch_swiglu_bwd_f32(
    const float* d_grad_out,
    const float* d_gate,
    const float* d_up,
    float* d_grad_gate,
    float* d_grad_up,
    int32_t T,
    int32_t D_ffn,
    cudaStream_t stream
) {
    if (T <= 0 || D_ffn <= 0) return cudaErrorInvalidValue;
    const size_t n = static_cast<size_t>(T) * static_cast<size_t>(D_ffn);
    const int grid = static_cast<int>((n + kBlockThreads - 1) / kBlockThreads);
    swiglu_bwd_f32_kernel<<<grid, kBlockThreads, 0, stream>>>(
        d_grad_out, d_gate, d_up, d_grad_gate, d_grad_up, n
    );
    return cudaGetLastError();
}

cudaError_t launch_add_code_emb_fwd_f32(
    const float* d_in,
    const float* d_code_emb,
    const int32_t* d_codes,
    int32_t q,
    int32_t codebook_size,
    float* d_out,
    int32_t T,
    int32_t D,
    cudaStream_t stream
) {
    if (T <= 0 || D <= 0) return cudaErrorInvalidValue;
    add_code_emb_fwd_f32_kernel<<<T, kBlockThreads, 0, stream>>>(
        d_in, d_code_emb, d_codes, q, codebook_size, d_out, D
    );
    return cudaGetLastError();
}

cudaError_t launch_add_code_emb_bwd_f32(
    const float* d_grad_out,
    const int32_t* d_codes,
    int32_t q,
    int32_t codebook_size,
    float* d_grad_code_emb,
    int32_t T,
    int32_t D,
    cudaStream_t stream
) {
    if (T <= 0 || D <= 0) return cudaErrorInvalidValue;
    add_code_emb_bwd_f32_kernel<<<T, kBlockThreads, 0, stream>>>(
        d_grad_out, d_codes, q, codebook_size, d_grad_code_emb, D
    );
    return cudaGetLastError();
}

cudaError_t launch_masked_ce_fwd_bwd_f32(
    const float* d_logits,
    const int32_t* d_targets,
    float loss_scale,
    float* d_loss_sum,
    float* d_grad_logits,
    int32_t T,
    int32_t K,
    cudaStream_t stream
) {
    if (T <= 0 || K <= 0) return cudaErrorInvalidValue;
    masked_ce_fwd_bwd_f32_kernel<<<T, kBlockThreads, 0, stream>>>(
        d_logits, d_targets, loss_scale, d_loss_sum, d_grad_logits, K
    );
    return cudaGetLastError();
}

cudaError_t launch_add_f32(
    float* d_dst,
    const float* d_src,
    size_t n,
    cudaStream_t stream
) {
    if (n == 0) return cudaSuccess;
    const int grid = static_cast<int>((n + kBlockThreads - 1) / kBlockThreads);
    add_f32_kernel<<<grid, kBlockThreads, 0, stream>>>(d_dst, d_src, n);
    return cudaGetLastError();
}

} // namespace cuda
} // namespace duplex
