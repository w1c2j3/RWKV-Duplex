#include "duplex_train_ops.cuh"

#include <math.h>

namespace duplex {
namespace cuda {

namespace {

constexpr int kTrainBlockThreads = 256;
constexpr int kMaxWarps = 32;

__device__ __forceinline__ float warp_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ void block_reduce_2sums(
    float v0,
    float v1,
    float* s_w0,
    float* s_w1,
    float* out0,
    float* out1
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    v0 = warp_sum(v0);
    v1 = warp_sum(v1);
    if (lane == 0) {
        s_w0[warp_id] = v0;
        s_w1[warp_id] = v1;
    }
    __syncthreads();

    if (warp_id == 0) {
        float w0 = (lane < num_warps) ? s_w0[lane] : 0.0f;
        float w1 = (lane < num_warps) ? s_w1[lane] : 0.0f;
        w0 = warp_sum(w0);
        w1 = warp_sum(w1);
        if (lane == 0) {
            *out0 = w0;
            *out1 = w1;
        }
    }
    __syncthreads();
}

__device__ void block_reduce_3sums(
    float v0,
    float v1,
    float v2,
    float* s_w0,
    float* s_w1,
    float* s_w2,
    float* out0,
    float* out1,
    float* out2
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    v0 = warp_sum(v0);
    v1 = warp_sum(v1);
    v2 = warp_sum(v2);
    if (lane == 0) {
        s_w0[warp_id] = v0;
        s_w1[warp_id] = v1;
        s_w2[warp_id] = v2;
    }
    __syncthreads();

    if (warp_id == 0) {
        float w0 = (lane < num_warps) ? s_w0[lane] : 0.0f;
        float w1 = (lane < num_warps) ? s_w1[lane] : 0.0f;
        float w2 = (lane < num_warps) ? s_w2[lane] : 0.0f;
        w0 = warp_sum(w0);
        w1 = warp_sum(w1);
        w2 = warp_sum(w2);
        if (lane == 0) {
            *out0 = w0;
            *out1 = w1;
            *out2 = w2;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float emb_to_float(float x) {
    return x;
}

__device__ __forceinline__ float emb_to_float(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <typename EmbT>
__device__ __forceinline__ float fetch_emb_elem(
    const EmbT* d_emb_base,
    const float* d_emb_control,
    int32_t tok,
    int32_t vocab_size,
    int32_t control_base,
    int32_t num_control,
    int32_t C,
    int32_t col
) {
    if (d_emb_control != nullptr && tok >= control_base && tok < control_base + num_control) {
        return d_emb_control[static_cast<size_t>(tok - control_base) * C + col];
    }
    if (d_emb_base != nullptr && tok >= 0 && tok < vocab_size) {
        return emb_to_float(d_emb_base[static_cast<size_t>(tok) * C + col]);
    }
    return 0.0f;
}

__global__ void fp16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __half2float(src[idx]);
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16_rn(src[idx]);
    }
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __bfloat162float(src[idx]);
    }
}

__global__ void scale_f32_kernel(float* __restrict__ buf, size_t n, float scale) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        buf[idx] *= scale;
    }
}

__global__ void head_control_grad_bf16_f32_kernel(
    const __nv_bfloat16* __restrict__ d_grad_logits,
    const __nv_bfloat16* __restrict__ d_final_norm,
    float* __restrict__ d_grad_head_control,
    int32_t N,
    int32_t V,
    int32_t C,
    int32_t control_token_base,
    int32_t num_control
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(num_control) * C;
    if (idx >= total) return;

    const int32_t k = static_cast<int32_t>(idx / C);
    const int32_t c = static_cast<int32_t>(idx % C);
    const int32_t tok = control_token_base + k;
    float acc = 0.0f;
    for (int32_t n = 0; n < N; ++n) {
        const float dy = __bfloat162float(d_grad_logits[static_cast<size_t>(n) * V + tok]);
        const float x = __bfloat162float(d_final_norm[static_cast<size_t>(n) * C + c]);
        acc = fmaf(dy, x, acc);
    }
    d_grad_head_control[idx] = acc;
}

__global__ void add_bias_silu_fwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ pre_act,
    float* __restrict__ y,
    int32_t N,
    int32_t D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * D;
    if (idx < total) {
        const int32_t d = static_cast<int32_t>(idx % D);
        const float z = x[idx] + (bias ? bias[d] : 0.0f);
        pre_act[idx] = z;
        const float s = 1.0f / (1.0f + expf(-z));
        y[idx] = z * s;
    }
}

__global__ void silu_bwd_bias_grad_kernel(
    const float* __restrict__ dy,
    const float* __restrict__ pre_act,
    float* __restrict__ dx,
    float* __restrict__ d_bias,
    int32_t N,
    int32_t D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * D;
    if (idx < total) {
        const int32_t d = static_cast<int32_t>(idx % D);
        const float z = pre_act[idx];
        const float s = 1.0f / (1.0f + expf(-z));
        const float dsilu = s * (1.0f + z * (1.0f - s));
        const float g = dy[idx] * dsilu;
        dx[idx] = g;
        if (d_bias != nullptr) {
            atomicAdd(&d_bias[d], g);
        }
    }
}

__global__ void add_bias_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t N,
    int32_t D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * D;
    if (idx < total) {
        const int32_t d = static_cast<int32_t>(idx % D);
        y[idx] = x[idx] + (bias ? bias[d] : 0.0f);
    }
}

__global__ void bias_grad_kernel(
    const float* __restrict__ dy,
    float* __restrict__ d_bias,
    int32_t N,
    int32_t D
) {
    const int32_t d = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d < D) {
        float acc = 0.0f;
        for (int32_t n = 0; n < N; ++n) {
            acc += dy[static_cast<size_t>(n) * D + d];
        }
        d_bias[d] = acc;
    }
}

template <typename EmbT>
__global__ void modality_fusion_ln0_fwd_train_kernel(
    const float* __restrict__ d_audio_proj,
    const EmbT* __restrict__ d_emb_base,
    const float* __restrict__ d_emb_control,
    const int32_t* __restrict__ d_prev_text,
    const int32_t* __restrict__ d_prev_tool,
    int32_t vocab_size,
    int32_t control_token_base,
    int32_t num_control,
    const float* __restrict__ d_fusion_scalars,
    const float* __restrict__ d_ln0_weight,
    const float* __restrict__ d_ln0_bias,
    float* __restrict__ d_pre_ln_u,
    float* __restrict__ d_save_mean,
    float* __restrict__ d_save_inv_std,
    float* __restrict__ d_out_x0,
    int32_t C,
    float eps,
    bool apply_ln0
) {
    extern __shared__ float smem[];
    float* s_w0 = smem;
    float* s_w1 = smem + kMaxWarps;
    float* s_mean = smem + 2 * kMaxWarps;
    float* s_inv_std = smem + 2 * kMaxWarps + 1;
    float* s_u = smem + 2 * kMaxWarps + 2;

    const int32_t n = static_cast<int32_t>(blockIdx.x);
    const size_t row_off = static_cast<size_t>(n) * C;
    const int32_t prev_t = d_prev_text ? d_prev_text[n] : -1;
    const int32_t prev_f = d_prev_tool ? d_prev_tool[n] : -1;
    const float alpha = d_fusion_scalars[0];
    const float beta = d_fusion_scalars[1];
    const float gamma = d_fusion_scalars[2];

    float local_sum = 0.0f;

    for (int32_t i = threadIdx.x; i < C; i += blockDim.x) {
        const float a = d_audio_proj ? d_audio_proj[row_off + i] : 0.0f;
        const float et = fetch_emb_elem(
            d_emb_base, d_emb_control, prev_t, vocab_size, control_token_base, num_control, C, i);
        const float ef = (gamma != 0.0f)
            ? fetch_emb_elem(d_emb_base, d_emb_control, prev_f, vocab_size, control_token_base, num_control, C, i)
            : 0.0f;
        const float u = alpha * a + beta * et + gamma * ef;

        if (d_pre_ln_u != nullptr) {
            d_pre_ln_u[row_off + i] = u;
        }
        if (apply_ln0) {
            s_u[i] = u;
            local_sum += u;
        } else {
            d_out_x0[row_off + i] = u;
        }
    }

    if (!apply_ln0) {
        if (threadIdx.x == 0) {
            if (d_save_mean) d_save_mean[n] = 0.0f;
            if (d_save_inv_std) d_save_inv_std[n] = 1.0f;
        }
        return;
    }

    float sum_all = 0.0f;
    float dummy_sq = 0.0f;
    block_reduce_2sums(local_sum, 0.0f, s_w0, s_w1, &sum_all, &dummy_sq);
    if (threadIdx.x == 0) {
        *s_mean = sum_all / static_cast<float>(C);
    }
    __syncthreads();
    const float mean = *s_mean;

    float local_var = 0.0f;
    for (int32_t i = threadIdx.x; i < C; i += blockDim.x) {
        const float d = s_u[i] - mean;
        local_var += d * d;
    }
    float sum_var = 0.0f;
    block_reduce_2sums(local_var, 0.0f, s_w0, s_w1, &sum_var, &dummy_sq);

    if (threadIdx.x == 0) {
        const float inv_std = rsqrtf((sum_var / static_cast<float>(C)) + eps);
        *s_inv_std = inv_std;
        if (d_save_mean) d_save_mean[n] = mean;
        if (d_save_inv_std) d_save_inv_std[n] = inv_std;
    }
    __syncthreads();

    const float inv_std = *s_inv_std;
    for (int32_t i = threadIdx.x; i < C; i += blockDim.x) {
        float y = (s_u[i] - mean) * inv_std;
        if (d_ln0_weight) y *= d_ln0_weight[i];
        if (d_ln0_bias) y += d_ln0_bias[i];
        d_out_x0[row_off + i] = y;
    }
}

template <typename EmbT>
__global__ void modality_fusion_ln0_bwd_train_kernel(
    const float* __restrict__ d_grad_x0,
    const float* __restrict__ d_audio_proj,
    const EmbT* __restrict__ d_emb_base,
    const float* __restrict__ d_emb_control,
    const int32_t* __restrict__ d_prev_text,
    const int32_t* __restrict__ d_prev_tool,
    int32_t vocab_size,
    int32_t control_token_base,
    int32_t num_control,
    const float* __restrict__ d_fusion_scalars,
    const float* __restrict__ d_ln0_weight,
    const float* __restrict__ d_pre_ln_u,
    const float* __restrict__ d_save_mean,
    const float* __restrict__ d_save_inv_std,
    float* __restrict__ d_grad_audio_proj,
    float* __restrict__ d_grad_fusion_scalars,
    float* __restrict__ d_grad_emb_control,
    float* __restrict__ d_grad_ln0_weight,
    float* __restrict__ d_grad_ln0_bias,
    int32_t C,
    bool apply_ln0
) {
    extern __shared__ float smem[];
    float* s_w0 = smem;
    float* s_w1 = smem + kMaxWarps;
    float* s_w2 = smem + 2 * kMaxWarps;
    float* s_r0 = smem + 3 * kMaxWarps;
    float* s_r1 = smem + 3 * kMaxWarps + 1;
    float* s_r2 = smem + 3 * kMaxWarps + 2;

    const int32_t n = static_cast<int32_t>(blockIdx.x);
    const size_t row_off = static_cast<size_t>(n) * C;
    const int32_t prev_t = d_prev_text ? d_prev_text[n] : -1;
    const int32_t prev_f = d_prev_tool ? d_prev_tool[n] : -1;
    const float alpha = d_fusion_scalars[0];
    const float beta = d_fusion_scalars[1];
    const float gamma = d_fusion_scalars[2];

    const float mean = apply_ln0 ? d_save_mean[n] : 0.0f;
    const float inv_std = apply_ln0 ? d_save_inv_std[n] : 1.0f;

    float sum_dy_w = 0.0f;
    float sum_dy_w_xhat = 0.0f;

    if (apply_ln0) {
        for (int32_t i = threadIdx.x; i < C; i += blockDim.x) {
            const float dy = d_grad_x0[row_off + i];
            const float xhat = (d_pre_ln_u[row_off + i] - mean) * inv_std;
            const float w = d_ln0_weight ? d_ln0_weight[i] : 1.0f;
            const float dy_w = dy * w;
            sum_dy_w += dy_w;
            sum_dy_w_xhat += dy_w * xhat;
            if (d_grad_ln0_weight) atomicAdd(&d_grad_ln0_weight[i], dy * xhat);
            if (d_grad_ln0_bias) atomicAdd(&d_grad_ln0_bias[i], dy);
        }
        block_reduce_2sums(sum_dy_w, sum_dy_w_xhat, s_w0, s_w1, s_r0, s_r1);
    }

    const float total_dy_w = apply_ln0 ? *s_r0 : 0.0f;
    const float total_dy_w_xhat = apply_ln0 ? *s_r1 : 0.0f;
    const float inv_C = 1.0f / static_cast<float>(C);

    float local_da = 0.0f;
    float local_db = 0.0f;
    float local_dg = 0.0f;

    const bool text_is_ctrl = (d_grad_emb_control != nullptr) &&
                              (prev_t >= control_token_base) &&
                              (prev_t < control_token_base + num_control);
    const bool tool_is_ctrl = (d_grad_emb_control != nullptr) &&
                              (prev_f >= control_token_base) &&
                              (prev_f < control_token_base + num_control);

    for (int32_t i = threadIdx.x; i < C; i += blockDim.x) {
        const float dy = d_grad_x0[row_off + i];
        float du = dy;
        if (apply_ln0) {
            const float xhat = (d_pre_ln_u[row_off + i] - mean) * inv_std;
            const float w = d_ln0_weight ? d_ln0_weight[i] : 1.0f;
            const float dy_w = dy * w;
            du = (inv_std * inv_C) * (static_cast<float>(C) * dy_w - total_dy_w - xhat * total_dy_w_xhat);
        }

        if (d_grad_audio_proj) {
            d_grad_audio_proj[row_off + i] = alpha * du;
        }
        const float a = d_audio_proj ? d_audio_proj[row_off + i] : 0.0f;
        const float et = fetch_emb_elem(
            d_emb_base, d_emb_control, prev_t, vocab_size, control_token_base, num_control, C, i);
        const float ef = fetch_emb_elem(
            d_emb_base, d_emb_control, prev_f, vocab_size, control_token_base, num_control, C, i);

        local_da += du * a;
        local_db += du * et;
        local_dg += du * ef;

        if (text_is_ctrl) {
            atomicAdd(&d_grad_emb_control[static_cast<size_t>(prev_t - control_token_base) * C + i], beta * du);
        }
        if (tool_is_ctrl && gamma != 0.0f) {
            atomicAdd(&d_grad_emb_control[static_cast<size_t>(prev_f - control_token_base) * C + i], gamma * du);
        }
    }

    if (d_grad_fusion_scalars != nullptr) {
        block_reduce_3sums(local_da, local_db, local_dg, s_w0, s_w1, s_w2, s_r0, s_r1, s_r2);
        if (threadIdx.x == 0) {
            atomicAdd(&d_grad_fusion_scalars[0], *s_r0);
            atomicAdd(&d_grad_fusion_scalars[1], *s_r1);
            atomicAdd(&d_grad_fusion_scalars[2], *s_r2);
        }
    }
}

__global__ void weighted_ce_fwd_bwd_kernel(
    const float* __restrict__ d_logits,
    const int32_t* __restrict__ d_targets,
    const float* __restrict__ d_weights,
    float inv_weight_sum,
    float* __restrict__ d_loss_out,
    float* __restrict__ d_grad_logits,
    int32_t V
) {
    __shared__ float s_warp[kMaxWarps];
    __shared__ float s_scalar;

    const int32_t n = static_cast<int32_t>(blockIdx.x);
    const int32_t tgt = d_targets[n];
    const float w = d_weights ? d_weights[n] : 1.0f;
    const size_t row_off = static_cast<size_t>(n) * V;

    if (tgt < 0 || tgt >= V || w <= 0.0f) {
        if (d_grad_logits != nullptr) {
            for (int32_t v = threadIdx.x; v < V; v += blockDim.x) {
                d_grad_logits[row_off + v] = 0.0f;
            }
        }
        return;
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    // 1. Max logit across V
    float local_max = -INFINITY;
    for (int32_t v = tid; v < V; v += blockDim.x) {
        local_max = fmaxf(local_max, d_logits[row_off + v]);
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_warp[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float m = (lane < num_warps) ? s_warp[lane] : -INFINITY;
        m = warp_max(m);
        if (lane == 0) s_scalar = m;
    }
    __syncthreads();
    const float max_logit = s_scalar;

    // 2. Sum of exp(logit - max_logit)
    float local_sum = 0.0f;
    for (int32_t v = tid; v < V; v += blockDim.x) {
        local_sum += expf(d_logits[row_off + v] - max_logit);
    }
    local_sum = warp_sum(local_sum);
    if (lane == 0) s_warp[warp_id] = local_sum;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < num_warps) ? s_warp[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_scalar = s;
    }
    __syncthreads();

    const float log_z = max_logit + logf(s_scalar);
    const float scale = w * inv_weight_sum;

    if (tid == 0 && d_loss_out != nullptr) {
        const float nll = (log_z - d_logits[row_off + tgt]) * scale;
        atomicAdd(d_loss_out, nll);
    }

    if (d_grad_logits != nullptr) {
        for (int32_t v = tid; v < V; v += blockDim.x) {
            const float prob = expf(d_logits[row_off + v] - log_z);
            const float indicator = (v == tgt) ? 1.0f : 0.0f;
            d_grad_logits[row_off + v] = (prob - indicator) * scale;
        }
    }
}

__global__ void adamw_step_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    size_t num_elems,
    float lr,
    float beta1,
    float beta2,
    float inv_bc1,
    float inv_bc2,
    float eps,
    float weight_decay
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < num_elems) {
        const float g = grad[idx];
        const float m_new = beta1 * m[idx] + (1.0f - beta1) * g;
        const float v_new = beta2 * v[idx] + (1.0f - beta2) * g * g;
        m[idx] = m_new;
        v[idx] = v_new;
        const float m_hat = m_new * inv_bc1;
        const float v_hat = v_new * inv_bc2;
        const float p = param[idx] * (1.0f - lr * weight_decay);
        param[idx] = p - lr * m_hat / (sqrtf(v_hat) + eps);
    }
}

template <typename EmbT>
cudaError_t launch_modality_fusion_ln0_fwd_train_impl(
    const float* d_audio_proj,
    const EmbT* d_emb_base,
    const float* d_emb_control,
    const int32_t* d_prev_text,
    const int32_t* d_prev_tool,
    int32_t vocab_size,
    int32_t control_token_base,
    int32_t num_control,
    const float* d_fusion_scalars,
    const float* d_ln0_weight,
    const float* d_ln0_bias,
    float* d_pre_ln_u,
    float* d_save_mean,
    float* d_save_inv_std,
    float* d_out_x0,
    int32_t N,
    int32_t C,
    float eps,
    bool apply_ln0,
    cudaStream_t stream
) {
    if (N <= 0 || C <= 0 || d_out_x0 == nullptr || d_fusion_scalars == nullptr) {
        return cudaErrorInvalidValue;
    }
    const size_t smem_bytes = apply_ln0
        ? static_cast<size_t>(2 * kMaxWarps + 2 + C) * sizeof(float)
        : static_cast<size_t>(2 * kMaxWarps + 2) * sizeof(float);
    modality_fusion_ln0_fwd_train_kernel<EmbT><<<N, kTrainBlockThreads, smem_bytes, stream>>>(
        d_audio_proj, d_emb_base, d_emb_control, d_prev_text, d_prev_tool,
        vocab_size, control_token_base, num_control, d_fusion_scalars,
        d_ln0_weight, d_ln0_bias, d_pre_ln_u, d_save_mean, d_save_inv_std,
        d_out_x0, C, eps, apply_ln0
    );
    return cudaGetLastError();
}

template <typename EmbT>
cudaError_t launch_modality_fusion_ln0_bwd_train_impl(
    const float* d_grad_x0,
    const float* d_audio_proj,
    const EmbT* d_emb_base,
    const float* d_emb_control,
    const int32_t* d_prev_text,
    const int32_t* d_prev_tool,
    int32_t vocab_size,
    int32_t control_token_base,
    int32_t num_control,
    const float* d_fusion_scalars,
    const float* d_ln0_weight,
    const float* d_pre_ln_u,
    const float* d_save_mean,
    const float* d_save_inv_std,
    float* d_grad_audio_proj,
    float* d_grad_fusion_scalars,
    float* d_grad_emb_control,
    float* d_grad_ln0_weight,
    float* d_grad_ln0_bias,
    int32_t N,
    int32_t C,
    bool apply_ln0,
    cudaStream_t stream
) {
    if (N <= 0 || C <= 0 || d_grad_x0 == nullptr || d_fusion_scalars == nullptr) {
        return cudaErrorInvalidValue;
    }
    auto zero_buf = [stream](float* ptr, size_t elems) -> cudaError_t {
        if (ptr != nullptr && elems > 0) {
            return cudaMemsetAsync(ptr, 0, elems * sizeof(float), stream);
        }
        return cudaSuccess;
    };
    cudaError_t err = cudaSuccess;
    if ((err = zero_buf(d_grad_fusion_scalars, 3)) != cudaSuccess) return err;
    if ((err = zero_buf(d_grad_emb_control, static_cast<size_t>(num_control) * C)) != cudaSuccess) return err;
    if ((err = zero_buf(d_grad_ln0_weight, static_cast<size_t>(C))) != cudaSuccess) return err;
    if ((err = zero_buf(d_grad_ln0_bias, static_cast<size_t>(C))) != cudaSuccess) return err;

    const size_t smem_bytes = static_cast<size_t>(3 * kMaxWarps + 3) * sizeof(float);
    modality_fusion_ln0_bwd_train_kernel<EmbT><<<N, kTrainBlockThreads, smem_bytes, stream>>>(
        d_grad_x0, d_audio_proj, d_emb_base, d_emb_control, d_prev_text, d_prev_tool,
        vocab_size, control_token_base, num_control, d_fusion_scalars, d_ln0_weight,
        d_pre_ln_u, d_save_mean, d_save_inv_std, d_grad_audio_proj,
        d_grad_fusion_scalars, d_grad_emb_control, d_grad_ln0_weight, d_grad_ln0_bias,
        C, apply_ln0
    );
    return cudaGetLastError();
}

} // namespace

cudaError_t launch_fp16_to_f32(
    const __half* d_src,
    float* d_dst,
    size_t num_elems,
    cudaStream_t stream
) {
    if (num_elems == 0) return cudaSuccess;
    const int blocks = static_cast<int>((num_elems + kTrainBlockThreads - 1) / kTrainBlockThreads);
    fp16_to_f32_kernel<<<blocks, kTrainBlockThreads, 0, stream>>>(d_src, d_dst, num_elems);
    return cudaGetLastError();
}

cudaError_t launch_f32_to_bf16(
    const float* d_src,
    __nv_bfloat16* d_dst,
    size_t num_elems,
    cudaStream_t stream
) {
    if (num_elems == 0) return cudaSuccess;
    const int blocks = static_cast<int>((num_elems + kTrainBlockThreads - 1) / kTrainBlockThreads);
    f32_to_bf16_kernel<<<blocks, kTrainBlockThreads, 0, stream>>>(d_src, d_dst, num_elems);
    return cudaGetLastError();
}

cudaError_t launch_bf16_to_f32(
    const __nv_bfloat16* d_src,
    float* d_dst,
    size_t num_elems,
    cudaStream_t stream
) {
    if (num_elems == 0) return cudaSuccess;
    const int blocks = static_cast<int>((num_elems + kTrainBlockThreads - 1) / kTrainBlockThreads);
    bf16_to_f32_kernel<<<blocks, kTrainBlockThreads, 0, stream>>>(d_src, d_dst, num_elems);
    return cudaGetLastError();
}

cudaError_t launch_scale_f32(
    float* d_buf,
    size_t num_elems,
    float scale,
    cudaStream_t stream
) {
    if (num_elems == 0) return cudaSuccess;
    const int blocks = static_cast<int>((num_elems + kTrainBlockThreads - 1) / kTrainBlockThreads);
    scale_f32_kernel<<<blocks, kTrainBlockThreads, 0, stream>>>(d_buf, num_elems, scale);
    return cudaGetLastError();
}

cudaError_t launch_head_control_grad_bf16_f32(
    const __nv_bfloat16* d_grad_logits,
    const __nv_bfloat16* d_final_norm,
    float* d_grad_head_control,
    int32_t N,
    int32_t V,
    int32_t C,
    int32_t control_token_base,
    int32_t num_control,
    cudaStream_t stream
) {
    if (N <= 0 || V <= 0 || C <= 0 || num_control <= 0 || d_grad_head_control == nullptr) {
        return cudaErrorInvalidValue;
    }
    const size_t total = static_cast<size_t>(num_control) * C;
    const int blocks = static_cast<int>((total + kTrainBlockThreads - 1) / kTrainBlockThreads);
    head_control_grad_bf16_f32_kernel<<<blocks, kTrainBlockThreads, 0, stream>>>(
        d_grad_logits, d_final_norm, d_grad_head_control, N, V, C, control_token_base, num_control
    );
    return cudaGetLastError();
}

cudaError_t launch_add_bias_silu_fwd_f32(
    const float* d_x,
    const float* d_bias,
    float* d_pre_act_out,
    float* d_y_out,
    int32_t N,
    int32_t D,
    cudaStream_t stream
) {
    const size_t total = static_cast<size_t>(N) * D;
    if (total == 0) return cudaSuccess;
    const int blocks = static_cast<int>((total + kTrainBlockThreads - 1) / kTrainBlockThreads);
    add_bias_silu_fwd_kernel<<<blocks, kTrainBlockThreads, 0, stream>>>(
        d_x, d_bias, d_pre_act_out, d_y_out, N, D);
    return cudaGetLastError();
}

cudaError_t launch_silu_bwd_bias_grad_f32(
    const float* d_dy,
    const float* d_pre_act,
    float* d_dx,
    float* d_grad_bias,
    int32_t N,
    int32_t D,
    cudaStream_t stream
) {
    if (d_grad_bias != nullptr && D > 0) {
        cudaError_t err = cudaMemsetAsync(d_grad_bias, 0, static_cast<size_t>(D) * sizeof(float), stream);
        if (err != cudaSuccess) return err;
    }
    const size_t total = static_cast<size_t>(N) * D;
    if (total == 0) return cudaSuccess;
    const int blocks = static_cast<int>((total + kTrainBlockThreads - 1) / kTrainBlockThreads);
    silu_bwd_bias_grad_kernel<<<blocks, kTrainBlockThreads, 0, stream>>>(
        d_dy, d_pre_act, d_dx, d_grad_bias, N, D);
    return cudaGetLastError();
}

cudaError_t launch_add_bias_f32(
    const float* d_x,
    const float* d_bias,
    float* d_y_out,
    int32_t N,
    int32_t D,
    cudaStream_t stream
) {
    const size_t total = static_cast<size_t>(N) * D;
    if (total == 0) return cudaSuccess;
    const int blocks = static_cast<int>((total + kTrainBlockThreads - 1) / kTrainBlockThreads);
    add_bias_kernel<<<blocks, kTrainBlockThreads, 0, stream>>>(d_x, d_bias, d_y_out, N, D);
    return cudaGetLastError();
}

cudaError_t launch_bias_grad_f32(
    const float* d_dy,
    float* d_grad_bias,
    int32_t N,
    int32_t D,
    cudaStream_t stream
) {
    if (D <= 0 || d_grad_bias == nullptr) return cudaSuccess;
    const int blocks = (D + kTrainBlockThreads - 1) / kTrainBlockThreads;
    bias_grad_kernel<<<blocks, kTrainBlockThreads, 0, stream>>>(d_dy, d_grad_bias, N, D);
    return cudaGetLastError();
}

cudaError_t launch_modality_fusion_ln0_fwd_train(
    const float* d_audio_proj,
    const float* d_emb_base,
    const float* d_emb_control,
    const int32_t* d_prev_text,
    const int32_t* d_prev_tool,
    int32_t vocab_size,
    int32_t control_token_base,
    int32_t num_control,
    const float* d_fusion_scalars,
    const float* d_ln0_weight,
    const float* d_ln0_bias,
    float* d_pre_ln_u,
    float* d_save_mean,
    float* d_save_inv_std,
    float* d_out_x0,
    int32_t N,
    int32_t C,
    float eps,
    bool apply_ln0,
    cudaStream_t stream
) {
    return launch_modality_fusion_ln0_fwd_train_impl<float>(
        d_audio_proj, d_emb_base, d_emb_control, d_prev_text, d_prev_tool,
        vocab_size, control_token_base, num_control, d_fusion_scalars,
        d_ln0_weight, d_ln0_bias, d_pre_ln_u, d_save_mean, d_save_inv_std,
        d_out_x0, N, C, eps, apply_ln0, stream
    );
}

cudaError_t launch_modality_fusion_ln0_fwd_train_bf16emb(
    const float* d_audio_proj,
    const __nv_bfloat16* d_emb_base,
    const float* d_emb_control,
    const int32_t* d_prev_text,
    const int32_t* d_prev_tool,
    int32_t vocab_size,
    int32_t control_token_base,
    int32_t num_control,
    const float* d_fusion_scalars,
    const float* d_ln0_weight,
    const float* d_ln0_bias,
    float* d_pre_ln_u,
    float* d_save_mean,
    float* d_save_inv_std,
    float* d_out_x0,
    int32_t N,
    int32_t C,
    float eps,
    bool apply_ln0,
    cudaStream_t stream
) {
    return launch_modality_fusion_ln0_fwd_train_impl<__nv_bfloat16>(
        d_audio_proj, d_emb_base, d_emb_control, d_prev_text, d_prev_tool,
        vocab_size, control_token_base, num_control, d_fusion_scalars,
        d_ln0_weight, d_ln0_bias, d_pre_ln_u, d_save_mean, d_save_inv_std,
        d_out_x0, N, C, eps, apply_ln0, stream
    );
}

cudaError_t launch_modality_fusion_ln0_bwd_train(
    const float* d_grad_x0,
    const float* d_audio_proj,
    const float* d_emb_base,
    const float* d_emb_control,
    const int32_t* d_prev_text,
    const int32_t* d_prev_tool,
    int32_t vocab_size,
    int32_t control_token_base,
    int32_t num_control,
    const float* d_fusion_scalars,
    const float* d_ln0_weight,
    const float* d_pre_ln_u,
    const float* d_save_mean,
    const float* d_save_inv_std,
    float* d_grad_audio_proj,
    float* d_grad_fusion_scalars,
    float* d_grad_emb_control,
    float* d_grad_ln0_weight,
    float* d_grad_ln0_bias,
    int32_t N,
    int32_t C,
    bool apply_ln0,
    cudaStream_t stream
) {
    return launch_modality_fusion_ln0_bwd_train_impl<float>(
        d_grad_x0, d_audio_proj, d_emb_base, d_emb_control, d_prev_text, d_prev_tool,
        vocab_size, control_token_base, num_control, d_fusion_scalars, d_ln0_weight,
        d_pre_ln_u, d_save_mean, d_save_inv_std, d_grad_audio_proj,
        d_grad_fusion_scalars, d_grad_emb_control, d_grad_ln0_weight, d_grad_ln0_bias,
        N, C, apply_ln0, stream
    );
}

cudaError_t launch_modality_fusion_ln0_bwd_train_bf16emb(
    const float* d_grad_x0,
    const float* d_audio_proj,
    const __nv_bfloat16* d_emb_base,
    const float* d_emb_control,
    const int32_t* d_prev_text,
    const int32_t* d_prev_tool,
    int32_t vocab_size,
    int32_t control_token_base,
    int32_t num_control,
    const float* d_fusion_scalars,
    const float* d_ln0_weight,
    const float* d_pre_ln_u,
    const float* d_save_mean,
    const float* d_save_inv_std,
    float* d_grad_audio_proj,
    float* d_grad_fusion_scalars,
    float* d_grad_emb_control,
    float* d_grad_ln0_weight,
    float* d_grad_ln0_bias,
    int32_t N,
    int32_t C,
    bool apply_ln0,
    cudaStream_t stream
) {
    return launch_modality_fusion_ln0_bwd_train_impl<__nv_bfloat16>(
        d_grad_x0, d_audio_proj, d_emb_base, d_emb_control, d_prev_text, d_prev_tool,
        vocab_size, control_token_base, num_control, d_fusion_scalars, d_ln0_weight,
        d_pre_ln_u, d_save_mean, d_save_inv_std, d_grad_audio_proj,
        d_grad_fusion_scalars, d_grad_emb_control, d_grad_ln0_weight, d_grad_ln0_bias,
        N, C, apply_ln0, stream
    );
}

cudaError_t launch_weighted_ce_fwd_bwd_f32(
    const float* d_logits,
    const int32_t* d_targets,
    const float* d_weights,
    float inv_weight_sum,
    float* d_loss_out,
    float* d_grad_logits,
    int32_t N,
    int32_t V,
    cudaStream_t stream
) {
    if (N <= 0 || V <= 0 || d_logits == nullptr || d_targets == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (d_loss_out != nullptr) {
        cudaError_t err = cudaMemsetAsync(d_loss_out, 0, sizeof(float), stream);
        if (err != cudaSuccess) return err;
    }
    weighted_ce_fwd_bwd_kernel<<<N, kTrainBlockThreads, 0, stream>>>(
        d_logits, d_targets, d_weights, inv_weight_sum, d_loss_out, d_grad_logits, V
    );
    return cudaGetLastError();
}

cudaError_t launch_adamw_step_f32(
    float* d_param,
    const float* d_grad,
    float* d_m,
    float* d_v,
    size_t num_elems,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int32_t step,
    cudaStream_t stream
) {
    if (num_elems == 0) return cudaSuccess;
    const float inv_bc1 = 1.0f / (1.0f - powf(beta1, static_cast<float>(step)));
    const float inv_bc2 = 1.0f / (1.0f - powf(beta2, static_cast<float>(step)));
    const int blocks = static_cast<int>((num_elems + kTrainBlockThreads - 1) / kTrainBlockThreads);
    adamw_step_kernel<<<blocks, kTrainBlockThreads, 0, stream>>>(
        d_param, d_grad, d_m, d_v, num_elems, lr, beta1, beta2, inv_bc1, inv_bc2, eps, weight_decay
    );
    return cudaGetLastError();
}

} // namespace cuda
} // namespace duplex
