#include "talker_depth_ops.cuh"

#include <math.h>

namespace duplex {
namespace cuda {

namespace {

constexpr int kBlockThreads = 256;
constexpr int kMaxWarps = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__global__ void f16_add_bias_kernel(
    const __half* __restrict__ d_x,
    const __half* __restrict__ d_bias,
    __half* __restrict__ d_out,
    int32_t D
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < D) {
        const float x = __half2float(d_x[i]);
        const float b = d_bias ? __half2float(d_bias[i]) : 0.0f;
        d_out[i] = __float2half(x + b);
    }
}

__global__ void f16_layernorm_kernel(
    const __half* __restrict__ d_x,
    const __half* __restrict__ d_w,
    const __half* __restrict__ d_b,
    __half* __restrict__ d_out,
    int32_t D,
    float eps
) {
    extern __shared__ float smem[];
    float* s_wsum = smem;
    float* s_wvar = smem + kMaxWarps;
    float* s_mean = smem + 2 * kMaxWarps;
    float* s_inv_std = smem + 2 * kMaxWarps + 1;
    float* s_buf = smem + 2 * kMaxWarps + 2;

    float local_sum = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = __half2float(d_x[i]);
        s_buf[i] = v;
        local_sum += v;
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
        s_wsum[warp_id] = local_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float wsum = (lane < num_warps) ? s_wsum[lane] : 0.0f;
        wsum = warp_reduce_sum(wsum);
        if (lane == 0) {
            *s_mean = wsum / static_cast<float>(D);
        }
    }
    __syncthreads();

    const float mean = *s_mean;
    float local_var = 0.0f;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = s_buf[i] - mean;
        local_var += d * d;
    }
    local_var = warp_reduce_sum(local_var);
    if (lane == 0) {
        s_wvar[warp_id] = local_var;
    }
    __syncthreads();

    if (warp_id == 0) {
        float wvar = (lane < num_warps) ? s_wvar[lane] : 0.0f;
        wvar = warp_reduce_sum(wvar);
        if (lane == 0) {
            *s_inv_std = rsqrtf((wvar / static_cast<float>(D)) + eps);
        }
    }
    __syncthreads();

    const float inv_std = *s_inv_std;
    for (int32_t i = threadIdx.x; i < D; i += blockDim.x) {
        float norm = (s_buf[i] - mean) * inv_std;
        if (d_w != nullptr) norm *= __half2float(d_w[i]);
        if (d_b != nullptr) norm += __half2float(d_b[i]);
        d_out[i] = __float2half_rn(norm);
    }
}

__global__ void f16_swiglu_kernel(
    const __half* __restrict__ d_gate,
    const __half* __restrict__ d_up,
    __half* __restrict__ d_out,
    int32_t D
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < D) {
        const float g = __half2float(d_gate[i]);
        const float u = __half2float(d_up[i]);
        const float silu = g / (1.0f + expf(-g));
        d_out[i] = __float2half(silu * u);
    }
}

__global__ void f16_residual_add_kernel(
    __half* __restrict__ d_dst,
    const __half* __restrict__ d_src,
    int32_t D
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < D) {
        d_dst[i] = __float2half(__half2float(d_dst[i]) + __half2float(d_src[i]));
    }
}

__global__ void f16_argmax_and_add_code_emb_kernel(
    const __half* __restrict__ d_logits,
    int32_t codebook_size,
    int32_t q,
    const __half* __restrict__ d_depth_code_emb,
    __half* __restrict__ d_depth_state,
    int32_t depth_dim,
    int32_t* __restrict__ d_out_codes
) {
    __shared__ float s_val[kBlockThreads];
    __shared__ int32_t s_idx[kBlockThreads];
    __shared__ int32_t s_best;

    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int32_t i = threadIdx.x; i < codebook_size; i += blockDim.x) {
        const float v = __half2float(d_logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float rv = s_val[threadIdx.x + stride];
            const int32_t ri = s_idx[threadIdx.x + stride];
            if (rv > s_val[threadIdx.x] || (rv == s_val[threadIdx.x] && ri < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = rv;
                s_idx[threadIdx.x] = ri;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        s_best = s_idx[0];
        if (d_out_codes != nullptr) {
            d_out_codes[q] = s_best;
        }
    }
    __syncthreads();

    if (d_depth_code_emb != nullptr && d_depth_state != nullptr) {
        const size_t row_off =
            (static_cast<size_t>(q) * codebook_size + static_cast<size_t>(s_best)) * depth_dim;
        for (int32_t i = threadIdx.x; i < depth_dim; i += blockDim.x) {
            const float cur = __half2float(d_depth_state[i]);
            const float add = __half2float(d_depth_code_emb[row_off + i]);
            d_depth_state[i] = __float2half(cur + add);
        }
    }
}

} // namespace

cudaError_t launch_f16_add_bias_f16(
    const __half* d_x,
    const __half* d_bias,
    __half* d_out,
    int32_t D,
    cudaStream_t stream
) {
    if (D <= 0 || !d_x || !d_out) return cudaErrorInvalidValue;
    const int blocks = (D + kBlockThreads - 1) / kBlockThreads;
    f16_add_bias_kernel<<<blocks, kBlockThreads, 0, stream>>>(d_x, d_bias, d_out, D);
    return cudaGetLastError();
}

cudaError_t launch_f16_layernorm_f16(
    const __half* d_x,
    const __half* d_w,
    const __half* d_b,
    __half* d_out,
    int32_t D,
    float eps,
    cudaStream_t stream
) {
    if (D <= 0 || !d_x || !d_out) return cudaErrorInvalidValue;
    const size_t smem_bytes = static_cast<size_t>(2 * kMaxWarps + 2 + D) * sizeof(float);
    f16_layernorm_kernel<<<1, kBlockThreads, smem_bytes, stream>>>(d_x, d_w, d_b, d_out, D, eps);
    return cudaGetLastError();
}

cudaError_t launch_f16_swiglu_f16(
    const __half* d_gate,
    const __half* d_up,
    __half* d_out,
    int32_t D,
    cudaStream_t stream
) {
    if (D <= 0 || !d_gate || !d_up || !d_out) return cudaErrorInvalidValue;
    const int blocks = (D + kBlockThreads - 1) / kBlockThreads;
    f16_swiglu_kernel<<<blocks, kBlockThreads, 0, stream>>>(d_gate, d_up, d_out, D);
    return cudaGetLastError();
}

cudaError_t launch_f16_residual_add_f16(
    __half* d_dst,
    const __half* d_src,
    int32_t D,
    cudaStream_t stream
) {
    if (D <= 0 || !d_dst || !d_src) return cudaErrorInvalidValue;
    const int blocks = (D + kBlockThreads - 1) / kBlockThreads;
    f16_residual_add_kernel<<<blocks, kBlockThreads, 0, stream>>>(d_dst, d_src, D);
    return cudaGetLastError();
}

cudaError_t launch_f16_argmax_and_add_code_emb(
    const __half* d_logits,
    int32_t codebook_size,
    int32_t q,
    const __half* d_depth_code_emb,
    __half* d_depth_state,
    int32_t depth_dim,
    int32_t* d_out_codes,
    cudaStream_t stream
) {
    if (codebook_size <= 0 || !d_logits) return cudaErrorInvalidValue;
    f16_argmax_and_add_code_emb_kernel<<<1, kBlockThreads, 0, stream>>>(
        d_logits, codebook_size, q, d_depth_code_emb, d_depth_state, depth_dim, d_out_codes
    );
    return cudaGetLastError();
}

} // namespace cuda
} // namespace duplex
