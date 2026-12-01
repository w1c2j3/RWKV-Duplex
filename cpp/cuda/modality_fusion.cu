#include "modality_fusion.cuh"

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

__device__ void block_reduce_sum_sq(
    float local_sum,
    float local_sq,
    float* s_warp_sum,
    float* s_warp_sq,
    float* s_mean,
    float* s_inv_std,
    int32_t dim,
    float eps
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    local_sum = warp_reduce_sum(local_sum);
    local_sq = warp_reduce_sum(local_sq);

    if (lane == 0) {
        s_warp_sum[warp_id] = local_sum;
        s_warp_sq[warp_id] = local_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float wsum = (lane < num_warps) ? s_warp_sum[lane] : 0.0f;
        float wsq = (lane < num_warps) ? s_warp_sq[lane] : 0.0f;
        wsum = warp_reduce_sum(wsum);
        wsq = warp_reduce_sum(wsq);
        if (lane == 0) {
            const float mean = wsum / static_cast<float>(dim);
            float var = (wsq / static_cast<float>(dim)) - (mean * mean);
            if (var < 0.0f) var = 0.0f;
            *s_mean = mean;
            *s_inv_std = rsqrtf(var + eps);
        }
    }
    __syncthreads();
}

__device__ void apply_ln0_epilogue(
    const float* s_vec,
    float mean,
    float inv_std,
    const __half* d_ln0_weight,
    const __half* d_ln0_bias,
    __half* d_out,
    int32_t dim
) {
    for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float norm = (s_vec[i] - mean) * inv_std;
        if (d_ln0_weight != nullptr) {
            norm *= __half2float(d_ln0_weight[i]);
        }
        if (d_ln0_bias != nullptr) {
            norm += __half2float(d_ln0_bias[i]);
        }
        d_out[i] = __float2half(norm);
    }
}

__global__ void modality_fusion_ln0_kernel(
    const __half* __restrict__ d_audio_embed,
    const __half* __restrict__ d_emb_raw,
    int32_t prev_text_token,
    int32_t prev_tool_token,
    int32_t vocab_size,
    float alpha_audio,
    float beta_text,
    float gamma_tool,
    const __half* __restrict__ d_ln0_weight,
    const __half* __restrict__ d_ln0_bias,
    __half* __restrict__ d_fused_out,
    int32_t dim,
    float eps,
    bool apply_ln0
) {
    extern __shared__ float smem[];
    float* s_warp_sum = smem;                               // [kMaxWarps]
    float* s_warp_sq = smem + kMaxWarps;                    // [kMaxWarps]
    float* s_mean = smem + (2 * kMaxWarps);                 // [1]
    float* s_inv_std = smem + (2 * kMaxWarps) + 1;          // [1]
    float* s_vec = smem + (2 * kMaxWarps) + 2;              // [dim]

    const bool use_audio = (d_audio_embed != nullptr) && (alpha_audio != 0.0f);
    const bool use_text = (d_emb_raw != nullptr) && (beta_text != 0.0f) &&
                          (prev_text_token >= 0) && (prev_text_token < vocab_size);
    const bool use_tool = (d_emb_raw != nullptr) && (gamma_tool != 0.0f) &&
                          (prev_tool_token >= 0) && (prev_tool_token < vocab_size);

    const __half* text_row = use_text
        ? (d_emb_raw + static_cast<size_t>(prev_text_token) * static_cast<size_t>(dim))
        : nullptr;
    const __half* tool_row = use_tool
        ? (d_emb_raw + static_cast<size_t>(prev_tool_token) * static_cast<size_t>(dim))
        : nullptr;

    float local_sum = 0.0f;
    float local_sq = 0.0f;

    for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float val = 0.0f;
        if (use_audio) {
            val += alpha_audio * __half2float(d_audio_embed[i]);
        }
        if (use_text) {
            val += beta_text * __half2float(text_row[i]);
        }
        if (use_tool) {
            val += gamma_tool * __half2float(tool_row[i]);
        }

        if (apply_ln0) {
            s_vec[i] = val;
            local_sum += val;
            local_sq += val * val;
        } else {
            d_fused_out[i] = __float2half(val);
        }
    }

    if (!apply_ln0) {
        return;
    }

    block_reduce_sum_sq(
        local_sum, local_sq, s_warp_sum, s_warp_sq, s_mean, s_inv_std, dim, eps
    );

    apply_ln0_epilogue(s_vec, *s_mean, *s_inv_std, d_ln0_weight, d_ln0_bias, d_fused_out, dim);
}

__global__ void talker_cond_fusion_kernel(
    const __half* __restrict__ d_proj_thinker_hidden,
    const __half* __restrict__ d_talker_text_emb,
    int32_t text_token,
    int32_t vocab_size,
    const __half* __restrict__ d_acoustic_emb,
    const int32_t* __restrict__ d_prev_codes,
    int32_t num_codebooks,
    int32_t codebook_size,
    const __half* __restrict__ d_ln0_weight,
    const __half* __restrict__ d_ln0_bias,
    __half* __restrict__ d_talker_in,
    int32_t dim,
    float eps,
    bool apply_ln0
) {
    extern __shared__ float smem[];
    float* s_warp_sum = smem;
    float* s_warp_sq = smem + kMaxWarps;
    float* s_mean = smem + (2 * kMaxWarps);
    float* s_inv_std = smem + (2 * kMaxWarps) + 1;
    float* s_vec = smem + (2 * kMaxWarps) + 2;

    const bool use_text = (d_talker_text_emb != nullptr) &&
                          (text_token >= 0) && (text_token < vocab_size);
    const __half* text_row = use_text
        ? (d_talker_text_emb + static_cast<size_t>(text_token) * static_cast<size_t>(dim))
        : nullptr;
    const bool use_acoustic = (d_acoustic_emb != nullptr) && (d_prev_codes != nullptr) &&
                              (num_codebooks > 0) && (codebook_size > 0);

    float local_sum = 0.0f;
    float local_sq = 0.0f;

    for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float val = (d_proj_thinker_hidden != nullptr)
            ? __half2float(d_proj_thinker_hidden[i])
            : 0.0f;

        if (use_text) {
            val += __half2float(text_row[i]);
        }

        if (use_acoustic) {
            for (int32_t q = 0; q < num_codebooks; ++q) {
                const int32_t code = d_prev_codes[q];
                if (code >= 0 && code < codebook_size) {
                    const size_t row = static_cast<size_t>(q) * static_cast<size_t>(codebook_size) +
                                       static_cast<size_t>(code);
                    val += __half2float(d_acoustic_emb[row * static_cast<size_t>(dim) + i]);
                }
            }
        }

        if (apply_ln0) {
            s_vec[i] = val;
            local_sum += val;
            local_sq += val * val;
        } else {
            d_talker_in[i] = __float2half(val);
        }
    }

    if (!apply_ln0) {
        return;
    }

    block_reduce_sum_sq(
        local_sum, local_sq, s_warp_sum, s_warp_sq, s_mean, s_inv_std, dim, eps
    );

    apply_ln0_epilogue(s_vec, *s_mean, *s_inv_std, d_ln0_weight, d_ln0_bias, d_talker_in, dim);
}

} // namespace

cudaError_t launch_modality_fusion_ln0(
    const __half* d_audio_embed,
    const __half* d_emb_raw,
    int32_t prev_text_token,
    int32_t prev_tool_token,
    int32_t vocab_size,
    float alpha_audio,
    float beta_text,
    float gamma_tool,
    const __half* d_ln0_weight,
    const __half* d_ln0_bias,
    __half* d_fused_out,
    int32_t dim,
    float eps,
    bool apply_ln0,
    cudaStream_t stream
) {
    if (dim <= 0 || d_fused_out == nullptr) {
        return cudaErrorInvalidValue;
    }
    const size_t smem_bytes = apply_ln0
        ? static_cast<size_t>(2 * kMaxWarps + 2 + dim) * sizeof(float)
        : static_cast<size_t>(2 * kMaxWarps + 2) * sizeof(float);

    modality_fusion_ln0_kernel<<<1, kBlockThreads, smem_bytes, stream>>>(
        d_audio_embed,
        d_emb_raw,
        prev_text_token,
        prev_tool_token,
        vocab_size,
        alpha_audio,
        beta_text,
        gamma_tool,
        d_ln0_weight,
        d_ln0_bias,
        d_fused_out,
        dim,
        eps,
        apply_ln0
    );
    return cudaGetLastError();
}

cudaError_t launch_talker_cond_fusion(
    const __half* d_proj_thinker_hidden,
    const __half* d_talker_text_emb,
    int32_t text_token,
    int32_t vocab_size,
    const __half* d_acoustic_emb,
    const int32_t* d_prev_codes,
    int32_t num_codebooks,
    int32_t codebook_size,
    const __half* d_ln0_weight,
    const __half* d_ln0_bias,
    __half* d_talker_in,
    int32_t dim,
    float eps,
    bool apply_ln0,
    cudaStream_t stream
) {
    if (dim <= 0 || d_talker_in == nullptr) {
        return cudaErrorInvalidValue;
    }
    const size_t smem_bytes = apply_ln0
        ? static_cast<size_t>(2 * kMaxWarps + 2 + dim) * sizeof(float)
        : static_cast<size_t>(2 * kMaxWarps + 2) * sizeof(float);

    talker_cond_fusion_kernel<<<1, kBlockThreads, smem_bytes, stream>>>(
        d_proj_thinker_hidden,
        d_talker_text_emb,
        text_token,
        vocab_size,
        d_acoustic_emb,
        d_prev_codes,
        num_codebooks,
        codebook_size,
        d_ln0_weight,
        d_ln0_bias,
        d_talker_in,
        dim,
        eps,
        apply_ln0
    );
    return cudaGetLastError();
}

} // namespace cuda
} // namespace duplex
