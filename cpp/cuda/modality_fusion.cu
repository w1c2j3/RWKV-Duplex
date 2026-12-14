#include "modality_fusion.cuh"

namespace duplex {
namespace cuda {

namespace {

constexpr int kBlockThreads = 256;
constexpr int kMaxWarps = 32;

__device__ __forceinline__ float to_f32(__half x) {
    return __half2float(x);
}

__device__ __forceinline__ float to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ float block_reduce_sum(float val, float* s_warp, float* s_scalar) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        s_warp[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float w = (lane < num_warps) ? s_warp[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) {
            *s_scalar = w;
        }
    }
    __syncthreads();
    return *s_scalar;
}

__device__ void compute_two_pass_ln_stats(
    const float* s_vec,
    float local_sum,
    float* s_warp,
    float* s_mean,
    float* s_inv_std,
    int32_t dim,
    float eps
) {
    const float mean = block_reduce_sum(local_sum, s_warp, s_mean) / static_cast<float>(dim);
    if (threadIdx.x == 0) {
        *s_mean = mean;
    }
    __syncthreads();

    float local_var = 0.0f;
    for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        const float d = s_vec[i] - mean;
        local_var += d * d;
    }
    const float sum_var = block_reduce_sum(local_var, s_warp, s_inv_std);
    if (threadIdx.x == 0) {
        *s_inv_std = rsqrtf(sum_var / static_cast<float>(dim) + eps);
    }
    __syncthreads();
}

template <typename ParamT>
__device__ void apply_ln0_epilogue(
    const float* s_vec,
    float mean,
    float inv_std,
    const ParamT* d_ln0_weight,
    const ParamT* d_ln0_bias,
    __half* d_out,
    int32_t dim
) {
    for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float norm = (s_vec[i] - mean) * inv_std;
        if (d_ln0_weight != nullptr) {
            norm *= to_f32(d_ln0_weight[i]);
        }
        if (d_ln0_bias != nullptr) {
            norm += to_f32(d_ln0_bias[i]);
        }
        d_out[i] = __float2half_rn(norm);
    }
}

template <typename EmbT>
__global__ void modality_fusion_ln0_kernel(
    const __half* __restrict__ d_audio_embed,
    const EmbT* __restrict__ d_emb_raw,
    int32_t prev_text_token,
    int32_t prev_tool_token,
    int32_t vocab_size,
    float alpha_audio,
    float beta_text,
    float gamma_tool,
    const EmbT* __restrict__ d_ln0_weight,
    const EmbT* __restrict__ d_ln0_bias,
    __half* __restrict__ d_fused_out,
    int32_t dim,
    float eps,
    bool apply_ln0
) {
    extern __shared__ float smem[];
    float* s_warp = smem;                                   // [kMaxWarps]
    float* s_mean = smem + kMaxWarps;                       // [1]
    float* s_inv_std = smem + kMaxWarps + 1;                // [1]
    float* s_vec = smem + kMaxWarps + 2;                    // [dim]

    const bool use_audio = (d_audio_embed != nullptr) && (alpha_audio != 0.0f);
    const bool use_text = (d_emb_raw != nullptr) && (beta_text != 0.0f) &&
                          (prev_text_token >= 0) && (prev_text_token < vocab_size);
    const bool use_tool = (d_emb_raw != nullptr) && (gamma_tool != 0.0f) &&
                          (prev_tool_token >= 0) && (prev_tool_token < vocab_size);

    const EmbT* text_row = use_text
        ? (d_emb_raw + static_cast<size_t>(prev_text_token) * static_cast<size_t>(dim))
        : nullptr;
    const EmbT* tool_row = use_tool
        ? (d_emb_raw + static_cast<size_t>(prev_tool_token) * static_cast<size_t>(dim))
        : nullptr;

    float local_sum = 0.0f;
    for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float val = 0.0f;
        if (use_audio) {
            val += alpha_audio * __half2float(d_audio_embed[i]);
        }
        if (use_text) {
            val += beta_text * to_f32(text_row[i]);
        }
        if (use_tool) {
            val += gamma_tool * to_f32(tool_row[i]);
        }

        if (apply_ln0) {
            s_vec[i] = val;
            local_sum += val;
        } else {
            d_fused_out[i] = __float2half_rn(val);
        }
    }

    if (!apply_ln0) {
        return;
    }

    compute_two_pass_ln_stats(s_vec, local_sum, s_warp, s_mean, s_inv_std, dim, eps);
    apply_ln0_epilogue<EmbT>(s_vec, *s_mean, *s_inv_std, d_ln0_weight, d_ln0_bias, d_fused_out, dim);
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
    bool apply_ln0,
    float text_scale,
    float acoustic_scale
) {
    extern __shared__ float smem[];
    float* s_warp = smem;
    float* s_mean = smem + kMaxWarps;
    float* s_inv_std = smem + kMaxWarps + 1;
    float* s_vec = smem + kMaxWarps + 2;

    const bool use_text = (d_talker_text_emb != nullptr) &&
                          (text_token >= 0) && (text_token < vocab_size);
    const __half* text_row = use_text
        ? (d_talker_text_emb + static_cast<size_t>(text_token) * static_cast<size_t>(dim))
        : nullptr;
    const bool use_acoustic = (d_acoustic_emb != nullptr) && (d_prev_codes != nullptr) &&
                              (num_codebooks > 0) && (codebook_size > 0);

    float local_sum = 0.0f;
    for (int32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float val = (d_proj_thinker_hidden != nullptr)
            ? __half2float(d_proj_thinker_hidden[i])
            : 0.0f;

        if (use_text) {
            val += text_scale * __half2float(text_row[i]);
        }

        if (use_acoustic) {
            float ac_sum = 0.0f;
            for (int32_t q = 0; q < num_codebooks; ++q) {
                const int32_t code = d_prev_codes[q];
                if (code >= 0 && code < codebook_size) {
                    const size_t row = static_cast<size_t>(q) * static_cast<size_t>(codebook_size) +
                                       static_cast<size_t>(code);
                    ac_sum += __half2float(d_acoustic_emb[row * static_cast<size_t>(dim) + i]);
                }
            }
            val += acoustic_scale * ac_sum;
        }

        if (apply_ln0) {
            s_vec[i] = val;
            local_sum += val;
        } else {
            d_talker_in[i] = __float2half_rn(val);
        }
    }

    if (!apply_ln0) {
        return;
    }

    compute_two_pass_ln_stats(s_vec, local_sum, s_warp, s_mean, s_inv_std, dim, eps);
    apply_ln0_epilogue<__half>(s_vec, *s_mean, *s_inv_std, d_ln0_weight, d_ln0_bias, d_talker_in, dim);
}

template <typename EmbT>
cudaError_t launch_modality_fusion_ln0_impl(
    const __half* d_audio_embed,
    const EmbT* d_emb_raw,
    int32_t prev_text_token,
    int32_t prev_tool_token,
    int32_t vocab_size,
    float alpha_audio,
    float beta_text,
    float gamma_tool,
    const EmbT* d_ln0_weight,
    const EmbT* d_ln0_bias,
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
        ? static_cast<size_t>(kMaxWarps + 2 + dim) * sizeof(float)
        : static_cast<size_t>(kMaxWarps + 2) * sizeof(float);

    modality_fusion_ln0_kernel<EmbT><<<1, kBlockThreads, smem_bytes, stream>>>(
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
    return launch_modality_fusion_ln0_impl<__half>(
        d_audio_embed, d_emb_raw, prev_text_token, prev_tool_token, vocab_size,
        alpha_audio, beta_text, gamma_tool, d_ln0_weight, d_ln0_bias, d_fused_out,
        dim, eps, apply_ln0, stream
    );
}

cudaError_t launch_modality_fusion_ln0_bf16emb(
    const __half* d_audio_embed,
    const __nv_bfloat16* d_emb_raw,
    int32_t prev_text_token,
    int32_t prev_tool_token,
    int32_t vocab_size,
    float alpha_audio,
    float beta_text,
    float gamma_tool,
    const __nv_bfloat16* d_ln0_weight,
    const __nv_bfloat16* d_ln0_bias,
    __half* d_fused_out,
    int32_t dim,
    float eps,
    bool apply_ln0,
    cudaStream_t stream
) {
    return launch_modality_fusion_ln0_impl<__nv_bfloat16>(
        d_audio_embed, d_emb_raw, prev_text_token, prev_tool_token, vocab_size,
        alpha_audio, beta_text, gamma_tool, d_ln0_weight, d_ln0_bias, d_fused_out,
        dim, eps, apply_ln0, stream
    );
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
    cudaStream_t stream,
    float text_scale,
    float acoustic_scale
) {
    if (dim <= 0 || d_talker_in == nullptr) {
        return cudaErrorInvalidValue;
    }
    const size_t smem_bytes = apply_ln0
        ? static_cast<size_t>(kMaxWarps + 2 + dim) * sizeof(float)
        : static_cast<size_t>(kMaxWarps + 2) * sizeof(float);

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
        apply_ln0,
        text_scale,
        acoustic_scale
    );
    return cudaGetLastError();
}

} // namespace cuda
} // namespace duplex
