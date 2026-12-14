#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace duplex {
namespace cuda {

/**
 * Single-block fused modality fusion + FP32 LayerNorm (blocks.0.ln0) kernel.
 *
 * Computes:
 *   u[i] = alpha_audio * d_audio_embed[i]
 *        + beta_text   * d_emb_raw[prev_text_token * dim + i]
 *        + gamma_tool  * d_emb_raw[prev_tool_token * dim + i]   (skipped if gamma_tool == 0.0f)
 *
 * If apply_ln0 is true, normalizes u across dim in FP32 with (d_ln0_weight, d_ln0_bias)
 * and writes FP16 result to d_fused_out[i].
 */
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
);

/**
 * Exact-BF16-input variant matching upstream rwkv7_v4 emb+ln0 precision:
 * fetches raw __nv_bfloat16 emb.weight and blocks.0.ln0.{weight,bias},
 * computes two-pass LayerNorm in FP32, and rounds once with __float2half_rn.
 */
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
);

/**
 * Single-block fused RWKV-7 Talker conditioning fusion + optional FP32 LayerNorm kernel.
 *
 * Computes:
 *   u[i] = d_proj_thinker_hidden[i]
 *        + d_talker_text_emb[text_token * dim + i]
 *        + sum_{q=0..num_codebooks-1} d_acoustic_emb[(q * codebook_size + d_prev_codes[q]) * dim + i]
 */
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
    float text_scale = 1.0f,
    float acoustic_scale = 1.0f
);

} // namespace cuda
} // namespace duplex
