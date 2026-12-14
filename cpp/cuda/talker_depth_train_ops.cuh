#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace duplex {
namespace cuda {

/**
 * Batched Talker conditioning fusion + blocks.0.ln0 forward (FP32):
 *   u[t, i] = proj_hidden[t, i]
 *           + emb_base_bf16[text_tokens[t], i]   (if 0 <= text_tokens[t] < vocab_size)
 *           + sum_{q=0..Q-1} acoustic_emb[q, prev_codes[t, q], i]  (if 0 <= prev_codes < K)
 *   out[t, i] = apply_ln0 ? LN0(u[t])[i] : u[t, i]
 */
cudaError_t launch_talker_cond_fusion_ln0_fwd_f32(
    const float* d_proj_hidden,       // [T, D]
    const uint16_t* d_emb_base_bf16,  // [V, D] raw BF16 bits
    const float* d_acoustic_emb,      // [Q * K, D]
    const int32_t* d_text_tokens,     // [T]
    const int32_t* d_prev_codes,      // [T, Q]
    int32_t vocab_size,
    int32_t num_codebooks,
    int32_t codebook_size,
    const float* d_ln0_w,             // [D]
    const float* d_ln0_b,             // [D]
    float* d_pre_ln_u,                // [T, D]
    float* d_save_mean,               // [T]
    float* d_save_inv_std,            // [T]
    float* d_out,                     // [T, D]
    int32_t T,
    int32_t D,
    float eps,
    bool apply_ln0,
    cudaStream_t stream,
    float text_scale = 1.0f,
    float acoustic_scale = 1.0f
);

/**
 * Exact backward for Talker conditioning fusion + blocks.0.ln0:
 *   Writes d_grad_proj_hidden [T, D] and accumulates into d_grad_acoustic_emb [Q * K, D]
 *   (caller must zero d_grad_acoustic_emb before launch).
 */
cudaError_t launch_talker_cond_fusion_ln0_bwd_f32(
    const float* d_grad_out,          // [T, D]
    const int32_t* d_prev_codes,      // [T, Q]
    int32_t num_codebooks,
    int32_t codebook_size,
    const float* d_ln0_w,             // [D]
    const float* d_pre_ln_u,          // [T, D]
    const float* d_save_mean,         // [T]
    const float* d_save_inv_std,      // [T]
    float* d_grad_proj_hidden,        // [T, D]
    float* d_grad_acoustic_emb,       // [Q * K, D] accumulated
    int32_t T,
    int32_t D,
    bool apply_ln0,
    cudaStream_t stream,
    float acoustic_scale = 1.0f,
    const int32_t* d_text_tokens = nullptr,
    int32_t vocab_size = 0,
    float* d_grad_text_emb = nullptr,
    float text_scale = 1.0f
);

/**
 * Batched two-pass exact variance LayerNorm forward [T, D].
 */
cudaError_t launch_layernorm_fwd_f32(
    const float* d_x,        // [T, D]
    const float* d_w,        // [D]
    const float* d_b,        // [D]
    float* d_out,            // [T, D]
    float* d_save_mean,      // [T]
    float* d_save_inv_std,   // [T]
    int32_t T,
    int32_t D,
    float eps,
    cudaStream_t stream
);

/**
 * Batched LayerNorm backward [T, D].
 * Writes d_grad_x [T, D] and accumulates into d_grad_w [D] and d_grad_b [D]
 * (caller must zero d_grad_w and d_grad_b before launch or across autoregressive steps).
 */
cudaError_t launch_layernorm_bwd_f32(
    const float* d_grad_out, // [T, D]
    const float* d_x,        // [T, D]
    const float* d_w,        // [D]
    const float* d_save_mean,    // [T]
    const float* d_save_inv_std, // [T]
    float* d_grad_x,         // [T, D]
    float* d_grad_w,         // [D] accumulated
    float* d_grad_b,         // [D] accumulated
    int32_t T,
    int32_t D,
    cudaStream_t stream
);

/**
 * Elementwise SwiGLU forward: out = SiLU(gate) * up over [T, D_ffn].
 */
cudaError_t launch_swiglu_fwd_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int32_t T,
    int32_t D_ffn,
    cudaStream_t stream
);

/**
 * Elementwise SwiGLU backward over [T, D_ffn].
 */
cudaError_t launch_swiglu_bwd_f32(
    const float* d_grad_out,
    const float* d_gate,
    const float* d_up,
    float* d_grad_gate,
    float* d_grad_up,
    int32_t T,
    int32_t D_ffn,
    cudaStream_t stream
);

/**
 * Teacher-forced depth codebook embedding residual forward:
 *   out[t, i] = in[t, i] + (valid ? code_emb[(q * K + codes[t]) * D + i] : 0)
 */
cudaError_t launch_add_code_emb_fwd_f32(
    const float* d_in,           // [T, D]
    const float* d_code_emb,     // [Q * K, D]
    const int32_t* d_codes,      // [T] target codes for codebook q (< 0 skipped)
    int32_t q,
    int32_t codebook_size,
    float* d_out,                // [T, D]
    int32_t T,
    int32_t D,
    cudaStream_t stream
);

/**
 * Teacher-forced depth codebook embedding residual backward:
 *   Accumulates d_grad_out into d_grad_code_emb[(q * K + codes[t]) * D + i] for valid codes.
 *   Note: d_grad_in == d_grad_out (identity skip connection), so caller can pass d_grad_out directly
 *   or accumulate it into the previous step's state gradient.
 */
cudaError_t launch_add_code_emb_bwd_f32(
    const float* d_grad_out,     // [T, D]
    const int32_t* d_codes,      // [T]
    int32_t q,
    int32_t codebook_size,
    float* d_grad_code_emb,      // [Q * K, D] accumulated
    int32_t T,
    int32_t D,
    cudaStream_t stream
);

/**
 * Numerically stable masked cross-entropy forward + backward over [T, K].
 *   For each frame t with 0 <= target_codes[t] < K:
 *     loss_t = -log_softmax(logits[t])[target]
 *     atomicAdd(d_loss_sum, loss_t * loss_scale)
 *     d_logits[t, k] = (softmax(logits[t])[k] - (k == target ? 1 : 0)) * loss_scale
 *   For masked frames (target < 0 or >= K):
 *     d_logits[t, k] = 0
 */
cudaError_t launch_masked_ce_fwd_bwd_f32(
    const float* d_logits,       // [T, K]
    const int32_t* d_targets,    // [T]
    float loss_scale,            // e.g. 1.0f / total_valid_tokens
    float* d_loss_sum,           // [1] accumulated
    float* d_grad_logits,        // [T, K]
    int32_t T,
    int32_t K,
    cudaStream_t stream
);

/**
 * Elementwise in-place add: d_dst[i] += d_src[i].
 */
cudaError_t launch_add_f32(
    float* d_dst,
    const float* d_src,
    size_t n,
    cudaStream_t stream
);

} // namespace cuda
} // namespace duplex
