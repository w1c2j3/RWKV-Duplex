#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace duplex {
namespace cuda {

cudaError_t launch_f16_add_bias_f16(
    const __half* d_x,
    const __half* d_bias,
    __half* d_out,
    int32_t D,
    cudaStream_t stream
);

cudaError_t launch_f16_layernorm_f16(
    const __half* d_x,
    const __half* d_w,
    const __half* d_b,
    __half* d_out,
    int32_t D,
    float eps,
    cudaStream_t stream
);

cudaError_t launch_f16_swiglu_f16(
    const __half* d_gate,
    const __half* d_up,
    __half* d_out,
    int32_t D,
    cudaStream_t stream
);

cudaError_t launch_f16_residual_add_f16(
    __half* d_dst,
    const __half* d_src,
    int32_t D,
    cudaStream_t stream
);

/**
 * Single-block fused argmax over codebook logits + autoregressive codebook embedding residual update:
 *   best = argmax_{k in 0..codebook_size-1} d_logits[k]
 *   d_out_codes[q] = best
 *   d_depth_state[i] += d_depth_code_emb[(q * codebook_size + best) * depth_dim + i]
 */
cudaError_t launch_f16_argmax_and_add_code_emb(
    const __half* d_logits,
    int32_t codebook_size,
    int32_t q,
    const __half* d_depth_code_emb,
    __half* d_depth_state,
    int32_t depth_dim,
    int32_t* d_out_codes,
    cudaStream_t stream
);

} // namespace cuda
} // namespace duplex
