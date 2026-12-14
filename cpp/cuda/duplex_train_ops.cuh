#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace duplex {
namespace cuda {

cudaError_t launch_fp16_to_f32(
    const __half* d_src,
    float* d_dst,
    size_t num_elems,
    cudaStream_t stream
);

cudaError_t launch_f32_to_bf16(
    const float* d_src,
    __nv_bfloat16* d_dst,
    size_t num_elems,
    cudaStream_t stream
);

cudaError_t launch_bf16_to_f32(
    const __nv_bfloat16* d_src,
    float* d_dst,
    size_t num_elems,
    cudaStream_t stream
);

cudaError_t launch_scale_f32(
    float* d_buf,
    size_t num_elems,
    float scale,
    cudaStream_t stream
);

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
);

cudaError_t launch_add_bias_silu_fwd_f32(
    const float* d_x,
    const float* d_bias,
    float* d_pre_act_out,
    float* d_y_out,
    int32_t N,
    int32_t D,
    cudaStream_t stream
);

cudaError_t launch_silu_bwd_bias_grad_f32(
    const float* d_dy,
    const float* d_pre_act,
    float* d_dx,
    float* d_grad_bias,
    int32_t N,
    int32_t D,
    cudaStream_t stream
);

cudaError_t launch_add_bias_f32(
    const float* d_x,
    const float* d_bias,
    float* d_y_out,
    int32_t N,
    int32_t D,
    cudaStream_t stream
);

cudaError_t launch_bias_grad_f32(
    const float* d_dy,
    float* d_grad_bias,
    int32_t N,
    int32_t D,
    cudaStream_t stream
);

/**
 * Forward pass of ModalityFusion + optional FP32 LayerNorm (blocks.0.ln0),
 * saving `pre_ln_u`, `save_mean`, and `save_inv_std` for exact backward.
 * Control token rows [control_token_base .. control_token_base + num_control - 1]
 * are fetched from `d_emb_control` (if non-null) so they can be trained independently
 * of frozen `d_emb_base`.
 */
cudaError_t launch_modality_fusion_ln0_fwd_train(
    const float* d_audio_proj,
    const float* d_emb_base,
    const float* d_emb_control,
    const int32_t* d_prev_text,
    const int32_t* d_prev_tool,
    int32_t vocab_size,
    int32_t control_token_base,
    int32_t num_control,
    const float* d_fusion_scalars, // [3]: alpha, beta, gamma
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
);

/**
 * Exact analytical backward pass of ModalityFusion + optional FP32 LayerNorm.
 * Zeroes non-null gradient accumulators (`d_grad_fusion_scalars`, `d_grad_emb_control`,
 * `d_grad_ln0_weight`, `d_grad_ln0_bias`) before atomic accumulation.
 */
cudaError_t launch_modality_fusion_ln0_fwd_train_bf16emb(
    const float* d_audio_proj,
    const __nv_bfloat16* d_emb_base,
    const float* d_emb_control,
    const int32_t* d_prev_text,
    const int32_t* d_prev_tool,
    int32_t vocab_size,
    int32_t control_token_base,
    int32_t num_control,
    const float* d_fusion_scalars, // [3]: alpha, beta, gamma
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
);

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
);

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
);

/**
 * Numerically stable frame-weighted Cross-Entropy forward + backward.
 * Ignores targets < 0 or >= V (e.g., -100) and weights <= 0.
 * Zeroes `d_loss_out` before accumulating weighted NLL.
 */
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
);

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
);

} // namespace cuda
} // namespace duplex
