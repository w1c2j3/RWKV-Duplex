#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/ctrl_shard_format.hpp"
#include "rwkv/bf16_training/runtime.hpp"

namespace v4 {

struct UnfoldedLn0Params {
  int channels = 0;
  float emb_raw_centered_rms = 0.007f;
  rwkv_bf16_training::DeviceBuffer<bf16> ln0_weight;  // [C]
  rwkv_bf16_training::DeviceBuffer<bf16> ln0_bias;    // [C]
  std::string base_fingerprint;
};

// Loads frozen `blocks.0.ln0.{weight,bias}` and measures channel-centered RMS of raw `emb.weight`
// directly from the `.pth` archive (fixes `bf16_model_loader` pre-folding/erasing LN0).
UnfoldedLn0Params load_unfolded_ln0_from_pth(const std::string& pth_path);

struct CtrlHeadConfig {
  int acoustic_dim = kSvAcousticDim;   // 512
  int hidden_dim = 2048;               // 2048 for 2.9B & 1.5B
  int prefix_dim = kSvPrefixDim;       // 1024 (2 * 512)
  int prosody_dim = kCtrlProsodyDim;   // 8 (causal acoustic prosody + VAD + F0 slope)
  int model_dim = 2560;                // RWKV-7 hidden dim (2560 for 2.9B, 2048 for 1.5B)
  int num_agent_states = kNumAgentStates;
  int num_classes = kNumCtrlClasses;
  bool use_emo_branch = true;
  bool use_prosody_branch = false;     // V4.2: explicit 8-dim acoustic prosody projection
  bool training_mode = true;           // false = inference-only BF16 weights (no grads/AdamW/cuBLAS handle)
};

struct CtrlLossConfig {
  float logit_adj[kNumCtrlClasses] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // tau * log(pi_c / pi_ref)
  float asym_tc_penalty = 0.0f;    // extra -log(1 - P(TC)) weight on KEEP_LISTENING steps (anti-抢话)
  float hard_pause_boost = 1.0f;   // extra multiplier on kFlagHardPause steps
};

/**
 * Pure C++/HIP/CUDA FP32 Control Branch Module:
 *   a = AudioAdapter(LN512(acoustic))               [512 -> 2048 -> 2560, SiLU]
 *   e = EmoEvtProj(LN512(x[1]) || LN512(x[2]))      [1024 -> 2560]
 *   z = a + e + AgentStateEmb[agent_state]          [2560, calibrated to emb_raw RMS]
 *   logits = TurnHead(ln_out(h))                    [2560 -> 5]
 *
 * Total trainable parameters: 8,940,549 (exact, FP32 master + AdamW states).
 * Shared identically between `duplex_train_ctrl` and `DualStateDuplexEngine`.
 */
class CtrlBranchModule {
 public:
  explicit CtrlBranchModule(const CtrlHeadConfig& cfg, uint64_t seed = 20261216);
  ~CtrlBranchModule();

  CtrlBranchModule(const CtrlBranchModule&) = delete;
  CtrlBranchModule& operator=(const CtrlBranchModule&) = delete;

  const CtrlHeadConfig& config() const noexcept { return cfg_; }
  size_t num_parameters() const noexcept;

  // One-shot RMS calibration on real features so RMS(z) == target_rms (~0.007).
  float calibrate_output_rms(cudaStream_t stream,
                             const bf16* d_acoustic_bf16,
                             const bf16* d_prefix_bf16,
                             const uint8_t* d_agent_states,
                             int rows,
                             float target_rms,
                             const float* d_prosody_f32 = nullptr);

  // Forward input branches: produces Pre-LN0 `d_z_bf16 [rows, C]` (training) or `d_z_f16 [rows, C]` (inference).
  void forward_inputs_bf16(cudaStream_t stream,
                           const bf16* d_acoustic_bf16,
                           const bf16* d_prefix_bf16,
                           const uint8_t* d_agent_states,
                           int rows,
                           bf16* d_z_bf16,
                           bool zero_acoustic = false,
                           bool zero_prefix = false,
                           const float* d_prosody_f32 = nullptr);

  void forward_inputs_f16(cudaStream_t stream,
                          const bf16* d_acoustic_bf16,
                          const bf16* d_prefix_bf16,
                          const uint8_t* d_agent_states,
                          int rows,
                          half* d_z_f16,
                          bool zero_acoustic = false,
                          bool zero_prefix = false,
                          const float* d_prosody_f32 = nullptr);

  // Forward TurnHead from post-`ln_out` hidden `[rows, C]` -> FP32 `d_logits_f32 [rows, 5]`.
  void forward_head_from_bf16(cudaStream_t stream,
                              const bf16* d_h_norm_bf16,
                              int rows,
                              float* d_logits_f32);

  void forward_head_from_f16(cudaStream_t stream,
                             const half* d_h_norm_f16,
                             int rows,
                             float* d_logits_f32);

  // Weighted 5-class CrossEntropy (+ optional V4.2 logit-adjustment & anti-抢话 asymmetric penalty).
  void weighted_ce5_forward_backward(cudaStream_t stream,
                                     const float* d_logits_f32,
                                     const int8_t* d_labels,
                                     const float* d_weights,
                                     int rows,
                                     float inv_weight_normalizer,
                                     float* d_loss_sum_out,
                                     float* d_dlogits_f32,
                                     const uint8_t* d_flags = nullptr,
                                     const CtrlLossConfig& loss_cfg = CtrlLossConfig{});

  // Backward TurnHead: accumulates g_head_w/b and writes BF16 `d_h_norm_bf16 [rows, C]`.
  void backward_head_to_bf16(cudaStream_t stream,
                             const float* d_dlogits_f32,
                             const bf16* d_h_norm_bf16,
                             int rows,
                             bf16* d_dh_norm_bf16);

  // Backward input branches from `d_dz_bf16 [rows, C]` (post `ln0_bwd`): accumulates gradients in FP32.
  void backward_inputs_from_bf16(cudaStream_t stream,
                                 const bf16* d_dz_bf16,
                                 const uint8_t* d_agent_states,
                                 int rows,
                                 const float* d_prosody_f32 = nullptr);

  void zero_grad(cudaStream_t stream);

  // Checks FP32 gradient L2 norm and finiteness on device without mutating parameters or moments.
  std::pair<float, bool> compute_grad_norm(cudaStream_t stream);

  // Scales accumulated FP32 gradients in-place (used for partial gradient-accumulation tail batches).
  void scale_grad(cudaStream_t stream, float scale);

  // Computes global FP32 L2 grad norm, checks finite, clips to `max_norm`, and runs AdamW step.
  // Returns {grad_norm, finite_ok}.
  std::pair<float, bool> clip_and_adamw_step(cudaStream_t stream,
                                             uint64_t step,
                                             float lr,
                                             float weight_decay,
                                             float max_grad_norm);

  // Direct FP32 parameter & gradient accessors (for G0 finite-difference gradient verification).
  float* param_data() noexcept;
  float* grad_data() noexcept;

  // Atomic PyTorch-compatible `.pth` save/load via `llm_infer::write_pth` / `PthArchive` (zero PyTorch!).
  static CtrlHeadConfig peek_pth_config(const std::string& path);
  void save_pth(const std::string& path, const std::string& base_fingerprint = {}) const;
  void load_pth(const std::string& path);

 private:
  CtrlHeadConfig cfg_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Helper casts & buffer scaling between BF16 / FP32 / FP16 on GPU
void cast_bf16_to_f16_gpu(cudaStream_t stream, const bf16* src, half* dst, size_t n);
void cast_f16_to_bf16_gpu(cudaStream_t stream, const half* src, bf16* dst, size_t n);
void scale_f32_buffer_gpu(cudaStream_t stream, float* d_ptr, size_t n, float scale);

}  // namespace v4
