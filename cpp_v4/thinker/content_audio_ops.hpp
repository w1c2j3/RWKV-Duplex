#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common/content_shard_format.hpp"
#include "rwkv/bf16_training/runtime.hpp"

namespace v4 {

struct ContentProjectorConfig {
  int frame_dim = 512;      // SenseVoice hidden dim per raw 60ms frame
  int stack_k = 2;          // 2x temporal stacking -> 120ms (8.33 Hz) per audio token, 1024-dim input
  int hidden_dim = 4096;    // Projector MLP hidden dim (e.g. 4096 for 2.9B, 3072 for 1.5B)
  int model_dim = 2560;     // RWKV-7 hidden dim (2560 for 2.9B, 2048 for 1.5B)
  bool training_mode = true; // false = inference-only BF16 weights (no grads/AdamW/cuBLAS handle)
};

/**
 * Stage B True Zero-ASR Content Audio Projector (`14,691,840` FP32 params, ~58.8 MB .pth):
 *   x_norm = concat_{j=0..stack_k-1}(LN512(frame_j))     [stack_k * 512 = 1024]
 *   h      = SiLU(x_norm @ W1^T + b1)                    [4096]
 *   z_body = h @ W2^T + b2                               [2560, calibrated to emb_raw_rms]
 *   output sequence per utterance: [aud_bos, z_body[0], ..., z_body[N_stack-1], aud_eos]
 *
 * Shared 100% identically between `duplex_train_content` (BF16) and `DualStateDuplexEngine` (FP16).
 */
class ContentAudioProjector {
 public:
  explicit ContentAudioProjector(const ContentProjectorConfig& cfg, uint64_t seed = 20261217);
  ~ContentAudioProjector();

  ContentAudioProjector(const ContentAudioProjector&) = delete;
  ContentAudioProjector& operator=(const ContentAudioProjector&) = delete;

  const ContentProjectorConfig& config() const noexcept { return cfg_; }
  size_t num_parameters() const noexcept;

  // Packs raw [2 + L_ac, 512] BF16 utterance frames into stacked [N_stack, stack_k * 512] BF16 rows
  // where row 0 is (x[1], x[2]) and rows 1.. are consecutive `stack_k` acoustic frames (edge-clamped).
  static int pack_utterance_stacks(const uint16_t* frames_bf16,
                                   int total_frames,
                                   int stack_k,
                                   std::vector<bf16>& append_dst);

  // Calibrates w2, b2, aud_bos, aud_eos so RMS(z) == target_rms (~0.006904, matching emb.weight before ln0).
  float calibrate_output_rms(cudaStream_t stream,
                             const bf16* d_stacked_bf16,
                             int num_stacks,
                             float target_rms);

  // Training path (BF16):
  // 1. Projects `d_stacked_bf16 [num_stacks, stack_k * 512]` -> `d_z_body_bf16 [num_stacks, C]` (caches activations for backward).
  void forward_stacks_bf16(cudaStream_t stream,
                           const bf16* d_stacked_bf16,
                           int num_stacks,
                           bf16* d_z_body_bf16);

  // 2. Packs pre-LN0 audio tokens `[num_aud_slots, C]` from `{aud_bos (-2), aud_eos (-3), z_body[0 <= k < num_stacks]}`.
  void pack_audio_slots_bf16(cudaStream_t stream,
                             const bf16* d_z_body_bf16,
                             const int32_t* d_aud_src_idx,
                             int num_aud_slots,
                             bf16* d_z_compact_bf16,
                             int num_stacks = -1) const;

  // 3. Scatters post-LN0 audio embeddings into mixed `[B*T, C]` `d_x0` buffer.
  static void scatter_audio_x0_bf16(cudaStream_t stream,
                                    const bf16* d_x0_aud_compact,
                                    const int32_t* d_aud_row_idx,
                                    int num_aud_slots,
                                    int model_dim,
                                    bf16* d_x0_full);

  // 4. Gathers `d_x0_grad` at audio slot positions into compact `[num_aud_slots, C]`.
  static void gather_audio_dx0_bf16(cudaStream_t stream,
                                    const bf16* d_x0_grad_full,
                                    const int32_t* d_aud_row_idx,
                                    int num_aud_slots,
                                    int model_dim,
                                    bf16* d_dx0_aud_compact);

  // 5. Unpacks post-LN0 `d_dz_compact [num_aud_slots, C]`: accumulates FP32 grads for `aud_bos`/`aud_eos`
  //    and writes `d_dz_body_f32 [num_stacks, C]`, then backprops through MLP accumulating FP32 grads for `w1,b1,w2,b2`.
  void backward_from_compact_bf16(cudaStream_t stream,
                                  const bf16* d_dz_compact_bf16,
                                  const int32_t* d_aud_src_idx,
                                  int num_aud_slots,
                                  int num_stacks);

  // Online inference path (FP16):
  // Projects a single utterance's stacked rows `[num_stacks, stack_k * 512]` into contiguous
  // pre-LN0 FP16 embeddings `[num_stacks + 2, C]` = `[aud_bos, z_body[0..N-1], aud_eos]`
  // ready directly for `ModelBackend::forward_embeds(..., apply_ln0=true)`!
  void forward_utterance_f16(cudaStream_t stream,
                             const bf16* d_stacked_bf16,
                             int num_stacks,
                             half* d_out_embeds_f16);

  void zero_grad(cudaStream_t stream);

  // Checks FP32 gradient L2 norm and finiteness on device without mutating parameters or moments.
  std::pair<float, bool> compute_grad_norm(cudaStream_t stream);

  // Scales accumulated FP32 gradients in-place (used for partial gradient-accumulation tail batches).
  void scale_grad(cudaStream_t stream, float scale);

  std::pair<float, bool> clip_and_adamw_step(cudaStream_t stream,
                                             uint64_t step,
                                             float lr,
                                             float weight_decay,
                                             float max_grad_norm);

  // Direct FP32 parameter & gradient pointers (for G0-B finite-difference gradient verification).
  float* param_data() noexcept;
  float* grad_data() noexcept;

  // Atomic PyTorch-compatible `.pth` save/load (zero PyTorch!).
  static ContentProjectorConfig peek_pth_config(const std::string& path);
  void save_pth(const std::string& path, const std::string& base_fingerprint = {}) const;
  void load_pth(const std::string& path);

 private:
  ContentProjectorConfig cfg_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Utility GPU kernel: broadcast [L, 1, lane] -> [L, B, lane] (for S_sys initial state/shifts injection!)
void broadcast_sys_state_f32(cudaStream_t stream,
                             int layers,
                             int batch,
                             size_t state_lane,
                             const float* d_sys_state,
                             float* d_carried_states);

void broadcast_sys_shifts_bf16(cudaStream_t stream,
                               int layers,
                               int batch,
                               int channels,
                               const bf16* d_sys_shifts,
                               bf16* d_shifts);

}  // namespace v4
