#pragma once

#include "duplex/dataset.hpp"
#include "duplex/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duplex {

struct DuplexRwkv7TrainConfig {
    std::string base_model_path;
    int audio_feat_dim = 512;
    int adapter_hidden_dim = 2048;
    int control_token_base = to_id(ControlToken::kDuplexSil); // 65530
    int num_control_tokens = 6;
    int miss_rank = 16;          // 0 disables MiSS adapters on backbone
    float miss_alpha = 16.0f;
    float lr = 3e-4f;
    float miss_lr = 1e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float adam_eps = 1e-8f;
    float weight_decay = 0.01f;
    float max_grad_norm = 1.0f;  // <= 0 disables global norm clipping
    float layer_norm_eps = 1e-5f;
    float alpha_init = 1.0f;
    float beta_init = 1.0f;
    float gamma_init = 0.5f;
    bool apply_ln0 = true;
    // Fusion scalars (alpha_audio/beta_text/gamma_tool) are frozen by default.
    // When trained freely, alpha_audio collapsed to ~0 (model deafened itself).
    bool train_fusion_scalars = false;
};

struct DuplexTrainStepMetrics {
    float loss = 0.0f;
    double total_grad_norm = 0.0;
    double w1_grad_norm = 0.0;
    double w2_grad_norm = 0.0;
    double adapter_grad_norm = 0.0;
    double fusion_grad_norm = 0.0;
    double emb_control_grad_norm = 0.0;
    double head_control_grad_norm = 0.0;
    double miss_grad_norm = 0.0;
    bool clipped = false;
    bool has_nonfinite = false;
    bool step_applied = false;
    int32_t step_idx = 0;
};

/**
 * End-to-end pure C++/CUDA 12.5 Hz full-duplex trainer wiring
 * AudioAdapter + ModalityFusion + ControlToken embeddings/head rows +
 * multi-layer BF16 RWKV-7 (via rwkv_bf16_training) + MiSS adapters.
 * Zero PyTorch runtime dependency.
 */
class DuplexRwkv7Trainer {
public:
    explicit DuplexRwkv7Trainer(const DuplexRwkv7TrainConfig& cfg);
    ~DuplexRwkv7Trainer();

    DuplexRwkv7Trainer(const DuplexRwkv7Trainer&) = delete;
    DuplexRwkv7Trainer& operator=(const DuplexRwkv7Trainer&) = delete;

    DuplexTrainStepMetrics train_step_sample(const DuplexSample& sample);
    float evaluate_sample(const DuplexSample& sample);
    void forward_sample_logits(const DuplexSample& sample, std::vector<float>& out_logits_txv);

    void export_duplex_checkpoint_pth(const std::string& output_path) const;
    void load_duplex_checkpoint_pth(const std::string& checkpoint_path);
    void export_patched_base_pth(const std::string& output_path) const;

    int num_layers() const noexcept;
    int d_model() const noexcept;
    int vocab_size() const noexcept;
    int32_t step_count() const noexcept;
    std::array<float, 3> get_fusion_scalars() const;
    void set_learning_rates(float lr, float miss_lr) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace duplex
