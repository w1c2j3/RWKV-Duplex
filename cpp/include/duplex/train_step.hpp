#pragma once

#include "duplex/dataset.hpp"
#include "duplex/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace duplex {

struct DuplexTrainConfig {
    int audio_feat_dim = 512;
    int adapter_hidden_dim = 2048;
    int d_model = 2560;
    int vocab_size = kVocabSize;
    int control_token_base = to_id(ControlToken::kDuplexSil); // 65530
    int num_control_tokens = 6;
    float lr = 3e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float adam_eps = 1e-8f;
    float weight_decay = 0.01f;
    float layer_norm_eps = 1e-5f;
    float alpha_init = 1.0f;
    float beta_init = 1.0f;
    float gamma_init = 0.5f;
    bool apply_ln0 = true;
};

/**
 * Pure C++/CUDA training driver for the Audio Adapter MLP + ModalityFusion +
 * control token embeddings (65530..65535) + frame-weighted CE loss + AdamW.
 * Zero PyTorch dependency; uses cuBLAS + duplex_train_ops CUDA kernels.
 */
class DuplexFrontEndTrainer {
public:
    explicit DuplexFrontEndTrainer(const DuplexTrainConfig& cfg);
    ~DuplexFrontEndTrainer();

    DuplexFrontEndTrainer(const DuplexFrontEndTrainer&) = delete;
    DuplexFrontEndTrainer& operator=(const DuplexFrontEndTrainer&) = delete;

    /**
     * Runs one full forward + backward + AdamW optimization step on a DuplexSample
     * using the standalone projection head. Returns the weighted cross-entropy loss.
     */
    float train_step_sample(const DuplexSample& sample);

    std::array<float, 3> get_fusion_scalars() const;
    int32_t step_count() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace duplex
