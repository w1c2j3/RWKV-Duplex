#pragma once

#include "duplex/dataset.hpp"
#include "duplex/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duplex {

struct TalkerDepthTrainConfig {
    std::string talker_base_model_path;
    int thinker_d_model = 2560;
    int depth_dim = 512;
    int depth_ffn_dim = 1024;
    int depth_layers = 4;
    int mimi_num_codebooks = kMimiNumCodebooks;   // 8
    int mimi_codebook_size = kMimiCodebookSize;   // 2048
    int miss_rank = 16;                           // 0 disables MiSS on Talker backbone
    float miss_alpha = 16.0f;
    float lr = 1e-3f;
    float miss_lr = 2e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float adam_eps = 1e-8f;
    float weight_decay = 0.01f;
    float max_grad_norm = 5.0f;
    float layer_norm_eps = 1e-5f;
    bool apply_ln0 = true;
    int acoustic_delay = 0;            // 0 = unshifted, 1 = Moshi delay (q=0 at t, q=1..7 at t-1)
    bool use_codebook_weights = false; // Emphasize semantic q=0 and core timbre q=1..3
    float text_scale = 1.0f;           // Scale factor for frozen RWKV emb.weight (e.g. 16.0 to match acoustic_emb)
    float acoustic_scale = 1.0f;       // Scale factor for summed acoustic_emb (e.g. 0.125 = 1/8 mean)
    bool train_text_emb = false;       // Fine-tune full [V, C] Talker text_emb table for phonetic clustering
};

struct TalkerTrainSample {
    std::string sample_id;
    int32_t num_frames = 0;
    int32_t thinker_d_model = 0;

    // Optional [num_frames * thinker_d_model] FP16 Thinker hidden states; if empty, zeros are used.
    std::vector<uint16_t> thinker_hidden_fp16;

    // [num_frames] text / control token IDs fed to Talker conditioning fusion
    std::vector<int32_t> text_tokens;

    // [num_frames * mimi_num_codebooks] target RVQ codes in [0, K-1], or -1 on silent frames
    std::vector<int16_t> target_mimi_codes;

    // Optional [num_frames * mimi_num_codebooks] previous-frame RVQ codes fed into acoustic_emb.
    // If empty, auto-derived as prev[0]=0 and prev[t]=max(0, target[t-1]) (or previous active frame).
    std::vector<int32_t> prev_mimi_codes;
};

struct TalkerTrainStepMetrics {
    float loss = 0.0f;
    int32_t valid_code_targets = 0;
    double total_grad_norm = 0.0;
    double proj_grad_norm = 0.0;
    double acoustic_emb_grad_norm = 0.0;
    double depth_in_grad_norm = 0.0;
    double depth_layers_grad_norm = 0.0;
    double code_heads_grad_norm = 0.0;
    double depth_code_emb_grad_norm = 0.0;
    double miss_grad_norm = 0.0;
    bool clipped = false;
    bool has_nonfinite = false;
    bool step_applied = false;
    int32_t step_idx = 0;
};

/**
 * End-to-end pure C++/CUDA Talker + 4L SwiGLU Depth Head + MiSS joint trainer.
 * Trains talker.proj, talker.acoustic_emb, Talker RWKV-7 BF16 MiSS adapters,
 * depth.in, depth.layers[0..L-1], depth.heads[0..Q-1], and depth.code_emb,
 * and exports a single .pth checkpoint directly loadable by LightningRwkvMimiTalker.
 * Zero PyTorch runtime dependency.
 */
class TalkerDepthTrainer {
public:
    explicit TalkerDepthTrainer(const TalkerDepthTrainConfig& cfg);
    ~TalkerDepthTrainer();

    TalkerDepthTrainer(const TalkerDepthTrainer&) = delete;
    TalkerDepthTrainer& operator=(const TalkerDepthTrainer&) = delete;

    TalkerTrainStepMetrics train_step_sample(const TalkerTrainSample& sample);
    float evaluate_sample(const TalkerTrainSample& sample);
    float evaluate_sample_per_codebook(
        const TalkerTrainSample& sample,
        std::array<float, kMimiNumCodebooks>& out_q_loss,
        std::array<int32_t, kMimiNumCodebooks>& out_q_count
    );

    /**
     * Runs forward pass and exports host FP32 code logits [T * Q * K]
     * in row-major order [t, q, k] for cross-precision parity verification.
     */
    void forward_sample_code_logits(
        const TalkerTrainSample& sample,
        std::vector<float>& out_logits_txqxk
    );

    void export_talker_weights_pth(const std::string& output_path) const;
    void load_talker_weights_pth(const std::string& checkpoint_path);

    int talker_num_layers() const noexcept;
    int talker_d_model() const noexcept;
    int vocab_size() const noexcept;
    int32_t step_count() const noexcept;
    void set_learning_rates(float lr, float miss_lr) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * Helper converting a `.duplex` DuplexSample into a TalkerTrainSample
 * (using target_text_tokens as Talker text conditioning and zero Thinker hidden states).
 */
TalkerTrainSample make_talker_sample_from_duplex(
    const DuplexSample& duplex_sample,
    int32_t thinker_d_model
);

} // namespace duplex
