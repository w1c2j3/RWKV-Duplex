#pragma once

#include "duplex/lightning_bridge.hpp"
#include "duplex/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duplex {

struct LightningThinkerOptions {
    std::string model_path;
    std::string tool_head_path;
    std::string duplex_checkpoint_path; // Optional trained checkpoint (Adapter+Fusion+Control+MiSS)
    bool load_tool_head_from_model = true;
    bool use_wkv32 = false;
    bool chunk_load = false;
    std::string cmix_sparse = "no-fc";
    std::string tune_cache;
    std::string tune_cache_directory;
    std::string peft_adapter_path;
    float peft_adapter_scale = 1.0f;
    DuplexConfig duplex_cfg;
};

/**
 * Real in-process C++/CUDA RWKV-7 G1l Thinker backed by rwkv-lightning
 * (rwkv7_fast_v4). Retains unfolded emb.weight_raw + blocks.0.ln0 on GPU,
 * executes `launch_modality_fusion_ln0` + RWKV-7 B=1,T=1 recurrence on the
 * caller's cudaStream_t, and caches system-prompt states in L1 VRAM.
 */
class LightningThinkerEngine final : public ILightningThinkerEngine {
public:
    explicit LightningThinkerEngine(const LightningThinkerOptions& options);
    ~LightningThinkerEngine() override;

    LightningThinkerEngine(const LightningThinkerEngine&) = delete;
    LightningThinkerEngine& operator=(const LightningThinkerEngine&) = delete;

    SessionHandle create_session(const std::string& system_prompt_cache_key) override;
    void destroy_session(SessionHandle session) override;
    void reset_session_to_cached_prompt(
        SessionHandle session,
        const std::string& system_prompt_cache_key
    ) override;

    void forward_duplex_step(
        SessionHandle session,
        const __half* d_audio_embed,
        int32_t prev_text_token,
        int32_t prev_tool_token,
        ThinkerStepOutput& out,
        cudaStream_t stream
    ) override;

    int d_model() const noexcept override;
    const __half* raw_emb_table_gpu() const noexcept override;
    const __half* ln0_weight_gpu() const noexcept override;
    const __half* ln0_bias_gpu() const noexcept override;

    void cache_system_prompt(
        const std::string& cache_key,
        const std::vector<int64_t>& token_ids
    );
    void snapshot_session(SessionHandle session, const std::string& cache_key);
    void forward_tokens_prefill(
        SessionHandle session,
        const std::vector<int64_t>& token_ids,
        std::vector<float>& host_logits_out
    );
    void set_fusion_weights(float alpha_audio, float beta_text, float gamma_tool);
    void set_cmix_sparse(const std::string& mode);

    int vocab_size() const noexcept;
    int num_layers() const noexcept;
    bool has_tool_head() const noexcept;
    bool has_duplex_checkpoint() const noexcept;
    int audio_feat_dim() const noexcept;

    /**
     * Projects one 12.5 Hz FP16 acoustic feature frame `d_audio_feat_F [F]`
     * through the trained AudioAdapter MLP (`W1/b1 -> SiLU -> W2/b2`) into `d_embed_C_out [C]`.
     */
    void project_audio_features_gpu(
        const __half* d_audio_feat_F,
        __half* d_embed_C_out,
        cudaStream_t stream
    );

    const float* last_text_logits_gpu(SessionHandle session) const;
    void copy_last_text_logits_host(SessionHandle session, std::vector<float>& out) const;
    void copy_last_tool_logits_host(SessionHandle session, std::vector<float>& out) const;

    /**
     * Runs a single B=1,T=1 RWKV-7 step directly from an external FP16 GPU embedding
     * `d_embed_in [C]` (applying `blocks.0.ln0` only when `apply_ln0 == true`),
     * writing the post-ln_out hidden state [C] into `d_hidden_out` on `stream`.
     */
    void forward_raw_embed_step(
        SessionHandle session,
        const __half* d_embed_in,
        bool apply_ln0,
        __half* d_hidden_out,
        cudaStream_t stream
    );

    /**
     * Stock rwkv-lightning single-token decode path (using cpu_emb_ln0_f16 +
     * run_backend_forward) exposed for direct GPU numerical parity tests.
     */
    void reference_decode_step(
        SessionHandle session,
        int64_t token_id,
        std::vector<float>& host_logits_out
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace duplex
