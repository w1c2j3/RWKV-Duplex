#pragma once

#include "duplex/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <unordered_map>

namespace duplex {

/**
 * In-process C++ API contract for Alic-Li/rwkv_lightning_cuda (RWKV-7 G1l Thinker).
 *
 * Implementations MUST:
 *  - Retain unfolded emb.weight_raw and blocks.0.ln0 (keep_ln0_unfolded = true)
 *  - Execute modality fusion + LN0 + RWKV-7 recurrent step on the caller's cudaStream_t
 *  - Expose post-ln_out hidden state d_hidden_out plus parallel text & tool channel outputs
 */
class ILightningThinkerEngine {
public:
    using SessionHandle = uint64_t;

    virtual ~ILightningThinkerEngine() = default;

    virtual SessionHandle create_session(const std::string& system_prompt_cache_key) = 0;
    virtual void destroy_session(SessionHandle session) = 0;
    virtual void reset_session_to_cached_prompt(
        SessionHandle session,
        const std::string& system_prompt_cache_key
    ) = 0;

    virtual void forward_duplex_step(
        SessionHandle session,
        const __half* d_audio_embed,
        int32_t prev_text_token,
        int32_t prev_tool_token,
        ThinkerStepOutput& out,
        cudaStream_t stream
    ) = 0;

    virtual int d_model() const noexcept = 0;
    virtual const __half* raw_emb_table_gpu() const noexcept = 0;
    virtual const __half* ln0_weight_gpu() const noexcept = 0;
    virtual const __half* ln0_bias_gpu() const noexcept = 0;
};

/**
 * GPU-backed mock Thinker engine that allocates real device tables (emb_raw, ln0, fused_x,
 * hidden_out), executes the real `launch_modality_fusion_ln0` CUDA kernel every 80ms step,
 * and drives a deterministic VoiceChat-style full-duplex state machine.
 */
class MockLightningThinkerEngine final : public ILightningThinkerEngine {
public:
    explicit MockLightningThinkerEngine(
        const DuplexConfig& cfg,
        bool enable_demo_tool_call = true
    );
    ~MockLightningThinkerEngine() override;

    MockLightningThinkerEngine(const MockLightningThinkerEngine&) = delete;
    MockLightningThinkerEngine& operator=(const MockLightningThinkerEngine&) = delete;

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

    int d_model() const noexcept override { return cfg_.thinker_d_model; }
    const __half* raw_emb_table_gpu() const noexcept override { return d_emb_raw_; }
    const __half* ln0_weight_gpu() const noexcept override { return d_ln0_w_; }
    const __half* ln0_bias_gpu() const noexcept override { return d_ln0_b_; }

private:
    enum class TurnPhase {
        kListening,
        kUserSpeaking,
        kAgentSpeaking,
    };

    struct SessionState {
        std::string cache_key;
        TurnPhase phase = TurnPhase::kListening;
        int user_speech_frames = 0;
        int user_silence_frames = 0;
        int agent_step = 0;
        int agent_total_steps = 42;
        int tool_emit_idx = 0;
        bool tool_triggered_this_turn = false;
        int observed_tool_result_tokens = 0;
    };

    DuplexConfig cfg_;
    bool enable_demo_tool_call_ = true;

    __half* d_emb_raw_ = nullptr;
    __half* d_ln0_w_ = nullptr;
    __half* d_ln0_b_ = nullptr;
    __half* d_fused_x_ = nullptr;
    __half* d_hidden_out_ = nullptr;

    SessionHandle next_handle_ = 1;
    std::unordered_map<SessionHandle, SessionState> sessions_;
};

} // namespace duplex
