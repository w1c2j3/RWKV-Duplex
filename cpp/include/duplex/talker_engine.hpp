#pragma once

#include "duplex/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace duplex {

/**
 * Unified RWKV-7 Native Talker + Depth Head + Mimi Causal Decoder interface.
 * Consumes Thinker post-ln_out hidden state and sampled RWKV World text token,
 * outputs 8 Mimi RVQ codes and 1920 PCM samples (80ms @ 24 kHz) per step.
 */
class IRwkvTalkerEngine {
public:
    virtual ~IRwkvTalkerEngine() = default;

    virtual void reset_state() = 0;

    virtual void request_barge_in() noexcept {}

    virtual void enqueue_speech_tokens(const int32_t* /*ids*/, size_t /*count*/) {}

    virtual void enqueue_utf8_text(const std::string& /*utf8*/) {}

    // True when Talker consumes decomposed speech tokens via `enqueue_speech_tokens()`
    // rather than directly consuming `text_token` on each `step()`.
    virtual bool uses_continuous_queue() const noexcept { return false; }

    // True when Talker still has queued tokens or active speech to drain.
    virtual bool has_pending_audio() const noexcept { return false; }

    virtual void step(
        const __half* d_thinker_hidden,
        int32_t text_token,
        TalkerFrameOutput& out,
        float* host_pcm_1920_out,
        cudaStream_t stream
    ) = 0;
};

/**
 * GPU-backed mock RWKV-7 Talker + Mimi Decoder.
 * Executes the real `launch_talker_cond_fusion` CUDA kernel on every step,
 * emits deterministic 8-codebook Mimi codes (0..2047), generates smooth 24 kHz audio
 * while speaking, and applies a 20ms (480-sample) cosine fade-out on barge-in / <agent_eos>.
 */
class MockRwkvMimiTalker final : public IRwkvTalkerEngine {
public:
    explicit MockRwkvMimiTalker(const DuplexConfig& cfg);
    ~MockRwkvMimiTalker() override;

    MockRwkvMimiTalker(const MockRwkvMimiTalker&) = delete;
    MockRwkvMimiTalker& operator=(const MockRwkvMimiTalker&) = delete;

    void reset_state() override;

    void step(
        const __half* d_thinker_hidden,
        int32_t text_token,
        TalkerFrameOutput& out,
        float* host_pcm_1920_out,
        cudaStream_t stream
    ) override;

private:
    DuplexConfig cfg_;
    bool was_speaking_ = false;
    int64_t synth_sample_cursor_ = 0;
    std::array<int32_t, kMimiNumCodebooks> prev_codes_{};

    __half* d_proj_hidden_ = nullptr;
    __half* d_talker_text_emb_ = nullptr;
    __half* d_acoustic_emb_ = nullptr;
    __half* d_talker_ln0_w_ = nullptr;
    __half* d_talker_ln0_b_ = nullptr;
    __half* d_talker_in_ = nullptr;
    int32_t* d_prev_codes_ = nullptr;
};

} // namespace duplex
