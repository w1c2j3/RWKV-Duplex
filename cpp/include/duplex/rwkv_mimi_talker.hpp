#pragma once

#include "duplex/talker_engine.hpp"
#include "duplex/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace duplex {

/**
 * Pluggable causal acoustic codec decoder (12.5 Hz -> 24 kHz, 8 RVQ -> 1920 samples/frame).
 * Concrete backends can wrap TensorRT / ONNX Runtime Mimi Decoder or the deterministic stub.
 */
class IMimiAcousticDecoder {
public:
    virtual ~IMimiAcousticDecoder() = default;

    virtual void reset() = 0;

    virtual void decode_frame(
        const std::array<int32_t, kMimiNumCodebooks>& codes,
        float* host_pcm_1920_out
    ) = 0;
};

/**
 * Phase-continuous harmonic 24 kHz decoder driven by 8 RVQ Mimi codes.
 */
class HarmonicMimiStubDecoder final : public IMimiAcousticDecoder {
public:
    void reset() override;

    void decode_frame(
        const std::array<int32_t, kMimiNumCodebooks>& codes,
        float* host_pcm_1920_out
    ) override;

private:
    double phase_ = 0.0;
};

struct LightningTalkerOptions {
    std::string talker_model_path;
    std::string depth_weights_path; // Optional .pth for projection + 4L Depth Head + acoustic emb
    int thinker_d_model = 2560;
    int depth_dim = 512;
    int depth_ffn_dim = 1024;
    int depth_layers = 4;
    bool use_wkv32 = false;
    std::string cmix_sparse = "off";
    // Stay in active speaking turn across intra-turn <|duplex_sil|> alignment frames
    // until <|agent_eos|> or this many consecutive silence frames (0 = legacy immediate reset).
    int max_in_turn_sil_frames = 16;
    // Ignore external d_thinker_hidden (feed zeros) for Talker checkpoints trained without
    // real Thinker hidden states.
    bool ignore_thinker_hidden = false;
    // Mimi RVQ codebook sampling (<= 0 uses greedy argmax on GPU).
    float code_temperature = 0.0f;
    int code_top_k = 250;
    uint32_t sample_seed = 42;
    // Acoustic delay pattern (0 = unshifted, 1 = Moshi delay q=0 at t, q=1..7 at t-1).
    // Auto-overridden from checkpoint tensor "talker.meta" when present.
    int acoustic_delay = 0;
    // Continuous Mimi decoding without resetting on <|duplex_sil|> (for silence-supervised Talkers).
    bool continuous_stream = false;
    // Only allow deterministic/random fallback init for missing Depth tensors in explicit demo/test mode.
    bool allow_random_depth_init = false;
    // Conditioning stream scales (auto-overridden from talker.meta[4..5] when present).
    float text_scale = 1.0f;
    float acoustic_scale = 1.0f;
    DuplexConfig duplex_cfg;
};

/**
 * Real GPU-backed RWKV-7 Native Talker + 4L SwiGLU Depth Head + Acoustic Codec Decoder.
 * Runs RWKV-7 Talker recurrence via `LightningThinkerEngine::forward_raw_embed_step`,
 * executes all 8 RVQ steps on GPU without intermediate D2H syncs, and triggers hard state
 * reset + 20ms cosine fade-out on barge-in or <|agent_eos|>.
 */
class LightningRwkvMimiTalker final : public IRwkvTalkerEngine {
public:
    explicit LightningRwkvMimiTalker(
        const LightningTalkerOptions& opts,
        std::unique_ptr<IMimiAcousticDecoder> decoder = nullptr
    );
    ~LightningRwkvMimiTalker() override;

    LightningRwkvMimiTalker(const LightningRwkvMimiTalker&) = delete;
    LightningRwkvMimiTalker& operator=(const LightningRwkvMimiTalker&) = delete;

    void reset_state() override;

    // Trigger immediate 20ms cosine fade-out + state reset on user barge-in interruption.
    void request_barge_in() noexcept override;

    // Enqueue decomposed single-character speech tokens for seamless studio pacing.
    void enqueue_speech_tokens(const int32_t* ids, size_t count) override;

    bool uses_continuous_queue() const noexcept override;
    bool has_pending_audio() const noexcept override;

    void step(
        const __half* d_thinker_hidden,
        int32_t text_token,
        TalkerFrameOutput& out,
        float* host_pcm_1920_out,
        cudaStream_t stream
    ) override;

    int talker_d_model() const noexcept;
    int talker_num_layers() const noexcept;
    int depth_layers() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace duplex
