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
