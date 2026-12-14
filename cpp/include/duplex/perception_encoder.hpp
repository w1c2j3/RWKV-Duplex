#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace duplex {

/**
 * Streaming 12.5 Hz Perception Encoder interface (Cache-Aware Fast Conformer + Audio Adapter).
 * Consumes 1280 samples (80ms @ 16 kHz) per step and writes an FP16 embedding vector to GPU.
 */
class IPerceptionEncoder {
public:
    virtual ~IPerceptionEncoder() = default;

    virtual void reset_cache() = 0;

    virtual void step(
        const float* host_pcm_1280,
        __half* d_audio_embed_out,
        std::string* aux_rnnt_delta,
        cudaStream_t stream
    ) = 0;

    virtual int embed_dim() const noexcept = 0;
};

/**
 * Deterministic mock implementation of Cache-Aware Fast Conformer + Audio Adapter.
 * Computes real RMS energy on each 80ms frame and uploads deterministic FP16 embeddings to GPU
 * so downstream CUDA fusion kernels execute with realistic speech/silence/barge-in dynamics.
 */
class MockFastConformerEncoder final : public IPerceptionEncoder {
public:
    explicit MockFastConformerEncoder(int embed_dim, float speech_rms_threshold = 0.02f);
    ~MockFastConformerEncoder() override = default;

    void reset_cache() override;

    void step(
        const float* host_pcm_1280,
        __half* d_audio_embed_out,
        std::string* aux_rnnt_delta,
        cudaStream_t stream
    ) override;

    int embed_dim() const noexcept override { return embed_dim_; }
    float last_rms() const noexcept { return last_rms_; }

private:
    int embed_dim_;
    float speech_rms_threshold_;
    int64_t frame_index_ = 0;
    float last_rms_ = 0.0f;
    std::vector<__half> host_embed_buf_;
};

} // namespace duplex
