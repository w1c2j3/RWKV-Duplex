#pragma once

#include "duplex/perception_encoder.hpp"
#include "duplex/rwkv_mimi_talker.hpp"
#include "duplex/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace duplex {

class LightningThinkerEngine;

/**
 * Pure C++/CUDA (zero PyTorch, zero ONNXRuntime) streaming Kyutai Mimi 12.5 Hz Audio Codec.
 * Loads official `kyutai/mimi` `model.safetensors` weights directly onto GPU and executes:
 *   - Causal Streaming Encoder: 1920 samples @ 24 kHz (80ms) -> 512-dim continuous latent
 *     (FP16 on GPU) + 8 RVQ discrete codes (1 semantic + 7 acoustic, codebook_size=2048).
 *   - Causal Streaming Decoder: 8 RVQ discrete codes -> 1920 samples @ 24 kHz PCM (80ms).
 */
class MimiCodec {
public:
    static constexpr int kLatentDim = 512;
    static constexpr int kCodebookDim = 256;
    static constexpr int kCodebookSize = kMimiCodebookSize; // 2048
    static constexpr int kNumCodebooks = kMimiNumCodebooks; // 8 (1 semantic + 7 acoustic)
    static constexpr int kSampleRate = kOutputSampleRate;   // 24000
    static constexpr int kFrameSamples = kOutputFrameSamples; // 1920 (80ms @ 24kHz)

    explicit MimiCodec(const std::string& safetensors_path);
    ~MimiCodec();

    MimiCodec(const MimiCodec&) = delete;
    MimiCodec& operator=(const MimiCodec&) = delete;

    void reset_encoder();
    void reset_decoder();
    void reset();

    /**
     * Streaming 12.5 Hz encode of one 80ms 24 kHz frame (`host_pcm_1920`).
     * Writes 512-dim FP16 continuous Mimi latent to `d_feat_512_out` (if non-null)
     * and 8 RVQ discrete codes (1 semantic + 7 acoustic) to `host_codes_out` (if non-null).
     */
    void encode_frame_24k(
        const float* host_pcm_1920,
        __half* d_feat_512_out,
        std::array<int32_t, kMimiNumCodebooks>* host_codes_out,
        cudaStream_t stream = nullptr
    );

    /**
     * Streaming 12.5 Hz decode of 8 RVQ discrete codes -> 1920 samples @ 24 kHz PCM.
     */
    void decode_frame_24k(
        const std::array<int32_t, kMimiNumCodebooks>& codes,
        float* host_pcm_1920_out,
        cudaStream_t stream = nullptr
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * Real Kyutai Mimi implementation of `IMimiAcousticDecoder` that plugs directly into
 * `LightningRwkvMimiTalker`.
 */
class MimiAcousticDecoder final : public IMimiAcousticDecoder {
public:
    explicit MimiAcousticDecoder(std::shared_ptr<MimiCodec> codec, cudaStream_t stream = nullptr);

    void reset() override;

    void decode_frame(
        const std::array<int32_t, kMimiNumCodebooks>& codes,
        float* host_pcm_1920_out
    ) override;

private:
    std::shared_ptr<MimiCodec> codec_;
    cudaStream_t stream_ = nullptr;
};

/**
 * Real Kyutai Mimi implementation of `IPerceptionEncoder` (1280 samples @ 16 kHz ->
 * resampled 1920 @ 24 kHz -> Mimi 12.5 Hz 512-dim GPU FP16 latent -> optional
 * `LightningThinkerEngine::project_audio_features_gpu` into Thinker `d_model`).
 */
class MimiPerceptionEncoder final : public IPerceptionEncoder {
public:
    explicit MimiPerceptionEncoder(
        std::shared_ptr<MimiCodec> codec,
        LightningThinkerEngine* adapter_engine = nullptr
    );
    ~MimiPerceptionEncoder() override;

    void reset_cache() override;

    void step(
        const float* host_pcm_1280,
        __half* d_audio_embed_out,
        std::string* aux_rnnt_delta,
        cudaStream_t stream
    ) override;

    int embed_dim() const noexcept override { return embed_dim_; }

private:
    std::shared_ptr<MimiCodec> codec_;
    LightningThinkerEngine* adapter_engine_ = nullptr;
    int embed_dim_ = MimiCodec::kLatentDim;
    __half* d_latent_512_ = nullptr;
};

} // namespace duplex
