#pragma once

#include "duplex/perception_encoder.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <memory>
#include <string>

namespace duplex {

class LightningThinkerEngine;

/**
 * Native CUDA/cuBLAS Causal Sliding-Window SenseVoice-Small (~200M) 12.5 Hz Perception Encoder.
 *
 * Loads `sensevoice_encoder_512.safetensors` exported by
 * `train_py.models.sensevoice_encoder.export_sensevoice_encoder_safetensors`, runs streaming
 * 16kHz Kaldi 80-bin log-Mel + LFR(7, 6) + CMVN + 70-layer SAN-M Conformer on GPU with a strict
 * causal history window (0 future lookahead), outputs normalized 512-dim FP16 semantic features,
 * and optionally projects directly into Thinker `d_model` on GPU via
 * `LightningThinkerEngine::project_audio_features_gpu`.
 */
class SenseVoicePerceptionEncoder final : public IPerceptionEncoder {
public:
    static constexpr int kSemanticDim = 512;

    explicit SenseVoicePerceptionEncoder(
        const std::string& safetensors_path_or_dir,
        LightningThinkerEngine* adapter_engine = nullptr
    );
    ~SenseVoicePerceptionEncoder() override;

    SenseVoicePerceptionEncoder(const SenseVoicePerceptionEncoder&) = delete;
    SenseVoicePerceptionEncoder& operator=(const SenseVoicePerceptionEncoder&) = delete;

    void reset_cache() override;

    void step(
        const float* host_pcm_1280,
        __half* d_audio_embed_out,
        std::string* aux_rnnt_delta,
        cudaStream_t stream
    ) override;

    bool has_soft_semantic_bridge() const noexcept;

    /**
     * Streaming 12.5 Hz (80ms) continuous soft-semantic bridge directly into RWKV-7's native embedding manifold.
     *
     * Runs the 70-layer causal sliding-window SenseVoice SAN-M Conformer on GPU (4-LFR = 240ms lookahead),
     * evaluates all newly matured 60ms LFR frames (0..2 per 80ms step) through `ctc.weight/bias`, blends top-4
     * non-blank continuous probabilities with `LightningThinkerEngine::raw_emb_table_gpu()` in VRAM, applies
     * continuous CTC dedup + acoustic gating, and writes `out_count` (0..2) `[embed_dim]` __half vectors to
     * `d_soft_embeds_out` (caller allocates >= `2 * embed_dim` __half elements).
     */
    int step_soft_semantic(
        const float* host_pcm_1280,
        float in_rms,
        __half* d_soft_embeds_out,
        cudaStream_t stream
    );

    int embed_dim() const noexcept override { return embed_dim_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int embed_dim_ = kSemanticDim;
};

} // namespace duplex
