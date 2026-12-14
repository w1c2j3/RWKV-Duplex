#pragma once

#include <cstddef>

namespace duplex {

/**
 * Acoustic Echo Cancellation (AEC) interface for 10ms / 80ms PCM frames.
 * Implement with WebRTC AEC3 in production.
 */
class IAecProcessor {
public:
    virtual ~IAecProcessor() = default;

    /** Feed speaker render reference audio (16 kHz resampled or native) to AEC3. */
    virtual void feed_render_frame(const float* render_pcm, size_t num_samples) = 0;

    /** Process microphone capture audio in-place/out-of-place to remove speaker echo. */
    virtual void process_capture_frame(const float* mic_pcm, float* clean_pcm, size_t num_samples) = 0;

    virtual void reset() = 0;
};

/** Pass-through AEC used for closed-loop tests and headphone/echo-free setups. */
class PassThroughAec final : public IAecProcessor {
public:
    void feed_render_frame(const float* render_pcm, size_t num_samples) override;
    void process_capture_frame(const float* mic_pcm, float* clean_pcm, size_t num_samples) override;
    void reset() override;
};

/**
 * Applies a smooth half-cosine fade-out over the first `num_samples` of `pcm`
 * (typically 20ms = 480 samples @ 24 kHz) on barge-in / <agent_eos>.
 */
void apply_cosine_fade_out(float* pcm, size_t num_samples) noexcept;

} // namespace duplex
