#include "duplex/audio_frontend.hpp"

#include <algorithm>
#include <cmath>

namespace duplex {

void PassThroughAec::feed_render_frame(const float* /*render_pcm*/, size_t /*num_samples*/) {}

void PassThroughAec::process_capture_frame(
    const float* mic_pcm,
    float* clean_pcm,
    size_t num_samples
) {
    if (mic_pcm == nullptr || clean_pcm == nullptr || num_samples == 0) {
        return;
    }
    std::copy_n(mic_pcm, num_samples, clean_pcm);
}

void PassThroughAec::reset() {}

void apply_cosine_fade_out(float* pcm, size_t num_samples) noexcept {
    if (pcm == nullptr || num_samples == 0) {
        return;
    }
    if (num_samples == 1) {
        pcm[0] = 0.0f;
        return;
    }
    constexpr float kPi = 3.14159265358979323846f;
    const float denom = static_cast<float>(num_samples - 1);
    for (size_t i = 0; i < num_samples; ++i) {
        const float t = static_cast<float>(i) / denom;
        const float gain = 0.5f * (1.0f + std::cos(kPi * t));
        pcm[i] *= gain;
    }
}

} // namespace duplex
