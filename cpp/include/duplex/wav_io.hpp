#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace duplex {

struct WavAudio {
    int32_t sample_rate = 24000;
    int32_t num_channels = 1;
    std::vector<float> samples; // interleaved normalized [-1.0, 1.0]
};

/**
 * Reads a PCM16 or IEEE-float32 RIFF/WAVE file into normalized float samples.
 * Mixes multi-channel audio down to mono when `force_mono == true`.
 */
WavAudio read_wav_file(const std::string& path, bool force_mono = true);

/**
 * Writes mono normalized float samples [-1, 1] as 16-bit PCM RIFF/WAVE.
 */
void write_wav_pcm16(
    const std::string& path,
    const float* samples,
    size_t num_samples,
    int32_t sample_rate
);

/**
 * Linear resampler for streaming or offline conversion (e.g., 16 kHz <-> 24 kHz).
 */
std::vector<float> resample_linear(
    const float* in,
    size_t in_len,
    int32_t src_rate,
    int32_t dst_rate
);

} // namespace duplex
