#include "duplex/wav_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace duplex {
namespace {

uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void write_u16_le(std::ofstream& f, uint16_t v) {
    const uint8_t b[2] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu)
    };
    f.write(reinterpret_cast<const char*>(b), 2);
}

void write_u32_le(std::ofstream& f, uint32_t v) {
    const uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu)
    };
    f.write(reinterpret_cast<const char*>(b), 4);
}

} // namespace

WavAudio read_wav_file(const std::string& path, bool force_mono) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("read_wav_file: cannot open " + path);
    }
    f.seekg(0, std::ios::end);
    const std::streamoff fsize = f.tellg();
    if (fsize < 44) {
        throw std::runtime_error("read_wav_file: file too small: " + path);
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    f.read(reinterpret_cast<char*>(buf.data()), fsize);

    if (std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        throw std::runtime_error("read_wav_file: invalid RIFF/WAVE header: " + path);
    }

    uint16_t audio_format = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_bytes = 0;

    size_t pos = 12;
    while (pos + 8 <= buf.size()) {
        const uint8_t* hdr = buf.data() + pos;
        const uint32_t chunk_sz = read_u32_le(hdr + 4);
        pos += 8;
        if (pos + chunk_sz > buf.size()) {
            break;
        }
        if (std::memcmp(hdr, "fmt ", 4) == 0 && chunk_sz >= 16) {
            audio_format = read_u16_le(buf.data() + pos);
            channels = read_u16_le(buf.data() + pos + 2);
            sample_rate = read_u32_le(buf.data() + pos + 4);
            bits_per_sample = read_u16_le(buf.data() + pos + 14);
        } else if (std::memcmp(hdr, "data", 4) == 0) {
            data_ptr = buf.data() + pos;
            data_bytes = chunk_sz;
        }
        pos += chunk_sz + (chunk_sz & 1u);
    }

    if (!data_ptr || channels == 0 || sample_rate == 0) {
        throw std::runtime_error("read_wav_file: missing fmt or data chunk: " + path);
    }

    WavAudio out;
    out.sample_rate = static_cast<int32_t>(sample_rate);
    const size_t bytes_per_sample = bits_per_sample / 8;
    if (bytes_per_sample == 0) {
        throw std::runtime_error("read_wav_file: invalid bits_per_sample");
    }
    const size_t num_frames = data_bytes / (bytes_per_sample * channels);
    std::vector<float> interleaved(num_frames * channels, 0.0f);

    if (audio_format == 1 && bits_per_sample == 16) {
        for (size_t i = 0; i < interleaved.size(); ++i) {
            const int16_t s = static_cast<int16_t>(read_u16_le(data_ptr + i * 2));
            interleaved[i] = static_cast<float>(s) / 32768.0f;
        }
    } else if (audio_format == 3 && bits_per_sample == 32) {
        std::memcpy(interleaved.data(), data_ptr, interleaved.size() * sizeof(float));
    } else {
        throw std::runtime_error(
            "read_wav_file: unsupported format=" + std::to_string(audio_format) +
            " bits=" + std::to_string(bits_per_sample)
        );
    }

    if (force_mono && channels > 1) {
        out.num_channels = 1;
        out.samples.resize(num_frames);
        const float inv_ch = 1.0f / static_cast<float>(channels);
        for (size_t i = 0; i < num_frames; ++i) {
            float sum = 0.0f;
            for (uint16_t c = 0; c < channels; ++c) {
                sum += interleaved[i * channels + c];
            }
            out.samples[i] = sum * inv_ch;
        }
    } else {
        out.num_channels = static_cast<int32_t>(channels);
        out.samples = std::move(interleaved);
    }
    return out;
}

void write_wav_pcm16(
    const std::string& path,
    const float* samples,
    size_t num_samples,
    int32_t sample_rate
) {
    if (sample_rate <= 0) {
        throw std::invalid_argument("write_wav_pcm16: sample_rate must be positive");
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        throw std::runtime_error("write_wav_pcm16: cannot open " + path);
    }
    const uint32_t data_bytes = static_cast<uint32_t>(num_samples * sizeof(int16_t));
    f.write("RIFF", 4);
    write_u32_le(f, 36u + data_bytes);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    write_u32_le(f, 16u);
    write_u16_le(f, 1u); // PCM
    write_u16_le(f, 1u); // mono
    write_u32_le(f, static_cast<uint32_t>(sample_rate));
    write_u32_le(f, static_cast<uint32_t>(sample_rate) * 2u);
    write_u16_le(f, 2u); // block align
    write_u16_le(f, 16u);
    f.write("data", 4);
    write_u32_le(f, data_bytes);

    std::vector<int16_t> pcm(num_samples);
    for (size_t i = 0; i < num_samples; ++i) {
        const float clamped = std::clamp(samples[i], -1.0f, 1.0f);
        pcm[i] = static_cast<int16_t>(std::lrintf(clamped * 32767.0f));
    }
    if (!pcm.empty()) {
        f.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));
    }
    if (!f) {
        throw std::runtime_error("write_wav_pcm16: write failed: " + path);
    }
}

std::vector<float> resample_linear(
    const float* in,
    size_t in_len,
    int32_t src_rate,
    int32_t dst_rate
) {
    if (in_len == 0 || src_rate <= 0 || dst_rate <= 0) return {};
    if (src_rate == dst_rate) {
        return std::vector<float>(in, in + in_len);
    }
    const size_t out_len = static_cast<size_t>(
        std::llround(static_cast<double>(in_len) * static_cast<double>(dst_rate) / static_cast<double>(src_rate))
    );
    std::vector<float> out(out_len);
    const double ratio = static_cast<double>(src_rate) / static_cast<double>(dst_rate);
    for (size_t i = 0; i < out_len; ++i) {
        const double src_pos = static_cast<double>(i) * ratio;
        const size_t idx0 = std::min(in_len - 1, static_cast<size_t>(src_pos));
        const size_t idx1 = std::min(in_len - 1, idx0 + 1);
        const float frac = static_cast<float>(src_pos - static_cast<double>(idx0));
        out[i] = in[idx0] * (1.0f - frac) + in[idx1] * frac;
    }
    return out;
}

} // namespace duplex
