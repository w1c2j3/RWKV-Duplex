#pragma once

#include "duplex/talker_engine.hpp"
#include "duplex/types.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace duplex {

struct KokoroTalkerOptions {
    std::string model_dir = "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia";
    std::string sherpa_lib_dir; // Auto-detected from .venv if empty
    std::string ref_wav = "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/ref_nahida_24k.wav";
    std::string ref_text = "在以前的研究里，";
    int speaker_id = 47;        // Studio Mandarin speaker ID (0..102 for Kokoro)
    float speed = 0.96f;        // Matched to 12.5 Hz Thinker ~4.1 chars/s conversational pace
    int num_steps = 4;          // Flow-matching steps when model_dir is ZipVoice-Distill
    int num_threads = 6;        // Leaves half CPU cores free so 12.5 Hz CUDA thread stays <20ms
};

/**
 * Studio-grade 24 kHz Chinese streaming Talker backed by Kokoro-v1.1 (via sherpa-onnx C API).
 * Runs neural waveform synthesis on a background CPU worker thread so the 12.5 Hz RWKV-7
 * Thinker loop stays non-blocking (< 15 ms/frame), while supporting instant <= 400 ms
 * barge-in fade-out and state reset.
 */
class KokoroTalkerEngine final : public IRwkvTalkerEngine {
public:
    explicit KokoroTalkerEngine(const KokoroTalkerOptions& opts);
    ~KokoroTalkerEngine() override;

    KokoroTalkerEngine(const KokoroTalkerEngine&) = delete;
    KokoroTalkerEngine& operator=(const KokoroTalkerEngine&) = delete;

    void reset_state() override;
    void request_barge_in() noexcept override;
    void enqueue_utf8_text(const std::string& utf8) override;

    void step(
        const __half* d_thinker_hidden,
        int32_t text_token,
        TalkerFrameOutput& out,
        float* host_pcm_1920_out,
        cudaStream_t stream
    ) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace duplex
