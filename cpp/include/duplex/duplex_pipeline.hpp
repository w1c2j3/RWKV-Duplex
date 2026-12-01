#pragma once

#include "duplex/audio_frontend.hpp"
#include "duplex/lightning_bridge.hpp"
#include "duplex/perception_encoder.hpp"
#include "duplex/ring_buffer.hpp"
#include "duplex/talker_engine.hpp"
#include "duplex/tool_runtime.hpp"
#include "duplex/types.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace duplex {

struct FrameTrace {
    int64_t frame_idx = 0;
    int32_t text_token = to_id(ControlToken::kDuplexSil);
    int32_t tool_token = to_id(ControlToken::kToolPad);
    int32_t injected_prev_tool_token = to_id(ControlToken::kToolPad);
    TalkerFrameOutput talker_out;
    FrameMetrics metrics;
};

/**
 * 12.5 Hz (80ms) Frame-Locked Full-Duplex Pipeline.
 * Owns a single cudaStream_t, lock-free capture/playback SPSC ring buffers,
 * Perception, Thinker, Talker, AEC, and Thread-3 ToolRuntime.
 */
class DuplexPipeline {
public:
    DuplexPipeline(
        const DuplexConfig& cfg,
        std::unique_ptr<IAecProcessor> aec,
        std::unique_ptr<IPerceptionEncoder> perception,
        std::unique_ptr<ILightningThinkerEngine> thinker,
        std::unique_ptr<IRwkvTalkerEngine> talker,
        std::string system_prompt_cache_key = "default_duplex_v1"
    );
    ~DuplexPipeline();

    DuplexPipeline(const DuplexPipeline&) = delete;
    DuplexPipeline& operator=(const DuplexPipeline&) = delete;

    ToolRuntime& tool_runtime() noexcept { return tool_runtime_; }

    /** Reset conversation state back to cached system prompt. */
    void reset();

    /**
     * Synchronous single 80ms frame step (1280 capture samples @ 16kHz -> 1920 samples @ 24kHz).
     * Useful for deterministic unit tests and offline frame-by-frame evaluation.
     */
    void step_frame(
        const float* mic_pcm_1280,
        float* speaker_pcm_1920_out,
        FrameTrace* trace_out = nullptr
    );

    /** Multi-threaded async mode: Thread 2 pulls 1280-sample frames from capture_ring_. */
    void start();
    void stop();

    size_t push_mic_samples(const float* pcm_16k, size_t count);
    size_t pop_speaker_samples(float* pcm_24k_out, size_t max_count);
    size_t available_speaker_samples() const noexcept { return playback_ring_.available_read(); }

    void set_frame_callback(std::function<void(const FrameTrace&)> cb);

private:
    void engine_loop();

    DuplexConfig cfg_;
    std::unique_ptr<IAecProcessor> aec_;
    std::unique_ptr<IPerceptionEncoder> perception_;
    std::unique_ptr<ILightningThinkerEngine> thinker_;
    std::unique_ptr<IRwkvTalkerEngine> talker_;
    ToolRuntime tool_runtime_;

    std::string cache_key_;
    ILightningThinkerEngine::SessionHandle session_ = 0;

    cudaStream_t stream_ = nullptr;
    __half* d_audio_embed_ = nullptr;

    int32_t prev_text_token_ = to_id(ControlToken::kDuplexSil);
    int32_t prev_tool_token_ = to_id(ControlToken::kToolPad);
    int64_t frame_idx_ = 0;

    std::vector<float> clean_pcm_buf_;
    std::vector<float> frame_in_buf_;
    std::vector<float> frame_out_buf_;

    // Lock-free SPSC queues (~1.6s capacity each)
    SpscRingBuffer<float> capture_ring_{32768};
    SpscRingBuffer<float> playback_ring_{65536};

    std::atomic<bool> running_{false};
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    std::thread engine_thread_;

    std::mutex cb_mu_;
    std::function<void(const FrameTrace&)> frame_cb_;
};

} // namespace duplex
