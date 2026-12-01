#include "duplex/duplex_pipeline.hpp"

#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

namespace duplex {

namespace {

void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

double elapsed_us(
    std::chrono::steady_clock::time_point t0,
    std::chrono::steady_clock::time_point t1
) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

} // namespace

DuplexPipeline::DuplexPipeline(
    const DuplexConfig& cfg,
    std::unique_ptr<IAecProcessor> aec,
    std::unique_ptr<IPerceptionEncoder> perception,
    std::unique_ptr<ILightningThinkerEngine> thinker,
    std::unique_ptr<IRwkvTalkerEngine> talker,
    std::string system_prompt_cache_key
)
    : cfg_(cfg),
      aec_(std::move(aec)),
      perception_(std::move(perception)),
      thinker_(std::move(thinker)),
      talker_(std::move(talker)),
      cache_key_(std::move(system_prompt_cache_key)),
      clean_pcm_buf_(kInputFrameSamples, 0.0f),
      frame_in_buf_(kInputFrameSamples, 0.0f),
      frame_out_buf_(kOutputFrameSamples, 0.0f) {
    if (!aec_ || !perception_ || !thinker_ || !talker_) {
        throw std::invalid_argument("DuplexPipeline components must not be null");
    }

    cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
    cuda_check(
        cudaMalloc(&d_audio_embed_, static_cast<size_t>(cfg_.thinker_d_model) * sizeof(__half)),
        "cudaMalloc d_audio_embed"
    );

    session_ = thinker_->create_session(cache_key_);
}

DuplexPipeline::~DuplexPipeline() {
    stop();
    if (thinker_ && session_ != 0) {
        thinker_->destroy_session(session_);
        session_ = 0;
    }
    if (d_audio_embed_) {
        cudaFree(d_audio_embed_);
        d_audio_embed_ = nullptr;
    }
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void DuplexPipeline::reset() {
    aec_->reset();
    perception_->reset_cache();
    thinker_->reset_session_to_cached_prompt(session_, cache_key_);
    talker_->reset_state();
    capture_ring_.clear();
    playback_ring_.clear();
    prev_text_token_ = to_id(ControlToken::kDuplexSil);
    prev_tool_token_ = to_id(ControlToken::kToolPad);
    frame_idx_ = 0;
}

void DuplexPipeline::step_frame(
    const float* mic_pcm_1280,
    float* speaker_pcm_1920_out,
    FrameTrace* trace_out
) {
    const auto t_start = std::chrono::steady_clock::now();

    aec_->process_capture_frame(mic_pcm_1280, clean_pcm_buf_.data(), kInputFrameSamples);

    // Perception (12.5 Hz Fast Conformer -> GPU FP16 embedding)
    const auto t_p0 = std::chrono::steady_clock::now();
    std::string aux_rnnt;
    perception_->step(clean_pcm_buf_.data(), d_audio_embed_, &aux_rnnt, stream_);
    const auto t_p1 = std::chrono::steady_clock::now();

    // Fetch next injected tool-result token (if Thread 3 completed an async call)
    int32_t injected_tool_tok = to_id(ControlToken::kToolPad);
    if (tool_runtime_.try_pop_injected_token(injected_tool_tok)) {
        prev_tool_token_ = injected_tool_tok;
    } else {
        prev_tool_token_ = to_id(ControlToken::kToolPad);
    }

    // Thinker (RWKV-7 G1l via rwkv_lightning_cuda in-process)
    const auto t_th0 = std::chrono::steady_clock::now();
    ThinkerStepOutput thinker_out;
    thinker_->forward_duplex_step(
        session_,
        d_audio_embed_,
        prev_text_token_,
        prev_tool_token_,
        thinker_out,
        stream_
    );
    const auto t_th1 = std::chrono::steady_clock::now();

    // Dispatch parallel tool token to Thread 3 (non-blocking)
    tool_runtime_.on_tool_token(thinker_out.tool_token);

    // Talker (RWKV-7 Talker + Mimi Decoder)
    const auto t_ta0 = std::chrono::steady_clock::now();
    TalkerFrameOutput talker_out;
    talker_->step(
        thinker_out.d_hidden_out,
        thinker_out.text_token,
        talker_out,
        speaker_pcm_1920_out,
        stream_
    );
    const auto t_ta1 = std::chrono::steady_clock::now();

    if (speaker_pcm_1920_out != nullptr) {
        aec_->feed_render_frame(speaker_pcm_1920_out, kOutputFrameSamples);
    }

    prev_text_token_ = thinker_out.text_token;

    FrameTrace trace;
    trace.frame_idx = frame_idx_++;
    trace.text_token = thinker_out.text_token;
    trace.tool_token = thinker_out.tool_token;
    trace.injected_prev_tool_token = prev_tool_token_;
    trace.talker_out = talker_out;
    trace.metrics.perception_us = elapsed_us(t_p0, t_p1);
    trace.metrics.thinker_us = elapsed_us(t_th0, t_th1);
    trace.metrics.talker_us = elapsed_us(t_ta0, t_ta1);
    trace.metrics.total_us = elapsed_us(t_start, t_ta1);

    if (trace_out != nullptr) {
        *trace_out = trace;
    }

    std::function<void(const FrameTrace&)> cb;
    {
        std::lock_guard<std::mutex> lk(cb_mu_);
        cb = frame_cb_;
    }
    if (cb) {
        cb(trace);
    }
}

void DuplexPipeline::start() {
    if (running_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    tool_runtime_.start();
    engine_thread_ = std::thread(&DuplexPipeline::engine_loop, this);
}

void DuplexPipeline::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    wake_cv_.notify_all();
    if (engine_thread_.joinable()) {
        engine_thread_.join();
    }
    tool_runtime_.stop();
}

size_t DuplexPipeline::push_mic_samples(const float* pcm_16k, size_t count) {
    const size_t pushed = capture_ring_.push(pcm_16k, count);
    if (capture_ring_.available_read() >= kInputFrameSamples) {
        wake_cv_.notify_one();
    }
    return pushed;
}

size_t DuplexPipeline::pop_speaker_samples(float* pcm_24k_out, size_t max_count) {
    return playback_ring_.pop(pcm_24k_out, max_count);
}

void DuplexPipeline::set_frame_callback(std::function<void(const FrameTrace&)> cb) {
    std::lock_guard<std::mutex> lk(cb_mu_);
    frame_cb_ = std::move(cb);
}

void DuplexPipeline::engine_loop() {
    while (running_.load(std::memory_order_acquire)) {
        if (capture_ring_.available_read() < kInputFrameSamples) {
            std::unique_lock<std::mutex> lk(wake_mu_);
            wake_cv_.wait_for(lk, std::chrono::milliseconds(5), [this] {
                return !running_.load(std::memory_order_acquire) ||
                       capture_ring_.available_read() >= kInputFrameSamples;
            });
            continue;
        }

        const size_t popped = capture_ring_.pop(frame_in_buf_.data(), kInputFrameSamples);
        if (popped == kInputFrameSamples) {
            step_frame(frame_in_buf_.data(), frame_out_buf_.data(), nullptr);
            playback_ring_.push(frame_out_buf_.data(), kOutputFrameSamples);
        }
    }
}

} // namespace duplex
