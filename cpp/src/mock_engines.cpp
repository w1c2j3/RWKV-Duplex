#include "duplex/lightning_bridge.hpp"
#include "duplex/perception_encoder.hpp"
#include "duplex/talker_engine.hpp"
#include "duplex/audio_frontend.hpp"
#include "modality_fusion.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace duplex {

namespace {

void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

// ASCII token helper compatible with ToolRuntime default tokenizer (id = byte + 1).
constexpr int32_t ascii_tok(char c) noexcept {
    return static_cast<int32_t>(static_cast<unsigned char>(c)) + 1;
}

const std::vector<int32_t>& demo_tool_sequence() {
    static const std::vector<int32_t> kSeq = [] {
        std::vector<int32_t> v;
        v.push_back(to_id(ControlToken::kToolBos));
        const std::string payload = R"({"name":"weather","city":"Beijing"})";
        for (char c : payload) {
            v.push_back(ascii_tok(c));
        }
        v.push_back(to_id(ControlToken::kToolEos));
        return v;
    }();
    return kSeq;
}

} // namespace

// ---------------------------------------------------------------------------
// MockFastConformerEncoder
// ---------------------------------------------------------------------------

MockFastConformerEncoder::MockFastConformerEncoder(int embed_dim, float speech_rms_threshold)
    : embed_dim_(embed_dim),
      speech_rms_threshold_(speech_rms_threshold),
      host_embed_buf_(static_cast<size_t>(embed_dim)) {}

void MockFastConformerEncoder::reset_cache() {
    frame_index_ = 0;
    last_rms_ = 0.0f;
}

void MockFastConformerEncoder::step(
    const float* host_pcm_1280,
    __half* d_audio_embed_out,
    std::string* aux_rnnt_delta,
    cudaStream_t stream
) {
    double energy_sum = 0.0;
    if (host_pcm_1280 != nullptr) {
        for (int i = 0; i < kInputFrameSamples; ++i) {
            const double s = static_cast<double>(host_pcm_1280[i]);
            energy_sum += s * s;
        }
    }
    last_rms_ = static_cast<float>(std::sqrt(energy_sum / static_cast<double>(kInputFrameSamples)));

    const bool is_speech = last_rms_ >= speech_rms_threshold_;
    host_embed_buf_[0] = __float2half(last_rms_);
    for (int i = 1; i < embed_dim_; ++i) {
        const float val = is_speech
            ? 0.05f * std::sin(0.013f * static_cast<float>(i + frame_index_))
            : 0.001f * std::cos(0.007f * static_cast<float>(i));
        host_embed_buf_[static_cast<size_t>(i)] = __float2half(val);
    }

    cuda_check(
        cudaMemcpyAsync(
            d_audio_embed_out,
            host_embed_buf_.data(),
            static_cast<size_t>(embed_dim_) * sizeof(__half),
            cudaMemcpyHostToDevice,
            stream
        ),
        "MockFastConformerEncoder H2D copy"
    );

    if (aux_rnnt_delta != nullptr) {
        *aux_rnnt_delta = is_speech ? "[speech]" : "";
    }
    ++frame_index_;
}

// ---------------------------------------------------------------------------
// MockLightningThinkerEngine
// ---------------------------------------------------------------------------

MockLightningThinkerEngine::MockLightningThinkerEngine(
    const DuplexConfig& cfg,
    bool enable_demo_tool_call
)
    : cfg_(cfg), enable_demo_tool_call_(enable_demo_tool_call) {
    const int d = cfg_.thinker_d_model;
    const size_t emb_elems = static_cast<size_t>(cfg_.vocab_size) * static_cast<size_t>(d);

    cuda_check(cudaMalloc(&d_emb_raw_, emb_elems * sizeof(__half)), "cudaMalloc d_emb_raw");
    cuda_check(cudaMalloc(&d_ln0_w_, static_cast<size_t>(d) * sizeof(__half)), "cudaMalloc d_ln0_w");
    cuda_check(cudaMalloc(&d_ln0_b_, static_cast<size_t>(d) * sizeof(__half)), "cudaMalloc d_ln0_b");
    cuda_check(cudaMalloc(&d_fused_x_, static_cast<size_t>(d) * sizeof(__half)), "cudaMalloc d_fused_x");
    cuda_check(cudaMalloc(&d_hidden_out_, static_cast<size_t>(d) * sizeof(__half)), "cudaMalloc d_hidden_out");

    // Initialize ln0 weight = 1.0, bias = 0.0, and deterministic small embeddings.
    std::vector<__half> h_ln_w(static_cast<size_t>(d), __float2half(1.0f));
    std::vector<__half> h_ln_b(static_cast<size_t>(d), __float2half(0.0f));
    cuda_check(
        cudaMemcpy(d_ln0_w_, h_ln_w.data(), static_cast<size_t>(d) * sizeof(__half), cudaMemcpyHostToDevice),
        "cudaMemcpy d_ln0_w"
    );
    cuda_check(
        cudaMemcpy(d_ln0_b_, h_ln_b.data(), static_cast<size_t>(d) * sizeof(__half), cudaMemcpyHostToDevice),
        "cudaMemcpy d_ln0_b"
    );

    // Populate embedding table with small deterministic pattern in chunks to keep init fast.
    std::vector<__half> h_emb(emb_elems);
    for (size_t row = 0; row < static_cast<size_t>(cfg_.vocab_size); ++row) {
        const float base = 0.02f * std::sin(static_cast<float>(row % 97) * 0.11f);
        for (int col = 0; col < d; ++col) {
            const float val = base + 0.01f * std::cos(static_cast<float>((col + row) % 61) * 0.17f);
            h_emb[row * static_cast<size_t>(d) + static_cast<size_t>(col)] = __float2half(val);
        }
    }
    cuda_check(
        cudaMemcpy(d_emb_raw_, h_emb.data(), emb_elems * sizeof(__half), cudaMemcpyHostToDevice),
        "cudaMemcpy d_emb_raw"
    );
}

MockLightningThinkerEngine::~MockLightningThinkerEngine() {
    if (d_emb_raw_) cudaFree(d_emb_raw_);
    if (d_ln0_w_) cudaFree(d_ln0_w_);
    if (d_ln0_b_) cudaFree(d_ln0_b_);
    if (d_fused_x_) cudaFree(d_fused_x_);
    if (d_hidden_out_) cudaFree(d_hidden_out_);
}

ILightningThinkerEngine::SessionHandle MockLightningThinkerEngine::create_session(
    const std::string& system_prompt_cache_key
) {
    const SessionHandle handle = next_handle_++;
    SessionState st;
    st.cache_key = system_prompt_cache_key;
    sessions_.emplace(handle, std::move(st));
    return handle;
}

void MockLightningThinkerEngine::destroy_session(SessionHandle session) {
    sessions_.erase(session);
}

void MockLightningThinkerEngine::reset_session_to_cached_prompt(
    SessionHandle session,
    const std::string& system_prompt_cache_key
) {
    auto it = sessions_.find(session);
    if (it != sessions_.end()) {
        it->second = SessionState{};
        it->second.cache_key = system_prompt_cache_key;
    }
}

void MockLightningThinkerEngine::forward_duplex_step(
    SessionHandle session,
    const __half* d_audio_embed,
    int32_t prev_text_token,
    int32_t prev_tool_token,
    ThinkerStepOutput& out,
    cudaStream_t stream
) {
    auto it = sessions_.find(session);
    if (it == sessions_.end()) {
        throw std::runtime_error("Invalid Thinker SessionHandle");
    }
    SessionState& st = it->second;

    if (prev_tool_token != to_id(ControlToken::kToolPad)) {
        ++st.observed_tool_result_tokens;
    }

    // 1. Run real fused modality-fusion + FP32 LN0 CUDA kernel on GPU.
    cuda_check(
        cuda::launch_modality_fusion_ln0(
            d_audio_embed,
            d_emb_raw_,
            prev_text_token,
            prev_tool_token,
            cfg_.vocab_size,
            cfg_.alpha_audio,
            cfg_.beta_text,
            cfg_.gamma_tool,
            d_ln0_w_,
            d_ln0_b_,
            d_fused_x_,
            cfg_.thinker_d_model,
            cfg_.layer_norm_eps,
            cfg_.keep_ln0_unfolded,
            stream
        ),
        "launch_modality_fusion_ln0"
    );

    cuda_check(
        cudaMemcpyAsync(
            d_hidden_out_,
            d_fused_x_,
            static_cast<size_t>(cfg_.thinker_d_model) * sizeof(__half),
            cudaMemcpyDeviceToDevice,
            stream
        ),
        "MockThinker hidden copy"
    );

    // Read element 0 of d_audio_embed (encodes frame RMS energy from Perception).
    __half h_rms{};
    cuda_check(
        cudaMemcpyAsync(&h_rms, d_audio_embed, sizeof(__half), cudaMemcpyDeviceToHost, stream),
        "MockThinker read speech indicator"
    );
    cuda_check(cudaStreamSynchronize(stream), "MockThinker stream sync");

    const float rms = __half2float(h_rms);
    const bool user_speech = rms >= 0.02f;

    int32_t next_text = to_id(ControlToken::kDuplexSil);
    int32_t next_tool = to_id(ControlToken::kToolPad);

    switch (st.phase) {
        case TurnPhase::kListening: {
            if (user_speech) {
                st.phase = TurnPhase::kUserSpeaking;
                st.user_speech_frames = 1;
                st.user_silence_frames = 0;
            }
            next_text = to_id(ControlToken::kDuplexSil);
            break;
        }
        case TurnPhase::kUserSpeaking: {
            if (user_speech) {
                ++st.user_speech_frames;
                st.user_silence_frames = 0;
                next_text = to_id(ControlToken::kDuplexSil);
            } else {
                ++st.user_silence_frames;
                if (st.user_silence_frames >= 2) {
                    st.phase = TurnPhase::kAgentSpeaking;
                    st.agent_step = 0;
                    st.tool_emit_idx = 0;
                    st.tool_triggered_this_turn = false;
                    next_text = to_id(ControlToken::kAgentBos);
                } else {
                    next_text = to_id(ControlToken::kDuplexSil);
                }
            }
            break;
        }
        case TurnPhase::kAgentSpeaking: {
            if (user_speech) {
                // Immediate full-duplex barge-in detection
                next_text = to_id(ControlToken::kAgentEos);
                next_tool = to_id(ControlToken::kToolPad);
                st.phase = TurnPhase::kUserSpeaking;
                st.user_speech_frames = 1;
                st.user_silence_frames = 0;
            } else if (st.agent_step >= st.agent_total_steps) {
                next_text = to_id(ControlToken::kAgentEos);
                next_tool = to_id(ControlToken::kToolPad);
                st.phase = TurnPhase::kListening;
            } else {
                // Emit speech text tokens (including on-hold speech during parallel tool call)
                next_text = 100 + (st.agent_step % 50);
                ++st.agent_step;

                if (enable_demo_tool_call_ && !st.tool_triggered_this_turn && st.agent_step >= 2) {
                    const auto& seq = demo_tool_sequence();
                    if (st.tool_emit_idx < static_cast<int>(seq.size())) {
                        next_tool = seq[static_cast<size_t>(st.tool_emit_idx)];
                        ++st.tool_emit_idx;
                        if (st.tool_emit_idx == static_cast<int>(seq.size())) {
                            st.tool_triggered_this_turn = true;
                        }
                    }
                }
            }
            break;
        }
    }

    out.d_hidden_out = d_hidden_out_;
    out.text_token = next_text;
    out.tool_token = next_tool;
}

// ---------------------------------------------------------------------------
// MockRwkvMimiTalker
// ---------------------------------------------------------------------------

MockRwkvMimiTalker::MockRwkvMimiTalker(const DuplexConfig& cfg) : cfg_(cfg) {
    const int d = cfg_.talker_d_model;
    const size_t text_emb_elems = static_cast<size_t>(cfg_.vocab_size) * static_cast<size_t>(d);
    const size_t ac_emb_elems = static_cast<size_t>(cfg_.mimi_num_codebooks) *
                                static_cast<size_t>(cfg_.mimi_codebook_size) *
                                static_cast<size_t>(d);

    cuda_check(cudaMalloc(&d_proj_hidden_, static_cast<size_t>(d) * sizeof(__half)), "cudaMalloc d_proj_hidden");
    cuda_check(cudaMalloc(&d_talker_text_emb_, text_emb_elems * sizeof(__half)), "cudaMalloc d_talker_text_emb");
    cuda_check(cudaMalloc(&d_acoustic_emb_, ac_emb_elems * sizeof(__half)), "cudaMalloc d_acoustic_emb");
    cuda_check(cudaMalloc(&d_talker_ln0_w_, static_cast<size_t>(d) * sizeof(__half)), "cudaMalloc d_talker_ln0_w");
    cuda_check(cudaMalloc(&d_talker_ln0_b_, static_cast<size_t>(d) * sizeof(__half)), "cudaMalloc d_talker_ln0_b");
    cuda_check(cudaMalloc(&d_talker_in_, static_cast<size_t>(d) * sizeof(__half)), "cudaMalloc d_talker_in");
    cuda_check(
        cudaMalloc(&d_prev_codes_, static_cast<size_t>(cfg_.mimi_num_codebooks) * sizeof(int32_t)),
        "cudaMalloc d_prev_codes"
    );

    std::vector<__half> ones(static_cast<size_t>(d), __float2half(1.0f));
    std::vector<__half> zeros(static_cast<size_t>(d), __float2half(0.0f));
    cuda_check(cudaMemcpy(d_talker_ln0_w_, ones.data(), static_cast<size_t>(d) * sizeof(__half), cudaMemcpyHostToDevice), "talker ln0_w");
    cuda_check(cudaMemcpy(d_talker_ln0_b_, zeros.data(), static_cast<size_t>(d) * sizeof(__half), cudaMemcpyHostToDevice), "talker ln0_b");
    cuda_check(cudaMemset(d_talker_text_emb_, 0, text_emb_elems * sizeof(__half)), "memset talker_text_emb");
    cuda_check(cudaMemset(d_acoustic_emb_, 0, ac_emb_elems * sizeof(__half)), "memset acoustic_emb");

    reset_state();
}

MockRwkvMimiTalker::~MockRwkvMimiTalker() {
    if (d_proj_hidden_) cudaFree(d_proj_hidden_);
    if (d_talker_text_emb_) cudaFree(d_talker_text_emb_);
    if (d_acoustic_emb_) cudaFree(d_acoustic_emb_);
    if (d_talker_ln0_w_) cudaFree(d_talker_ln0_w_);
    if (d_talker_ln0_b_) cudaFree(d_talker_ln0_b_);
    if (d_talker_in_) cudaFree(d_talker_in_);
    if (d_prev_codes_) cudaFree(d_prev_codes_);
}

void MockRwkvMimiTalker::reset_state() {
    was_speaking_ = false;
    synth_sample_cursor_ = 0;
    prev_codes_.fill(0);
}

void MockRwkvMimiTalker::step(
    const __half* d_thinker_hidden,
    int32_t text_token,
    TalkerFrameOutput& out,
    float* host_pcm_1920_out,
    cudaStream_t stream
) {
    const int copy_dim = std::min(cfg_.talker_d_model, cfg_.thinker_d_model);
    if (d_thinker_hidden != nullptr) {
        cuda_check(
            cudaMemcpyAsync(
                d_proj_hidden_,
                d_thinker_hidden,
                static_cast<size_t>(copy_dim) * sizeof(__half),
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "MockTalker proj copy"
        );
    }

    cuda_check(
        cudaMemcpyAsync(
            d_prev_codes_,
            prev_codes_.data(),
            static_cast<size_t>(cfg_.mimi_num_codebooks) * sizeof(int32_t),
            cudaMemcpyHostToDevice,
            stream
        ),
        "MockTalker prev_codes H2D"
    );

    cuda_check(
        cuda::launch_talker_cond_fusion(
            d_proj_hidden_,
            d_talker_text_emb_,
            text_token,
            cfg_.vocab_size,
            d_acoustic_emb_,
            d_prev_codes_,
            cfg_.mimi_num_codebooks,
            cfg_.mimi_codebook_size,
            d_talker_ln0_w_,
            d_talker_ln0_b_,
            d_talker_in_,
            cfg_.talker_d_model,
            cfg_.layer_norm_eps,
            true,
            stream
        ),
        "launch_talker_cond_fusion"
    );

    cuda_check(cudaStreamSynchronize(stream), "MockTalker stream sync");

    const bool speaking_now = (text_token == to_id(ControlToken::kAgentBos)) ||
                              is_speech_text_token(text_token);

    constexpr double kTwoPi = 6.28318530717958647692;
    constexpr double kToneHz = 440.0;
    constexpr float kAmplitude = 0.25f;

    if (speaking_now) {
        for (int q = 0; q < kMimiNumCodebooks; ++q) {
            const int32_t code = static_cast<int32_t>(
                (std::abs(text_token) * 17 + q * 131 + synth_sample_cursor_) % kMimiCodebookSize
            );
            out.mimi_codes[static_cast<size_t>(q)] = code;
            prev_codes_[static_cast<size_t>(q)] = code;
        }
        if (host_pcm_1920_out != nullptr) {
            for (int i = 0; i < kOutputFrameSamples; ++i) {
                const double phase = kTwoPi * kToneHz *
                                     static_cast<double>(synth_sample_cursor_ + i) /
                                     static_cast<double>(kOutputSampleRate);
                host_pcm_1920_out[i] = kAmplitude * static_cast<float>(std::sin(phase));
            }
        }
        synth_sample_cursor_ += kOutputFrameSamples;
        out.is_silent = false;
        out.trigger_fade_out = false;
        was_speaking_ = true;
    } else if (was_speaking_) {
        // Smooth 20ms (480-sample) cosine fade-out on <agent_eos> or barge-in cutoff
        out.mimi_codes.fill(0);
        if (host_pcm_1920_out != nullptr) {
            for (int i = 0; i < kFadeOutSamples; ++i) {
                const double phase = kTwoPi * kToneHz *
                                     static_cast<double>(synth_sample_cursor_ + i) /
                                     static_cast<double>(kOutputSampleRate);
                host_pcm_1920_out[i] = kAmplitude * static_cast<float>(std::sin(phase));
            }
            apply_cosine_fade_out(host_pcm_1920_out, kFadeOutSamples);
            std::fill(
                host_pcm_1920_out + kFadeOutSamples,
                host_pcm_1920_out + kOutputFrameSamples,
                0.0f
            );
        }
        out.is_silent = false;
        out.trigger_fade_out = true;
        was_speaking_ = false;
        prev_codes_.fill(0);
    } else {
        out.mimi_codes.fill(0);
        if (host_pcm_1920_out != nullptr) {
            std::fill_n(host_pcm_1920_out, kOutputFrameSamples, 0.0f);
        }
        out.is_silent = true;
        out.trigger_fade_out = false;
    }
}

} // namespace duplex
