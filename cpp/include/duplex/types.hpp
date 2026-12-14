#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

namespace duplex {

inline constexpr double kFrameRateHz = 12.5;
inline constexpr int kFrameMs = 80;

inline constexpr int kInputSampleRate = 16000;
inline constexpr int kInputFrameSamples = 1280;  // 16000 * 0.08
inline constexpr int kOutputSampleRate = 24000;
inline constexpr int kOutputFrameSamples = 1920; // 24000 * 0.08
inline constexpr int kAecFrameMs = 10;
inline constexpr int kFadeOutMs = 20;
inline constexpr int kFadeOutSamples = 480;      // 24000 * 0.02

inline constexpr int kVocabSize = 65536;
inline constexpr int kMimiNumCodebooks = 8;
inline constexpr int kMimiCodebookSize = 2048;

/**
 * Control tokens mapped onto unused RWKV World 65536 padding slots (65530..65535),
 * preserving 65536 matrix alignment and W8A16 quantization tiling.
 */
enum class ControlToken : int32_t {
    kDuplexSil = 65530, // <|duplex_sil|>
    kAgentBos  = 65531, // <|agent_bos|>
    kAgentEos  = 65532, // <|agent_eos|>
    kToolPad   = 65533, // <|tool_pad|>
    kToolBos   = 65534, // <|tool_bos|>
    kToolEos   = 65535, // <|tool_eos|>
};

constexpr int32_t to_id(ControlToken tok) noexcept {
    return static_cast<int32_t>(tok);
}

constexpr bool is_control_token(int32_t token_id) noexcept {
    return token_id >= to_id(ControlToken::kDuplexSil) &&
           token_id <= to_id(ControlToken::kToolEos);
}

constexpr bool is_speech_text_token(int32_t token_id) noexcept {
    // Token 0 in RWKV World vocab is <EOD> (document boundary), never a spoken token.
    return token_id > 0 && token_id < to_id(ControlToken::kDuplexSil);
}

struct DuplexConfig {
    int thinker_d_model = 2560; // 2560 for G1l-2.9B, 4096 for G1l-7.2B
    int talker_d_model = 1024;
    int vocab_size = kVocabSize;
    int mimi_num_codebooks = kMimiNumCodebooks;
    int mimi_codebook_size = kMimiCodebookSize;
    float alpha_audio = 1.0f;
    float beta_text = 1.0f;
    float gamma_tool = 0.5f;
    float layer_norm_eps = 1e-5f;
    bool keep_ln0_unfolded = true;
};

struct ThinkerStepOutput {
    const __half* d_hidden_out = nullptr; // [thinker_d_model] post-ln_out hidden state on GPU
    int32_t text_token = to_id(ControlToken::kDuplexSil);
    int32_t tool_token = to_id(ControlToken::kToolPad);
};

struct TalkerFrameOutput {
    std::array<int32_t, kMimiNumCodebooks> mimi_codes{};
    bool is_silent = true;
    bool trigger_fade_out = false;
};

struct FrameMetrics {
    double perception_us = 0.0;
    double thinker_us = 0.0;
    double talker_us = 0.0;
    double total_us = 0.0;
};

} // namespace duplex
