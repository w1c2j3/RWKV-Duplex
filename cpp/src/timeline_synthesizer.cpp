#include "duplex/timeline_synthesizer.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace duplex {

namespace {

uint16_t float_to_fp16_bits(float v) noexcept {
    const __half_raw raw = __half_raw(__float2half(v));
    return raw.x;
}

float fp16_bits_to_float(uint16_t bits) noexcept {
    __half_raw raw{};
    raw.x = bits;
    return __half2float(__half(raw));
}

std::string token_label(int32_t tok) {
    switch (tok) {
        case to_id(ControlToken::kDuplexSil): return "SIL";
        case to_id(ControlToken::kAgentBos):  return "ABOS";
        case to_id(ControlToken::kAgentEos):  return "AEOS";
        case to_id(ControlToken::kToolPad):   return "TPAD";
        case to_id(ControlToken::kToolBos):   return "TBOS";
        case to_id(ControlToken::kToolEos):   return "TEOS";
        default:                              return "T" + std::to_string(tok);
    }
}

} // namespace

DuplexTimelineSynthesizer::DuplexTimelineSynthesizer(DuplexLossWeightsConfig loss_cfg)
    : loss_cfg_(loss_cfg) {}

DuplexSample DuplexTimelineSynthesizer::build_sample(
    const std::string& sample_id,
    const std::vector<TimedTurn>& turns,
    uint32_t audio_feat_dim,
    int trailing_silence_ms
) const {
    if (audio_feat_dim == 0) {
        throw std::invalid_argument("DuplexTimelineSynthesizer: audio_feat_dim must be positive");
    }

    int max_end_ms = kFrameMs;
    for (const auto& t : turns) {
        if (t.end_ms < t.start_ms) {
            throw std::invalid_argument("DuplexTimelineSynthesizer: turn end_ms < start_ms");
        }
        max_end_ms = std::max(max_end_ms, t.end_ms);
        if (t.has_tool_call) {
            const int tool_end_ms =
                t.start_ms + t.tool_trigger_offset_ms +
                static_cast<int>(t.tool_call_tokens.size() + 2) * kFrameMs +
                t.tool_exec_latency_ms +
                static_cast<int>(t.tool_result_tokens.size() + 2) * kFrameMs;
            max_end_ms = std::max(max_end_ms, tool_end_ms);
        }
    }
    const int total_ms = max_end_ms + std::max(0, trailing_silence_ms);
    const int num_frames = std::max(2, (total_ms + kFrameMs - 1) / kFrameMs);

    DuplexSample sample;
    sample.sample_id = sample_id;
    sample.num_frames = static_cast<uint32_t>(num_frames);
    sample.audio_feat_dim = audio_feat_dim;
    sample.mimi_num_codebooks = kMimiNumCodebooks;
    sample.flags = kFlagHasAudioFeat | kFlagHasToolChannel;

    sample.audio_feat_fp16.assign(
        static_cast<size_t>(num_frames) * audio_feat_dim,
        float_to_fp16_bits(0.0f)
    );
    sample.prev_text_tokens.assign(static_cast<size_t>(num_frames), to_id(ControlToken::kDuplexSil));
    sample.target_text_tokens.assign(static_cast<size_t>(num_frames), to_id(ControlToken::kDuplexSil));
    sample.prev_tool_tokens.assign(static_cast<size_t>(num_frames), to_id(ControlToken::kToolPad));
    sample.target_tool_tokens.assign(static_cast<size_t>(num_frames), to_id(ControlToken::kToolPad));
    sample.text_loss_weights.assign(static_cast<size_t>(num_frames), loss_cfg_.silence_weight);
    sample.tool_loss_weights.assign(static_cast<size_t>(num_frames), loss_cfg_.tool_pad_weight);

    // 1. Place user acoustic features and gather barge-in / backchannel flags
    std::vector<int> barge_in_cutoff_frames;
    for (const auto& turn : turns) {
        if (!turn.is_user) continue;
        if (turn.is_backchannel) sample.flags |= kFlagBackchannel;
        if (turn.is_barge_in) {
            sample.flags |= kFlagBargeIn;
            const int onset = std::max(0, turn.start_ms / kFrameMs);
            barge_in_cutoff_frames.push_back(onset + std::max(0, turn.barge_in_reaction_frames));
        }

        const int f_start = std::clamp(turn.start_ms / kFrameMs, 0, num_frames - 1);
        const int f_end = std::clamp((turn.end_ms + kFrameMs - 1) / kFrameMs, f_start + 1, num_frames);
        const int span = f_end - f_start;

        if (!turn.audio_feat_fp16.empty()) {
            const size_t avail_frames = turn.audio_feat_fp16.size() / audio_feat_dim;
            const int copy_frames = std::min(span, static_cast<int>(avail_frames));
            for (int df = 0; df < copy_frames; ++df) {
                const size_t dst_off = static_cast<size_t>(f_start + df) * audio_feat_dim;
                const size_t src_off = static_cast<size_t>(df) * audio_feat_dim;
                for (uint32_t d = 0; d < audio_feat_dim; ++d) {
                    const float sum =
                        fp16_bits_to_float(sample.audio_feat_fp16[dst_off + d]) +
                        fp16_bits_to_float(turn.audio_feat_fp16[src_off + d]);
                    sample.audio_feat_fp16[dst_off + d] = float_to_fp16_bits(sum);
                }
            }
        } else {
            // Deterministic synthetic user acoustic feature pattern (energy encoded on dim 0)
            const float energy = turn.is_backchannel ? 0.18f : 0.45f;
            for (int f = f_start; f < f_end; ++f) {
                const size_t off = static_cast<size_t>(f) * audio_feat_dim;
                sample.audio_feat_fp16[off] = float_to_fp16_bits(
                    fp16_bits_to_float(sample.audio_feat_fp16[off]) + energy
                );
                for (uint32_t d = 1; d < audio_feat_dim; ++d) {
                    const float v = energy * 0.25f * std::sin(static_cast<float>(f * 13 + d) * 0.05f);
                    sample.audio_feat_fp16[off + d] = float_to_fp16_bits(
                        fp16_bits_to_float(sample.audio_feat_fp16[off + d]) + v
                    );
                }
            }
        }
    }

    // 2. Place agent turns (text + tool channels), honoring barge-in cutoffs
    for (const auto& turn : turns) {
        if (turn.is_user) continue;

        const int bos_frame = std::clamp(turn.start_ms / kFrameMs, 0, num_frames - 2);
        int eos_frame = std::clamp((turn.end_ms + kFrameMs - 1) / kFrameMs, bos_frame + 1, num_frames - 1);

        for (int cutoff : barge_in_cutoff_frames) {
            if (cutoff > bos_frame && cutoff < eos_frame) {
                eos_frame = cutoff;
            }
        }

        sample.target_text_tokens[static_cast<size_t>(bos_frame)] = to_id(ControlToken::kAgentBos);
        int cursor = bos_frame + 1;
        for (const auto& tok : turn.tokens) {
            int f = std::max(cursor, tok.start_ms / kFrameMs);
            while (f < eos_frame &&
                   sample.target_text_tokens[static_cast<size_t>(f)] != to_id(ControlToken::kDuplexSil)) {
                ++f;
            }
            if (f >= eos_frame) {
                break; // Truncated cleanly by end-of-turn or user barge-in
            }
            sample.target_text_tokens[static_cast<size_t>(f)] = tok.token_id;
            cursor = f + 1;
        }
        sample.target_text_tokens[static_cast<size_t>(eos_frame)] = to_id(ControlToken::kAgentEos);

        if (turn.has_tool_call) {
            sample.flags |= kFlagToolCall;
            int tf = std::clamp(
                bos_frame + std::max(0, turn.tool_trigger_offset_ms / kFrameMs),
                0,
                num_frames - 1
            );
            sample.target_tool_tokens[static_cast<size_t>(tf++)] = to_id(ControlToken::kToolBos);
            for (int32_t call_tok : turn.tool_call_tokens) {
                if (tf >= num_frames) break;
                sample.target_tool_tokens[static_cast<size_t>(tf++)] = call_tok;
            }
            int tool_eos_frame = std::min(tf, num_frames - 1);
            sample.target_tool_tokens[static_cast<size_t>(tool_eos_frame)] = to_id(ControlToken::kToolEos);

            // Inject tool execution result tokens asynchronously into prev_tool_tokens
            int inject_f = tool_eos_frame + std::max(1, turn.tool_exec_latency_ms / kFrameMs);
            for (int32_t res_tok : turn.tool_result_tokens) {
                if (inject_f >= num_frames) break;
                sample.prev_tool_tokens[static_cast<size_t>(inject_f++)] = res_tok;
            }
            if (inject_f < num_frames) {
                sample.prev_tool_tokens[static_cast<size_t>(inject_f)] = to_id(ControlToken::kToolEos);
            }
        }
    }

    // 3. Build autoregressive prev_text_tokens and loss weights
    for (int f = 0; f < num_frames; ++f) {
        const size_t idx = static_cast<size_t>(f);
        sample.prev_text_tokens[idx] = (f == 0)
            ? to_id(ControlToken::kDuplexSil)
            : sample.target_text_tokens[idx - 1];

        const int32_t y = sample.target_text_tokens[idx];
        if (y == to_id(ControlToken::kAgentBos) || y == to_id(ControlToken::kAgentEos)) {
            sample.text_loss_weights[idx] = loss_cfg_.transition_weight;
        } else if (is_speech_text_token(y)) {
            sample.text_loss_weights[idx] = loss_cfg_.speech_token_weight;
        } else {
            sample.text_loss_weights[idx] = loss_cfg_.silence_weight;
        }

        const int32_t ft = sample.target_tool_tokens[idx];
        if (ft == to_id(ControlToken::kToolBos) ||
            ft == to_id(ControlToken::kToolEos) ||
            is_speech_text_token(ft)) {
            sample.tool_loss_weights[idx] = loss_cfg_.tool_token_weight;
        } else {
            sample.tool_loss_weights[idx] = loss_cfg_.tool_pad_weight;
        }
    }

    return sample;
}

std::string DuplexTimelineSynthesizer::format_timeline_ascii(
    const DuplexSample& sample,
    int max_frames
) const {
    std::ostringstream oss;
    oss << "Sample[" << sample.sample_id << "] frames=" << sample.num_frames
        << " flags=0x" << std::hex << sample.flags << std::dec << "\n";
    const int limit = std::min(static_cast<int>(sample.num_frames), max_frames);
    for (int f = 0; f < limit; ++f) {
        const size_t idx = static_cast<size_t>(f);
        const float u_energy = sample.audio_feat_fp16.empty()
            ? 0.0f
            : fp16_bits_to_float(sample.audio_feat_fp16[idx * sample.audio_feat_dim]);
        oss << std::setw(3) << f << " (" << std::setw(4) << (f * kFrameMs) << "ms)"
            << " | usr=" << (u_energy > 0.05f ? '#' : '.')
            << " | txt=" << std::setw(6) << token_label(sample.target_text_tokens[idx])
            << " (w=" << sample.text_loss_weights[idx] << ")"
            << " | tool_out=" << std::setw(6) << token_label(sample.target_tool_tokens[idx])
            << " | tool_in=" << std::setw(6) << token_label(sample.prev_tool_tokens[idx]) << "\n";
    }
    return oss.str();
}

} // namespace duplex
