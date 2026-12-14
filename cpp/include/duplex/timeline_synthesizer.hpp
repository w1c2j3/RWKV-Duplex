#pragma once

#include "duplex/dataset.hpp"
#include "duplex/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duplex {

struct TimedToken {
    int32_t token_id = 0;
    int start_ms = 0;
    int end_ms = 0;
};

struct DuplexLossWeightsConfig {
    float silence_weight = 1.0f;
    float transition_weight = 8.0f;
    float speech_token_weight = 2.0f;
    float tool_token_weight = 4.0f;
    float tool_pad_weight = 0.5f;
};

struct TimedTurn {
    bool is_user = true;
    int start_ms = 0;
    int end_ms = 0;

    // Agent speech tokens (word/subword timestamps)
    std::vector<TimedToken> tokens;

    // Optional pre-extracted 12.5 Hz FP16 user features [(frames) * audio_feat_dim]
    std::vector<uint16_t> audio_feat_fp16;

    // Duplex overlap behavior (for user turns overlapping an active agent turn)
    bool is_backchannel = false;          // User says "uh-huh / 嗯": agent MUST continue
    bool is_barge_in = false;             // User interrupts: agent emits <|agent_eos|>
    int barge_in_reaction_frames = 1;     // 1 frame = 80ms reaction delay

    // Optional parallel tool call during an agent turn (On-Hold speech + async injection)
    bool has_tool_call = false;
    int tool_trigger_offset_ms = 80;
    std::vector<int32_t> tool_call_tokens;
    int tool_exec_latency_ms = 240;
    std::vector<int32_t> tool_result_tokens;
};

/**
 * Pure C++ 12.5 Hz (80ms) frame-grid timeline synthesizer.
 * Converts multi-turn bilingual dialogue transcripts & timestamps into frame-locked
 * `DuplexSample` trajectories covering turn-taking, hesitation pauses, backchannels,
 * barge-in cutoffs, and parallel tool calls.
 */
class DuplexTimelineSynthesizer {
public:
    explicit DuplexTimelineSynthesizer(DuplexLossWeightsConfig loss_cfg = {});

    DuplexSample build_sample(
        const std::string& sample_id,
        const std::vector<TimedTurn>& turns,
        uint32_t audio_feat_dim = 512,
        int trailing_silence_ms = 240
    ) const;

    std::string format_timeline_ascii(
        const DuplexSample& sample,
        int max_frames = 60
    ) const;

private:
    DuplexLossWeightsConfig loss_cfg_;
};

} // namespace duplex
