#include "duplex/dataset.hpp"
#include "duplex/timeline_synthesizer.hpp"
#include "duplex/types.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#define TEST_CHECK(cond)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__,    \
                         #cond);                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

struct TempShardGuard {
    std::string path;
    explicit TempShardGuard(std::string p) : path(std::move(p)) {}
    ~TempShardGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void check_sample_equal(const duplex::DuplexSample& a, const duplex::DuplexSample& b) {
    TEST_CHECK(a.sample_id == b.sample_id);
    TEST_CHECK(a.num_frames == b.num_frames);
    TEST_CHECK(a.audio_feat_dim == b.audio_feat_dim);
    TEST_CHECK(a.mimi_num_codebooks == b.mimi_num_codebooks);
    TEST_CHECK(a.flags == b.flags);
    TEST_CHECK(a.audio_feat_fp16 == b.audio_feat_fp16);
    TEST_CHECK(a.prev_text_tokens == b.prev_text_tokens);
    TEST_CHECK(a.target_text_tokens == b.target_text_tokens);
    TEST_CHECK(a.prev_tool_tokens == b.prev_tool_tokens);
    TEST_CHECK(a.target_tool_tokens == b.target_tool_tokens);
    TEST_CHECK(a.text_loss_weights == b.text_loss_weights);
    TEST_CHECK(a.tool_loss_weights == b.tool_loss_weights);
    TEST_CHECK(a.mimi_codes == b.mimi_codes);
}

} // namespace

int main() {
    duplex::DuplexTimelineSynthesizer synth;

    // Pattern 1: Clean bilingual turn-taking
    duplex::TimedTurn p1_user;
    p1_user.is_user = true;
    p1_user.start_ms = 80;
    p1_user.end_ms = 400; // frames 1..4

    duplex::TimedTurn p1_agent;
    p1_agent.is_user = false;
    p1_agent.start_ms = 480; // frame 6 (<|agent_bos|>)
    p1_agent.end_ms = 960;   // frame 12 (<|agent_eos|>)
    p1_agent.tokens = {
        {101, 560, 640},
        {102, 640, 720},
        {103, 720, 800},
    };
    const auto s1 = synth.build_sample("clean_zh_en", {p1_user, p1_agent}, 64, 160);
    TEST_CHECK(s1.target_text_tokens[6] == duplex::to_id(duplex::ControlToken::kAgentBos));
    TEST_CHECK(s1.target_text_tokens[7] == 101);
    TEST_CHECK(s1.target_text_tokens[8] == 102);
    TEST_CHECK(s1.target_text_tokens[9] == 103);
    TEST_CHECK(s1.target_text_tokens[12] == duplex::to_id(duplex::ControlToken::kAgentEos));
    TEST_CHECK(s1.prev_text_tokens[7] == duplex::to_id(duplex::ControlToken::kAgentBos));
    TEST_CHECK(s1.text_loss_weights[0] == 1.0f);
    TEST_CHECK(s1.text_loss_weights[6] == 8.0f);
    TEST_CHECK(s1.text_loss_weights[7] == 2.0f);
    TEST_CHECK(s1.text_loss_weights[12] == 8.0f);

    // Pattern 2: Hesitation pause resilience (user pauses 400ms, model must stay silent)
    duplex::TimedTurn p2_u1{true, 80, 320, {}, {}, false, false, 1, false, 80, {}, 240, {}};
    duplex::TimedTurn p2_u2{true, 720, 1040, {}, {}, false, false, 1, false, 80, {}, 240, {}};
    duplex::TimedTurn p2_ag;
    p2_ag.is_user = false;
    p2_ag.start_ms = 1120; // frame 14
    p2_ag.end_ms = 1440;   // frame 18
    p2_ag.tokens = {{201, 1200, 1280}};
    const auto s2 = synth.build_sample("hesitation_pause", {p2_u1, p2_u2, p2_ag}, 64, 160);
    for (int f = 0; f < 14; ++f) {
        TEST_CHECK(s2.target_text_tokens[static_cast<size_t>(f)] == duplex::to_id(duplex::ControlToken::kDuplexSil));
    }
    TEST_CHECK(s2.target_text_tokens[14] == duplex::to_id(duplex::ControlToken::kAgentBos));

    // Pattern 3: Backchannel overlap without interruption ("嗯/uh-huh")
    duplex::TimedTurn p3_ag;
    p3_ag.is_user = false;
    p3_ag.start_ms = 320; // frame 4
    p3_ag.end_ms = 960;   // frame 12
    p3_ag.tokens = {{301, 400, 480}, {302, 560, 640}, {303, 720, 800}};
    duplex::TimedTurn p3_bc;
    p3_bc.is_user = true;
    p3_bc.start_ms = 560; // frame 7
    p3_bc.end_ms = 720;   // frame 9
    p3_bc.is_backchannel = true;
    const auto s3 = synth.build_sample("backchannel_overlap", {p3_ag, p3_bc}, 64, 160);
    TEST_CHECK((s3.flags & duplex::kFlagBackchannel) != 0);
    TEST_CHECK(s3.target_text_tokens[9] == 303); // Agent finishes token 303 cleanly
    TEST_CHECK(s3.target_text_tokens[12] == duplex::to_id(duplex::ControlToken::kAgentEos));

    // Pattern 4: User barge-in during agent speech -> immediate <|agent_eos|> cutoff
    duplex::TimedTurn p4_ag;
    p4_ag.is_user = false;
    p4_ag.start_ms = 320; // frame 4
    p4_ag.end_ms = 1600;  // planned end frame 20
    p4_ag.tokens = {
        {401, 400, 480}, {402, 480, 560}, {403, 720, 800}, {404, 1120, 1200}
    };
    duplex::TimedTurn p4_bi;
    p4_bi.is_user = true;
    p4_bi.start_ms = 640; // frame 8 -> reaction_frames=1 -> cutoff at frame 9 (720ms)
    p4_bi.end_ms = 1040;
    p4_bi.is_barge_in = true;
    p4_bi.barge_in_reaction_frames = 1;
    const auto s4 = synth.build_sample("user_barge_in", {p4_ag, p4_bi}, 64, 160);
    TEST_CHECK((s4.flags & duplex::kFlagBargeIn) != 0);
    TEST_CHECK(s4.target_text_tokens[4] == duplex::to_id(duplex::ControlToken::kAgentBos));
    TEST_CHECK(s4.target_text_tokens[9] == duplex::to_id(duplex::ControlToken::kAgentEos));
    // Truncated tokens (403, 404) must NOT appear
    for (size_t f = 10; f < s4.num_frames; ++f) {
        TEST_CHECK(s4.target_text_tokens[f] == duplex::to_id(duplex::ControlToken::kDuplexSil));
    }

    // Pattern 5: Parallel tool call + On-Hold speech + async result injection
    duplex::TimedTurn p5_ag;
    p5_ag.is_user = false;
    p5_ag.start_ms = 240; // frame 3
    p5_ag.end_ms = 1440;  // frame 18
    p5_ag.tokens = {{501, 320, 400}, {502, 400, 480}, {503, 480, 560}, {504, 1040, 1120}};
    p5_ag.has_tool_call = true;
    p5_ag.tool_trigger_offset_ms = 80; // frame 4
    p5_ag.tool_call_tokens = {61, 62, 63};
    p5_ag.tool_exec_latency_ms = 240; // +3 frames after tool_eos
    p5_ag.tool_result_tokens = {71, 72};
    const auto s5 = synth.build_sample("parallel_tool_on_hold", {p5_ag}, 64, 160);
    TEST_CHECK((s5.flags & duplex::kFlagToolCall) != 0);
    TEST_CHECK(s5.target_tool_tokens[4] == duplex::to_id(duplex::ControlToken::kToolBos));
    TEST_CHECK(s5.target_tool_tokens[5] == 61);
    TEST_CHECK(s5.target_tool_tokens[8] == duplex::to_id(duplex::ControlToken::kToolEos));
    // On-hold text speech continues at frames 4, 5, 6 in parallel!
    TEST_CHECK(s5.target_text_tokens[4] == 501);
    TEST_CHECK(s5.target_text_tokens[5] == 502);
    TEST_CHECK(s5.target_text_tokens[6] == 503);
    // Injected tool results arrive at frame 8 + 3 = 11
    TEST_CHECK(s5.prev_tool_tokens[11] == 71);
    TEST_CHECK(s5.prev_tool_tokens[12] == 72);
    TEST_CHECK(s5.prev_tool_tokens[13] == duplex::to_id(duplex::ControlToken::kToolEos));

    std::printf("%s\n%s\n",
                synth.format_timeline_ascii(s4, 16).c_str(),
                synth.format_timeline_ascii(s5, 18).c_str());

    // Round-trip all 5 samples through DuplexShardWriter -> DuplexShardReader
    const std::string shard_path = "/tmp/test_duplex_shard.duplex";
    TempShardGuard guard(shard_path);
    const std::vector<duplex::DuplexSample> samples = {s1, s2, s3, s4, s5};
    {
        duplex::DuplexShardWriter writer(shard_path, 64, duplex::kMimiNumCodebooks);
        for (const auto& s : samples) {
            writer.write_sample(s);
        }
        writer.close();
        TEST_CHECK(writer.num_samples() == 5);
    }
    {
        duplex::DuplexShardReader reader(shard_path);
        TEST_CHECK(reader.num_samples() == 5);
        TEST_CHECK(reader.audio_feat_dim() == 64);
        TEST_CHECK(reader.mimi_num_codebooks() == duplex::kMimiNumCodebooks);

        // Random-access read in non-sequential order
        for (size_t idx : {4, 1, 3, 0, 2}) {
            const auto loaded = reader.read_sample(idx);
            check_sample_equal(samples[idx], loaded);
        }
    }

    std::printf("ALL DUPLEX DATASET & TIMELINE TESTS PASSED\n");
    return 0;
}
