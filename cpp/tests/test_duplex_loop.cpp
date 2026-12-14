#include "duplex/audio_frontend.hpp"
#include "duplex/duplex_pipeline.hpp"
#include "duplex/lightning_bridge.hpp"
#include "duplex/perception_encoder.hpp"
#include "duplex/ring_buffer.hpp"
#include "duplex/talker_engine.hpp"
#include "duplex/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <thread>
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

std::vector<float> make_silence_frame() {
    return std::vector<float>(duplex::kInputFrameSamples, 0.0f);
}

std::vector<float> make_speech_frame(float amp = 0.25f) {
    std::vector<float> buf(duplex::kInputFrameSamples);
    constexpr double kTwoPi = 6.28318530717958647692;
    for (int i = 0; i < duplex::kInputFrameSamples; ++i) {
        buf[static_cast<size_t>(i)] = amp * static_cast<float>(
            std::sin(kTwoPi * 300.0 * static_cast<double>(i) / duplex::kInputSampleRate)
        );
    }
    return buf;
}

float max_abs(const float* data, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(data[i]));
    }
    return m;
}

void test_ring_buffer() {
    duplex::SpscRingBuffer<int> rb(8);
    TEST_CHECK(rb.capacity() == 8);
    TEST_CHECK(rb.available_read() == 0);
    TEST_CHECK(rb.available_write() == 8);

    const int in1[6] = {1, 2, 3, 4, 5, 6};
    TEST_CHECK(rb.push(in1, 6) == 6);
    TEST_CHECK(rb.available_read() == 6);
    TEST_CHECK(rb.available_write() == 2);

    int out1[4] = {};
    TEST_CHECK(rb.pop(out1, 4) == 4);
    TEST_CHECK(out1[0] == 1 && out1[3] == 4);
    TEST_CHECK(rb.available_read() == 2);

    // Wrap-around push
    const int in2[6] = {7, 8, 9, 10, 11, 12};
    TEST_CHECK(rb.push(in2, 6) == 6);
    TEST_CHECK(rb.available_read() == 8);
    TEST_CHECK(rb.available_write() == 0);

    int out2[8] = {};
    TEST_CHECK(rb.pop(out2, 8) == 8);
    const int expected[8] = {5, 6, 7, 8, 9, 10, 11, 12};
    for (int i = 0; i < 8; ++i) {
        TEST_CHECK(out2[i] == expected[i]);
    }

    rb.push(in1, 3);
    rb.clear();
    TEST_CHECK(rb.available_read() == 0);
    std::printf("[Pass] SpscRingBuffer wrap-around & clear\n");
}

void test_cosine_fade_out() {
    std::vector<float> pcm(duplex::kFadeOutSamples, 1.0f);
    duplex::apply_cosine_fade_out(pcm.data(), pcm.size());

    TEST_CHECK(std::fabs(pcm.front() - 1.0f) < 1e-6f);
    TEST_CHECK(std::fabs(pcm.back()) < 1e-6f);
    for (size_t i = 1; i < pcm.size(); ++i) {
        TEST_CHECK(!std::isnan(pcm[i]) && !std::isinf(pcm[i]));
        TEST_CHECK(pcm[i] <= pcm[i - 1] + 1e-6f);
    }
    std::printf("[Pass] apply_cosine_fade_out (%d samples)\n", duplex::kFadeOutSamples);
}

void test_sync_closed_loop_phases() {
    duplex::DuplexConfig cfg;
    cfg.thinker_d_model = 2560;
    cfg.talker_d_model = 1024;

    auto pipeline = std::make_unique<duplex::DuplexPipeline>(
        cfg,
        std::make_unique<duplex::PassThroughAec>(),
        std::make_unique<duplex::MockFastConformerEncoder>(cfg.thinker_d_model),
        std::make_unique<duplex::MockLightningThinkerEngine>(cfg, true),
        std::make_unique<duplex::MockRwkvMimiTalker>(cfg)
    );

    bool weather_called = false;
    pipeline->tool_runtime().register_tool("weather", [&](const std::string& payload) {
        weather_called = true;
        TEST_CHECK(payload.find("Beijing") != std::string::npos);
        return R"({"temp":"18C","cond":"clear"})";
    });
    pipeline->tool_runtime().start();

    const auto sil = make_silence_frame();
    const auto speech = make_speech_frame();
    std::vector<float> out_pcm(duplex::kOutputFrameSamples, 0.0f);
    std::vector<double> frame_totals_us;

    // Phase 1: Initial silence -> <duplex_sil> & zero output PCM
    for (int i = 0; i < 6; ++i) {
        duplex::FrameTrace tr;
        pipeline->step_frame(sil.data(), out_pcm.data(), &tr);
        TEST_CHECK(tr.text_token == duplex::to_id(duplex::ControlToken::kDuplexSil));
        TEST_CHECK(tr.talker_out.is_silent);
        TEST_CHECK(max_abs(out_pcm.data(), out_pcm.size()) == 0.0f);
        frame_totals_us.push_back(tr.metrics.total_us);
    }

    // Phase 2: User speaks (5 frames), then pauses (2 silence frames) -> Agent starts speaking
    for (int i = 0; i < 5; ++i) {
        duplex::FrameTrace tr;
        pipeline->step_frame(speech.data(), out_pcm.data(), &tr);
        TEST_CHECK(tr.text_token == duplex::to_id(duplex::ControlToken::kDuplexSil));
        frame_totals_us.push_back(tr.metrics.total_us);
    }

    duplex::FrameTrace tr_sil1, tr_bos;
    pipeline->step_frame(sil.data(), out_pcm.data(), &tr_sil1);
    TEST_CHECK(tr_sil1.text_token == duplex::to_id(duplex::ControlToken::kDuplexSil));

    pipeline->step_frame(sil.data(), out_pcm.data(), &tr_bos);
    TEST_CHECK(tr_bos.text_token == duplex::to_id(duplex::ControlToken::kAgentBos));
    TEST_CHECK(!tr_bos.talker_out.is_silent);
    for (int code : tr_bos.talker_out.mimi_codes) {
        TEST_CHECK(code >= 0 && code < duplex::kMimiCodebookSize);
    }
    TEST_CHECK(max_abs(out_pcm.data(), out_pcm.size()) > 0.01f);

    // Phase 3: Agent speaks while parallel tool channel emits <tool_bos>...<tool_eos>
    // Run 46 frames so Thread 3 executes tool, injects result tokens, and turn 1 finishes.
    bool saw_tool_bos = false;
    bool saw_tool_eos = false;
    bool saw_on_hold_speech_during_tool = false;
    bool saw_injected_tool_result = false;

    for (int i = 0; i < 46; ++i) {
        duplex::FrameTrace tr;
        pipeline->step_frame(sil.data(), out_pcm.data(), &tr);
        frame_totals_us.push_back(tr.metrics.total_us);

        if (tr.tool_token == duplex::to_id(duplex::ControlToken::kToolBos)) {
            saw_tool_bos = true;
        }
        if (tr.tool_token == duplex::to_id(duplex::ControlToken::kToolEos)) {
            saw_tool_eos = true;
        }
        if (saw_tool_bos && !saw_tool_eos && duplex::is_speech_text_token(tr.text_token)) {
            saw_on_hold_speech_during_tool = true;
        }
        if (tr.injected_prev_tool_token != duplex::to_id(duplex::ControlToken::kToolPad)) {
            saw_injected_tool_result = true;
        }
        // Small 1ms pause after tool_eos to let Thread 3 finish deterministically on CI
        if (saw_tool_eos && !saw_injected_tool_result) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    // Notice agent_total_steps=20 in MockLightningThinkerEngine; let's trigger a second quick turn
    // specifically to verify barge-in during active speech (in case turn 1 ended at step 20).
    TEST_CHECK(saw_tool_bos && saw_tool_eos);
    TEST_CHECK(saw_on_hold_speech_during_tool);
    TEST_CHECK(weather_called);
    TEST_CHECK(pipeline->tool_runtime().completed_calls() >= 1);
    TEST_CHECK(saw_injected_tool_result);

    // Phase 4: Start a fresh turn and interrupt mid-utterance (User barge-in)
    for (int i = 0; i < 3; ++i) {
        pipeline->step_frame(speech.data(), out_pcm.data(), nullptr);
    }
    pipeline->step_frame(sil.data(), out_pcm.data(), nullptr);
    duplex::FrameTrace tr_turn2_bos;
    pipeline->step_frame(sil.data(), out_pcm.data(), &tr_turn2_bos);
    TEST_CHECK(tr_turn2_bos.text_token == duplex::to_id(duplex::ControlToken::kAgentBos));

    // Agent speaks 3 frames
    for (int i = 0; i < 3; ++i) {
        duplex::FrameTrace tr;
        pipeline->step_frame(sil.data(), out_pcm.data(), &tr);
        TEST_CHECK(duplex::is_speech_text_token(tr.text_token));
        TEST_CHECK(max_abs(out_pcm.data(), out_pcm.size()) > 0.01f);
    }

    // User barges in!
    duplex::FrameTrace tr_barge_in;
    pipeline->step_frame(speech.data(), out_pcm.data(), &tr_barge_in);
    TEST_CHECK(tr_barge_in.text_token == duplex::to_id(duplex::ControlToken::kAgentEos));
    TEST_CHECK(tr_barge_in.talker_out.trigger_fade_out);
    // Verify 20ms cosine fade-out followed by strict zero tail
    TEST_CHECK(max_abs(out_pcm.data(), duplex::kFadeOutSamples) > 0.01f);
    TEST_CHECK(std::fabs(out_pcm[duplex::kFadeOutSamples - 1]) < 1e-5f);
    TEST_CHECK(max_abs(out_pcm.data() + duplex::kFadeOutSamples,
                   duplex::kOutputFrameSamples - duplex::kFadeOutSamples) == 0.0f);

    pipeline->tool_runtime().stop();

    const double sum_us = std::accumulate(frame_totals_us.begin(), frame_totals_us.end(), 0.0);
    const double avg_us = sum_us / static_cast<double>(frame_totals_us.size());
    const double max_us = *std::max_element(frame_totals_us.begin(), frame_totals_us.end());
    std::printf("[Pass] Sync 4-phase closed-loop test: frames=%zu avg=%.1f us max=%.1f us (budget=80000 us)\n",
                frame_totals_us.size(), avg_us, max_us);
    TEST_CHECK(max_us < 80000.0);
}

void test_async_threaded_pipeline() {
    duplex::DuplexConfig cfg;
    duplex::DuplexPipeline pipeline(
        cfg,
        std::make_unique<duplex::PassThroughAec>(),
        std::make_unique<duplex::MockFastConformerEncoder>(cfg.thinker_d_model),
        std::make_unique<duplex::MockLightningThinkerEngine>(cfg, false),
        std::make_unique<duplex::MockRwkvMimiTalker>(cfg)
    );

    const auto sil = make_silence_frame();
    const auto speech = make_speech_frame();

    pipeline.start();

    // Push 3 speech frames + 4 silence frames in 10ms (160-sample) chunks
    std::vector<std::vector<float>> input_frames = {
        speech, speech, speech, sil, sil, sil, sil, sil, sil, sil
    };
    size_t total_out_samples = 0;
    std::vector<float> pop_buf(duplex::kOutputFrameSamples);

    for (const auto& frame : input_frames) {
        for (int off = 0; off < duplex::kInputFrameSamples; off += 160) {
            pipeline.push_mic_samples(frame.data() + off, 160);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        total_out_samples += pipeline.pop_speaker_samples(pop_buf.data(), pop_buf.size());
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    const size_t expected_samples = input_frames.size() * duplex::kOutputFrameSamples;
    while (total_out_samples < expected_samples && std::chrono::steady_clock::now() < deadline) {
        const size_t got = pipeline.pop_speaker_samples(pop_buf.data(), pop_buf.size());
        if (got > 0) {
            total_out_samples += got;
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    const auto t_stop0 = std::chrono::steady_clock::now();
    pipeline.stop();
    const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_stop0
    ).count();

    TEST_CHECK(total_out_samples == expected_samples);
    TEST_CHECK(stop_ms < 2000);
    std::printf("[Pass] Async multi-threaded pipeline: out_samples=%zu stop_ms=%lld\n",
                total_out_samples, static_cast<long long>(stop_ms));
}

} // namespace

int main() {
    test_ring_buffer();
    test_cosine_fade_out();
    test_sync_closed_loop_phases();
    test_async_threaded_pipeline();
    std::printf("ALL FULL-DUPLEX LOOP TESTS PASSED\n");
    return 0;
}
