#include "duplex/audio_frontend.hpp"
#include "duplex/dataset.hpp"
#include "duplex/duplex_pipeline.hpp"
#include "duplex/lightning_thinker_engine.hpp"
#include "duplex/perception_encoder.hpp"
#include "duplex/rwkv7_duplex_trainer.hpp"
#include "duplex/rwkv_mimi_talker.hpp"
#include "duplex/timeline_synthesizer.hpp"
#include "duplex/types.hpp"

#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/io/pth_writer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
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

constexpr int kLayers = 2;
constexpr int kChannels = 128;
constexpr int kHeads = 2;
constexpr int kHeadSize = 64;
constexpr int kVocab = 65536;
constexpr int kFfn = 512;
constexpr int kRank = 32;
constexpr int kAudioFeatDim = 512;

struct TempFileGuard {
    std::string path;
    explicit TempFileGuard(std::string p) : path(std::move(p)) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

std::vector<uint8_t> to_bf16_bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint16_t bits = llm_infer::float_to_bf16_bits(vals[i]);
        out[i * 2] = static_cast<uint8_t>(bits & 0xFFu);
        out[i * 2 + 1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
    }
    return out;
}

llm_infer::WriteTensor make_bf16_tensor(
    const std::string& name,
    std::vector<int> shape,
    float scale,
    float bias,
    int seed
) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    std::vector<float> vals(n);
    for (size_t i = 0; i < n; ++i) {
        vals[i] = bias + scale * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 19) * 0.041f);
    }
    llm_infer::WriteTensor t;
    t.name = name;
    t.shape = std::move(shape);
    t.bf16 = true;
    t.data = to_bf16_bytes(vals);
    return t;
}

void write_synthetic_rwkv7_pth(const std::string& path, bool include_tool_head, int seed_offset) {
    std::vector<llm_infer::WriteTensor> tensors;
    int seed = 1 + seed_offset;

    tensors.push_back(make_bf16_tensor("emb.weight", {kVocab, kChannels}, 0.15f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor("ln_out.weight", {kChannels}, 0.10f, 1.0f, seed++));
    tensors.push_back(make_bf16_tensor("ln_out.bias", {kChannels}, 0.05f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor("head.weight", {kVocab, kChannels}, 0.08f, 0.0f, seed++));
    if (include_tool_head) {
        tensors.push_back(make_bf16_tensor("tool_head.weight", {kVocab, kChannels}, 0.08f, 0.0f, seed++));
    }

    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blocks." + std::to_string(l) + ".";
        if (l == 0) {
            tensors.push_back(make_bf16_tensor(p + "ln0.weight", {kChannels}, 0.12f, 1.1f, seed++));
            tensors.push_back(make_bf16_tensor(p + "ln0.bias", {kChannels}, 0.04f, -0.05f, seed++));
        }
        tensors.push_back(make_bf16_tensor(p + "ln1.weight", {kChannels}, 0.08f, 1.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "ln1.bias", {kChannels}, 0.03f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "ln2.weight", {kChannels}, 0.08f, 1.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "ln2.bias", {kChannels}, 0.03f, 0.0f, seed++));

        for (const char* mix : {"att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g"}) {
            tensors.push_back(make_bf16_tensor(p + mix, {kChannels}, 0.25f, 0.5f, seed++));
        }
        for (const char* proj : {"att.receptance.weight", "att.key.weight", "att.value.weight", "att.output.weight"}) {
            tensors.push_back(make_bf16_tensor(p + proj, {kChannels, kChannels}, 0.06f, 0.0f, seed++));
        }
        tensors.push_back(make_bf16_tensor(p + "att.w0", {kChannels}, 0.20f, -0.5f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.w1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.w2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.a0", {kChannels}, 0.15f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.a1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.a2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.g1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.g2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.k_k", {kChannels}, 0.15f, 0.8f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.k_a", {kChannels}, 0.15f, 0.5f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.r_k", {kHeads, kHeadSize}, 0.10f, 0.1f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.ln_x.weight", {kChannels}, 0.05f, 1.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.ln_x.bias", {kChannels}, 0.02f, 0.0f, seed++));

        if (l > 0) {
            tensors.push_back(make_bf16_tensor(p + "att.v0", {kChannels}, 0.15f, 0.2f, seed++));
            tensors.push_back(make_bf16_tensor(p + "att.v1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
            tensors.push_back(make_bf16_tensor(p + "att.v2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
        }

        tensors.push_back(make_bf16_tensor(p + "ffn.x_k", {kChannels}, 0.25f, 0.5f, seed++));
        tensors.push_back(make_bf16_tensor(p + "ffn.key.weight", {kFfn, kChannels}, 0.05f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "ffn.value.weight", {kChannels, kFfn}, 0.05f, 0.0f, seed++));
    }

    llm_infer::write_pth(path, tensors);
}

std::vector<uint16_t> make_synthetic_audio(int frames, int feat_dim, float amp, int seed) {
    std::vector<uint16_t> out(static_cast<size_t>(frames) * feat_dim);
    for (size_t i = 0; i < out.size(); ++i) {
        const float v = amp * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 13) * 0.029f);
        out[i] = __half_raw(__float2half(v)).x;
    }
    return out;
}

int32_t cpu_argmax(const std::vector<float>& v) {
    return static_cast<int32_t>(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
}

} // namespace

int main() {
    const std::string thinker_pth = "/tmp/rwkv7_closed_loop_thinker.pth";
    const std::string talker_pth = "/tmp/rwkv7_closed_loop_talker.pth";
    const std::string shard_path = "/tmp/rwkv7_closed_loop_data.duplex";
    const std::string ckpt_pth = "/tmp/rwkv7_closed_loop_ckpt.pth";
    const std::string patched_pth = "/tmp/rwkv7_closed_loop_patched.pth";

    TempFileGuard g1(thinker_pth), g2(talker_pth), g3(shard_path), g4(ckpt_pth), g5(patched_pth);

    write_synthetic_rwkv7_pth(thinker_pth, /*include_tool_head=*/true, 0);
    write_synthetic_rwkv7_pth(talker_pth, /*include_tool_head=*/false, 500);

    // 1. Data synthesis & .duplex binary shard packing
    duplex::DuplexTimelineSynthesizer synth;
    duplex::TimedTurn u1{true, 80, 320, {}, make_synthetic_audio(3, kAudioFeatDim, 0.9f, 1),
                         false, false, 1, false, 80, {}, 240, {}};
    duplex::TimedTurn a1{false, 400, 1040, {{42, 480, 560}, {43, 560, 640}, {44, 640, 720}}, {},
                         false, false, 1, true, 80, {700, 701}, 160, {750}};
    duplex::TimedTurn barge{true, 720, 960, {}, make_synthetic_audio(3, kAudioFeatDim, 1.2f, 2),
                            false, true, 1, false, 80, {}, 240, {}};
    const auto sample_1 = synth.build_sample("closed_loop_barge_tool", {u1, a1, barge}, kAudioFeatDim, 160);

    duplex::TimedTurn u2{true, 80, 240, {}, make_synthetic_audio(2, kAudioFeatDim, 0.7f, 3),
                         false, false, 1, false, 80, {}, 240, {}};
    duplex::TimedTurn a2{false, 320, 640, {{88, 400, 480}, {89, 480, 560}}, {},
                         false, false, 1, false, 80, {}, 240, {}};
    const auto sample_2 = synth.build_sample("closed_loop_turn", {u2, a2}, kAudioFeatDim, 160);

    {
        duplex::DuplexShardWriter writer(shard_path, kAudioFeatDim);
        writer.write_sample(sample_1);
        writer.write_sample(sample_2);
        writer.close();
    }

    duplex::DuplexShardReader reader(shard_path);
    TEST_CHECK(reader.num_samples() == 2);
    const auto loaded_s1 = reader.read_sample(0);

    // 2. Pure C++/CUDA End-to-End Joint Training -> Checkpoint & Patched Inference Export
    duplex::DuplexRwkv7TrainConfig train_cfg;
    train_cfg.base_model_path = thinker_pth;
    train_cfg.audio_feat_dim = kAudioFeatDim;
    train_cfg.adapter_hidden_dim = 256;
    train_cfg.miss_rank = 16;
    train_cfg.miss_alpha = 16.0f;
    train_cfg.lr = 3.0e-3f;
    train_cfg.miss_lr = 1.0e-3f;
    train_cfg.max_grad_norm = 10.0f;

    float loss_first = 0.0f;
    float loss_last = 0.0f;
    std::array<float, 3> trained_fusion{};
    {
        duplex::DuplexRwkv7Trainer trainer(train_cfg);
        constexpr int kSteps = 20;
        for (int step = 0; step < kSteps; ++step) {
            const auto m = trainer.train_step_sample(loaded_s1);
            TEST_CHECK(!m.has_nonfinite && m.step_applied);
            if (step == 0) {
                loss_first = m.loss;
                TEST_CHECK(m.w1_grad_norm > 0.0 && m.w2_grad_norm > 0.0 && m.miss_grad_norm > 0.0);
                TEST_CHECK(m.fusion_grad_norm > 0.0 && m.emb_control_grad_norm > 0.0 && m.head_control_grad_norm > 0.0);
            }
            loss_last = m.loss;
        }
        TEST_CHECK(loss_last < loss_first * 0.5f);
        trained_fusion = trainer.get_fusion_scalars();
        trainer.export_duplex_checkpoint_pth(ckpt_pth);
        trainer.export_patched_base_pth(patched_pth);
        std::printf("[Stage 1: Train] step1_loss=%.4f step20_loss=%.4f\n", loss_first, loss_last);
    }

    // 3. Verify Patched Thinker with Parallel `tool_head`
    duplex::DuplexConfig d_cfg;
    d_cfg.thinker_d_model = kChannels;
    d_cfg.talker_d_model = kChannels;
    d_cfg.vocab_size = kVocab;
    d_cfg.alpha_audio = trained_fusion[0];
    d_cfg.beta_text = trained_fusion[1];
    d_cfg.gamma_tool = trained_fusion[2];
    d_cfg.keep_ln0_unfolded = true;

    duplex::LightningThinkerOptions th_opts;
    th_opts.model_path = patched_pth;
    th_opts.load_tool_head_from_model = true;
    th_opts.cmix_sparse = "off";
    th_opts.duplex_cfg = d_cfg;

    auto thinker_check = std::make_unique<duplex::LightningThinkerEngine>(th_opts);
    TEST_CHECK(thinker_check->has_tool_head());
    {
        cudaStream_t st = nullptr;
        TEST_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
        __half* d_aud = nullptr;
        TEST_CHECK(cudaMalloc(&d_aud, kChannels * sizeof(__half)) == cudaSuccess);
        TEST_CHECK(cudaMemset(d_aud, 0, kChannels * sizeof(__half)) == cudaSuccess);

        auto sess = thinker_check->create_session("zero");
        duplex::ThinkerStepOutput out;
        thinker_check->forward_duplex_step(
            sess, d_aud,
            duplex::to_id(duplex::ControlToken::kAgentBos),
            duplex::to_id(duplex::ControlToken::kToolPad),
            out, st
        );

        std::vector<float> text_logits, tool_logits;
        thinker_check->copy_last_text_logits_host(sess, text_logits);
        thinker_check->copy_last_tool_logits_host(sess, tool_logits);
        TEST_CHECK(text_logits.size() == kVocab && tool_logits.size() == kVocab);
        TEST_CHECK(out.text_token == cpu_argmax(text_logits));
        TEST_CHECK(out.tool_token == cpu_argmax(tool_logits));
        bool tool_nonzero = false;
        for (float v : tool_logits) {
            TEST_CHECK(std::isfinite(v));
            if (std::fabs(v) > 1e-6f) tool_nonzero = true;
        }
        TEST_CHECK(tool_nonzero);
        std::printf("[Stage 2: Thinker + Parallel tool_head] text_tok=%d tool_tok=%d\n",
                    out.text_token, out.tool_token);

        thinker_check->destroy_session(sess);
        cudaFree(d_aud);
        cudaStreamDestroy(st);
    }

    // 4. Verify Real LightningRwkvMimiTalker (speaking, 8 RVQ, 20ms cosine fade-out, barge-in reset)
    duplex::LightningTalkerOptions tk_opts;
    tk_opts.talker_model_path = talker_pth;
    tk_opts.thinker_d_model = kChannels;
    tk_opts.depth_dim = 128;
    tk_opts.depth_ffn_dim = 256;
    tk_opts.depth_layers = 4;
    tk_opts.cmix_sparse = "off";
    tk_opts.allow_random_depth_init = true;
    tk_opts.duplex_cfg = d_cfg;

    auto talker_direct = std::make_unique<duplex::LightningRwkvMimiTalker>(tk_opts);
    TEST_CHECK(talker_direct->talker_d_model() == kChannels);
    TEST_CHECK(talker_direct->talker_num_layers() == kLayers);
    TEST_CHECK(talker_direct->depth_layers() == 4);

    {
        cudaStream_t st = nullptr;
        TEST_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
        __half* d_hid = nullptr;
        TEST_CHECK(cudaMalloc(&d_hid, kChannels * sizeof(__half)) == cudaSuccess);
        std::vector<__half> h_hid(kChannels);
        for (int i = 0; i < kChannels; ++i) {
            h_hid[static_cast<size_t>(i)] = __float2half(0.3f * std::sin(static_cast<float>(i) * 0.21f));
        }
        TEST_CHECK(cudaMemcpy(d_hid, h_hid.data(), kChannels * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);

        std::vector<float> pcm(duplex::kOutputFrameSamples, 0.0f);
        duplex::TalkerFrameOutput tout_bos;
        talker_direct->step(d_hid, duplex::to_id(duplex::ControlToken::kAgentBos), tout_bos, pcm.data(), st);
        TEST_CHECK(!tout_bos.is_silent && !tout_bos.trigger_fade_out);
        bool any_pcm = false;
        for (float s : pcm) {
            TEST_CHECK(std::isfinite(s));
            if (std::fabs(s) > 1e-6f) any_pcm = true;
        }
        TEST_CHECK(any_pcm);
        for (int q = 0; q < duplex::kMimiNumCodebooks; ++q) {
            TEST_CHECK(tout_bos.mimi_codes[static_cast<size_t>(q)] >= 0 &&
                       tout_bos.mimi_codes[static_cast<size_t>(q)] < duplex::kMimiCodebookSize);
        }

        // Barge-in / <|agent_eos|> -> must trigger 20ms fade-out + zero tail + hard reset
        duplex::TalkerFrameOutput tout_eos;
        talker_direct->step(d_hid, duplex::to_id(duplex::ControlToken::kAgentEos), tout_eos, pcm.data(), st);
        TEST_CHECK(!tout_eos.is_silent && tout_eos.trigger_fade_out);
        for (int i = duplex::kFadeOutSamples; i < duplex::kOutputFrameSamples; ++i) {
            TEST_CHECK(pcm[static_cast<size_t>(i)] == 0.0f);
        }

        // Next utterance from fresh post-reset state must reproduce identical BOS RVQ codes
        duplex::TalkerFrameOutput tout_bos_after_reset;
        talker_direct->step(d_hid, duplex::to_id(duplex::ControlToken::kAgentBos),
                            tout_bos_after_reset, pcm.data(), st);
        TEST_CHECK(tout_bos_after_reset.mimi_codes == tout_bos.mimi_codes);
        std::printf("[Stage 3: LightningRwkvMimiTalker] 8 RVQ + fade-out + post-reset deterministic\n");

        cudaFree(d_hid);
        cudaStreamDestroy(st);
    }

    // 5. Full Real Closed-Loop DuplexPipeline (Perception + Real Thinker + Real Talker + AEC + ToolRuntime)
    talker_direct->reset_state();
    duplex::DuplexPipeline pipeline(
        d_cfg,
        std::make_unique<duplex::PassThroughAec>(),
        std::make_unique<duplex::MockFastConformerEncoder>(kChannels),
        std::move(thinker_check),
        std::move(talker_direct),
        "zero"
    );

    std::vector<float> mic_silence(duplex::kInputFrameSamples, 0.0f);
    std::vector<float> mic_speech(duplex::kInputFrameSamples);
    for (size_t i = 0; i < mic_speech.size(); ++i) {
        mic_speech[i] = 0.25f * std::sin(2.0f * 3.14159265f * 260.0f *
                                         static_cast<float>(i) / static_cast<float>(duplex::kInputSampleRate));
    }
    std::vector<float> spk_out(duplex::kOutputFrameSamples, 0.0f);

    constexpr int kFrameBudgetUs = duplex::kFrameMs * 1000;
    double max_total_us = 0.0;
    for (int f = 0; f < 16; ++f) {
        const float* mic_in = (f >= 2 && f < 6) || (f >= 12) ? mic_speech.data() : mic_silence.data();
        duplex::FrameTrace trace;
        pipeline.step_frame(mic_in, spk_out.data(), &trace);
        max_total_us = std::max(max_total_us, trace.metrics.total_us);
        TEST_CHECK(trace.metrics.total_us < static_cast<double>(kFrameBudgetUs));
        for (float s : spk_out) {
            TEST_CHECK(std::isfinite(s));
        }
    }
    std::printf("[Stage 4: Full DuplexPipeline] 16 frames @ 12.5Hz max_latency=%.1f us (budget=%d us)\n",
                max_total_us, kFrameBudgetUs);
    std::printf("[ALL PASS] Full C++/CUDA Duplex Closed Loop verified\n");
    return 0;
}
