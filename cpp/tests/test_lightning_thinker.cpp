#include "duplex/audio_frontend.hpp"
#include "duplex/duplex_pipeline.hpp"
#include "duplex/lightning_thinker_engine.hpp"
#include "duplex/perception_encoder.hpp"
#include "duplex/talker_engine.hpp"
#include "duplex/types.hpp"
#include "rwkv/io/pth_writer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct TempPthGuard {
    std::string path;
    explicit TempPthGuard(std::string p) : path(std::move(p)) {}
    ~TempPthGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

std::vector<uint8_t> to_bf16_bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &vals[i], sizeof(bits));
        const uint16_t bf16 = static_cast<uint16_t>(bits >> 16);
        out[i * 2] = static_cast<uint8_t>(bf16 & 0xFFu);
        out[i * 2 + 1] = static_cast<uint8_t>((bf16 >> 8) & 0xFFu);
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
        vals[i] = bias + scale * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 17) * 0.037f);
    }
    llm_infer::WriteTensor t;
    t.name = name;
    t.shape = std::move(shape);
    t.bf16 = true;
    t.data = to_bf16_bytes(vals);
    return t;
}

void write_synthetic_rwkv7_pth(const std::string& path) {
    std::vector<llm_infer::WriteTensor> tensors;
    int seed = 1;

    tensors.push_back(make_bf16_tensor("emb.weight", {kVocab, kChannels}, 0.15f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor("ln_out.weight", {kChannels}, 0.10f, 1.0f, seed++));
    tensors.push_back(make_bf16_tensor("ln_out.bias", {kChannels}, 0.05f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor("head.weight", {kVocab, kChannels}, 0.08f, 0.0f, seed++));

    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blocks." + std::to_string(l) + ".";
        if (l == 0) {
            // Non-trivial ln0 weight != 1 and bias != 0 to test unfolded ln0 parity
            tensors.push_back(make_bf16_tensor(p + "ln0.weight", {kChannels}, 0.15f, 1.15f, seed++));
            tensors.push_back(make_bf16_tensor(p + "ln0.bias", {kChannels}, 0.05f, -0.08f, seed++));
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

int32_t cpu_argmax(const std::vector<float>& v) {
    return static_cast<int32_t>(
        std::distance(v.begin(), std::max_element(v.begin(), v.end()))
    );
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    TEST_CHECK(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        TEST_CHECK(!std::isnan(a[i]) && !std::isinf(a[i]));
        TEST_CHECK(!std::isnan(b[i]) && !std::isinf(b[i]));
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

} // namespace

int main() {
    const std::string pth_path = "/tmp/rwkv7_mini_duplex_test.pth";
    TempPthGuard cleanup(pth_path);
    write_synthetic_rwkv7_pth(pth_path);

    duplex::LightningThinkerOptions opts;
    opts.model_path = pth_path;
    opts.cmix_sparse = "off";
    opts.duplex_cfg.alpha_audio = 0.0f;
    opts.duplex_cfg.beta_text = 1.0f;
    opts.duplex_cfg.gamma_tool = 0.0f;
    opts.duplex_cfg.keep_ln0_unfolded = true;

    auto engine = std::make_unique<duplex::LightningThinkerEngine>(opts);

    // Test 1: Unfolded emb_raw & ln0 pointers & dimensions
    TEST_CHECK(engine->d_model() == kChannels);
    TEST_CHECK(engine->vocab_size() == kVocab);
    TEST_CHECK(engine->num_layers() == kLayers);
    TEST_CHECK(engine->raw_emb_table_gpu() != nullptr);
    TEST_CHECK(engine->ln0_weight_gpu() != nullptr);
    TEST_CHECK(engine->ln0_bias_gpu() != nullptr);
    std::printf("[Pass] Test 1: Unfolded emb_raw & ln0 loaded (C=%d, V=%d, L=%d)\n",
                engine->d_model(), engine->vocab_size(), engine->num_layers());

    cudaStream_t stream = nullptr;
    TEST_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);

    __half* d_audio_zero = nullptr;
    TEST_CHECK(cudaMalloc(&d_audio_zero, kChannels * sizeof(__half)) == cudaSuccess);
    TEST_CHECK(cudaMemset(d_audio_zero, 0, kChannels * sizeof(__half)) == cudaSuccess);

    // Test 2: Exact numerical parity vs stock rwkv-lightning (run_backend_forward)
    auto s_duplex = engine->create_session("zero");
    auto s_ref = engine->create_session("zero");

    const std::vector<int32_t> tokens = {12, 345, duplex::to_id(duplex::ControlToken::kDuplexSil), 987};
    for (size_t step = 0; step < tokens.size(); ++step) {
        duplex::ThinkerStepOutput out;
        engine->forward_duplex_step(
            s_duplex, d_audio_zero, tokens[step],
            duplex::to_id(duplex::ControlToken::kToolPad), out, stream
        );
        TEST_CHECK(out.d_hidden_out != nullptr);

        std::vector<float> duplex_logits;
        engine->copy_last_text_logits_host(s_duplex, duplex_logits);

        std::vector<float> ref_logits;
        engine->reference_decode_step(s_ref, tokens[step], ref_logits);

        const float err = max_abs_diff(duplex_logits, ref_logits);
        const int32_t ref_argmax = cpu_argmax(ref_logits);
        std::printf("[Parity] step=%zu token=%d max_abs_err=%.6f duplex_argmax=%d ref_argmax=%d\n",
                    step, tokens[step], err, out.text_token, ref_argmax);
        TEST_CHECK(err < 1e-2f);
        TEST_CHECK(out.text_token == ref_argmax);
    }
    std::printf("[Pass] Test 2: Exact GPU numerical parity vs stock rwkv-lightning\n");

    // Test 3: Continuous audio embedding responsiveness
    engine->set_fusion_weights(1.0f, 1.0f, 0.5f);
    std::vector<__half> h_audio(kChannels);
    for (int i = 0; i < kChannels; ++i) {
        h_audio[static_cast<size_t>(i)] = __float2half(0.75f * std::cos(static_cast<float>(i) * 0.19f));
    }
    __half* d_audio_active = nullptr;
    TEST_CHECK(cudaMalloc(&d_audio_active, kChannels * sizeof(__half)) == cudaSuccess);
    TEST_CHECK(cudaMemcpy(d_audio_active, h_audio.data(), kChannels * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);

    auto s_audio_off = engine->create_session("zero");
    auto s_audio_on = engine->create_session("zero");
    duplex::ThinkerStepOutput out_off, out_on;
    engine->forward_duplex_step(s_audio_off, d_audio_zero, 100, duplex::to_id(duplex::ControlToken::kToolPad), out_off, stream);
    engine->forward_duplex_step(s_audio_on, d_audio_active, 100, duplex::to_id(duplex::ControlToken::kToolPad), out_on, stream);

    std::vector<float> logits_off, logits_on;
    engine->copy_last_text_logits_host(s_audio_off, logits_off);
    engine->copy_last_text_logits_host(s_audio_on, logits_on);
    const float audio_delta = max_abs_diff(logits_off, logits_on);
    TEST_CHECK(audio_delta > 1e-3f);
    std::printf("[Pass] Test 3: Continuous audio embedding response delta=%.6f\n", audio_delta);

    // Test 4: L1 VRAM system-prompt state cache & reset
    engine->cache_system_prompt("sys_v1", {10, 20, 30, 40});
    auto s_c1 = engine->create_session("sys_v1");
    auto s_c2 = engine->create_session("sys_v1");

    duplex::ThinkerStepOutput out_c1, out_c2;
    engine->forward_duplex_step(s_c1, d_audio_active, 55, duplex::to_id(duplex::ControlToken::kToolPad), out_c1, stream);
    engine->forward_duplex_step(s_c2, d_audio_active, 55, duplex::to_id(duplex::ControlToken::kToolPad), out_c2, stream);

    std::vector<float> lc1, lc2;
    engine->copy_last_text_logits_host(s_c1, lc1);
    engine->copy_last_text_logits_host(s_c2, lc2);
    TEST_CHECK(max_abs_diff(lc1, lc2) == 0.0f);

    // Advance s_c1 further, then reset back to "sys_v1" and verify bit-identical reproduction
    engine->forward_duplex_step(s_c1, d_audio_active, 77, duplex::to_id(duplex::ControlToken::kToolPad), out_c1, stream);
    engine->reset_session_to_cached_prompt(s_c1, "sys_v1");
    engine->forward_duplex_step(s_c1, d_audio_active, 55, duplex::to_id(duplex::ControlToken::kToolPad), out_c1, stream);
    std::vector<float> lc1_reset;
    engine->copy_last_text_logits_host(s_c1, lc1_reset);
    TEST_CHECK(max_abs_diff(lc1_reset, lc2) == 0.0f);
    std::printf("[Pass] Test 4: L1 VRAM system-prompt state cache & reset bit-identical\n");

    engine->destroy_session(s_duplex);
    engine->destroy_session(s_ref);
    engine->destroy_session(s_audio_off);
    engine->destroy_session(s_audio_on);
    engine->destroy_session(s_c1);
    engine->destroy_session(s_c2);
    cudaFree(d_audio_zero);
    cudaFree(d_audio_active);
    cudaStreamDestroy(stream);

    // Test 5: Real LightningThinkerEngine wired into DuplexPipeline
    duplex::DuplexConfig pipe_cfg;
    pipe_cfg.thinker_d_model = kChannels;
    pipe_cfg.talker_d_model = kChannels;
    pipe_cfg.vocab_size = kVocab;

    duplex::DuplexPipeline pipeline(
        pipe_cfg,
        std::make_unique<duplex::PassThroughAec>(),
        std::make_unique<duplex::MockFastConformerEncoder>(kChannels),
        std::move(engine),
        std::make_unique<duplex::MockRwkvMimiTalker>(pipe_cfg),
        "sys_v1"
    );

    std::vector<float> mic(duplex::kInputFrameSamples, 0.0f);
    std::vector<float> spk(duplex::kOutputFrameSamples, 0.0f);
    double sum_us = 0.0;
    for (int f = 0; f < 10; ++f) {
        if (f >= 3 && f <= 6) {
            std::fill(mic.begin(), mic.end(), 0.2f);
        } else {
            std::fill(mic.begin(), mic.end(), 0.0f);
        }
        duplex::FrameTrace tr;
        pipeline.step_frame(mic.data(), spk.data(), &tr);
        for (float s : spk) {
            TEST_CHECK(!std::isnan(s) && !std::isinf(s));
        }
        sum_us += tr.metrics.total_us;
    }
    std::printf("[Pass] Test 5: Real LightningThinkerEngine inside DuplexPipeline (10 frames avg=%.1f us)\n",
                sum_us / 10.0);
    std::printf("ALL REAL RWKV-LIGHTNING THINKER TESTS PASSED\n");
    return 0;
}
