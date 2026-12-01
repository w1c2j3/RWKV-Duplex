#include "duplex/rwkv_mimi_talker.hpp"
#include "duplex/talker_depth_trainer.hpp"
#include "duplex/types.hpp"

#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/io/pth_writer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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

std::vector<uint8_t> make_bf16_bytes(size_t n, float scale, float bias, int seed) {
    std::vector<uint8_t> out(n * 2);
    for (size_t i = 0; i < n; ++i) {
        const float v = bias + scale * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 31) * 0.037f);
        const uint16_t bits = llm_infer::float_to_bf16_bits(v);
        out[2 * i] = static_cast<uint8_t>(bits & 0xFFu);
        out[2 * i + 1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
    }
    return out;
}

void write_synthetic_talker_pth(const std::string& path, int layers, int C, int F, int V) {
    constexpr int kRank = 32;
    std::vector<llm_infer::WriteTensor> tensors;
    int seed = 1;
    auto add = [&](const std::string& name, std::vector<int> shape, float scale, float bias) {
        size_t n = 1;
        for (int d : shape) n *= static_cast<size_t>(d);
        llm_infer::WriteTensor wt;
        wt.name = name;
        wt.shape = std::move(shape);
        wt.bf16 = true;
        wt.data = make_bf16_bytes(n, scale, bias, seed++);
        tensors.push_back(std::move(wt));
    };

    add("emb.weight", {V, C}, 0.08f, 0.0f);
    add("ln_out.weight", {C}, 0.02f, 1.0f);
    add("ln_out.bias", {C}, 0.01f, 0.0f);
    add("head.weight", {V, C}, 0.05f, 0.0f);

    for (int l = 0; l < layers; ++l) {
        const std::string p = "blocks." + std::to_string(l) + ".";
        if (l == 0) {
            add(p + "ln0.weight", {C}, 0.02f, 1.0f);
            add(p + "ln0.bias", {C}, 0.01f, 0.0f);
        }
        add(p + "ln1.weight", {C}, 0.02f, 1.0f);
        add(p + "ln1.bias", {C}, 0.01f, 0.0f);
        add(p + "ln2.weight", {C}, 0.02f, 1.0f);
        add(p + "ln2.bias", {C}, 0.01f, 0.0f);

        add(p + "att.x_r", {1, 1, C}, 0.05f, 0.2f);
        add(p + "att.x_w", {1, 1, C}, 0.05f, 0.2f);
        add(p + "att.x_k", {1, 1, C}, 0.05f, 0.2f);
        add(p + "att.x_v", {1, 1, C}, 0.05f, 0.2f);
        add(p + "att.x_a", {1, 1, C}, 0.05f, 0.2f);
        add(p + "att.x_g", {1, 1, C}, 0.05f, 0.2f);

        add(p + "att.w0", {1, 1, C}, 0.05f, -1.0f);
        add(p + "att.w1", {C, kRank}, 0.05f, 0.0f);
        add(p + "att.w2", {kRank, C}, 0.05f, 0.0f);

        add(p + "att.a0", {1, 1, C}, 0.05f, 0.1f);
        add(p + "att.a1", {C, kRank}, 0.05f, 0.0f);
        add(p + "att.a2", {kRank, C}, 0.05f, 0.0f);

        if (l > 0) {
            add(p + "att.v0", {1, 1, C}, 0.05f, 0.1f);
            add(p + "att.v1", {C, kRank}, 0.05f, 0.0f);
            add(p + "att.v2", {kRank, C}, 0.05f, 0.0f);
        }

        add(p + "att.g1", {C, kRank}, 0.05f, 0.0f);
        add(p + "att.g2", {kRank, C}, 0.05f, 0.0f);

        add(p + "att.k_k", {1, 1, C}, 0.05f, 0.8f);
        add(p + "att.k_a", {1, 1, C}, 0.05f, 0.5f);
        add(p + "att.r_k", {C / 64, 64}, 0.05f, 0.1f);

        add(p + "att.receptance.weight", {C, C}, 0.05f, 0.0f);
        add(p + "att.key.weight", {C, C}, 0.05f, 0.0f);
        add(p + "att.value.weight", {C, C}, 0.05f, 0.0f);
        add(p + "att.output.weight", {C, C}, 0.05f, 0.0f);

        add(p + "att.ln_x.weight", {C}, 0.02f, 1.0f);
        add(p + "att.ln_x.bias", {C}, 0.01f, 0.0f);

        add(p + "ffn.x_k", {1, 1, C}, 0.05f, 0.2f);
        add(p + "ffn.key.weight", {F, C}, 0.05f, 0.0f);
        add(p + "ffn.value.weight", {C, F}, 0.05f, 0.0f);
    }

    llm_infer::write_pth(path, tensors);
}

} // namespace

int main() {
    constexpr int kLayers = 2;
    constexpr int kTalkerC = 128;
    constexpr int kTalkerF = 256;
    constexpr int kVocab = duplex::kVocabSize;
    constexpr int kThinkerD = 96;
    constexpr int kDepthDim = 128;
    constexpr int kDepthFfn = 256;
    constexpr int kDepthLayers = 4;
    constexpr int Q = duplex::kMimiNumCodebooks;
    constexpr int K = duplex::kMimiCodebookSize;
    constexpr int T = 8;

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "rwkv_talker_depth_trainer_test";
    std::filesystem::create_directories(tmp_dir);
    const std::string talker_base_pth = (tmp_dir / "talker_base.pth").string();
    const std::string talker_ckpt_pth = (tmp_dir / "talker_depth_ckpt.pth").string();

    write_synthetic_talker_pth(talker_base_pth, kLayers, kTalkerC, kTalkerF, kVocab);

    // Build a realistic 8-frame speaking sample (frames 0..5 active speech, frames 6..7 silent -1)
    duplex::TalkerTrainSample sample;
    sample.sample_id = "talker_synth_01";
    sample.num_frames = T;
    sample.thinker_d_model = kThinkerD;
    sample.thinker_hidden_fp16.resize(static_cast<size_t>(T) * kThinkerD);
    for (size_t i = 0; i < sample.thinker_hidden_fp16.size(); ++i) {
        const float v = 0.45f * std::sin(static_cast<float>(i) * 0.071f);
        sample.thinker_hidden_fp16[i] = __half_raw(__float2half(v)).x;
    }
    sample.text_tokens = {
        duplex::to_id(duplex::ControlToken::kAgentBos),
        42, 43, 44, 45, 46,
        duplex::to_id(duplex::ControlToken::kAgentEos),
        duplex::to_id(duplex::ControlToken::kDuplexSil)
    };
    sample.target_mimi_codes.assign(static_cast<size_t>(T) * Q, -1);
    for (int t = 0; t < 6; ++t) {
        for (int q = 0; q < Q; ++q) {
            sample.target_mimi_codes[static_cast<size_t>(t) * Q + q] =
                static_cast<int16_t>((t * 37 + q * 113 + 17) % K);
        }
    }

    duplex::TalkerDepthTrainConfig cfg;
    cfg.talker_base_model_path = talker_base_pth;
    cfg.thinker_d_model = kThinkerD;
    cfg.depth_dim = kDepthDim;
    cfg.depth_ffn_dim = kDepthFfn;
    cfg.depth_layers = kDepthLayers;
    cfg.mimi_num_codebooks = Q;
    cfg.mimi_codebook_size = K;
    cfg.miss_rank = 4;
    cfg.miss_alpha = 4.0f;
    cfg.lr = 4e-3f;
    cfg.miss_lr = 5e-4f;
    cfg.max_grad_norm = 5.0f;

    duplex::TalkerDepthTrainer trainer(cfg);
    TEST_CHECK(trainer.talker_num_layers() == kLayers);
    TEST_CHECK(trainer.talker_d_model() == kTalkerC);
    TEST_CHECK(trainer.vocab_size() == kVocab);

    // 1. Train 60 steps with cosine LR decay and verify all module gradients + convergence
    float first_loss = 0.0f;
    float last_loss = 0.0f;
    for (int step = 0; step < 60; ++step) {
        const float mult = 0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * static_cast<float>(step) / 60.0f));
        trainer.set_learning_rates(cfg.lr * mult, cfg.miss_lr * mult);
        const auto m = trainer.train_step_sample(sample);
        TEST_CHECK(!m.has_nonfinite);
        TEST_CHECK(m.step_applied);
        TEST_CHECK(m.valid_code_targets == 6 * Q);
        if (step == 0) {
            first_loss = m.loss;
            std::printf(
                "[Talker Step 1] loss=%.4f grad(proj=%.3f ac_emb=%.3f d_in=%.3f d_layers=%.3f "
                "heads=%.3f d_cemb=%.3f miss=%.3f total=%.3f)\n",
                m.loss, m.proj_grad_norm, m.acoustic_emb_grad_norm, m.depth_in_grad_norm,
                m.depth_layers_grad_norm, m.code_heads_grad_norm, m.depth_code_emb_grad_norm,
                m.miss_grad_norm, m.total_grad_norm
            );
            TEST_CHECK(m.proj_grad_norm > 0.0);
            TEST_CHECK(m.acoustic_emb_grad_norm > 0.0);
            TEST_CHECK(m.depth_in_grad_norm > 0.0);
            TEST_CHECK(m.depth_layers_grad_norm > 0.0);
            TEST_CHECK(m.code_heads_grad_norm > 0.0);
            TEST_CHECK(m.depth_code_emb_grad_norm > 0.0);
            TEST_CHECK(m.miss_grad_norm > 0.0);
        }
        last_loss = m.loss;
    }
    const float eval_orig = trainer.evaluate_sample(sample);
    std::printf("[Talker Convergence] step1=%.4f step60=%.4f eval=%.4f\n",
                first_loss, last_loss, eval_orig);
    TEST_CHECK(last_loss < first_loss * 0.1f);

    // 2. Export & reload checkpoint -> exact loss match
    trainer.export_talker_weights_pth(talker_ckpt_pth);
    {
        duplex::TalkerDepthTrainer reloaded(cfg);
        reloaded.load_talker_weights_pth(talker_ckpt_pth);
        const float eval_reloaded = reloaded.evaluate_sample(sample);
        std::printf("[Talker Checkpoint] orig=%.6f reloaded=%.6f\n", eval_orig, eval_reloaded);
        TEST_CHECK(std::fabs(eval_reloaded - eval_orig) < 1.0e-4f);
    }

    // 3. NaN sentinel check
    {
        duplex::TalkerTrainSample bad = sample;
        bad.thinker_hidden_fp16[0] = 0x7E00u; // FP16 quiet NaN
        const int32_t step_before = trainer.step_count();
        const auto m_bad = trainer.train_step_sample(bad);
        TEST_CHECK(m_bad.has_nonfinite);
        TEST_CHECK(!m_bad.step_applied);
        TEST_CHECK(trainer.step_count() == step_before);
        const float eval_after_nan = trainer.evaluate_sample(sample);
        TEST_CHECK(std::fabs(eval_after_nan - eval_orig) < 1.0e-5f);
        std::printf("[Pass] Talker NaN sentinel rejected corrupted batch cleanly\n");
    }

    // 4. Cross-precision round-trip parity: TalkerDepthTrainer (BF16/FP32) vs LightningRwkvMimiTalker (FP16 + MiSS)
    {
        std::vector<float> train_logits;
        trainer.forward_sample_code_logits(sample, train_logits);
        TEST_CHECK(train_logits.size() == static_cast<size_t>(T) * Q * K);

        duplex::LightningTalkerOptions inf_opts;
        inf_opts.talker_model_path = talker_base_pth;
        inf_opts.depth_weights_path = talker_ckpt_pth;
        inf_opts.thinker_d_model = kThinkerD;
        inf_opts.depth_dim = kDepthDim;
        inf_opts.depth_ffn_dim = kDepthFfn;
        inf_opts.depth_layers = kDepthLayers;
        inf_opts.use_wkv32 = true;
        inf_opts.cmix_sparse = "off";
        inf_opts.duplex_cfg.keep_ln0_unfolded = true;

        duplex::LightningRwkvMimiTalker talker(inf_opts);
        cudaStream_t st = nullptr;
        TEST_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);

        __half* d_th = nullptr;
        TEST_CHECK(cudaMalloc(&d_th, static_cast<size_t>(kThinkerD) * sizeof(__half)) == cudaSuccess);
        std::vector<float> pcm(duplex::kOutputFrameSamples, 0.0f);

        int code_matches = 0;
        int total_active_codes = 6 * Q;
        for (int t = 0; t < 6; ++t) {
            const uint16_t* th_src = sample.thinker_hidden_fp16.data() + static_cast<size_t>(t) * kThinkerD;
            TEST_CHECK(cudaMemcpyAsync(d_th, th_src, static_cast<size_t>(kThinkerD) * sizeof(__half),
                                       cudaMemcpyHostToDevice, st) == cudaSuccess);
            duplex::TalkerFrameOutput out;
            talker.step(d_th, sample.text_tokens[static_cast<size_t>(t)], out, pcm.data(), st);
            TEST_CHECK(!out.is_silent);

            bool any_pcm = false;
            for (float s : pcm) {
                TEST_CHECK(std::isfinite(s));
                if (std::fabs(s) > 1e-6f) any_pcm = true;
            }
            TEST_CHECK(any_pcm);

            for (int q = 0; q < Q; ++q) {
                const float* row = train_logits.data() + (static_cast<size_t>(t) * Q + q) * K;
                const int32_t tr_arg = static_cast<int32_t>(
                    std::distance(row, std::max_element(row, row + K))
                );
                if (tr_arg == out.mimi_codes[static_cast<size_t>(q)]) {
                    ++code_matches;
                }
            }
        }
        std::printf("[Talker RoundTrip Parity] active_code_matches=%d/%d\n",
                    code_matches, total_active_codes);
        TEST_CHECK(code_matches == total_active_codes);

        cudaFree(d_th);
        cudaStreamDestroy(st);
    }

    std::filesystem::remove_all(tmp_dir);
    std::printf("[ALL PASS] End-to-end Pure C++/CUDA Talker + 4L Depth Head + MiSS Trainer verified!\n");
    return 0;
}
