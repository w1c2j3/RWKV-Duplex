#include "duplex/dataset.hpp"
#include "duplex/lightning_thinker_engine.hpp"
#include "duplex/rwkv7_duplex_trainer.hpp"
#include "duplex/timeline_synthesizer.hpp"
#include "duplex/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#define REAL_CHECK(cond)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__,    \
                         #cond);                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --model <rwkv7.pth> [--steps 8] [--bench-frames 50]\n"
        "          [--miss-rank 16] [--adapter-hidden 2048]\n"
        "          [--out-ckpt /tmp/duplex_2_9b_ckpt.pth] [--cmix-sparse no-fc]\n",
        prog
    );
}

void print_vram(const char* tag) {
    size_t free_b = 0;
    size_t total_b = 0;
    const cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
    if (err == cudaSuccess) {
        const double used_gib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
        const double free_gib = static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
        const double total_gib = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
        std::printf("[VRAM %-24s] used=%.2f GiB  free=%.2f GiB / %.2f GiB\n",
                    tag, used_gib, free_gib, total_gib);
    }
}

std::vector<uint16_t> make_synth_audio(int frames, int dim, float amp, int seed) {
    std::vector<uint16_t> out(static_cast<size_t>(frames) * dim);
    for (size_t i = 0; i < out.size(); ++i) {
        const float v = amp * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 19) * 0.031f);
        out[i] = __half_raw(__float2half(v)).x;
    }
    return out;
}

int32_t cpu_argmax(const std::vector<float>& v) {
    return static_cast<int32_t>(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    REAL_CHECK(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        REAL_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    int steps = 8;
    int bench_frames = 50;
    int miss_rank = 16;
    int adapter_hidden = 2048;
    std::string out_ckpt = "/tmp/duplex_2_9b_ckpt.pth";
    std::string cmix_sparse = "no-fc";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--steps" && i + 1 < argc) {
            steps = std::stoi(argv[++i]);
        } else if (arg == "--bench-frames" && i + 1 < argc) {
            bench_frames = std::stoi(argv[++i]);
        } else if (arg == "--miss-rank" && i + 1 < argc) {
            miss_rank = std::stoi(argv[++i]);
        } else if (arg == "--adapter-hidden" && i + 1 < argc) {
            adapter_hidden = std::stoi(argv[++i]);
        } else if (arg == "--out-ckpt" && i + 1 < argc) {
            out_ckpt = argv[++i];
        } else if (arg == "--cmix-sparse" && i + 1 < argc) {
            cmix_sparse = argv[++i];
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    constexpr int kAudioFeatDim = 512;
    print_vram("initial");

    // -----------------------------------------------------------------------
    // Phase A: Real Base Weight Exact Parity & 12.5 Hz Latency Benchmark
    // -----------------------------------------------------------------------
    std::printf("\n=== Phase A: Real Base Model Inference Parity & Latency ===\n");
    {
        duplex::LightningThinkerOptions opts;
        opts.model_path = model_path;
        opts.chunk_load = true;
        opts.cmix_sparse = cmix_sparse;
        opts.duplex_cfg.alpha_audio = 0.0f;
        opts.duplex_cfg.beta_text = 1.0f;
        opts.duplex_cfg.gamma_tool = 0.0f;
        opts.duplex_cfg.keep_ln0_unfolded = true;

        auto t_load0 = std::chrono::steady_clock::now();
        duplex::LightningThinkerEngine engine(opts);
        auto t_load1 = std::chrono::steady_clock::now();
        const double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();

        const int L = engine.num_layers();
        const int C = engine.d_model();
        const int V = engine.vocab_size();
        std::printf("[Phase A] Loaded model L=%d C=%d V=%d in %.2f s\n", L, C, V, load_s);
        print_vram("phaseA_loaded");

        cudaStream_t stream = nullptr;
        REAL_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);

        __half* d_audio_zero = nullptr;
        __half* d_audio_active = nullptr;
        REAL_CHECK(cudaMalloc(&d_audio_zero, static_cast<size_t>(C) * sizeof(__half)) == cudaSuccess);
        REAL_CHECK(cudaMalloc(&d_audio_active, static_cast<size_t>(C) * sizeof(__half)) == cudaSuccess);
        REAL_CHECK(cudaMemset(d_audio_zero, 0, static_cast<size_t>(C) * sizeof(__half)) == cudaSuccess);
        std::vector<__half> h_aud(static_cast<size_t>(C));
        for (int i = 0; i < C; ++i) {
            h_aud[static_cast<size_t>(i)] = __float2half(0.25f * std::sin(static_cast<float>(i) * 0.17f));
        }
        REAL_CHECK(
            cudaMemcpy(d_audio_active, h_aud.data(), static_cast<size_t>(C) * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess
        );

        engine.set_cmix_sparse("off");
        auto s_dup = engine.create_session("zero");
        auto s_ref = engine.create_session("zero");
        const std::vector<int32_t> tokens = {12, 345, duplex::to_id(duplex::ControlToken::kDuplexSil), 987};
        for (size_t step = 0; step < tokens.size(); ++step) {
            duplex::ThinkerStepOutput out;
            engine.forward_duplex_step(
                s_dup, d_audio_zero, tokens[step], duplex::to_id(duplex::ControlToken::kToolPad), out, stream
            );
            std::vector<float> dup_logits, ref_logits;
            engine.copy_last_text_logits_host(s_dup, dup_logits);
            engine.reference_decode_step(s_ref, tokens[step], ref_logits);

            const float err = max_abs_diff(dup_logits, ref_logits);
            const int32_t ref_arg = cpu_argmax(ref_logits);
            std::printf("[Parity cmix_sparse=off] step=%zu token=%d max_abs_err=%.6f dup_argmax=%d ref_argmax=%d\n",
                        step, tokens[step], err, out.text_token, ref_arg);
            REAL_CHECK(err < 1e-2f);
            REAL_CHECK(out.text_token == ref_arg);
        }

        // Benchmark 12.5 Hz decode latency with full modality fusion active
        engine.set_cmix_sparse(cmix_sparse);
        engine.set_fusion_weights(1.0f, 1.0f, 0.5f);
        auto s_bench = engine.create_session("zero");
        duplex::ThinkerStepOutput bout;
        int32_t prev_t = duplex::to_id(duplex::ControlToken::kDuplexSil);
        for (int i = 0; i < 5; ++i) {
            engine.forward_duplex_step(
                s_bench, d_audio_active, prev_t, duplex::to_id(duplex::ControlToken::kToolPad), bout, stream
            );
            prev_t = bout.text_token;
        }
        std::vector<double> lat_ms;
        lat_ms.reserve(static_cast<size_t>(bench_frames));
        for (int i = 0; i < bench_frames; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            engine.forward_duplex_step(
                s_bench, d_audio_active, prev_t, duplex::to_id(duplex::ControlToken::kToolPad), bout, stream
            );
            const auto t1 = std::chrono::steady_clock::now();
            lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            prev_t = bout.text_token;
        }
        std::sort(lat_ms.begin(), lat_ms.end());
        double sum_ms = 0.0;
        for (double v : lat_ms) sum_ms += v;
        const double avg_ms = sum_ms / static_cast<double>(lat_ms.size());
        const double p95_ms = lat_ms[static_cast<size_t>(std::min<size_t>(
            lat_ms.size() - 1, (lat_ms.size() * 95) / 100))];
        const double max_ms = lat_ms.back();
        std::printf("[Phase A Latency cmix_sparse=%s] frames=%d avg=%.2f ms p95=%.2f ms max=%.2f ms (12.5Hz budget=80.00 ms)\n",
                    cmix_sparse.c_str(), bench_frames, avg_ms, p95_ms, max_ms);

        engine.destroy_session(s_dup);
        engine.destroy_session(s_ref);
        engine.destroy_session(s_bench);
        cudaFree(d_audio_zero);
        cudaFree(d_audio_active);
        cudaStreamDestroy(stream);
    }
    cudaDeviceSynchronize();
    print_vram("after_phaseA_free");

    // -----------------------------------------------------------------------
    // Phase B: Real 32L BF16 + MiSS Joint Pure C++/CUDA Training
    // -----------------------------------------------------------------------
    std::printf("\n=== Phase B: Real 32L BF16 + MiSS Pure C++/CUDA Training ===\n");
    {
        duplex::DuplexTimelineSynthesizer synth;
        duplex::TimedTurn u1{true, 80, 320, {}, make_synth_audio(3, kAudioFeatDim, 0.8f, 11),
                             false, false, 1, false, 80, {}, 240, {}};
        duplex::TimedTurn a1{false, 400, 1040, {{42, 480, 560}, {43, 560, 640}, {44, 640, 720}}, {},
                             false, false, 1, true, 80, {700, 701}, 160, {750}};
        duplex::TimedTurn barge{true, 720, 960, {}, make_synth_audio(3, kAudioFeatDim, 1.1f, 22),
                                false, true, 1, false, 80, {}, 240, {}};
        const auto s_barge = synth.build_sample("real_barge", {u1, a1, barge}, kAudioFeatDim, 160);

        duplex::TimedTurn u2{true, 80, 240, {}, make_synth_audio(2, kAudioFeatDim, 0.7f, 33),
                             false, false, 1, false, 80, {}, 240, {}};
        duplex::TimedTurn a2{false, 320, 720, {{101, 400, 480}, {102, 480, 560}}, {},
                             false, false, 1, false, 80, {}, 240, {}};
        const auto s_turn = synth.build_sample("real_turn", {u2, a2}, kAudioFeatDim, 160);

        const std::vector<duplex::DuplexSample> samples = {s_barge, s_turn};

        duplex::DuplexRwkv7TrainConfig cfg;
        cfg.base_model_path = model_path;
        cfg.audio_feat_dim = kAudioFeatDim;
        cfg.adapter_hidden_dim = adapter_hidden;
        cfg.miss_rank = miss_rank;
        cfg.miss_alpha = static_cast<float>(miss_rank);
        cfg.lr = 2.0e-3f;
        cfg.miss_lr = 5.0e-4f;
        cfg.max_grad_norm = 5.0f;
        cfg.apply_ln0 = true;

        auto t_load0 = std::chrono::steady_clock::now();
        duplex::DuplexRwkv7Trainer trainer(cfg);
        auto t_load1 = std::chrono::steady_clock::now();
        std::printf("[Phase B] Loaded BF16 trainer L=%d C=%d V=%d miss_rank=%d in %.2f s\n",
                    trainer.num_layers(), trainer.d_model(), trainer.vocab_size(), miss_rank,
                    std::chrono::duration<double>(t_load1 - t_load0).count());
        print_vram("phaseB_loaded");

        float loss_first = 0.0f;
        float loss_last = 0.0f;
        for (int step = 0; step < steps; ++step) {
            const auto& sample = samples[static_cast<size_t>(step) % samples.size()];
            const auto t0 = std::chrono::steady_clock::now();
            const auto m = trainer.train_step_sample(sample);
            const auto t1 = std::chrono::steady_clock::now();
            const double step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            std::printf(
                "[Train step %d/%d] sample=%s time=%.1f ms loss=%.4f grad(w1=%.3f w2=%.3f fusion=%.3f "
                "emb=%.3f head=%.3f miss=%.3f total=%.3f) clipped=%d\n",
                step + 1, steps, sample.sample_id.c_str(), step_ms, m.loss,
                m.w1_grad_norm, m.w2_grad_norm, m.fusion_grad_norm,
                m.emb_control_grad_norm, m.head_control_grad_norm, m.miss_grad_norm,
                m.total_grad_norm, m.clipped ? 1 : 0
            );
            REAL_CHECK(!m.has_nonfinite && m.step_applied);
            if (step == 0) {
                loss_first = m.loss;
                REAL_CHECK(m.w1_grad_norm > 0.0 && m.w2_grad_norm > 0.0);
                REAL_CHECK(m.fusion_grad_norm > 0.0 && m.emb_control_grad_norm > 0.0 && m.head_control_grad_norm > 0.0);
                if (miss_rank > 0) REAL_CHECK(m.miss_grad_norm > 0.0);
                print_vram("phaseB_after_step1");
            }
            loss_last = m.loss;
        }
        REAL_CHECK(loss_last < loss_first);

        trainer.export_duplex_checkpoint_pth(out_ckpt);
        const double ckpt_mib = static_cast<double>(std::filesystem::file_size(out_ckpt)) / (1024.0 * 1024.0);
        std::printf("[Phase B] Exported duplex checkpoint %s (%.2f MiB), loss %.4f -> %.4f\n",
                    out_ckpt.c_str(), ckpt_mib, loss_first, loss_last);
    }
    cudaDeviceSynchronize();
    print_vram("after_phaseB_free");

    // -----------------------------------------------------------------------
    // Phase C: Real Base + Trained Checkpoint In-VRAM Overlay Inference
    // -----------------------------------------------------------------------
    std::printf("\n=== Phase C: Real Base + Trained Checkpoint Overlay Inference ===\n");
    {
        duplex::LightningThinkerOptions opts;
        opts.model_path = model_path;
        opts.chunk_load = true;
        opts.cmix_sparse = cmix_sparse;
        opts.duplex_checkpoint_path = out_ckpt;
        opts.duplex_cfg.keep_ln0_unfolded = true;

        duplex::LightningThinkerEngine engine(opts);
        REAL_CHECK(engine.has_duplex_checkpoint());
        REAL_CHECK(engine.audio_feat_dim() == kAudioFeatDim);
        print_vram("phaseC_loaded");

        const int C = engine.d_model();
        const int V = engine.vocab_size();
        cudaStream_t stream = nullptr;
        REAL_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);

        __half* d_feat = nullptr;
        __half* d_proj_emb = nullptr;
        REAL_CHECK(cudaMalloc(&d_feat, static_cast<size_t>(kAudioFeatDim) * sizeof(__half)) == cudaSuccess);
        REAL_CHECK(cudaMalloc(&d_proj_emb, static_cast<size_t>(C) * sizeof(__half)) == cudaSuccess);

        std::vector<__half> h_feat(kAudioFeatDim);
        for (int i = 0; i < kAudioFeatDim; ++i) {
            h_feat[static_cast<size_t>(i)] = __float2half(0.6f * std::cos(static_cast<float>(i) * 0.043f));
        }
        REAL_CHECK(
            cudaMemcpy(d_feat, h_feat.data(), static_cast<size_t>(kAudioFeatDim) * sizeof(__half),
                       cudaMemcpyHostToDevice) == cudaSuccess
        );

        auto sess = engine.create_session("zero");
        int32_t prev_t = duplex::to_id(duplex::ControlToken::kDuplexSil);
        double total_ms = 0.0;
        constexpr int kOverlayFrames = 10;
        for (int f = 0; f < kOverlayFrames; ++f) {
            const auto t0 = std::chrono::steady_clock::now();
            engine.project_audio_features_gpu(d_feat, d_proj_emb, stream);
            duplex::ThinkerStepOutput out;
            engine.forward_duplex_step(
                sess, d_proj_emb, prev_t, duplex::to_id(duplex::ControlToken::kToolPad), out, stream
            );
            const auto t1 = std::chrono::steady_clock::now();
            total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            prev_t = out.text_token;
        }

        std::vector<float> logits;
        engine.copy_last_text_logits_host(sess, logits);
        REAL_CHECK(static_cast<int>(logits.size()) == V);
        bool any_nonzero = false;
        for (float v : logits) {
            REAL_CHECK(std::isfinite(v));
            if (std::fabs(v) > 1e-6f) any_nonzero = true;
        }
        REAL_CHECK(any_nonzero);
        std::printf("[Phase C] 10-frame AudioAdapter + MiSS overlay avg=%.2f ms/frame last_token=%d\n",
                    total_ms / static_cast<double>(kOverlayFrames), prev_t);

        engine.destroy_session(sess);
        cudaFree(d_feat);
        cudaFree(d_proj_emb);
        cudaStreamDestroy(stream);
    }

    std::printf("\n[ALL PASS] Real RWKV-7 2.9B Inference + Training + Overlay verified!\n");
    return 0;
}
