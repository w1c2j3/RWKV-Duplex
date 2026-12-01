#include "duplex/timeline_synthesizer.hpp"
#include "duplex/train_step.hpp"
#include "duplex/types.hpp"
#include "duplex_train_ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#define CUDA_CHECK(expr)                                                            \
    do {                                                                            \
        cudaError_t err__ = (expr);                                                 \
        if (err__ != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                         cudaGetErrorString(err__));                                \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define TEST_CHECK(cond)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__,    \
                         #cond);                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

template <typename T>
T* dev_upload(const std::vector<T>& h) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
std::vector<T> dev_download(const T* d, size_t n) {
    std::vector<T> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

float det_val(size_t idx, float scale) {
    return scale * std::sin(static_cast<float>(idx) * 0.137f + 0.41f);
}

void check_grad_vec(
    const char* name,
    const std::vector<float>& analytic,
    const std::vector<float>& numeric,
    float abs_tol,
    float rel_tol
) {
    TEST_CHECK(analytic.size() == numeric.size());
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (size_t i = 0; i < analytic.size(); ++i) {
        const float a = analytic[i];
        const float n = numeric[i];
        TEST_CHECK(!std::isnan(a) && !std::isinf(a));
        const float abs_e = std::fabs(a - n);
        const float denom = std::max(1.0f, std::max(std::fabs(a), std::fabs(n)));
        const float rel_e = abs_e / denom;
        TEST_CHECK(abs_e < abs_tol || rel_e < rel_tol);
        max_abs = std::max(max_abs, abs_e);
        max_rel = std::max(max_rel, rel_e);
    }
    std::printf("[GradCheck] %-20s max_abs=%.6f max_rel=%.6f\n", name, max_abs, max_rel);
    TEST_CHECK(max_rel < rel_tol);
}

void test_modality_fusion_ln0_gradients(bool apply_ln0) {
    constexpr int32_t N = 4;
    constexpr int32_t C = 64;
    constexpr int32_t V = 32;
    constexpr int32_t CtrlBase = 26;
    constexpr int32_t NumCtrl = 6;
    constexpr float kEps = 1e-5f;
    constexpr float kH = 1e-3f;

    std::vector<float> h_audio(N * C), h_emb_base(V * C), h_emb_ctrl(NumCtrl * C);
    std::vector<float> h_ln0_w(C), h_ln0_b(C), h_g_out(N * C);
    for (size_t i = 0; i < h_audio.size(); ++i) h_audio[i] = det_val(i + 1, 0.7f);
    for (size_t i = 0; i < h_emb_base.size(); ++i) h_emb_base[i] = det_val(i + 100, 0.5f);
    for (size_t i = 0; i < h_emb_ctrl.size(); ++i) h_emb_ctrl[i] = det_val(i + 300, 0.6f);
    for (size_t i = 0; i < static_cast<size_t>(C); ++i) {
        h_ln0_w[i] = 1.1f + 0.15f * std::cos(static_cast<float>(i));
        h_ln0_b[i] = -0.05f + 0.08f * std::sin(static_cast<float>(i));
    }
    for (size_t i = 0; i < h_g_out.size(); ++i) h_g_out[i] = det_val(i + 500, 0.4f);

    std::vector<float> h_scalars = {1.15f, 0.85f, 0.45f};
    std::vector<int32_t> h_prev_text = {26, 5, 27, 26}; // mixes control tokens 26, 27 & base 5
    std::vector<int32_t> h_prev_tool = {29, 30, 7, 29}; // mixes control tokens 29, 30 & base 7

    float* d_audio = dev_upload(h_audio);
    float* d_emb_base = dev_upload(h_emb_base);
    float* d_emb_ctrl = dev_upload(h_emb_ctrl);
    float* d_scalars = dev_upload(h_scalars);
    float* d_ln0_w = dev_upload(h_ln0_w);
    float* d_ln0_b = dev_upload(h_ln0_b);
    float* d_g_out = dev_upload(h_g_out);
    int32_t* d_pt = dev_upload(h_prev_text);
    int32_t* d_pf = dev_upload(h_prev_tool);

    float *d_u = nullptr, *d_mean = nullptr, *d_inv = nullptr, *d_x0 = nullptr;
    float *d_ga = nullptr, *d_gs = nullptr, *d_gc = nullptr, *d_gw = nullptr, *d_gb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u, N * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mean, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inv, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x0, N * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ga, N * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gs, 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gc, NumCtrl * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gw, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb, C * sizeof(float)));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    CUDA_CHECK(duplex::cuda::launch_modality_fusion_ln0_fwd_train(
        d_audio, d_emb_base, d_emb_ctrl, d_pt, d_pf,
        V, CtrlBase, NumCtrl, d_scalars, d_ln0_w, d_ln0_b,
        d_u, d_mean, d_inv, d_x0, N, C, kEps, apply_ln0, stream
    ));
    CUDA_CHECK(duplex::cuda::launch_modality_fusion_ln0_bwd_train(
        d_g_out, d_audio, d_emb_base, d_emb_ctrl, d_pt, d_pf,
        V, CtrlBase, NumCtrl, d_scalars, d_ln0_w,
        d_u, d_mean, d_inv, d_ga, d_gs, d_gc, d_gw, d_gb,
        N, C, apply_ln0, stream
    ));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto ga = dev_download(d_ga, N * C);
    const auto gs = dev_download(d_gs, 3);
    const auto gc = dev_download(d_gc, NumCtrl * C);
    const auto gw = dev_download(d_gw, C);
    const auto gb = dev_download(d_gb, C);

    auto eval_loss = [&](
        const std::vector<float>& audio,
        const std::vector<float>& scalars,
        const std::vector<float>& ctrl,
        const std::vector<float>& lw,
        const std::vector<float>& lb
    ) -> double {
        CUDA_CHECK(cudaMemcpy(d_audio, audio.data(), audio.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scalars, scalars.data(), scalars.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_emb_ctrl, ctrl.data(), ctrl.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ln0_w, lw.data(), lw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ln0_b, lb.data(), lb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(duplex::cuda::launch_modality_fusion_ln0_fwd_train(
            d_audio, d_emb_base, d_emb_ctrl, d_pt, d_pf,
            V, CtrlBase, NumCtrl, d_scalars, d_ln0_w, d_ln0_b,
            d_u, d_mean, d_inv, d_x0, N, C, kEps, apply_ln0, stream
        ));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto x0 = dev_download(d_x0, N * C);
        double loss = 0.0;
        for (size_t i = 0; i < x0.size(); ++i) {
            loss += static_cast<double>(x0[i]) * static_cast<double>(h_g_out[i]);
        }
        return loss;
    };

    auto fd_vec = [&](std::vector<float>& param, auto eval_fn) {
        std::vector<float> num(param.size());
        for (size_t i = 0; i < param.size(); ++i) {
            const float orig = param[i];
            param[i] = orig + kH;
            const double lp = eval_fn();
            param[i] = orig - kH;
            const double lm = eval_fn();
            param[i] = orig;
            num[i] = static_cast<float>((lp - lm) / (2.0 * static_cast<double>(kH)));
        }
        return num;
    };

    const auto num_ga = fd_vec(h_audio, [&] { return eval_loss(h_audio, h_scalars, h_emb_ctrl, h_ln0_w, h_ln0_b); });
    const auto num_gs = fd_vec(h_scalars, [&] { return eval_loss(h_audio, h_scalars, h_emb_ctrl, h_ln0_w, h_ln0_b); });
    const auto num_gc = fd_vec(h_emb_ctrl, [&] { return eval_loss(h_audio, h_scalars, h_emb_ctrl, h_ln0_w, h_ln0_b); });

    std::printf("--- ModalityFusion+LN0 GradCheck (apply_ln0=%d) ---\n", apply_ln0 ? 1 : 0);
    check_grad_vec("d_audio_proj", ga, num_ga, 2e-3f, 2e-3f);
    check_grad_vec("d_fusion_scalars", gs, num_gs, 2e-3f, 2e-3f);
    check_grad_vec("d_emb_control", gc, num_gc, 2e-3f, 2e-3f);

    if (apply_ln0) {
        const auto num_gw = fd_vec(h_ln0_w, [&] { return eval_loss(h_audio, h_scalars, h_emb_ctrl, h_ln0_w, h_ln0_b); });
        const auto num_gb = fd_vec(h_ln0_b, [&] { return eval_loss(h_audio, h_scalars, h_emb_ctrl, h_ln0_w, h_ln0_b); });
        check_grad_vec("d_ln0_weight", gw, num_gw, 2e-3f, 2e-3f);
        check_grad_vec("d_ln0_bias", gb, num_gb, 2e-3f, 2e-3f);
    }

    cudaStreamDestroy(stream);
    cudaFree(d_audio); cudaFree(d_emb_base); cudaFree(d_emb_ctrl);
    cudaFree(d_scalars); cudaFree(d_ln0_w); cudaFree(d_ln0_b);
    cudaFree(d_g_out); cudaFree(d_pt); cudaFree(d_pf);
    cudaFree(d_u); cudaFree(d_mean); cudaFree(d_inv); cudaFree(d_x0);
    cudaFree(d_ga); cudaFree(d_gs); cudaFree(d_gc); cudaFree(d_gw); cudaFree(d_gb);
}

void test_silu_and_weighted_ce_gradients() {
    constexpr float kH = 1e-3f;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // 1. SiLU + Bias gradient check
    {
        constexpr int32_t N = 4;
        constexpr int32_t D = 16;
        std::vector<float> h_x(N * D), h_b(D), h_dy(N * D);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = det_val(i + 3, 1.2f);
        for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = det_val(i + 9, 0.3f);
        for (size_t i = 0; i < h_dy.size(); ++i) h_dy[i] = det_val(i + 21, 0.5f);

        float* d_x = dev_upload(h_x);
        float* d_b = dev_upload(h_b);
        float* d_dy = dev_upload(h_dy);
        float *d_pre = nullptr, *d_y = nullptr, *d_dx = nullptr, *d_db = nullptr;
        CUDA_CHECK(cudaMalloc(&d_pre, N * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, N * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dx, N * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_db, D * sizeof(float)));

        CUDA_CHECK(duplex::cuda::launch_add_bias_silu_fwd_f32(d_x, d_b, d_pre, d_y, N, D, stream));
        CUDA_CHECK(duplex::cuda::launch_silu_bwd_bias_grad_f32(d_dy, d_pre, d_dx, d_db, N, D, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto dx = dev_download(d_dx, N * D);
        const auto db = dev_download(d_db, D);

        auto eval_silu = [&]() -> double {
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(duplex::cuda::launch_add_bias_silu_fwd_f32(d_x, d_b, d_pre, d_y, N, D, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto y = dev_download(d_y, N * D);
            double s = 0.0;
            for (size_t i = 0; i < y.size(); ++i) s += static_cast<double>(y[i]) * h_dy[i];
            return s;
        };

        std::vector<float> num_dx(N * D), num_db(D);
        for (size_t i = 0; i < h_x.size(); ++i) {
            const float o = h_x[i];
            h_x[i] = o + kH; const double lp = eval_silu();
            h_x[i] = o - kH; const double lm = eval_silu();
            h_x[i] = o;
            num_dx[i] = static_cast<float>((lp - lm) / (2.0 * static_cast<double>(kH)));
        }
        for (size_t i = 0; i < h_b.size(); ++i) {
            const float o = h_b[i];
            h_b[i] = o + kH; const double lp = eval_silu();
            h_b[i] = o - kH; const double lm = eval_silu();
            h_b[i] = o;
            num_db[i] = static_cast<float>((lp - lm) / (2.0 * static_cast<double>(kH)));
        }
        check_grad_vec("silu_dx", dx, num_dx, 5e-4f, 1e-3f);
        check_grad_vec("silu_dbias", db, num_db, 5e-4f, 1e-3f);

        cudaFree(d_x); cudaFree(d_b); cudaFree(d_dy);
        cudaFree(d_pre); cudaFree(d_y); cudaFree(d_dx); cudaFree(d_db);
    }

    // 2. Weighted Cross-Entropy gradient check (with ignore_index=-100 & zero weight)
    {
        constexpr int32_t N = 5;
        constexpr int32_t V = 16;
        std::vector<float> h_logits(N * V);
        for (size_t i = 0; i < h_logits.size(); ++i) h_logits[i] = det_val(i + 7, 1.5f);
        std::vector<int32_t> h_tgt = {2, 11, -100, 4, 9};
        std::vector<float> h_w = {1.0f, 8.0f, 5.0f, 0.0f, 2.0f}; // valid sum = 1+8+2 = 11
        const float inv_w_sum = 1.0f / 11.0f;

        float* d_logits = dev_upload(h_logits);
        int32_t* d_tgt = dev_upload(h_tgt);
        float* d_w = dev_upload(h_w);
        float *d_loss = nullptr, *d_glog = nullptr;
        CUDA_CHECK(cudaMalloc(&d_loss, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_glog, N * V * sizeof(float)));

        CUDA_CHECK(duplex::cuda::launch_weighted_ce_fwd_bwd_f32(
            d_logits, d_tgt, d_w, inv_w_sum, d_loss, d_glog, N, V, stream
        ));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto glog = dev_download(d_glog, N * V);

        std::vector<float> num_glog(N * V);
        for (size_t i = 0; i < h_logits.size(); ++i) {
            const float o = h_logits[i];
            h_logits[i] = o + kH;
            CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(duplex::cuda::launch_weighted_ce_fwd_bwd_f32(
                d_logits, d_tgt, d_w, inv_w_sum, d_loss, nullptr, N, V, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const float lp = dev_download(d_loss, 1)[0];

            h_logits[i] = o - kH;
            CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(duplex::cuda::launch_weighted_ce_fwd_bwd_f32(
                d_logits, d_tgt, d_w, inv_w_sum, d_loss, nullptr, N, V, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const float lm = dev_download(d_loss, 1)[0];

            h_logits[i] = o;
            num_glog[i] = (lp - lm) / (2.0f * kH);
        }
        check_grad_vec("weighted_ce_dlogits", glog, num_glog, 5e-4f, 1e-3f);

        cudaFree(d_logits); cudaFree(d_tgt); cudaFree(d_w);
        cudaFree(d_loss); cudaFree(d_glog);
    }

    cudaStreamDestroy(stream);
}

void test_end_to_end_50_step_convergence() {
    duplex::DuplexTimelineSynthesizer synth;
    duplex::TimedTurn u1{true, 0, 240, {}, {}, false, false, 1, false, 80, {}, 240, {}};
    duplex::TimedTurn ag;
    ag.is_user = false;
    ag.start_ms = 320;
    ag.end_ms = 1280;
    ag.tokens = {{101, 400, 480}, {102, 480, 560}, {103, 560, 640}, {104, 800, 880}};
    ag.has_tool_call = true;
    ag.tool_trigger_offset_ms = 80;
    ag.tool_call_tokens = {61, 62};
    ag.tool_exec_latency_ms = 160;
    ag.tool_result_tokens = {71, 72};
    duplex::TimedTurn bi{true, 720, 960, {}, {}, false, true, 1, false, 80, {}, 240, {}};

    const auto sample = synth.build_sample("train_smoke", {u1, ag, bi}, 128, 160);

    duplex::DuplexTrainConfig cfg;
    cfg.audio_feat_dim = 128;
    cfg.adapter_hidden_dim = 256;
    cfg.d_model = 256;
    cfg.vocab_size = duplex::kVocabSize;
    cfg.lr = 2e-3f;
    cfg.weight_decay = 0.0f;

    duplex::DuplexFrontEndTrainer trainer(cfg);
    const float loss_first = trainer.train_step_sample(sample);
    float loss_last = loss_first;
    for (int step = 1; step < 50; ++step) {
        loss_last = trainer.train_step_sample(sample);
        TEST_CHECK(!std::isnan(loss_last) && !std::isinf(loss_last));
    }
    const auto scalars = trainer.get_fusion_scalars();
    std::printf("[TrainSmoke] step1_loss=%.4f step50_loss=%.4f scalars=[%.4f, %.4f, %.4f]\n",
                loss_first, loss_last, scalars[0], scalars[1], scalars[2]);
    TEST_CHECK(loss_last < loss_first * 0.5f);
    TEST_CHECK(trainer.step_count() == 50);
}

} // namespace

int main() {
    test_modality_fusion_ln0_gradients(true);
    test_modality_fusion_ln0_gradients(false);
    test_silu_and_weighted_ce_gradients();
    test_end_to_end_50_step_convergence();
    std::printf("ALL PURE C++/CUDA TRAINING OPS TESTS PASSED\n");
    return 0;
}
