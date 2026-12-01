#include "talker_depth_train_ops.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define TEST_CHECK(cond)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__,    \
                         #cond);                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define CUDA_CHECK(call)                                                            \
    do {                                                                            \
        cudaError_t err__ = (call);                                                 \
        if (err__ != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,      \
                         cudaGetErrorString(err__));                                \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

uint16_t float_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

std::vector<float> make_vec(size_t n, float amp, int seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = amp * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 29) * 0.173f);
    }
    return v;
}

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

float dot_vec(const std::vector<float>& a, const std::vector<float>& b) {
    TEST_CHECK(a.size() == b.size());
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

void check_grad_vec(
    const char* name,
    const std::vector<float>& ana,
    const std::vector<float>& num,
    float abs_tol,
    float rel_tol
) {
    TEST_CHECK(ana.size() == num.size());
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (size_t i = 0; i < ana.size(); ++i) {
        TEST_CHECK(std::isfinite(ana[i]) && std::isfinite(num[i]));
        const float abs_e = std::fabs(ana[i] - num[i]);
        const float denom = std::max(1.0f, std::max(std::fabs(ana[i]), std::fabs(num[i])));
        const float rel_e = abs_e / denom;
        max_abs = std::max(max_abs, abs_e);
        max_rel = std::max(max_rel, rel_e);
        if (!(abs_e < abs_tol || rel_e < rel_tol)) {
            std::fprintf(stderr, "GradCheck FAIL %s[%zu]: ana=%.6f num=%.6f abs=%.6f rel=%.6f\n",
                         name, i, ana[i], num[i], abs_e, rel_e);
            std::exit(1);
        }
    }
    TEST_CHECK(max_rel < rel_tol);
    std::printf("[GradCheck PASS] %-26s max_abs=%.6f max_rel=%.6f\n", name, max_abs, max_rel);
}

void test_layernorm_grad(cudaStream_t stream) {
    constexpr int T = 4;
    constexpr int D = 32;
    constexpr float eps = 1e-5f;
    constexpr float h = 1e-3f;

    auto x = make_vec(T * D, 0.8f, 1);
    auto w = make_vec(D, 0.3f, 2);
    for (float& v : w) v += 1.0f;
    auto b = make_vec(D, 0.2f, 3);
    auto g_out = make_vec(T * D, 0.5f, 4);

    float *d_x = dev_upload(x), *d_w = dev_upload(w), *d_b = dev_upload(b), *d_gout = dev_upload(g_out);
    float *d_out = nullptr, *d_mean = nullptr, *d_inv = nullptr;
    float *d_gx = nullptr, *d_gw = nullptr, *d_gb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, T * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mean, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inv, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gx, T * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gw, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb, D * sizeof(float)));

    auto eval_loss = [&](const std::vector<float>& vx, const std::vector<float>& vw, const std::vector<float>& vb) {
        CUDA_CHECK(cudaMemcpy(d_x, vx.data(), vx.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, vw.data(), vw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, vb.data(), vb.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(duplex::cuda::launch_layernorm_fwd_f32(d_x, d_w, d_b, d_out, d_mean, d_inv, T, D, eps, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return dot_vec(dev_download(d_out, T * D), g_out);
    };

    (void)eval_loss(x, w, b);
    CUDA_CHECK(cudaMemset(d_gw, 0, D * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_gb, 0, D * sizeof(float)));
    CUDA_CHECK(duplex::cuda::launch_layernorm_bwd_f32(d_gout, d_x, d_w, d_mean, d_inv, d_gx, d_gw, d_gb, T, D, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto ana_gx = dev_download(d_gx, T * D);
    const auto ana_gw = dev_download(d_gw, D);
    const auto ana_gb = dev_download(d_gb, D);

    std::vector<float> num_gx(T * D), num_gw(D), num_gb(D);
    for (size_t i = 0; i < x.size(); ++i) {
        auto xp = x; xp[i] += h;
        auto xm = x; xm[i] -= h;
        num_gx[i] = (eval_loss(xp, w, b) - eval_loss(xm, w, b)) / (2.0f * h);
    }
    for (size_t i = 0; i < w.size(); ++i) {
        auto wp = w; wp[i] += h;
        auto wm = w; wm[i] -= h;
        num_gw[i] = (eval_loss(x, wp, b) - eval_loss(x, wm, b)) / (2.0f * h);
    }
    for (size_t i = 0; i < b.size(); ++i) {
        auto bp = b; bp[i] += h;
        auto bm = b; bm[i] -= h;
        num_gb[i] = (eval_loss(x, w, bp) - eval_loss(x, w, bm)) / (2.0f * h);
    }

    check_grad_vec("layernorm.d_x", ana_gx, num_gx, 2e-3f, 2e-3f);
    check_grad_vec("layernorm.d_w", ana_gw, num_gw, 2e-3f, 2e-3f);
    check_grad_vec("layernorm.d_b", ana_gb, num_gb, 2e-3f, 2e-3f);

    cudaFree(d_x); cudaFree(d_w); cudaFree(d_b); cudaFree(d_gout);
    cudaFree(d_out); cudaFree(d_mean); cudaFree(d_inv);
    cudaFree(d_gx); cudaFree(d_gw); cudaFree(d_gb);
}

void test_swiglu_grad(cudaStream_t stream) {
    constexpr int T = 4;
    constexpr int D = 24;
    constexpr float h = 1e-3f;

    auto gate = make_vec(T * D, 1.2f, 5);
    auto up = make_vec(T * D, 0.9f, 6);
    auto g_out = make_vec(T * D, 0.6f, 7);

    float *d_g = dev_upload(gate), *d_u = dev_upload(up), *d_go = dev_upload(g_out);
    float *d_out = nullptr, *d_gg = nullptr, *d_gu = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, T * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gg, T * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gu, T * D * sizeof(float)));

    auto eval_loss = [&](const std::vector<float>& vg, const std::vector<float>& vu) {
        CUDA_CHECK(cudaMemcpy(d_g, vg.data(), vg.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u, vu.data(), vu.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(duplex::cuda::launch_swiglu_fwd_f32(d_g, d_u, d_out, T, D, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return dot_vec(dev_download(d_out, T * D), g_out);
    };

    (void)eval_loss(gate, up);
    CUDA_CHECK(duplex::cuda::launch_swiglu_bwd_f32(d_go, d_g, d_u, d_gg, d_gu, T, D, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto ana_gg = dev_download(d_gg, T * D);
    const auto ana_gu = dev_download(d_gu, T * D);

    std::vector<float> num_gg(T * D), num_gu(T * D);
    for (size_t i = 0; i < gate.size(); ++i) {
        auto gp = gate; gp[i] += h;
        auto gm = gate; gm[i] -= h;
        num_gg[i] = (eval_loss(gp, up) - eval_loss(gm, up)) / (2.0f * h);
        auto up_p = up; up_p[i] += h;
        auto up_m = up; up_m[i] -= h;
        num_gu[i] = (eval_loss(gate, up_p) - eval_loss(gate, up_m)) / (2.0f * h);
    }

    check_grad_vec("swiglu.d_gate", ana_gg, num_gg, 2e-3f, 2e-3f);
    check_grad_vec("swiglu.d_up", ana_gu, num_gu, 2e-3f, 2e-3f);

    cudaFree(d_g); cudaFree(d_u); cudaFree(d_go);
    cudaFree(d_out); cudaFree(d_gg); cudaFree(d_gu);
}

void test_talker_cond_fusion_grad(cudaStream_t stream) {
    constexpr int T = 3;
    constexpr int D = 24;
    constexpr int V = 16;
    constexpr int Q = 3;
    constexpr int K = 5;
    constexpr float eps = 1e-5f;
    constexpr float h = 1e-3f;

    auto proj = make_vec(T * D, 0.7f, 11);
    auto emb_f = make_vec(V * D, 0.3f, 12);
    std::vector<uint16_t> emb_bf16(V * D);
    for (size_t i = 0; i < emb_f.size(); ++i) emb_bf16[i] = float_to_bf16(emb_f[i]);
    auto ac_emb = make_vec(Q * K * D, 0.4f, 13);
    auto ln0_w = make_vec(D, 0.2f, 14);
    for (float& v : ln0_w) v += 1.0f;
    auto ln0_b = make_vec(D, 0.1f, 15);
    auto g_out = make_vec(T * D, 0.5f, 16);

    const std::vector<int32_t> text_toks = {2, 7, 14};
    const std::vector<int32_t> prev_codes = {
        0, 2, 4,
        1, 2, -1,
        0, 3, 4
    };

    float *d_proj = dev_upload(proj), *d_ac = dev_upload(ac_emb);
    float *d_lw = dev_upload(ln0_w), *d_lb = dev_upload(ln0_b), *d_go = dev_upload(g_out);
    uint16_t* d_emb = dev_upload(emb_bf16);
    int32_t *d_tt = dev_upload(text_toks), *d_pc = dev_upload(prev_codes);
    float *d_pre = nullptr, *d_mean = nullptr, *d_inv = nullptr, *d_out = nullptr;
    float *d_gp = nullptr, *d_gac = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pre, T * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mean, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inv, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, T * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gp, T * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gac, Q * K * D * sizeof(float)));

    auto eval_loss = [&](const std::vector<float>& vp, const std::vector<float>& vac) {
        CUDA_CHECK(cudaMemcpy(d_proj, vp.data(), vp.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ac, vac.data(), vac.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(duplex::cuda::launch_talker_cond_fusion_ln0_fwd_f32(
            d_proj, d_emb, d_ac, d_tt, d_pc, V, Q, K, d_lw, d_lb,
            d_pre, d_mean, d_inv, d_out, T, D, eps, true, stream
        ));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return dot_vec(dev_download(d_out, T * D), g_out);
    };

    (void)eval_loss(proj, ac_emb);
    CUDA_CHECK(cudaMemset(d_gac, 0, Q * K * D * sizeof(float)));
    CUDA_CHECK(duplex::cuda::launch_talker_cond_fusion_ln0_bwd_f32(
        d_go, d_pc, Q, K, d_lw, d_pre, d_mean, d_inv, d_gp, d_gac, T, D, true, stream
    ));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto ana_gp = dev_download(d_gp, T * D);
    const auto ana_gac = dev_download(d_gac, Q * K * D);

    std::vector<float> num_gp(T * D), num_gac(Q * K * D);
    for (size_t i = 0; i < proj.size(); ++i) {
        auto pp = proj; pp[i] += h;
        auto pm = proj; pm[i] -= h;
        num_gp[i] = (eval_loss(pp, ac_emb) - eval_loss(pm, ac_emb)) / (2.0f * h);
    }
    for (size_t i = 0; i < ac_emb.size(); ++i) {
        auto ap = ac_emb; ap[i] += h;
        auto am = ac_emb; am[i] -= h;
        num_gac[i] = (eval_loss(proj, ap) - eval_loss(proj, am)) / (2.0f * h);
    }

    check_grad_vec("talker_cond.d_proj", ana_gp, num_gp, 2e-3f, 2e-3f);
    check_grad_vec("talker_cond.d_acoustic_emb", ana_gac, num_gac, 2e-3f, 2e-3f);

    cudaFree(d_proj); cudaFree(d_ac); cudaFree(d_lw); cudaFree(d_lb); cudaFree(d_go);
    cudaFree(d_emb); cudaFree(d_tt); cudaFree(d_pc);
    cudaFree(d_pre); cudaFree(d_mean); cudaFree(d_inv); cudaFree(d_out);
    cudaFree(d_gp); cudaFree(d_gac);
}

void test_add_code_emb_and_masked_ce_grad(cudaStream_t stream) {
    constexpr int T = 4;
    constexpr int D = 16;
    constexpr int Q = 2;
    constexpr int K = 12;
    constexpr float h = 1e-3f;

    // 1. AddCodeEmb
    auto state_in = make_vec(T * D, 0.5f, 21);
    auto code_emb = make_vec(Q * K * D, 0.3f, 22);
    auto g_out = make_vec(T * D, 0.6f, 23);
    const std::vector<int32_t> codes = {3, -1, 3, 9};

    float *d_in = dev_upload(state_in), *d_ce = dev_upload(code_emb), *d_go = dev_upload(g_out);
    int32_t* d_codes = dev_upload(codes);
    float *d_out = nullptr, *d_gce = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, T * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gce, Q * K * D * sizeof(float)));

    auto eval_emb_loss = [&](const std::vector<float>& vce) {
        CUDA_CHECK(cudaMemcpy(d_ce, vce.data(), vce.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(duplex::cuda::launch_add_code_emb_fwd_f32(d_in, d_ce, d_codes, 1, K, d_out, T, D, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return dot_vec(dev_download(d_out, T * D), g_out);
    };

    (void)eval_emb_loss(code_emb);
    CUDA_CHECK(cudaMemset(d_gce, 0, Q * K * D * sizeof(float)));
    CUDA_CHECK(duplex::cuda::launch_add_code_emb_bwd_f32(d_go, d_codes, 1, K, d_gce, T, D, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto ana_gce = dev_download(d_gce, Q * K * D);

    std::vector<float> num_gce(Q * K * D);
    for (size_t i = 0; i < code_emb.size(); ++i) {
        auto cp = code_emb; cp[i] += h;
        auto cm = code_emb; cm[i] -= h;
        num_gce[i] = (eval_emb_loss(cp) - eval_emb_loss(cm)) / (2.0f * h);
    }
    check_grad_vec("add_code_emb.d_code_emb", ana_gce, num_gce, 2e-3f, 2e-3f);

    cudaFree(d_in); cudaFree(d_ce); cudaFree(d_go); cudaFree(d_codes);
    cudaFree(d_out); cudaFree(d_gce);

    // 2. Masked Cross-Entropy
    auto logits = make_vec(T * K, 1.4f, 31);
    const std::vector<int32_t> targets = {2, -1, 7, 11};
    const float loss_scale = 1.0f / 3.0f;

    float* d_logits = dev_upload(logits);
    int32_t* d_tgt = dev_upload(targets);
    float *d_loss = nullptr, *d_glogits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_loss, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_glogits, T * K * sizeof(float)));

    auto eval_ce_loss = [&](const std::vector<float>& vl) {
        CUDA_CHECK(cudaMemcpy(d_logits, vl.data(), vl.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_loss, 0, sizeof(float)));
        CUDA_CHECK(duplex::cuda::launch_masked_ce_fwd_bwd_f32(
            d_logits, d_tgt, loss_scale, d_loss, d_glogits, T, K, stream
        ));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float host_loss = 0.0f;
        CUDA_CHECK(cudaMemcpy(&host_loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost));
        return host_loss;
    };

    const float base_loss = eval_ce_loss(logits);
    TEST_CHECK(std::isfinite(base_loss) && base_loss > 0.0f);
    const auto ana_gl = dev_download(d_glogits, T * K);
    // Verify masked frame t=1 has exact zero grad
    for (int k = 0; k < K; ++k) {
        TEST_CHECK(ana_gl[static_cast<size_t>(1 * K + k)] == 0.0f);
    }

    std::vector<float> num_gl(T * K);
    for (size_t i = 0; i < logits.size(); ++i) {
        auto lp = logits; lp[i] += h;
        auto lm = logits; lm[i] -= h;
        num_gl[i] = (eval_ce_loss(lp) - eval_ce_loss(lm)) / (2.0f * h);
    }
    check_grad_vec("masked_ce.d_logits", ana_gl, num_gl, 2e-3f, 2e-3f);

    cudaFree(d_logits); cudaFree(d_tgt); cudaFree(d_loss); cudaFree(d_glogits);
}

} // namespace

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    test_layernorm_grad(stream);
    test_swiglu_grad(stream);
    test_talker_cond_fusion_grad(stream);
    test_add_code_emb_and_masked_ce_grad(stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("[ALL PASS] Talker + Depth Head CUDA training ops GradCheck verified!\n");
    return 0;
}
