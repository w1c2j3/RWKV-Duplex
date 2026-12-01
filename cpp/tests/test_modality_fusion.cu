#include "modality_fusion.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t err__ = (expr);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(err__));                                   \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

float deterministic_val(size_t idx, float scale) {
    return scale * std::sin(static_cast<float>(idx) * 0.0173f + 0.3f);
}

void test_modality_fusion_case(
    int32_t dim,
    float gamma_tool,
    bool apply_ln0,
    bool run_bench
) {
    constexpr int32_t kVocab = 256;
    constexpr int32_t kPrevText = 42;
    constexpr int32_t kPrevTool = 177;
    constexpr float kAlpha = 1.0f;
    constexpr float kBeta = 1.0f;
    constexpr float kEps = 1e-5f;

    std::vector<__half> h_audio(static_cast<size_t>(dim));
    std::vector<__half> h_emb(static_cast<size_t>(kVocab) * static_cast<size_t>(dim));
    std::vector<__half> h_ln_w(static_cast<size_t>(dim));
    std::vector<__half> h_ln_b(static_cast<size_t>(dim));
    std::vector<__half> h_out(static_cast<size_t>(dim));

    for (int32_t i = 0; i < dim; ++i) {
        h_audio[static_cast<size_t>(i)] = __float2half(deterministic_val(i + 1, 0.8f));
        h_ln_w[static_cast<size_t>(i)] = __float2half(1.0f + 0.1f * std::cos(static_cast<float>(i)));
        h_ln_b[static_cast<size_t>(i)] = __float2half(0.05f * std::sin(static_cast<float>(i)));
    }
    for (int32_t r = 0; r < kVocab; ++r) {
        for (int32_t c = 0; c < dim; ++c) {
            h_emb[static_cast<size_t>(r) * static_cast<size_t>(dim) + static_cast<size_t>(c)] =
                __float2half(deterministic_val(static_cast<size_t>(r) * 13 + c, 0.5f));
        }
    }

    // Double-precision CPU reference using exact FP16-quantized inputs
    std::vector<double> u(static_cast<size_t>(dim), 0.0);
    double sum = 0.0;
    double sq_sum = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
        double v = static_cast<double>(kAlpha) * static_cast<double>(__half2float(h_audio[i])) +
                   static_cast<double>(kBeta) * static_cast<double>(__half2float(
                       h_emb[static_cast<size_t>(kPrevText) * dim + i]));
        if (gamma_tool != 0.0f) {
            v += static_cast<double>(gamma_tool) * static_cast<double>(__half2float(
                     h_emb[static_cast<size_t>(kPrevTool) * dim + i]));
        }
        u[static_cast<size_t>(i)] = v;
        sum += v;
        sq_sum += v * v;
    }

    const double mean = sum / static_cast<double>(dim);
    const double var = std::max(0.0, (sq_sum / static_cast<double>(dim)) - (mean * mean));
    const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(kEps));

    std::vector<float> ref(static_cast<size_t>(dim));
    for (int32_t i = 0; i < dim; ++i) {
        if (apply_ln0) {
            const double norm = (u[i] - mean) * inv_std;
            const double w = static_cast<double>(__half2float(h_ln_w[i]));
            const double b = static_cast<double>(__half2float(h_ln_b[i]));
            ref[static_cast<size_t>(i)] = static_cast<float>(norm * w + b);
        } else {
            ref[static_cast<size_t>(i)] = static_cast<float>(u[i]);
        }
    }

    __half *d_audio = nullptr, *d_emb = nullptr, *d_ln_w = nullptr, *d_ln_b = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_audio, static_cast<size_t>(dim) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_emb, h_emb.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ln_w, static_cast<size_t>(dim) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ln_b, static_cast<size_t>(dim) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(dim) * sizeof(__half)));

    CUDA_CHECK(cudaMemcpy(d_audio, h_audio.data(), static_cast<size_t>(dim) * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln_w, h_ln_w.data(), static_cast<size_t>(dim) * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln_b, h_ln_b.data(), static_cast<size_t>(dim) * sizeof(__half), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    CUDA_CHECK(duplex::cuda::launch_modality_fusion_ln0(
        d_audio, d_emb, kPrevText, kPrevTool, kVocab,
        kAlpha, kBeta, gamma_tool, d_ln_w, d_ln_b, d_out, dim, kEps, apply_ln0, stream
    ));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, static_cast<size_t>(dim) * sizeof(__half), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
        const float got = __half2float(h_out[static_cast<size_t>(i)]);
        const float err = std::fabs(got - ref[static_cast<size_t>(i)]);
        if (err > max_err) max_err = err;
    }

    std::printf("[ModalityFusion] dim=%d gamma=%.2f apply_ln0=%d max_abs_err=%.6f\n",
                dim, gamma_tool, apply_ln0 ? 1 : 0, max_err);
    if (max_err >= 2e-3f) {
        std::fprintf(stderr, "FAIL: max_abs_err %.6f >= 2e-3\n", max_err);
        std::exit(1);
    }

    if (run_bench) {
        constexpr int kWarmup = 50;
        constexpr int kIters = 1000;
        for (int i = 0; i < kWarmup; ++i) {
            CUDA_CHECK(duplex::cuda::launch_modality_fusion_ln0(
                d_audio, d_emb, kPrevText, kPrevTool, kVocab,
                kAlpha, kBeta, gamma_tool, d_ln_w, d_ln_b, d_out, dim, kEps, apply_ln0, stream
            ));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        for (int i = 0; i < kIters; ++i) {
            CUDA_CHECK(duplex::cuda::launch_modality_fusion_ln0(
                d_audio, d_emb, kPrevText, kPrevTool, kVocab,
                kAlpha, kBeta, gamma_tool, d_ln_w, d_ln_b, d_out, dim, kEps, apply_ln0, stream
            ));
        }
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev_start, ev_stop));
        const double avg_us = (static_cast<double>(total_ms) * 1000.0) / kIters;
        std::printf("[Benchmark] launch_modality_fusion_ln0 dim=%d avg_latency=%.3f us\n",
                    dim, avg_us);
        CUDA_CHECK(cudaEventDestroy(ev_start));
        CUDA_CHECK(cudaEventDestroy(ev_stop));
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_audio));
    CUDA_CHECK(cudaFree(d_emb));
    CUDA_CHECK(cudaFree(d_ln_w));
    CUDA_CHECK(cudaFree(d_ln_b));
    CUDA_CHECK(cudaFree(d_out));
}

void test_talker_cond_fusion() {
    constexpr int32_t kDim = 1024;
    constexpr int32_t kVocab = 128;
    constexpr int32_t kQ = 8;
    constexpr int32_t kCodebookSize = 2048;
    constexpr int32_t kTextTok = 55;
    constexpr float kEps = 1e-5f;

    std::vector<int32_t> h_codes = {12, 519, 1024, 77, 2047, 0, 999, 314};
    std::vector<__half> h_proj(kDim);
    std::vector<__half> h_text_emb(static_cast<size_t>(kVocab) * kDim);
    std::vector<__half> h_ac_emb(static_cast<size_t>(kQ) * kCodebookSize * kDim);
    std::vector<__half> h_ln_w(kDim);
    std::vector<__half> h_ln_b(kDim);
    std::vector<__half> h_out(kDim);

    for (int32_t i = 0; i < kDim; ++i) {
        h_proj[i] = __float2half(deterministic_val(i + 7, 0.4f));
        h_ln_w[i] = __float2half(1.0f + 0.05f * std::sin(static_cast<float>(i)));
        h_ln_b[i] = __float2half(0.02f * std::cos(static_cast<float>(i)));
    }
    for (size_t i = 0; i < h_text_emb.size(); ++i) {
        h_text_emb[i] = __float2half(deterministic_val(i, 0.2f));
    }
    for (int32_t q = 0; q < kQ; ++q) {
        const size_t row = static_cast<size_t>(q) * kCodebookSize + static_cast<size_t>(h_codes[q]);
        for (int32_t i = 0; i < kDim; ++i) {
            h_ac_emb[row * kDim + i] = __float2half(deterministic_val(row + i, 0.15f));
        }
    }

    std::vector<double> u(kDim, 0.0);
    double sum = 0.0, sq_sum = 0.0;
    for (int32_t i = 0; i < kDim; ++i) {
        double v = static_cast<double>(__half2float(h_proj[i])) +
                   static_cast<double>(__half2float(h_text_emb[static_cast<size_t>(kTextTok) * kDim + i]));
        for (int32_t q = 0; q < kQ; ++q) {
            const size_t row = static_cast<size_t>(q) * kCodebookSize + static_cast<size_t>(h_codes[q]);
            v += static_cast<double>(__half2float(h_ac_emb[row * kDim + i]));
        }
        u[i] = v;
        sum += v;
        sq_sum += v * v;
    }
    const double mean = sum / kDim;
    const double var = std::max(0.0, (sq_sum / kDim) - mean * mean);
    const double inv_std = 1.0 / std::sqrt(var + kEps);

    std::vector<float> ref(kDim);
    for (int32_t i = 0; i < kDim; ++i) {
        const double norm = (u[i] - mean) * inv_std;
        ref[i] = static_cast<float>(
            norm * static_cast<double>(__half2float(h_ln_w[i])) +
            static_cast<double>(__half2float(h_ln_b[i]))
        );
    }

    __half *d_proj = nullptr, *d_text_emb = nullptr, *d_ac_emb = nullptr, *d_w = nullptr, *d_b = nullptr, *d_out = nullptr;
    int32_t* d_codes = nullptr;
    CUDA_CHECK(cudaMalloc(&d_proj, kDim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_text_emb, h_text_emb.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ac_emb, h_ac_emb.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w, kDim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b, kDim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, kDim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_codes, kQ * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), kDim * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_text_emb, h_text_emb.data(), h_text_emb.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ac_emb, h_ac_emb.data(), h_ac_emb.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_ln_w.data(), kDim * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_ln_b.data(), kDim * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_codes, h_codes.data(), kQ * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    CUDA_CHECK(duplex::cuda::launch_talker_cond_fusion(
        d_proj, d_text_emb, kTextTok, kVocab,
        d_ac_emb, d_codes, kQ, kCodebookSize,
        d_w, d_b, d_out, kDim, kEps, true, stream
    ));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, kDim * sizeof(__half), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int32_t i = 0; i < kDim; ++i) {
        const float err = std::fabs(__half2float(h_out[i]) - ref[i]);
        if (err > max_err) max_err = err;
    }
    std::printf("[TalkerCondFusion] dim=%d Q=%d max_abs_err=%.6f\n", kDim, kQ, max_err);
    if (max_err >= 2e-3f) {
        std::fprintf(stderr, "FAIL: TalkerCondFusion max_abs_err %.6f >= 2e-3\n", max_err);
        std::exit(1);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_proj));
    CUDA_CHECK(cudaFree(d_text_emb));
    CUDA_CHECK(cudaFree(d_ac_emb));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_codes));
}

} // namespace

int main() {
    test_modality_fusion_case(2560, 0.5f, true, true);
    test_modality_fusion_case(2560, 0.0f, true, false);
    test_modality_fusion_case(2560, 0.5f, false, false);
    test_modality_fusion_case(4096, 0.5f, true, true);
    test_modality_fusion_case(1539, 0.5f, true, false);
    test_talker_cond_fusion();
    std::printf("ALL MODALITY FUSION CUDA TESTS PASSED\n");
    return 0;
}
