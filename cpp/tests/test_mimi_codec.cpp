#include "duplex/mimi_codec.hpp"
#include "duplex/types.hpp"
#include "duplex/wav_io.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <set>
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

void test_wav_and_resampler() {
    const std::filesystem::path tmp_wav =
        std::filesystem::temp_directory_path() / "rwkv_duplex_wav_io_test.wav";
    constexpr int kSr = 24000;
    constexpr int kN = 1920 * 3;
    std::vector<float> orig(kN);
    for (int i = 0; i < kN; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(kSr);
        orig[static_cast<size_t>(i)] =
            0.4f * static_cast<float>(std::sin(2.0 * 3.141592653589793 * 330.0 * t)) +
            0.2f * static_cast<float>(std::sin(2.0 * 3.141592653589793 * 660.0 * t));
    }
    duplex::write_wav_pcm16(tmp_wav.string(), orig.data(), orig.size(), kSr);
    const auto loaded = duplex::read_wav_file(tmp_wav.string(), true);
    TEST_CHECK(loaded.sample_rate == kSr);
    TEST_CHECK(loaded.num_channels == 1);
    TEST_CHECK(loaded.samples.size() == orig.size());
    float max_err = 0.0f;
    for (size_t i = 0; i < orig.size(); ++i) {
        max_err = std::max(max_err, std::fabs(orig[i] - loaded.samples[i]));
    }
    TEST_CHECK(max_err < 1e-4f);

    const auto pcm_16k = duplex::resample_linear(orig.data(), 1920, 24000, 16000);
    TEST_CHECK(pcm_16k.size() == 1280);
    const auto pcm_24k_back = duplex::resample_linear(pcm_16k.data(), 1280, 16000, 24000);
    TEST_CHECK(pcm_24k_back.size() == 1920);

    std::filesystem::remove(tmp_wav);
    std::printf("[Pass] WAV PCM16 read/write & 16k<->24k resampler verified (max_err=%.6f)\n", max_err);
}

double compute_rms(const float* x, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    return std::sqrt(s / static_cast<double>(std::max<size_t>(1, n)));
}

double best_lag_correlation(const std::vector<float>& ref, const std::vector<float>& rec, int max_lag, int& best_lag_out) {
    const int N = static_cast<int>(std::min(ref.size(), rec.size()));
    const int start = std::min(N / 4, 1920 * 4);
    const int len = N - start - max_lag;
    double best_corr = -1.0;
    best_lag_out = 0;
    for (int lag = 0; lag <= max_lag; lag += 4) {
        double dot = 0.0, nr = 0.0, nc = 0.0;
        for (int i = 0; i < len; ++i) {
            const double a = ref[static_cast<size_t>(start + i)];
            const double b = rec[static_cast<size_t>(start + i + lag)];
            dot += a * b;
            nr += a * a;
            nc += b * b;
        }
        const double corr = (nr > 0.0 && nc > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(nc))) : 0.0;
        if (corr > best_corr) {
            best_corr = corr;
            best_lag_out = lag;
        }
    }
    return best_corr;
}

} // namespace

int main(int argc, char** argv) {
    test_wav_and_resampler();

    std::string mimi_path = "models/mimi/model.safetensors";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--mimi") mimi_path = argv[++i];
    }
    if (!std::filesystem::exists(mimi_path)) {
        // Also check parent directory when CTest runs from build/
        const std::string alt = "../models/mimi/model.safetensors";
        if (std::filesystem::exists(alt)) {
            mimi_path = alt;
        } else {
            std::printf("[Skip] Real Mimi weights not found at %s (WAV/resampler test passed)\n",
                        mimi_path.c_str());
            return 0;
        }
    }

    auto t_load0 = std::chrono::steady_clock::now();
    auto codec = std::make_shared<duplex::MimiCodec>(mimi_path);
    auto t_load1 = std::chrono::steady_clock::now();
    std::printf("[MimiCodec] Loaded real weights %s in %.2f s\n",
                mimi_path.c_str(), std::chrono::duration<double>(t_load1 - t_load0).count());

    cudaStream_t stream = nullptr;
    TEST_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);

    __half* d_feat_512 = nullptr;
    TEST_CHECK(cudaMalloc(&d_feat_512, duplex::MimiCodec::kLatentDim * sizeof(__half)) == cudaSuccess);

    constexpr int kFrames = 25; // 2.0 seconds @ 12.5 Hz
    std::vector<float> orig_pcm(static_cast<size_t>(kFrames) * duplex::MimiCodec::kFrameSamples);
    for (size_t i = 0; i < orig_pcm.size(); ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(duplex::MimiCodec::kSampleRate);
        // Speech-like modulated harmonic formant signal
        const double f0 = 165.0 + 25.0 * std::sin(2.0 * 3.141592653589793 * 2.2 * t);
        const double env = 0.55 + 0.35 * std::sin(2.0 * 3.141592653589793 * 3.1 * t);
        const double w =
            0.50 * std::sin(2.0 * 3.141592653589793 * f0 * t) +
            0.30 * std::sin(2.0 * 3.141592653589793 * 2.0 * f0 * t) +
            0.20 * std::sin(2.0 * 3.141592653589793 * 3.0 * f0 * t);
        orig_pcm[i] = static_cast<float>(0.45 * env * w);
    }

    std::vector<float> recon_pcm(orig_pcm.size(), 0.0f);
    std::set<int32_t> unique_c0;
    std::vector<__half> h_feat(duplex::MimiCodec::kLatentDim);

    double enc_ms_sum = 0.0;
    double dec_ms_sum = 0.0;

    duplex::MimiAcousticDecoder acoustic_dec(codec, stream);
    for (int f = 0; f < kFrames; ++f) {
        const float* in_ptr = orig_pcm.data() + static_cast<size_t>(f) * duplex::MimiCodec::kFrameSamples;
        float* out_ptr = recon_pcm.data() + static_cast<size_t>(f) * duplex::MimiCodec::kFrameSamples;
        std::array<int32_t, duplex::kMimiNumCodebooks> codes{};

        const auto te0 = std::chrono::steady_clock::now();
        codec->encode_frame_24k(in_ptr, d_feat_512, &codes, stream);
        const auto te1 = std::chrono::steady_clock::now();

        const auto td0 = std::chrono::steady_clock::now();
        acoustic_dec.decode_frame(codes, out_ptr);
        const auto td1 = std::chrono::steady_clock::now();

        if (f >= 2) {
            enc_ms_sum += std::chrono::duration<double, std::milli>(te1 - te0).count();
            dec_ms_sum += std::chrono::duration<double, std::milli>(td1 - td0).count();
        }
        unique_c0.insert(codes[0]);
        for (int q = 0; q < duplex::kMimiNumCodebooks; ++q) {
            TEST_CHECK(codes[static_cast<size_t>(q)] >= 0 &&
                       codes[static_cast<size_t>(q)] < duplex::kMimiCodebookSize);
        }

        TEST_CHECK(cudaMemcpy(h_feat.data(), d_feat_512, h_feat.size() * sizeof(__half),
                              cudaMemcpyDeviceToHost) == cudaSuccess);
        bool any_nz = false;
        for (__half hv : h_feat) {
            const float fv = __half2float(hv);
            TEST_CHECK(std::isfinite(fv));
            if (std::fabs(fv) > 1e-4f) any_nz = true;
        }
        TEST_CHECK(any_nz);
    }

    for (float s : recon_pcm) {
        TEST_CHECK(std::isfinite(s));
    }

    const double orig_rms = compute_rms(orig_pcm.data() + 1920 * 4, orig_pcm.size() - 1920 * 4);
    const double recon_rms = compute_rms(recon_pcm.data() + 1920 * 4, recon_pcm.size() - 1920 * 4);
    int best_lag = 0;
    const double best_corr = best_lag_correlation(orig_pcm, recon_pcm, 2400, best_lag);
    const double avg_enc_ms = enc_ms_sum / static_cast<double>(kFrames - 2);
    const double avg_dec_ms = dec_ms_sum / static_cast<double>(kFrames - 2);

    std::printf(
        "[MimiCodec RoundTrip] frames=%d enc=%.2f ms/f dec=%.2f ms/f total=%.2f ms/f (budget=80ms) "
        "unique_c0=%zu orig_rms=%.4f recon_rms=%.4f best_corr=%.4f@lag=%d\n",
        kFrames, avg_enc_ms, avg_dec_ms, avg_enc_ms + avg_dec_ms,
        unique_c0.size(), orig_rms, recon_rms, best_corr, best_lag
    );

    TEST_CHECK(unique_c0.size() >= 2);
    TEST_CHECK(recon_rms > orig_rms * 0.25 && recon_rms < orig_rms * 2.5);
    TEST_CHECK(best_corr > 0.5);
    TEST_CHECK(avg_enc_ms + avg_dec_ms < 40.0);

    // Also test MimiPerceptionEncoder (16 kHz -> 24 kHz -> 512-dim GPU FP16 latent)
    {
        duplex::MimiPerceptionEncoder perc(codec, nullptr);
        TEST_CHECK(perc.embed_dim() == duplex::MimiCodec::kLatentDim);
        perc.reset_cache();
        std::vector<float> pcm_16k(duplex::kInputFrameSamples, 0.1f);
        perc.step(pcm_16k.data(), d_feat_512, nullptr, stream);
        TEST_CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        TEST_CHECK(cudaMemcpy(h_feat.data(), d_feat_512, h_feat.size() * sizeof(__half),
                              cudaMemcpyDeviceToHost) == cudaSuccess);
        for (__half hv : h_feat) TEST_CHECK(std::isfinite(__half2float(hv)));
        std::printf("[Pass] MimiPerceptionEncoder 16kHz -> 12.5Hz GPU latent verified\n");
    }

    cudaFree(d_feat_512);
    cudaStreamDestroy(stream);
    std::printf("[ALL PASS] Real Kyutai Mimi pure C++/CUDA 12.5Hz Codec verified!\n");
    return 0;
}
