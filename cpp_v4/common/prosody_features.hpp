#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace v4 {

constexpr int kCtrlProsodyDim = 8;

struct ProsodyStreamState {
  float prev_log_rms = -2.0f;
  float trailing_silence_ms = 0.0f;
  float active_speech_ms = 0.0f;
  bool initialized = false;

  void reset() {
    prev_log_rms = -2.0f;
    trailing_silence_ms = 0.0f;
    active_speech_ms = 0.0f;
    initialized = false;
  }
};

namespace detail {

// Fast normalized autocorrelation pitch estimator over 80..400 Hz (lags 40..200 @ 16kHz).
// Returns f0 in Hz if voiced (peak norm autocorr >= 0.45 and RMS >= 0.012), else 0.0f.
inline float estimate_voiced_f0_16k(const float* pcm, size_t n) {
  if (!pcm || n < 320) return 0.0f;
  // Use central window up to 640 samples (40ms) for crisp pitch resolution & microsecond speed
  const size_t win = std::min<size_t>(n, 640);
  const float* x = pcm + (n - win) / 2;

  double mean = 0.0;
  for (size_t i = 0; i < win; ++i) mean += x[i];
  mean /= static_cast<double>(win);

  double energy = 0.0;
  for (size_t i = 0; i < win; ++i) {
    const double v = x[i] - mean;
    energy += v * v;
  }
  const double rms = std::sqrt(energy / static_cast<double>(win));
  if (rms < 0.012) return 0.0f;

  const size_t min_lag = 40;   // 400 Hz
  const size_t max_lag = std::min<size_t>(200, win / 2);  // 80 Hz
  if (max_lag <= min_lag) return 0.0f;

  // Coarse search step=2, then refine ±2 around best lag (super fast: ~80 lags * 400 samples = 32k ops!)
  double best_r = 0.0;
  size_t best_lag = 0;
  auto eval_lag = [&](size_t lag) -> double {
    const size_t m = win - lag;
    double num = 0.0, e1 = 0.0, e2 = 0.0;
    for (size_t i = 0; i < m; ++i) {
      const double a = x[i] - mean;
      const double b = x[i + lag] - mean;
      num += a * b;
      e1 += a * a;
      e2 += b * b;
    }
    const double den = std::sqrt(e1 * e2) + 1e-12;
    return num / den;
  };

  for (size_t lag = min_lag; lag <= max_lag; lag += 2) {
    const double r = eval_lag(lag);
    if (r > best_r) {
      best_r = r;
      best_lag = lag;
    }
  }
  if (best_lag > 0) {
    const size_t lo = (best_lag > min_lag + 1) ? (best_lag - 1) : min_lag;
    const size_t hi = std::min(max_lag, best_lag + 1);
    for (size_t lag = lo; lag <= hi; ++lag) {
      const double r = eval_lag(lag);
      if (r > best_r) {
        best_r = r;
        best_lag = lag;
      }
    }
  }
  if (best_r < 0.45 || best_lag == 0) return 0.0f;
  return 16000.0f / static_cast<float>(best_lag);
}

inline float clampf(float v, float lo, float hi) {
  return std::max(lo, std::min(hi, v));
}

}  // namespace detail

// Computes 8 causal, bit-exact normalized acoustic prosody features for one step window (e.g. 360ms = 5760 @ 16kHz).
// Shared verbatim between offline `duplex_extract_ctrl` and online `DualStateDuplexEngine`!
inline std::array<float, kCtrlProsodyDim> compute_step_prosody_8d(
    const float* pcm_16k,
    size_t n_samples,
    ProsodyStreamState& st) {
  std::array<float, kCtrlProsodyDim> f{};
  if (!pcm_16k || n_samples == 0) {
    f[0] = -2.0f;
    f[3] = detail::clampf(std::log1p(st.trailing_silence_ms / 150.0f), 0.0f, 3.0f);
    return f;
  }

  // 1. Overall RMS & Zero-Crossing Rate
  double e_sum = 0.0;
  size_t zc = 0;
  for (size_t i = 0; i < n_samples; ++i) {
    const double v = pcm_16k[i];
    e_sum += v * v;
    if (i > 0 && ((pcm_16k[i - 1] >= 0.0f) != (pcm_16k[i] >= 0.0f))) ++zc;
  }
  const float rms = static_cast<float>(std::sqrt(e_sum / static_cast<double>(n_samples)));
  const float log_rms = detail::clampf((std::log10(rms + 1e-5f) + 3.0f) / 1.5f, -2.0f, 2.0f);
  const float delta_rms = st.initialized ? detail::clampf(log_rms - st.prev_log_rms, -2.0f, 2.0f) : 0.0f;
  st.prev_log_rms = log_rms;
  st.initialized = true;

  // 2. 20ms (320-sample) subframe VAD dynamics -> active_ratio, trailing_silence_ms, active_speech_ms
  constexpr size_t kSub = 320;  // 20ms @ 16kHz
  constexpr float kSubRmsThresh = 0.015f;
  size_t n_sub = 0;
  size_t n_act = 0;
  for (size_t pos = 0; pos < n_samples; pos += kSub) {
    const size_t len = std::min(kSub, n_samples - pos);
    double se = 0.0;
    for (size_t j = 0; j < len; ++j) se += double(pcm_16k[pos + j]) * pcm_16k[pos + j];
    const float srms = static_cast<float>(std::sqrt(se / static_cast<double>(len)));
    const float sub_ms = 1000.0f * static_cast<float>(len) / 16000.0f;
    ++n_sub;
    if (srms >= kSubRmsThresh) {
      ++n_act;
      st.active_speech_ms = std::min(15000.0f, st.active_speech_ms + sub_ms);
      st.trailing_silence_ms = 0.0f;
    } else {
      st.trailing_silence_ms = std::min(15000.0f, st.trailing_silence_ms + sub_ms);
      if (st.trailing_silence_ms >= 360.0f) {
        st.active_speech_ms = 0.0f;
      }
    }
  }
  const float active_ratio = (n_sub > 0) ? (static_cast<float>(n_act) / static_cast<float>(n_sub)) : 0.0f;
  const float sil_feat = detail::clampf(std::log1p(st.trailing_silence_ms / 150.0f), 0.0f, 3.0f);
  const float spk_feat = detail::clampf(std::log1p(st.active_speech_ms / 300.0f), 0.0f, 3.0f);
  const float zcr = static_cast<float>(zc) / static_cast<float>(std::max<size_t>(1, n_samples - 1));
  const float zcr_feat = detail::clampf((zcr - 0.08f) / 0.06f, -2.0f, 2.0f);

  // 3. First-half & second-half voiced pitch F0 -> mean log-F0 + prosodic pitch slope!
  const size_t half = n_samples / 2;
  const float f0_a = detail::estimate_voiced_f0_16k(pcm_16k, half);
  const float f0_b = detail::estimate_voiced_f0_16k(pcm_16k + half, n_samples - half);
  float f0_mean_feat = 0.0f;
  float f0_slope_feat = 0.0f;
  if (f0_a > 0.0f && f0_b > 0.0f) {
    const float f0_avg = 0.5f * (f0_a + f0_b);
    f0_mean_feat = detail::clampf(std::log2(f0_avg / 160.0f), -2.0f, 2.0f);
    f0_slope_feat = detail::clampf(std::log2(f0_b / f0_a) * 3.0f, -2.0f, 2.0f);
  } else if (f0_a > 0.0f) {
    f0_mean_feat = detail::clampf(std::log2(f0_a / 160.0f), -2.0f, 2.0f);
    f0_slope_feat = -0.35f;  // voiced->unvoiced trailing off
  } else if (f0_b > 0.0f) {
    f0_mean_feat = detail::clampf(std::log2(f0_b / 160.0f), -2.0f, 2.0f);
    f0_slope_feat = +0.35f;  // unvoiced->voiced onset
  }

  f[0] = log_rms;
  f[1] = delta_rms;
  f[2] = active_ratio;
  f[3] = sil_feat;
  f[4] = spk_feat;
  f[5] = zcr_feat;
  f[6] = f0_mean_feat;
  f[7] = f0_slope_feat;
  return f;
}

}  // namespace v4
