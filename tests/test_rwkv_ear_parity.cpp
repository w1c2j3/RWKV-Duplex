#include "audio/rwkv_ear_ops.hpp"
#include "audio/sensevoice_hip.hpp"

#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

using rwkv_bf16_training::DeviceBuffer;
using rwkv_bf16_training::gpu_check;

inline float bf16_u16_to_f32(uint16_t bits) {
  bf16 b{};
  std::memcpy(&b, &bits, sizeof(b));
  return to_float(b);
}

inline uint16_t f32_to_bf16_u16(float v) {
  const bf16 b = to_bf16(v);
  uint16_t bits = 0;
  std::memcpy(&bits, &b, sizeof(bits));
  return bits;
}

inline float round_via_bf16(float v) {
  return bf16_u16_to_f32(f32_to_bf16_u16(v));
}

struct ParityStats {
  double max_abs_diff = 0.0;
  double mean_abs_diff = 0.0;
  double cosine_sim = 1.0;
  size_t count = 0;
};

ParityStats compare_f32_vs_bf16(const float* ref, const uint16_t* got_bf16, size_t n) {
  ParityStats st{};
  st.count = n;
  if (n == 0) return st;

  double dot = 0.0;
  double norm_r = 0.0;
  double norm_g = 0.0;
  double sum_diff = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double g = static_cast<double>(bf16_u16_to_f32(got_bf16[i]));
    const double d = std::abs(r - g);
    if (d > st.max_abs_diff) st.max_abs_diff = d;
    sum_diff += d;
    dot += r * g;
    norm_r += r * r;
    norm_g += g * g;
  }
  st.mean_abs_diff = sum_diff / static_cast<double>(n);
  const double denom = std::sqrt(std::max(norm_r, 1e-30)) * std::sqrt(std::max(norm_g, 1e-30));
  st.cosine_sim = dot / denom;
  return st;
}

void assert_parity(const char* label,
                   const ParityStats& st,
                   double max_abs_tol = 5.0e-3,
                   double min_cos_tol = 0.9999) {
  std::printf("  [parity] %-44s | n=%6zu | max_abs=%.6f | mean_abs=%.6f | cos=%.7f\n",
              label, st.count, st.max_abs_diff, st.mean_abs_diff, st.cosine_sim);
  if (!std::isfinite(st.max_abs_diff) || !std::isfinite(st.cosine_sim) ||
      st.max_abs_diff >= max_abs_tol || st.cosine_sim <= min_cos_tol) {
    std::fprintf(stderr,
                 "FAIL: %s exceeded parity gate (max_abs=%.6f vs %.6f, cos=%.7f vs %.7f)\n",
                 label, st.max_abs_diff, max_abs_tol, st.cosine_sim, min_cos_tol);
    std::exit(1);
  }
}

// ---------------------------------------------------------------------------
// Zero-dependency Safetensors Writer (F32 & BF16)
// ---------------------------------------------------------------------------

class SafeTensorsBuilder {
 public:
  void add_f32(const std::string& name,
               const std::vector<int64_t>& shape,
               const std::vector<float>& vals) {
    check_numel(name, shape, vals.size());
    Entry e;
    e.name = name;
    e.dtype = "F32";
    e.shape = shape;
    e.bytes.resize(vals.size() * sizeof(float));
    if (!vals.empty()) {
      std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
    }
    entries_.push_back(std::move(e));
  }

  void add_bf16_from_f32(const std::string& name,
                         const std::vector<int64_t>& shape,
                         const std::vector<float>& vals) {
    check_numel(name, shape, vals.size());
    Entry e;
    e.name = name;
    e.dtype = "BF16";
    e.shape = shape;
    e.bytes.resize(vals.size() * sizeof(uint16_t));
    for (size_t i = 0; i < vals.size(); ++i) {
      const uint16_t u = f32_to_bf16_u16(vals[i]);
      std::memcpy(e.bytes.data() + i * sizeof(uint16_t), &u, sizeof(uint16_t));
    }
    entries_.push_back(std::move(e));
  }

  void write_to(const std::string& out_path) const {
    uint64_t offset = 0;
    std::ostringstream js;
    js << "{";
    for (size_t idx = 0; idx < entries_.size(); ++idx) {
      const auto& e = entries_[idx];
      if (idx > 0) js << ",";
      const uint64_t begin = offset;
      const uint64_t end = begin + static_cast<uint64_t>(e.bytes.size());
      offset = end;
      js << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
      for (size_t d = 0; d < e.shape.size(); ++d) {
        if (d > 0) js << ",";
        js << e.shape[d];
      }
      js << "],\"data_offsets\":[" << begin << "," << end << "]}";
    }
    js << "}";
    std::string hdr = js.str();
    while ((hdr.size() % 8ULL) != 0ULL) hdr.push_back(' ');

    std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot write safetensors: " + out_path);
    const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
    f.write(reinterpret_cast<const char*>(&hdr_len), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries_) {
      if (!e.bytes.empty()) {
        f.write(reinterpret_cast<const char*>(e.bytes.data()),
                static_cast<std::streamsize>(e.bytes.size()));
      }
    }
    if (!f) throw std::runtime_error("Failed writing safetensors payload: " + out_path);
  }

 private:
  struct Entry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
  };
  std::vector<Entry> entries_;

  static void check_numel(const std::string& name,
                          const std::vector<int64_t>& shape,
                          size_t actual) {
    size_t prod = 1;
    for (int64_t d : shape) prod *= static_cast<size_t>(d);
    if (prod != actual) {
      throw std::runtime_error("SafeTensorsBuilder numel mismatch for " + name);
    }
  }
};

// ---------------------------------------------------------------------------
// Exact FP32 CPU Reference for `rwkv7_causal_ear_v1`
// ---------------------------------------------------------------------------

struct CpuEarBlock {
  int rank_w = 64;
  int rank_a = 64;
  int rank_g = 128;
  int rank_v = 32;
  int d_ffn = 3072;

  std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;
  std::vector<float> x_r, x_w, x_k, x_v, x_a, x_g;
  std::vector<float> w0, a0, v0;
  std::vector<float> w1, w2;  // [C, 64], [64, C] (exact BF16->FP32 values from safetensors)
  std::vector<float> a1, a2;  // [C, 64], [64, C]
  std::vector<float> g1, g2;  // [C, 128], [128, C]
  std::vector<float> v1, v2;  // [C, 32], [32, C] (l >= 1)
  std::vector<float> k_k, k_a, r_k;
  std::vector<float> receptance_w, key_w, value_w, output_w;  // [C, C] ([out, in])
  std::vector<float> ln_x_w, ln_x_b;
  std::vector<float> ffn_x_k;
  std::vector<float> ffn_key_w;  // [3072, C]
  std::vector<float> ffn_val_w;  // [C, 3072]
};

struct CpuEarModel {
  int n_layers = 12;
  int C = 768;
  int H = 12;
  int N = 64;

  std::vector<float> stem_fc1_w, stem_fc1_b;  // [C, 1680], [C]
  std::vector<float> stem_fc2_w, stem_fc2_b;  // [C, C], [C]
  std::vector<float> ln0_w, ln0_b;            // [C]

  std::vector<CpuEarBlock> blocks;

  std::vector<float> ln_out_w, ln_out_b;                // [C]
  std::vector<float> head_acoustic_w, head_acoustic_b;  // [512, C], [512]
  std::vector<float> head_prefix_w, head_prefix_b;      // [1024, C], [1024]

  bool has_ctc = false;
  int ctc_vocab = 0;
  std::vector<float> ctc_w, ctc_b;  // [V, 512], [V]
};

// Loads exact weights stored in the `.safetensors` file (converting BF16 weights to exact FP32).
CpuEarModel load_cpu_ear_from_safetensors(const std::string& st_path) {
  v4::SafeTensorsReader st(st_path);
  const auto arch = st.load_f32("ear.arch_version");
  CpuEarModel m;
  m.n_layers = static_cast<int>(std::lround(arch[1]));
  m.C = static_cast<int>(std::lround(arch[2]));
  m.N = static_cast<int>(std::lround(arch[3]));
  m.H = m.C / m.N;

  m.stem_fc1_w = st.load_f32("stem.fc1.weight");
  m.stem_fc1_b = st.load_f32("stem.fc1.bias");
  m.stem_fc2_w = st.load_f32("stem.fc2.weight");
  m.stem_fc2_b = st.load_f32("stem.fc2.bias");
  m.ln0_w = st.load_f32("blocks.0.ln0.weight");
  m.ln0_b = st.load_f32("blocks.0.ln0.bias");

  m.blocks.resize(static_cast<size_t>(m.n_layers));
  for (int l = 0; l < m.n_layers; ++l) {
    auto& b = m.blocks[static_cast<size_t>(l)];
    const std::string p = "blocks." + std::to_string(l) + ".";
    b.ln1_w = st.load_f32(p + "ln1.weight");
    b.ln1_b = st.load_f32(p + "ln1.bias");
    b.ln2_w = st.load_f32(p + "ln2.weight");
    b.ln2_b = st.load_f32(p + "ln2.bias");

    b.x_r = st.load_f32(p + "att.x_r");
    b.x_w = st.load_f32(p + "att.x_w");
    b.x_k = st.load_f32(p + "att.x_k");
    b.x_v = st.load_f32(p + "att.x_v");
    b.x_a = st.load_f32(p + "att.x_a");
    b.x_g = st.load_f32(p + "att.x_g");

    b.w0 = st.load_f32(p + "att.w0");
    b.a0 = st.load_f32(p + "att.a0");
    b.rank_w = static_cast<int>(st.shape_of(p + "att.w1")[1]);
    b.rank_a = static_cast<int>(st.shape_of(p + "att.a1")[1]);
    b.rank_g = static_cast<int>(st.shape_of(p + "att.g1")[1]);
    b.w1 = st.load_f32(p + "att.w1");
    b.w2 = st.load_f32(p + "att.w2");
    b.a1 = st.load_f32(p + "att.a1");
    b.a2 = st.load_f32(p + "att.a2");
    b.g1 = st.load_f32(p + "att.g1");
    b.g2 = st.load_f32(p + "att.g2");
    if (l >= 1) {
      b.v0 = st.load_f32(p + "att.v0");
      b.rank_v = static_cast<int>(st.shape_of(p + "att.v1")[1]);
      b.v1 = st.load_f32(p + "att.v1");
      b.v2 = st.load_f32(p + "att.v2");
    }

    b.k_k = st.load_f32(p + "att.k_k");
    b.k_a = st.load_f32(p + "att.k_a");
    b.r_k = st.load_f32(p + "att.r_k");

    b.receptance_w = st.load_f32(p + "att.receptance.weight");
    b.key_w = st.load_f32(p + "att.key.weight");
    b.value_w = st.load_f32(p + "att.value.weight");
    b.output_w = st.load_f32(p + "att.output.weight");

    b.ln_x_w = st.load_f32(p + "att.ln_x.weight");
    b.ln_x_b = st.load_f32(p + "att.ln_x.bias");

    b.ffn_x_k = st.load_f32(p + "ffn.x_k");
    b.d_ffn = static_cast<int>(st.shape_of(p + "ffn.key.weight")[0]);
    b.ffn_key_w = st.load_f32(p + "ffn.key.weight");
    b.ffn_val_w = st.load_f32(p + "ffn.value.weight");
  }

  m.ln_out_w = st.load_f32("ln_out.weight");
  m.ln_out_b = st.load_f32("ln_out.bias");
  m.head_acoustic_w = st.load_f32("head_acoustic.weight");
  m.head_acoustic_b = st.load_f32("head_acoustic.bias");
  m.head_prefix_w = st.load_f32("head_prefix.weight");
  m.head_prefix_b = st.load_f32("head_prefix.bias");

  if (st.has("ctc.weight") && st.has("ctc.bias")) {
    m.has_ctc = true;
    m.ctc_b = st.load_f32("ctc.bias");
    m.ctc_w = st.load_f32("ctc.weight");
    m.ctc_vocab = static_cast<int>(m.ctc_b.size());
  }
  return m;
}

// `y [out_dim] = x [in_dim] @ W.T + bias` where `W` is `[out_dim, in_dim]` (`nn.Linear` layout).
void cpu_linear_wt(const float* x,
                   const float* w_out_in,
                   const float* bias,
                   int in_dim,
                   int out_dim,
                   float* y) {
  for (int o = 0; o < out_dim; ++o) {
    const float* wr = w_out_in + static_cast<size_t>(o) * in_dim;
    float acc = bias ? bias[o] : 0.0f;
    for (int i = 0; i < in_dim; ++i) {
      acc += x[i] * wr[i];
    }
    y[o] = acc;
  }
}

// `y [out_dim] = x [in_dim] @ M` where `M` is `[in_dim, out_dim]` (RWKV-7 low-rank layout, NOT transposed!).
void cpu_matmul_no_trans(const float* x,
                         const float* m_in_out,
                         int in_dim,
                         int out_dim,
                         float* y) {
  for (int o = 0; o < out_dim; ++o) {
    float acc = 0.0f;
    for (int i = 0; i < in_dim; ++i) {
      acc += x[i] * m_in_out[static_cast<size_t>(i) * out_dim + o];
    }
    y[o] = acc;
  }
}

void cpu_layer_norm(const float* x,
                    const float* w,
                    const float* b,
                    int dim,
                    float eps,
                    float* y) {
  float mean = 0.0f;
  for (int c = 0; c < dim; ++c) mean += x[c];
  mean /= static_cast<float>(dim);
  float var = 0.0f;
  for (int c = 0; c < dim; ++c) {
    const float d = x[c] - mean;
    var += d * d;
  }
  const float inv_std = 1.0f / std::sqrt(var / static_cast<float>(dim) + eps);
  for (int c = 0; c < dim; ++c) {
    y[c] = (x[c] - mean) * inv_std * w[c] + b[c];
  }
}

struct CpuEarSeqOut {
  std::vector<float> acoustic;  // [T, 512]
  std::vector<float> prefix;    // [T, 1024]
};

// Pure FP32 CPU reference RWKV-7 Causal Ear forward pass on one causal sequence `[0..T-1]`.
CpuEarSeqOut cpu_ear_forward_f32(const CpuEarModel& m,
                                 const std::array<float, v4::kSvLfrDim>* lfr,
                                 int T) {
  const int C = m.C;
  const int H = m.H;
  const int N = m.N;

  // 1. Causal 3-Frame Stem (`1680 -> C -> C` + `blocks.0.ln0`)
  std::vector<float> x(static_cast<size_t>(T) * C, 0.0f);
  std::vector<float> u_cat(v4::kEarStemInDim, 0.0f);
  std::vector<float> h1(static_cast<size_t>(C), 0.0f);
  std::vector<float> h2(static_cast<size_t>(C), 0.0f);

  for (int t = 0; t < T; ++t) {
    std::fill(u_cat.begin(), u_cat.end(), 0.0f);
    if (t - 2 >= 0) {
      std::memcpy(u_cat.data(), lfr[t - 2].data(), v4::kSvLfrDim * sizeof(float));
    }
    if (t - 1 >= 0) {
      std::memcpy(u_cat.data() + v4::kSvLfrDim, lfr[t - 1].data(), v4::kSvLfrDim * sizeof(float));
    }
    std::memcpy(u_cat.data() + 2 * v4::kSvLfrDim, lfr[t].data(), v4::kSvLfrDim * sizeof(float));

    cpu_linear_wt(u_cat.data(), m.stem_fc1_w.data(), m.stem_fc1_b.data(), v4::kEarStemInDim, C, h1.data());
    for (int c = 0; c < C; ++c) {
      h1[c] = h1[c] / (1.0f + std::exp(-h1[c]));  // SiLU
    }
    cpu_linear_wt(h1.data(), m.stem_fc2_w.data(), m.stem_fc2_b.data(), C, C, h2.data());
    cpu_layer_norm(h2.data(), m.ln0_w.data(), m.ln0_b.data(), C, 1.0e-5f,
                   x.data() + static_cast<size_t>(t) * C);
  }

  // 2. 12-Layer Causal RWKV-7 Backbone
  std::vector<float> v_first(static_cast<size_t>(T) * C, 0.0f);
  std::vector<float> ln_seq(static_cast<size_t>(T) * C, 0.0f);
  std::vector<float> xr(C), xw(C), xk(C), xv(C), xa(C), xg(C);
  std::vector<float> r(C), k(C), v(C), w_raw(C), a(C), g(C), att_post(C), att_out(C);
  std::vector<float> ffn_out(C);

  for (int l = 0; l < m.n_layers; ++l) {
    const auto& blk = m.blocks[static_cast<size_t>(l)];

    // ln1 across sequence
    for (int t = 0; t < T; ++t) {
      cpu_layer_norm(x.data() + static_cast<size_t>(t) * C,
                     blk.ln1_w.data(), blk.ln1_b.data(), C, 1.0e-5f,
                     ln_seq.data() + static_cast<size_t>(t) * C);
    }

    // Per-head register state S[H][64][64]
    std::vector<float> S(static_cast<size_t>(H) * N * N, 0.0f);
    std::vector<float> low_w(static_cast<size_t>(blk.rank_w));
    std::vector<float> low_a(static_cast<size_t>(blk.rank_a));
    std::vector<float> low_g(static_cast<size_t>(blk.rank_g));
    std::vector<float> low_v(static_cast<size_t>(std::max(1, blk.rank_v)));
    std::vector<float> tmp_c(static_cast<size_t>(C));

    for (int t = 0; t < T; ++t) {
      const float* cur = ln_seq.data() + static_cast<size_t>(t) * C;
      const float* prev = (t > 0) ? (ln_seq.data() + static_cast<size_t>(t - 1) * C) : nullptr;
      for (int c = 0; c < C; ++c) {
        const float p_val = prev ? prev[c] : 0.0f;
        const float xx = p_val - cur[c];
        xr[c] = cur[c] + xx * blk.x_r[c];
        xw[c] = cur[c] + xx * blk.x_w[c];
        xk[c] = cur[c] + xx * blk.x_k[c];
        xv[c] = cur[c] + xx * blk.x_v[c];
        xa[c] = cur[c] + xx * blk.x_a[c];
        xg[c] = cur[c] + xx * blk.x_g[c];
      }

      cpu_linear_wt(xr.data(), blk.receptance_w.data(), nullptr, C, C, r.data());
      cpu_linear_wt(xk.data(), blk.key_w.data(), nullptr, C, C, k.data());
      cpu_linear_wt(xv.data(), blk.value_w.data(), nullptr, C, C, v.data());

      if (l == 0) {
        std::memcpy(v_first.data() + static_cast<size_t>(t) * C, v.data(), C * sizeof(float));
      } else {
        cpu_matmul_no_trans(xv.data(), blk.v1.data(), C, blk.rank_v, low_v.data());
        cpu_matmul_no_trans(low_v.data(), blk.v2.data(), blk.rank_v, C, tmp_c.data());
        const float* vf_t = v_first.data() + static_cast<size_t>(t) * C;
        for (int c = 0; c < C; ++c) {
          const float gate = 1.0f / (1.0f + std::exp(-(blk.v0[c] + tmp_c[c])));
          v[c] = v[c] + (vf_t[c] - v[c]) * gate;
        }
      }

      // w_raw = w0 + tanh(xw @ w1) @ w2
      cpu_matmul_no_trans(xw.data(), blk.w1.data(), C, blk.rank_w, low_w.data());
      for (int j = 0; j < blk.rank_w; ++j) low_w[j] = std::tanh(low_w[j]);
      cpu_matmul_no_trans(low_w.data(), blk.w2.data(), blk.rank_w, C, tmp_c.data());
      for (int c = 0; c < C; ++c) w_raw[c] = blk.w0[c] + tmp_c[c];

      // a = sigmoid(a0 + (xa @ a1) @ a2)
      cpu_matmul_no_trans(xa.data(), blk.a1.data(), C, blk.rank_a, low_a.data());
      cpu_matmul_no_trans(low_a.data(), blk.a2.data(), blk.rank_a, C, tmp_c.data());
      for (int c = 0; c < C; ++c) a[c] = 1.0f / (1.0f + std::exp(-(blk.a0[c] + tmp_c[c])));

      // g = sigmoid(xg @ g1) @ g2
      cpu_matmul_no_trans(xg.data(), blk.g1.data(), C, blk.rank_g, low_g.data());
      for (int j = 0; j < blk.rank_g; ++j) low_g[j] = 1.0f / (1.0f + std::exp(-low_g[j]));
      cpu_matmul_no_trans(low_g.data(), blk.g2.data(), blk.rank_g, C, g.data());

      // Exact WKV-7 recurrence per head + GroupNorm(12, 768, eps=64e-5) + r_k bonus + gate g
      for (int h = 0; h < H; ++h) {
        const int hc = h * N;
        float kk[64], k_mod[64], a_vec[64], b_vec[64], decay[64], y_h[64], gn_h[64];

        float u_sq = 0.0f;
        for (int j = 0; j < N; ++j) {
          const float u = k[hc + j] * blk.k_k[hc + j];
          kk[j] = u;
          u_sq += u * u;
        }
        const float inv_norm = 1.0f / std::max(std::sqrt(u_sq), 1.0e-12f);
        for (int j = 0; j < N; ++j) {
          kk[j] *= inv_norm;
          k_mod[j] = k[hc + j] * (1.0f + (a[hc + j] - 1.0f) * blk.k_a[hc + j]);
          a_vec[j] = -kk[j];
          b_vec[j] = kk[j] * a[hc + j];
          const float wr = w_raw[hc + j];
          const float sp = (wr >= 0.0f) ? std::log1p(std::exp(-wr)) : (-wr + std::log1p(std::exp(wr)));
          const float w_log = -sp - 0.5f;
          decay[j] = std::exp(-std::exp(w_log));
        }

        float* Sh = S.data() + static_cast<size_t>(h) * N * N;
        for (int i = 0; i < N; ++i) {
          float* S_row = Sh + static_cast<size_t>(i) * N;
          float sa = 0.0f;
          for (int j = 0; j < N; ++j) sa += S_row[j] * a_vec[j];
          float yi = 0.0f;
          const float vi = v[hc + i];
          for (int j = 0; j < N; ++j) {
            S_row[j] = S_row[j] * decay[j] + sa * b_vec[j] + vi * k_mod[j];
            yi += S_row[j] * r[hc + j];
          }
          y_h[i] = yi;
        }

        // GroupNorm(12, 768, eps=64e-5f) on head h (64 channels)
        cpu_layer_norm(y_h, blk.ln_x_w.data() + hc, blk.ln_x_b.data() + hc, N, 64.0e-5f, gn_h);

        float rk_dot = 0.0f;
        for (int j = 0; j < N; ++j) {
          rk_dot += r[hc + j] * k_mod[j] * blk.r_k[hc + j];
        }
        for (int i = 0; i < N; ++i) {
          att_post[hc + i] = (gn_h[i] + rk_dot * v[hc + i]) * g[hc + i];
        }
      }

      cpu_linear_wt(att_post.data(), blk.output_w.data(), nullptr, C, C, att_out.data());
      float* xt = x.data() + static_cast<size_t>(t) * C;
      for (int c = 0; c < C; ++c) xt[c] += att_out[c];
    }

    // ln2 + ChannelMix across sequence
    for (int t = 0; t < T; ++t) {
      cpu_layer_norm(x.data() + static_cast<size_t>(t) * C,
                     blk.ln2_w.data(), blk.ln2_b.data(), C, 1.0e-5f,
                     ln_seq.data() + static_cast<size_t>(t) * C);
    }

    std::vector<float> ffn_hid(static_cast<size_t>(blk.d_ffn));
    for (int t = 0; t < T; ++t) {
      const float* cur = ln_seq.data() + static_cast<size_t>(t) * C;
      const float* prev = (t > 0) ? (ln_seq.data() + static_cast<size_t>(t - 1) * C) : nullptr;
      for (int c = 0; c < C; ++c) {
        const float p_val = prev ? prev[c] : 0.0f;
        xk[c] = cur[c] + (p_val - cur[c]) * blk.ffn_x_k[c];
      }
      cpu_linear_wt(xk.data(), blk.ffn_key_w.data(), nullptr, C, blk.d_ffn, ffn_hid.data());
      for (int j = 0; j < blk.d_ffn; ++j) {
        const float u = std::max(0.0f, ffn_hid[j]);
        ffn_hid[j] = u * u;
      }
      cpu_linear_wt(ffn_hid.data(), blk.ffn_val_w.data(), nullptr, blk.d_ffn, C, ffn_out.data());
      float* xt = x.data() + static_cast<size_t>(t) * C;
      for (int c = 0; c < C; ++c) xt[c] += ffn_out[c];
    }
  }

  // 3. Output LN + Dual Heads
  CpuEarSeqOut out;
  out.acoustic.resize(static_cast<size_t>(T) * v4::kEarAcousticDim);
  out.prefix.resize(static_cast<size_t>(T) * v4::kEarPrefixDim);
  std::vector<float> h_final(static_cast<size_t>(C));

  for (int t = 0; t < T; ++t) {
    cpu_layer_norm(x.data() + static_cast<size_t>(t) * C,
                   m.ln_out_w.data(), m.ln_out_b.data(), C, 1.0e-5f,
                   h_final.data());
    cpu_linear_wt(h_final.data(), m.head_acoustic_w.data(), m.head_acoustic_b.data(),
                  C, v4::kEarAcousticDim,
                  out.acoustic.data() + static_cast<size_t>(t) * v4::kEarAcousticDim);
    cpu_linear_wt(h_final.data(), m.head_prefix_w.data(), m.head_prefix_b.data(),
                  C, v4::kEarPrefixDim,
                  out.prefix.data() + static_cast<size_t>(t) * v4::kEarPrefixDim);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Synthetic & Pretrained `rwkv7_causal_ear_v1` Safetensors Builders
// ---------------------------------------------------------------------------

void add_frontend_tensors(SafeTensorsBuilder& sb, std::mt19937& rng) {
  std::vector<float> win(400);
  for (int i = 0; i < 400; ++i) {
    const double a = 2.0 * 3.14159265358979323846 * i / 399.0;
    win[static_cast<size_t>(i)] = static_cast<float>(std::pow(0.5 - 0.5 * std::cos(a), 0.85));
  }
  std::uniform_real_distribution<float> ud(0.001f, 0.05f);
  std::vector<float> mel(80ULL * 257ULL);
  for (auto& v : mel) v = ud(rng);
  std::vector<float> neg_mean(560, -4.5f);
  std::vector<float> inv_std(560, 0.25f);

  sb.add_f32("frontend.window", {400}, win);
  sb.add_f32("frontend.mel_banks", {80, 257}, mel);
  sb.add_f32("frontend.cmvn_neg_mean", {560}, neg_mean);
  sb.add_f32("frontend.cmvn_inv_std", {560}, inv_std);
}

void build_synthetic_ear_safetensors(const std::string& out_path, bool include_ctc = true) {
  constexpr int L = 12;
  constexpr int C = 768;
  constexpr int H = 12;
  constexpr int N = 64;
  constexpr int FFN = 3072;

  std::mt19937 rng(20261226u);
  auto rand_norm = [&](size_t n, float std_dev, float mean = 0.0f) {
    std::normal_distribution<float> nd(mean, std_dev);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = nd(rng);
    return v;
  };
  auto rand_unif = [&](size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> ud(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = ud(rng);
    return v;
  };

  SafeTensorsBuilder sb;
  add_frontend_tensors(sb, rng);
  sb.add_f32("ear.arch_version", {4}, {1.0f, float(L), float(C), float(N)});

  sb.add_bf16_from_f32("stem.fc1.weight", {C, 1680}, rand_norm(C * 1680, 0.025f));
  sb.add_f32("stem.fc1.bias", {C}, rand_norm(C, 0.02f));
  sb.add_bf16_from_f32("stem.fc2.weight", {C, C}, rand_norm(C * C, 0.035f));
  sb.add_f32("stem.fc2.bias", {C}, rand_norm(C, 0.02f));
  sb.add_f32("blocks.0.ln0.weight", {C}, rand_unif(C, 0.7f, 1.3f));
  sb.add_f32("blocks.0.ln0.bias", {C}, rand_norm(C, 0.03f));

  for (int l = 0; l < L; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    sb.add_f32(p + "ln1.weight", {C}, rand_unif(C, 0.8f, 1.2f));
    sb.add_f32(p + "ln1.bias", {C}, rand_norm(C, 0.02f));
    sb.add_f32(p + "ln2.weight", {C}, rand_unif(C, 0.8f, 1.2f));
    sb.add_f32(p + "ln2.bias", {C}, rand_norm(C, 0.02f));

    sb.add_f32(p + "att.x_r", {C}, rand_unif(C, -0.4f, 0.8f));
    sb.add_f32(p + "att.x_w", {C}, rand_unif(C, -0.4f, 0.8f));
    sb.add_f32(p + "att.x_k", {C}, rand_unif(C, -0.4f, 0.8f));
    sb.add_f32(p + "att.x_v", {C}, rand_unif(C, -0.4f, 0.8f));
    sb.add_f32(p + "att.x_a", {C}, rand_unif(C, -0.4f, 0.8f));
    sb.add_f32(p + "att.x_g", {C}, rand_unif(C, -0.4f, 0.8f));

    sb.add_f32(p + "att.w0", {C}, rand_unif(C, -1.5f, 0.5f));
    sb.add_f32(p + "att.a0", {C}, rand_norm(C, 0.3f));
    sb.add_bf16_from_f32(p + "att.w1", {C, 64}, rand_norm(C * 64, 0.035f));
    sb.add_bf16_from_f32(p + "att.w2", {64, C}, rand_norm(64 * C, 0.06f));
    sb.add_bf16_from_f32(p + "att.a1", {C, 64}, rand_norm(C * 64, 0.035f));
    sb.add_bf16_from_f32(p + "att.a2", {64, C}, rand_norm(64 * C, 0.06f));
    sb.add_bf16_from_f32(p + "att.g1", {C, 128}, rand_norm(C * 128, 0.035f));
    sb.add_bf16_from_f32(p + "att.g2", {128, C}, rand_norm(128 * C, 0.05f));

    if (l >= 1) {
      sb.add_f32(p + "att.v0", {C}, rand_norm(C, 0.3f));
      sb.add_bf16_from_f32(p + "att.v1", {C, 32}, rand_norm(C * 32, 0.035f));
      sb.add_bf16_from_f32(p + "att.v2", {32, C}, rand_norm(32 * C, 0.08f));
    }

    sb.add_f32(p + "att.k_k", {C}, rand_unif(C, 0.5f, 1.5f));
    sb.add_f32(p + "att.k_a", {C}, rand_unif(C, 0.5f, 1.5f));
    sb.add_f32(p + "att.r_k", {H, N}, rand_norm(C, 0.08f));

    sb.add_bf16_from_f32(p + "att.receptance.weight", {C, C}, rand_norm(C * C, 0.032f));
    sb.add_bf16_from_f32(p + "att.key.weight", {C, C}, rand_norm(C * C, 0.032f));
    sb.add_bf16_from_f32(p + "att.value.weight", {C, C}, rand_norm(C * C, 0.032f));
    sb.add_bf16_from_f32(p + "att.output.weight", {C, C}, rand_norm(C * C, 0.008f));

    sb.add_f32(p + "att.ln_x.weight", {C}, rand_unif(C, 0.25f, 0.65f));
    sb.add_f32(p + "att.ln_x.bias", {C}, rand_norm(C, 0.02f));

    sb.add_f32(p + "ffn.x_k", {C}, rand_unif(C, -0.4f, 0.8f));
    sb.add_bf16_from_f32(p + "ffn.key.weight", {FFN, C}, rand_norm(FFN * C, 0.025f));
    sb.add_bf16_from_f32(p + "ffn.value.weight", {C, FFN}, rand_norm(C * FFN, 0.008f));
  }

  sb.add_f32("ln_out.weight", {C}, rand_unif(C, 0.6f, 1.1f));
  sb.add_f32("ln_out.bias", {C}, rand_norm(C, 0.02f));

  // Output heads scaled to pre-LN0 audio adapter dynamic range (~0.09 RMS)
  sb.add_bf16_from_f32("head_acoustic.weight", {512, C}, rand_norm(512 * C, 0.0035f));
  sb.add_f32("head_acoustic.bias", {512}, rand_norm(512, 0.005f));
  sb.add_bf16_from_f32("head_prefix.weight", {1024, C}, rand_norm(1024 * C, 0.0035f));
  sb.add_f32("head_prefix.bias", {1024}, rand_norm(1024, 0.005f));

  if (include_ctc) {
    // Non-multiple-of-8 vocab (11 -> padded to 16) with well-separated bias levels + weights
    // to exercise linear CTC projection, padding, blank=0 filtering, and repeat collapse!
    constexpr int V = 11;
    std::vector<float> cw(V * 512, 0.0f);
    std::vector<float> cb(V, -2.0f);
    for (int c = 0; c < 512; ++c) {
      cw[0 * 512 + c] = (c < 128) ? 2.5f : -0.5f;   // token 0 (blank)
      cw[3 * 512 + c] = (c >= 128 && c < 256) ? 2.5f : -0.5f;
      cw[5 * 512 + c] = (c >= 256 && c < 384) ? 2.5f : -0.5f;
      cw[9 * 512 + c] = (c >= 384) ? 2.5f : -0.5f;
    }
    cb[0] = 0.0f;
    cb[3] = 0.05f;
    cb[5] = -0.05f;
    cb[9] = 0.02f;
    sb.add_bf16_from_f32("ctc.weight", {V, 512}, cw);
    sb.add_f32("ctc.bias", {V}, cb);
  }

  sb.write_to(out_path);
}

// Builds `rwkv7_causal_ear_v1` safetensors directly from real pretrained
// `models/rwkv7-g1d-0.1b-20260129-ctx8192.pth` using zero-PyTorch `llm_infer::PthArchive`!
bool build_pretrained_0p1b_ear_safetensors(const std::string& pth_path,
                                           const std::string& out_path) {
  if (!fs::exists(pth_path)) return false;

  auto arch_res = llm_infer::PthArchive::open(pth_path, /*chunk_load=*/false);
  if (!arch_res.ok()) {
    throw std::runtime_error("Failed opening " + pth_path + ": " + arch_res.status().message());
  }
  const auto& arch = arch_res.value();
  auto recs_res = llm_infer::parse_pth_tensor_records(arch);
  if (!recs_res.ok()) {
    throw std::runtime_error("Failed parsing " + pth_path + ": " + recs_res.status().message());
  }
  std::map<std::string, llm_infer::TensorRecord> rec_map;
  for (const auto& r : recs_res.value()) rec_map[r.name] = r;

  auto get_pth_f32 = [&](const std::string& key) -> std::vector<float> {
    auto it = rec_map.find(key);
    if (it == rec_map.end()) throw std::runtime_error("Missing tensor in 0.1b .pth: " + key);
    auto td = llm_infer::load_tensor_select(arch, it->second, false, false, /*float=*/true);
    if (!td.ok()) throw std::runtime_error("Load failed for " + key + ": " + td.status().message());
    return td.value().values;
  };

  constexpr int L = 12;
  constexpr int C = 768;
  constexpr int H = 12;
  constexpr int N = 64;
  constexpr int FFN = 3072;

  std::mt19937 rng(20260129u);
  auto rand_norm = [&](size_t n, float std_dev) {
    std::normal_distribution<float> nd(0.0f, std_dev);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = nd(rng);
    return v;
  };

  SafeTensorsBuilder sb;
  add_frontend_tensors(sb, rng);
  sb.add_f32("ear.arch_version", {4}, {1.0f, float(L), float(C), float(N)});

  sb.add_bf16_from_f32("stem.fc1.weight", {C, 1680}, rand_norm(C * 1680, 0.025f));
  sb.add_f32("stem.fc1.bias", {C}, rand_norm(C, 0.01f));
  sb.add_bf16_from_f32("stem.fc2.weight", {C, C}, rand_norm(C * C, 0.035f));
  sb.add_f32("stem.fc2.bias", {C}, rand_norm(C, 0.01f));
  sb.add_f32("blocks.0.ln0.weight", {C}, get_pth_f32("blocks.0.ln0.weight"));
  sb.add_f32("blocks.0.ln0.bias", {C}, get_pth_f32("blocks.0.ln0.bias"));

  for (int l = 0; l < L; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    sb.add_f32(p + "ln1.weight", {C}, get_pth_f32(p + "ln1.weight"));
    sb.add_f32(p + "ln1.bias", {C}, get_pth_f32(p + "ln1.bias"));
    sb.add_f32(p + "ln2.weight", {C}, get_pth_f32(p + "ln2.weight"));
    sb.add_f32(p + "ln2.bias", {C}, get_pth_f32(p + "ln2.bias"));

    sb.add_f32(p + "att.x_r", {C}, get_pth_f32(p + "att.x_r"));
    sb.add_f32(p + "att.x_w", {C}, get_pth_f32(p + "att.x_w"));
    sb.add_f32(p + "att.x_k", {C}, get_pth_f32(p + "att.x_k"));
    sb.add_f32(p + "att.x_v", {C}, get_pth_f32(p + "att.x_v"));
    sb.add_f32(p + "att.x_a", {C}, get_pth_f32(p + "att.x_a"));
    sb.add_f32(p + "att.x_g", {C}, get_pth_f32(p + "att.x_g"));

    sb.add_f32(p + "att.w0", {C}, get_pth_f32(p + "att.w0"));
    sb.add_f32(p + "att.a0", {C}, get_pth_f32(p + "att.a0"));
    sb.add_bf16_from_f32(p + "att.w1", {C, 64}, get_pth_f32(p + "att.w1"));
    sb.add_bf16_from_f32(p + "att.w2", {64, C}, get_pth_f32(p + "att.w2"));
    sb.add_bf16_from_f32(p + "att.a1", {C, 64}, get_pth_f32(p + "att.a1"));
    sb.add_bf16_from_f32(p + "att.a2", {64, C}, get_pth_f32(p + "att.a2"));
    sb.add_bf16_from_f32(p + "att.g1", {C, 128}, get_pth_f32(p + "att.g1"));
    sb.add_bf16_from_f32(p + "att.g2", {128, C}, get_pth_f32(p + "att.g2"));

    if (l >= 1) {
      sb.add_f32(p + "att.v0", {C}, get_pth_f32(p + "att.v0"));
      sb.add_bf16_from_f32(p + "att.v1", {C, 32}, get_pth_f32(p + "att.v1"));
      sb.add_bf16_from_f32(p + "att.v2", {32, C}, get_pth_f32(p + "att.v2"));
    }

    sb.add_f32(p + "att.k_k", {C}, get_pth_f32(p + "att.k_k"));
    sb.add_f32(p + "att.k_a", {C}, get_pth_f32(p + "att.k_a"));
    sb.add_f32(p + "att.r_k", {H, N}, get_pth_f32(p + "att.r_k"));

    sb.add_bf16_from_f32(p + "att.receptance.weight", {C, C}, get_pth_f32(p + "att.receptance.weight"));
    sb.add_bf16_from_f32(p + "att.key.weight", {C, C}, get_pth_f32(p + "att.key.weight"));
    sb.add_bf16_from_f32(p + "att.value.weight", {C, C}, get_pth_f32(p + "att.value.weight"));
    sb.add_bf16_from_f32(p + "att.output.weight", {C, C}, get_pth_f32(p + "att.output.weight"));

    sb.add_f32(p + "att.ln_x.weight", {C}, get_pth_f32(p + "att.ln_x.weight"));
    sb.add_f32(p + "att.ln_x.bias", {C}, get_pth_f32(p + "att.ln_x.bias"));

    sb.add_f32(p + "ffn.x_k", {C}, get_pth_f32(p + "ffn.x_k"));
    sb.add_bf16_from_f32(p + "ffn.key.weight", {FFN, C}, get_pth_f32(p + "ffn.key.weight"));
    sb.add_bf16_from_f32(p + "ffn.value.weight", {C, FFN}, get_pth_f32(p + "ffn.value.weight"));
  }

  const auto ln_out_w = get_pth_f32("ln_out.weight");
  sb.add_f32("ln_out.weight", {C}, ln_out_w);
  sb.add_f32("ln_out.bias", {C}, get_pth_f32("ln_out.bias"));

  // Pretrained RWKV-7 `ln_out.weight` has RMS ~10.9; calibrate head std to pre-LN0 adapter range (~0.09 RMS)
  double sq = 0.0;
  for (float w : ln_out_w) sq += static_cast<double>(w) * w;
  const float ln_rms = static_cast<float>(std::sqrt(sq / C));
  const float head_std = 0.09f / (std::max(ln_rms, 1.0f) * std::sqrt(static_cast<float>(C)));

  sb.add_bf16_from_f32("head_acoustic.weight", {512, C}, rand_norm(512 * C, head_std));
  sb.add_f32("head_acoustic.bias", {512}, rand_norm(512, 0.005f));
  sb.add_bf16_from_f32("head_prefix.weight", {1024, C}, rand_norm(1024 * C, head_std));
  sb.add_f32("head_prefix.bias", {1024}, rand_norm(1024, 0.005f));

  sb.write_to(out_path);
  return true;
}

// ---------------------------------------------------------------------------
// Full Parity Verification Suite on a `rwkv7_causal_ear_v1` Safetensors File
// ---------------------------------------------------------------------------

void verify_ear_safetensors_parity(const std::string& tag, const std::string& st_path) {
  std::printf("\n=== [%s] Verifying RWKV-7 Causal Ear GPU vs FP32 CPU Parity ===\n", tag.c_str());

  const CpuEarModel cpu_model = load_cpu_ear_from_safetensors(st_path);
  v4::SenseVoiceHipEncoder enc(st_path, /*max_batch=*/8, /*load_ctc=*/true);

  if (!enc.is_rwkv_causal_ear()) {
    std::fprintf(stderr, "FAIL: Expected SenseVoiceHipEncoder::is_rwkv_causal_ear() == true!\n");
    std::exit(1);
  }

  // Generate B=3 random LFR sequences of varying lengths {7, 19, 35}
  const std::vector<int> lengths = {7, 19, 35};
  std::mt19937 rng(424242u);
  std::normal_distribution<float> lfr_dist(0.0f, 0.85f);

  std::vector<std::vector<std::array<float, v4::kSvLfrDim>>> batch_lfrs(lengths.size());
  for (size_t b = 0; b < lengths.size(); ++b) {
    batch_lfrs[b].resize(static_cast<size_t>(lengths[b]));
    for (int t = 0; t < lengths[b]; ++t) {
      for (int c = 0; c < v4::kSvLfrDim; ++c) {
        batch_lfrs[b][static_cast<size_t>(t)][static_cast<size_t>(c)] = round_via_bf16(lfr_dist(rng));
      }
    }
  }

  // Compute exact FP32 CPU reference outputs for each sequence (2 + L_b rows of 512)
  std::vector<CpuEarSeqOut> cpu_raw(lengths.size());
  std::vector<std::vector<float>> cpu_full_rows(lengths.size());
  for (size_t b = 0; b < lengths.size(); ++b) {
    const int L_b = lengths[b];
    cpu_raw[b] = cpu_ear_forward_f32(cpu_model, batch_lfrs[b].data(), L_b);
    auto& full = cpu_full_rows[b];
    full.assign(static_cast<size_t>(2 + L_b) * v4::kSvHiddenDim, 0.0f);

    const float inv_L = 1.0f / static_cast<float>(L_b);
    for (int c = 0; c < v4::kSvHiddenDim; ++c) {
      float acc_emo = 0.0f;
      float acc_evt = 0.0f;
      for (int t = 0; t < L_b; ++t) {
        const float* pr = cpu_raw[b].prefix.data() + static_cast<size_t>(t) * v4::kEarPrefixDim;
        acc_emo += pr[c];
        acc_evt += pr[v4::kSvHiddenDim + c];
      }
      full[static_cast<size_t>(c)] = acc_emo * inv_L;
      full[static_cast<size_t>(v4::kSvHiddenDim + c)] = acc_evt * inv_L;
    }
    std::memcpy(full.data() + static_cast<size_t>(2) * v4::kSvHiddenDim,
                cpu_raw[b].acoustic.data(),
                static_cast<size_t>(L_b) * v4::kSvHiddenDim * sizeof(float));
  }

  // 1. Verify `encode_full_lfr_features` (B=1) for lengths 7, 19, 35
  std::vector<v4::SenseVoiceFullOutput> single_outs(lengths.size());
  for (size_t b = 0; b < lengths.size(); ++b) {
    single_outs[b] = enc.encode_full_lfr_features(batch_lfrs[b]);
    if (single_outs[b].num_acoustic != lengths[b] ||
        single_outs[b].frames_bf16.size() != static_cast<size_t>(2 + lengths[b]) * v4::kSvHiddenDim) {
      std::fprintf(stderr, "FAIL: encode_full_lfr_features output size mismatch\n");
      std::exit(1);
    }
    const std::string lbl = "encode_full_lfr_features(L=" + std::to_string(lengths[b]) + ")";
    assert_parity(lbl.c_str(),
                  compare_f32_vs_bf16(cpu_full_rows[b].data(),
                                      single_outs[b].frames_bf16.data(),
                                      cpu_full_rows[b].size()));
  }

  // 2. Verify `encode_batch_lfr_features` (B=3, variable lengths 7, 19, 35 in ONE GPU batch!)
  const auto batch_outs = enc.encode_batch_lfr_features(batch_lfrs);
  if (batch_outs.size() != lengths.size()) {
    std::fprintf(stderr, "FAIL: encode_batch_lfr_features size mismatch\n");
    std::exit(1);
  }
  for (size_t b = 0; b < lengths.size(); ++b) {
    const std::string lbl = "encode_batch_lfr_features(b=" + std::to_string(b) +
                            ", L=" + std::to_string(lengths[b]) + ")";
    assert_parity(lbl.c_str(),
                  compare_f32_vs_bf16(cpu_full_rows[b].data(),
                                      batch_outs[b].frames_bf16.data(),
                                      cpu_full_rows[b].size()));
  }

  // 3. Verify `encode_lfr_steps` & `encode_single_window` & `encode_single_window_to_device`
  //    on L=35 with hop_lfr=6, lookahead_lfr=2, left_ctx_lfr=16 (exercises sliding window cutoff!)
  enc.set_left_ctx_lfr(16);
  constexpr int kHop = 6;
  constexpr int kLookahead = 2;
  const auto& seq35 = batch_lfrs[2];
  const int total_lfr = static_cast<int>(seq35.size());
  const auto step_outs = enc.encode_lfr_steps(seq35, kHop, kLookahead);

  DeviceBuffer<bf16> d_ac_win, d_pr_win;
  d_ac_win.resize(v4::kSvHiddenDim, "test d_ac_win");
  d_pr_win.resize(v4::kSvHiddenDim * 2, "test d_pr_win");

  const int max_keep = std::max(kHop + kLookahead, enc.left_ctx_lfr());
  size_t step_idx = 0;
  std::vector<float> all_ref_win_ac, all_ref_win_pr;
  std::vector<uint16_t> all_got_steps_ac, all_got_steps_pr;
  std::vector<uint16_t> all_got_dev_ac, all_got_dev_pr;

  for (int m_lo = 0; m_lo < total_lfr; m_lo += kHop, ++step_idx) {
    const int m_hi = std::min(total_lfr, m_lo + kHop);
    const int win_hi = std::min(total_lfr, m_hi + kLookahead);
    const int win_lo = std::max(0, win_hi - max_keep);
    const int win_len = win_hi - win_lo;
    const int eff_la = win_hi - m_hi;
    const int pool_cnt = m_hi - m_lo;
    const int p_hi = std::clamp(std::max(1, m_hi - win_lo), 1, win_len);
    const int p_lo = std::clamp(std::max(0, m_lo - win_lo), 0, std::max(0, p_hi - 1));

    // Exact FP32 CPU reference on this causal window `[win_lo, win_hi)`
    const auto cpu_win = cpu_ear_forward_f32(cpu_model, seq35.data() + win_lo, win_len);
    const float inv_cnt = 1.0f / static_cast<float>(p_hi - p_lo);
    for (int c = 0; c < v4::kSvHiddenDim; ++c) {
      float acc = 0.0f;
      for (int pos = p_lo; pos < p_hi; ++pos) {
        acc += cpu_win.acoustic[static_cast<size_t>(pos) * v4::kSvHiddenDim + c];
      }
      all_ref_win_ac.push_back(acc * inv_cnt);
    }
    for (int c = 0; c < v4::kEarPrefixDim; ++c) {
      float acc = 0.0f;
      for (int pos = p_lo; pos < p_hi; ++pos) {
        acc += cpu_win.prefix[static_cast<size_t>(pos) * v4::kEarPrefixDim + c];
      }
      all_ref_win_pr.push_back(acc * inv_cnt);
    }

    // Collect batched `encode_lfr_steps` output
    const auto& so = step_outs[step_idx];
    all_got_steps_ac.insert(all_got_steps_ac.end(), so.acoustic_bf16.begin(), so.acoustic_bf16.end());
    all_got_steps_pr.insert(all_got_steps_pr.end(), so.prefix_bf16.begin(), so.prefix_bf16.end());

    // Run `encode_single_window_to_device` & `encode_single_window` on the exact same window
    enc.encode_single_window_to_device(
        seq35.data() + win_lo, win_len, pool_cnt, eff_la, d_ac_win.p, d_pr_win.p);
    std::array<uint16_t, v4::kSvHiddenDim> h_dev_ac{};
    std::array<uint16_t, v4::kEarPrefixDim> h_dev_pr{};
    gpu_check(cudaMemcpy(h_dev_ac.data(), d_ac_win.p, sizeof(h_dev_ac), cudaMemcpyDeviceToHost),
              "test cp ac");
    gpu_check(cudaMemcpy(h_dev_pr.data(), d_pr_win.p, sizeof(h_dev_pr), cudaMemcpyDeviceToHost),
              "test cp pr");

    const auto host_win = enc.encode_single_window(seq35.data() + win_lo, win_len, pool_cnt, eff_la);
    if (host_win.acoustic_bf16 != h_dev_ac || host_win.prefix_bf16 != h_dev_pr) {
      std::fprintf(stderr,
                   "FAIL: encode_single_window and encode_single_window_to_device are not bit-identical!\n");
      std::exit(1);
    }

    all_got_dev_ac.insert(all_got_dev_ac.end(), h_dev_ac.begin(), h_dev_ac.end());
    all_got_dev_pr.insert(all_got_dev_pr.end(), h_dev_pr.begin(), h_dev_pr.end());
  }

  assert_parity("encode_lfr_steps acoustic",
                compare_f32_vs_bf16(all_ref_win_ac.data(), all_got_steps_ac.data(), all_ref_win_ac.size()));
  assert_parity("encode_lfr_steps prefix",
                compare_f32_vs_bf16(all_ref_win_pr.data(), all_got_steps_pr.data(), all_ref_win_pr.size()));
  assert_parity("encode_single_window_to_device acoustic",
                compare_f32_vs_bf16(all_ref_win_ac.data(), all_got_dev_ac.data(), all_ref_win_ac.size()));
  assert_parity("encode_single_window_to_device prefix",
                compare_f32_vs_bf16(all_ref_win_pr.data(), all_got_dev_pr.data(), all_ref_win_pr.size()));

  // 4. Verify `decode_full_lfr_ctc_ids` when CTC head is present (or returns `{}` when absent)
  if (cpu_model.has_ctc) {
    if (!enc.has_ctc_head()) {
      std::fprintf(stderr, "FAIL: Expected enc.has_ctc_head() == true\n");
      std::exit(1);
    }
    int emo_id = 123;
    const auto gpu_ctc = enc.decode_full_lfr_ctc_ids(seq35, &emo_id);
    std::vector<int32_t> cpu_ctc;
    int32_t prev = 0;
    std::vector<float> logits(static_cast<size_t>(cpu_model.ctc_vocab));
    for (int t = 0; t < total_lfr; ++t) {
      cpu_linear_wt(cpu_raw[2].acoustic.data() + static_cast<size_t>(t) * v4::kSvHiddenDim,
                    cpu_model.ctc_w.data(), cpu_model.ctc_b.data(),
                    v4::kSvHiddenDim, cpu_model.ctc_vocab, logits.data());
      int32_t best = 0;
      for (int v = 1; v < cpu_model.ctc_vocab; ++v) {
        if (logits[static_cast<size_t>(v)] > logits[static_cast<size_t>(best)]) best = v;
      }
      if (best != 0 && best != prev) cpu_ctc.push_back(best);
      prev = best;
    }
    if (gpu_ctc != cpu_ctc) {
      std::fprintf(stderr, "FAIL: decode_full_lfr_ctc_ids mismatch (gpu=%zu vs cpu=%zu)\n",
                   gpu_ctc.size(), cpu_ctc.size());
      std::exit(1);
    }
    std::printf("  [ctc]    decode_full_lfr_ctc_ids exact match (%zu collapsed tokens, emo_id=%d)\n",
                gpu_ctc.size(), emo_id);
  } else {
    if (enc.has_ctc_head() || !enc.decode_full_lfr_ctc_ids(seq35).empty()) {
      std::fprintf(stderr, "FAIL: Expected empty CTC output when ctc.weight is absent\n");
      std::exit(1);
    }
    std::printf("  [ctc]    decode_full_lfr_ctc_ids cleanly returned {} when CTC weights absent\n");
  }

  // 5. Verify Kaldi 16kHz LFR frontend (`extract_lfr_16k` vs `push_pcm_incremental` bit-identical)
  std::vector<float> pcm(16000);  // 1.0s @ 16kHz
  for (size_t i = 0; i < pcm.size(); ++i) {
    pcm[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / 16000.0f);
  }
  const auto offline_lfr = enc.extract_lfr_16k(pcm.data(), pcm.size());
  v4::SenseVoiceHipEncoder::StreamLfrState st_lfr;
  std::vector<std::array<float, v4::kSvLfrDim>> online_lfr, chunk_lfr;
  for (size_t pos = 0; pos < pcm.size(); pos += 320) {
    const size_t n = std::min<size_t>(320, pcm.size() - pos);
    enc.push_pcm_incremental(st_lfr, pcm.data() + pos, n, chunk_lfr);
    online_lfr.insert(online_lfr.end(), chunk_lfr.begin(), chunk_lfr.end());
  }
  if (offline_lfr != online_lfr || offline_lfr.empty()) {
    std::fprintf(stderr, "FAIL: extract_lfr_16k vs push_pcm_incremental mismatch in RWKV Ear mode\n");
    std::exit(1);
  }
  std::printf("  [lfr]    extract_lfr_16k == push_pcm_incremental bit-identical (%zu frames)\n",
              offline_lfr.size());
}

// ---------------------------------------------------------------------------
// Regression Test for Existing SenseVoice-Small Mode (`!has("ear.arch_version")`)
// ---------------------------------------------------------------------------

void build_synthetic_sensevoice_safetensors(const std::string& out_path) {
  std::mt19937 rng(77777u);
  auto rand_norm = [&](size_t n, float s) {
    std::normal_distribution<float> nd(0.0f, s);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = nd(rng);
    return v;
  };

  SafeTensorsBuilder sb;
  add_frontend_tensors(sb, rng);
  // frontend.meta: [xscale, left_ctx_lfr, _, num_enc=1, num_tp=1]
  sb.add_f32("frontend.meta", {5}, {22.627417f, 40.0f, 0.0f, 1.0f, 1.0f});
  sb.add_f32("frontend.query_prefix", {4, 560}, rand_norm(4 * 560, 0.05f));
  sb.add_f32("frontend.sinusoidal_pe", {64, 560}, rand_norm(64 * 560, 0.05f));

  auto add_sanm_blk = [&](const std::string& p, int in_dim) {
    sb.add_f32(p + "norm1.weight", {in_dim}, std::vector<float>(static_cast<size_t>(in_dim), 1.0f));
    sb.add_f32(p + "norm1.bias", {in_dim}, std::vector<float>(static_cast<size_t>(in_dim), 0.0f));
    sb.add_bf16_from_f32(p + "self_attn.linear_q_k_v.weight", {1536, in_dim}, rand_norm(1536 * in_dim, 0.03f));
    sb.add_f32(p + "self_attn.linear_q_k_v.bias", {1536}, rand_norm(1536, 0.01f));
    sb.add_f32(p + "self_attn.fsmn_block.weight", {512, 11}, rand_norm(512 * 11, 0.05f));
    sb.add_bf16_from_f32(p + "self_attn.linear_out.weight", {512, 512}, rand_norm(512 * 512, 0.03f));
    sb.add_f32(p + "self_attn.linear_out.bias", {512}, rand_norm(512, 0.01f));
    sb.add_f32(p + "norm2.weight", {512}, std::vector<float>(512, 1.0f));
    sb.add_f32(p + "norm2.bias", {512}, std::vector<float>(512, 0.0f));
    sb.add_bf16_from_f32(p + "feed_forward.w_1.weight", {2048, 512}, rand_norm(2048 * 512, 0.03f));
    sb.add_f32(p + "feed_forward.w_1.bias", {2048}, rand_norm(2048, 0.01f));
    sb.add_bf16_from_f32(p + "feed_forward.w_2.weight", {512, 2048}, rand_norm(512 * 2048, 0.02f));
    sb.add_f32(p + "feed_forward.w_2.bias", {512}, rand_norm(512, 0.01f));
  };

  add_sanm_blk("encoder.encoders0.0.", 560);
  add_sanm_blk("encoder.encoders.0.", 512);
  sb.add_f32("encoder.after_norm.weight", {512}, std::vector<float>(512, 1.0f));
  sb.add_f32("encoder.after_norm.bias", {512}, std::vector<float>(512, 0.0f));
  add_sanm_blk("encoder.tp_encoders.0.", 512);
  sb.add_f32("encoder.tp_norm.weight", {512}, std::vector<float>(512, 1.0f));
  sb.add_f32("encoder.tp_norm.bias", {512}, std::vector<float>(512, 0.0f));

  sb.write_to(out_path);
}

void verify_sensevoice_legacy_mode(const std::string& sv_path, const char* label) {
  std::printf("\n=== [%s] Verifying Legacy SenseVoice-Small Mode Unchanged ===\n", label);
  v4::SenseVoiceHipEncoder enc(sv_path, /*max_batch=*/4, /*load_ctc=*/true, /*load_tp_encoders=*/true);
  if (enc.is_rwkv_causal_ear()) {
    std::fprintf(stderr, "FAIL: SenseVoice-Small file unexpectedly entered RWKV Ear mode!\n");
    std::exit(1);
  }

  std::vector<float> pcm(16000);
  for (size_t i = 0; i < pcm.size(); ++i) {
    pcm[i] = 0.2f * std::sin(2.0f * 3.14159265f * 300.0f * float(i) / 16000.0f);
  }
  const auto lfrs = enc.extract_lfr_16k(pcm.data(), pcm.size());
  std::vector<float> pcm2(16000);
  for (size_t i = 0; i < pcm2.size(); ++i) {
    pcm2[i] = 0.25f * std::cos(2.0f * 3.14159265f * 520.0f * float(i) / 16000.0f);
  }
  const auto lfrs2 = enc.extract_lfr_16k(pcm2.data(), pcm2.size());

  const auto f1 = enc.encode_full_lfr_features(lfrs);
  const auto f2 = enc.encode_full_lfr_features(lfrs2);
  const auto fb = enc.encode_batch_lfr_features({lfrs, lfrs2});

  std::vector<float> f1_ref(f1.frames_bf16.size());
  for (size_t i = 0; i < f1_ref.size(); ++i) f1_ref[i] = bf16_u16_to_f32(f1.frames_bf16[i]);
  assert_parity("SenseVoice B=1 vs B=2 item 0",
                compare_f32_vs_bf16(f1_ref.data(), fb[0].frames_bf16.data(), f1_ref.size()),
                0.5, 0.9999);

  std::vector<float> f2_ref(f2.frames_bf16.size());
  for (size_t i = 0; i < f2_ref.size(); ++i) f2_ref[i] = bf16_u16_to_f32(f2.frames_bf16[i]);
  assert_parity("SenseVoice B=1 vs B=2 item 1",
                compare_f32_vs_bf16(f2_ref.data(), fb[1].frames_bf16.data(), f2_ref.size()),
                0.5, 0.9999);

  const auto steps = enc.encode_lfr_steps(lfrs, /*hop_lfr=*/6, /*lookahead_lfr=*/0);
  const auto win0 = enc.encode_single_window(lfrs.data(), 6, 6, 0);
  if (steps.empty()) {
    std::fprintf(stderr, "FAIL: SenseVoice encode_lfr_steps returned empty!\n");
    std::exit(1);
  }
  std::vector<float> s0_ac(v4::kSvHiddenDim), s0_pr(v4::kSvHiddenDim * 2);
  for (int i = 0; i < v4::kSvHiddenDim; ++i) s0_ac[i] = bf16_u16_to_f32(steps[0].acoustic_bf16[i]);
  for (int i = 0; i < v4::kSvHiddenDim * 2; ++i) s0_pr[i] = bf16_u16_to_f32(steps[0].prefix_bf16[i]);
  assert_parity("SenseVoice step0 vs single_window acoustic",
                compare_f32_vs_bf16(s0_ac.data(), win0.acoustic_bf16.data(), s0_ac.size()),
                0.5, 0.9999);
  assert_parity("SenseVoice step0 vs single_window prefix",
                compare_f32_vs_bf16(s0_pr.data(), win0.prefix_bf16.data(), s0_pr.size()),
                0.5, 0.9999);
  std::printf("  [sv-ok]  Legacy SenseVoice-Small passed (lfr=%zu, steps=%zu, has_ctc=%d)\n",
              lfrs.size(), steps.size(), int(enc.has_ctc_head()));
}

}  // namespace

int main() {
  const fs::path tmp_dir = fs::temp_directory_path() / "rwkv_ear_parity_test_dir";
  fs::create_directories(tmp_dir);

  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } cleanup{tmp_dir};

  // 1. Synthetic 12-Layer RWKV-7 Causal Ear + CTC + Directory Resolution
  const fs::path syn_ear_st = tmp_dir / "rwkv7_ear_bilingual.safetensors";
  build_synthetic_ear_safetensors(syn_ear_st.string(), /*include_ctc=*/true);
  verify_ear_safetensors_parity("Synthetic 12L RWKV-7 Ear (direct file)", syn_ear_st.string());

  {
    // Verify directory auto-discovery of `rwkv7_ear_bilingual.safetensors`
    v4::SenseVoiceHipEncoder dir_enc(tmp_dir.string(), /*max_batch=*/4, /*load_ctc=*/false);
    if (!dir_enc.is_rwkv_causal_ear() || dir_enc.has_ctc_head()) {
      std::fprintf(stderr, "FAIL: Directory auto-discovery of rwkv7_ear_bilingual.safetensors failed!\n");
      return 1;
    }
    std::printf("\n  [dir-ok] Directory auto-discovery of rwkv7_ear_bilingual.safetensors verified!\n");
  }

  // 2. Real Pretrained `models/rwkv7-g1d-0.1b-20260129-ctx8192.pth` 12-Layer RWKV-7 Backbone Parity
  const fs::path real_pth = "models/rwkv7-g1d-0.1b-20260129-ctx8192.pth";
  const fs::path pth_ear_st = tmp_dir / "rwkv7_ear_from_0p1b.safetensors";
  if (build_pretrained_0p1b_ear_safetensors(real_pth.string(), pth_ear_st.string())) {
    verify_ear_safetensors_parity("Pretrained rwkv7-g1d-0.1b 12L Ear", pth_ear_st.string());
  } else {
    std::printf("\n  [skip]   %s not found; skipped pretrained 0.1B test\n", real_pth.string().c_str());
  }

  // 3. Legacy SenseVoice-Small Regression Verification (Synthetic + Real Checkpoint if present)
  const fs::path syn_sv_st = tmp_dir / "synthetic_sensevoice.safetensors";
  build_synthetic_sensevoice_safetensors(syn_sv_st.string());
  verify_sensevoice_legacy_mode(syn_sv_st.string(), "Synthetic SenseVoice-Small");

  const fs::path real_sv_dir = "models/sensevoice_enc_12p5hz";
  if (fs::exists(real_sv_dir / "sensevoice_encoder_512.safetensors")) {
    verify_sensevoice_legacy_mode(real_sv_dir.string(), "Real SenseVoice-Small 70L");
  }

  std::printf("\nALL RWKV-7 CAUSAL EAR PARITY & SENSEVOICE REGRESSION TESTS PASSED!\n");
  return 0;
}
