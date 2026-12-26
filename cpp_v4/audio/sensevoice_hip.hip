#include "audio/sensevoice_hip.hpp"

#include "rwkv/bf16_training/ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace v4 {
static_assert(sizeof(bf16) == sizeof(uint16_t), "Expected 16-bit BF16 storage");

namespace {

using rwkv_bf16_training::DeviceBuffer;
using rwkv_bf16_training::gpu_check;
using rwkv_bf16_training::rwkv7_v3a_linear_bf16_orig_launch;

constexpr int kHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kFfnDim = 2048;
constexpr int kFsmnKernel = 11;
constexpr int kFsmnPad = 5;
constexpr float kLnEps = 1.0e-5f;
constexpr float kPi = 3.14159265358979323846f;

// ---------------------------------------------------------------------------
// Zero-dependency Safetensors Loader (F16, BF16, F32)
// ---------------------------------------------------------------------------

inline float f16_to_f32_host(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x03ffu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03ffu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

struct StTensorMeta {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0;
  uint64_t end = 0;
};

struct SafeTensorsReader {
  std::string path;
  uint64_t file_size = 0;
  uint64_t base_offset = 0;
  std::map<std::string, StTensorMeta> entries;

  explicit SafeTensorsReader(const std::string& p) : path(p) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
      throw std::runtime_error("SenseVoiceHipEncoder: cannot open " + path);
    }
    const auto end_pos = f.tellg();
    if (end_pos < 8) {
      throw std::runtime_error("SenseVoiceHipEncoder: safetensors file too small: " + path);
    }
    file_size = static_cast<uint64_t>(end_pos);
    f.seekg(0, std::ios::beg);
    if (!f) {
      throw std::runtime_error("SenseVoiceHipEncoder: seekg failed on " + path);
    }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || f.gcount() != 8 || hdr_len == 0 || hdr_len > (64ULL << 20) ||
        hdr_len > file_size - 8ULL) {
      throw std::runtime_error("SenseVoiceHipEncoder: invalid safetensors header: " + path);
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
    if (!f || static_cast<uint64_t>(f.gcount()) != hdr_len) {
      throw std::runtime_error("SenseVoiceHipEncoder: truncated safetensors header: " + path);
    }
    base_offset = 8ULL + hdr_len;
    parse_header(hdr);
  }

  void parse_header(const std::string& s) {
    size_t i = 0;
    auto skip_ws = [&]() {
      while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    };
    auto read_str = [&]() -> std::string {
      skip_ws();
      if (i >= s.size() || s[i] != '"') throw std::runtime_error("safetensors JSON: expected string");
      ++i;
      std::string out;
      while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
          ++i;
          out.push_back(s[i++]);
        } else {
          out.push_back(s[i++]);
        }
      }
      if (i >= s.size()) throw std::runtime_error("safetensors JSON: unterminated string");
      ++i;
      return out;
    };
    auto read_u64 = [&]() -> uint64_t {
      skip_ws();
      const size_t start = i;
      uint64_t v = 0;
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        const uint64_t d = static_cast<uint64_t>(s[i++] - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) {
          throw std::runtime_error("safetensors JSON: integer overflow in " + path);
        }
        v = v * 10ULL + d;
      }
      if (i == start) {
        throw std::runtime_error("safetensors JSON: expected integer in " + path);
      }
      return v;
    };
    std::function<void()> skip_val = [&]() {
      skip_ws();
      if (i >= s.size()) return;
      if (s[i] == '"') {
        (void)read_str();
      } else if (s[i] == '{') {
        ++i;
        skip_ws();
        while (i < s.size() && s[i] != '}') {
          (void)read_str();
          skip_ws();
          if (i < s.size() && s[i] == ':') ++i;
          skip_val();
          skip_ws();
          if (i < s.size() && s[i] == ',') ++i;
          skip_ws();
        }
        if (i < s.size()) ++i;
      } else if (s[i] == '[') {
        ++i;
        skip_ws();
        while (i < s.size() && s[i] != ']') {
          const size_t before = i;
          skip_val();
          skip_ws();
          if (i < s.size() && s[i] == ',') ++i;
          skip_ws();
          if (i == before) throw std::runtime_error("safetensors JSON: malformed array");
        }
        if (i < s.size()) ++i;
      } else {
        const size_t before = i;
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
        if (i == before) throw std::runtime_error("safetensors JSON: unexpected token");
      }
    };

    skip_ws();
    if (i >= s.size() || s[i] != '{') throw std::runtime_error("safetensors JSON: expected '{'");
    ++i;
    skip_ws();
    while (i < s.size() && s[i] != '}') {
      std::string key = read_str();
      skip_ws();
      if (i < s.size() && s[i] == ':') ++i;
      skip_ws();
      if (key == "__metadata__") {
        skip_val();
      } else {
        if (i >= s.size() || s[i] != '{') throw std::runtime_error("safetensors JSON: expected tensor obj");
        ++i;
        StTensorMeta m;
        skip_ws();
        while (i < s.size() && s[i] != '}') {
          std::string fk = read_str();
          skip_ws();
          if (i < s.size() && s[i] == ':') ++i;
          skip_ws();
          if (fk == "dtype") {
            m.dtype = read_str();
          } else if (fk == "shape") {
            if (i >= s.size() || s[i] != '[') {
              throw std::runtime_error("safetensors JSON: expected '[' for shape");
            }
            ++i;
            skip_ws();
            while (i < s.size() && s[i] != ']') {
              const uint64_t dim_u = read_u64();
              if (dim_u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error("safetensors JSON: shape dimension overflow");
              }
              m.shape.push_back(static_cast<int64_t>(dim_u));
              skip_ws();
              if (i < s.size() && s[i] == ',') ++i;
              skip_ws();
            }
            if (i >= s.size() || s[i] != ']') {
              throw std::runtime_error("safetensors JSON: unterminated shape array");
            }
            ++i;
          } else if (fk == "data_offsets") {
            if (i >= s.size() || s[i] != '[') {
              throw std::runtime_error("safetensors JSON: expected '[' for data_offsets");
            }
            ++i;
            m.begin = read_u64();
            skip_ws();
            if (i >= s.size() || s[i] != ',') {
              throw std::runtime_error("safetensors JSON: expected ',' in data_offsets");
            }
            ++i;
            m.end = read_u64();
            skip_ws();
            if (i >= s.size() || s[i] != ']') {
              throw std::runtime_error("safetensors JSON: expected ']' in data_offsets");
            }
            ++i;
          } else {
            skip_val();
          }
          skip_ws();
          if (i < s.size() && s[i] == ',') ++i;
          skip_ws();
        }
        if (i < s.size()) ++i;
        entries[std::move(key)] = std::move(m);
      }
      skip_ws();
      if (i < s.size() && s[i] == ',') ++i;
      skip_ws();
    }
  }

  bool has(const std::string& name) const {
    return entries.find(name) != entries.end();
  }

  size_t validate_and_calc_numel(const std::string& name,
                                 const StTensorMeta& m,
                                 size_t elem_bytes) const {
    if (m.end < m.begin) {
      throw std::runtime_error("SenseVoice safetensors invalid data_offsets (end < begin) for " + name);
    }
    if (base_offset > file_size || m.end > file_size - base_offset) {
      throw std::runtime_error("SenseVoice safetensors data_offsets exceed file_size for " + name);
    }
    const uint64_t nbytes64 = m.end - m.begin;
    if (elem_bytes == 0 || (nbytes64 % static_cast<uint64_t>(elem_bytes)) != 0ULL) {
      throw std::runtime_error("SenseVoice safetensors unaligned byte length for " + name);
    }
    if (nbytes64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        nbytes64 > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
      throw std::runtime_error("SenseVoice safetensors tensor too large for " + name);
    }
    uint64_t numel = 1;
    for (int64_t dim : m.shape) {
      if (dim < 0) {
        throw std::runtime_error("SenseVoice safetensors negative shape dim for " + name);
      }
      const uint64_t udim = static_cast<uint64_t>(dim);
      if (udim == 0ULL) {
        numel = 0ULL;
        break;
      }
      if (numel > std::numeric_limits<uint64_t>::max() / udim) {
        throw std::runtime_error("SenseVoice safetensors shape product overflow for " + name);
      }
      numel *= udim;
    }
    if (numel != nbytes64 / static_cast<uint64_t>(elem_bytes)) {
      throw std::runtime_error("SenseVoice safetensors shape/byte count mismatch for " + name);
    }
    return static_cast<size_t>(numel);
  }

  std::vector<float> load_f32(const std::string& name) const {
    auto it = entries.find(name);
    if (it == entries.end()) {
      throw std::runtime_error("SenseVoice safetensors missing tensor: " + name);
    }
    const auto& m = it->second;
    size_t elem_bytes = 0;
    if (m.dtype == "F32") {
      elem_bytes = 4;
    } else if (m.dtype == "F16" || m.dtype == "BF16") {
      elem_bytes = 2;
    } else {
      throw std::runtime_error("Unsupported safetensors dtype " + m.dtype + " for " + name);
    }
    const size_t numel = validate_and_calc_numel(name, m, elem_bytes);
    const size_t nbytes = numel * elem_bytes;

    std::ifstream f(path, std::ios::binary);
    if (!f) {
      throw std::runtime_error("SenseVoice safetensors cannot open " + path + " for " + name);
    }
    f.seekg(static_cast<std::streamoff>(base_offset + m.begin), std::ios::beg);
    if (!f) {
      throw std::runtime_error("SenseVoice safetensors seekg failed for " + name);
    }
    if (m.dtype == "F32") {
      std::vector<float> out(numel);
      if (nbytes > 0) {
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
        if (!f || static_cast<size_t>(f.gcount()) != nbytes) {
          throw std::runtime_error("SenseVoice safetensors short read for " + name);
        }
      }
      return out;
    }
    if (m.dtype == "F16") {
      std::vector<uint16_t> raw(numel);
      if (nbytes > 0) {
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
        if (!f || static_cast<size_t>(f.gcount()) != nbytes) {
          throw std::runtime_error("SenseVoice safetensors short read for " + name);
        }
      }
      std::vector<float> out(raw.size());
      for (size_t k = 0; k < raw.size(); ++k) out[k] = f16_to_f32_host(raw[k]);
      return out;
    }
    std::vector<uint16_t> raw(numel);
    if (nbytes > 0) {
      f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
      if (!f || static_cast<size_t>(f.gcount()) != nbytes) {
        throw std::runtime_error("SenseVoice safetensors short read for " + name);
      }
    }
    std::vector<float> out(raw.size());
    for (size_t k = 0; k < raw.size(); ++k) {
      bf16 b{};
      std::memcpy(&b, &raw[k], sizeof(b));
      out[k] = to_float(b);
    }
    return out;
  }

  std::vector<bf16> load_bf16(const std::string& name) const {
    auto it = entries.find(name);
    if (it == entries.end()) {
      throw std::runtime_error("SenseVoice safetensors missing tensor: " + name);
    }
    const auto& m = it->second;
    if (m.dtype == "BF16") {
      const size_t numel = validate_and_calc_numel(name, m, 2);
      const size_t nbytes = numel * 2;
      std::ifstream f(path, std::ios::binary);
      if (!f) {
        throw std::runtime_error("SenseVoice safetensors cannot open " + path + " for " + name);
      }
      f.seekg(static_cast<std::streamoff>(base_offset + m.begin), std::ios::beg);
      if (!f) {
        throw std::runtime_error("SenseVoice safetensors seekg failed for " + name);
      }
      std::vector<bf16> out(numel);
      if (nbytes > 0) {
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
        if (!f || static_cast<size_t>(f.gcount()) != nbytes) {
          throw std::runtime_error("SenseVoice safetensors short read for " + name);
        }
      }
      return out;
    }
    auto f = load_f32(name);
    std::vector<bf16> out(f.size());
    for (size_t k = 0; k < f.size(); ++k) out[k] = to_bf16(f[k]);
    return out;
  }
};

// ---------------------------------------------------------------------------
// Fast Radix-2 512-point Real FFT for Kaldi Power Spectrum
// ---------------------------------------------------------------------------

struct Radix2FFT512 {
  static constexpr int N = 512;
  uint16_t bitrev[N];
  float tw_cos[N / 2];
  float tw_sin[N / 2];

  Radix2FFT512() {
    for (int i = 0; i < N; ++i) {
      int r = 0, x = i;
      for (int b = 0; b < 9; ++b) {
        r = (r << 1) | (x & 1);
        x >>= 1;
      }
      bitrev[i] = static_cast<uint16_t>(r);
    }
    for (int k = 0; k < N / 2; ++k) {
      const double ang = -2.0 * static_cast<double>(kPi) * k / static_cast<double>(N);
      tw_cos[k] = static_cast<float>(std::cos(ang));
      tw_sin[k] = static_cast<float>(std::sin(ang));
    }
  }

  void power_spectrum_400(const float* in400, float* out257) const {
    float re[N];
    float im[N];
    for (int i = 0; i < N; ++i) {
      const int r = bitrev[i];
      re[r] = (i < 400) ? in400[i] : 0.0f;
      im[r] = 0.0f;
    }
    for (int len = 2; len <= N; len <<= 1) {
      const int half = len >> 1;
      const int step = N / len;
      for (int i = 0; i < N; i += len) {
        for (int j = 0; j < half; ++j) {
          const int idx = j * step;
          const float wr = tw_cos[idx];
          const float wi = tw_sin[idx];
          const int u = i + j;
          const int v = u + half;
          const float tr = wr * re[v] - wi * im[v];
          const float ti = wr * im[v] + wi * re[v];
          re[v] = re[u] - tr;
          im[v] = im[u] - ti;
          re[u] += tr;
          im[u] += ti;
        }
      }
    }
    for (int k = 0; k < 257; ++k) {
      out257[k] = re[k] * re[k] + im[k] * im[k];
    }
  }
};

// ---------------------------------------------------------------------------
// GPU Kernels (Unified HIP & CUDA via rwkv_bf16_training runtime)
// ---------------------------------------------------------------------------

// Note: `x` and `y` may alias in-place (`d_x.p -> d_x.p`), so `__restrict__` MUST NOT be put on `x`/`y`.
__global__ void sv_ln_bf16_kernel(
    const bf16* x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    bf16* y,
    int C) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const bf16* xr = x + static_cast<size_t>(row) * C;
  bf16* yr = y + static_cast<size_t>(row) * C;

  __shared__ float s_buf[256];
  float sum = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) sum += to_float(xr[c]);
  s_buf[tid] = sum;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float mean = s_buf[0] / static_cast<float>(C);

  float var = 0.0f;
  for (int c = tid; c < C; c += blockDim.x) {
    const float d = to_float(xr[c]) - mean;
    var += d * d;
  }
  s_buf[tid] = var;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) s_buf[tid] += s_buf[tid + st];
    __syncthreads();
  }
  const float inv_std = rsqrtf(s_buf[0] / static_cast<float>(C) + kLnEps);
  for (int c = tid; c < C; c += blockDim.x) {
    const float v = (to_float(xr[c]) - mean) * inv_std * w[c] + b[c];
    yr[c] = to_bf16(v);
  }
}

__global__ void sv_split_qkv_bias_bf16_kernel(
    const bf16* __restrict__ qkv,
    const float* __restrict__ bias,
    const uint8_t* __restrict__ valid_mask,  // [B * L], optional
    bf16* __restrict__ q_out,
    bf16* __restrict__ k_out,
    bf16* __restrict__ v_out,
    bf16* __restrict__ v_masked_out,
    int total_rows) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(total_rows) * kSvHiddenDim;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / kSvHiddenDim);
  const int c = static_cast<int>(idx % kSvHiddenDim);
  const size_t base = static_cast<size_t>(row) * (3 * kSvHiddenDim);
  const float qv = to_float(qkv[base + c]) + bias[c];
  const float kv = to_float(qkv[base + kSvHiddenDim + c]) + bias[kSvHiddenDim + c];
  const float vv = to_float(qkv[base + 2 * kSvHiddenDim + c]) + bias[2 * kSvHiddenDim + c];
  q_out[idx] = to_bf16(qv);
  k_out[idx] = to_bf16(kv);
  v_out[idx] = to_bf16(vv);
  const bool valid = (!valid_mask || valid_mask[row] != 0);
  v_masked_out[idx] = valid ? to_bf16(vv) : to_bf16(0.0f);
}

__global__ void sv_fsmn_depthwise_bf16_kernel(
    const bf16* __restrict__ v_masked,  // [B, L, 512]
    const float* __restrict__ fsmn_w,   // [512, 11]
    bf16* __restrict__ fsmn_out,        // [B, L, 512]
    int B,
    int L) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(B) * L * kSvHiddenDim;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % kSvHiddenDim);
  const size_t row = idx / kSvHiddenDim;
  const int b = static_cast<int>(row / L);
  const int t = static_cast<int>(row % L);
  const float* w = fsmn_w + static_cast<size_t>(c) * kFsmnKernel;
  float sum = to_float(v_masked[idx]);  // skip connection
  const size_t b_base = static_cast<size_t>(b) * L;
  for (int k = 0; k < kFsmnKernel; ++k) {
    const int src_t = t + k - kFsmnPad;
    if (src_t >= 0 && src_t < L) {
      sum += w[k] * to_float(v_masked[(b_base + src_t) * kSvHiddenDim + c]);
    }
  }
  fsmn_out[idx] = to_bf16(sum);
}

// Grid: (L, kHeads=8, B), Block: 64 threads (1 thread per head_dim d in 0..63)
__global__ void sv_mha_sdpa_bf16_kernel(
    const bf16* __restrict__ q,            // [B, L, 512]
    const bf16* __restrict__ k,            // [B, L, 512]
    const bf16* __restrict__ v,            // [B, L, 512]
    const uint8_t* __restrict__ valid_mask, // [B, L] or nullptr
    bf16* __restrict__ ctx_out,            // [B, L, 512]
    int L) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int d = threadIdx.x;
  if (t >= L || h >= kHeads || d >= kHeadDim) return;

  __shared__ float s_scores[kSvMaxSeqLen];
  __shared__ float s_red[64];

  const size_t b_row = static_cast<size_t>(b) * L;
  const size_t q_off = (b_row + t) * kSvHiddenDim + h * kHeadDim + d;
  const float q_val = to_float(q[q_off]) * 0.125f;  // 1/sqrt(64)
  float max_score = -1.0e30f;

  for (int s = 0; s < L; ++s) {
    const bool ok = (!valid_mask || valid_mask[b_row + s] != 0);
    if (!ok) {
      if (d == 0) s_scores[s] = -1.0e30f;
      __syncthreads();
      continue;
    }
    const size_t k_off = (b_row + s) * kSvHiddenDim + h * kHeadDim + d;
    s_red[d] = q_val * to_float(k[k_off]);
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
      if (d < st) s_red[d] += s_red[d + st];
      __syncthreads();
    }
    if (d == 0) {
      s_scores[s] = s_red[0];
    }
    __syncthreads();
    if (s_scores[s] > max_score) max_score = s_scores[s];
  }

  if (d == 0) {
    float denom = 0.0f;
    for (int s = 0; s < L; ++s) {
      if (valid_mask && valid_mask[b_row + s] == 0) {
        s_scores[s] = 0.0f;
      } else {
        const float e = expf(s_scores[s] - max_score);
        s_scores[s] = e;
        denom += e;
      }
    }
    const float inv = 1.0f / fmaxf(denom, 1.0e-12f);
    for (int s = 0; s < L; ++s) s_scores[s] *= inv;
  }
  __syncthreads();

  float out_v = 0.0f;
  for (int s = 0; s < L; ++s) {
    const float w = s_scores[s];
    if (w != 0.0f) {
      out_v += w * to_float(v[(b_row + s) * kSvHiddenDim + h * kHeadDim + d]);
    }
  }
  ctx_out[q_off] = to_bf16(out_v);
}

__global__ void sv_add_bias_fsmn_res_bf16_kernel(
    const bf16* __restrict__ proj,
    const float* __restrict__ bias,
    const bf16* __restrict__ fsmn,
    const bf16* __restrict__ residual,  // nullptr for enc0
    bf16* __restrict__ out,
    size_t n_elems) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_elems) return;
  const int c = static_cast<int>(i % kSvHiddenDim);
  float v = to_float(proj[i]) + bias[c] + to_float(fsmn[i]);
  if (residual) v += to_float(residual[i]);
  out[i] = to_bf16(v);
}

__global__ void sv_bias_relu_bf16_kernel(
    bf16* __restrict__ x,
    const float* __restrict__ bias,
    size_t n_elems,
    int C) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_elems) return;
  const float v = to_float(x[i]) + bias[i % C];
  x[i] = to_bf16(v > 0.0f ? v : 0.0f);
}

__global__ void sv_bias_res_bf16_kernel(
    const bf16* __restrict__ x,
    const float* __restrict__ bias,
    bf16* __restrict__ dst_residual,
    size_t n_elems,
    int C) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_elems) return;
  const float v = to_float(dst_residual[i]) + to_float(x[i]) + bias[i % C];
  dst_residual[i] = to_bf16(v);
}

__global__ void sv_ctc_argmax_bf16_kernel(
    const bf16* __restrict__ logits,  // [T, vocab_padded]
    const float* __restrict__ bias,   // [vocab]
    int vocab,
    int vocab_padded,
    int32_t* __restrict__ out_ids) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const bf16* lr = logits + static_cast<size_t>(row) * vocab_padded;
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];

  float best_v = -1.0e30f;
  int32_t best_i = 0;
  for (int v = tid; v < vocab; v += blockDim.x) {
    const float val = to_float(lr[v]) + bias[v];
    if (val > best_v) {
      best_v = val;
      best_i = v;
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st && s_val[tid + st] > s_val[tid]) {
      s_val[tid] = s_val[tid + st];
      s_idx[tid] = s_idx[tid + st];
    }
    __syncthreads();
  }
  if (tid == 0) out_ids[row] = s_idx[0];
}

// Extracts x[1:3] -> d_prefix_out[1024] and mean-pools x[p_lo..p_hi) -> d_acoustic_out[512] on GPU.
__global__ void sv_extract_window_pool_bf16_kernel(
    const bf16* __restrict__ d_x,
    int p_lo,
    int p_hi,
    bf16* __restrict__ d_acoustic_out,
    bf16* __restrict__ d_prefix_out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kSvHiddenDim) return;
  d_prefix_out[c] = d_x[static_cast<size_t>(1) * kSvHiddenDim + c];
  d_prefix_out[kSvHiddenDim + c] = d_x[static_cast<size_t>(2) * kSvHiddenDim + c];
  const int cnt = (p_hi > p_lo) ? (p_hi - p_lo) : 1;
  float acc = 0.0f;
  for (int pos = p_lo; pos < p_hi; ++pos) {
    acc += to_float(d_x[static_cast<size_t>(pos) * kSvHiddenDim + c]);
  }
  d_acoustic_out[c] = to_bf16(acc / static_cast<float>(cnt));
}

template <typename T>
void upload_vec(DeviceBuffer<T>& dst, const std::vector<T>& src, const char* lbl) {
  dst.resize(src.size(), lbl);
  if (!src.empty()) {
    gpu_check(cudaMemcpy(dst.p, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice), lbl);
  }
}

struct SanmBlockGpu {
  int in_dim = kSvHiddenDim;
  DeviceBuffer<float> norm1_w, norm1_b;
  DeviceBuffer<bf16> qkv_w;
  DeviceBuffer<float> qkv_b;
  DeviceBuffer<float> fsmn_w;
  DeviceBuffer<bf16> out_w;
  DeviceBuffer<float> out_b;
  DeviceBuffer<float> norm2_w, norm2_b;
  DeviceBuffer<bf16> ffn_w1;
  DeviceBuffer<float> ffn_b1;
  DeviceBuffer<bf16> ffn_w2;
  DeviceBuffer<float> ffn_b2;

  void load(const SafeTensorsReader& st, const std::string& prefix, int input_dim) {
    in_dim = input_dim;
    upload_vec(norm1_w, st.load_f32(prefix + "norm1.weight"), "sv norm1_w");
    upload_vec(norm1_b, st.load_f32(prefix + "norm1.bias"), "sv norm1_b");
    upload_vec(qkv_w, st.load_bf16(prefix + "self_attn.linear_q_k_v.weight"), "sv qkv_w");
    upload_vec(qkv_b, st.load_f32(prefix + "self_attn.linear_q_k_v.bias"), "sv qkv_b");
    upload_vec(fsmn_w, st.load_f32(prefix + "self_attn.fsmn_block.weight"), "sv fsmn_w");
    upload_vec(out_w, st.load_bf16(prefix + "self_attn.linear_out.weight"), "sv out_w");
    upload_vec(out_b, st.load_f32(prefix + "self_attn.linear_out.bias"), "sv out_b");
    upload_vec(norm2_w, st.load_f32(prefix + "norm2.weight"), "sv norm2_w");
    upload_vec(norm2_b, st.load_f32(prefix + "norm2.bias"), "sv norm2_b");
    upload_vec(ffn_w1, st.load_bf16(prefix + "feed_forward.w_1.weight"), "sv ffn_w1");
    upload_vec(ffn_b1, st.load_f32(prefix + "feed_forward.w_1.bias"), "sv ffn_b1");
    upload_vec(ffn_w2, st.load_bf16(prefix + "feed_forward.w_2.weight"), "sv ffn_w2");
    const std::string b2_key = st.has(prefix + "feed_forward.w_2.bias")
                                   ? (prefix + "feed_forward.w_2.bias")
                                   : (prefix + "feed_forward.bias");
    upload_vec(ffn_b2, st.load_f32(b2_key), "sv ffn_b2");
  }
};

}  // namespace

struct SenseVoiceHipEncoder::Impl {
  int max_batch = 64;
  float xscale = 22.627417f;
  int left_ctx_lfr = 40;
  int max_pe_len = 512;

  std::vector<float> query_prefix;   // [4 * 560]
  std::vector<float> sinusoidal_pe;  // [max_pe * 560]
  std::vector<float> mel_banks;      // [80 * 257]
  std::vector<float> povey_window;   // [400]
  std::vector<float> cmvn_neg_mean;  // [560]
  std::vector<float> cmvn_inv_std;   // [560]
  Radix2FFT512 fft;

  SanmBlockGpu enc0;
  std::vector<SanmBlockGpu> encoders;
  DeviceBuffer<float> after_norm_w, after_norm_b;
  std::vector<SanmBlockGpu> tp_encoders;
  DeviceBuffer<float> tp_norm_w, tp_norm_b;

  bool has_ctc = false;
  int ctc_vocab = 0;
  int ctc_vocab_padded = 0;
  DeviceBuffer<bf16> ctc_w;
  DeviceBuffer<float> ctc_b;

  // Dynamic GPU workspaces sized on demand
  size_t workspace_cap_rows = 0;
  DeviceBuffer<bf16> d_in560, d_x, d_norm, d_qkv, d_q, d_k, d_v, d_vmask, d_fsmn, d_ctx, d_proj, d_ffn;
  DeviceBuffer<uint8_t> d_valid;
  DeviceBuffer<bf16> d_ctc_logits;
  DeviceBuffer<int32_t> d_ctc_ids;

  // Dual-bucket cached GPU Graphs for B=1 fixed-shape streaming windows (L_pad == 28 and L_pad == 62)
#if defined(__HIP_PLATFORM_AMD__) || defined(RWKV_USE_HIP)
  using SvGraphExec_t = hipGraphExec_t;
#else
  using SvGraphExec_t = cudaGraphExec_t;
#endif

  struct SingleGraphSlot {
    SvGraphExec_t exec = nullptr;
    int L = 0;
    cudaStream_t stream = nullptr;
    std::array<const void*, 13> bound_ptrs{};

    void destroy() noexcept {
      if (exec) {
#if defined(__HIP_PLATFORM_AMD__) || defined(RWKV_USE_HIP)
        (void)hipGraphExecDestroy(exec);
#else
        (void)cudaGraphExecDestroy(exec);
#endif
        exec = nullptr;
      }
      L = 0;
      stream = nullptr;
      bound_ptrs.fill(nullptr);
    }
  };

  std::array<SingleGraphSlot, 2> single_graphs;  // [0]: L_pad == 28, [1]: L_pad == 62
  bool single_graph_failed = false;

  std::array<const void*, 13> current_workspace_ptrs() const noexcept {
    return {
        static_cast<const void*>(d_in560.p),
        static_cast<const void*>(d_x.p),
        static_cast<const void*>(d_norm.p),
        static_cast<const void*>(d_qkv.p),
        static_cast<const void*>(d_q.p),
        static_cast<const void*>(d_k.p),
        static_cast<const void*>(d_v.p),
        static_cast<const void*>(d_vmask.p),
        static_cast<const void*>(d_fsmn.p),
        static_cast<const void*>(d_ctx.p),
        static_cast<const void*>(d_proj.p),
        static_cast<const void*>(d_ffn.p),
        static_cast<const void*>(d_valid.p),
    };
  }

  bool has_any_graph() const noexcept {
    return single_graphs[0].exec != nullptr || single_graphs[1].exec != nullptr;
  }

  void destroy_all_graphs(bool sync_first = false) noexcept {
    if (sync_first && has_any_graph()) {
      (void)cudaDeviceSynchronize();
    }
    for (auto& slot : single_graphs) {
      slot.destroy();
    }
  }

  ~Impl() { destroy_all_graphs(/*sync_first=*/true); }

  explicit Impl(const std::string& st_path_in, int max_b, bool load_ctc, bool load_tp_encoders)
      : max_batch(std::max(1, max_b)) {
    std::string st_path = st_path_in;
    if (std::filesystem::is_directory(st_path)) {
      st_path = (std::filesystem::path(st_path) / "sensevoice_encoder_512.safetensors").string();
    }
    SafeTensorsReader st(st_path);
    const auto meta = st.load_f32("frontend.meta");
    if (meta.size() >= 2) {
      xscale = meta[0];
      left_ctx_lfr = std::clamp(static_cast<int>(std::lround(meta[1])), 4, 58);
    }
    const int num_enc = (meta.size() >= 4) ? static_cast<int>(std::lround(meta[3])) : 49;
    const int num_tp = (meta.size() >= 5) ? static_cast<int>(std::lround(meta[4])) : 20;
    if (num_enc < 0 || num_enc > 256 || num_tp < 0 || num_tp > 256) {
      throw std::runtime_error("SenseVoiceHipEncoder: invalid layer counts in frontend.meta");
    }

    query_prefix = st.load_f32("frontend.query_prefix");
    if (query_prefix.size() != static_cast<size_t>(kSvPrefixTokens) * kSvLfrDim) {
      throw std::runtime_error("SenseVoiceHipEncoder: unexpected frontend.query_prefix size");
    }
    sinusoidal_pe = st.load_f32("frontend.sinusoidal_pe");
    if (sinusoidal_pe.empty() || (sinusoidal_pe.size() % static_cast<size_t>(kSvLfrDim)) != 0) {
      throw std::runtime_error("SenseVoiceHipEncoder: invalid frontend.sinusoidal_pe size");
    }
    max_pe_len = static_cast<int>(sinusoidal_pe.size() / kSvLfrDim);
    if (max_pe_len < 1) {
      throw std::runtime_error("SenseVoiceHipEncoder: max_pe_len must be >= 1");
    }
    mel_banks = st.load_f32("frontend.mel_banks");
    if (mel_banks.size() != 80ULL * 257ULL) {
      throw std::runtime_error("SenseVoiceHipEncoder: unexpected frontend.mel_banks size");
    }
    povey_window = st.load_f32("frontend.window");
    if (povey_window.size() != 400ULL) {
      throw std::runtime_error("SenseVoiceHipEncoder: unexpected frontend.window size");
    }
    cmvn_neg_mean = st.load_f32("frontend.cmvn_neg_mean");
    cmvn_inv_std = st.load_f32("frontend.cmvn_inv_std");
    if (cmvn_neg_mean.size() != static_cast<size_t>(kSvLfrDim) ||
        cmvn_inv_std.size() != static_cast<size_t>(kSvLfrDim)) {
      throw std::runtime_error("SenseVoiceHipEncoder: unexpected frontend.cmvn_* size");
    }

    enc0.load(st, "encoder.encoders0.0.", kSvLfrDim);
    encoders.resize(num_enc);
    for (int i = 0; i < num_enc; ++i) {
      encoders[i].load(st, "encoder.encoders." + std::to_string(i) + ".", kSvHiddenDim);
    }
    upload_vec(after_norm_w, st.load_f32("encoder.after_norm.weight"), "sv after_norm_w");
    upload_vec(after_norm_b, st.load_f32("encoder.after_norm.bias"), "sv after_norm_b");
    if (after_norm_w.n != static_cast<size_t>(kSvHiddenDim) ||
        after_norm_b.n != static_cast<size_t>(kSvHiddenDim)) {
      throw std::runtime_error("SenseVoiceHipEncoder: invalid encoder.after_norm size");
    }

    if (load_tp_encoders && num_tp > 0) {
      tp_encoders.resize(num_tp);
      for (int i = 0; i < num_tp; ++i) {
        tp_encoders[i].load(st, "encoder.tp_encoders." + std::to_string(i) + ".", kSvHiddenDim);
      }
      upload_vec(tp_norm_w, st.load_f32("encoder.tp_norm.weight"), "sv tp_norm_w");
      upload_vec(tp_norm_b, st.load_f32("encoder.tp_norm.bias"), "sv tp_norm_b");
      if (tp_norm_w.n != static_cast<size_t>(kSvHiddenDim) ||
          tp_norm_b.n != static_cast<size_t>(kSvHiddenDim)) {
        throw std::runtime_error("SenseVoiceHipEncoder: invalid encoder.tp_norm size");
      }
    }

    if (load_ctc && st.has("ctc.weight") && st.has("ctc.bias")) {
      auto cb = st.load_f32("ctc.bias");
      auto cw = st.load_bf16("ctc.weight");
      ctc_vocab = static_cast<int>(cb.size());
      if (ctc_vocab <= 0 || cw.size() != static_cast<size_t>(ctc_vocab) * kSvHiddenDim) {
        throw std::runtime_error("SenseVoiceHipEncoder: mismatched ctc.weight / ctc.bias shape");
      }
      ctc_vocab_padded = (ctc_vocab + 7) & ~7;
      if (ctc_vocab_padded != ctc_vocab) {
        cw.resize(static_cast<size_t>(ctc_vocab_padded) * kSvHiddenDim, to_bf16(0.0f));
      }
      upload_vec(ctc_w, cw, "sv ctc_w");
      upload_vec(ctc_b, cb, "sv ctc_b");
      has_ctc = true;
    }

    // Pre-allocate workspace up to at least (max(1, max_batch), 62) so streaming L_pad=28 -> 62
    // transition never reallocates device buffers or invalidates captured graphs.
    ensure_workspace(std::max(1, max_batch), 62);
  }

  void ensure_workspace(int B, int L) {
    if (B <= 0 || L <= 0) return;
    const size_t rows = static_cast<size_t>(B) * static_cast<size_t>(L);
    const bool need_realloc =
        (rows > workspace_cap_rows) ||
        (d_in560.n < rows * kSvLfrDim) ||
        (d_x.n < rows * kSvHiddenDim) ||
        (d_norm.n < rows * kSvLfrDim) ||
        (d_qkv.n < rows * 3 * kSvHiddenDim) ||
        (d_q.n < rows * kSvHiddenDim) ||
        (d_k.n < rows * kSvHiddenDim) ||
        (d_v.n < rows * kSvHiddenDim) ||
        (d_vmask.n < rows * kSvHiddenDim) ||
        (d_fsmn.n < rows * kSvHiddenDim) ||
        (d_ctx.n < rows * kSvHiddenDim) ||
        (d_proj.n < rows * kSvHiddenDim) ||
        (d_ffn.n < rows * kFfnDim) ||
        (d_valid.n < rows);
    if (!need_realloc) return;

    // Synchronize and destroy all cached graph execs BEFORE freeing/reallocating bound buffers!
    destroy_all_graphs(/*sync_first=*/true);

    const size_t new_rows = std::max(rows, workspace_cap_rows);
    d_in560.resize(new_rows * kSvLfrDim, "sv d_in560");
    d_x.resize(new_rows * kSvHiddenDim, "sv d_x");
    d_norm.resize(new_rows * kSvLfrDim, "sv d_norm");
    d_qkv.resize(new_rows * 3 * kSvHiddenDim, "sv d_qkv");
    d_q.resize(new_rows * kSvHiddenDim, "sv d_q");
    d_k.resize(new_rows * kSvHiddenDim, "sv d_k");
    d_v.resize(new_rows * kSvHiddenDim, "sv d_v");
    d_vmask.resize(new_rows * kSvHiddenDim, "sv d_vmask");
    d_fsmn.resize(new_rows * kSvHiddenDim, "sv d_fsmn");
    d_ctx.resize(new_rows * kSvHiddenDim, "sv d_ctx");
    d_proj.resize(new_rows * kSvHiddenDim, "sv d_proj");
    d_ffn.resize(new_rows * kFfnDim, "sv d_ffn");
    d_valid.resize(new_rows, "sv d_valid");
    workspace_cap_rows = new_rows;
  }

  void run_block(cudaStream_t stream,
                 int B,
                 int L,
                 const SanmBlockGpu& blk,
                 const bf16* x_in,
                 bool has_residual,
                 const uint8_t* valid_mask,
                 bf16* x_out,
                 bool capturing) {
    const int rows = B * L;
    const size_t elems_512 = static_cast<size_t>(rows) * kSvHiddenDim;
    const size_t elems_ffn = static_cast<size_t>(rows) * kFfnDim;
    auto check_launch = [&](const char* what) {
      if (!capturing) gpu_check(cudaGetLastError(), what);
    };

    sv_ln_bf16_kernel<<<rows, 256, 0, stream>>>(x_in, blk.norm1_w.p, blk.norm1_b.p, d_norm.p, blk.in_dim);
    check_launch("sv norm1");
    rwkv7_v3a_linear_bf16_orig_launch(stream, rows, blk.in_dim, 3 * kSvHiddenDim, d_norm.p, blk.qkv_w.p, d_qkv.p);
    check_launch("sv qkv linear");

    sv_split_qkv_bias_bf16_kernel<<<static_cast<int>((elems_512 + 255) / 256), 256, 0, stream>>>(
        d_qkv.p, blk.qkv_b.p, valid_mask, d_q.p, d_k.p, d_v.p, d_vmask.p, rows);
    check_launch("sv split_qkv");

    sv_fsmn_depthwise_bf16_kernel<<<static_cast<int>((elems_512 + 255) / 256), 256, 0, stream>>>(
        d_vmask.p, blk.fsmn_w.p, d_fsmn.p, B, L);
    check_launch("sv fsmn");

    const dim3 sdpa_grid(L, kHeads, B);
    sv_mha_sdpa_bf16_kernel<<<sdpa_grid, kHeadDim, 0, stream>>>(
        d_q.p, d_k.p, d_v.p, valid_mask, d_ctx.p, L);
    check_launch("sv mha_sdpa");

    rwkv7_v3a_linear_bf16_orig_launch(stream, rows, kSvHiddenDim, kSvHiddenDim, d_ctx.p, blk.out_w.p, d_proj.p);
    check_launch("sv out linear");

    sv_add_bias_fsmn_res_bf16_kernel<<<static_cast<int>((elems_512 + 255) / 256), 256, 0, stream>>>(
        d_proj.p, blk.out_b.p, d_fsmn.p, has_residual ? x_in : nullptr, x_out, elems_512);
    check_launch("sv add_bias_fsmn_res");

    sv_ln_bf16_kernel<<<rows, 256, 0, stream>>>(x_out, blk.norm2_w.p, blk.norm2_b.p, d_norm.p, kSvHiddenDim);
    check_launch("sv norm2");
    rwkv7_v3a_linear_bf16_orig_launch(stream, rows, kSvHiddenDim, kFfnDim, d_norm.p, blk.ffn_w1.p, d_ffn.p);
    check_launch("sv ffn_w1");
    sv_bias_relu_bf16_kernel<<<static_cast<int>((elems_ffn + 255) / 256), 256, 0, stream>>>(
        d_ffn.p, blk.ffn_b1.p, elems_ffn, kFfnDim);
    check_launch("sv bias_relu");
    rwkv7_v3a_linear_bf16_orig_launch(stream, rows, kFfnDim, kSvHiddenDim, d_ffn.p, blk.ffn_w2.p, d_proj.p);
    check_launch("sv ffn_w2");
    sv_bias_res_bf16_kernel<<<static_cast<int>((elems_512 + 255) / 256), 256, 0, stream>>>(
        d_proj.p, blk.ffn_b2.p, x_out, elems_512, kSvHiddenDim);
    check_launch("sv bias_res");
  }

  void enqueue_all_layers(cudaStream_t stream, int B, int L, const uint8_t* vmask, bool capturing = false) {
    const int rows = B * L;
    run_block(stream, B, L, enc0, d_in560.p, false, vmask, d_x.p, capturing);
    for (const auto& blk : encoders) {
      run_block(stream, B, L, blk, d_x.p, true, vmask, d_x.p, capturing);
    }
    sv_ln_bf16_kernel<<<rows, 256, 0, stream>>>(d_x.p, after_norm_w.p, after_norm_b.p, d_x.p, kSvHiddenDim);
    if (!capturing) gpu_check(cudaGetLastError(), "sv after_norm");
    if (!tp_encoders.empty()) {
      for (const auto& blk : tp_encoders) {
        run_block(stream, B, L, blk, d_x.p, true, vmask, d_x.p, capturing);
      }
      sv_ln_bf16_kernel<<<rows, 256, 0, stream>>>(d_x.p, tp_norm_w.p, tp_norm_b.p, d_x.p, kSvHiddenDim);
      if (!capturing) gpu_check(cudaGetLastError(), "sv tp_norm");
    }
  }

  // Runs full 70-layer SAN-M encoder on host batch `h_in [B, L, 560]` with `h_valid [B, L]`.
  // Result resides in `d_x [B, L, 512]`.
  void encode_batch_gpu(cudaStream_t stream,
                        int B,
                        int L,
                        const std::vector<bf16>& h_in,
                        const std::vector<uint8_t>* h_valid) {
    if (B <= 0 || L <= 0 || L > kSvMaxSeqLen) {
      throw std::invalid_argument("SenseVoiceHipEncoder: invalid batch/seq len " + std::to_string(L));
    }
    ensure_workspace(B, L);
    gpu_check(cudaMemcpyAsync(d_in560.p, h_in.data(), h_in.size() * sizeof(bf16),
                              cudaMemcpyHostToDevice, stream),
              "sv upload in560");
    const uint8_t* vmask = nullptr;
    if (h_valid) {
      gpu_check(cudaMemcpyAsync(d_valid.p, h_valid->data(), h_valid->size(),
                                cudaMemcpyHostToDevice, stream),
                "sv upload valid");
      vmask = d_valid.p;
    }

    enqueue_all_layers(stream, B, L, vmask, /*capturing=*/false);
    gpu_check(cudaGetLastError(), "sv encode_batch_gpu");
  }

  // Dual-bucket Graph-accelerated B=1 single-window forward (`L_pad == 28` and `L_pad == 62`).
  void encode_single_graph_gpu(cudaStream_t stream,
                               int L_pad,
                               const std::vector<bf16>& h_in,
                               const std::vector<uint8_t>& h_valid) {
    const int slot_idx = (L_pad == 28) ? 0 : ((L_pad == 62) ? 1 : -1);
    if (slot_idx < 0) {
      encode_batch_gpu(stream, 1, L_pad, h_in, &h_valid);
      return;
    }

    ensure_workspace(std::max(1, max_batch), std::max(L_pad, 62));
    gpu_check(cudaMemcpyAsync(d_in560.p, h_in.data(), h_in.size() * sizeof(bf16),
                              cudaMemcpyHostToDevice, stream),
              "sv graph upload in560");
    gpu_check(cudaMemcpyAsync(d_valid.p, h_valid.data(), h_valid.size(),
                              cudaMemcpyHostToDevice, stream),
              "sv graph upload valid");

    auto& slot = single_graphs[static_cast<size_t>(slot_idx)];
    const auto cur_ptrs = current_workspace_ptrs();
    const bool slot_ready =
        slot.exec != nullptr &&
        slot.L == L_pad &&
        slot.stream == stream &&
        slot.bound_ptrs == cur_ptrs;

    if (slot_ready) {
#if defined(__HIP_PLATFORM_AMD__) || defined(RWKV_USE_HIP)
      gpu_check(hipGraphLaunch(slot.exec, stream), "sv hipGraphLaunch");
#else
      gpu_check(cudaGraphLaunch(slot.exec, stream), "sv cudaGraphLaunch");
#endif
      return;
    }

    if (single_graph_failed || stream == nullptr) {
      enqueue_all_layers(stream, 1, L_pad, d_valid.p, /*capturing=*/false);
      gpu_check(cudaGetLastError(), "sv single eager");
      return;
    }

    // Warmup once eagerly on this slot so BLAS/kernels are initialized before graph capture
    if (slot.exec != nullptr) {
      (void)cudaStreamSynchronize(stream);
      slot.destroy();
    }
    enqueue_all_layers(stream, 1, L_pad, d_valid.p, /*capturing=*/false);
    gpu_check(cudaGetLastError(), "sv graph warmup");
    gpu_check(cudaStreamSynchronize(stream), "sv graph warmup sync");

#if defined(__HIP_PLATFORM_AMD__) || defined(RWKV_USE_HIP)
    hipGraph_t graph = nullptr;
    const hipError_t b_err = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
    if (b_err == hipSuccess) {
      bool capture_ended = false;
      try {
        enqueue_all_layers(stream, 1, L_pad, d_valid.p, /*capturing=*/true);
        capture_ended = true;
        const hipError_t e_err = hipStreamEndCapture(stream, &graph);
        if (e_err == hipSuccess && graph != nullptr) {
          hipGraphExec_t exec = nullptr;
          const hipError_t i_err = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
          (void)hipGraphDestroy(graph);
          graph = nullptr;
          if (i_err == hipSuccess && exec != nullptr) {
            slot.exec = exec;
            slot.L = L_pad;
            slot.stream = stream;
            slot.bound_ptrs = cur_ptrs;
            return;
          }
          if (exec != nullptr) (void)hipGraphExecDestroy(exec);
        } else if (graph != nullptr) {
          (void)hipGraphDestroy(graph);
          graph = nullptr;
        }
      } catch (...) {
        if (!capture_ended) {
          hipGraph_t partial = nullptr;
          (void)hipStreamEndCapture(stream, &partial);
          if (partial != nullptr) (void)hipGraphDestroy(partial);
        }
        if (graph != nullptr) {
          (void)hipGraphDestroy(graph);
          graph = nullptr;
        }
        (void)hipGetLastError();
      }
    }
    (void)hipGetLastError();
#else
    cudaGraph_t graph = nullptr;
    const cudaError_t b_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (b_err == cudaSuccess) {
      bool capture_ended = false;
      try {
        enqueue_all_layers(stream, 1, L_pad, d_valid.p, /*capturing=*/true);
        capture_ended = true;
        const cudaError_t e_err = cudaStreamEndCapture(stream, &graph);
        if (e_err == cudaSuccess && graph != nullptr) {
          cudaGraphExec_t exec = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
          const cudaError_t i_err = cudaGraphInstantiate(&exec, graph, 0);
#else
          const cudaError_t i_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
          (void)cudaGraphDestroy(graph);
          graph = nullptr;
          if (i_err == cudaSuccess && exec != nullptr) {
            slot.exec = exec;
            slot.L = L_pad;
            slot.stream = stream;
            slot.bound_ptrs = cur_ptrs;
            return;
          }
          if (exec != nullptr) (void)cudaGraphExecDestroy(exec);
        } else if (graph != nullptr) {
          (void)cudaGraphDestroy(graph);
          graph = nullptr;
        }
      } catch (...) {
        if (!capture_ended) {
          cudaGraph_t partial = nullptr;
          (void)cudaStreamEndCapture(stream, &partial);
          if (partial != nullptr) (void)cudaGraphDestroy(partial);
        }
        if (graph != nullptr) {
          (void)cudaGraphDestroy(graph);
          graph = nullptr;
        }
        (void)cudaGetLastError();
      }
    }
    (void)cudaGetLastError();
#endif
    single_graph_failed = true;
    enqueue_all_layers(stream, 1, L_pad, d_valid.p, /*capturing=*/false);
    gpu_check(cudaGetLastError(), "sv single eager fallback");
  }
};

SenseVoiceHipEncoder::SenseVoiceHipEncoder(
    const std::string& safetensors_path, int max_batch, bool load_ctc, bool load_tp_encoders)
    : impl_(std::make_unique<Impl>(safetensors_path, max_batch, load_ctc, load_tp_encoders)) {}

SenseVoiceHipEncoder::~SenseVoiceHipEncoder() = default;

bool SenseVoiceHipEncoder::has_ctc_head() const noexcept { return impl_->has_ctc; }
int SenseVoiceHipEncoder::left_ctx_lfr() const noexcept { return impl_->left_ctx_lfr; }
void SenseVoiceHipEncoder::set_left_ctx_lfr(int ctx_lfr) noexcept {
  impl_->left_ctx_lfr = std::clamp(ctx_lfr, 4, 58);
}

std::vector<std::array<float, kSvLfrDim>> SenseVoiceHipEncoder::extract_lfr_16k(
    const float* pcm_16k,
    size_t num_samples) const {
  if (!pcm_16k || num_samples < 400) return {};

  const size_t n_frames = (num_samples - 400) / 160 + 1;
  std::vector<std::array<float, 80>> mels;
  mels.reserve(n_frames + 3);

  float prev_sample = 0.0f;
  float centered[400];
  float windowed[400];
  float power[257];

  for (size_t m = 0; m < n_frames; ++m) {
    const float* src = pcm_16k + m * 160;
    float mean = 0.0f;
    for (int i = 0; i < 400; ++i) {
      centered[i] = src[i] * 32768.0f;
      mean += centered[i];
    }
    mean /= 400.0f;
    for (int i = 0; i < 400; ++i) centered[i] -= mean;

    windowed[0] = (centered[0] - 0.97f * prev_sample) * impl_->povey_window[0];
    for (int i = 1; i < 400; ++i) {
      windowed[i] = (centered[i] - 0.97f * centered[i - 1]) * impl_->povey_window[i];
    }
    prev_sample = centered[159];

    impl_->fft.power_spectrum_400(windowed, power);

    std::array<float, 80> mel{};
    for (int b = 0; b < 80; ++b) {
      const float* fb = impl_->mel_banks.data() + static_cast<size_t>(b) * 257;
      float acc = 0.0f;
      for (int k = 0; k < 257; ++k) acc += power[k] * fb[k];
      mel[b] = std::log(std::max(acc, 1.1920929e-7f));
    }
    if (m == 0) {
      // Left-pad 3 copies of first Mel frame matching SenseVoice LFR(7, 6)
      for (int p = 0; p < 3; ++p) mels.push_back(mel);
    }
    mels.push_back(mel);
  }

  if (mels.size() < 7) return {};
  const size_t n_lfr = (mels.size() - 7) / 6 + 1;
  std::vector<std::array<float, kSvLfrDim>> lfrs(n_lfr);
  for (size_t t = 0; t < n_lfr; ++t) {
    const size_t base = t * 6;
    auto& dst = lfrs[t];
    for (int j = 0; j < 7; ++j) {
      const auto& mf = mels[base + j];
      for (int b = 0; b < 80; ++b) {
        const int idx = j * 80 + b;
        dst[idx] = (mf[b] + impl_->cmvn_neg_mean[idx]) * impl_->cmvn_inv_std[idx];
      }
    }
  }
  return lfrs;
}

void SenseVoiceHipEncoder::push_pcm_incremental(
    StreamLfrState& st,
    const float* pcm_16k,
    size_t num_samples,
    std::vector<std::array<float, kSvLfrDim>>& out_new_lfr) const {
  out_new_lfr.clear();
  if (!pcm_16k || num_samples == 0) return;

  st.pcm_tail.insert(st.pcm_tail.end(), pcm_16k, pcm_16k + num_samples);
  float centered[400];
  float windowed[400];
  float power[257];

  size_t pos = 0;
  while (pos + 400 <= st.pcm_tail.size()) {
    const float* src = st.pcm_tail.data() + pos;
    float mean = 0.0f;
    for (int i = 0; i < 400; ++i) {
      centered[i] = src[i] * 32768.0f;
      mean += centered[i];
    }
    mean /= 400.0f;
    for (int i = 0; i < 400; ++i) centered[i] -= mean;

    windowed[0] = (centered[0] - 0.97f * st.prev_sample) * impl_->povey_window[0];
    for (int i = 1; i < 400; ++i) {
      windowed[i] = (centered[i] - 0.97f * centered[i - 1]) * impl_->povey_window[i];
    }
    st.prev_sample = centered[159];

    impl_->fft.power_spectrum_400(windowed, power);

    std::array<float, 80> mel{};
    for (int b = 0; b < 80; ++b) {
      const float* fb = impl_->mel_banks.data() + static_cast<size_t>(b) * 257;
      float acc = 0.0f;
      for (int k = 0; k < 257; ++k) acc += power[k] * fb[k];
      mel[b] = std::log(std::max(acc, 1.1920929e-7f));
    }
    if (!st.started) {
      for (int p = 0; p < 3; ++p) st.mel_queue.push_back(mel);
      st.started = true;
    }
    st.mel_queue.push_back(mel);
    pos += 160;
  }
  if (pos > 0) {
    st.pcm_tail.erase(st.pcm_tail.begin(), st.pcm_tail.begin() + static_cast<ptrdiff_t>(pos));
  }

  size_t m_consumed = 0;
  while (m_consumed + 7 <= st.mel_queue.size()) {
    std::array<float, kSvLfrDim> dst{};
    for (int j = 0; j < 7; ++j) {
      const auto& mf = st.mel_queue[m_consumed + j];
      for (int b = 0; b < 80; ++b) {
        const int idx = j * 80 + b;
        dst[idx] = (mf[b] + impl_->cmvn_neg_mean[idx]) * impl_->cmvn_inv_std[idx];
      }
    }
    out_new_lfr.push_back(dst);
    m_consumed += 6;
  }
  if (m_consumed > 0) {
    st.mel_queue.erase(st.mel_queue.begin(),
                       st.mel_queue.begin() + static_cast<ptrdiff_t>(m_consumed));
  }
}

std::vector<SenseVoiceWindowOutput> SenseVoiceHipEncoder::encode_lfr_steps(
    const std::vector<std::array<float, kSvLfrDim>>& lfr_frames,
    int hop_lfr,
    int lookahead_lfr,
    cudaStream_t stream) {
  if (hop_lfr <= 0) throw std::invalid_argument("hop_lfr must be > 0");
  if (lookahead_lfr < 0) throw std::invalid_argument("lookahead_lfr must be >= 0");
  const int total_lfr = static_cast<int>(lfr_frames.size());
  if (total_lfr <= 0) return {};

  // Exact absolute LFR frame ranges for each step s = 0, 1, ...
  // Step s covers newly matured acoustic frames [m_lo, m_hi) where m_lo = s*hop_lfr,
  // m_hi = min(total_lfr, (s+1)*hop_lfr), visible window ends at win_end = min(total_lfr, m_hi + lookahead_lfr).
  struct WinSpec {
    int win_lo;
    int win_hi;
    int pool_lo_rel;  // relative to window sequence (including 4 prefix tokens)
    int pool_hi_rel;
  };
  const int max_keep = std::max(hop_lfr + lookahead_lfr, std::min(58, impl_->left_ctx_lfr));
  std::vector<WinSpec> specs;
  for (int m_lo = 0; m_lo < total_lfr; m_lo += hop_lfr) {
    const int m_hi = std::min(total_lfr, m_lo + hop_lfr);
    const int win_hi = std::min(total_lfr, m_hi + lookahead_lfr);
    const int win_lo = std::max(0, win_hi - max_keep);
    const int L_i = std::min(kSvMaxSeqLen, kSvPrefixTokens + (win_hi - win_lo));
    const int p_hi = std::clamp(kSvPrefixTokens + std::max(1, m_hi - win_lo),
                                std::min(kSvPrefixTokens + 1, L_i), L_i);
    const int p_lo = std::clamp(kSvPrefixTokens + std::max(0, m_lo - win_lo),
                                std::min(kSvPrefixTokens, p_hi),
                                std::max(kSvPrefixTokens, p_hi - 1));
    specs.push_back({win_lo, win_hi, p_lo, p_hi});
  }

  std::vector<SenseVoiceWindowOutput> results(specs.size());
  const int B_max = impl_->max_batch;

  for (size_t s0 = 0; s0 < specs.size(); s0 += static_cast<size_t>(B_max)) {
    const int B = static_cast<int>(std::min(static_cast<size_t>(B_max), specs.size() - s0));
    int max_L = 0;
    for (int bi = 0; bi < B; ++bi) {
      const auto& sp = specs[s0 + bi];
      const int L_i = std::min(kSvMaxSeqLen, kSvPrefixTokens + (sp.win_hi - sp.win_lo));
      if (L_i > max_L) max_L = L_i;
    }

    std::vector<bf16> h_in(static_cast<size_t>(B) * max_L * kSvLfrDim, to_bf16(0.0f));
    std::vector<uint8_t> h_valid(static_cast<size_t>(B) * max_L, 0);

    for (int bi = 0; bi < B; ++bi) {
      const auto& sp = specs[s0 + bi];
      const int n_ac = sp.win_hi - sp.win_lo;
      const int L_i = std::min(kSvMaxSeqLen, kSvPrefixTokens + n_ac);
      const size_t b_off = static_cast<size_t>(bi) * max_L;
      for (int pos = 0; pos < L_i; ++pos) {
        h_valid[b_off + pos] = 1;
        const float* src_row = (pos < kSvPrefixTokens)
                                   ? (impl_->query_prefix.data() + static_cast<size_t>(pos) * kSvLfrDim)
                                   : lfr_frames[sp.win_lo + (pos - kSvPrefixTokens)].data();
        const float* pe_row = impl_->sinusoidal_pe.data() +
                              static_cast<size_t>(std::min(pos, impl_->max_pe_len - 1)) * kSvLfrDim;
        bf16* dst_row = h_in.data() + (b_off + pos) * kSvLfrDim;
        for (int c = 0; c < kSvLfrDim; ++c) {
          dst_row[c] = to_bf16(src_row[c] * impl_->xscale + pe_row[c]);
        }
      }
    }

    impl_->encode_batch_gpu(stream, B, max_L, h_in, &h_valid);

    std::vector<bf16> h_out(static_cast<size_t>(B) * max_L * kSvHiddenDim);
    gpu_check(cudaMemcpyAsync(h_out.data(), impl_->d_x.p, h_out.size() * sizeof(bf16),
                              cudaMemcpyDeviceToHost, stream),
              "sv copy out");
    gpu_check(cudaStreamSynchronize(stream), "sv sync");

    for (int bi = 0; bi < B; ++bi) {
      const auto& sp = specs[s0 + bi];
      const int L_i = std::min(kSvMaxSeqLen, kSvPrefixTokens + (sp.win_hi - sp.win_lo));
      const int p_hi = std::clamp(sp.pool_hi_rel, std::min(kSvPrefixTokens + 1, L_i), L_i);
      const int p_lo = std::clamp(sp.pool_lo_rel, std::min(kSvPrefixTokens, p_hi),
                                  std::max(kSvPrefixTokens, p_hi - 1));
      const size_t b_off = static_cast<size_t>(bi) * max_L;
      auto& res = results[s0 + bi];

      // Prefix x[1] (emotion) & x[2] (acoustic event)
      for (int p = 0; p < 2; ++p) {
        const bf16* src_p = h_out.data() + (b_off + 1 + p) * kSvHiddenDim;
        std::memcpy(res.prefix_bf16.data() + p * kSvHiddenDim, src_p, kSvHiddenDim * sizeof(bf16));
      }
      // Mean-pool ONLY the newly matured acoustic rows [p_lo, p_hi)
      const int cnt = std::max(1, p_hi - p_lo);
      const float inv_cnt = 1.0f / static_cast<float>(cnt);
      for (int c = 0; c < kSvHiddenDim; ++c) {
        float acc = 0.0f;
        for (int pos = p_lo; pos < p_hi; ++pos) {
          acc += to_float(h_out[(b_off + pos) * kSvHiddenDim + c]);
        }
        const bf16 pooled = to_bf16(acc * inv_cnt);
        std::memcpy(&res.acoustic_bf16[c], &pooled, sizeof(pooled));
      }
    }
  }
  return results;
}

SenseVoiceWindowOutput SenseVoiceHipEncoder::encode_single_window(
    const std::array<float, kSvLfrDim>* lfr_ptr,
    int num_lfr,
    int pool_count,
    int lookahead_lfr,
    cudaStream_t stream) {
  SenseVoiceWindowOutput res{};
  res.acoustic_bf16.fill(0);
  res.prefix_bf16.fill(0);
  if (!lfr_ptr || num_lfr <= 0) return res;

  const int L_actual = std::min(kSvMaxSeqLen, kSvPrefixTokens + num_lfr);
  // Pad streaming windows to a fixed bucket (28 for <=24 LFR, else 62 for <=58 LFR) so ONE HIP Graph serves all steps!
  const int L_pad = (L_actual <= 28) ? 28 : ((L_actual <= 62) ? 62 : L_actual);
  std::vector<bf16> h_in(static_cast<size_t>(L_pad) * kSvLfrDim, to_bf16(0.0f));
  std::vector<uint8_t> h_valid(static_cast<size_t>(L_pad), 0);
  for (int pos = 0; pos < L_actual; ++pos) {
    h_valid[pos] = 1;
    const float* src_row = (pos < kSvPrefixTokens)
                               ? (impl_->query_prefix.data() + static_cast<size_t>(pos) * kSvLfrDim)
                               : lfr_ptr[pos - kSvPrefixTokens].data();
    const float* pe_row = impl_->sinusoidal_pe.data() +
                          static_cast<size_t>(std::min(pos, impl_->max_pe_len - 1)) * kSvLfrDim;
    bf16* dst_row = h_in.data() + static_cast<size_t>(pos) * kSvLfrDim;
    for (int c = 0; c < kSvLfrDim; ++c) {
      dst_row[c] = to_bf16(src_row[c] * impl_->xscale + pe_row[c]);
    }
  }

  if (L_pad <= 62) {
    impl_->encode_single_graph_gpu(stream, L_pad, h_in, h_valid);
  } else {
    impl_->encode_batch_gpu(stream, 1, L_actual, h_in, &h_valid);
  }

  std::vector<bf16> h_out(static_cast<size_t>(L_actual) * kSvHiddenDim);
  gpu_check(cudaMemcpyAsync(h_out.data(), impl_->d_x.p, h_out.size() * sizeof(bf16),
                            cudaMemcpyDeviceToHost, stream),
            "sv single out");
  gpu_check(cudaStreamSynchronize(stream), "sv single sync");

  for (int p = 0; p < 2; ++p) {
    const bf16* src_p = h_out.data() + static_cast<size_t>(1 + p) * kSvHiddenDim;
    std::memcpy(res.prefix_bf16.data() + p * kSvHiddenDim, src_p, kSvHiddenDim * sizeof(bf16));
  }
  const int p_hi = std::clamp(L_actual - std::max(0, lookahead_lfr),
                              std::min(kSvPrefixTokens + 1, L_actual), L_actual);
  const int p_lo = std::clamp(p_hi - std::max(1, pool_count),
                              std::min(kSvPrefixTokens, p_hi),
                              std::max(kSvPrefixTokens, p_hi - 1));
  const float inv_cnt = 1.0f / static_cast<float>(std::max(1, p_hi - p_lo));
  for (int c = 0; c < kSvHiddenDim; ++c) {
    float acc = 0.0f;
    for (int pos = p_lo; pos < p_hi; ++pos) {
      acc += to_float(h_out[static_cast<size_t>(pos) * kSvHiddenDim + c]);
    }
    const bf16 pooled = to_bf16(acc * inv_cnt);
    std::memcpy(&res.acoustic_bf16[c], &pooled, sizeof(pooled));
  }
  return res;
}

void SenseVoiceHipEncoder::encode_single_window_to_device(
    const std::array<float, kSvLfrDim>* lfr_ptr,
    int num_lfr,
    int pool_count,
    int lookahead_lfr,
    bf16* d_acoustic_out,
    bf16* d_prefix_out,
    cudaStream_t stream) {
  if (!lfr_ptr || num_lfr <= 0) {
    gpu_check(cudaMemsetAsync(d_acoustic_out, 0, kSvHiddenDim * sizeof(bf16), stream), "sv zero ac");
    gpu_check(cudaMemsetAsync(d_prefix_out, 0, kSvHiddenDim * 2 * sizeof(bf16), stream), "sv zero pr");
    return;
  }

  const int L_actual = std::min(kSvMaxSeqLen, kSvPrefixTokens + num_lfr);
  const int L_pad = (L_actual <= 28) ? 28 : ((L_actual <= 62) ? 62 : L_actual);
  std::vector<bf16> h_in(static_cast<size_t>(L_pad) * kSvLfrDim, to_bf16(0.0f));
  std::vector<uint8_t> h_valid(static_cast<size_t>(L_pad), 0);
  for (int pos = 0; pos < L_actual; ++pos) {
    h_valid[pos] = 1;
    const float* src_row = (pos < kSvPrefixTokens)
                               ? (impl_->query_prefix.data() + static_cast<size_t>(pos) * kSvLfrDim)
                               : lfr_ptr[pos - kSvPrefixTokens].data();
    const float* pe_row = impl_->sinusoidal_pe.data() +
                          static_cast<size_t>(std::min(pos, impl_->max_pe_len - 1)) * kSvLfrDim;
    bf16* dst_row = h_in.data() + static_cast<size_t>(pos) * kSvLfrDim;
    for (int c = 0; c < kSvLfrDim; ++c) {
      dst_row[c] = to_bf16(src_row[c] * impl_->xscale + pe_row[c]);
    }
  }

  if (L_pad <= 62) {
    impl_->encode_single_graph_gpu(stream, L_pad, h_in, h_valid);
  } else {
    impl_->encode_batch_gpu(stream, 1, L_actual, h_in, &h_valid);
  }

  const int p_hi = std::clamp(L_actual - std::max(0, lookahead_lfr),
                              std::min(kSvPrefixTokens + 1, L_actual), L_actual);
  const int p_lo = std::clamp(p_hi - std::max(1, pool_count),
                              std::min(kSvPrefixTokens, p_hi),
                              std::max(kSvPrefixTokens, p_hi - 1));
  sv_extract_window_pool_bf16_kernel<<<(kSvHiddenDim + 255) / 256, 256, 0, stream>>>(
      impl_->d_x.p, p_lo, p_hi, d_acoustic_out, d_prefix_out);
  gpu_check(cudaGetLastError(), "sv extract_window_pool");
}

std::vector<int32_t> SenseVoiceHipEncoder::decode_full_lfr_ctc_ids(
    const std::vector<std::array<float, kSvLfrDim>>& lfr_frames,
    int* out_emotion_id,
    cudaStream_t stream) {
  if (!impl_->has_ctc || lfr_frames.empty()) return {};

  constexpr int kMaxAcFrames = kSvMaxSeqLen - kSvPrefixTokens;
  if (static_cast<int>(lfr_frames.size()) > kMaxAcFrames) {
    std::fprintf(stderr,
                 "[SenseVoiceHipEncoder] WARNING: decode_full_lfr_ctc_ids got %zu LFR frames (> %d / 30.48s); truncating to %d\n",
                 lfr_frames.size(), kMaxAcFrames, kMaxAcFrames);
  }
  const int n_ac = std::min(static_cast<int>(lfr_frames.size()), kMaxAcFrames);
  const int L = kSvPrefixTokens + n_ac;
  std::vector<bf16> h_in(static_cast<size_t>(L) * kSvLfrDim);
  for (int pos = 0; pos < L; ++pos) {
    const float* src_row = (pos < kSvPrefixTokens)
                               ? (impl_->query_prefix.data() + static_cast<size_t>(pos) * kSvLfrDim)
                               : lfr_frames[pos - kSvPrefixTokens].data();
    const float* pe_row = impl_->sinusoidal_pe.data() +
                          static_cast<size_t>(std::min(pos, impl_->max_pe_len - 1)) * kSvLfrDim;
    bf16* dst_row = h_in.data() + static_cast<size_t>(pos) * kSvLfrDim;
    for (int c = 0; c < kSvLfrDim; ++c) {
      dst_row[c] = to_bf16(src_row[c] * impl_->xscale + pe_row[c]);
    }
  }

  impl_->encode_batch_gpu(stream, 1, L, h_in, nullptr);

  const size_t need_logits = static_cast<size_t>(L) * impl_->ctc_vocab_padded;
  if (impl_->d_ctc_logits.n < need_logits) {
    impl_->d_ctc_logits.resize(need_logits, "sv ctc logits");
  }
  if (impl_->d_ctc_ids.n < static_cast<size_t>(L)) {
    impl_->d_ctc_ids.resize(L, "sv ctc ids");
  }
  rwkv7_v3a_linear_bf16_orig_launch(stream, L, kSvHiddenDim, impl_->ctc_vocab_padded,
                                    impl_->d_x.p, impl_->ctc_w.p, impl_->d_ctc_logits.p);
  gpu_check(cudaGetLastError(), "sv ctc linear");
  sv_ctc_argmax_bf16_kernel<<<L, 256, 0, stream>>>(
      impl_->d_ctc_logits.p, impl_->ctc_b.p, impl_->ctc_vocab, impl_->ctc_vocab_padded,
      impl_->d_ctc_ids.p);
  gpu_check(cudaGetLastError(), "sv ctc argmax");

  std::vector<int32_t> raw_ids(L);
  gpu_check(cudaMemcpyAsync(raw_ids.data(), impl_->d_ctc_ids.p, L * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream),
            "sv ctc ids");
  gpu_check(cudaStreamSynchronize(stream), "sv ctc sync");

  if (out_emotion_id) *out_emotion_id = raw_ids[1];

  std::vector<int32_t> collapsed;
  int32_t prev = 0;
  for (int pos = kSvPrefixTokens; pos < L; ++pos) {
    const int32_t tid = raw_ids[pos];
    if (tid != 0 && tid != prev) collapsed.push_back(tid);
    prev = tid;
  }
  return collapsed;
}

SenseVoiceFullOutput SenseVoiceHipEncoder::encode_full_lfr_features(
    const std::vector<std::array<float, kSvLfrDim>>& lfr_frames,
    cudaStream_t stream) {
  SenseVoiceFullOutput out{};
  if (lfr_frames.empty()) return out;

  constexpr int kMaxAcFrames = kSvMaxSeqLen - kSvPrefixTokens;
  if (static_cast<int>(lfr_frames.size()) > kMaxAcFrames) {
    std::fprintf(stderr,
                 "[SenseVoiceHipEncoder] WARNING: encode_full_lfr_features got %zu LFR frames (> %d / 30.48s); truncating to %d\n",
                 lfr_frames.size(), kMaxAcFrames, kMaxAcFrames);
  }
  const int n_ac = std::min(static_cast<int>(lfr_frames.size()), kMaxAcFrames);
  const int L = kSvPrefixTokens + n_ac;
  std::vector<bf16> h_in(static_cast<size_t>(L) * kSvLfrDim);
  for (int pos = 0; pos < L; ++pos) {
    const float* src_row = (pos < kSvPrefixTokens)
                               ? (impl_->query_prefix.data() + static_cast<size_t>(pos) * kSvLfrDim)
                               : lfr_frames[pos - kSvPrefixTokens].data();
    const float* pe_row = impl_->sinusoidal_pe.data() +
                          static_cast<size_t>(std::min(pos, impl_->max_pe_len - 1)) * kSvLfrDim;
    bf16* dst_row = h_in.data() + static_cast<size_t>(pos) * kSvLfrDim;
    for (int c = 0; c < kSvLfrDim; ++c) {
      dst_row[c] = to_bf16(src_row[c] * impl_->xscale + pe_row[c]);
    }
  }

  // Pure encoder pass: NEVER touches CTC head!
  impl_->encode_batch_gpu(stream, 1, L, h_in, nullptr);

  std::vector<bf16> h_out(static_cast<size_t>(L) * kSvHiddenDim);
  gpu_check(cudaMemcpyAsync(h_out.data(), impl_->d_x.p, h_out.size() * sizeof(bf16),
                            cudaMemcpyDeviceToHost, stream),
            "sv full feat copy");
  gpu_check(cudaStreamSynchronize(stream), "sv full feat sync");

  out.num_acoustic = n_ac;
  out.frames_bf16.resize(static_cast<size_t>(2 + n_ac) * kSvHiddenDim);
  // Row 0 = x[1] (emotion), Row 1 = x[2] (event)
  for (int p = 0; p < 2; ++p) {
    const bf16* src = h_out.data() + static_cast<size_t>(1 + p) * kSvHiddenDim;
    uint16_t* dst = out.frames_bf16.data() + static_cast<size_t>(p) * kSvHiddenDim;
    std::memcpy(dst, src, kSvHiddenDim * sizeof(bf16));
  }
  // Rows 2..2+n_ac-1 = x[4..4+n_ac-1]
  for (int t = 0; t < n_ac; ++t) {
    const bf16* src = h_out.data() + static_cast<size_t>(kSvPrefixTokens + t) * kSvHiddenDim;
    uint16_t* dst = out.frames_bf16.data() + static_cast<size_t>(2 + t) * kSvHiddenDim;
    std::memcpy(dst, src, kSvHiddenDim * sizeof(bf16));
  }
  return out;
}

std::vector<SenseVoiceFullOutput> SenseVoiceHipEncoder::encode_batch_lfr_features(
    const std::vector<std::vector<std::array<float, kSvLfrDim>>>& batch_lfrs,
    cudaStream_t stream) {
  std::vector<SenseVoiceFullOutput> results(batch_lfrs.size());
  if (batch_lfrs.empty()) return results;

  // Gather non-empty indices so empty utterances never hit GPU
  constexpr int kMaxAcFrames = kSvMaxSeqLen - kSvPrefixTokens;
  std::vector<size_t> active;
  active.reserve(batch_lfrs.size());
  for (size_t i = 0; i < batch_lfrs.size(); ++i) {
    if (!batch_lfrs[i].empty()) {
      if (static_cast<int>(batch_lfrs[i].size()) > kMaxAcFrames) {
        std::fprintf(stderr,
                     "[SenseVoiceHipEncoder] WARNING: batch item %zu has %zu LFR frames (> %d / 30.48s); truncating to %d\n",
                     i, batch_lfrs[i].size(), kMaxAcFrames, kMaxAcFrames);
      }
      active.push_back(i);
    }
  }
  const int B_max = std::max(1, impl_->max_batch);

  for (size_t a0 = 0; a0 < active.size(); a0 += static_cast<size_t>(B_max)) {
    const int B = static_cast<int>(std::min(static_cast<size_t>(B_max), active.size() - a0));
    int max_L = 0;
    bool all_same_L = true;
    for (int bi = 0; bi < B; ++bi) {
      const auto& lf = batch_lfrs[active[a0 + bi]];
      const int n_ac = std::min(static_cast<int>(lf.size()), kSvMaxSeqLen - kSvPrefixTokens);
      const int L_i = kSvPrefixTokens + n_ac;
      if (bi == 0) {
        max_L = L_i;
      } else {
        if (L_i != max_L) all_same_L = false;
        if (L_i > max_L) max_L = L_i;
      }
    }

    std::vector<bf16> h_in(static_cast<size_t>(B) * max_L * kSvLfrDim, to_bf16(0.0f));
    std::vector<uint8_t> h_valid(static_cast<size_t>(B) * max_L, 0);
    for (int bi = 0; bi < B; ++bi) {
      const auto& lf = batch_lfrs[active[a0 + bi]];
      const int n_ac = std::min(static_cast<int>(lf.size()), kSvMaxSeqLen - kSvPrefixTokens);
      const int L_i = kSvPrefixTokens + n_ac;
      const size_t b_off = static_cast<size_t>(bi) * max_L;
      for (int pos = 0; pos < L_i; ++pos) {
        h_valid[b_off + pos] = 1;
        const float* src_row = (pos < kSvPrefixTokens)
                                   ? (impl_->query_prefix.data() + static_cast<size_t>(pos) * kSvLfrDim)
                                   : lf[pos - kSvPrefixTokens].data();
        const float* pe_row = impl_->sinusoidal_pe.data() +
                              static_cast<size_t>(std::min(pos, impl_->max_pe_len - 1)) * kSvLfrDim;
        bf16* dst_row = h_in.data() + (b_off + pos) * kSvLfrDim;
        for (int c = 0; c < kSvLfrDim; ++c) {
          dst_row[c] = to_bf16(src_row[c] * impl_->xscale + pe_row[c]);
        }
      }
    }

    impl_->encode_batch_gpu(stream, B, max_L, h_in, all_same_L ? nullptr : &h_valid);

    std::vector<bf16> h_out(static_cast<size_t>(B) * max_L * kSvHiddenDim);
    gpu_check(cudaMemcpyAsync(h_out.data(), impl_->d_x.p, h_out.size() * sizeof(bf16),
                              cudaMemcpyDeviceToHost, stream),
              "sv batch full feat copy");
    gpu_check(cudaStreamSynchronize(stream), "sv batch full feat sync");

    for (int bi = 0; bi < B; ++bi) {
      const size_t idx = active[a0 + bi];
      const int n_ac = std::min(static_cast<int>(batch_lfrs[idx].size()), kSvMaxSeqLen - kSvPrefixTokens);
      const size_t b_off = static_cast<size_t>(bi) * max_L;
      auto& out = results[idx];
      out.num_acoustic = n_ac;
      out.frames_bf16.resize(static_cast<size_t>(2 + n_ac) * kSvHiddenDim);
      for (int p = 0; p < 2; ++p) {
        const bf16* src = h_out.data() + (b_off + 1 + p) * kSvHiddenDim;
        uint16_t* dst = out.frames_bf16.data() + static_cast<size_t>(p) * kSvHiddenDim;
        std::memcpy(dst, src, kSvHiddenDim * sizeof(bf16));
      }
      for (int t = 0; t < n_ac; ++t) {
        const bf16* src = h_out.data() + (b_off + kSvPrefixTokens + t) * kSvHiddenDim;
        uint16_t* dst = out.frames_bf16.data() + static_cast<size_t>(2 + t) * kSvHiddenDim;
        std::memcpy(dst, src, kSvHiddenDim * sizeof(bf16));
      }
    }
  }
  return results;
}

}  // namespace v4
