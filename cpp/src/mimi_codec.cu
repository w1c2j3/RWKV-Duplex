#include "duplex/mimi_codec.hpp"
#include "duplex/wav_io.hpp"

#ifdef HAVE_RWKV_LIGHTNING_CUDA
#include "duplex/lightning_thinker_engine.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace duplex {
namespace {

constexpr int kBlockThreads = 256;
constexpr int kMaxWarps = 32;
constexpr int kTransLayers = 8;
constexpr int kTransDim = 512;
constexpr int kTransHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kTransFfn = 2048;
constexpr int kSlidingWindow = 250;
constexpr float kLnEps = 1e-5f;
constexpr float kRopeTheta = 10000.0f;

void gpu_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("MimiCodec CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string("MimiCodec cuBLAS error (") + what + "): " + std::to_string(static_cast<int>(st))
        );
    }
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;

    DevBuf() = default;
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(std::exchange(o.p, nullptr)), n(std::exchange(o.n, 0)) {}
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (p) cudaFree(p);
            p = std::exchange(o.p, nullptr);
            n = std::exchange(o.n, 0);
        }
        return *this;
    }

    void alloc(size_t count, const char* lbl) {
        if (count == n) return;
        if (p) { cudaFree(p); p = nullptr; n = 0; }
        if (count > 0) {
            gpu_check(cudaMalloc(&p, count * sizeof(T)), lbl);
            n = count;
        }
    }

    void zero(cudaStream_t st = nullptr) {
        if (p && n > 0) {
            if (st) gpu_check(cudaMemsetAsync(p, 0, n * sizeof(T), st), "DevBuf zero async");
            else gpu_check(cudaMemset(p, 0, n * sizeof(T)), "DevBuf zero");
        }
    }

    void upload(const std::vector<T>& h, const char* lbl) {
        alloc(h.size(), lbl);
        if (!h.empty()) {
            gpu_check(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), lbl);
        }
    }
};

// ---------------------------------------------------------------------------
// Minimal Pure C++ Safetensors Reader (zero external dependencies)
// ---------------------------------------------------------------------------

struct SafeTensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

struct SafeTensorFile {
    std::string path;
    uint64_t data_base_offset = 0;
    std::map<std::string, SafeTensorEntry> entries;

    explicit SafeTensorFile(const std::string& p) : path(p) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("SafeTensorFile: cannot open " + path);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ULL << 20)) {
            throw std::runtime_error("SafeTensorFile: invalid header length in " + path);
        }
        std::string hdr(hdr_len, '\0');
        f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        if (!f) throw std::runtime_error("SafeTensorFile: truncated header in " + path);
        data_base_offset = 8 + hdr_len;
        parse_header(hdr);
    }

    std::vector<float> load_f32(const std::string& name, const std::vector<int64_t>& expected_shape = {}) const {
        auto it = entries.find(name);
        if (it == entries.end()) {
            throw std::runtime_error("SafeTensorFile missing tensor: " + name);
        }
        const auto& e = it->second;
        if (e.dtype != "F32") {
            throw std::runtime_error("SafeTensorFile expected F32 for " + name + ", got " + e.dtype);
        }
        if (!expected_shape.empty() && e.shape != expected_shape) {
            throw std::runtime_error("SafeTensorFile shape mismatch for " + name);
        }
        const uint64_t bytes = e.end - e.begin;
        if (bytes % 4 != 0) throw std::runtime_error("SafeTensorFile misaligned F32 bytes: " + name);
        std::vector<float> out(bytes / 4);
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("SafeTensorFile reopen failed: " + path);
        f.seekg(static_cast<std::streamoff>(data_base_offset + e.begin), std::ios::beg);
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
        if (!f) throw std::runtime_error("SafeTensorFile read failed: " + name);
        return out;
    }

private:
    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    }

    static std::string parse_string(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("safetensors JSON: expected '\"'");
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
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("safetensors JSON: unterminated string");
        ++i;
        return out;
    }

    static int64_t parse_int(const std::string& s, size_t& i) {
        skip_ws(s, i);
        bool neg = false;
        if (i < s.size() && s[i] == '-') { neg = true; ++i; }
        int64_t v = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10 + (s[i++] - '0');
        }
        return neg ? -v : v;
    }

    static void skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') {
            (void)parse_string(s, i);
        } else if (s[i] == '{') {
            ++i;
            skip_ws(s, i);
            while (i < s.size() && s[i] != '}') {
                (void)parse_string(s, i);
                skip_ws(s, i);
                if (i < s.size() && s[i] == ':') ++i;
                skip_value(s, i);
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') ++i;
                skip_ws(s, i);
            }
            if (i < s.size() && s[i] == '}') ++i;
        } else if (s[i] == '[') {
            ++i;
            skip_ws(s, i);
            while (i < s.size() && s[i] != ']') {
                skip_value(s, i);
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') ++i;
                skip_ws(s, i);
            }
            if (i < s.size() && s[i] == ']') ++i;
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
                   !std::isspace(static_cast<unsigned char>(s[i]))) {
                ++i;
            }
        }
    }

    void parse_header(const std::string& s) {
        size_t i = 0;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') throw std::runtime_error("safetensors JSON: expected '{'");
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i < s.size() && s[i] == '}') break;
            const std::string key = parse_string(s, i);
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') throw std::runtime_error("safetensors JSON: expected ':'");
            ++i;
            if (key == "__metadata__") {
                skip_value(s, i);
            } else {
                skip_ws(s, i);
                if (i >= s.size() || s[i] != '{') throw std::runtime_error("safetensors JSON: expected entry '{'");
                ++i;
                SafeTensorEntry e;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == '}') { ++i; break; }
                    const std::string fkey = parse_string(s, i);
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ':') ++i;
                    if (fkey == "dtype") {
                        e.dtype = parse_string(s, i);
                    } else if (fkey == "shape") {
                        skip_ws(s, i);
                        if (s[i] == '[') ++i;
                        while (i < s.size()) {
                            skip_ws(s, i);
                            if (s[i] == ']') { ++i; break; }
                            e.shape.push_back(parse_int(s, i));
                            skip_ws(s, i);
                            if (s[i] == ',') ++i;
                        }
                    } else if (fkey == "data_offsets") {
                        skip_ws(s, i);
                        if (s[i] == '[') ++i;
                        e.begin = static_cast<uint64_t>(parse_int(s, i));
                        skip_ws(s, i);
                        if (s[i] == ',') ++i;
                        e.end = static_cast<uint64_t>(parse_int(s, i));
                        skip_ws(s, i);
                        if (s[i] == ']') ++i;
                    } else {
                        skip_value(s, i);
                    }
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                }
                entries.emplace(key, std::move(e));
            }
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
        }
    }
};

// ---------------------------------------------------------------------------
// CUDA Kernels for Mimi SEANet, Transformer, and Split-RVQ
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < nw) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(out);
    }
    return out;
}

__global__ void elu_f32_kernel(float* x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = (v >= 0.0f) ? v : (expf(v) - 1.0f);
    }
}

__global__ void gelu_exact_f32_kernel(float* x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    }
}

__global__ void add_inplace_f32_kernel(float* dst, const float* src, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void scaled_residual_add_kernel(float* dst, const float* src, const float* scale, int D) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < D) dst[i] += scale[i] * src[i];
}

__global__ void f32_to_f16_kernel(const float* src, __half* dst, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

// Causal Conv1d with left cache [C_in, pad_left] and input [C_in, T_in] -> output [C_out, T_out]
// where pad_left = K - S, T_out = T_in / S.
__global__ void causal_conv1d_kernel(
    const float* __restrict__ cache, // [C_in, pad_left] (may be null if pad_left == 0)
    const float* __restrict__ x,     // [C_in, T_in]
    const float* __restrict__ w,     // [C_out, C_in, K]
    const float* __restrict__ b,     // [C_out] (may be null)
    float* __restrict__ y,           // [C_out, T_out]
    int C_in,
    int C_out,
    int K,
    int S,
    int T_in,
    int T_out
) {
    const int pad_left = K - S;
    const int t_out = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int c_out = static_cast<int>(blockIdx.y);
    if (t_out >= T_out || c_out >= C_out) return;

    float acc = b ? b[c_out] : 0.0f;
    const int base_pos = t_out * S; // index into [cache(0..pad_left-1), x(0..T_in-1)]
    const float* w_co = w + static_cast<size_t>(c_out) * static_cast<size_t>(C_in) * K;

    for (int ci = 0; ci < C_in; ++ci) {
        const float* w_ci = w_co + static_cast<size_t>(ci) * K;
        const float* cache_ci = cache ? (cache + static_cast<size_t>(ci) * pad_left) : nullptr;
        const float* x_ci = x + static_cast<size_t>(ci) * T_in;
        for (int k = 0; k < K; ++k) {
            const int pos = base_pos + k;
            const float xv = (pos < pad_left) ? cache_ci[pos] : x_ci[pos - pad_left];
            acc = fmaf(xv, w_ci[k], acc);
        }
    }
    y[static_cast<size_t>(c_out) * T_out + t_out] = acc;
}

__global__ void update_conv1d_cache_kernel(
    const float* __restrict__ x, // [C_in, T_in]
    float* __restrict__ cache,   // [C_in, pad_left]
    int C_in,
    int T_in,
    int pad_left
) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = C_in * pad_left;
    if (idx >= total) return;
    const int ci = idx / pad_left;
    const int p = idx % pad_left;
    // If T_in >= pad_left, new cache is last pad_left samples of x;
    // else shift old cache left by T_in and append x.
    if (T_in >= pad_left) {
        cache[idx] = x[static_cast<size_t>(ci) * T_in + (T_in - pad_left + p)];
    } else {
        const int shift = pad_left - T_in;
        if (p < shift) {
            cache[idx] = cache[static_cast<size_t>(ci) * pad_left + (p + T_in)];
        } else {
            cache[idx] = x[static_cast<size_t>(ci) * T_in + (p - shift)];
        }
    }
}

// Causal ConvTranspose1d (trim_right_ratio = 1.0) with ping-pong overlap-add tail [C_out, K - S]
__global__ void causal_conv_transpose1d_safe_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    const float* __restrict__ tail_in,
    float* __restrict__ tail_out,
    float* __restrict__ y,
    int C_in,
    int C_out,
    int groups,
    int K,
    int S,
    int T_in
) {
    const int T_out = T_in * S;
    const int tail_len = K - S;
    const int T_full = T_out + tail_len;
    const int t = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int c_out = static_cast<int>(blockIdx.y);
    if (t >= T_full || c_out >= C_out) return;

    const int cin_per_g = C_in / groups;
    const int cout_per_g = C_out / groups;
    const int g = c_out / cout_per_g;
    const int co_local = c_out % cout_per_g;

    float acc = 0.0f;
    const int t_in_min = (t - (K - 1) + S - 1) > 0 ? ((t - (K - 1) + S - 1) / S) : 0;
    const int t_in_max = (t / S < T_in - 1) ? (t / S) : (T_in - 1);

    for (int ci_local = 0; ci_local < cin_per_g; ++ci_local) {
        const int ci = g * cin_per_g + ci_local;
        const float* x_ci = x + static_cast<size_t>(ci) * T_in;
        const float* w_ptr = w + (static_cast<size_t>(ci) * cout_per_g + co_local) * K;
        for (int ti = t_in_min; ti <= t_in_max; ++ti) {
            const int k = t - ti * S;
            acc = fmaf(x_ci[ti], w_ptr[k], acc);
        }
    }

    if (t < tail_len && tail_in != nullptr) {
        acc += tail_in[static_cast<size_t>(c_out) * tail_len + t];
    }

    if (t < T_out) {
        if (b) acc += b[c_out];
        y[static_cast<size_t>(c_out) * T_out + t] = acc;
    } else if (tail_out != nullptr) {
        tail_out[static_cast<size_t>(c_out) * tail_len + (t - T_out)] = acc;
    }
}

// Extract token `tok` from [C, T] -> [C] or write [C] -> [C, T]
__global__ void extract_ct_tok_kernel(const float* src_ct, float* dst_c, int C, int T, int tok) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c < C) dst_c[c] = src_ct[static_cast<size_t>(c) * T + tok];
}

__global__ void scatter_ct_tok_kernel(const float* src_c, float* dst_ct, int C, int T, int tok) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c < C) dst_ct[static_cast<size_t>(c) * T + tok] = src_c[c];
}

// Single-token two-pass exact variance LayerNorm [D]
__global__ void layernorm_1d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int D,
    float eps
) {
    __shared__ float s_warp[kMaxWarps];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    float lsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) lsum += x[i];
    const float sum_all = block_reduce_sum(lsum, s_warp);
    if (threadIdx.x == 0) s_mean = sum_all / static_cast<float>(D);
    __syncthreads();

    const float mean = s_mean;
    float lvar = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = x[i] - mean;
        lvar += d * d;
    }
    const float var_all = block_reduce_sum(lvar, s_warp);
    if (threadIdx.x == 0) s_inv_std = rsqrtf((var_all / static_cast<float>(D)) + eps);
    __syncthreads();

    const float inv_std = s_inv_std;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        y[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

// Half-split RoPE in-place on q [H * Dh] and k [H * Dh], plus store k & v into sliding window KV cache
__global__ void rope_and_kv_store_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ k_cache, // [W, H * Dh]
    float* __restrict__ v_cache, // [W, H * Dh]
    int pos,
    int slot
) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; // 0 .. H * (Dh/2) - 1
    const int half_d = kHeadDim / 2;
    if (idx >= kTransHeads * half_d) return;
    const int h = idx / half_d;
    const int j = idx % half_d;
    const float freq = powf(kRopeTheta, -2.0f * static_cast<float>(j) / static_cast<float>(kHeadDim));
    const float angle = static_cast<float>(pos) * freq;
    const float c = cosf(angle);
    const float s = sinf(angle);

    const int i0 = h * kHeadDim + j;
    const int i1 = i0 + half_d;

    const float q0 = q[i0], q1 = q[i1];
    q[i0] = q0 * c - q1 * s;
    q[i1] = q1 * c + q0 * s;

    const float k0 = k[i0], k1 = k[i1];
    const float rk0 = k0 * c - k1 * s;
    const float rk1 = k1 * c + k0 * s;
    k[i0] = rk0;
    k[i1] = rk1;

    const size_t cache_off = static_cast<size_t>(slot) * kTransDim;
    k_cache[cache_off + i0] = rk0;
    k_cache[cache_off + i1] = rk1;
    v_cache[cache_off + i0] = v[i0];
    v_cache[cache_off + i1] = v[i1];
}

// Causal sliding-window multi-head attention for 1 query token: 1 block per head (8 blocks x 256 threads)
__global__ void sliding_window_attn_kernel(
    const float* __restrict__ q,       // [H, Dh]
    const float* __restrict__ k_cache, // [W, H, Dh]
    const float* __restrict__ v_cache, // [W, H, Dh]
    float* __restrict__ out,           // [H, Dh]
    int pos
) {
    const int h = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x; // 0..255
    const int start_pos = (pos + 1 > kSlidingWindow) ? (pos + 1 - kSlidingWindow) : 0;
    const int ctx_len = pos - start_pos + 1;

    __shared__ float s_scores[kSlidingWindow];
    __shared__ float s_warp[kMaxWarps];
    __shared__ float s_max;
    __shared__ float s_sum;

    const float* q_h = q + h * kHeadDim;
    const float scale = 1.0f / sqrtf(static_cast<float>(kHeadDim));

    float local_max = -INFINITY;
    if (tid < ctx_len) {
        const int p = start_pos + tid;
        const int slot = p % kSlidingWindow;
        const float* k_h = k_cache + static_cast<size_t>(slot) * kTransDim + h * kHeadDim;
        float dot = 0.0f;
        for (int d = 0; d < kHeadDim; ++d) dot = fmaf(q_h[d], k_h[d], dot);
        const float sc = dot * scale;
        s_scores[tid] = sc;
        local_max = sc;
    }

    // Block reduce max
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nw = blockDim.x >> 5;
    float wm = warp_reduce_max(local_max);
    if (lane == 0) s_warp[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < nw) ? s_warp[lane] : -INFINITY;
        m = warp_reduce_max(m);
        if (lane == 0) s_max = m;
    }
    __syncthreads();

    float local_exp = 0.0f;
    if (tid < ctx_len) {
        local_exp = expf(s_scores[tid] - s_max);
        s_scores[tid] = local_exp;
    }
    const float sum_exp = block_reduce_sum(local_exp, s_warp);
    if (tid == 0) s_sum = sum_exp;
    __syncthreads();

    if (tid < kHeadDim) {
        const float inv_sum = 1.0f / s_sum;
        float acc = 0.0f;
        for (int i = 0; i < ctx_len; ++i) {
            const int p = start_pos + i;
            const int slot = p % kSlidingWindow;
            const float* v_h = v_cache + static_cast<size_t>(slot) * kTransDim + h * kHeadDim;
            acc = fmaf(s_scores[i] * inv_sum, v_h[tid], acc);
        }
        out[h * kHeadDim + tid] = acc;
    }
}

// Single-block nearest-neighbor L2 quantizer search over K=2048 codebook [K, 256]
// Given dots[k] = dot(z, embed[k]) and norm_sq[k] = ||embed[k]||^2, finds argmin_k (norm_sq[k] - 2 * dots[k])
// and optionally subtracts embed[best] from z in-place.
__global__ void rvq_argmin_and_sub_kernel(
    const float* __restrict__ dots,    // [K]
    const float* __restrict__ norm_sq, // [K]
    const float* __restrict__ embed,   // [K, D_cb]
    float* __restrict__ residual,      // [D_cb] (optional, if non-null: residual -= embed[best])
    int32_t* __restrict__ code_out,    // [1]
    int K,
    int D_cb
) {
    __shared__ float s_val[kBlockThreads];
    __shared__ int32_t s_idx[kBlockThreads];
    __shared__ int32_t s_best;

    float best_v = INFINITY;
    int32_t best_i = 0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const float dist = norm_sq[k] - 2.0f * dots[k];
        if (dist < best_v) {
            best_v = dist;
            best_i = k;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float rv = s_val[threadIdx.x + stride];
            const int32_t ri = s_idx[threadIdx.x + stride];
            if (rv < s_val[threadIdx.x] || (rv == s_val[threadIdx.x] && ri < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = rv;
                s_idx[threadIdx.x] = ri;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        s_best = s_idx[0];
        *code_out = s_best;
    }
    __syncthreads();

    if (residual != nullptr) {
        const float* row = embed + static_cast<size_t>(s_best) * D_cb;
        for (int d = threadIdx.x; d < D_cb; d += blockDim.x) {
            residual[d] -= row[d];
        }
    }
}

__global__ void rvq_lookup_add_kernel(
    const float* __restrict__ embed, // [K, D_cb]
    int32_t code,
    float* __restrict__ dst,         // [D_cb]
    bool overwrite,
    int D_cb
) {
    const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d < D_cb) {
        const float v = embed[static_cast<size_t>(code) * D_cb + d];
        dst[d] = overwrite ? v : (dst[d] + v);
    }
}

// ---------------------------------------------------------------------------
// Module Structs
// ---------------------------------------------------------------------------

struct Conv1dLayer {
    int C_in = 0, C_out = 0, K = 0, S = 1;
    DevBuf<float> w;
    DevBuf<float> b;
    DevBuf<float> cache; // [C_in, K - S]

    void load(const SafeTensorFile& sf, const std::string& prefix, int cin, int cout, int k, int s, bool has_bias = true) {
        C_in = cin; C_out = cout; K = k; S = s;
        w.upload(sf.load_f32(prefix + ".weight", {cout, cin, k}), "mimi conv w");
        if (has_bias) {
            b.upload(sf.load_f32(prefix + ".bias", {cout}), "mimi conv b");
        }
        if (K > S) {
            cache.alloc(static_cast<size_t>(cin) * (K - S), "mimi conv cache");
            cache.zero();
        }
    }

    void reset() { cache.zero(); }

    void forward(const float* d_in, float* d_out, int T_in, cudaStream_t st) {
        const int T_out = T_in / S;
        const dim3 block(32, 1);
        const dim3 grid((T_out + 31) / 32, C_out);
        causal_conv1d_kernel<<<grid, block, 0, st>>>(
            cache.p, d_in, w.p, b.p, d_out, C_in, C_out, K, S, T_in, T_out
        );
        gpu_check(cudaGetLastError(), "causal_conv1d_kernel");
        if (K > S) {
            const int pad_left = K - S;
            const int total = C_in * pad_left;
            update_conv1d_cache_kernel<<<(total + 255) / 256, 256, 0, st>>>(d_in, cache.p, C_in, T_in, pad_left);
            gpu_check(cudaGetLastError(), "update_conv1d_cache_kernel");
        }
    }
};

struct ConvTranspose1dLayer {
    int C_in = 0, C_out = 0, groups = 1, K = 0, S = 1;
    DevBuf<float> w;
    DevBuf<float> b;
    DevBuf<float> tail_a;
    DevBuf<float> tail_b;
    bool use_b_as_in = false;

    void load(const SafeTensorFile& sf, const std::string& prefix, int cin, int cout, int g, int k, int s, bool has_bias = true) {
        C_in = cin; C_out = cout; groups = g; K = k; S = s;
        w.upload(sf.load_f32(prefix + ".weight", {cin, cout / g, k}), "mimi convt w");
        if (has_bias) {
            b.upload(sf.load_f32(prefix + ".bias", {cout}), "mimi convt b");
        }
        if (K > S) {
            const size_t tsz = static_cast<size_t>(cout) * (K - S);
            tail_a.alloc(tsz, "mimi convt tail_a");
            tail_b.alloc(tsz, "mimi convt tail_b");
            reset();
        }
    }

    void reset() {
        tail_a.zero();
        tail_b.zero();
        use_b_as_in = false;
    }

    void forward(const float* d_in, float* d_out, int T_in, cudaStream_t st) {
        const int T_full = T_in * S + (K - S);
        const dim3 block(32, 1);
        const dim3 grid((T_full + 31) / 32, C_out);
        const float* tin = use_b_as_in ? tail_b.p : tail_a.p;
        float* tout = use_b_as_in ? tail_a.p : tail_b.p;
        causal_conv_transpose1d_safe_kernel<<<grid, block, 0, st>>>(
            d_in, w.p, b.p, tin, tout, d_out, C_in, C_out, groups, K, S, T_in
        );
        gpu_check(cudaGetLastError(), "causal_conv_transpose1d_safe_kernel");
        use_b_as_in = !use_b_as_in;
    }
};

struct ResBlock {
    Conv1dLayer conv1; // C -> C/2, k=3
    Conv1dLayer conv2; // C/2 -> C, k=1

    void load(const SafeTensorFile& sf, const std::string& prefix, int C) {
        conv1.load(sf, prefix + ".block.1.conv", C, C / 2, 3, 1, true);
        conv2.load(sf, prefix + ".block.3.conv", C / 2, C, 1, 1, true);
    }

    void reset() {
        conv1.reset();
        conv2.reset();
    }

    // x [C, T] updated in-place via scratch [C, T] and mid [C/2, T]
    void forward(float* x, float* tmp_c, float* tmp_half, int C, int T, cudaStream_t st) {
        const size_t n_c = static_cast<size_t>(C) * T;
        const size_t n_h = static_cast<size_t>(C / 2) * T;
        gpu_check(cudaMemcpyAsync(tmp_c, x, n_c * sizeof(float), cudaMemcpyDeviceToDevice, st), "resblock copy");
        elu_f32_kernel<<<(n_c + 255) / 256, 256, 0, st>>>(tmp_c, n_c);
        conv1.forward(tmp_c, tmp_half, T, st);
        elu_f32_kernel<<<(n_h + 255) / 256, 256, 0, st>>>(tmp_half, n_h);
        conv2.forward(tmp_half, tmp_c, T, st);
        add_inplace_f32_kernel<<<(n_c + 255) / 256, 256, 0, st>>>(x, tmp_c, n_c);
        gpu_check(cudaGetLastError(), "resblock add");
    }
};

struct TransformerLayerWeights {
    DevBuf<float> in_ln_w, in_ln_b;
    DevBuf<float> q_w, k_w, v_w, o_w;
    DevBuf<float> attn_scale;
    DevBuf<float> post_ln_w, post_ln_b;
    DevBuf<float> fc1_w, fc2_w;
    DevBuf<float> mlp_scale;

    DevBuf<float> k_cache; // [250, 512]
    DevBuf<float> v_cache; // [250, 512]

    void load(const SafeTensorFile& sf, const std::string& prefix) {
        in_ln_w.upload(sf.load_f32(prefix + ".input_layernorm.weight", {kTransDim}), "tr in_ln_w");
        in_ln_b.upload(sf.load_f32(prefix + ".input_layernorm.bias", {kTransDim}), "tr in_ln_b");
        q_w.upload(sf.load_f32(prefix + ".self_attn.q_proj.weight", {kTransDim, kTransDim}), "tr q_w");
        k_w.upload(sf.load_f32(prefix + ".self_attn.k_proj.weight", {kTransDim, kTransDim}), "tr k_w");
        v_w.upload(sf.load_f32(prefix + ".self_attn.v_proj.weight", {kTransDim, kTransDim}), "tr v_w");
        o_w.upload(sf.load_f32(prefix + ".self_attn.o_proj.weight", {kTransDim, kTransDim}), "tr o_w");
        attn_scale.upload(sf.load_f32(prefix + ".self_attn_layer_scale.scale", {kTransDim}), "tr attn_scale");
        post_ln_w.upload(sf.load_f32(prefix + ".post_attention_layernorm.weight", {kTransDim}), "tr post_ln_w");
        post_ln_b.upload(sf.load_f32(prefix + ".post_attention_layernorm.bias", {kTransDim}), "tr post_ln_b");
        fc1_w.upload(sf.load_f32(prefix + ".mlp.fc1.weight", {kTransFfn, kTransDim}), "tr fc1_w");
        fc2_w.upload(sf.load_f32(prefix + ".mlp.fc2.weight", {kTransDim, kTransFfn}), "tr fc2_w");
        mlp_scale.upload(sf.load_f32(prefix + ".mlp_layer_scale.scale", {kTransDim}), "tr mlp_scale");

        k_cache.alloc(static_cast<size_t>(kSlidingWindow) * kTransDim, "tr k_cache");
        v_cache.alloc(static_cast<size_t>(kSlidingWindow) * kTransDim, "tr v_cache");
        k_cache.zero();
        v_cache.zero();
    }

    void reset() {
        k_cache.zero();
        v_cache.zero();
    }
};

struct CodebookGpu {
    DevBuf<float> embed;   // [2048, 256]
    DevBuf<float> norm_sq; // [2048]

    void load(const SafeTensorFile& sf, const std::string& prefix) {
        const auto emb_sum = sf.load_f32(prefix + ".embed_sum", {MimiCodec::kCodebookSize, MimiCodec::kCodebookDim});
        const auto usage = sf.load_f32(prefix + ".cluster_usage", {MimiCodec::kCodebookSize});
        std::vector<float> norm_emb(emb_sum.size());
        std::vector<float> nsq(static_cast<size_t>(MimiCodec::kCodebookSize), 0.0f);
        for (int k = 0; k < MimiCodec::kCodebookSize; ++k) {
            const float denom = std::max(usage[static_cast<size_t>(k)], 1e-5f);
            const float inv = 1.0f / denom;
            float sq = 0.0f;
            for (int d = 0; d < MimiCodec::kCodebookDim; ++d) {
                const float v = emb_sum[static_cast<size_t>(k) * MimiCodec::kCodebookDim + d] * inv;
                norm_emb[static_cast<size_t>(k) * MimiCodec::kCodebookDim + d] = v;
                sq += v * v;
            }
            nsq[static_cast<size_t>(k)] = sq;
        }
        embed.upload(norm_emb, "mimi cb embed");
        norm_sq.upload(nsq, "mimi cb norm_sq");
    }
};

void gemv_f32(cublasHandle_t h, int M, int K, const float* W_MxK, const float* x_K, float* y_M, float beta = 0.0f) {
    const float one = 1.0f;
    cublas_check(
        cublasSgemv(h, CUBLAS_OP_T, K, M, &one, W_MxK, K, x_K, 1, &beta, y_M, 1),
        "mimi cublasSgemv"
    );
}

} // namespace

struct MimiCodec::Impl {
    cublasHandle_t cublas = nullptr;

    // Encoder SEANet
    Conv1dLayer enc_c0; // 1 -> 64, k=7, s=1
    ResBlock enc_r1;    // 64
    Conv1dLayer enc_c3; // 64 -> 128, k=8, s=4
    ResBlock enc_r4;    // 128
    Conv1dLayer enc_c6; // 128 -> 256, k=10, s=5
    ResBlock enc_r7;    // 256
    Conv1dLayer enc_c9; // 256 -> 512, k=12, s=6
    ResBlock enc_r10;   // 512
    Conv1dLayer enc_c12;// 512 -> 1024, k=16, s=8
    Conv1dLayer enc_c14;// 1024 -> 512, k=3, s=1
    std::array<TransformerLayerWeights, kTransLayers> enc_tr;
    int enc_pos = 0;
    Conv1dLayer downsample; // 512 -> 512, k=4, s=2, no bias

    // Split RVQ (1 semantic + 7 acoustic)
    DevBuf<float> sem_in_proj;  // [256, 512]
    DevBuf<float> sem_out_proj; // [512, 256]
    CodebookGpu sem_cb;
    DevBuf<float> ac_in_proj;   // [256, 512]
    DevBuf<float> ac_out_proj;  // [512, 256]
    std::array<CodebookGpu, kNumCodebooks - 1> ac_cb;

    // Decoder SEANet
    ConvTranspose1dLayer upsample; // 512 -> 512, g=512, k=4, s=2, no bias
    std::array<TransformerLayerWeights, kTransLayers> dec_tr;
    int dec_pos = 0;
    Conv1dLayer dec_c0;            // 512 -> 1024, k=7, s=1
    ConvTranspose1dLayer dec_c2;   // 1024 -> 512, k=16, s=8
    ResBlock dec_r3;               // 512
    ConvTranspose1dLayer dec_c5;   // 512 -> 256, k=12, s=6
    ResBlock dec_r6;               // 256
    ConvTranspose1dLayer dec_c8;   // 256 -> 128, k=10, s=5
    ResBlock dec_r9;               // 128
    ConvTranspose1dLayer dec_c11;  // 128 -> 64, k=8, s=4
    ResBlock dec_r12;              // 64
    Conv1dLayer dec_c14;           // 64 -> 1, k=3, s=1

    // GPU Scratch Buffers
    DevBuf<float> d_pcm_in;     // [1920]
    DevBuf<float> d_pcm_out;    // [1920]
    DevBuf<float> d_buf_a;      // max [64 * 1920] = 122880
    DevBuf<float> d_buf_b;      // max [64 * 1920] = 122880
    DevBuf<float> d_res_tmp1;   // max [64 * 1920]
    DevBuf<float> d_res_tmp2;   // max [32 * 1920]
    DevBuf<float> d_tok;        // [512]
    DevBuf<float> d_norm;       // [512]
    DevBuf<float> d_q, d_k, d_v, d_attn, d_proj; // [512]
    DevBuf<float> d_ffn_h;      // [2048]
    DevBuf<float> d_latent_512; // [512]
    DevBuf<float> d_cb_vec1;    // [256]
    DevBuf<float> d_cb_vec2;    // [256]
    DevBuf<float> d_cb_dots;    // [2048]
    DevBuf<int32_t> d_codes_out;// [8]

    explicit Impl(const std::string& safetensors_path) {
        cublas_check(cublasCreate(&cublas), "create mimi cublas");
        SafeTensorFile sf(safetensors_path);

        // Load Encoder
        enc_c0.load(sf, "encoder.layers.0.conv", 1, 64, 7, 1);
        enc_r1.load(sf, "encoder.layers.1", 64);
        enc_c3.load(sf, "encoder.layers.3.conv", 64, 128, 8, 4);
        enc_r4.load(sf, "encoder.layers.4", 128);
        enc_c6.load(sf, "encoder.layers.6.conv", 128, 256, 10, 5);
        enc_r7.load(sf, "encoder.layers.7", 256);
        enc_c9.load(sf, "encoder.layers.9.conv", 256, 512, 12, 6);
        enc_r10.load(sf, "encoder.layers.10", 512);
        enc_c12.load(sf, "encoder.layers.12.conv", 512, 1024, 16, 8);
        enc_c14.load(sf, "encoder.layers.14.conv", 1024, 512, 3, 1);
        for (int l = 0; l < kTransLayers; ++l) {
            enc_tr[static_cast<size_t>(l)].load(sf, "encoder_transformer.layers." + std::to_string(l));
        }
        downsample.load(sf, "downsample.conv", 512, 512, 4, 2, false);

        // Load Split RVQ (1 semantic + 7 acoustic)
        sem_in_proj.upload(sf.load_f32("quantizer.semantic_residual_vector_quantizer.input_proj.weight", {256, 512, 1}), "sem in_proj");
        sem_out_proj.upload(sf.load_f32("quantizer.semantic_residual_vector_quantizer.output_proj.weight", {512, 256, 1}), "sem out_proj");
        sem_cb.load(sf, "quantizer.semantic_residual_vector_quantizer.layers.0.codebook");
        ac_in_proj.upload(sf.load_f32("quantizer.acoustic_residual_vector_quantizer.input_proj.weight", {256, 512, 1}), "ac in_proj");
        ac_out_proj.upload(sf.load_f32("quantizer.acoustic_residual_vector_quantizer.output_proj.weight", {512, 256, 1}), "ac out_proj");
        for (int i = 0; i < kNumCodebooks - 1; ++i) {
            ac_cb[static_cast<size_t>(i)].load(
                sf, "quantizer.acoustic_residual_vector_quantizer.layers." + std::to_string(i) + ".codebook"
            );
        }

        // Load Decoder
        upsample.load(sf, "upsample.conv", 512, 512, 512, 4, 2, false);
        for (int l = 0; l < kTransLayers; ++l) {
            dec_tr[static_cast<size_t>(l)].load(sf, "decoder_transformer.layers." + std::to_string(l));
        }
        dec_c0.load(sf, "decoder.layers.0.conv", 512, 1024, 7, 1);
        dec_c2.load(sf, "decoder.layers.2.conv", 1024, 512, 1, 16, 8);
        dec_r3.load(sf, "decoder.layers.3", 512);
        dec_c5.load(sf, "decoder.layers.5.conv", 512, 256, 1, 12, 6);
        dec_r6.load(sf, "decoder.layers.6", 256);
        dec_c8.load(sf, "decoder.layers.8.conv", 256, 128, 1, 10, 5);
        dec_r9.load(sf, "decoder.layers.9", 128);
        dec_c11.load(sf, "decoder.layers.11.conv", 128, 64, 1, 8, 4);
        dec_r12.load(sf, "decoder.layers.12", 64);
        dec_c14.load(sf, "decoder.layers.14.conv", 64, 1, 3, 1);

        // Allocate scratch buffers
        constexpr size_t kMaxFeat = 64ULL * kFrameSamples; // 122880 floats (~480 KiB)
        d_pcm_in.alloc(kFrameSamples, "mimi d_pcm_in");
        d_pcm_out.alloc(kFrameSamples, "mimi d_pcm_out");
        d_buf_a.alloc(kMaxFeat, "mimi d_buf_a");
        d_buf_b.alloc(kMaxFeat, "mimi d_buf_b");
        d_res_tmp1.alloc(kMaxFeat, "mimi d_res_tmp1");
        d_res_tmp2.alloc(kMaxFeat / 2, "mimi d_res_tmp2");
        d_tok.alloc(kTransDim, "mimi d_tok");
        d_norm.alloc(kTransDim, "mimi d_norm");
        d_q.alloc(kTransDim, "mimi d_q");
        d_k.alloc(kTransDim, "mimi d_k");
        d_v.alloc(kTransDim, "mimi d_v");
        d_attn.alloc(kTransDim, "mimi d_attn");
        d_proj.alloc(kTransDim, "mimi d_proj");
        d_ffn_h.alloc(kTransFfn, "mimi d_ffn_h");
        d_latent_512.alloc(kLatentDim, "mimi d_latent_512");
        d_cb_vec1.alloc(kCodebookDim, "mimi d_cb_vec1");
        d_cb_vec2.alloc(kCodebookDim, "mimi d_cb_vec2");
        d_cb_dots.alloc(kCodebookSize, "mimi d_cb_dots");
        d_codes_out.alloc(kNumCodebooks, "mimi d_codes_out");
    }

    ~Impl() {
        if (cublas) cublasDestroy(cublas);
    }

    void reset_encoder() {
        enc_c0.reset(); enc_r1.reset(); enc_c3.reset(); enc_r4.reset();
        enc_c6.reset(); enc_r7.reset(); enc_c9.reset(); enc_r10.reset();
        enc_c12.reset(); enc_c14.reset(); downsample.reset();
        for (auto& tr : enc_tr) tr.reset();
        enc_pos = 0;
    }

    void reset_decoder() {
        upsample.reset();
        for (auto& tr : dec_tr) tr.reset();
        dec_pos = 0;
        dec_c0.reset(); dec_c2.reset(); dec_r3.reset(); dec_c5.reset();
        dec_r6.reset(); dec_c8.reset(); dec_r9.reset(); dec_c11.reset();
        dec_r12.reset(); dec_c14.reset();
    }

    // Run 8-layer causal sliding-window transformer on [512, 2] in-place
    void run_transformer_2tok(
        std::array<TransformerLayerWeights, kTransLayers>& layers,
        int& pos_counter,
        float* d_ct_512x2,
        cudaStream_t st
    ) {
        for (int tok = 0; tok < 2; ++tok) {
            const int pos = pos_counter++;
            const int slot = pos % kSlidingWindow;
            extract_ct_tok_kernel<<<(kTransDim + 255) / 256, 256, 0, st>>>(d_ct_512x2, d_tok.p, kTransDim, 2, tok);

            for (int l = 0; l < kTransLayers; ++l) {
                auto& ly = layers[static_cast<size_t>(l)];
                layernorm_1d_kernel<<<1, kBlockThreads, 0, st>>>(d_tok.p, ly.in_ln_w.p, ly.in_ln_b.p, d_norm.p, kTransDim, kLnEps);
                gemv_f32(cublas, kTransDim, kTransDim, ly.q_w.p, d_norm.p, d_q.p);
                gemv_f32(cublas, kTransDim, kTransDim, ly.k_w.p, d_norm.p, d_k.p);
                gemv_f32(cublas, kTransDim, kTransDim, ly.v_w.p, d_norm.p, d_v.p);

                rope_and_kv_store_kernel<<<(kTransHeads * (kHeadDim / 2) + 255) / 256, 256, 0, st>>>(
                    d_q.p, d_k.p, d_v.p, ly.k_cache.p, ly.v_cache.p, pos, slot
                );
                sliding_window_attn_kernel<<<kTransHeads, kBlockThreads, 0, st>>>(
                    d_q.p, ly.k_cache.p, ly.v_cache.p, d_attn.p, pos
                );
                gemv_f32(cublas, kTransDim, kTransDim, ly.o_w.p, d_attn.p, d_proj.p);
                scaled_residual_add_kernel<<<(kTransDim + 255) / 256, 256, 0, st>>>(d_tok.p, d_proj.p, ly.attn_scale.p, kTransDim);

                layernorm_1d_kernel<<<1, kBlockThreads, 0, st>>>(d_tok.p, ly.post_ln_w.p, ly.post_ln_b.p, d_norm.p, kTransDim, kLnEps);
                gemv_f32(cublas, kTransFfn, kTransDim, ly.fc1_w.p, d_norm.p, d_ffn_h.p);
                gelu_exact_f32_kernel<<<(kTransFfn + 255) / 256, 256, 0, st>>>(d_ffn_h.p, kTransFfn);
                gemv_f32(cublas, kTransDim, kTransFfn, ly.fc2_w.p, d_ffn_h.p, d_proj.p);
                scaled_residual_add_kernel<<<(kTransDim + 255) / 256, 256, 0, st>>>(d_tok.p, d_proj.p, ly.mlp_scale.p, kTransDim);
            }
            scatter_ct_tok_kernel<<<(kTransDim + 255) / 256, 256, 0, st>>>(d_tok.p, d_ct_512x2, kTransDim, 2, tok);
        }
        gpu_check(cudaGetLastError(), "mimi transformer_2tok");
    }

    void encode_frame(
        const float* host_pcm_1920,
        __half* d_feat_512_out,
        std::array<int32_t, kNumCodebooks>* host_codes_out,
        cudaStream_t st
    ) {
        cublas_check(cublasSetStream(cublas, st), "mimi enc cublasSetStream");
        gpu_check(
            cudaMemcpyAsync(d_pcm_in.p, host_pcm_1920, kFrameSamples * sizeof(float), cudaMemcpyHostToDevice, st),
            "mimi enc upload pcm"
        );

        // SEANet Encoder: [1, 1920] -> [512, 2]
        enc_c0.forward(d_pcm_in.p, d_buf_a.p, 1920, st);                                  // [64, 1920]
        enc_r1.forward(d_buf_a.p, d_res_tmp1.p, d_res_tmp2.p, 64, 1920, st);
        elu_f32_kernel<<<(64 * 1920 + 255) / 256, 256, 0, st>>>(d_buf_a.p, 64 * 1920);
        enc_c3.forward(d_buf_a.p, d_buf_b.p, 1920, st);                                   // [128, 480]
        enc_r4.forward(d_buf_b.p, d_res_tmp1.p, d_res_tmp2.p, 128, 480, st);
        elu_f32_kernel<<<(128 * 480 + 255) / 256, 256, 0, st>>>(d_buf_b.p, 128 * 480);
        enc_c6.forward(d_buf_b.p, d_buf_a.p, 480, st);                                    // [256, 96]
        enc_r7.forward(d_buf_a.p, d_res_tmp1.p, d_res_tmp2.p, 256, 96, st);
        elu_f32_kernel<<<(256 * 96 + 255) / 256, 256, 0, st>>>(d_buf_a.p, 256 * 96);
        enc_c9.forward(d_buf_a.p, d_buf_b.p, 96, st);                                     // [512, 16]
        enc_r10.forward(d_buf_b.p, d_res_tmp1.p, d_res_tmp2.p, 512, 16, st);
        elu_f32_kernel<<<(512 * 16 + 255) / 256, 256, 0, st>>>(d_buf_b.p, 512 * 16);
        enc_c12.forward(d_buf_b.p, d_buf_a.p, 16, st);                                    // [1024, 2]
        elu_f32_kernel<<<(1024 * 2 + 255) / 256, 256, 0, st>>>(d_buf_a.p, 1024 * 2);
        enc_c14.forward(d_buf_a.p, d_buf_b.p, 2, st);                                     // [512, 2]

        // 8L Encoder Transformer @ 25 Hz
        run_transformer_2tok(enc_tr, enc_pos, d_buf_b.p, st);

        // Downsample 25 Hz -> 12.5 Hz: [512, 2] -> [512, 1]
        downsample.forward(d_buf_b.p, d_latent_512.p, 2, st);

        if (d_feat_512_out != nullptr) {
            f32_to_f16_kernel<<<(kLatentDim + 255) / 256, 256, 0, st>>>(d_latent_512.p, d_feat_512_out, kLatentDim);
        }

        if (host_codes_out != nullptr) {
            // Semantic RVQ (q=0)
            gemv_f32(cublas, kCodebookDim, kLatentDim, sem_in_proj.p, d_latent_512.p, d_cb_vec1.p);
            gemv_f32(cublas, kCodebookSize, kCodebookDim, sem_cb.embed.p, d_cb_vec1.p, d_cb_dots.p);
            rvq_argmin_and_sub_kernel<<<1, kBlockThreads, 0, st>>>(
                d_cb_dots.p, sem_cb.norm_sq.p, sem_cb.embed.p, nullptr, d_codes_out.p, kCodebookSize, kCodebookDim
            );

            // Acoustic RVQ (q=1..7)
            gemv_f32(cublas, kCodebookDim, kLatentDim, ac_in_proj.p, d_latent_512.p, d_cb_vec2.p);
            for (int i = 0; i < kNumCodebooks - 1; ++i) {
                const auto& cb = ac_cb[static_cast<size_t>(i)];
                gemv_f32(cublas, kCodebookSize, kCodebookDim, cb.embed.p, d_cb_vec2.p, d_cb_dots.p);
                rvq_argmin_and_sub_kernel<<<1, kBlockThreads, 0, st>>>(
                    d_cb_dots.p, cb.norm_sq.p, cb.embed.p, d_cb_vec2.p,
                    d_codes_out.p + (i + 1), kCodebookSize, kCodebookDim
                );
            }
            gpu_check(
                cudaMemcpyAsync(host_codes_out->data(), d_codes_out.p,
                                kNumCodebooks * sizeof(int32_t), cudaMemcpyDeviceToHost, st),
                "mimi enc copy codes"
            );
            gpu_check(cudaStreamSynchronize(st), "mimi enc sync");
        }
    }

    void decode_frame(
        const std::array<int32_t, kNumCodebooks>& codes,
        float* host_pcm_1920_out,
        cudaStream_t st
    ) {
        cublas_check(cublasSetStream(cublas, st), "mimi dec cublasSetStream");

        // Split RVQ Dequantize: x_hat = sem_out_proj @ sem_cb[c0] + ac_out_proj @ sum_i ac_cb[i][c_{i+1}]
        const int32_t c0 = std::clamp(codes[0], 0, kCodebookSize - 1);
        rvq_lookup_add_kernel<<<(kCodebookDim + 255) / 256, 256, 0, st>>>(
            sem_cb.embed.p, c0, d_cb_vec1.p, true, kCodebookDim
        );
        for (int i = 0; i < kNumCodebooks - 1; ++i) {
            const int32_t ci = std::clamp(codes[static_cast<size_t>(i + 1)], 0, kCodebookSize - 1);
            rvq_lookup_add_kernel<<<(kCodebookDim + 255) / 256, 256, 0, st>>>(
                ac_cb[static_cast<size_t>(i)].embed.p, ci, d_cb_vec2.p, (i == 0), kCodebookDim
            );
        }
        gemv_f32(cublas, kLatentDim, kCodebookDim, sem_out_proj.p, d_cb_vec1.p, d_latent_512.p, 0.0f);
        gemv_f32(cublas, kLatentDim, kCodebookDim, ac_out_proj.p, d_cb_vec2.p, d_latent_512.p, 1.0f);

        // Upsample 12.5 Hz -> 25 Hz: [512, 1] -> [512, 2]
        upsample.forward(d_latent_512.p, d_buf_b.p, 1, st);

        // 8L Decoder Transformer @ 25 Hz
        run_transformer_2tok(dec_tr, dec_pos, d_buf_b.p, st);

        // SEANet Decoder: [512, 2] -> [1, 1920]
        dec_c0.forward(d_buf_b.p, d_buf_a.p, 2, st);                                      // [1024, 2]
        elu_f32_kernel<<<(1024 * 2 + 255) / 256, 256, 0, st>>>(d_buf_a.p, 1024 * 2);
        dec_c2.forward(d_buf_a.p, d_buf_b.p, 2, st);                                      // [512, 16]
        dec_r3.forward(d_buf_b.p, d_res_tmp1.p, d_res_tmp2.p, 512, 16, st);
        elu_f32_kernel<<<(512 * 16 + 255) / 256, 256, 0, st>>>(d_buf_b.p, 512 * 16);
        dec_c5.forward(d_buf_b.p, d_buf_a.p, 16, st);                                     // [256, 96]
        dec_r6.forward(d_buf_a.p, d_res_tmp1.p, d_res_tmp2.p, 256, 96, st);
        elu_f32_kernel<<<(256 * 96 + 255) / 256, 256, 0, st>>>(d_buf_a.p, 256 * 96);
        dec_c8.forward(d_buf_a.p, d_buf_b.p, 96, st);                                     // [128, 480]
        dec_r9.forward(d_buf_b.p, d_res_tmp1.p, d_res_tmp2.p, 128, 480, st);
        elu_f32_kernel<<<(128 * 480 + 255) / 256, 256, 0, st>>>(d_buf_b.p, 128 * 480);
        dec_c11.forward(d_buf_b.p, d_buf_a.p, 480, st);                                   // [64, 1920]
        dec_r12.forward(d_buf_a.p, d_res_tmp1.p, d_res_tmp2.p, 64, 1920, st);
        elu_f32_kernel<<<(64 * 1920 + 255) / 256, 256, 0, st>>>(d_buf_a.p, 64 * 1920);
        dec_c14.forward(d_buf_a.p, d_pcm_out.p, 1920, st);                                // [1, 1920]

        if (host_pcm_1920_out != nullptr) {
            gpu_check(
                cudaMemcpyAsync(host_pcm_1920_out, d_pcm_out.p, kFrameSamples * sizeof(float),
                                cudaMemcpyDeviceToHost, st),
                "mimi dec copy pcm"
            );
            gpu_check(cudaStreamSynchronize(st), "mimi dec sync");
        }
    }
};

MimiCodec::MimiCodec(const std::string& safetensors_path)
    : impl_(std::make_unique<Impl>(safetensors_path)) {}

MimiCodec::~MimiCodec() = default;

void MimiCodec::reset_encoder() { impl_->reset_encoder(); }
void MimiCodec::reset_decoder() { impl_->reset_decoder(); }
void MimiCodec::reset() {
    impl_->reset_encoder();
    impl_->reset_decoder();
}

void MimiCodec::encode_frame_24k(
    const float* host_pcm_1920,
    __half* d_feat_512_out,
    std::array<int32_t, kMimiNumCodebooks>* host_codes_out,
    cudaStream_t stream
) {
    impl_->encode_frame(host_pcm_1920, d_feat_512_out, host_codes_out, stream);
}

void MimiCodec::decode_frame_24k(
    const std::array<int32_t, kMimiNumCodebooks>& codes,
    float* host_pcm_1920_out,
    cudaStream_t stream
) {
    impl_->decode_frame(codes, host_pcm_1920_out, stream);
}

// ---------------------------------------------------------------------------
// MimiAcousticDecoder
// ---------------------------------------------------------------------------

MimiAcousticDecoder::MimiAcousticDecoder(std::shared_ptr<MimiCodec> codec, cudaStream_t stream)
    : codec_(std::move(codec)), stream_(stream) {
    if (!codec_) throw std::invalid_argument("MimiAcousticDecoder: codec is null");
}

void MimiAcousticDecoder::reset() {
    codec_->reset_decoder();
}

void MimiAcousticDecoder::decode_frame(
    const std::array<int32_t, kMimiNumCodebooks>& codes,
    float* host_pcm_1920_out
) {
    codec_->decode_frame_24k(codes, host_pcm_1920_out, stream_);
}

// ---------------------------------------------------------------------------
// MimiPerceptionEncoder
// ---------------------------------------------------------------------------

MimiPerceptionEncoder::MimiPerceptionEncoder(
    std::shared_ptr<MimiCodec> codec,
    LightningThinkerEngine* adapter_engine
)
    : codec_(std::move(codec)), adapter_engine_(adapter_engine) {
    if (!codec_) throw std::invalid_argument("MimiPerceptionEncoder: codec is null");
#ifdef HAVE_RWKV_LIGHTNING_CUDA
    if (adapter_engine_ && adapter_engine_->has_duplex_checkpoint()) {
        embed_dim_ = adapter_engine_->d_model();
        gpu_check(cudaMalloc(&d_latent_512_, MimiCodec::kLatentDim * sizeof(__half)),
                  "MimiPerceptionEncoder alloc d_latent_512");
    }
#endif
}

MimiPerceptionEncoder::~MimiPerceptionEncoder() {
    if (d_latent_512_) {
        cudaFree(d_latent_512_);
        d_latent_512_ = nullptr;
    }
}

void MimiPerceptionEncoder::reset_cache() {
    codec_->reset_encoder();
}

void MimiPerceptionEncoder::step(
    const float* host_pcm_1280,
    __half* d_audio_embed_out,
    std::string* aux_rnnt_delta,
    cudaStream_t stream
) {
    if (aux_rnnt_delta) aux_rnnt_delta->clear();
    const std::vector<float> pcm_24k = resample_linear(
        host_pcm_1280, kInputFrameSamples, kInputSampleRate, kOutputSampleRate
    );
#ifdef HAVE_RWKV_LIGHTNING_CUDA
    if (adapter_engine_ && adapter_engine_->has_duplex_checkpoint() && d_latent_512_) {
        codec_->encode_frame_24k(pcm_24k.data(), d_latent_512_, nullptr, stream);
        adapter_engine_->project_audio_features_gpu(d_latent_512_, d_audio_embed_out, stream);
        return;
    }
#endif
    codec_->encode_frame_24k(pcm_24k.data(), d_audio_embed_out, nullptr, stream);
}

} // namespace duplex

extern "C" {

void* duplex_mimi_create(const char* safetensors_path) {
    return new duplex::MimiCodec(safetensors_path ? safetensors_path : "");
}

void duplex_mimi_destroy(void* handle) {
    delete static_cast<duplex::MimiCodec*>(handle);
}

int duplex_mimi_encode_utterance_24k(
    void* handle,
    const float* pcm_24k,
    int num_frames,
    int16_t* out_codes_8
) {
    if (!handle || !pcm_24k || !out_codes_8 || num_frames < 0) return -1;
    auto* codec = static_cast<duplex::MimiCodec*>(handle);
    codec->reset_encoder();
    std::array<int32_t, duplex::kMimiNumCodebooks> codes{};
    for (int f = 0; f < num_frames; ++f) {
        codec->encode_frame_24k(pcm_24k + static_cast<size_t>(f) * 1920, nullptr, &codes, nullptr);
        for (int q = 0; q < duplex::kMimiNumCodebooks; ++q) {
            out_codes_8[static_cast<size_t>(f) * duplex::kMimiNumCodebooks + q] =
                static_cast<int16_t>(codes[static_cast<size_t>(q)]);
        }
    }
    return 0;
}

} // extern "C"
