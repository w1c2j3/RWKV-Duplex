#include "duplex/sensevoice_encoder.hpp"

#ifdef HAVE_RWKV_LIGHTNING_CUDA
#include "duplex/lightning_thinker_engine.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace duplex {
namespace {

constexpr int kInDim0 = 560;
constexpr int kEncDim = 512;
constexpr int kHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kFfnDim = 2048;
constexpr int kFsmnKernel = 11;
constexpr int kFsmnPad = 5;
constexpr int kPrefixTokens = 4;
constexpr int kMaxSeqTokens = 64; // 4 prefix + up to 60 LFR frames (3.6s causal window)
constexpr float kLnEps = 1.0e-5f;
constexpr float kPi = 3.14159265358979323846f;

void sv_cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("SenseVoicePerceptionEncoder CUDA error (") + what + "): " + cudaGetErrorString(err)
        );
    }
}

void sv_cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string("SenseVoicePerceptionEncoder cuBLAS error (") + what + "): " +
            std::to_string(static_cast<int>(st))
        );
    }
}

template <typename T>
struct SvDevBuf {
    T* p = nullptr;
    size_t n = 0;

    SvDevBuf() = default;
    ~SvDevBuf() {
        if (p) cudaFree(p);
    }
    SvDevBuf(const SvDevBuf&) = delete;
    SvDevBuf& operator=(const SvDevBuf&) = delete;
    SvDevBuf(SvDevBuf&& o) noexcept : p(std::exchange(o.p, nullptr)), n(std::exchange(o.n, 0)) {}
    SvDevBuf& operator=(SvDevBuf&& o) noexcept {
        if (this != &o) {
            if (p) cudaFree(p);
            p = std::exchange(o.p, nullptr);
            n = std::exchange(o.n, 0);
        }
        return *this;
    }

    void alloc(size_t count, const char* lbl) {
        if (count == n) return;
        if (p) {
            cudaFree(p);
            p = nullptr;
            n = 0;
        }
        if (count > 0) {
            sv_cuda_check(cudaMalloc(&p, count * sizeof(T)), lbl);
            n = count;
        }
    }

    void upload(const std::vector<T>& h, const char* lbl) {
        alloc(h.size(), lbl);
        if (!h.empty()) {
            sv_cuda_check(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), lbl);
        }
    }
};

// ---------------------------------------------------------------------------
// Minimal Zero-Dependency Safetensors Loader (supports F16 & F32)
// ---------------------------------------------------------------------------

struct SvTensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

struct SvSafeTensors {
    std::string path;
    uint64_t base_offset = 0;
    std::map<std::string, SvTensorMeta> entries;

    explicit SvSafeTensors(const std::string& p) : path(p) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("SenseVoice safetensors: cannot open " + path);
        }
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (32ULL << 20)) {
            throw std::runtime_error("SenseVoice safetensors: invalid header in " + path);
        }
        std::string hdr(hdr_len, '\0');
        f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        base_offset = 8 + hdr_len;
        parse_header(hdr);
    }

    void parse_header(const std::string& s) {
        size_t i = 0;
        auto skip_ws = [&]() {
            while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
        };
        auto read_str = [&]() -> std::string {
            skip_ws();
            if (i >= s.size() || s[i] != '"') throw std::runtime_error("JSON expected '\"'");
            ++i;
            std::string out;
            while (i < s.size() && s[i] != '"') {
                if (s[i] == '\\' && i + 1 < s.size()) ++i;
                out.push_back(s[i++]);
            }
            if (i < s.size()) ++i;
            return out;
        };
        auto read_int = [&]() -> int64_t {
            skip_ws();
            size_t st = i;
            if (i < s.size() && s[i] == '-') ++i;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            return std::stoll(s.substr(st, i - st));
        };
        auto skip_val = [&](auto& self) -> void {
            skip_ws();
            if (i >= s.size()) return;
            if (s[i] == '"') {
                (void)read_str();
            } else if (s[i] == '{') {
                ++i;
                int depth = 1;
                while (i < s.size() && depth > 0) {
                    if (s[i] == '"') {
                        (void)read_str();
                        continue;
                    }
                    if (s[i] == '{') ++depth;
                    else if (s[i] == '}') --depth;
                    ++i;
                }
            } else if (s[i] == '[') {
                ++i;
                int depth = 1;
                while (i < s.size() && depth > 0) {
                    if (s[i] == '[') ++depth;
                    else if (s[i] == ']') --depth;
                    ++i;
                }
            } else {
                while (i < s.size() && s[i] != ',' && s[i] != '}') ++i;
            }
            (void)self;
        };

        skip_ws();
        if (i >= s.size() || s[i] != '{') throw std::runtime_error("Invalid safetensors JSON root");
        ++i;
        while (i < s.size()) {
            skip_ws();
            if (i < s.size() && s[i] == '}') break;
            const std::string key = read_str();
            skip_ws();
            if (i < s.size() && s[i] == ':') ++i;
            if (key == "__metadata__") {
                skip_val(skip_val);
            } else {
                skip_ws();
                if (i >= s.size() || s[i] != '{') throw std::runtime_error("Expected object for tensor " + key);
                ++i;
                SvTensorMeta meta;
                while (i < s.size()) {
                    skip_ws();
                    if (i < s.size() && s[i] == '}') {
                        ++i;
                        break;
                    }
                    const std::string fk = read_str();
                    skip_ws();
                    if (i < s.size() && s[i] == ':') ++i;
                    if (fk == "dtype") {
                        meta.dtype = read_str();
                    } else if (fk == "shape") {
                        skip_ws();
                        ++i; // '['
                        while (i < s.size()) {
                            skip_ws();
                            if (s[i] == ']') {
                                ++i;
                                break;
                            }
                            meta.shape.push_back(read_int());
                            skip_ws();
                            if (s[i] == ',') ++i;
                        }
                    } else if (fk == "data_offsets") {
                        skip_ws();
                        ++i; // '['
                        meta.begin = static_cast<uint64_t>(read_int());
                        skip_ws();
                        if (s[i] == ',') ++i;
                        meta.end = static_cast<uint64_t>(read_int());
                        skip_ws();
                        if (s[i] == ']') ++i;
                    } else {
                        skip_val(skip_val);
                    }
                    skip_ws();
                    if (i < s.size() && s[i] == ',') ++i;
                }
                entries.emplace(key, std::move(meta));
            }
            skip_ws();
            if (i < s.size() && s[i] == ',') ++i;
        }
    }

    std::vector<float> load_f32(const std::string& name) const {
        auto it = entries.find(name);
        if (it == entries.end()) {
            throw std::runtime_error("SenseVoice safetensors missing tensor: " + name);
        }
        const auto& m = it->second;
        const size_t nbytes = static_cast<size_t>(m.end - m.begin);
        std::ifstream f(path, std::ios::binary);
        f.seekg(static_cast<std::streamoff>(base_offset + m.begin));
        if (m.dtype == "F32") {
            std::vector<float> out(nbytes / 4);
            f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
            return out;
        }
        if (m.dtype == "F16") {
            std::vector<__half> tmp(nbytes / 2);
            f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(nbytes));
            std::vector<float> out(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) out[i] = __half2float(tmp[i]);
            return out;
        }
        throw std::runtime_error("Unsupported dtype " + m.dtype + " for " + name);
    }

    std::vector<__half> load_f16(const std::string& name) const {
        auto it = entries.find(name);
        if (it == entries.end()) {
            throw std::runtime_error("SenseVoice safetensors missing tensor: " + name);
        }
        const auto& m = it->second;
        const size_t nbytes = static_cast<size_t>(m.end - m.begin);
        std::ifstream f(path, std::ios::binary);
        f.seekg(static_cast<std::streamoff>(base_offset + m.begin));
        if (m.dtype == "F16") {
            std::vector<__half> out(nbytes / 2);
            f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
            return out;
        }
        auto f32 = load_f32(name);
        std::vector<__half> out(f32.size());
        for (size_t i = 0; i < f32.size(); ++i) out[i] = __float2half(f32[i]);
        return out;
    }
};

// ---------------------------------------------------------------------------
// CUDA Kernels for SAN-M Conformer Block (LayerNorm, FSMN, Multi-Head Attention, ReLU)
// ---------------------------------------------------------------------------

__global__ void sv_layernorm_f16_kernel(
    const __half* x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* y,
    int T,
    int C,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_sum[256];
    const __half* row = x + static_cast<size_t>(t) * C;
    __half* dst = y + static_cast<size_t>(t) * C;

    float acc = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        acc += __half2float(row[c]);
    }
    s_sum[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        __syncthreads();
    }
    const float mean = s_sum[0] / static_cast<float>(C);
    __syncthreads();

    float var_acc = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float d = __half2float(row[c]) - mean;
        var_acc += d * d;
    }
    s_sum[threadIdx.x] = var_acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv_std = rsqrtf(s_sum[0] / static_cast<float>(C) + eps);
    __syncthreads();

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float norm = (__half2float(row[c]) - mean) * inv_std;
        const float val = w ? (norm * w[c] + b[c]) : norm;
        dst[c] = __float2half(val);
    }
}

__global__ void sv_split_qkv_bias_kernel(
    const __half* __restrict__ qkv,
    const float* __restrict__ bias,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    int T
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kEncDim) return;
    const int t = idx / kEncDim;
    const int c = idx % kEncDim;
    const size_t base = static_cast<size_t>(t) * (3 * kEncDim);
    q_out[idx] = __float2half(__half2float(qkv[base + c]) + bias[c]);
    k_out[idx] = __float2half(__half2float(qkv[base + kEncDim + c]) + bias[kEncDim + c]);
    v_out[idx] = __float2half(__half2float(qkv[base + 2 * kEncDim + c]) + bias[2 * kEncDim + c]);
}

__global__ void sv_fsmn_depthwise_kernel(
    const __half* __restrict__ v_in,      // [T, 512]
    const float* __restrict__ fsmn_w,     // [512, 11]
    __half* __restrict__ fsmn_out,        // [T, 512]
    int T
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kEncDim) return;
    const int t = idx / kEncDim;
    const int c = idx % kEncDim;
    const float* w = fsmn_w + static_cast<size_t>(c) * kFsmnKernel;
    float sum = __half2float(v_in[idx]); // skip connection (`inputs + conv(inputs)`)
    for (int k = 0; k < kFsmnKernel; ++k) {
        const int src_t = t + k - kFsmnPad;
        if (src_t >= 0 && src_t < T) {
            sum += w[k] * __half2float(v_in[static_cast<size_t>(src_t) * kEncDim + c]);
        }
    }
    fsmn_out[idx] = __float2half(sum);
}

// Grid: (T, kHeads=8), Block: 64 threads (1 thread per head dimension d in 0..63)
__global__ void sv_mha_sdpa_kernel(
    const __half* __restrict__ q,   // [T, 512]
    const __half* __restrict__ k,   // [T, 512]
    const __half* __restrict__ v,   // [T, 512]
    __half* __restrict__ ctx_out,   // [T, 512]
    int T
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= T || h >= kHeads || d >= kHeadDim) return;

    __shared__ float s_scores[kMaxSeqTokens];
    __shared__ float s_red[64];

    const float q_val = __half2float(q[static_cast<size_t>(t) * kEncDim + h * kHeadDim + d]) * 0.125f; // 1/sqrt(64)
    float max_score = -1.0e30f;

    for (int s = 0; s < T; ++s) {
        s_red[d] = q_val * __half2float(k[static_cast<size_t>(s) * kEncDim + h * kHeadDim + d]);
        __syncthreads();
        for (int st = 32; st > 0; st >>= 1) {
            if (d < st) s_red[d] += s_red[d + st];
            __syncthreads();
        }
        if (d == 0) {
            s_scores[s] = s_red[0];
        }
        __syncthreads();
        max_score = fmaxf(max_score, s_scores[s]);
    }

    if (d == 0) {
        float denom = 0.0f;
        for (int s = 0; s < T; ++s) {
            const float e = expf(s_scores[s] - max_score);
            s_scores[s] = e;
            denom += e;
        }
        const float inv = 1.0f / fmaxf(denom, 1.0e-12f);
        for (int s = 0; s < T; ++s) s_scores[s] *= inv;
    }
    __syncthreads();

    float out_v = 0.0f;
    for (int s = 0; s < T; ++s) {
        out_v += s_scores[s] * __half2float(v[static_cast<size_t>(s) * kEncDim + h * kHeadDim + d]);
    }
    ctx_out[static_cast<size_t>(t) * kEncDim + h * kHeadDim + d] = __float2half(out_v);
}

__global__ void sv_add_bias_fsmn_res_kernel(
    const __half* __restrict__ proj,
    const float* __restrict__ bias,
    const __half* __restrict__ fsmn,
    const __half* __restrict__ residual, // nullptr for encoders0.0 (560 -> 512)
    __half* __restrict__ out,
    int n_elems
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const int c = i % kEncDim;
    float v = __half2float(proj[i]) + bias[c] + __half2float(fsmn[i]);
    if (residual) v += __half2float(residual[i]);
    out[i] = __float2half(fminf(65000.0f, fmaxf(-65000.0f, v)));
}

__global__ void sv_bias_relu_kernel(
    __half* __restrict__ x,
    const float* __restrict__ bias,
    int n_elems,
    int C
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const float v = __half2float(x[i]) + bias[i % C];
    x[i] = __float2half(v > 0.0f ? v : 0.0f);
}

__global__ void sv_bias_residual_kernel(
    const __half* __restrict__ x,
    const float* __restrict__ bias,
    __half* __restrict__ dst_residual,
    int n_elems,
    int C
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const float v = __half2float(dst_residual[i]) + __half2float(x[i]) + bias[i % C];
    dst_residual[i] = __float2half(fminf(65000.0f, fmaxf(-65000.0f, v)));
}

__global__ void sv_ctc_top4_softmax_kernel(
    const __half* __restrict__ logits,
    const float* __restrict__ bias,
    int vocab,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs
) {
    // One block of 256 threads per matured LFR row (`blockIdx.x`).
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const __half* row_l = logits + static_cast<size_t>(row) * vocab;

    __shared__ float s_reduce[256];
    __shared__ float s_topv[256 * 4];
    __shared__ int32_t s_topi[256 * 4];

    // Pass 1: row max
    float local_max = -1.0e30f;
    for (int v = tid; v < vocab; v += blockDim.x) {
        const float val = __half2float(row_l[v]) + bias[v];
        if (val > local_max) local_max = val;
    }
    s_reduce[tid] = local_max;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_reduce[tid + stride] > s_reduce[tid]) s_reduce[tid] = s_reduce[tid + stride];
        }
        __syncthreads();
    }
    const float rmax = s_reduce[0];

    // Pass 2: sum exp + per-thread top-4 logits
    float local_sum = 0.0f;
    float tv[4] = {-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f};
    int32_t ti[4] = {0, 0, 0, 0};
    for (int v = tid; v < vocab; v += blockDim.x) {
        const float val = __half2float(row_l[v]) + bias[v];
        local_sum += expf(val - rmax);
        if (val > tv[3]) {
            int pos = 3;
            while (pos > 0 && val > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = val;
            ti[pos] = v;
        }
    }
    s_reduce[tid] = local_sum;
    for (int k = 0; k < 4; ++k) {
        s_topv[tid * 4 + k] = tv[k];
        s_topi[tid * 4 + k] = ti[k];
    }
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_reduce[tid] += s_reduce[tid + stride];
        }
        __syncthreads();
    }

    // Pass 3: thread 0 merges 1024 top candidates -> global top-4 exact probabilities
    if (tid == 0) {
        const float inv_sum = 1.0f / fmaxf(s_reduce[0], 1.0e-12f);
        float gv[4] = {-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f};
        int32_t gi[4] = {0, 0, 0, 0};
        for (int n = 0; n < 256 * 4; ++n) {
            const float val = s_topv[n];
            if (val > gv[3]) {
                int pos = 3;
                while (pos > 0 && val > gv[pos - 1]) {
                    gv[pos] = gv[pos - 1];
                    gi[pos] = gi[pos - 1];
                    --pos;
                }
                gv[pos] = val;
                gi[pos] = s_topi[n];
            }
        }
        for (int k = 0; k < 4; ++k) {
            out_ids[row * 4 + k] = gi[k];
            out_probs[row * 4 + k] = expf(gv[k] - rmax) * inv_sum;
        }
    }
}

__global__ void sv_blend_rwkv_emb_kernel(
    const __half* __restrict__ d_emb_raw,
    int32_t id0, float w0,
    int32_t id1, float w1,
    int32_t id2, float w2,
    int32_t id3, float w3,
    __half* __restrict__ d_out,
    int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float acc = 0.0f;
    if (w0 > 0.0f) acc += w0 * __half2float(d_emb_raw[static_cast<size_t>(id0) * C + c]);
    if (w1 > 0.0f) acc += w1 * __half2float(d_emb_raw[static_cast<size_t>(id1) * C + c]);
    if (w2 > 0.0f) acc += w2 * __half2float(d_emb_raw[static_cast<size_t>(id2) * C + c]);
    if (w3 > 0.0f) acc += w3 * __half2float(d_emb_raw[static_cast<size_t>(id3) * C + c]);
    d_out[c] = __float2half(acc);
}

void sv_gemm_row_major(
    cublasHandle_t cublas,
    int T_rows,
    int out_dim,
    int in_dim,
    const __half* d_x_TxIn,
    const __half* d_w_OutxIn,
    __half* d_y_TxOut
) {
    // Row-major Y[T, Out] = X[T, In] @ W[Out, In]^T  <=>  Col-major Y^T[Out, T] = W^T[Out, In] * X^T[In, T]
    const float alpha = 1.0f;
    const float beta = 0.0f;
    sv_cublas_check(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            out_dim,
            T_rows,
            in_dim,
            &alpha,
            d_w_OutxIn,
            CUDA_R_16F,
            in_dim,
            d_x_TxIn,
            CUDA_R_16F,
            in_dim,
            &beta,
            d_y_TxOut,
            CUDA_R_16F,
            out_dim,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ),
        "sv_gemm_row_major"
    );
}

struct SanmBlockGpu {
    int in_dim = kEncDim;
    SvDevBuf<float> norm1_w, norm1_b;
    SvDevBuf<__half> qkv_w;
    SvDevBuf<float> qkv_b;
    SvDevBuf<float> fsmn_w;
    SvDevBuf<__half> out_w;
    SvDevBuf<float> out_b;
    SvDevBuf<float> norm2_w, norm2_b;
    SvDevBuf<__half> ffn_w1;
    SvDevBuf<float> ffn_b1;
    SvDevBuf<__half> ffn_w2;
    SvDevBuf<float> ffn_b2;

    void load(const SvSafeTensors& st, const std::string& prefix, int input_dim) {
        in_dim = input_dim;
        norm1_w.upload(st.load_f32(prefix + "norm1.weight"), "sv norm1_w");
        norm1_b.upload(st.load_f32(prefix + "norm1.bias"), "sv norm1_b");
        qkv_w.upload(st.load_f16(prefix + "self_attn.linear_q_k_v.weight"), "sv qkv_w");
        qkv_b.upload(st.load_f32(prefix + "self_attn.linear_q_k_v.bias"), "sv qkv_b");
        fsmn_w.upload(st.load_f32(prefix + "self_attn.fsmn_block.weight"), "sv fsmn_w");
        out_w.upload(st.load_f16(prefix + "self_attn.linear_out.weight"), "sv out_w");
        out_b.upload(st.load_f32(prefix + "self_attn.linear_out.bias"), "sv out_b");
        norm2_w.upload(st.load_f32(prefix + "norm2.weight"), "sv norm2_w");
        norm2_b.upload(st.load_f32(prefix + "norm2.bias"), "sv norm2_b");
        ffn_w1.upload(st.load_f16(prefix + "feed_forward.w_1.weight"), "sv ffn_w1");
        ffn_b1.upload(st.load_f32(prefix + "feed_forward.w_1.bias"), "sv ffn_b1");
        ffn_w2.upload(st.load_f16(prefix + "feed_forward.w_2.weight"), "sv ffn_w2");
        ffn_b2.upload(st.load_f32(prefix + "feed_forward.w_2.bias"), "sv ffn_b2");
    }
};

} // namespace

struct SenseVoicePerceptionEncoder::Impl {
    LightningThinkerEngine* adapter_engine = nullptr;
    cublasHandle_t cublas = nullptr;

    float xscale = 22.627417f; // sqrt(512)
    int left_ctx_lfr = 40;

    std::vector<float> query_prefix;   // [4 * 560]
    std::vector<float> sinusoidal_pe;  // [max_pe * 560]
    int max_pe_len = 0;
    std::vector<float> mel_banks;      // [80 * 257]
    std::vector<float> povey_window;   // [400]
    std::vector<float> cmvn_neg_mean;  // [560]
    std::vector<float> cmvn_inv_std;   // [560]

    // Precomputed 257 x 400 DFT tables for zero-dependency 512-pt real FFT on 8 frames (80ms)
    std::vector<float> dft_cos;        // [257 * 400]
    std::vector<float> dft_sin;        // [257 * 400]

    // Streaming audio / Mel / LFR state
    std::vector<float> pcm_tail;
    float prev_sample = 0.0f;
    std::deque<std::array<float, 80>> mel_queue;
    std::array<float, 80> first_mel_frame{};
    bool has_first_mel = false;
    std::deque<std::array<float, kInDim0>> lfr_history;

    // GPU SAN-M Encoder weights
    SanmBlockGpu enc0;
    std::vector<SanmBlockGpu> encoders;
    SvDevBuf<float> after_norm_w, after_norm_b;
    std::vector<SanmBlockGpu> tp_encoders;
    SvDevBuf<float> tp_norm_w, tp_norm_b;

    // GPU activation workspace for `[T <= 64]`
    SvDevBuf<__half> d_in560;
    SvDevBuf<__half> d_x;
    SvDevBuf<__half> d_norm;
    SvDevBuf<__half> d_qkv;
    SvDevBuf<__half> d_q, d_k, d_v;
    SvDevBuf<__half> d_fsmn;
    SvDevBuf<__half> d_ctx;
    SvDevBuf<__half> d_proj;
    SvDevBuf<__half> d_ffn;
    SvDevBuf<__half> d_feat_512;

    // Optional Continuous Soft-Semantic CTC -> RWKV-7 Embedding Bridge (zero extra runtime deps!)
    bool has_ctc_bridge = false;
    int ctc_vocab = 0;
    SvDevBuf<__half> ctc_w;          // [ctc_vocab, 512]
    SvDevBuf<float> ctc_b;           // [ctc_vocab]
    std::vector<int32_t> h_rwkv_lut; // [ctc_vocab] -> RWKV-7 vocab ID (0 = blank/suppressed)
    SvDevBuf<__half> d_ctc_in;       // [2, 512]
    SvDevBuf<__half> d_ctc_logits;   // [2, ctc_vocab]
    SvDevBuf<int32_t> d_ctc_top_ids; // [2, 4]
    SvDevBuf<float> d_ctc_top_probs; // [2, 4]
    int total_lfr_pushed = 0;
    int prev_ctc_top1 = 0;
    int active_audio_countdown = 0;

    Impl(const std::string& path_or_dir, LightningThinkerEngine* eng)
        : adapter_engine(eng) {
        std::string st_path = path_or_dir;
        if (std::filesystem::is_directory(st_path)) {
            const auto p1 = std::filesystem::path(st_path) / "sensevoice_encoder_512.safetensors";
            const auto p2 = std::filesystem::path(st_path) / "model.safetensors";
            if (std::filesystem::exists(p1)) st_path = p1.string();
            else st_path = p2.string();
        }
        SvSafeTensors st(st_path);
        const auto meta = st.load_f32("frontend.meta");
        if (meta.size() >= 5) {
            xscale = meta[0];
            left_ctx_lfr = std::clamp(static_cast<int>(std::lround(meta[1])), 4, kMaxSeqTokens - kPrefixTokens - 2);
        }
        const int num_enc = (meta.size() >= 4) ? static_cast<int>(std::lround(meta[3])) : 49;
        const int num_tp = (meta.size() >= 5) ? static_cast<int>(std::lround(meta[4])) : 20;

        query_prefix = st.load_f32("frontend.query_prefix");
        sinusoidal_pe = st.load_f32("frontend.sinusoidal_pe");
        max_pe_len = static_cast<int>(sinusoidal_pe.size() / kInDim0);
        mel_banks = st.load_f32("frontend.mel_banks");
        povey_window = st.load_f32("frontend.window");
        cmvn_neg_mean = st.load_f32("frontend.cmvn_neg_mean");
        cmvn_inv_std = st.load_f32("frontend.cmvn_inv_std");

        dft_cos.resize(257 * 400);
        dft_sin.resize(257 * 400);
        for (int k = 0; k < 257; ++k) {
            for (int n = 0; n < 400; ++n) {
                const float ang = -2.0f * kPi * static_cast<float>(k) * static_cast<float>(n) / 512.0f;
                dft_cos[static_cast<size_t>(k) * 400 + n] = std::cos(ang);
                dft_sin[static_cast<size_t>(k) * 400 + n] = std::sin(ang);
            }
        }

        sv_cublas_check(cublasCreate(&cublas), "cublasCreate");

        enc0.load(st, "encoder.encoders0.0.", kInDim0);
        encoders.resize(static_cast<size_t>(num_enc));
        for (int i = 0; i < num_enc; ++i) {
            encoders[static_cast<size_t>(i)].load(st, "encoder.encoders." + std::to_string(i) + ".", kEncDim);
        }
        after_norm_w.upload(st.load_f32("encoder.after_norm.weight"), "sv after_norm_w");
        after_norm_b.upload(st.load_f32("encoder.after_norm.bias"), "sv after_norm_b");

        tp_encoders.resize(static_cast<size_t>(num_tp));
        for (int i = 0; i < num_tp; ++i) {
            tp_encoders[static_cast<size_t>(i)].load(st, "encoder.tp_encoders." + std::to_string(i) + ".", kEncDim);
        }
        tp_norm_w.upload(st.load_f32("encoder.tp_norm.weight"), "sv tp_norm_w");
        tp_norm_b.upload(st.load_f32("encoder.tp_norm.bias"), "sv tp_norm_b");

        d_in560.alloc(kMaxSeqTokens * kInDim0, "sv d_in560");
        d_x.alloc(kMaxSeqTokens * kEncDim, "sv d_x");
        d_norm.alloc(kMaxSeqTokens * kInDim0, "sv d_norm");
        d_qkv.alloc(kMaxSeqTokens * 3 * kEncDim, "sv d_qkv");
        d_q.alloc(kMaxSeqTokens * kEncDim, "sv d_q");
        d_k.alloc(kMaxSeqTokens * kEncDim, "sv d_k");
        d_v.alloc(kMaxSeqTokens * kEncDim, "sv d_v");
        d_fsmn.alloc(kMaxSeqTokens * kEncDim, "sv d_fsmn");
        d_ctx.alloc(kMaxSeqTokens * kEncDim, "sv d_ctx");
        d_proj.alloc(kMaxSeqTokens * kEncDim, "sv d_proj");
        d_ffn.alloc(kMaxSeqTokens * kFfnDim, "sv d_ffn");
        d_feat_512.alloc(kEncDim, "sv d_feat_512");

        if (st.entries.count("ctc.weight") && st.entries.count("ctc.bias") && st.entries.count("ctc.rwkv_lut")) {
            auto b_vec = st.load_f32("ctc.bias");
            auto lut_f = st.load_f32("ctc.rwkv_lut");
            auto w_vec = st.load_f16("ctc.weight");
            ctc_vocab = static_cast<int>(b_vec.size());
            if (ctc_vocab > 0 && static_cast<int>(lut_f.size()) == ctc_vocab &&
                w_vec.size() == static_cast<size_t>(ctc_vocab) * kEncDim) {
                ctc_w.upload(w_vec, "sv ctc_w");
                ctc_b.upload(b_vec, "sv ctc_b");
                h_rwkv_lut.resize(static_cast<size_t>(ctc_vocab));
                for (int i = 0; i < ctc_vocab; ++i) {
                    h_rwkv_lut[static_cast<size_t>(i)] = static_cast<int32_t>(std::lround(lut_f[static_cast<size_t>(i)]));
                }
                d_ctc_in.alloc(2 * kEncDim, "sv d_ctc_in");
                d_ctc_logits.alloc(static_cast<size_t>(2) * ctc_vocab, "sv d_ctc_logits");
                d_ctc_top_ids.alloc(8, "sv d_ctc_top_ids");
                d_ctc_top_probs.alloc(8, "sv d_ctc_top_probs");
                has_ctc_bridge = true;
            }
        }
    }

    ~Impl() {
        if (cublas) cublasDestroy(cublas);
    }

    void reset() {
        pcm_tail.clear();
        prev_sample = 0.0f;
        mel_queue.clear();
        has_first_mel = false;
        lfr_history.clear();
        total_lfr_pushed = 0;
        prev_ctc_top1 = 0;
        active_audio_countdown = 0;
    }

    int push_pcm_and_extract_lfr(const float* pcm_1280) {
        int newly_pushed = 0;
        // Scale [-1, 1] float PCM to 16-bit signed range (* 32768) matching SenseVoice `normalize_samples=0`!
        const size_t old_n = pcm_tail.size();
        pcm_tail.resize(old_n + 1280);
        for (int i = 0; i < 1280; ++i) {
            pcm_tail[old_n + static_cast<size_t>(i)] = pcm_1280[i] * 32768.0f;
        }

        // Extract 25ms (400-sample) frames every 10ms (160 samples)
        size_t pos = 0;
        std::array<float, 400> frame_buf{};
        std::array<float, 257> power_spec{};
        while (pos + 400 <= pcm_tail.size()) {
            float mean = 0.0f;
            for (int n = 0; n < 400; ++n) mean += pcm_tail[pos + static_cast<size_t>(n)];
            mean /= 400.0f;

            for (int n = 0; n < 400; ++n) {
                const float cur = pcm_tail[pos + static_cast<size_t>(n)] - mean;
                const float prev = (n == 0) ? prev_sample : (pcm_tail[pos + static_cast<size_t>(n - 1)] - mean);
                frame_buf[static_cast<size_t>(n)] = (cur - 0.97f * prev) * povey_window[static_cast<size_t>(n)];
            }
            prev_sample = pcm_tail[pos + 159] - mean;

            for (int k = 0; k < 257; ++k) {
                const float* c_row = dft_cos.data() + static_cast<size_t>(k) * 400;
                const float* s_row = dft_sin.data() + static_cast<size_t>(k) * 400;
                float re = 0.0f;
                float im = 0.0f;
                for (int n = 0; n < 400; ++n) {
                    re += frame_buf[static_cast<size_t>(n)] * c_row[n];
                    im += frame_buf[static_cast<size_t>(n)] * s_row[n];
                }
                power_spec[static_cast<size_t>(k)] = re * re + im * im;
            }

            std::array<float, 80> mel{};
            for (int m = 0; m < 80; ++m) {
                const float* fb = mel_banks.data() + static_cast<size_t>(m) * 257;
                float e = 0.0f;
                for (int k = 0; k < 257; ++k) e += fb[k] * power_spec[static_cast<size_t>(k)];
                mel[static_cast<size_t>(m)] = std::log(std::max(e, 1.1920929e-7f));
            }

            if (!has_first_mel) {
                first_mel_frame = mel;
                has_first_mel = true;
                // FunASR LFR(m=7, n=6) left-pads `(m - 1) // 2 = 3` copies of the first Mel frame!
                for (int pad = 0; pad < 3; ++pad) mel_queue.push_back(first_mel_frame);
            }
            mel_queue.push_back(mel);
            pos += 160;
        }
        if (pos > 0) {
            pcm_tail.erase(pcm_tail.begin(), pcm_tail.begin() + static_cast<std::ptrdiff_t>(pos));
        }

        // Stack `m = 7` Mel frames with stride `n = 6` (60ms per LFR frame) + global CMVN
        while (mel_queue.size() >= 7) {
            std::array<float, kInDim0> lfr{};
            for (int m = 0; m < 7; ++m) {
                std::memcpy(lfr.data() + m * 80, mel_queue[static_cast<size_t>(m)].data(), 80 * sizeof(float));
            }
            for (int d = 0; d < kInDim0; ++d) {
                lfr[static_cast<size_t>(d)] =
                    (lfr[static_cast<size_t>(d)] + cmvn_neg_mean[static_cast<size_t>(d)]) *
                    cmvn_inv_std[static_cast<size_t>(d)];
            }
            lfr_history.push_back(lfr);
            ++total_lfr_pushed;
            ++newly_pushed;
            const size_t max_keep = static_cast<size_t>(left_ctx_lfr + 2);
            while (lfr_history.size() > max_keep) {
                lfr_history.pop_front();
            }
            for (int s = 0; s < 6; ++s) mel_queue.pop_front();
        }
        return newly_pushed;
    }

    void run_sanm_block(const SanmBlockGpu& blk, int T, const __half* d_blk_in, __half* d_blk_out, cudaStream_t stream) {
        const int in_d = blk.in_dim;
        sv_layernorm_f16_kernel<<<T, 256, 0, stream>>>(
            d_blk_in, blk.norm1_w.p, blk.norm1_b.p, d_norm.p, T, in_d, kLnEps
        );
        sv_gemm_row_major(cublas, T, 3 * kEncDim, in_d, d_norm.p, blk.qkv_w.p, d_qkv.p);

        const int elems = T * kEncDim;
        const int grid = (elems + 255) / 256;
        sv_split_qkv_bias_kernel<<<grid, 256, 0, stream>>>(d_qkv.p, blk.qkv_b.p, d_q.p, d_k.p, d_v.p, T);
        sv_fsmn_depthwise_kernel<<<grid, 256, 0, stream>>>(d_v.p, blk.fsmn_w.p, d_fsmn.p, T);

        const dim3 mha_grid(static_cast<unsigned>(T), static_cast<unsigned>(kHeads));
        sv_mha_sdpa_kernel<<<mha_grid, kHeadDim, 0, stream>>>(d_q.p, d_k.p, d_v.p, d_ctx.p, T);

        sv_gemm_row_major(cublas, T, kEncDim, kEncDim, d_ctx.p, blk.out_w.p, d_proj.p);
        sv_add_bias_fsmn_res_kernel<<<grid, 256, 0, stream>>>(
            d_proj.p, blk.out_b.p, d_fsmn.p, (in_d == kEncDim ? d_blk_in : nullptr), d_blk_out, elems
        );

        sv_layernorm_f16_kernel<<<T, 256, 0, stream>>>(
            d_blk_out, blk.norm2_w.p, blk.norm2_b.p, d_norm.p, T, kEncDim, kLnEps
        );
        sv_gemm_row_major(cublas, T, kFfnDim, kEncDim, d_norm.p, blk.ffn_w1.p, d_ffn.p);
        const int ffn_elems = T * kFfnDim;
        sv_bias_relu_kernel<<<(ffn_elems + 255) / 256, 256, 0, stream>>>(d_ffn.p, blk.ffn_b1.p, ffn_elems, kFfnDim);
        sv_gemm_row_major(cublas, T, kEncDim, kFfnDim, d_ffn.p, blk.ffn_w2.p, d_proj.p);
        sv_bias_residual_kernel<<<grid, 256, 0, stream>>>(d_proj.p, blk.ffn_b2.p, d_blk_out, elems, kEncDim);
    }
};

SenseVoicePerceptionEncoder::SenseVoicePerceptionEncoder(
    const std::string& safetensors_path_or_dir,
    LightningThinkerEngine* adapter_engine
)
    : impl_(std::make_unique<Impl>(safetensors_path_or_dir, adapter_engine)) {
#ifdef HAVE_RWKV_LIGHTNING_CUDA
    if (adapter_engine != nullptr) {
        embed_dim_ = adapter_engine->d_model();
    }
#endif
}

SenseVoicePerceptionEncoder::~SenseVoicePerceptionEncoder() = default;

void SenseVoicePerceptionEncoder::reset_cache() {
    impl_->reset();
}

void SenseVoicePerceptionEncoder::step(
    const float* host_pcm_1280,
    __half* d_audio_embed_out,
    std::string* aux_rnnt_delta,
    cudaStream_t stream
) {
    if (aux_rnnt_delta) aux_rnnt_delta->clear();
    auto& s = *impl_;
    sv_cublas_check(cublasSetStream(s.cublas, stream), "cublasSetStream");

    s.push_pcm_and_extract_lfr(host_pcm_1280);
    if (s.lfr_history.empty()) {
        sv_cuda_check(
            cudaMemsetAsync(d_audio_embed_out, 0, static_cast<size_t>(embed_dim_) * sizeof(__half), stream),
            "zero initial audio embed"
        );
        return;
    }

    // Build `[T_seq = 4 + T_lfr, 560]` input with xscale (`sqrt(512)`) + SinusoidalPositionEncoder
    const int T_lfr = static_cast<int>(s.lfr_history.size());
    const int T_seq = std::min(kMaxSeqTokens, kPrefixTokens + T_lfr);
    std::vector<__half> host_in(static_cast<size_t>(T_seq) * kInDim0);

    for (int t = 0; t < T_seq; ++t) {
        const float* src = (t < kPrefixTokens)
            ? (s.query_prefix.data() + static_cast<size_t>(t) * kInDim0)
            : s.lfr_history[static_cast<size_t>(t - kPrefixTokens)].data();
        const float* pe = (t < s.max_pe_len)
            ? (s.sinusoidal_pe.data() + static_cast<size_t>(t) * kInDim0)
            : nullptr;
        for (int d = 0; d < kInDim0; ++d) {
            const float val = src[d] * s.xscale + (pe ? pe[d] : 0.0f);
            host_in[static_cast<size_t>(t) * kInDim0 + d] = __float2half(val);
        }
    }

    sv_cuda_check(
        cudaMemcpyAsync(
            s.d_in560.p,
            host_in.data(),
            host_in.size() * sizeof(__half),
            cudaMemcpyHostToDevice,
            stream
        ),
        "upload SenseVoice LFR window"
    );

    // Run 70 SAN-M Conformer layers on GPU
    s.run_sanm_block(s.enc0, T_seq, s.d_in560.p, s.d_x.p, stream);
    for (const auto& blk : s.encoders) {
        s.run_sanm_block(blk, T_seq, s.d_x.p, s.d_x.p, stream);
    }
    sv_layernorm_f16_kernel<<<T_seq, 256, 0, stream>>>(
        s.d_x.p, s.after_norm_w.p, s.after_norm_b.p, s.d_x.p, T_seq, kEncDim, kLnEps
    );
    for (const auto& blk : s.tp_encoders) {
        s.run_sanm_block(blk, T_seq, s.d_x.p, s.d_x.p, stream);
    }
    sv_layernorm_f16_kernel<<<T_seq, 256, 0, stream>>>(
        s.d_x.p, s.tp_norm_w.p, s.tp_norm_b.p, s.d_x.p, T_seq, kEncDim, kLnEps
    );

    // 4-LFR (240ms) sliding lookahead inside SenseVoice's bidirectional SAN-M Conformer + 20L TP tail
    // so we emit true lexical/semantic representations instead of right-edge punctuation (`。`)!
    // Matches Python `_NativeSafetensorsSenseVoiceGPU::extract_single_16k` bit-for-bit.
    constexpr int kStreamingLookaheadLfr = 4;
    const int out_pos = std::max(kPrefixTokens, T_seq - 1 - kStreamingLookaheadLfr);
    const __half* d_latest = s.d_x.p + static_cast<size_t>(out_pos) * kEncDim;
    __half* norm_dst = (s.adapter_engine != nullptr) ? s.d_feat_512.p : d_audio_embed_out;
    sv_layernorm_f16_kernel<<<1, 256, 0, stream>>>(
        d_latest, nullptr, nullptr, norm_dst, 1, kEncDim, kLnEps
    );

#ifdef HAVE_RWKV_LIGHTNING_CUDA
    if (s.adapter_engine != nullptr) {
        s.adapter_engine->project_audio_features_gpu(s.d_feat_512.p, d_audio_embed_out, stream);
    }
#endif
}

bool SenseVoicePerceptionEncoder::has_soft_semantic_bridge() const noexcept {
    return impl_->has_ctc_bridge;
}

int SenseVoicePerceptionEncoder::step_soft_semantic(
    const float* host_pcm_1280,
    float in_rms,
    __half* d_soft_embeds_out,
    cudaStream_t stream
) {
    auto& s = *impl_;
    if (!s.has_ctc_bridge || s.adapter_engine == nullptr || d_soft_embeds_out == nullptr) {
        return 0;
    }
    sv_cublas_check(cublasSetStream(s.cublas, stream), "cublasSetStream");

    const int newly_pushed = s.push_pcm_and_extract_lfr(host_pcm_1280);
    if (in_rms >= 0.010f) {
        // Refresh 480ms (6-frame) activity window so the 240ms lookahead tail always flushes cleanly!
        s.active_audio_countdown = 6;
    } else if (s.active_audio_countdown > 0) {
        --s.active_audio_countdown;
    }

    constexpr int kStreamingLookaheadLfr = 4;
    if (newly_pushed <= 0 || s.total_lfr_pushed <= kStreamingLookaheadLfr || s.active_audio_countdown <= 0) {
        if (s.active_audio_countdown <= 0) {
            s.prev_ctc_top1 = 0;
        }
        return 0;
    }

    const int T_lfr = static_cast<int>(s.lfr_history.size());
    const int T_seq = std::min(kMaxSeqTokens, kPrefixTokens + T_lfr);
    std::vector<__half> host_in(static_cast<size_t>(T_seq) * kInDim0);
    for (int t = 0; t < T_seq; ++t) {
        const float* src = (t < kPrefixTokens)
            ? (s.query_prefix.data() + static_cast<size_t>(t) * kInDim0)
            : s.lfr_history[static_cast<size_t>(t - kPrefixTokens)].data();
        const float* pe = (t < s.max_pe_len)
            ? (s.sinusoidal_pe.data() + static_cast<size_t>(t) * kInDim0)
            : nullptr;
        for (int d = 0; d < kInDim0; ++d) {
            const float val = src[d] * s.xscale + (pe ? pe[d] : 0.0f);
            host_in[static_cast<size_t>(t) * kInDim0 + d] = __float2half(val);
        }
    }

    sv_cuda_check(
        cudaMemcpyAsync(s.d_in560.p, host_in.data(), host_in.size() * sizeof(__half), cudaMemcpyHostToDevice, stream),
        "upload SenseVoice LFR window (soft_semantic)"
    );

    s.run_sanm_block(s.enc0, T_seq, s.d_in560.p, s.d_x.p, stream);
    for (const auto& blk : s.encoders) {
        s.run_sanm_block(blk, T_seq, s.d_x.p, s.d_x.p, stream);
    }
    sv_layernorm_f16_kernel<<<T_seq, 256, 0, stream>>>(
        s.d_x.p, s.after_norm_w.p, s.after_norm_b.p, s.d_x.p, T_seq, kEncDim, kLnEps
    );
    for (const auto& blk : s.tp_encoders) {
        s.run_sanm_block(blk, T_seq, s.d_x.p, s.d_x.p, stream);
    }
    sv_layernorm_f16_kernel<<<T_seq, 256, 0, stream>>>(
        s.d_x.p, s.tp_norm_w.p, s.tp_norm_b.p, s.d_x.p, T_seq, kEncDim, kLnEps
    );

    // Gather all newly matured LFR frames in chronological order (1 or 2 per 80ms step -> ZERO dropped words!)
    const int n_eval = std::min(2, newly_pushed);
    int pos_list[2] = {0, 0};
    int n_valid_pos = 0;
    for (int k = n_eval - 1; k >= 0; --k) {
        const int p = T_seq - 1 - kStreamingLookaheadLfr - k;
        if (p >= kPrefixTokens) {
            pos_list[n_valid_pos++] = p;
        }
    }
    if (n_valid_pos == 0) {
        return 0;
    }
    for (int r = 0; r < n_valid_pos; ++r) {
        sv_cuda_check(
            cudaMemcpyAsync(
                s.d_ctc_in.p + static_cast<size_t>(r) * kEncDim,
                s.d_x.p + static_cast<size_t>(pos_list[r]) * kEncDim,
                static_cast<size_t>(kEncDim) * sizeof(__half),
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "gather matured LFR frame"
        );
    }

    // Continuous CTC logits: [n_valid_pos, 512] @ [25055, 512]^T -> [n_valid_pos, 25055]
    sv_gemm_row_major(s.cublas, n_valid_pos, s.ctc_vocab, kEncDim, s.d_ctc_in.p, s.ctc_w.p, s.d_ctc_logits.p);
    sv_ctc_top4_softmax_kernel<<<n_valid_pos, 256, 0, stream>>>(
        s.d_ctc_logits.p, s.ctc_b.p, s.ctc_vocab, s.d_ctc_top_ids.p, s.d_ctc_top_probs.p
    );

    int32_t h_ids[8] = {};
    float h_probs[8] = {};
    sv_cuda_check(
        cudaMemcpyAsync(h_ids, s.d_ctc_top_ids.p, static_cast<size_t>(n_valid_pos) * 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
        "copy ctc top4 ids"
    );
    sv_cuda_check(
        cudaMemcpyAsync(h_probs, s.d_ctc_top_probs.p, static_cast<size_t>(n_valid_pos) * 4 * sizeof(float), cudaMemcpyDeviceToHost, stream),
        "copy ctc top4 probs"
    );
    sv_cuda_check(cudaStreamSynchronize(stream), "sync ctc top4");

    int emitted = 0;
#ifdef HAVE_RWKV_LIGHTNING_CUDA
    const __half* d_emb_raw = s.adapter_engine->raw_emb_table_gpu();
    const int C = embed_dim_;
    for (int r = 0; r < n_valid_pos; ++r) {
        const int32_t top1_sv = h_ids[r * 4 + 0];
        if (top1_sv == 0) {
            s.prev_ctc_top1 = 0;
            continue;
        }
        int32_t rw_ids[4] = {0, 0, 0, 0};
        float rw_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mass = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int32_t sv_id = h_ids[r * 4 + k];
            const float pr = h_probs[r * 4 + k];
            if (sv_id > 0 && sv_id < s.ctc_vocab) {
                const int32_t rid = s.h_rwkv_lut[static_cast<size_t>(sv_id)];
                if (rid > 0) {
                    rw_ids[k] = rid;
                    rw_w[k] = pr;
                    mass += pr;
                }
            }
        }
        if (mass > 0.35f && top1_sv != s.prev_ctc_top1 && rw_ids[0] > 0) {
            const float inv_m = 1.0f / mass;
            sv_blend_rwkv_emb_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
                d_emb_raw,
                rw_ids[0], rw_w[0] * inv_m,
                rw_ids[1], rw_w[1] * inv_m,
                rw_ids[2], rw_w[2] * inv_m,
                rw_ids[3], rw_w[3] * inv_m,
                d_soft_embeds_out + static_cast<size_t>(emitted) * C,
                C
            );
            ++emitted;
        }
        s.prev_ctc_top1 = top1_sv;
    }
#endif
    return emitted;
}

} // namespace duplex
