#include "duplex/rwkv_mimi_talker.hpp"
#include "duplex/audio_frontend.hpp"
#include "duplex/lightning_thinker_engine.hpp"
#include "modality_fusion.cuh"
#include "talker_depth_ops.cuh"

#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace duplex {
namespace {

void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(what) + " (cublasStatus=" + std::to_string(static_cast<int>(st)) + ")"
        );
    }
}

template <typename T>
struct DeviceVec {
    T* ptr = nullptr;
    size_t count = 0;

    DeviceVec() = default;
    ~DeviceVec() {
        if (ptr) cudaFree(ptr);
    }
    DeviceVec(const DeviceVec&) = delete;
    DeviceVec& operator=(const DeviceVec&) = delete;
    DeviceVec(DeviceVec&& other) noexcept
        : ptr(std::exchange(other.ptr, nullptr)), count(std::exchange(other.count, 0)) {}
    DeviceVec& operator=(DeviceVec&& other) noexcept {
        if (this != &other) {
            if (ptr) cudaFree(ptr);
            ptr = std::exchange(other.ptr, nullptr);
            count = std::exchange(other.count, 0);
        }
        return *this;
    }

    void alloc(size_t n, const char* label) {
        if (ptr) {
            cuda_check(cudaFree(ptr), label);
            ptr = nullptr;
        }
        count = n;
        if (n > 0) {
            cuda_check(cudaMalloc(&ptr, n * sizeof(T)), label);
        }
    }

    void upload(const std::vector<T>& host, const char* label) {
        alloc(host.size(), label);
        if (!host.empty()) {
            cuda_check(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), label);
        }
    }
};

std::vector<__half> make_det_f16(size_t n, float scale, float bias, int seed) {
    std::vector<__half> out(n);
    for (size_t i = 0; i < n; ++i) {
        const float v = bias + scale * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 37) * 0.043f);
        out[i] = __float2half(v);
    }
    return out;
}

void gemm_f16_mat_vec(
    cublasHandle_t handle,
    int M,
    int K,
    const __half* W_row_major_MxK,
    const __half* x_K,
    __half* y_M
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublas_check(
        cublasGemmEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            M,
            1,
            K,
            &alpha,
            W_row_major_MxK,
            CUDA_R_16F,
            K,
            x_K,
            CUDA_R_16F,
            K,
            &beta,
            y_M,
            CUDA_R_16F,
            M,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ),
        "talker cublasGemmEx matvec"
    );
}

struct DepthLayerWeights {
    DeviceVec<__half> ln_w;
    DeviceVec<__half> ln_b;
    DeviceVec<__half> w_gate; // [D_ffn, D_depth]
    DeviceVec<__half> w_up;   // [D_ffn, D_depth]
    DeviceVec<__half> w_down; // [D_depth, D_ffn]
};

} // namespace

// ---------------------------------------------------------------------------
// HarmonicMimiStubDecoder
// ---------------------------------------------------------------------------

void HarmonicMimiStubDecoder::reset() {
    phase_ = 0.0;
}

void HarmonicMimiStubDecoder::decode_frame(
    const std::array<int32_t, kMimiNumCodebooks>& codes,
    float* host_pcm_1920_out
) {
    if (host_pcm_1920_out == nullptr) return;
    constexpr double kTwoPi = 6.28318530717958647692;
    const double base_hz = 180.0 + static_cast<double>(codes[0] % 64) * 4.0;
    const double mod_hz = 2.0 * base_hz + static_cast<double>(codes[1] % 32) * 3.0;
    const double phase_step = kTwoPi * base_hz / static_cast<double>(kOutputSampleRate);
    const double mod_ratio = mod_hz / base_hz;

    for (int i = 0; i < kOutputFrameSamples; ++i) {
        const float sample =
            0.18f * static_cast<float>(std::sin(phase_)) +
            0.06f * static_cast<float>(std::sin(phase_ * mod_ratio));
        host_pcm_1920_out[i] = sample;
        phase_ += phase_step;
        if (phase_ > kTwoPi) phase_ -= kTwoPi;
    }
}

// ---------------------------------------------------------------------------
// LightningRwkvMimiTalker
// ---------------------------------------------------------------------------

struct LightningRwkvMimiTalker::Impl {
    LightningTalkerOptions opts;
    std::unique_ptr<IMimiAcousticDecoder> decoder;
    std::unique_ptr<LightningThinkerEngine> backbone;
    ILightningThinkerEngine::SessionHandle session = 0;
    cublasHandle_t cublas = nullptr;

    int D_thinker = 0;
    int D_talker = 0;
    int D_depth = 0;
    int D_ffn = 0;
    int L_depth = 0;
    int V = kVocabSize;
    int Q = kMimiNumCodebooks;
    int K = kMimiCodebookSize;

    // Talker weights
    DeviceVec<__half> w_proj; // [D_talker, D_thinker]
    DeviceVec<__half> b_proj; // [D_talker]
    DeviceVec<__half> d_acoustic_emb; // [Q * K * D_talker]

    // 4L Depth Head weights
    DeviceVec<__half> w_in; // [D_depth, D_talker]
    DeviceVec<__half> b_in; // [D_depth]
    std::vector<DepthLayerWeights> depth_layers;
    std::vector<DeviceVec<__half>> code_heads; // [Q] tensors of [K, D_depth]
    DeviceVec<__half> d_depth_code_emb; // [Q * K * D_depth]

    // Scratch GPU buffers
    DeviceVec<__half> d_zero_thinker_hidden;
    DeviceVec<__half> d_proj_hidden;
    DeviceVec<__half> d_talker_in;
    DeviceVec<__half> d_talker_hidden;
    DeviceVec<__half> d_depth_state;
    DeviceVec<__half> d_depth_norm;
    DeviceVec<__half> d_ffn_gate;
    DeviceVec<__half> d_ffn_up;
    DeviceVec<__half> d_ffn_act;
    DeviceVec<__half> d_ffn_out;
    DeviceVec<__half> d_code_logits;
    DeviceVec<int32_t> d_prev_codes;
    DeviceVec<int32_t> d_out_codes;

    // Runtime conversation state
    bool was_speaking = false;
    std::array<int32_t, kMimiNumCodebooks> prev_codes{};

    Impl(LightningTalkerOptions o, std::unique_ptr<IMimiAcousticDecoder> dec)
        : opts(std::move(o)), decoder(std::move(dec)) {
        if (opts.talker_model_path.empty()) {
            throw std::invalid_argument("LightningTalkerOptions::talker_model_path is required");
        }
        if (opts.thinker_d_model <= 0 || opts.depth_dim <= 0 ||
            opts.depth_ffn_dim <= 0 || opts.depth_layers <= 0) {
            throw std::invalid_argument("LightningTalkerOptions dimensions must be positive");
        }
        if (!decoder) {
            decoder = std::make_unique<HarmonicMimiStubDecoder>();
        }

        LightningThinkerOptions bb_opts;
        bb_opts.model_path = opts.talker_model_path;
        bb_opts.duplex_checkpoint_path = opts.depth_weights_path;
        bb_opts.load_tool_head_from_model = false;
        bb_opts.use_wkv32 = opts.use_wkv32;
        bb_opts.cmix_sparse = opts.cmix_sparse;
        bb_opts.duplex_cfg = opts.duplex_cfg;
        backbone = std::make_unique<LightningThinkerEngine>(bb_opts);
        session = backbone->create_session("zero");

        D_thinker = opts.thinker_d_model;
        D_talker = backbone->d_model();
        V = backbone->vocab_size();
        D_depth = opts.depth_dim;
        D_ffn = opts.depth_ffn_dim;
        L_depth = opts.depth_layers;
        Q = opts.duplex_cfg.mimi_num_codebooks;
        K = opts.duplex_cfg.mimi_codebook_size;
        if (Q != kMimiNumCodebooks) {
            throw std::invalid_argument("Talker currently requires mimi_num_codebooks == 8");
        }

        cublas_check(cublasCreate(&cublas), "create talker cublas");

        init_weights_and_buffers();
    }

    ~Impl() {
        if (backbone && session != 0) {
            backbone->destroy_session(session);
            session = 0;
        }
        if (cublas) {
            cublasDestroy(cublas);
        }
    }

    void init_weights_and_buffers() {
        std::map<std::string, std::vector<__half>> loaded_f16;
        if (!opts.depth_weights_path.empty()) {
            auto archive = llm_infer::PthArchive::open(opts.depth_weights_path, true);
            if (!archive.ok()) {
                throw std::runtime_error("open depth_weights_path failed: " + archive.status().message());
            }
            auto records = llm_infer::parse_pth_tensor_records(archive.value());
            if (!records.ok()) {
                throw std::runtime_error("parse depth_weights_path failed: " + records.status().message());
            }
            for (const auto& rec : records.value()) {
                auto td = llm_infer::load_tensor_as_float(archive.value(), rec);
                if (!td.ok()) {
                    throw std::runtime_error("load depth tensor " + rec.name + ": " + td.status().message());
                }
                std::vector<__half> vals(td.value().values.size());
                for (size_t i = 0; i < vals.size(); ++i) {
                    vals[i] = __float2half(td.value().values[i]);
                }
                loaded_f16.emplace(rec.name, std::move(vals));
            }
        }

        int seed = 101;
        auto load_or_init = [&](DeviceVec<__half>& dst, const std::string& name, size_t n,
                                float scale, float bias, const char* label) {
            auto it = loaded_f16.find(name);
            if (it != loaded_f16.end()) {
                if (it->second.size() != n) {
                    throw std::runtime_error("depth weight shape mismatch for " + name);
                }
                dst.upload(it->second, label);
            } else {
                dst.upload(make_det_f16(n, scale, bias, seed++), label);
            }
        };

        const float s_proj = std::sqrt(1.0f / static_cast<float>(D_thinker)) * 0.35f;
        load_or_init(w_proj, "talker.proj.weight", static_cast<size_t>(D_talker) * D_thinker,
                     s_proj, 0.0f, "talker w_proj");
        load_or_init(b_proj, "talker.proj.bias", static_cast<size_t>(D_talker),
                     0.01f, 0.0f, "talker b_proj");
        load_or_init(d_acoustic_emb, "talker.acoustic_emb",
                     static_cast<size_t>(Q) * K * D_talker, 0.04f, 0.0f, "talker acoustic_emb");

        const float s_in = std::sqrt(1.0f / static_cast<float>(D_talker)) * 0.35f;
        load_or_init(w_in, "depth.in.weight", static_cast<size_t>(D_depth) * D_talker,
                     s_in, 0.0f, "depth w_in");
        load_or_init(b_in, "depth.in.bias", static_cast<size_t>(D_depth),
                     0.01f, 0.0f, "depth b_in");

        const float s_up = std::sqrt(2.0f / static_cast<float>(D_depth)) * 0.25f;
        const float s_down = std::sqrt(1.0f / static_cast<float>(D_ffn)) * 0.25f;
        depth_layers.resize(static_cast<size_t>(L_depth));
        for (int l = 0; l < L_depth; ++l) {
            const std::string p = "depth.layers." + std::to_string(l) + ".";
            auto& dl = depth_layers[static_cast<size_t>(l)];
            load_or_init(dl.ln_w, p + "ln.weight", static_cast<size_t>(D_depth), 0.05f, 1.0f, "depth ln_w");
            load_or_init(dl.ln_b, p + "ln.bias", static_cast<size_t>(D_depth), 0.01f, 0.0f, "depth ln_b");
            load_or_init(dl.w_gate, p + "w_gate.weight", static_cast<size_t>(D_ffn) * D_depth, s_up, 0.0f, "depth w_gate");
            load_or_init(dl.w_up, p + "w_up.weight", static_cast<size_t>(D_ffn) * D_depth, s_up, 0.0f, "depth w_up");
            load_or_init(dl.w_down, p + "w_down.weight", static_cast<size_t>(D_depth) * D_ffn, s_down, 0.0f, "depth w_down");
        }

        const float s_head = std::sqrt(1.0f / static_cast<float>(D_depth)) * 0.5f;
        code_heads.resize(static_cast<size_t>(Q));
        for (int q = 0; q < Q; ++q) {
            load_or_init(code_heads[static_cast<size_t>(q)],
                         "depth.heads." + std::to_string(q) + ".weight",
                         static_cast<size_t>(K) * D_depth, s_head, 0.0f, "depth code head");
        }
        load_or_init(d_depth_code_emb, "depth.code_emb",
                     static_cast<size_t>(Q) * K * D_depth, 0.05f, 0.0f, "depth code_emb");

        d_zero_thinker_hidden.upload(std::vector<__half>(static_cast<size_t>(D_thinker), __float2half(0.0f)),
                                     "talker zero thinker_hidden");
        d_proj_hidden.alloc(static_cast<size_t>(D_talker), "talker proj_hidden");
        d_talker_in.alloc(static_cast<size_t>(D_talker), "talker in");
        d_talker_hidden.alloc(static_cast<size_t>(D_talker), "talker hidden");
        d_depth_state.alloc(static_cast<size_t>(D_depth), "depth state");
        d_depth_norm.alloc(static_cast<size_t>(D_depth), "depth norm");
        d_ffn_gate.alloc(static_cast<size_t>(D_ffn), "depth gate");
        d_ffn_up.alloc(static_cast<size_t>(D_ffn), "depth up");
        d_ffn_act.alloc(static_cast<size_t>(D_ffn), "depth act");
        d_ffn_out.alloc(static_cast<size_t>(D_depth), "depth ffn_out");
        d_code_logits.alloc(static_cast<size_t>(K), "depth code_logits");
        d_prev_codes.alloc(static_cast<size_t>(Q), "talker prev_codes");
        d_out_codes.alloc(static_cast<size_t>(Q), "talker out_codes");
    }
};

LightningRwkvMimiTalker::LightningRwkvMimiTalker(
    const LightningTalkerOptions& opts,
    std::unique_ptr<IMimiAcousticDecoder> decoder
)
    : impl_(std::make_unique<Impl>(opts, std::move(decoder))) {}

LightningRwkvMimiTalker::~LightningRwkvMimiTalker() = default;

void LightningRwkvMimiTalker::reset_state() {
    impl_->backbone->reset_session_to_cached_prompt(impl_->session, "zero");
    impl_->decoder->reset();
    impl_->prev_codes.fill(0);
    impl_->was_speaking = false;
}

void LightningRwkvMimiTalker::step(
    const __half* d_thinker_hidden,
    int32_t text_token,
    TalkerFrameOutput& out,
    float* host_pcm_1920_out,
    cudaStream_t stream
) {
    auto& s = *impl_;
    cublas_check(cublasSetStream(s.cublas, stream), "talker cublasSetStream");

    const __half* thinker_src = d_thinker_hidden ? d_thinker_hidden : s.d_zero_thinker_hidden.ptr;

    // 1. Project Thinker hidden state -> D_talker
    gemm_f16_mat_vec(s.cublas, s.D_talker, s.D_thinker, s.w_proj.ptr, thinker_src, s.d_proj_hidden.ptr);
    cuda_check(
        cuda::launch_f16_add_bias_f16(
            s.d_proj_hidden.ptr, s.b_proj.ptr, s.d_proj_hidden.ptr, s.D_talker, stream
        ),
        "talker proj bias"
    );

    // 2. Cond fusion (proj_hidden + talker_text_emb + sum_q acoustic_emb[prev_codes[q]]) + LN0
    cuda_check(
        cudaMemcpyAsync(
            s.d_prev_codes.ptr,
            s.prev_codes.data(),
            static_cast<size_t>(s.Q) * sizeof(int32_t),
            cudaMemcpyHostToDevice,
            stream
        ),
        "talker upload prev_codes"
    );
    cuda_check(
        cuda::launch_talker_cond_fusion(
            s.d_proj_hidden.ptr,
            s.backbone->raw_emb_table_gpu(),
            text_token,
            s.V,
            s.d_acoustic_emb.ptr,
            s.d_prev_codes.ptr,
            s.Q,
            s.K,
            s.backbone->ln0_weight_gpu(),
            s.backbone->ln0_bias_gpu(),
            s.d_talker_in.ptr,
            s.D_talker,
            s.opts.duplex_cfg.layer_norm_eps,
            true,
            stream
        ),
        "talker cond fusion"
    );

    // 3. Real RWKV-7 Talker backbone step (LN0 already applied)
    s.backbone->forward_raw_embed_step(
        s.session, s.d_talker_in.ptr, /*apply_ln0=*/false, s.d_talker_hidden.ptr, stream
    );

    // 4. Project Talker hidden state -> 4L Depth Head state
    gemm_f16_mat_vec(s.cublas, s.D_depth, s.D_talker, s.w_in.ptr, s.d_talker_hidden.ptr, s.d_depth_state.ptr);
    cuda_check(
        cuda::launch_f16_add_bias_f16(
            s.d_depth_state.ptr, s.b_in.ptr, s.d_depth_state.ptr, s.D_depth, stream
        ),
        "depth in bias"
    );

    // 5. Autoregressive 8-RVQ codebook generation on GPU (zero intermediate D2H syncs)
    for (int q = 0; q < s.Q; ++q) {
        for (int l = 0; l < s.L_depth; ++l) {
            const auto& dl = s.depth_layers[static_cast<size_t>(l)];
            cuda_check(
                cuda::launch_f16_layernorm_f16(
                    s.d_depth_state.ptr, dl.ln_w.ptr, dl.ln_b.ptr, s.d_depth_norm.ptr,
                    s.D_depth, s.opts.duplex_cfg.layer_norm_eps, stream
                ),
                "depth layernorm"
            );
            gemm_f16_mat_vec(s.cublas, s.D_ffn, s.D_depth, dl.w_gate.ptr, s.d_depth_norm.ptr, s.d_ffn_gate.ptr);
            gemm_f16_mat_vec(s.cublas, s.D_ffn, s.D_depth, dl.w_up.ptr, s.d_depth_norm.ptr, s.d_ffn_up.ptr);
            cuda_check(
                cuda::launch_f16_swiglu_f16(s.d_ffn_gate.ptr, s.d_ffn_up.ptr, s.d_ffn_act.ptr, s.D_ffn, stream),
                "depth swiglu"
            );
            gemm_f16_mat_vec(s.cublas, s.D_depth, s.D_ffn, dl.w_down.ptr, s.d_ffn_act.ptr, s.d_ffn_out.ptr);
            cuda_check(
                cuda::launch_f16_residual_add_f16(s.d_depth_state.ptr, s.d_ffn_out.ptr, s.D_depth, stream),
                "depth residual add"
            );
        }

        gemm_f16_mat_vec(
            s.cublas, s.K, s.D_depth, s.code_heads[static_cast<size_t>(q)].ptr,
            s.d_depth_state.ptr, s.d_code_logits.ptr
        );
        cuda_check(
            cuda::launch_f16_argmax_and_add_code_emb(
                s.d_code_logits.ptr,
                s.K,
                q,
                s.d_depth_code_emb.ptr,
                s.d_depth_state.ptr,
                s.D_depth,
                s.d_out_codes.ptr,
                stream
            ),
            "depth argmax + feedback"
        );
    }

    std::array<int32_t, kMimiNumCodebooks> raw_codes{};
    cuda_check(
        cudaMemcpyAsync(
            raw_codes.data(),
            s.d_out_codes.ptr,
            static_cast<size_t>(s.Q) * sizeof(int32_t),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "copy depth codes D2H"
    );
    cuda_check(cudaStreamSynchronize(stream), "sync talker step stream");

    const bool speaking_now = (text_token == to_id(ControlToken::kAgentBos)) ||
                              is_speech_text_token(text_token);

    if (speaking_now) {
        out.mimi_codes = raw_codes;
        s.prev_codes = raw_codes;
        s.decoder->decode_frame(out.mimi_codes, host_pcm_1920_out);
        out.is_silent = false;
        out.trigger_fade_out = false;
        s.was_speaking = true;
    } else if (s.was_speaking) {
        // Barge-in or <|agent_eos|>: emit 20ms cosine fade-out + hard-reset Talker/Mimi state
        if (host_pcm_1920_out != nullptr) {
            s.decoder->decode_frame(raw_codes, host_pcm_1920_out);
            apply_cosine_fade_out(host_pcm_1920_out, kFadeOutSamples);
            std::fill(
                host_pcm_1920_out + kFadeOutSamples,
                host_pcm_1920_out + kOutputFrameSamples,
                0.0f
            );
        }
        out.mimi_codes.fill(0);
        out.is_silent = false;
        out.trigger_fade_out = true;
        s.was_speaking = false;
        s.prev_codes.fill(0);
        s.backbone->reset_session_to_cached_prompt(s.session, "zero");
        s.decoder->reset();
    } else {
        out.mimi_codes.fill(0);
        if (host_pcm_1920_out != nullptr) {
            std::fill_n(host_pcm_1920_out, kOutputFrameSamples, 0.0f);
        }
        out.is_silent = true;
        out.trigger_fade_out = false;
    }
}

int LightningRwkvMimiTalker::talker_d_model() const noexcept {
    return impl_->D_talker;
}

int LightningRwkvMimiTalker::talker_num_layers() const noexcept {
    return impl_->backbone->num_layers();
}

int LightningRwkvMimiTalker::depth_layers() const noexcept {
    return impl_->L_depth;
}

} // namespace duplex
