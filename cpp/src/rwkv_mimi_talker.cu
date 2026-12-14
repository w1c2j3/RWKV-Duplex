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
#include <deque>
#include <map>
#include <random>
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
    DeviceVec<__half> d_text_emb_override; // Optional fine-tuned [V * D_talker] from checkpoint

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
    bool sent_clause_eos = false;
    bool pending_fade_in = false;
    bool pending_barge_in = false;
    bool saw_eos_in_prebuffer = false;
    int in_turn_sil_streak = 0;
    int prebuffer_wait_frames = 0;
    int frames_since_last_enqueued = 0;
    bool enqueued_ext_this_step = false;
    int frames_since_last_pop = 0;
    int next_pop_stride = 3;
    int stride_cycle = 0;
    std::deque<int32_t> incoming_queue;
    std::deque<int32_t> active_clause;
    int acoustic_delay = 0;
    bool continuous_stream = false;
    float text_scale = 1.0f;
    float acoustic_scale = 1.0f;
    bool has_pending_q0 = false;
    int32_t pending_q0 = 0;
    std::array<int32_t, kMimiNumCodebooks> prev_codes{};
    std::mt19937 code_rng{42};
    std::vector<__half> host_code_logits_f16;

    Impl(LightningTalkerOptions o, std::unique_ptr<IMimiAcousticDecoder> dec)
        : opts(std::move(o)), decoder(std::move(dec)), code_rng(opts.sample_seed) {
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
        acoustic_delay = opts.acoustic_delay;
        continuous_stream = opts.continuous_stream;
        text_scale = opts.text_scale;
        acoustic_scale = opts.acoustic_scale;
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
                if (rec.name == "talker.meta" && td.value().values.size() >= 4) {
                    const int meta_d = static_cast<int>(std::lround(td.value().values[0]));
                    const int meta_f = static_cast<int>(std::lround(td.value().values[1]));
                    const int meta_l = static_cast<int>(std::lround(td.value().values[2]));
                    const int meta_delay = static_cast<int>(std::lround(td.value().values[3]));
                    if (meta_d > 0) D_depth = meta_d;
                    if (meta_f > 0) D_ffn = meta_f;
                    if (meta_l > 0) L_depth = meta_l;
                    if (meta_delay >= 0) acoustic_delay = meta_delay;
                    if (acoustic_delay > 0) continuous_stream = true;
                    if (td.value().values.size() >= 6) {
                        if (td.value().values[4] > 0.0f) text_scale = td.value().values[4];
                        if (td.value().values[5] > 0.0f) acoustic_scale = td.value().values[5];
                    }
                    continue;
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
                if (!opts.allow_random_depth_init) {
                    throw std::runtime_error(
                        "Missing required Talker/Depth tensor '" + name +
                        "' (supply --talker-ckpt or pass --allow-synthetic-fallback for demo/test only)"
                    );
                }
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
        if (auto it = loaded_f16.find("talker.text_emb"); it != loaded_f16.end()) {
            const size_t expected = static_cast<size_t>(V) * static_cast<size_t>(D_talker);
            if (it->second.size() != expected) {
                throw std::runtime_error("talker.text_emb shape mismatch");
            }
            d_text_emb_override.upload(it->second, "talker text_emb_override");
        }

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
    impl_->sent_clause_eos = false;
    impl_->pending_fade_in = false;
    impl_->pending_barge_in = false;
    impl_->saw_eos_in_prebuffer = false;
    impl_->in_turn_sil_streak = 0;
    impl_->prebuffer_wait_frames = 0;
    impl_->frames_since_last_enqueued = 0;
    impl_->enqueued_ext_this_step = false;
    impl_->frames_since_last_pop = 0;
    impl_->next_pop_stride = 3;
    impl_->stride_cycle = 0;
    impl_->incoming_queue.clear();
    impl_->active_clause.clear();
    impl_->has_pending_q0 = false;
    impl_->pending_q0 = 0;
}

void LightningRwkvMimiTalker::request_barge_in() noexcept {
    impl_->pending_barge_in = true;
}

void LightningRwkvMimiTalker::enqueue_speech_tokens(const int32_t* ids, size_t count) {
    if (ids == nullptr || count == 0) return;
    for (size_t i = 0; i < count; ++i) {
        if (is_speech_text_token(ids[i])) {
            impl_->incoming_queue.push_back(ids[i]);
            impl_->frames_since_last_enqueued = 0;
            impl_->enqueued_ext_this_step = true;
        }
    }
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

    const __half* thinker_src = (!s.opts.ignore_thinker_hidden && d_thinker_hidden)
        ? d_thinker_hidden
        : s.d_zero_thinker_hidden.ptr;

    auto forward_rvq_step = [&](int32_t tok) -> std::array<int32_t, kMimiNumCodebooks> {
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
                s.d_text_emb_override.ptr ? s.d_text_emb_override.ptr : s.backbone->raw_emb_table_gpu(),
                tok,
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
                stream,
                s.text_scale,
                s.acoustic_scale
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

        // 5. Autoregressive 8-RVQ codebook generation
        // Only sample q=0 (coarse semantic/prosodic) when temperature > 0; fine acoustic residual
        // codebooks q=1..7 always use noise-free GPU argmax to prevent high-frequency RVQ hiss.
        std::array<int32_t, kMimiNumCodebooks> codes{};
        const bool sample_q0 = (s.opts.code_temperature > 1e-5f);
        if (sample_q0 && static_cast<int>(s.host_code_logits_f16.size()) != s.K) {
            s.host_code_logits_f16.resize(static_cast<size_t>(s.K));
        }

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
            if (!sample_q0 || q > 0) {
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
            } else {
                cuda_check(
                    cudaMemcpyAsync(
                        s.host_code_logits_f16.data(),
                        s.d_code_logits.ptr,
                        static_cast<size_t>(s.K) * sizeof(__half),
                        cudaMemcpyDeviceToHost,
                        stream
                    ),
                    "copy code logits D2H"
                );
                cuda_check(cudaStreamSynchronize(stream), "sync code logits");

                const float eff_temp = std::max(0.05f, s.opts.code_temperature);
                const int top_k = std::clamp(s.opts.code_top_k, 1, s.K);
                std::vector<std::pair<float, int32_t>> cand(static_cast<size_t>(s.K));
                for (int k = 0; k < s.K; ++k) {
                    cand[static_cast<size_t>(k)] = {__half2float(s.host_code_logits_f16[static_cast<size_t>(k)]), k};
                }
                if (top_k < s.K) {
                    std::nth_element(
                        cand.begin(), cand.begin() + top_k, cand.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; }
                    );
                    cand.resize(static_cast<size_t>(top_k));
                }
                float max_v = cand[0].first;
                for (const auto& c : cand) max_v = std::max(max_v, c.first);
                const float inv_t = 1.0f / eff_temp;
                double sum_p = 0.0;
                for (auto& c : cand) {
                    c.first = std::exp((c.first - max_v) * inv_t);
                    sum_p += static_cast<double>(c.first);
                }
                std::uniform_real_distribution<double> uni(0.0, sum_p);
                const double r = uni(s.code_rng);
                double acc = 0.0;
                int32_t chosen = cand[0].second;
                for (const auto& c : cand) {
                    acc += static_cast<double>(c.first);
                    if (acc >= r) {
                        chosen = c.second;
                        break;
                    }
                }
                codes[0] = chosen;
                const __half* emb_row =
                    s.d_depth_code_emb.ptr + static_cast<size_t>(chosen) * static_cast<size_t>(s.D_depth);
                cuda_check(
                    cuda::launch_f16_residual_add_f16(s.d_depth_state.ptr, emb_row, s.D_depth, stream),
                    "depth sampled code feedback"
                );
            }
        }

        std::array<int32_t, kMimiNumCodebooks> gpu_codes{};
        cuda_check(
            cudaMemcpyAsync(
                gpu_codes.data(),
                s.d_out_codes.ptr,
                static_cast<size_t>(s.Q) * sizeof(int32_t),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "copy depth codes D2H"
        );
        cuda_check(cudaStreamSynchronize(stream), "sync talker step stream");
        for (int q = (sample_q0 ? 1 : 0); q < s.Q; ++q) {
            codes[static_cast<size_t>(q)] = gpu_codes[static_cast<size_t>(q)];
        }
        return codes;
    };

    if (s.continuous_stream) {
        constexpr int kFadeInSamples = 120; // 5ms smooth cosine onset fade-in
        auto apply_fade_in = [](float* pcm) {
            if (pcm == nullptr) return;
            for (int i = 0; i < kFadeInSamples; ++i) {
                const float g = 0.5f * (1.0f - std::cos(3.14159265358979323846f *
                                static_cast<float>(i) / static_cast<float>(kFadeInSamples)));
                pcm[i] *= g;
            }
        };
        auto decode_with_delay = [&](const std::array<int32_t, kMimiNumCodebooks>& codes) {
            s.prev_codes = codes;
            if (s.acoustic_delay > 0) {
                if (s.has_pending_q0) {
                    std::array<int32_t, kMimiNumCodebooks> aligned = codes;
                    aligned[0] = s.pending_q0;
                    out.mimi_codes = aligned;
                    s.decoder->decode_frame(aligned, host_pcm_1920_out);
                } else {
                    out.mimi_codes.fill(0);
                    if (host_pcm_1920_out != nullptr) {
                        std::fill_n(host_pcm_1920_out, kOutputFrameSamples, 0.0f);
                    }
                }
                s.pending_q0 = codes[0];
                s.has_pending_q0 = true;
            } else {
                out.mimi_codes = codes;
                s.decoder->decode_frame(codes, host_pcm_1920_out);
            }
        };

        // 1. Immediate barge-in interruption
        if (s.pending_barge_in) {
            s.pending_barge_in = false;
            if (s.was_speaking && !s.pending_fade_in) {
                const auto b_codes = forward_rvq_step(to_id(ControlToken::kDuplexSil));
                decode_with_delay(b_codes);
                if (host_pcm_1920_out != nullptr) {
                    apply_cosine_fade_out(host_pcm_1920_out, kFadeOutSamples);
                    std::fill(
                        host_pcm_1920_out + kFadeOutSamples,
                        host_pcm_1920_out + kOutputFrameSamples,
                        0.0f
                    );
                }
                reset_state();
                out.is_silent = false;
                out.trigger_fade_out = true;
                return;
            }
            reset_state();
            out.mimi_codes.fill(0);
            if (host_pcm_1920_out != nullptr) {
                std::fill_n(host_pcm_1920_out, kOutputFrameSamples, 0.0f);
            }
            out.is_silent = true;
            out.trigger_fade_out = false;
            return;
        }

        // 2. Two-Queue Studio Clause Synthesizer:
        // - `incoming_queue` accumulates Thinker tokens until a complete phrase/clause forms
        //   (preventing isolated 1-char blips and mid-sentence <EOS> collisions).
        // - `active_clause` speaks each complete clause cleanly from [kSil, kBos] through
        //   [kAgentEos, kSil*5] at ~2.67 frames/char (213ms/char, matching ground-truth studio speech).
        if (is_speech_text_token(text_token)) {
            s.incoming_queue.push_back(text_token);
            s.frames_since_last_enqueued = 0;
        } else if (s.enqueued_ext_this_step) {
            s.frames_since_last_enqueued = 0;
        } else {
            ++s.frames_since_last_enqueued;
        }
        s.enqueued_ext_this_step = false;
        if (text_token == to_id(ControlToken::kAgentEos)) {
            s.saw_eos_in_prebuffer = true;
        }

        bool just_started = false;
        if (!s.was_speaking) {
            if (s.incoming_queue.empty()) {
                s.prebuffer_wait_frames = 0;
                s.frames_since_last_enqueued = 0;
                s.saw_eos_in_prebuffer = false;
                out.mimi_codes.fill(0);
                if (host_pcm_1920_out != nullptr) {
                    std::fill_n(host_pcm_1920_out, kOutputFrameSamples, 0.0f);
                }
                out.is_silent = true;
                out.trigger_fade_out = false;
                return;
            }
            ++s.prebuffer_wait_frames;
            const size_t qn = s.incoming_queue.size();
            const bool eos_ready = s.saw_eos_in_prebuffer &&
                                   (qn >= 3 || s.frames_since_last_enqueued >= 8);
            const bool comma_ready = (qn >= 4 && s.frames_since_last_enqueued >= 7) ||
                                     (qn >= 2 && s.frames_since_last_enqueued >= 12);
            const bool full_clause_ready = (qn >= 12);
            if (!eos_ready && !comma_ready && !full_clause_ready) {
                out.mimi_codes.fill(0);
                if (host_pcm_1920_out != nullptr) {
                    std::fill_n(host_pcm_1920_out, kOutputFrameSamples, 0.0f);
                }
                out.is_silent = true;
                out.trigger_fade_out = false;
                return;
            }

            auto next_clause = std::move(s.incoming_queue);
            s.incoming_queue.clear();
            reset_state();
            s.active_clause = std::move(next_clause);

            const auto warm0 = forward_rvq_step(to_id(ControlToken::kDuplexSil));
            s.prev_codes = warm0;
            if (s.acoustic_delay > 0) {
                s.pending_q0 = warm0[0];
                s.has_pending_q0 = true;
            }
            const auto warm1 = forward_rvq_step(to_id(ControlToken::kAgentBos));
            if (s.acoustic_delay > 0) {
                std::array<int32_t, kMimiNumCodebooks> warm_aligned = warm1;
                warm_aligned[0] = s.pending_q0;
                float dummy_pcm[kOutputFrameSamples];
                s.decoder->decode_frame(warm_aligned, dummy_pcm);
                s.pending_q0 = warm1[0];
                s.has_pending_q0 = true;
            }
            s.prev_codes = warm1;
            s.was_speaking = true;
            s.sent_clause_eos = false;
            s.frames_since_last_pop = 999;
            s.next_pop_stride = 3;
            s.stride_cycle = 0;
            just_started = true;
        } else if (!s.sent_clause_eos && s.active_clause.size() <= 2 && s.incoming_queue.size() >= 2) {
            // Seamlessly extend active_clause when Thinker continues the same sentence without pause
            while (!s.incoming_queue.empty()) {
                s.active_clause.push_back(s.incoming_queue.front());
                s.incoming_queue.pop_front();
            }
            s.saw_eos_in_prebuffer = false;
        }

        // 3. Crisp studio articulation at ~2.67 frames/char (stride pattern 3, 3, 2 = 213ms/char)
        ++s.frames_since_last_pop;
        int32_t step_tok = to_id(ControlToken::kDuplexSil);
        if (!s.active_clause.empty() && s.frames_since_last_pop >= s.next_pop_stride) {
            step_tok = s.active_clause.front();
            s.active_clause.pop_front();
            s.next_pop_stride = ((++s.stride_cycle % 3) == 0) ? 2 : 3;
            s.frames_since_last_pop = 0;
            s.in_turn_sil_streak = 0;
        } else if (s.active_clause.empty() && s.frames_since_last_pop >= s.next_pop_stride) {
            if (!s.sent_clause_eos) {
                step_tok = to_id(ControlToken::kAgentEos);
                s.sent_clause_eos = true;
                s.in_turn_sil_streak = 0;
            } else {
                ++s.in_turn_sil_streak;
            }
        }

        const auto raw_codes = forward_rvq_step(step_tok);
        decode_with_delay(raw_codes);

        if (just_started) {
            if (s.acoustic_delay > 0) {
                if (host_pcm_1920_out != nullptr) {
                    std::fill_n(host_pcm_1920_out, kOutputFrameSamples, 0.0f);
                }
                s.pending_fade_in = true;
                out.is_silent = true;
                out.trigger_fade_out = false;
                return;
            }
            apply_fade_in(host_pcm_1920_out);
            out.is_silent = false;
            out.trigger_fade_out = false;
            return;
        }

        if (s.pending_fade_in) {
            s.pending_fade_in = false;
            apply_fade_in(host_pcm_1920_out);
        }

        if (s.active_clause.empty() && s.sent_clause_eos && s.in_turn_sil_streak >= 5) {
            if (host_pcm_1920_out != nullptr) {
                apply_cosine_fade_out(host_pcm_1920_out, kFadeOutSamples);
                std::fill(
                    host_pcm_1920_out + kFadeOutSamples,
                    host_pcm_1920_out + kOutputFrameSamples,
                    0.0f
                );
            }
            auto pending_next = std::move(s.incoming_queue);
            const bool pending_eos = s.saw_eos_in_prebuffer;
            const int pending_gap = s.frames_since_last_enqueued;
            reset_state();
            s.incoming_queue = std::move(pending_next);
            s.saw_eos_in_prebuffer = pending_eos;
            s.frames_since_last_enqueued = pending_gap;
            out.is_silent = false;
            out.trigger_fade_out = true;
            return;
        }

        out.is_silent = false;
        out.trigger_fade_out = false;
        return;
    }

    const std::array<int32_t, kMimiNumCodebooks> raw_codes = forward_rvq_step(text_token);

    const bool explicit_speech = (text_token == to_id(ControlToken::kAgentBos)) ||
                                 is_speech_text_token(text_token);
    const bool explicit_eos = (text_token == to_id(ControlToken::kAgentEos));
    const bool stay_speaking_on_sil =
        s.was_speaking &&
        (text_token == to_id(ControlToken::kDuplexSil)) &&
        (s.opts.max_in_turn_sil_frames > 0) &&
        (s.in_turn_sil_streak < s.opts.max_in_turn_sil_frames);

    if (explicit_speech || stay_speaking_on_sil) {
        if (explicit_speech) {
            s.in_turn_sil_streak = 0;
        } else {
            ++s.in_turn_sil_streak;
        }
        out.mimi_codes = raw_codes;
        s.prev_codes = raw_codes;
        s.decoder->decode_frame(out.mimi_codes, host_pcm_1920_out);
        out.is_silent = false;
        out.trigger_fade_out = false;
        s.was_speaking = true;
    } else if (s.was_speaking && (explicit_eos || !stay_speaking_on_sil)) {
        // Barge-in, <|agent_eos|>, or prolonged silence timeout:
        // emit 20ms cosine fade-out + hard-reset Talker/Mimi state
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
        s.in_turn_sil_streak = 0;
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

bool LightningRwkvMimiTalker::uses_continuous_queue() const noexcept {
    return impl_->continuous_stream;
}

bool LightningRwkvMimiTalker::has_pending_audio() const noexcept {
    return impl_->was_speaking || !impl_->incoming_queue.empty() || !impl_->active_clause.empty();
}

} // namespace duplex
