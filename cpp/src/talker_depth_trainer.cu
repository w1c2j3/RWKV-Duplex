#include "duplex/talker_depth_trainer.hpp"

#include "duplex_train_ops.cuh"
#include "talker_depth_train_ops.cuh"

#include "rwkv/bf16_training/miss.hpp"
#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/training.hpp"
#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/io/pth_writer.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace duplex {
namespace {

using bf16 = __nv_bfloat16;

constexpr std::array<const char*, 6> kMissTargetNames = {
    "att.receptance.weight",
    "att.key.weight",
    "att.value.weight",
    "att.output.weight",
    "ffn.key.weight",
    "ffn.value.weight"
};

void gpu_check(cudaError_t err, const char* what) {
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
struct DeviceBuffer {
    T* p = nullptr;
    size_t n = 0;

    DeviceBuffer() = default;
    ~DeviceBuffer() {
        if (p) cudaFree(p);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept
        : p(std::exchange(o.p, nullptr)), n(std::exchange(o.n, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            if (p) cudaFree(p);
            p = std::exchange(o.p, nullptr);
            n = std::exchange(o.n, 0);
        }
        return *this;
    }

    void resize(size_t count, const char* label) {
        if (count == n) return;
        if (p) {
            gpu_check(cudaFree(p), label);
            p = nullptr;
            n = 0;
        }
        if (count > 0) {
            gpu_check(cudaMalloc(&p, count * sizeof(T)), label);
            n = count;
        }
    }

    void zero(const char* label) {
        if (p && n > 0) {
            gpu_check(cudaMemset(p, 0, n * sizeof(T)), label);
        }
    }

    void zero_async(cudaStream_t stream, const char* label) {
        if (p && n > 0) {
            gpu_check(cudaMemsetAsync(p, 0, n * sizeof(T), stream), label);
        }
    }
};

struct TrainParam {
    DeviceBuffer<float> val;
    DeviceBuffer<float> grad;
    DeviceBuffer<float> m;
    DeviceBuffer<float> v;
    size_t n = 0;
    float weight_decay = 0.0f;

    void init(const std::vector<float>& host_init, float wd, const char* label) {
        n = host_init.size();
        weight_decay = wd;
        val.resize(n, label);
        grad.resize(n, label);
        m.resize(n, label);
        v.resize(n, label);
        if (n > 0) {
            gpu_check(
                cudaMemcpy(val.p, host_init.data(), n * sizeof(float), cudaMemcpyHostToDevice),
                label
            );
            grad.zero(label);
            m.zero(label);
            v.zero(label);
        }
    }

    void zero_grad(cudaStream_t stream) {
        if (n > 0) {
            grad.zero_async(stream, "zero param grad");
        }
    }

    void step(float lr, float b1, float b2, float eps, int32_t step_idx, cudaStream_t stream) {
        if (n == 0) return;
        gpu_check(
            cuda::launch_adamw_step_f32(
                val.p, grad.p, m.p, v.p, n, lr, b1, b2, eps, weight_decay, step_idx, stream
            ),
            "talker param AdamW step"
        );
    }
};

struct DepthLayerParam {
    TrainParam ln_w;
    TrainParam ln_b;
    TrainParam w_gate;
    TrainParam w_up;
    TrainParam w_down;
};

struct BlockTape {
    DeviceBuffer<bf16> x, ln1, r, raw_w, k, v_base, v, alpha, neg_kk, wkv_k, kka;
    DeviceBuffer<bf16> w1_tanh, g1_sigmoid, v_gate, wkv_y, att_group_norm, att_gate;
    DeviceBuffer<bf16> x_after_att, ln2, ffn_hid;
    DeviceBuffer<float> wkv_replay_initial;
    DeviceBuffer<float> miss_reduced[rwkv_bf16_miss::TargetCount];
    rwkv_bf16_training::BlockTapeView view{};

    void allocate(
        int T,
        const rwkv_bf16_training::FrozenBlockWeights& w,
        bool layer_zero,
        bf16* shared_v_first,
        float* shared_wkv_tape,
        size_t shared_wkv_elems,
        float* shared_wkv_final,
        int miss_rank
    ) {
        const size_t row = static_cast<size_t>(T) * w.channels;
        x.resize(row, "talker tape x");
        ln1.resize(row, "talker tape ln1");
        r.resize(row, "talker tape r");
        raw_w.resize(row, "talker tape raw_w");
        k.resize(row, "talker tape k");
        v_base.resize(row, "talker tape v_base");
        v.resize(row, "talker tape v");
        alpha.resize(row, "talker tape alpha");
        neg_kk.resize(row, "talker tape neg_kk");
        wkv_k.resize(row, "talker tape wkv_k");
        kka.resize(row, "talker tape kka");
        w1_tanh.resize(static_cast<size_t>(T) * w.rank_w, "talker tape w1_tanh");
        g1_sigmoid.resize(static_cast<size_t>(T) * w.rank_g, "talker tape g1_sigmoid");
        if (!layer_zero) {
            v_gate.resize(row, "talker tape v_gate");
        }
        wkv_y.resize(row, "talker tape wkv_y");
        att_group_norm.resize(row, "talker tape att_group_norm");
        att_gate.resize(row, "talker tape att_gate");
        x_after_att.resize(row, "talker tape x_after_att");
        ln2.resize(row, "talker tape ln2");
        ffn_hid.resize(static_cast<size_t>(T) * w.ffn, "talker tape ffn_hid");
        wkv_replay_initial.resize(static_cast<size_t>(w.heads) * 64 * 64, "talker wkv replay init");

        view = rwkv_bf16_training::BlockTapeView{};
        view.batch = 1;
        view.time = T;
        view.x = x.p;
        view.ln1 = ln1.p;
        view.r = r.p;
        view.raw_w = raw_w.p;
        view.k = k.p;
        view.v_base = v_base.p;
        view.v_first = shared_v_first;
        view.v = v.p;
        view.alpha = alpha.p;
        view.neg_kk = neg_kk.p;
        view.wkv_k = wkv_k.p;
        view.kka = kka.p;
        view.w1_tanh = w1_tanh.p;
        view.g1_sigmoid = g1_sigmoid.p;
        view.v_gate = v_gate.p;
        view.wkv_y = wkv_y.p;
        view.att_group_norm = att_group_norm.p;
        view.att_gate = att_gate.p;
        view.x_after_att = x_after_att.p;
        view.ln2 = ln2.p;
        view.ffn_hid = ffn_hid.p;
        view.wkv = {shared_wkv_tape, shared_wkv_elems};
        view.wkv_replay_initial = wkv_replay_initial.p;
        view.wkv_replay_final = shared_wkv_final;

        if (miss_rank > 0) {
            for (int t = 0; t < rwkv_bf16_miss::TargetCount; ++t) {
                miss_reduced[t].resize(static_cast<size_t>(T) * miss_rank, "talker miss reduced");
                view.miss_reduced[t] = miss_reduced[t].p;
            }
        }
    }
};

struct MissSlot {
    int layer = 0;
    int target = 0;
    int in = 0;
    int out = 0;
    int rank = 0;
    size_t offset = 0;
};

std::vector<float> make_det_f32(size_t n, float scale, float bias, int seed) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = bias + scale * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 37) * 0.043f);
    }
    return out;
}

std::vector<uint8_t> floats_to_f32_bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * sizeof(float));
    if (!vals.empty()) {
        std::memcpy(out.data(), vals.data(), out.size());
    }
    return out;
}

// Row-major GEMM helpers:
// Y[T, M] = X[T, K] @ W[M, K]^T + beta * Y
void gemm_fwd(
    cublasHandle_t h,
    int T,
    int M,
    int K,
    const float* W_MxK,
    const float* X_TxK,
    float* Y_TxM,
    float beta,
    const char* lbl
) {
    const float one = 1.0f;
    cublas_check(
        cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &one, W_MxK, K, X_TxK, K, &beta, Y_TxM, M),
        lbl
    );
}

// dX[T, K] = dY[T, M] @ W[M, K] + beta * dX
void gemm_bwd_x(
    cublasHandle_t h,
    int T,
    int M,
    int K,
    const float* W_MxK,
    const float* dY_TxM,
    float* dX_TxK,
    float beta,
    const char* lbl
) {
    const float one = 1.0f;
    cublas_check(
        cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, K, T, M, &one, W_MxK, K, dY_TxM, M, &beta, dX_TxK, K),
        lbl
    );
}

// dW[M, K] = dY[T, M]^T @ X[T, K] + beta * dW
void gemm_bwd_w(
    cublasHandle_t h,
    int T,
    int M,
    int K,
    const float* X_TxK,
    const float* dY_TxM,
    float* dW_MxK,
    float beta,
    const char* lbl
) {
    const float one = 1.0f;
    cublas_check(
        cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, K, M, T, &one, X_TxK, K, dY_TxM, M, &beta, dW_MxK, K),
        lbl
    );
}

} // namespace

struct TalkerDepthTrainer::Impl {
    TalkerDepthTrainConfig cfg;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;

    std::unique_ptr<rwkv_bf16_training::Model> model;
    rwkv_bf16_training::FrozenModelView view{};
    int L = 0;
    int C = 0; // talker_d_model
    int H = 0;
    int V = 0;
    int D_thinker = 0;
    int D_depth = 0;
    int D_ffn = 0;
    int L_depth = 0;
    int Q = 0;
    int K = 0;
    int32_t step_idx = 0;

    // Raw BF16 Talker base emb + ln0
    DeviceBuffer<uint16_t> d_emb_base_bf16;
    std::vector<float> host_emb_control; // [6 * C] distinct non-zero embeddings for 65530..65535
    DeviceBuffer<float> d_ln0_w;
    DeviceBuffer<float> d_ln0_b;

    // Trainable Talker + 4L Depth Head parameters
    TrainParam w_proj;
    TrainParam b_proj;
    TrainParam acoustic_emb; // [Q * K * C]
    TrainParam text_emb;     // Optional trainable [V * C] when cfg.train_text_emb == true
    TrainParam w_in;         // [D_depth * C]
    TrainParam b_in;         // [D_depth]
    std::vector<DepthLayerParam> depth_layers;
    std::vector<TrainParam> code_heads; // [Q] of [K * D_depth]
    TrainParam depth_code_emb;          // [Q * K * D_depth]

    // Trainable Talker backbone MiSS adapters
    std::vector<MissSlot> miss_slots;
    size_t miss_total_elems = 0;
    DeviceBuffer<float> miss_master;
    DeviceBuffer<float> miss_grad;
    DeviceBuffer<float> miss_m;
    DeviceBuffer<float> miss_v;
    DeviceBuffer<bf16> miss_fwd;

    // Fixed-size backbone buffers
    DeviceBuffer<float> time_state;
    DeviceBuffer<float> state_batch;
    DeviceBuffer<float> state_final;
    DeviceBuffer<float> shared_wkv_final;
    DeviceBuffer<float> d_init_state_grad;
    DeviceBuffer<bf16> shifts;

    // Dynamic sequence buffers
    int sample_cap = 0;
    int tape_cap = 0;
    DeviceBuffer<__half> d_thinker_h_fp16;
    DeviceBuffer<float> d_thinker_h_f32;
    DeviceBuffer<float> d_proj_nobias;
    DeviceBuffer<float> d_proj_hidden;
    DeviceBuffer<float> d_pre_ln_u;
    DeviceBuffer<float> d_save_mean;
    DeviceBuffer<float> d_save_inv_std;
    DeviceBuffer<float> d_talker_in_f32;
    DeviceBuffer<bf16> d_talker_in_bf16;
    DeviceBuffer<float> d_grad_talker_in_f32;
    DeviceBuffer<float> d_grad_proj_hidden;
    DeviceBuffer<int32_t> d_text_tokens;
    DeviceBuffer<int32_t> d_prev_codes;
    std::vector<DeviceBuffer<int32_t>> d_target_codes_q; // [Q] of [T]

    // Backbone ping/pong + tapes
    DeviceBuffer<bf16> ping;
    DeviceBuffer<bf16> pong;
    DeviceBuffer<bf16> grad_ping;
    DeviceBuffer<bf16> grad_pong;
    DeviceBuffer<bf16> final_norm;
    DeviceBuffer<bf16> dummy_logits; // unused by Talker, required non-null by model_forward
    DeviceBuffer<bf16> d_v_first;
    DeviceBuffer<bf16> d_v_first_grad;
    DeviceBuffer<float> shared_wkv_tape;
    std::vector<BlockTape> owned_tapes;
    std::vector<rwkv_bf16_training::BlockTapeView> tape_views;
    std::vector<rwkv_bf16_training::BlockBackwardState> state_grads;
    DeviceBuffer<bf16> block_workspace;
    size_t block_workspace_elems = 0;

    // Depth Head activations & tapes: [Q * L_depth] slots
    DeviceBuffer<float> d_talker_hidden_f32;
    DeviceBuffer<float> d_grad_talker_hidden_f32;
    DeviceBuffer<bf16> d_grad_talker_hidden_bf16;
    DeviceBuffer<float> d_depth_in_nobias;

    // For each q in [0..Q-1] and l in [0..L_depth]:
    //   depth_states[q * (L_depth + 1) + l] holds state entering layer l (and l == L_depth is post-all-layers)
    std::vector<DeviceBuffer<float>> depth_states;
    std::vector<DeviceBuffer<float>> depth_norm;
    std::vector<DeviceBuffer<float>> depth_mean;
    std::vector<DeviceBuffer<float>> depth_inv_std;
    std::vector<DeviceBuffer<float>> depth_gate;
    std::vector<DeviceBuffer<float>> depth_up;
    std::vector<DeviceBuffer<float>> depth_act;
    std::vector<DeviceBuffer<float>> depth_logits_q;      // [Q] of [T, K]
    std::vector<DeviceBuffer<float>> depth_grad_logits_q; // [Q] of [T, K]

    // Depth Head backward scratch
    DeviceBuffer<float> d_ffn_out_tmp;
    DeviceBuffer<float> d_grad_state;
    DeviceBuffer<float> d_grad_state_ln;
    DeviceBuffer<float> d_grad_norm;
    DeviceBuffer<float> d_grad_act;
    DeviceBuffer<float> d_grad_gate;
    DeviceBuffer<float> d_grad_up;

    // Diagnostics & loss
    DeviceBuffer<float> d_loss_sum;
    static constexpr int kMaxCheckSlots = 128;
    DeviceBuffer<double> d_norm_sq;
    DeviceBuffer<int32_t> d_bad_flag;

    explicit Impl(TalkerDepthTrainConfig c) : cfg(std::move(c)) {
        if (cfg.talker_base_model_path.empty()) {
            throw std::invalid_argument("TalkerDepthTrainConfig::talker_base_model_path is required");
        }
        if (cfg.thinker_d_model <= 0 || cfg.depth_dim <= 0 ||
            cfg.depth_ffn_dim <= 0 || cfg.depth_layers <= 0 ||
            cfg.mimi_num_codebooks <= 0 || cfg.mimi_codebook_size <= 0) {
            throw std::invalid_argument("TalkerDepthTrainConfig dimensions must be positive");
        }

        gpu_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create talker train stream");
        cublas_check(cublasCreate(&cublas), "create talker train cublas");
        cublas_check(cublasSetStream(cublas, stream), "set talker train cublas stream");

        model = std::make_unique<rwkv_bf16_training::Model>(cfg.talker_base_model_path);
        view = model->state_tuning_model_view();
        L = view.layers;
        C = view.channels;
        H = view.heads;
        V = view.vocab;
        D_thinker = cfg.thinker_d_model;
        D_depth = cfg.depth_dim;
        D_ffn = cfg.depth_ffn_dim;
        L_depth = cfg.depth_layers;
        Q = cfg.mimi_num_codebooks;
        K = cfg.mimi_codebook_size;

        load_raw_emb_and_ln0();

        int seed = 101;
        const float s_proj = std::sqrt(1.0f / static_cast<float>(D_thinker)) * 0.35f;
        w_proj.init(make_det_f32(static_cast<size_t>(C) * D_thinker, s_proj, 0.0f, seed++),
                    cfg.weight_decay, "talker w_proj");
        b_proj.init(make_det_f32(static_cast<size_t>(C), 0.01f, 0.0f, seed++), 0.0f, "talker b_proj");
        acoustic_emb.init(make_det_f32(static_cast<size_t>(Q) * K * C, 0.04f, 0.0f, seed++),
                          0.0f, "talker acoustic_emb");

        const float s_in = std::sqrt(1.0f / static_cast<float>(C)) * 0.35f;
        w_in.init(make_det_f32(static_cast<size_t>(D_depth) * C, s_in, 0.0f, seed++),
                  cfg.weight_decay, "depth w_in");
        b_in.init(make_det_f32(static_cast<size_t>(D_depth), 0.01f, 0.0f, seed++), 0.0f, "depth b_in");

        const float s_up = std::sqrt(2.0f / static_cast<float>(D_depth)) * 0.25f;
        const float s_down = std::sqrt(1.0f / static_cast<float>(D_ffn)) * 0.25f;
        depth_layers.resize(static_cast<size_t>(L_depth));
        for (int l = 0; l < L_depth; ++l) {
            auto& dl = depth_layers[static_cast<size_t>(l)];
            dl.ln_w.init(make_det_f32(static_cast<size_t>(D_depth), 0.05f, 1.0f, seed++), 0.0f, "depth ln_w");
            dl.ln_b.init(make_det_f32(static_cast<size_t>(D_depth), 0.01f, 0.0f, seed++), 0.0f, "depth ln_b");
            dl.w_gate.init(make_det_f32(static_cast<size_t>(D_ffn) * D_depth, s_up, 0.0f, seed++),
                           cfg.weight_decay, "depth w_gate");
            dl.w_up.init(make_det_f32(static_cast<size_t>(D_ffn) * D_depth, s_up, 0.0f, seed++),
                         cfg.weight_decay, "depth w_up");
            dl.w_down.init(make_det_f32(static_cast<size_t>(D_depth) * D_ffn, s_down, 0.0f, seed++),
                           cfg.weight_decay, "depth w_down");
        }

        const float s_head = std::sqrt(1.0f / static_cast<float>(D_depth)) * 0.5f;
        code_heads.resize(static_cast<size_t>(Q));
        for (int q = 0; q < Q; ++q) {
            code_heads[static_cast<size_t>(q)].init(
                make_det_f32(static_cast<size_t>(K) * D_depth, s_head, 0.0f, seed++),
                cfg.weight_decay, "depth code_head"
            );
        }
        depth_code_emb.init(make_det_f32(static_cast<size_t>(Q) * K * D_depth, 0.05f, 0.0f, seed++),
                            0.0f, "depth code_emb");

        // Allocate Talker backbone MiSS adapters
        if (cfg.miss_rank > 0) {
            const float scale = cfg.miss_alpha / static_cast<float>(cfg.miss_rank);
            size_t off = 0;
            for (int l = 0; l < L; ++l) {
                const auto& w = view.blocks[l];
                for (int t = 0; t < rwkv_bf16_miss::TargetCount; ++t) {
                    MissSlot slot;
                    slot.layer = l;
                    slot.target = t;
                    slot.in = (t == rwkv_bf16_miss::FfnValue) ? w.ffn : C;
                    slot.out = (t == rwkv_bf16_miss::FfnKey) ? w.ffn : C;
                    slot.rank = cfg.miss_rank;
                    slot.offset = off;
                    off += static_cast<size_t>(slot.out) * static_cast<size_t>(slot.rank);
                    miss_slots.push_back(slot);
                }
            }
            miss_total_elems = off;
            miss_master.resize(miss_total_elems, "talker miss_master");
            miss_grad.resize(miss_total_elems, "talker miss_grad");
            miss_m.resize(miss_total_elems, "talker miss_m");
            miss_v.resize(miss_total_elems, "talker miss_v");
            miss_fwd.resize(miss_total_elems, "talker miss_fwd");
            miss_master.zero("talker miss_master zero");
            miss_grad.zero("talker miss_grad zero");
            miss_m.zero("talker miss_m zero");
            miss_v.zero("talker miss_v zero");
            miss_fwd.zero("talker miss_fwd zero");

            for (const auto& s : miss_slots) {
                view.blocks[s.layer].miss[s.target] = {
                    s.in, s.out, s.rank, scale,
                    miss_fwd.p + s.offset, miss_grad.p + s.offset,
                    nullptr, nullptr, nullptr, nullptr
                };
            }
        }

        const size_t state_lane = static_cast<size_t>(H) * 64 * 64;
        time_state.resize(static_cast<size_t>(L) * state_lane, "talker time_state");
        time_state.zero("talker time_state zero");
        state_batch.resize(state_lane, "talker state_batch");
        state_final.resize(state_lane, "talker state_final");
        shared_wkv_final.resize(state_lane, "talker wkv_final");
        d_init_state_grad.resize(static_cast<size_t>(L) * state_lane, "talker init_state_grad");
        shifts.resize(static_cast<size_t>(L) * 2 * C, "talker shifts");
        dummy_logits.resize(1, "talker dummy_logits");

        d_loss_sum.resize(1, "talker loss_sum");
        d_norm_sq.resize(kMaxCheckSlots, "talker norm_sq");
        d_bad_flag.resize(kMaxCheckSlots, "talker bad_flag");

        d_target_codes_q.resize(static_cast<size_t>(Q));
        depth_states.resize(static_cast<size_t>(Q) * static_cast<size_t>(L_depth + 1));
        depth_norm.resize(static_cast<size_t>(Q) * static_cast<size_t>(L_depth));
        depth_mean.resize(static_cast<size_t>(Q) * static_cast<size_t>(L_depth));
        depth_inv_std.resize(static_cast<size_t>(Q) * static_cast<size_t>(L_depth));
        depth_gate.resize(static_cast<size_t>(Q) * static_cast<size_t>(L_depth));
        depth_up.resize(static_cast<size_t>(Q) * static_cast<size_t>(L_depth));
        depth_act.resize(static_cast<size_t>(Q) * static_cast<size_t>(L_depth));
        depth_logits_q.resize(static_cast<size_t>(Q));
        depth_grad_logits_q.resize(static_cast<size_t>(Q));
    }

    ~Impl() {
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }

    void load_raw_emb_and_ln0() {
        auto opened = llm_infer::PthArchive::open(cfg.talker_base_model_path, true);
        if (!opened.ok()) {
            throw std::runtime_error("open talker_base_model_path failed: " + opened.status().message());
        }
        auto parsed = llm_infer::parse_pth_tensor_records(opened.value());
        if (!parsed.ok()) {
            throw std::runtime_error("parse talker_base_model_path failed: " + parsed.status().message());
        }
        std::map<std::string, llm_infer::TensorRecord> recs;
        for (const auto& r : parsed.value()) recs.emplace(r.name, r);

        auto emb_it = recs.find("emb.weight");
        if (emb_it == recs.end() || emb_it->second.shape != std::vector<int64_t>{V, C}) {
            throw std::runtime_error("talker base model missing or mismatched emb.weight");
        }
        std::vector<uint16_t> emb_bf16;
        if (emb_it->second.dtype == llm_infer::TensorDType::kBFloat16) {
            auto td = llm_infer::load_tensor_select(opened.value(), emb_it->second, true, false, false);
            if (!td.ok()) throw std::runtime_error("load talker emb.weight: " + td.status().message());
            emb_bf16 = std::move(td.value().values_bf16);
        } else {
            auto td = llm_infer::load_tensor_as_float(opened.value(), emb_it->second);
            if (!td.ok()) throw std::runtime_error("load talker emb.weight f32: " + td.status().message());
            emb_bf16.resize(td.value().values.size());
            for (size_t i = 0; i < td.value().values.size(); ++i) {
                emb_bf16[i] = llm_infer::float_to_bf16_bits(td.value().values[i]);
            }
        }
        // Patch unused RWKV padding slots 65530..65535 (<|duplex_sil|>, <|agent_bos|>, <|agent_eos|>, ...)
        // with distinct deterministic embeddings matching RWKV emb.weight RMS (~0.011), since base RWKV7
        // leaves those slots as exact zeros. Exported as "duplex.emb_control" so inference matches bit-exact.
        const int ctrl_base = to_id(ControlToken::kDuplexSil);
        const int num_ctrl = 6;
        if (ctrl_base + num_ctrl <= V) {
            host_emb_control = make_det_f32(static_cast<size_t>(num_ctrl) * C, 0.011f, 0.0f, 777);
            for (int r = 0; r < num_ctrl; ++r) {
                const size_t dst_off = static_cast<size_t>(ctrl_base + r) * static_cast<size_t>(C);
                const size_t src_off = static_cast<size_t>(r) * static_cast<size_t>(C);
                for (int i = 0; i < C; ++i) {
                    emb_bf16[dst_off + static_cast<size_t>(i)] =
                        llm_infer::float_to_bf16_bits(host_emb_control[src_off + static_cast<size_t>(i)]);
                }
            }
        }
        d_emb_base_bf16.resize(emb_bf16.size(), "talker emb_base_bf16");
        gpu_check(
            cudaMemcpy(d_emb_base_bf16.p, emb_bf16.data(), emb_bf16.size() * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            "upload talker emb_base_bf16"
        );
        if (cfg.train_text_emb) {
            std::vector<float> emb_f32(emb_bf16.size());
            for (size_t i = 0; i < emb_bf16.size(); ++i) {
                uint32_t u = static_cast<uint32_t>(emb_bf16[i]) << 16;
                float fv = 0.0f;
                std::memcpy(&fv, &u, sizeof(float));
                emb_f32[i] = fv;
            }
            text_emb.init(emb_f32, 0.0f, "talker text_emb");
        }

        auto load_vec = [&](const std::string& name, float fallback) -> std::vector<float> {
            auto it = recs.find(name);
            if (it == recs.end()) return std::vector<float>(static_cast<size_t>(C), fallback);
            auto td = llm_infer::load_tensor_as_float(opened.value(), it->second);
            if (!td.ok() || static_cast<int>(td.value().values.size()) != C) {
                throw std::runtime_error("load talker vec failed: " + name);
            }
            return std::move(td.value().values);
        };
        const auto ln0_w = load_vec("blocks.0.ln0.weight", 1.0f);
        const auto ln0_b = load_vec("blocks.0.ln0.bias", 0.0f);
        d_ln0_w.resize(static_cast<size_t>(C), "talker ln0_w");
        d_ln0_b.resize(static_cast<size_t>(C), "talker ln0_b");
        gpu_check(cudaMemcpy(d_ln0_w.p, ln0_w.data(), static_cast<size_t>(C) * sizeof(float), cudaMemcpyHostToDevice),
                  "upload talker ln0_w");
        gpu_check(cudaMemcpy(d_ln0_b.p, ln0_b.data(), static_cast<size_t>(C) * sizeof(float), cudaMemcpyHostToDevice),
                  "upload talker ln0_b");
    }

    void ensure_sequence_buffers(int T) {
        if (T > sample_cap) {
            const size_t nt = static_cast<size_t>(T);
            const size_t n_th = nt * D_thinker;
            const size_t n_c = nt * C;
            const size_t n_d = nt * D_depth;
            const size_t n_f = nt * D_ffn;
            const size_t n_k = nt * K;

            d_thinker_h_fp16.resize(n_th, "talker thinker_h_fp16");
            d_thinker_h_f32.resize(n_th, "talker thinker_h_f32");
            d_proj_nobias.resize(n_c, "talker proj_nobias");
            d_proj_hidden.resize(n_c, "talker proj_hidden");
            d_pre_ln_u.resize(n_c, "talker pre_ln_u");
            d_save_mean.resize(nt, "talker save_mean");
            d_save_inv_std.resize(nt, "talker save_inv_std");
            d_talker_in_f32.resize(n_c, "talker in_f32");
            d_talker_in_bf16.resize(n_c, "talker in_bf16");
            d_grad_talker_in_f32.resize(n_c, "talker grad_in_f32");
            d_grad_proj_hidden.resize(n_c, "talker grad_proj_hidden");
            d_text_tokens.resize(nt, "talker text_tokens");
            d_prev_codes.resize(nt * Q, "talker prev_codes");

            ping.resize(n_c, "talker ping");
            pong.resize(n_c, "talker pong");
            grad_ping.resize(n_c, "talker grad_ping");
            grad_pong.resize(n_c, "talker grad_pong");
            final_norm.resize(n_c, "talker final_norm");
            d_v_first.resize(n_c, "talker v_first");
            d_v_first_grad.resize(n_c, "talker v_first_grad");

            d_talker_hidden_f32.resize(n_c, "talker hidden_f32");
            d_grad_talker_hidden_f32.resize(n_c, "talker grad_hidden_f32");
            d_grad_talker_hidden_bf16.resize(n_c, "talker grad_hidden_bf16");
            d_depth_in_nobias.resize(n_d, "depth in_nobias");

            for (int q = 0; q < Q; ++q) {
                d_target_codes_q[static_cast<size_t>(q)].resize(nt, "depth target_codes_q");
                depth_logits_q[static_cast<size_t>(q)].resize(n_k, "depth logits_q");
                depth_grad_logits_q[static_cast<size_t>(q)].resize(n_k, "depth grad_logits_q");
                for (int l = 0; l <= L_depth; ++l) {
                    depth_states[static_cast<size_t>(q * (L_depth + 1) + l)].resize(n_d, "depth state");
                }
                for (int l = 0; l < L_depth; ++l) {
                    const size_t idx = static_cast<size_t>(q * L_depth + l);
                    depth_norm[idx].resize(n_d, "depth norm");
                    depth_mean[idx].resize(nt, "depth mean");
                    depth_inv_std[idx].resize(nt, "depth inv_std");
                    depth_gate[idx].resize(n_f, "depth gate");
                    depth_up[idx].resize(n_f, "depth up");
                    depth_act[idx].resize(n_f, "depth act");
                }
            }

            d_ffn_out_tmp.resize(n_d, "depth ffn_out_tmp");
            d_grad_state.resize(n_d, "depth grad_state");
            d_grad_state_ln.resize(n_d, "depth grad_state_ln");
            d_grad_norm.resize(n_d, "depth grad_norm");
            d_grad_act.resize(n_f, "depth grad_act");
            d_grad_gate.resize(n_f, "depth grad_gate");
            d_grad_up.resize(n_f, "depth grad_up");

            sample_cap = T;
        }

        if (T > tape_cap) {
            const size_t wkv_elems = rwkv_bf16_training::wkv_tape_elements({1, T, H, 64});
            shared_wkv_tape.resize(wkv_elems, "talker shared_wkv_tape");
            owned_tapes.resize(static_cast<size_t>(L));
            tape_views.resize(static_cast<size_t>(L));
            state_grads.resize(static_cast<size_t>(L));
            size_t ws_elems = 0;
            const size_t state_lane = static_cast<size_t>(H) * 64 * 64;
            for (int l = 0; l < L; ++l) {
                owned_tapes[static_cast<size_t>(l)].allocate(
                    T, view.blocks[l], l == 0, d_v_first.p,
                    shared_wkv_tape.p, shared_wkv_tape.n, shared_wkv_final.p, cfg.miss_rank
                );
                tape_views[static_cast<size_t>(l)] = owned_tapes[static_cast<size_t>(l)].view;
                state_grads[static_cast<size_t>(l)] = rwkv_bf16_training::BlockBackwardState{};
                state_grads[static_cast<size_t>(l)].initial_state_grad =
                    d_init_state_grad.p + static_cast<size_t>(l) * state_lane;
                state_grads[static_cast<size_t>(l)].v_first_grad = d_v_first_grad.p;
                ws_elems = std::max(ws_elems, rwkv_bf16_training::block_forward_workspace_bf16_elements(1, T, view.blocks[l]));
                ws_elems = std::max(ws_elems, rwkv_bf16_training::block_backward_workspace_bf16_elements(1, T, view.blocks[l]));
            }
            block_workspace.resize(ws_elems, "talker block_workspace");
            block_workspace_elems = ws_elems;
            tape_cap = T;
        }
        for (int l = 0; l < L; ++l) {
            tape_views[static_cast<size_t>(l)].time = T;
            tape_views[static_cast<size_t>(l)].batch = 1;
        }
    }

    void sync_miss_bf16() {
        if (miss_total_elems > 0) {
            rwkv_bf16_miss::cast_master(stream, miss_master.p, miss_fwd.p, miss_total_elems);
        }
    }

    float forward_sample(
        const TalkerTrainSample& sample,
        bool record_tape,
        int32_t& out_T,
        int32_t& out_valid_targets,
        std::array<float, kMimiNumCodebooks>* out_q_loss = nullptr,
        std::array<int32_t, kMimiNumCodebooks>* out_q_count = nullptr
    ) {
        const int32_t T = sample.num_frames;
        if (T <= 0) throw std::invalid_argument("TalkerTrainSample has 0 frames");
        if (static_cast<int>(sample.text_tokens.size()) != T) {
            throw std::invalid_argument("TalkerTrainSample text_tokens size mismatch");
        }
        if (static_cast<int>(sample.target_mimi_codes.size()) != T * Q) {
            throw std::invalid_argument("TalkerTrainSample target_mimi_codes size mismatch");
        }
        const bool has_thinker_h = !sample.thinker_hidden_fp16.empty();
        if (has_thinker_h && static_cast<int>(sample.thinker_hidden_fp16.size()) != T * D_thinker) {
            throw std::invalid_argument("TalkerTrainSample thinker_hidden_fp16 size mismatch");
        }

        ensure_sequence_buffers(T);
        out_T = T;

        // Build per-codebook targets [Q][T] applying optional Moshi acoustic delay:
        // q=0 has delay 0; q>=1 has delay `cfg.acoustic_delay` (e.g. 1 frame -> c_q(t-1) predicted at step t).
        const int delay = std::max(0, cfg.acoustic_delay);
        std::vector<std::vector<int32_t>> host_tgt_q(static_cast<size_t>(Q), std::vector<int32_t>(static_cast<size_t>(T), -1));
        std::array<int32_t, kMimiNumCodebooks> q_counts{};
        int32_t valid_targets = 0;
        for (int t = 0; t < T; ++t) {
            for (int q = 0; q < Q; ++q) {
                const int src_t = (q == 0) ? t : (t - delay);
                if (src_t < 0 || src_t >= T) continue;
                const int32_t c = static_cast<int32_t>(sample.target_mimi_codes[static_cast<size_t>(src_t) * Q + q]);
                if (c >= 0 && c < K) {
                    host_tgt_q[static_cast<size_t>(q)][static_cast<size_t>(t)] = c;
                    ++valid_targets;
                    if (q < kMimiNumCodebooks) ++q_counts[static_cast<size_t>(q)];
                }
            }
        }
        out_valid_targets = valid_targets;
        if (out_q_count != nullptr) *out_q_count = q_counts;

        // Prepare prev_codes [T, Q]:
        // Matches streaming inference exactly: prev_codes[t, q] = delayed_target[t-1, q] (0 if masked).
        std::vector<int32_t> host_prev(static_cast<size_t>(T) * Q, 0);
        if (!sample.prev_mimi_codes.empty()) {
            if (static_cast<int>(sample.prev_mimi_codes.size()) != T * Q) {
                throw std::invalid_argument("TalkerTrainSample prev_mimi_codes size mismatch");
            }
            host_prev = sample.prev_mimi_codes;
        } else {
            std::vector<int32_t> running(static_cast<size_t>(Q), 0);
            for (int t = 0; t < T; ++t) {
                for (int q = 0; q < Q; ++q) {
                    host_prev[static_cast<size_t>(t) * Q + q] = running[static_cast<size_t>(q)];
                }
                bool any_active = false;
                for (int q = 0; q < Q; ++q) {
                    const int32_t c = host_tgt_q[static_cast<size_t>(q)][static_cast<size_t>(t)];
                    if (c >= 0 && c < K) {
                        running[static_cast<size_t>(q)] = c;
                        any_active = true;
                    } else if (delay == 0) {
                        running[static_cast<size_t>(q)] = 0;
                    }
                }
                if (!any_active && delay == 0) {
                    std::fill(running.begin(), running.end(), 0);
                }
            }
        }

        if (has_thinker_h) {
            gpu_check(
                cudaMemcpyAsync(
                    d_thinker_h_fp16.p, sample.thinker_hidden_fp16.data(),
                    sample.thinker_hidden_fp16.size() * sizeof(__half), cudaMemcpyHostToDevice, stream
                ),
                "upload thinker_hidden_fp16"
            );
            gpu_check(
                cuda::launch_fp16_to_f32(
                    d_thinker_h_fp16.p, d_thinker_h_f32.p, static_cast<size_t>(T) * D_thinker, stream
                ),
                "thinker_hidden fp16->f32"
            );
        } else {
            gpu_check(
                cudaMemsetAsync(d_thinker_h_f32.p, 0, static_cast<size_t>(T) * D_thinker * sizeof(float), stream),
                "zero thinker_h_f32"
            );
        }

        gpu_check(
            cudaMemcpyAsync(
                d_text_tokens.p, sample.text_tokens.data(), static_cast<size_t>(T) * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream
            ),
            "upload talker text_tokens"
        );
        gpu_check(
            cudaMemcpyAsync(
                d_prev_codes.p, host_prev.data(), host_prev.size() * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream
            ),
            "upload talker prev_codes"
        );
        for (int q = 0; q < Q; ++q) {
            gpu_check(
                cudaMemcpyAsync(
                    d_target_codes_q[static_cast<size_t>(q)].p,
                    host_tgt_q[static_cast<size_t>(q)].data(),
                    static_cast<size_t>(T) * sizeof(int32_t),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "upload depth target_codes_q"
            );
        }

        // 1. Project Thinker hidden -> D_talker
        gemm_fwd(cublas, T, C, D_thinker, w_proj.val.p, d_thinker_h_f32.p, d_proj_nobias.p, 0.0f, "talker proj fwd");
        gpu_check(
            cuda::launch_add_bias_f32(d_proj_nobias.p, b_proj.val.p, d_proj_hidden.p, T, C, stream),
            "talker proj bias fwd"
        );

        // 2. Talker conditioning fusion + LN0
        gpu_check(
            cuda::launch_talker_cond_fusion_ln0_fwd_f32(
                d_proj_hidden.p, d_emb_base_bf16.p, acoustic_emb.val.p,
                d_text_tokens.p, d_prev_codes.p, V, Q, K,
                d_ln0_w.p, d_ln0_b.p, d_pre_ln_u.p, d_save_mean.p, d_save_inv_std.p,
                d_talker_in_f32.p, T, C, cfg.layer_norm_eps, cfg.apply_ln0, stream,
                cfg.text_scale, cfg.acoustic_scale
            ),
            "talker cond fusion ln0 fwd"
        );
        gpu_check(
            cuda::launch_f32_to_bf16(d_talker_in_f32.p, d_talker_in_bf16.p, static_cast<size_t>(T) * C, stream),
            "talker_in f32->bf16"
        );

        // 3. Multi-layer BF16 RWKV-7 Talker backbone + ln_out
        const bf16* final_block = rwkv_bf16_training::model_forward_state_tuning_bf16(
            stream, L, 1, T,
            view.blocks.data(), tape_views.data(),
            d_talker_in_bf16.p, time_state.p, shifts.p,
            view.ln_out_weight, view.ln_out_bias, view.head_weight_orig, V,
            ping.p, pong.p, state_batch.p, state_final.p,
            block_workspace.p, block_workspace_elems,
            final_norm.p, dummy_logits.p,
            nullptr, /*compute_logits=*/false, nullptr, record_tape
        );
        rwkv_bf16_training::rwkv7_v3a_layer_norm_bf16_launch(
            stream, T, C, final_block, view.ln_out_weight, view.ln_out_bias, final_norm.p, 1.0e-5f
        );
        gpu_check(
            cuda::launch_bf16_to_f32(final_norm.p, d_talker_hidden_f32.p, static_cast<size_t>(T) * C, stream),
            "talker_hidden bf16->f32"
        );

        // 4. Depth Head input projection: depth_states[0] = W_in @ talker_hidden + b_in
        gemm_fwd(cublas, T, D_depth, C, w_in.val.p, d_talker_hidden_f32.p, d_depth_in_nobias.p, 0.0f, "depth in fwd");
        gpu_check(
            cuda::launch_add_bias_f32(d_depth_in_nobias.p, b_in.val.p, depth_states[0].p, T, D_depth, stream),
            "depth in bias fwd"
        );

        // 5. Autoregressive Q-step 4L SwiGLU Depth Head + masked cross-entropy
        static constexpr float kCodebookWeights[kMimiNumCodebooks] = {
            2.50f, 1.50f, 1.17f, 0.92f, 0.67f, 0.50f, 0.42f, 0.33f
        };
        double total_weight = 0.0;
        for (int q = 0; q < Q; ++q) {
            const float wq = (cfg.use_codebook_weights && q < kMimiNumCodebooks) ? kCodebookWeights[q] : 1.0f;
            total_weight += static_cast<double>(q_counts[static_cast<size_t>(q)]) * static_cast<double>(wq);
        }
        const float base_loss_scale = (total_weight > 0.0) ? static_cast<float>(1.0 / total_weight) : 0.0f;
        gpu_check(cudaMemsetAsync(d_loss_sum.p, 0, sizeof(float), stream), "zero talker loss_sum");
        if (out_q_loss != nullptr) out_q_loss->fill(0.0f);

        for (int q = 0; q < Q; ++q) {
            const int q_base = q * (L_depth + 1);
            for (int l = 0; l < L_depth; ++l) {
                const size_t idx = static_cast<size_t>(q * L_depth + l);
                const auto& dl = depth_layers[static_cast<size_t>(l)];
                const float* s_in = depth_states[static_cast<size_t>(q_base + l)].p;
                float* s_out = depth_states[static_cast<size_t>(q_base + l + 1)].p;

                gpu_check(
                    cuda::launch_layernorm_fwd_f32(
                        s_in, dl.ln_w.val.p, dl.ln_b.val.p,
                        depth_norm[idx].p, depth_mean[idx].p, depth_inv_std[idx].p,
                        T, D_depth, cfg.layer_norm_eps, stream
                    ),
                    "depth ln fwd"
                );
                gemm_fwd(cublas, T, D_ffn, D_depth, dl.w_gate.val.p, depth_norm[idx].p, depth_gate[idx].p, 0.0f, "depth gate fwd");
                gemm_fwd(cublas, T, D_ffn, D_depth, dl.w_up.val.p, depth_norm[idx].p, depth_up[idx].p, 0.0f, "depth up fwd");
                gpu_check(
                    cuda::launch_swiglu_fwd_f32(depth_gate[idx].p, depth_up[idx].p, depth_act[idx].p, T, D_ffn, stream),
                    "depth swiglu fwd"
                );
                gemm_fwd(cublas, T, D_depth, D_ffn, dl.w_down.val.p, depth_act[idx].p, d_ffn_out_tmp.p, 0.0f, "depth down fwd");
                gpu_check(
                    cudaMemcpyAsync(s_out, s_in, static_cast<size_t>(T) * D_depth * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream),
                    "depth residual copy"
                );
                gpu_check(
                    cuda::launch_add_f32(s_out, d_ffn_out_tmp.p, static_cast<size_t>(T) * D_depth, stream),
                    "depth residual add"
                );
            }

            const float* s_final = depth_states[static_cast<size_t>(q_base + L_depth)].p;
            gemm_fwd(cublas, T, K, D_depth, code_heads[static_cast<size_t>(q)].val.p, s_final,
                     depth_logits_q[static_cast<size_t>(q)].p, 0.0f, "depth code head fwd");

            const float wq = (cfg.use_codebook_weights && q < kMimiNumCodebooks) ? kCodebookWeights[q] : 1.0f;
            if (out_q_loss != nullptr && !record_tape) {
                // Report unweighted raw CE per codebook during diagnostic eval
                gpu_check(cudaMemsetAsync(d_loss_sum.p, 0, sizeof(float), stream), "zero per-q loss_sum");
                const float q_scale = (q_counts[static_cast<size_t>(q)] > 0)
                    ? (1.0f / static_cast<float>(q_counts[static_cast<size_t>(q)]))
                    : 0.0f;
                gpu_check(
                    cuda::launch_masked_ce_fwd_bwd_f32(
                        depth_logits_q[static_cast<size_t>(q)].p,
                        d_target_codes_q[static_cast<size_t>(q)].p,
                        q_scale,
                        d_loss_sum.p,
                        depth_grad_logits_q[static_cast<size_t>(q)].p,
                        T,
                        K,
                        stream
                    ),
                    "depth masked ce per-q eval"
                );
                float q_val = 0.0f;
                gpu_check(cudaMemcpyAsync(&q_val, d_loss_sum.p, sizeof(float), cudaMemcpyDeviceToHost, stream), "copy q_loss");
                gpu_check(cudaStreamSynchronize(stream), "sync q_loss");
                if (q < kMimiNumCodebooks) (*out_q_loss)[static_cast<size_t>(q)] = q_val;
            } else {
                gpu_check(
                    cuda::launch_masked_ce_fwd_bwd_f32(
                        depth_logits_q[static_cast<size_t>(q)].p,
                        d_target_codes_q[static_cast<size_t>(q)].p,
                        base_loss_scale * wq,
                        d_loss_sum.p,
                        depth_grad_logits_q[static_cast<size_t>(q)].p,
                        T,
                        K,
                        stream
                    ),
                    "depth masked ce fwd+bwd"
                );
            }

            if (q + 1 < Q) {
                float* s_next = depth_states[static_cast<size_t>((q + 1) * (L_depth + 1))].p;
                gpu_check(
                    cuda::launch_add_code_emb_fwd_f32(
                        s_final, depth_code_emb.val.p, d_target_codes_q[static_cast<size_t>(q)].p,
                        q, K, s_next, T, D_depth, stream
                    ),
                    "depth add code_emb fwd"
                );
            }
        }

        if (out_q_loss != nullptr && !record_tape) {
            double weighted_sum = 0.0;
            double w_tot = 0.0;
            for (int q = 0; q < std::min(Q, kMimiNumCodebooks); ++q) {
                const float wq = cfg.use_codebook_weights ? kCodebookWeights[q] : 1.0f;
                weighted_sum += static_cast<double>((*out_q_loss)[static_cast<size_t>(q)]) *
                                static_cast<double>(q_counts[static_cast<size_t>(q)]) * static_cast<double>(wq);
                w_tot += static_cast<double>(q_counts[static_cast<size_t>(q)]) * static_cast<double>(wq);
            }
            return (w_tot > 0.0) ? static_cast<float>(weighted_sum / w_tot) : 0.0f;
        }

        float host_loss = 0.0f;
        gpu_check(cudaMemcpyAsync(&host_loss, d_loss_sum.p, sizeof(float), cudaMemcpyDeviceToHost, stream),
                  "copy talker loss");
        if (!record_tape) {
            gpu_check(cudaStreamSynchronize(stream), "sync talker eval");
        }
        return host_loss;
    }

    TalkerTrainStepMetrics train_step(const TalkerTrainSample& sample) {
        int32_t T = 0;
        int32_t valid_targets = 0;
        forward_sample(sample, /*record_tape=*/true, T, valid_targets);

        // Zero parameter gradients that accumulate across q / T
        w_proj.zero_grad(stream);
        b_proj.zero_grad(stream);
        acoustic_emb.zero_grad(stream);
        if (cfg.train_text_emb && text_emb.n > 0) {
            text_emb.zero_grad(stream);
        }
        w_in.zero_grad(stream);
        b_in.zero_grad(stream);
        for (auto& dl : depth_layers) {
            dl.ln_w.zero_grad(stream);
            dl.ln_b.zero_grad(stream);
            dl.w_gate.zero_grad(stream);
            dl.w_up.zero_grad(stream);
            dl.w_down.zero_grad(stream);
        }
        for (auto& ch : code_heads) ch.zero_grad(stream);
        depth_code_emb.zero_grad(stream);
        if (miss_total_elems > 0) {
            miss_grad.zero_async(stream, "zero talker miss_grad");
        }

        // Backward through Q autoregressive depth steps in reverse
        gpu_check(
            cudaMemsetAsync(d_grad_state.p, 0, static_cast<size_t>(T) * D_depth * sizeof(float), stream),
            "zero d_grad_state"
        );

        for (int q = Q - 1; q >= 0; --q) {
            const int q_base = q * (L_depth + 1);
            if (q + 1 < Q) {
                gpu_check(
                    cuda::launch_add_code_emb_bwd_f32(
                        d_grad_state.p, d_target_codes_q[static_cast<size_t>(q)].p,
                        q, K, depth_code_emb.grad.p, T, D_depth, stream
                    ),
                    "depth add code_emb bwd"
                );
            }

            const float* s_final = depth_states[static_cast<size_t>(q_base + L_depth)].p;
            const float* d_logits = depth_grad_logits_q[static_cast<size_t>(q)].p;
            gemm_bwd_w(cublas, T, K, D_depth, s_final, d_logits,
                       code_heads[static_cast<size_t>(q)].grad.p, 0.0f, "depth head dW");
            gemm_bwd_x(cublas, T, K, D_depth, code_heads[static_cast<size_t>(q)].val.p, d_logits,
                       d_grad_state.p, 1.0f, "depth head dX");

            for (int l = L_depth - 1; l >= 0; --l) {
                const size_t idx = static_cast<size_t>(q * L_depth + l);
                auto& dl = depth_layers[static_cast<size_t>(l)];
                const float* s_in = depth_states[static_cast<size_t>(q_base + l)].p;

                gemm_bwd_x(cublas, T, D_depth, D_ffn, dl.w_down.val.p, d_grad_state.p, d_grad_act.p, 0.0f, "depth down dX");
                gemm_bwd_w(cublas, T, D_depth, D_ffn, depth_act[idx].p, d_grad_state.p, dl.w_down.grad.p, 1.0f, "depth down dW");

                gpu_check(
                    cuda::launch_swiglu_bwd_f32(
                        d_grad_act.p, depth_gate[idx].p, depth_up[idx].p,
                        d_grad_gate.p, d_grad_up.p, T, D_ffn, stream
                    ),
                    "depth swiglu bwd"
                );

                gemm_bwd_x(cublas, T, D_ffn, D_depth, dl.w_gate.val.p, d_grad_gate.p, d_grad_norm.p, 0.0f, "depth gate dX");
                gemm_bwd_x(cublas, T, D_ffn, D_depth, dl.w_up.val.p, d_grad_up.p, d_grad_norm.p, 1.0f, "depth up dX");
                gemm_bwd_w(cublas, T, D_ffn, D_depth, depth_norm[idx].p, d_grad_gate.p, dl.w_gate.grad.p, 1.0f, "depth gate dW");
                gemm_bwd_w(cublas, T, D_ffn, D_depth, depth_norm[idx].p, d_grad_up.p, dl.w_up.grad.p, 1.0f, "depth up dW");

                gpu_check(
                    cuda::launch_layernorm_bwd_f32(
                        d_grad_norm.p, s_in, dl.ln_w.val.p, depth_mean[idx].p, depth_inv_std[idx].p,
                        d_grad_state_ln.p, dl.ln_w.grad.p, dl.ln_b.grad.p, T, D_depth, stream
                    ),
                    "depth ln bwd"
                );
                gpu_check(
                    cuda::launch_add_f32(d_grad_state.p, d_grad_state_ln.p, static_cast<size_t>(T) * D_depth, stream),
                    "depth residual grad add"
                );
            }
        }

        // Depth in projection backward -> d_talker_hidden
        gpu_check(cuda::launch_bias_grad_f32(d_grad_state.p, b_in.grad.p, T, D_depth, stream), "depth b_in grad");
        gemm_bwd_w(cublas, T, D_depth, C, d_talker_hidden_f32.p, d_grad_state.p, w_in.grad.p, 0.0f, "depth w_in grad");
        gemm_bwd_x(cublas, T, D_depth, C, w_in.val.p, d_grad_state.p, d_grad_talker_hidden_f32.p, 0.0f, "depth d_talker_hidden");

        // Backbone ln_out + L-layer backward (accumulating Talker MiSS grads)
        gpu_check(
            cuda::launch_f32_to_bf16(
                d_grad_talker_hidden_f32.p, d_grad_talker_hidden_bf16.p, static_cast<size_t>(T) * C, stream
            ),
            "grad_talker_hidden f32->bf16"
        );
        const bf16* final_block = (L % 2 == 1) ? pong.p : ping.p;
        rwkv_bf16_training::layer_norm_backward_input_bf16(
            stream, T, C, final_block, view.ln_out_weight,
            d_grad_talker_hidden_bf16.p, grad_pong.p, 1.0e-5f
        );
        const bf16* d_talker_in_bf16_grad = rwkv_bf16_training::model_backward_state_only(
            stream, L, view.blocks.data(), tape_views.data(), state_grads.data(),
            grad_pong.p, grad_ping.p, grad_pong.p,
            block_workspace.p, block_workspace_elems,
            /*compute_input_gradient=*/true
        );
        gpu_check(
            cuda::launch_bf16_to_f32(
                d_talker_in_bf16_grad, d_grad_talker_in_f32.p, static_cast<size_t>(T) * C, stream
            ),
            "grad_talker_in bf16->f32"
        );

        // Talker cond fusion + LN0 backward -> d_proj_hidden + acoustic_emb.grad (+ optional text_emb.grad)
        gpu_check(
            cuda::launch_talker_cond_fusion_ln0_bwd_f32(
                d_grad_talker_in_f32.p, d_prev_codes.p, Q, K,
                d_ln0_w.p, d_pre_ln_u.p, d_save_mean.p, d_save_inv_std.p,
                d_grad_proj_hidden.p, acoustic_emb.grad.p, T, C, cfg.apply_ln0, stream,
                cfg.acoustic_scale,
                (cfg.train_text_emb && text_emb.n > 0) ? d_text_tokens.p : nullptr,
                V,
                (cfg.train_text_emb && text_emb.n > 0) ? text_emb.grad.p : nullptr,
                cfg.text_scale
            ),
            "talker cond fusion ln0 bwd"
        );

        // Thinker hidden projection backward
        gpu_check(cuda::launch_bias_grad_f32(d_grad_proj_hidden.p, b_proj.grad.p, T, C, stream), "talker b_proj grad");
        gemm_bwd_w(cublas, T, C, D_thinker, d_thinker_h_f32.p, d_grad_proj_hidden.p, w_proj.grad.p, 0.0f, "talker w_proj grad");

        // Collect per-tensor grad norms and NaN/Inf sentinel flags
        std::vector<TrainParam*> all_params;
        std::vector<int> group_ids; // 0=proj, 1=ac_emb, 2=depth_in, 3=depth_layers, 4=code_heads, 5=depth_code_emb
        auto reg = [&](TrainParam& p, int gid) {
            all_params.push_back(&p);
            group_ids.push_back(gid);
        };
        reg(w_proj, 0);
        reg(b_proj, 0);
        reg(acoustic_emb, 1);
        if (cfg.train_text_emb && text_emb.n > 0) {
            reg(text_emb, 1);
        }
        reg(w_in, 2);
        reg(b_in, 2);
        for (auto& dl : depth_layers) {
            reg(dl.ln_w, 3);
            reg(dl.ln_b, 3);
            reg(dl.w_gate, 3);
            reg(dl.w_up, 3);
            reg(dl.w_down, 3);
        }
        for (auto& ch : code_heads) reg(ch, 4);
        reg(depth_code_emb, 5);

        const int num_param_slots = static_cast<int>(all_params.size());
        const int miss_slot = num_param_slots;
        const int total_slots = num_param_slots + (miss_total_elems > 0 ? 1 : 0);
        if (total_slots > kMaxCheckSlots) {
            throw std::runtime_error("TalkerDepthTrainer exceeded kMaxCheckSlots");
        }

        gpu_check(cudaMemsetAsync(d_norm_sq.p, 0, static_cast<size_t>(total_slots) * sizeof(double), stream),
                  "zero talker norm_sq");
        gpu_check(cudaMemsetAsync(d_bad_flag.p, 0, static_cast<size_t>(total_slots) * sizeof(int32_t), stream),
                  "zero talker bad_flag");

        for (int i = 0; i < num_param_slots; ++i) {
            rwkv_bf16_training::gradient_norm_and_check_f32(
                stream,
                all_params[static_cast<size_t>(i)]->grad.p,
                all_params[static_cast<size_t>(i)]->n,
                d_norm_sq.p + i,
                d_bad_flag.p + i
            );
        }
        if (miss_total_elems > 0) {
            rwkv_bf16_training::gradient_norm_and_check_f32(
                stream, miss_grad.p, miss_total_elems, d_norm_sq.p + miss_slot, d_bad_flag.p + miss_slot
            );
        }

        float host_loss = 0.0f;
        std::vector<double> h_norm_sq(static_cast<size_t>(total_slots), 0.0);
        std::vector<int32_t> h_bad(static_cast<size_t>(total_slots), 0);
        gpu_check(cudaMemcpyAsync(&host_loss, d_loss_sum.p, sizeof(float), cudaMemcpyDeviceToHost, stream),
                  "copy talker step loss");
        gpu_check(cudaMemcpyAsync(h_norm_sq.data(), d_norm_sq.p, static_cast<size_t>(total_slots) * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream),
                  "copy talker norm_sq");
        gpu_check(cudaMemcpyAsync(h_bad.data(), d_bad_flag.p, static_cast<size_t>(total_slots) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream),
                  "copy talker bad_flag");
        gpu_check(cudaStreamSynchronize(stream), "sync talker step check");

        TalkerTrainStepMetrics m;
        m.loss = host_loss;
        m.valid_code_targets = valid_targets;
        bool any_bad = !std::isfinite(host_loss);
        double group_sq[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i < num_param_slots; ++i) {
            if (h_bad[static_cast<size_t>(i)] != 0 || !std::isfinite(h_norm_sq[static_cast<size_t>(i)])) {
                any_bad = true;
            }
            group_sq[group_ids[static_cast<size_t>(i)]] += h_norm_sq[static_cast<size_t>(i)];
        }
        double miss_sq = 0.0;
        if (miss_total_elems > 0) {
            if (h_bad[static_cast<size_t>(miss_slot)] != 0 || !std::isfinite(h_norm_sq[static_cast<size_t>(miss_slot)])) {
                any_bad = true;
            }
            miss_sq = h_norm_sq[static_cast<size_t>(miss_slot)];
        }

        m.proj_grad_norm = std::sqrt(group_sq[0]);
        m.acoustic_emb_grad_norm = std::sqrt(group_sq[1]);
        m.depth_in_grad_norm = std::sqrt(group_sq[2]);
        m.depth_layers_grad_norm = std::sqrt(group_sq[3]);
        m.code_heads_grad_norm = std::sqrt(group_sq[4]);
        m.depth_code_emb_grad_norm = std::sqrt(group_sq[5]);
        m.miss_grad_norm = std::sqrt(miss_sq);
        const double total_sq = group_sq[0] + group_sq[1] + group_sq[2] + group_sq[3] + group_sq[4] + group_sq[5] + miss_sq;
        m.total_grad_norm = std::sqrt(total_sq);
        m.has_nonfinite = any_bad || !std::isfinite(m.total_grad_norm);
        if (m.has_nonfinite) {
            m.step_applied = false;
            m.step_idx = step_idx;
            return m;
        }

        // Global gradient norm clipping
        if (cfg.max_grad_norm > 0.0f && m.total_grad_norm > static_cast<double>(cfg.max_grad_norm)) {
            const float clip_scale =
                static_cast<float>(static_cast<double>(cfg.max_grad_norm) / (m.total_grad_norm + 1e-12));
            m.clipped = true;
            for (TrainParam* p : all_params) {
                gpu_check(cuda::launch_scale_f32(p->grad.p, p->n, clip_scale, stream), "clip talker param");
            }
            if (miss_total_elems > 0) {
                gpu_check(cuda::launch_scale_f32(miss_grad.p, miss_total_elems, clip_scale, stream), "clip talker miss");
            }
        }

        // AdamW step
        ++step_idx;
        for (TrainParam* p : all_params) {
            const float eff_lr = (cfg.train_text_emb && p == &text_emb) ? (cfg.miss_lr * 0.25f) : cfg.lr;
            p->step(eff_lr, cfg.beta1, cfg.beta2, cfg.adam_eps, step_idx, stream);
        }
        if (cfg.train_text_emb && text_emb.n > 0) {
            rwkv_bf16_miss::cast_master(
                stream, text_emb.val.p, reinterpret_cast<bf16*>(d_emb_base_bf16.p), text_emb.n
            );
        }
        if (miss_total_elems > 0) {
            gpu_check(
                cuda::launch_adamw_step_f32(
                    miss_master.p, miss_grad.p, miss_m.p, miss_v.p, miss_total_elems,
                    cfg.miss_lr, cfg.beta1, cfg.beta2, cfg.adam_eps, cfg.weight_decay, step_idx, stream
                ),
                "talker miss AdamW step"
            );
            sync_miss_bf16();
        }
        gpu_check(cudaStreamSynchronize(stream), "sync talker optimizer step");

        m.step_applied = true;
        m.step_idx = step_idx;
        return m;
    }

    std::vector<float> download_f32(const DeviceBuffer<float>& buf) const {
        std::vector<float> out(buf.n);
        if (buf.n > 0) {
            gpu_check(cudaMemcpy(out.data(), buf.p, buf.n * sizeof(float), cudaMemcpyDeviceToHost),
                      "talker download f32");
        }
        return out;
    }

    void forward_sample_code_logits(
        const TalkerTrainSample& sample,
        std::vector<float>& out_logits_txqxk
    ) {
        int32_t T = 0;
        int32_t valid_targets = 0;
        forward_sample(sample, /*record_tape=*/false, T, valid_targets);
        out_logits_txqxk.assign(static_cast<size_t>(T) * Q * K, 0.0f);
        std::vector<float> q_buf(static_cast<size_t>(T) * K);
        for (int q = 0; q < Q; ++q) {
            gpu_check(
                cudaMemcpy(q_buf.data(), depth_logits_q[static_cast<size_t>(q)].p,
                           q_buf.size() * sizeof(float), cudaMemcpyDeviceToHost),
                "download depth logits_q"
            );
            for (int t = 0; t < T; ++t) {
                std::memcpy(
                    out_logits_txqxk.data() + (static_cast<size_t>(t) * Q + q) * K,
                    q_buf.data() + static_cast<size_t>(t) * K,
                    static_cast<size_t>(K) * sizeof(float)
                );
            }
        }
    }
};

TalkerDepthTrainer::TalkerDepthTrainer(const TalkerDepthTrainConfig& cfg)
    : impl_(std::make_unique<Impl>(cfg)) {}

TalkerDepthTrainer::~TalkerDepthTrainer() = default;

TalkerTrainStepMetrics TalkerDepthTrainer::train_step_sample(const TalkerTrainSample& sample) {
    return impl_->train_step(sample);
}

float TalkerDepthTrainer::evaluate_sample(const TalkerTrainSample& sample) {
    int32_t T = 0;
    int32_t valid_targets = 0;
    return impl_->forward_sample(sample, /*record_tape=*/false, T, valid_targets);
}

float TalkerDepthTrainer::evaluate_sample_per_codebook(
    const TalkerTrainSample& sample,
    std::array<float, kMimiNumCodebooks>& out_q_loss,
    std::array<int32_t, kMimiNumCodebooks>& out_q_count
) {
    int32_t T = 0;
    int32_t valid_targets = 0;
    return impl_->forward_sample(sample, /*record_tape=*/false, T, valid_targets, &out_q_loss, &out_q_count);
}

void TalkerDepthTrainer::forward_sample_code_logits(
    const TalkerTrainSample& sample,
    std::vector<float>& out_logits_txqxk
) {
    impl_->forward_sample_code_logits(sample, out_logits_txqxk);
}

void TalkerDepthTrainer::export_talker_weights_pth(const std::string& output_path) const {
    const auto& s = *impl_;
    std::vector<llm_infer::WriteTensor> tensors;
    auto push_f32 = [&](const std::string& name, std::vector<int> shape, const std::vector<float>& vals) {
        llm_infer::WriteTensor t;
        t.name = name;
        t.shape = std::move(shape);
        t.data = floats_to_f32_bytes(vals);
        tensors.push_back(std::move(t));
    };

    push_f32("talker.meta", {6}, {
        static_cast<float>(s.D_depth),
        static_cast<float>(s.D_ffn),
        static_cast<float>(s.L_depth),
        static_cast<float>(s.cfg.acoustic_delay),
        s.cfg.text_scale,
        s.cfg.acoustic_scale
    });
    if (!s.host_emb_control.empty()) {
        const int num_ctrl = static_cast<int>(s.host_emb_control.size() / static_cast<size_t>(s.C));
        push_f32("duplex.emb_control", {num_ctrl, s.C}, s.host_emb_control);
    }
    if (s.cfg.train_text_emb && s.text_emb.n > 0) {
        const std::vector<float> te = s.download_f32(s.text_emb.val);
        llm_infer::WriteTensor t;
        t.name = "talker.text_emb";
        t.shape = {s.V, s.C};
        t.bf16 = true;
        t.data.resize(te.size() * sizeof(uint16_t));
        uint16_t* dst_b = reinterpret_cast<uint16_t*>(t.data.data());
        for (size_t i = 0; i < te.size(); ++i) {
            dst_b[i] = llm_infer::float_to_bf16_bits(te[i]);
        }
        tensors.push_back(std::move(t));
    }
    push_f32("talker.proj.weight", {s.C, s.D_thinker}, s.download_f32(s.w_proj.val));
    push_f32("talker.proj.bias", {s.C}, s.download_f32(s.b_proj.val));
    push_f32("talker.acoustic_emb", {s.Q * s.K, s.C}, s.download_f32(s.acoustic_emb.val));

    push_f32("depth.in.weight", {s.D_depth, s.C}, s.download_f32(s.w_in.val));
    push_f32("depth.in.bias", {s.D_depth}, s.download_f32(s.b_in.val));

    for (int l = 0; l < s.L_depth; ++l) {
        const std::string p = "depth.layers." + std::to_string(l) + ".";
        const auto& dl = s.depth_layers[static_cast<size_t>(l)];
        push_f32(p + "ln.weight", {s.D_depth}, s.download_f32(dl.ln_w.val));
        push_f32(p + "ln.bias", {s.D_depth}, s.download_f32(dl.ln_b.val));
        push_f32(p + "w_gate.weight", {s.D_ffn, s.D_depth}, s.download_f32(dl.w_gate.val));
        push_f32(p + "w_up.weight", {s.D_ffn, s.D_depth}, s.download_f32(dl.w_up.val));
        push_f32(p + "w_down.weight", {s.D_depth, s.D_ffn}, s.download_f32(dl.w_down.val));
    }

    for (int q = 0; q < s.Q; ++q) {
        push_f32("depth.heads." + std::to_string(q) + ".weight", {s.K, s.D_depth},
                 s.download_f32(s.code_heads[static_cast<size_t>(q)].val));
    }
    push_f32("depth.code_emb", {s.Q * s.K, s.D_depth}, s.download_f32(s.depth_code_emb.val));

    if (s.miss_total_elems > 0) {
        push_f32("duplex.miss_meta", {2}, {static_cast<float>(s.cfg.miss_rank), s.cfg.miss_alpha});
        const std::vector<float> all_miss = s.download_f32(s.miss_master);
        for (const auto& slot : s.miss_slots) {
            const size_t cnt = static_cast<size_t>(slot.out) * static_cast<size_t>(slot.rank);
            std::vector<float> slice(
                all_miss.begin() + static_cast<std::ptrdiff_t>(slot.offset),
                all_miss.begin() + static_cast<std::ptrdiff_t>(slot.offset + cnt)
            );
            const std::string tname = "blocks." + std::to_string(slot.layer) + "." +
                                      kMissTargetNames[static_cast<size_t>(slot.target)] + ".miss_D";
            push_f32(tname, {slot.out, slot.rank}, slice);
        }
    }

    llm_infer::write_pth(output_path, tensors);
}

void TalkerDepthTrainer::load_talker_weights_pth(const std::string& checkpoint_path) {
    auto& s = *impl_;
    auto opened = llm_infer::PthArchive::open(checkpoint_path, true);
    if (!opened.ok()) {
        throw std::runtime_error("open talker checkpoint failed: " + opened.status().message());
    }
    auto parsed = llm_infer::parse_pth_tensor_records(opened.value());
    if (!parsed.ok()) {
        throw std::runtime_error("parse talker checkpoint failed: " + parsed.status().message());
    }
    std::map<std::string, llm_infer::TensorRecord> recs;
    for (const auto& r : parsed.value()) recs.emplace(r.name, r);

    auto load_into = [&](TrainParam& p, const std::string& name) {
        auto it = recs.find(name);
        if (it == recs.end()) {
            throw std::runtime_error("talker checkpoint missing tensor: " + name);
        }
        auto td = llm_infer::load_tensor_as_float(opened.value(), it->second);
        if (!td.ok() || td.value().values.size() != p.n) {
            throw std::runtime_error("talker checkpoint tensor mismatch: " + name);
        }
        gpu_check(
            cudaMemcpy(p.val.p, td.value().values.data(), p.n * sizeof(float), cudaMemcpyHostToDevice),
            "load talker param"
        );
    };

    if (auto it = recs.find("duplex.emb_control"); it != recs.end()) {
        auto td = llm_infer::load_tensor_as_float(opened.value(), it->second);
        const int ctrl_base = to_id(ControlToken::kDuplexSil);
        if (td.ok() && td.value().values.size() % static_cast<size_t>(s.C) == 0) {
            const int num_ctrl = static_cast<int>(td.value().values.size() / static_cast<size_t>(s.C));
            if (ctrl_base + num_ctrl <= s.V) {
                s.host_emb_control = td.value().values;
                std::vector<uint16_t> bf16(s.host_emb_control.size());
                for (size_t i = 0; i < bf16.size(); ++i) {
                    bf16[i] = llm_infer::float_to_bf16_bits(s.host_emb_control[i]);
                }
                gpu_check(
                    cudaMemcpy(
                        s.d_emb_base_bf16.p + static_cast<size_t>(ctrl_base) * static_cast<size_t>(s.C),
                        bf16.data(),
                        bf16.size() * sizeof(uint16_t),
                        cudaMemcpyHostToDevice
                    ),
                    "reload talker duplex.emb_control"
                );
            }
        }
    }

    if (auto it = recs.find("talker.text_emb"); it != recs.end()) {
        auto td = llm_infer::load_tensor_as_float(opened.value(), it->second);
        const size_t expected = static_cast<size_t>(s.V) * static_cast<size_t>(s.C);
        if (td.ok() && td.value().values.size() == expected) {
            std::vector<uint16_t> bf16(expected);
            for (size_t i = 0; i < expected; ++i) {
                bf16[i] = llm_infer::float_to_bf16_bits(td.value().values[i]);
            }
            gpu_check(
                cudaMemcpy(s.d_emb_base_bf16.p, bf16.data(), expected * sizeof(uint16_t), cudaMemcpyHostToDevice),
                "reload talker text_emb bf16"
            );
            if (s.cfg.train_text_emb && s.text_emb.n == expected) {
                gpu_check(
                    cudaMemcpy(s.text_emb.val.p, td.value().values.data(), expected * sizeof(float), cudaMemcpyHostToDevice),
                    "reload talker text_emb f32"
                );
            }
        }
    }

    load_into(s.w_proj, "talker.proj.weight");
    load_into(s.b_proj, "talker.proj.bias");
    load_into(s.acoustic_emb, "talker.acoustic_emb");
    load_into(s.w_in, "depth.in.weight");
    load_into(s.b_in, "depth.in.bias");
    for (int l = 0; l < s.L_depth; ++l) {
        const std::string p = "depth.layers." + std::to_string(l) + ".";
        auto& dl = s.depth_layers[static_cast<size_t>(l)];
        load_into(dl.ln_w, p + "ln.weight");
        load_into(dl.ln_b, p + "ln.bias");
        load_into(dl.w_gate, p + "w_gate.weight");
        load_into(dl.w_up, p + "w_up.weight");
        load_into(dl.w_down, p + "w_down.weight");
    }
    for (int q = 0; q < s.Q; ++q) {
        load_into(s.code_heads[static_cast<size_t>(q)], "depth.heads." + std::to_string(q) + ".weight");
    }
    load_into(s.depth_code_emb, "depth.code_emb");

    if (s.miss_total_elems > 0) {
        std::vector<float> all_miss(s.miss_total_elems, 0.0f);
        for (const auto& slot : s.miss_slots) {
            const std::string tname = "blocks." + std::to_string(slot.layer) + "." +
                                      kMissTargetNames[static_cast<size_t>(slot.target)] + ".miss_D";
            auto it = recs.find(tname);
            if (it == recs.end()) continue;
            auto td = llm_infer::load_tensor_as_float(opened.value(), it->second);
            const size_t cnt = static_cast<size_t>(slot.out) * static_cast<size_t>(slot.rank);
            if (!td.ok() || td.value().values.size() != cnt) {
                throw std::runtime_error("talker checkpoint miss mismatch: " + tname);
            }
            std::memcpy(all_miss.data() + slot.offset, td.value().values.data(), cnt * sizeof(float));
        }
        gpu_check(
            cudaMemcpy(s.miss_master.p, all_miss.data(), s.miss_total_elems * sizeof(float), cudaMemcpyHostToDevice),
            "load talker miss_master"
        );
        s.sync_miss_bf16();
        gpu_check(cudaStreamSynchronize(s.stream), "sync talker miss reload");
    }
}

int TalkerDepthTrainer::talker_num_layers() const noexcept { return impl_->L; }
int TalkerDepthTrainer::talker_d_model() const noexcept { return impl_->C; }
int TalkerDepthTrainer::vocab_size() const noexcept { return impl_->V; }
int32_t TalkerDepthTrainer::step_count() const noexcept { return impl_->step_idx; }

void TalkerDepthTrainer::set_learning_rates(float lr, float miss_lr) noexcept {
    impl_->cfg.lr = lr;
    impl_->cfg.miss_lr = miss_lr;
}

TalkerTrainSample make_talker_sample_from_duplex(
    const DuplexSample& duplex_sample,
    int32_t thinker_d_model
) {
    TalkerTrainSample out;
    out.sample_id = duplex_sample.sample_id;
    out.num_frames = static_cast<int32_t>(duplex_sample.num_frames);
    out.thinker_d_model = thinker_d_model;
    out.text_tokens = duplex_sample.target_text_tokens;
    const size_t expected_codes =
        static_cast<size_t>(duplex_sample.num_frames) * static_cast<size_t>(duplex_sample.mimi_num_codebooks);
    if (duplex_sample.mimi_codes.size() == expected_codes) {
        out.target_mimi_codes = duplex_sample.mimi_codes;
    } else {
        out.target_mimi_codes.assign(expected_codes, -1);
    }
    return out;
}

} // namespace duplex
