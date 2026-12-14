#include "duplex/rwkv7_duplex_trainer.hpp"
#include "duplex_train_ops.cuh"

#include "rwkv/bf16_training/miss.hpp"
#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/training.hpp"
#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/io/pth_writer.hpp"
#include "rwkv/runtime/rwkv_adapter.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace duplex {
namespace {

using rwkv_bf16_training::DeviceBuffer;
using rwkv_bf16_training::gpu_check;

void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(what) + " (cublasStatus=" + std::to_string(static_cast<int>(st)) + ")"
        );
    }
}

struct AdamParam {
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
                "AdamParam upload"
            );
            grad.zero(label);
            m.zero(label);
            v.zero(label);
        }
    }

    void upload_weights_reset_moments(const std::vector<float>& host_val, cudaStream_t stream) {
        if (host_val.size() != n) {
            throw std::invalid_argument("AdamParam checkpoint size mismatch");
        }
        if (n > 0) {
            gpu_check(
                cudaMemcpyAsync(val.p, host_val.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream),
                "AdamParam load weights"
            );
            gpu_check(cudaMemsetAsync(grad.p, 0, n * sizeof(float), stream), "AdamParam zero grad");
            gpu_check(cudaMemsetAsync(m.p, 0, n * sizeof(float), stream), "AdamParam zero m");
            gpu_check(cudaMemsetAsync(v.p, 0, n * sizeof(float), stream), "AdamParam zero v");
        }
    }

    void step(
        float lr,
        float beta1,
        float beta2,
        float eps,
        int32_t step_idx,
        cudaStream_t stream
    ) {
        if (n == 0) return;
        gpu_check(
            cuda::launch_adamw_step_f32(
                val.p, grad.p, m.p, v.p, n, lr, beta1, beta2, eps, weight_decay, step_idx, stream
            ),
            "launch_adamw_step_f32"
        );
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

struct OwnedLayerTape {
    DeviceBuffer<bf16> x, ln1, r, raw_w, k, v_base, v, alpha, neg_kk, wkv_k, kka;
    DeviceBuffer<bf16> w1_tanh, g1_sigmoid, v_gate, wkv_y, att_group_norm, att_gate;
    DeviceBuffer<bf16> x_after_att, ln2, ffn_hid;
    DeviceBuffer<float> wkv_replay_initial;
    std::array<DeviceBuffer<float>, rwkv_bf16_miss::TargetCount> miss_reduced;
    rwkv_bf16_training::BlockTapeView view{};

    void allocate(
        int time_cap,
        const rwkv_bf16_training::FrozenBlockWeights& w,
        bool layer_zero,
        bf16* shared_v_first,
        float* shared_wkv_tape,
        size_t shared_wkv_elems,
        float* shared_wkv_final,
        int miss_rank
    ) {
        const size_t row = static_cast<size_t>(time_cap) * w.channels;
        x.resize(row, "duplex tape x");
        ln1.resize(row, "duplex tape ln1");
        r.resize(row, "duplex tape r");
        raw_w.resize(row, "duplex tape raw_w");
        k.resize(row, "duplex tape k");
        v_base.resize(row, "duplex tape v_base");
        v.resize(row, "duplex tape v");
        alpha.resize(row, "duplex tape alpha");
        neg_kk.resize(row, "duplex tape neg_kk");
        wkv_k.resize(row, "duplex tape wkv_k");
        kka.resize(row, "duplex tape kka");
        w1_tanh.resize(static_cast<size_t>(time_cap) * w.rank_w, "duplex tape w1_tanh");
        g1_sigmoid.resize(static_cast<size_t>(time_cap) * w.rank_g, "duplex tape g1_sigmoid");
        if (!layer_zero) {
            v_gate.resize(row, "duplex tape v_gate");
        }
        wkv_y.resize(row, "duplex tape wkv_y");
        att_group_norm.resize(row, "duplex tape att_group_norm");
        att_gate.resize(row, "duplex tape att_gate");
        x_after_att.resize(row, "duplex tape x_after_att");
        ln2.resize(row, "duplex tape ln2");
        ffn_hid.resize(static_cast<size_t>(time_cap) * w.ffn, "duplex tape ffn_hid");
        wkv_replay_initial.resize(static_cast<size_t>(w.heads) * 64 * 64, "duplex wkv replay init");

        view = rwkv_bf16_training::BlockTapeView{};
        view.batch = 1;
        view.time = time_cap;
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
                miss_reduced[t].resize(
                    static_cast<size_t>(time_cap) * miss_rank, "duplex miss reduced"
                );
                view.miss_reduced[t] = miss_reduced[t].p;
            }
        }
    }
};

std::vector<float> make_deterministic_init(size_t n, float scale, int seed) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = scale * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 31) * 0.071f);
    }
    return out;
}

std::vector<uint8_t> floats_to_f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(float));
    if (!v.empty()) {
        std::memcpy(out.data(), v.data(), out.size());
    }
    return out;
}

std::vector<uint8_t> u16_to_bytes(const std::vector<uint16_t>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(uint16_t));
    for (size_t i = 0; i < v.size(); ++i) {
        out[i * 2] = static_cast<uint8_t>(v[i] & 0xFFu);
        out[i * 2 + 1] = static_cast<uint8_t>((v[i] >> 8) & 0xFFu);
    }
    return out;
}

size_t product_shape(const std::vector<int64_t>& shape) {
    size_t n = 1;
    for (int64_t d : shape) {
        if (d <= 0) throw std::runtime_error("invalid non-positive shape dim");
        n *= static_cast<size_t>(d);
    }
    return n;
}

} // namespace

struct DuplexRwkv7Trainer::Impl {
    DuplexRwkv7TrainConfig cfg;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    int32_t step_idx = 0;

    std::unique_ptr<rwkv_bf16_training::Model> model;
    rwkv_bf16_training::FrozenModelView view{};
    int L = 0;
    int C = 0;
    int H = 0;
    int V = 0;

    // Front-end trainable parameters
    AdamParam W1;
    AdamParam b1;
    AdamParam W2;
    AdamParam b2;
    AdamParam fusion_scalars;
    AdamParam emb_control;
    AdamParam head_control;

    // Backbone MiSS trainable parameters (all 6 targets across all L layers)
    std::vector<MissSlot> miss_slots;
    size_t miss_total_elems = 0;
    DeviceBuffer<float> miss_master;
    DeviceBuffer<float> miss_grad;
    DeviceBuffer<float> miss_m;
    DeviceBuffer<float> miss_v;
    DeviceBuffer<bf16> miss_fwd;

    // Unfolded emb.weight (BF16), raw ln0 weights (FP32), and writable head.weight (BF16)
    DeviceBuffer<bf16> d_emb_base_bf16;
    DeviceBuffer<float> d_ln0_w;
    DeviceBuffer<float> d_ln0_b;
    DeviceBuffer<bf16> d_head_weight_bf16;

    // RWKV-7 backbone state & activation buffers
    int tape_cap = 0;
    DeviceBuffer<float> time_state;
    DeviceBuffer<bf16> shifts;
    DeviceBuffer<float> state_batch;
    DeviceBuffer<float> state_final;
    DeviceBuffer<float> shared_wkv_tape;
    DeviceBuffer<float> shared_wkv_final;
    DeviceBuffer<float> d_init_state_grad;
    DeviceBuffer<bf16> d_v_first;
    DeviceBuffer<bf16> d_v_first_grad;
    DeviceBuffer<bf16> block_workspace;
    size_t block_workspace_elems = 0;
    DeviceBuffer<bf16> ping;
    DeviceBuffer<bf16> pong;
    DeviceBuffer<bf16> grad_ping;
    DeviceBuffer<bf16> grad_pong;
    DeviceBuffer<bf16> final_norm;
    DeviceBuffer<bf16> logits_bf16;
    DeviceBuffer<bf16> d_logits_bf16;
    std::vector<OwnedLayerTape> owned_tapes;
    std::vector<rwkv_bf16_training::BlockTapeView> tape_views;
    std::vector<rwkv_bf16_training::BlockBackwardState> state_grads;

    // Step sample & front-end scratch buffers
    int sample_cap = 0;
    DeviceBuffer<__half> d_audio_fp16;
    DeviceBuffer<float> d_audio_f32;
    DeviceBuffer<float> d_z1;
    DeviceBuffer<float> d_pre_act1;
    DeviceBuffer<float> d_y1;
    DeviceBuffer<float> d_p_nobias;
    DeviceBuffer<float> d_audio_proj;
    DeviceBuffer<float> d_pre_ln_u;
    DeviceBuffer<float> d_save_mean;
    DeviceBuffer<float> d_save_inv_std;
    DeviceBuffer<float> d_x0_f32;
    DeviceBuffer<bf16> d_x0_bf16;
    DeviceBuffer<float> d_grad_x0_f32;
    DeviceBuffer<float> d_grad_audio_proj;
    DeviceBuffer<float> d_grad_y1;
    DeviceBuffer<float> d_grad_z1;
    DeviceBuffer<float> d_grad_ln0_w_scratch;
    DeviceBuffer<float> d_grad_ln0_b_scratch;
    DeviceBuffer<int32_t> d_prev_text;
    DeviceBuffer<int32_t> d_prev_tool;
    DeviceBuffer<int32_t> d_targets;
    DeviceBuffer<float> d_weights;
    DeviceBuffer<float> d_loss;

    // Sentinel buffers for up to 8 modules (W1, b1, W2, b2, fusion, emb_ctrl, head_ctrl, miss)
    static constexpr int kNumCheckSlots = 8;
    DeviceBuffer<double> d_norm_sq;
    DeviceBuffer<int> d_bad_flag;

    explicit Impl(const DuplexRwkv7TrainConfig& c) : cfg(c) {
        if (cfg.base_model_path.empty()) {
            throw std::invalid_argument("DuplexRwkv7TrainConfig::base_model_path is required");
        }
        if (cfg.audio_feat_dim <= 0 || cfg.adapter_hidden_dim <= 0 || cfg.num_control_tokens <= 0) {
            throw std::invalid_argument("DuplexRwkv7TrainConfig dimensions must be positive");
        }
        if (cfg.miss_rank < 0 || cfg.miss_rank > 1024) {
            throw std::invalid_argument("DuplexRwkv7TrainConfig::miss_rank must be in [0, 1024]");
        }

        gpu_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create trainer stream");
        cublas_check(cublasCreate(&cublas), "create trainer cublas");
        cublas_check(cublasSetStream(cublas, stream), "set trainer cublas stream");

        // 1. Load frozen RWKV-7 base weights via rwkv_bf16_training::Model
        model = std::make_unique<rwkv_bf16_training::Model>(cfg.base_model_path);
        view = model->state_tuning_model_view();
        L = view.layers;
        C = view.channels;
        H = view.heads;
        V = view.vocab;

        if (cfg.control_token_base < 0 || cfg.control_token_base + cfg.num_control_tokens > V) {
            throw std::invalid_argument("control token range exceeds model vocab size");
        }

        // 2. Load raw unfolded emb.weight + blocks.0.ln0.{weight,bias} from base .pth
        load_raw_emb_and_ln0();

        // 3. Create writable copy of head.weight in BF16 and extract control rows
        const size_t head_elems = static_cast<size_t>(V) * C;
        d_head_weight_bf16.resize(head_elems, "writable head.weight BF16");
        gpu_check(
            cudaMemcpy(
                d_head_weight_bf16.p,
                view.head_weight_orig,
                head_elems * sizeof(bf16),
                cudaMemcpyDeviceToDevice
            ),
            "copy head.weight_orig"
        );
        view.head_weight_orig = d_head_weight_bf16.p;

        const size_t ctrl_elems = static_cast<size_t>(cfg.num_control_tokens) * C;
        std::vector<uint16_t> head_ctrl_bf16(ctrl_elems);
        gpu_check(
            cudaMemcpy(
                head_ctrl_bf16.data(),
                d_head_weight_bf16.p + static_cast<size_t>(cfg.control_token_base) * C,
                ctrl_elems * sizeof(uint16_t),
                cudaMemcpyDeviceToHost
            ),
            "read head control rows"
        );
        std::vector<float> head_ctrl_f32(ctrl_elems);
        for (size_t i = 0; i < ctrl_elems; ++i) {
            head_ctrl_f32[i] = llm_infer::bf16_bits_to_float(head_ctrl_bf16[i]);
        }
        head_control.init(head_ctrl_f32, 0.0f, "head_control");

        // 4. Initialize Audio Adapter & ModalityFusion parameters
        const float s1 = std::sqrt(2.0f / static_cast<float>(cfg.audio_feat_dim));
        const float s2 = std::sqrt(2.0f / static_cast<float>(cfg.adapter_hidden_dim));
        W1.init(
            make_deterministic_init(
                static_cast<size_t>(cfg.adapter_hidden_dim) * cfg.audio_feat_dim, s1 * 0.25f, 1
            ),
            cfg.weight_decay,
            "adapter W1"
        );
        b1.init(std::vector<float>(static_cast<size_t>(cfg.adapter_hidden_dim), 0.0f), 0.0f, "adapter b1");
        W2.init(
            make_deterministic_init(
                static_cast<size_t>(C) * cfg.adapter_hidden_dim, s2 * 0.25f, 2
            ),
            cfg.weight_decay,
            "adapter W2"
        );
        b2.init(std::vector<float>(static_cast<size_t>(C), 0.0f), 0.0f, "adapter b2");
        fusion_scalars.init({cfg.alpha_init, cfg.beta_init, cfg.gamma_init}, 0.0f, "fusion_scalars");

        // 5. Initialize MiSS adapters on all layers (when miss_rank > 0)
        if (cfg.miss_rank > 0) {
            const float scale = cfg.miss_alpha / static_cast<float>(cfg.miss_rank);
            for (int l = 0; l < L; ++l) {
                const auto& w = view.blocks[l];
                for (int t = 0; t < rwkv_bf16_miss::TargetCount; ++t) {
                    MissSlot slot;
                    slot.layer = l;
                    slot.target = t;
                    slot.in = (t == rwkv_bf16_miss::FfnValue) ? w.ffn : C;
                    slot.out = (t == rwkv_bf16_miss::FfnKey) ? w.ffn : C;
                    slot.rank = cfg.miss_rank;
                    slot.offset = miss_total_elems;
                    miss_total_elems += static_cast<size_t>(slot.out) * slot.rank;
                    miss_slots.push_back(slot);
                }
            }
            miss_master.resize(miss_total_elems, "miss_master");
            miss_grad.resize(miss_total_elems, "miss_grad");
            miss_m.resize(miss_total_elems, "miss_m");
            miss_v.resize(miss_total_elems, "miss_v");
            miss_fwd.resize(miss_total_elems, "miss_fwd");
            miss_master.zero("miss_master zero");
            miss_grad.zero("miss_grad zero");
            miss_m.zero("miss_m zero");
            miss_v.zero("miss_v zero");
            miss_fwd.zero("miss_fwd zero");

            for (const auto& s : miss_slots) {
                view.blocks[s.layer].miss[s.target] = {
                    s.in,
                    s.out,
                    s.rank,
                    scale,
                    miss_fwd.p + s.offset,
                    miss_grad.p + s.offset,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr
                };
            }
        }

        // 6. Allocate fixed-size backbone & diagnostic buffers
        const size_t state_lane = static_cast<size_t>(H) * 64 * 64;
        time_state.resize(static_cast<size_t>(L) * state_lane, "duplex time_state");
        time_state.zero("duplex time_state zero");
        state_batch.resize(state_lane, "duplex state_batch");
        state_final.resize(state_lane, "duplex state_final");
        shared_wkv_final.resize(state_lane, "duplex wkv_replay_final");
        d_init_state_grad.resize(static_cast<size_t>(L) * state_lane, "duplex init_state_grad");
        shifts.resize(static_cast<size_t>(L) * 2 * C, "duplex shifts");

        d_grad_ln0_w_scratch.resize(static_cast<size_t>(C), "grad_ln0_w");
        d_grad_ln0_b_scratch.resize(static_cast<size_t>(C), "grad_ln0_b");
        d_loss.resize(1, "duplex loss");
        d_norm_sq.resize(kNumCheckSlots, "duplex norm_sq");
        d_bad_flag.resize(kNumCheckSlots, "duplex bad_flag");
    }

    ~Impl() {
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }

    void load_raw_emb_and_ln0() {
        auto opened = llm_infer::PthArchive::open(cfg.base_model_path, true);
        if (!opened.ok()) {
            throw std::runtime_error("open base_model_path failed: " + opened.status().message());
        }
        auto parsed = llm_infer::parse_pth_tensor_records(opened.value());
        if (!parsed.ok()) {
            throw std::runtime_error("parse base_model_path failed: " + parsed.status().message());
        }

        std::map<std::string, llm_infer::TensorRecord> recs;
        for (const auto& r : parsed.value()) {
            recs.emplace(r.name, r);
        }

        auto emb_it = recs.find("emb.weight");
        if (emb_it == recs.end()) {
            throw std::runtime_error("base model missing emb.weight");
        }
        if (emb_it->second.shape != std::vector<int64_t>{V, C}) {
            throw std::runtime_error("base emb.weight shape mismatch");
        }

        std::vector<uint16_t> emb_bf16;
        if (emb_it->second.dtype == llm_infer::TensorDType::kBFloat16) {
            auto td = llm_infer::load_tensor_select(opened.value(), emb_it->second, true, false, false);
            if (!td.ok()) throw std::runtime_error("load emb.weight: " + td.status().message());
            emb_bf16 = std::move(td.value().values_bf16);
        } else {
            auto td = llm_infer::load_tensor_as_float(opened.value(), emb_it->second);
            if (!td.ok()) throw std::runtime_error("load emb.weight float: " + td.status().message());
            emb_bf16.resize(td.value().values.size());
            for (size_t i = 0; i < td.value().values.size(); ++i) {
                emb_bf16[i] = llm_infer::float_to_bf16_bits(td.value().values[i]);
            }
        }

        const size_t emb_elems = static_cast<size_t>(V) * C;
        if (emb_bf16.size() != emb_elems) {
            throw std::runtime_error("emb.weight element count mismatch");
        }

        d_emb_base_bf16.resize(emb_elems, "unfolded emb_base BF16");
        gpu_check(
            cudaMemcpy(
                d_emb_base_bf16.p,
                emb_bf16.data(),
                emb_elems * sizeof(uint16_t),
                cudaMemcpyHostToDevice
            ),
            "upload unfolded emb_base BF16"
        );

        const size_t ctrl_elems = static_cast<size_t>(cfg.num_control_tokens) * C;
        std::vector<float> emb_ctrl_f32(ctrl_elems);
        const size_t ctrl_off = static_cast<size_t>(cfg.control_token_base) * C;
        for (size_t i = 0; i < ctrl_elems; ++i) {
            emb_ctrl_f32[i] = llm_infer::bf16_bits_to_float(emb_bf16[ctrl_off + i]);
        }
        emb_control.init(emb_ctrl_f32, 0.0f, "emb_control");

        auto load_vec_f32 = [&](const std::string& name, float fallback_val) -> std::vector<float> {
            auto it = recs.find(name);
            if (it == recs.end()) {
                return std::vector<float>(static_cast<size_t>(C), fallback_val);
            }
            auto td = llm_infer::load_tensor_as_float(opened.value(), it->second);
            if (!td.ok()) throw std::runtime_error("load " + name + ": " + td.status().message());
            if (static_cast<int>(td.value().values.size()) != C) {
                throw std::runtime_error("shape mismatch for " + name);
            }
            return std::move(td.value().values);
        };

        const std::vector<float> host_ln0_w = load_vec_f32("blocks.0.ln0.weight", 1.0f);
        const std::vector<float> host_ln0_b = load_vec_f32("blocks.0.ln0.bias", 0.0f);
        d_ln0_w.resize(static_cast<size_t>(C), "ln0_w");
        d_ln0_b.resize(static_cast<size_t>(C), "ln0_b");
        gpu_check(
            cudaMemcpy(d_ln0_w.p, host_ln0_w.data(), static_cast<size_t>(C) * sizeof(float), cudaMemcpyHostToDevice),
            "upload ln0_w"
        );
        gpu_check(
            cudaMemcpy(d_ln0_b.p, host_ln0_b.data(), static_cast<size_t>(C) * sizeof(float), cudaMemcpyHostToDevice),
            "upload ln0_b"
        );
    }

    void ensure_sequence_buffers(int T, bool need_tapes) {
        if (T > sample_cap) {
            const int new_cap = T;
            const size_t nf = static_cast<size_t>(new_cap) * cfg.audio_feat_dim;
            const size_t nh = static_cast<size_t>(new_cap) * cfg.adapter_hidden_dim;
            const size_t nc = static_cast<size_t>(new_cap) * C;
            const size_t nv = static_cast<size_t>(new_cap) * V;

            d_audio_fp16.resize(nf, "d_audio_fp16");
            d_audio_f32.resize(nf, "d_audio_f32");
            d_z1.resize(nh, "d_z1");
            d_pre_act1.resize(nh, "d_pre_act1");
            d_y1.resize(nh, "d_y1");
            d_p_nobias.resize(nc, "d_p_nobias");
            d_audio_proj.resize(nc, "d_audio_proj");
            d_pre_ln_u.resize(nc, "d_pre_ln_u");
            d_save_mean.resize(static_cast<size_t>(new_cap), "d_save_mean");
            d_save_inv_std.resize(static_cast<size_t>(new_cap), "d_save_inv_std");
            d_x0_f32.resize(nc, "d_x0_f32");
            d_x0_bf16.resize(nc, "d_x0_bf16");
            d_grad_x0_f32.resize(nc, "d_grad_x0_f32");
            d_grad_audio_proj.resize(nc, "d_grad_audio_proj");
            d_grad_y1.resize(nh, "d_grad_y1");
            d_grad_z1.resize(nh, "d_grad_z1");
            d_prev_text.resize(static_cast<size_t>(new_cap), "d_prev_text");
            d_prev_tool.resize(static_cast<size_t>(new_cap), "d_prev_tool");
            d_targets.resize(static_cast<size_t>(new_cap), "d_targets");
            d_weights.resize(static_cast<size_t>(new_cap), "d_weights");

            ping.resize(nc, "backbone ping");
            pong.resize(nc, "backbone pong");
            grad_ping.resize(nc, "backbone grad_ping");
            grad_pong.resize(nc, "backbone grad_pong");
            final_norm.resize(nc, "backbone final_norm");
            logits_bf16.resize(nv, "backbone logits_bf16");
            d_logits_bf16.resize(nv, "backbone d_logits_bf16");
            d_v_first.resize(nc, "backbone v_first");
            d_v_first_grad.resize(nc, "backbone v_first_grad");
            sample_cap = new_cap;
        }

        if (T > tape_cap) {
            const int new_tape_cap = T;
            const size_t wkv_elems = rwkv_bf16_training::wkv_tape_elements({1, new_tape_cap, H, 64});
            shared_wkv_tape.resize(wkv_elems, "shared wkv tape");

            owned_tapes.resize(static_cast<size_t>(L));
            tape_views.resize(static_cast<size_t>(L));
            state_grads.resize(static_cast<size_t>(L));
            size_t ws_elems = 0;
            const size_t state_lane = static_cast<size_t>(H) * 64 * 64;
            for (int l = 0; l < L; ++l) {
                owned_tapes[l].allocate(
                    new_tape_cap,
                    view.blocks[l],
                    l == 0,
                    d_v_first.p,
                    shared_wkv_tape.p,
                    shared_wkv_tape.n,
                    shared_wkv_final.p,
                    cfg.miss_rank
                );
                tape_views[l] = owned_tapes[l].view;
                state_grads[l] = rwkv_bf16_training::BlockBackwardState{};
                state_grads[l].initial_state_grad = d_init_state_grad.p + static_cast<size_t>(l) * state_lane;
                state_grads[l].v_first_grad = d_v_first_grad.p;

                ws_elems = std::max(
                    ws_elems,
                    rwkv_bf16_training::block_forward_workspace_bf16_elements(1, new_tape_cap, view.blocks[l])
                );
                ws_elems = std::max(
                    ws_elems,
                    rwkv_bf16_training::block_backward_workspace_bf16_elements(1, new_tape_cap, view.blocks[l])
                );
            }
            block_workspace.resize(ws_elems, "backbone block workspace");
            block_workspace_elems = ws_elems;
            tape_cap = new_tape_cap;
        }
        (void)need_tapes;
        for (int l = 0; l < L; ++l) {
            tape_views[l].time = T;
            tape_views[l].batch = 1;
        }
    }

    void sync_head_control_bf16() {
        gpu_check(
            cuda::launch_f32_to_bf16(
                head_control.val.p,
                d_head_weight_bf16.p + static_cast<size_t>(cfg.control_token_base) * C,
                static_cast<size_t>(cfg.num_control_tokens) * C,
                stream
            ),
            "sync head control to bf16"
        );
    }

    void sync_miss_bf16() {
        if (miss_total_elems > 0) {
            rwkv_bf16_miss::cast_master(stream, miss_master.p, miss_fwd.p, miss_total_elems);
        }
    }

    float forward_frontend_and_backbone(
        const DuplexSample& sample,
        bool record_tape,
        int32_t& out_T,
        double& out_valid_weight_sum
    ) {
        const int32_t T = static_cast<int32_t>(sample.num_frames);
        if (T <= 0) {
            throw std::invalid_argument("sample has 0 frames");
        }
        if (static_cast<int>(sample.audio_feat_dim) != cfg.audio_feat_dim) {
            throw std::invalid_argument("sample audio_feat_dim mismatch");
        }
        if (sample.audio_feat_fp16.size() != static_cast<size_t>(T) * cfg.audio_feat_dim ||
            sample.prev_text_tokens.size() != static_cast<size_t>(T) ||
            sample.prev_tool_tokens.size() != static_cast<size_t>(T) ||
            sample.target_text_tokens.size() != static_cast<size_t>(T) ||
            sample.text_loss_weights.size() != static_cast<size_t>(T)) {
            throw std::invalid_argument("sample vector length mismatch");
        }

        ensure_sequence_buffers(T, record_tape);

        std::vector<int32_t> clean_targets(static_cast<size_t>(T), -100);
        std::vector<float> clean_weights(static_cast<size_t>(T), 0.0f);
        double valid_weight_sum = 0.0;
        for (int32_t t = 0; t < T; ++t) {
            const int32_t tgt = sample.target_text_tokens[static_cast<size_t>(t)];
            const float w = sample.text_loss_weights[static_cast<size_t>(t)];
            if (tgt >= 0 && tgt < V && std::isfinite(w) && w > 0.0f) {
                clean_targets[static_cast<size_t>(t)] = tgt;
                clean_weights[static_cast<size_t>(t)] = w;
                valid_weight_sum += static_cast<double>(w);
            }
        }
        out_T = T;
        out_valid_weight_sum = valid_weight_sum;

        gpu_check(
            cudaMemcpyAsync(
                d_audio_fp16.p,
                sample.audio_feat_fp16.data(),
                sample.audio_feat_fp16.size() * sizeof(__half),
                cudaMemcpyHostToDevice,
                stream
            ),
            "upload sample audio_feat_fp16"
        );
        gpu_check(
            cudaMemcpyAsync(
                d_prev_text.p,
                sample.prev_text_tokens.data(),
                static_cast<size_t>(T) * sizeof(int32_t),
                cudaMemcpyHostToDevice,
                stream
            ),
            "upload sample prev_text"
        );
        gpu_check(
            cudaMemcpyAsync(
                d_prev_tool.p,
                sample.prev_tool_tokens.data(),
                static_cast<size_t>(T) * sizeof(int32_t),
                cudaMemcpyHostToDevice,
                stream
            ),
            "upload sample prev_tool"
        );
        gpu_check(
            cudaMemcpyAsync(
                d_targets.p,
                clean_targets.data(),
                static_cast<size_t>(T) * sizeof(int32_t),
                cudaMemcpyHostToDevice,
                stream
            ),
            "upload clean targets"
        );
        gpu_check(
            cudaMemcpyAsync(
                d_weights.p,
                clean_weights.data(),
                static_cast<size_t>(T) * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ),
            "upload clean weights"
        );

        gpu_check(
            cuda::launch_fp16_to_f32(
                d_audio_fp16.p, d_audio_f32.p, static_cast<size_t>(T) * cfg.audio_feat_dim, stream
            ),
            "audio fp16->f32"
        );

        const float one = 1.0f;
        const float zero = 0.0f;
        const int F = cfg.audio_feat_dim;
        const int H_adap = cfg.adapter_hidden_dim;

        // Adapter Linear1 + SiLU
        cublas_check(
            cublasSgemm(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                H_adap, T, F, &one,
                W1.val.p, F,
                d_audio_f32.p, F,
                &zero, d_z1.p, H_adap
            ),
            "adapter linear1 fwd"
        );
        gpu_check(
            cuda::launch_add_bias_silu_fwd_f32(
                d_z1.p, b1.val.p, d_pre_act1.p, d_y1.p, T, H_adap, stream
            ),
            "adapter silu fwd"
        );

        // Adapter Linear2 + b2
        cublas_check(
            cublasSgemm(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                C, T, H_adap, &one,
                W2.val.p, H_adap,
                d_y1.p, H_adap,
                &zero, d_p_nobias.p, C
            ),
            "adapter linear2 fwd"
        );
        gpu_check(
            cuda::launch_add_bias_f32(
                d_p_nobias.p, b2.val.p, d_audio_proj.p, T, C, stream
            ),
            "adapter bias2 fwd"
        );

        // ModalityFusion + raw blocks.0.ln0 (BF16 base emb + trainable control rows)
        gpu_check(
            cuda::launch_modality_fusion_ln0_fwd_train_bf16emb(
                d_audio_proj.p,
                d_emb_base_bf16.p,
                emb_control.val.p,
                d_prev_text.p,
                d_prev_tool.p,
                V,
                cfg.control_token_base,
                cfg.num_control_tokens,
                fusion_scalars.val.p,
                d_ln0_w.p,
                d_ln0_b.p,
                d_pre_ln_u.p,
                d_save_mean.p,
                d_save_inv_std.p,
                d_x0_f32.p,
                T,
                C,
                cfg.layer_norm_eps,
                cfg.apply_ln0,
                stream
            ),
            "modality fusion ln0 fwd bf16emb"
        );
        if (std::getenv("DUPLEX_DEBUG_RMS") != nullptr && (step_idx % 200) == 0) {
            std::vector<float> h_audio(static_cast<size_t>(T) * C);
            std::vector<float> h_u(static_cast<size_t>(T) * C);
            cudaStreamSynchronize(stream);
            cudaMemcpy(h_audio.data(), d_audio_proj.p, h_audio.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_u.data(), d_pre_ln_u.p, h_u.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double sa = 0.0, su = 0.0;
            for (size_t i = 0; i < h_audio.size(); ++i) {
                sa += static_cast<double>(h_audio[i]) * h_audio[i];
                su += static_cast<double>(h_u[i]) * h_u[i];
            }
            std::printf("[debug rms step %d] audio_proj=%.5f pre_ln_u=%.5f (base emb rms ~0.0069)\n",
                        static_cast<int>(step_idx), std::sqrt(sa / h_audio.size()), std::sqrt(su / h_u.size()));
        }
        gpu_check(
            cuda::launch_f32_to_bf16(d_x0_f32.p, d_x0_bf16.p, static_cast<size_t>(T) * C, stream),
            "x0 f32->bf16"
        );

        // Multi-layer RWKV-7 BF16 backbone forward (with optional MiSS adapters)
        const bf16* final_block = rwkv_bf16_training::model_forward_state_tuning_bf16(
            stream,
            L,
            1,
            T,
            view.blocks.data(),
            tape_views.data(),
            d_x0_bf16.p,
            time_state.p,
            shifts.p,
            view.ln_out_weight,
            view.ln_out_bias,
            d_head_weight_bf16.p,
            V,
            ping.p,
            pong.p,
            state_batch.p,
            state_final.p,
            block_workspace.p,
            block_workspace_elems,
            final_norm.p,
            logits_bf16.p,
            nullptr,
            /*compute_logits=*/false,
            nullptr,
            record_tape
        );

        // Output ln_out + head linear
        rwkv_bf16_training::rwkv7_v3a_layer_norm_bf16_launch(
            stream, T, C, final_block, view.ln_out_weight, view.ln_out_bias, final_norm.p, 1.0e-5f
        );
        rwkv_bf16_training::rwkv7_v3a_linear_bf16_orig_launch(
            stream, T, C, V, final_norm.p, d_head_weight_bf16.p, logits_bf16.p
        );

        if (valid_weight_sum > 0.0) {
            const float inv_w = static_cast<float>(1.0 / valid_weight_sum);
            const float grad_scale = static_cast<float>(T) * inv_w;
            rwkv_bf16_training::cross_entropy_forward_backward_bf16(
                stream,
                T,
                V,
                logits_bf16.p,
                d_targets.p,
                -100,
                d_loss.p,
                d_logits_bf16.p,
                grad_scale,
                d_weights.p,
                1.0f,
                false
            );
        } else {
            gpu_check(cudaMemsetAsync(d_loss.p, 0, sizeof(float), stream), "zero d_loss");
            gpu_check(
                cudaMemsetAsync(
                    d_logits_bf16.p, 0, static_cast<size_t>(T) * V * sizeof(bf16), stream
                ),
                "zero d_logits_bf16"
            );
        }

        if (!record_tape) {
            float host_loss = 0.0f;
            gpu_check(
                cudaMemcpyAsync(&host_loss, d_loss.p, sizeof(float), cudaMemcpyDeviceToHost, stream),
                "copy eval loss"
            );
            gpu_check(cudaStreamSynchronize(stream), "sync eval sample");
            return host_loss;
        }
        return 0.0f;
    }

    DuplexTrainStepMetrics train_step(const DuplexSample& sample) {
        int32_t T = 0;
        double valid_weight_sum = 0.0;
        forward_frontend_and_backbone(sample, /*record_tape=*/true, T, valid_weight_sum);

        const float one = 1.0f;
        const float zero = 0.0f;
        const int F = cfg.audio_feat_dim;
        const int H_adap = cfg.adapter_hidden_dim;

        // Head control rows gradient + ln_out backward -> final_block
        if (valid_weight_sum > 0.0) {
            gpu_check(
                cuda::launch_head_control_grad_bf16_f32(
                    reinterpret_cast<const __nv_bfloat16*>(d_logits_bf16.p),
                    reinterpret_cast<const __nv_bfloat16*>(final_norm.p),
                    head_control.grad.p,
                    T,
                    V,
                    C,
                    cfg.control_token_base,
                    cfg.num_control_tokens,
                    stream
                ),
                "head_control grad"
            );
        } else {
            gpu_check(
                cudaMemsetAsync(
                    head_control.grad.p, 0, head_control.n * sizeof(float), stream
                ),
                "zero head_control grad"
            );
        }

        // Output head input gradient: grad_ping = d_logits @ head_weight_orig
        rwkv_bf16_training::linear_orig_backward_input_bf16(
            stream, T, C, V, d_logits_bf16.p, d_head_weight_bf16.p, grad_ping.p
        );
        // Output layer_norm backward -> grad_pong
        // Note: model_forward ended with ping/pong alternating; recover final_block pointer
        // by passing `(L & 1) ? pong.p : ping.p`. Wait: layer 0 writes pong, layer 1 writes ping, etc.
        const bf16* final_block = (L % 2 == 1) ? pong.p : ping.p;
        rwkv_bf16_training::layer_norm_backward_input_bf16(
            stream, T, C, final_block, view.ln_out_weight, grad_ping.p, grad_pong.p, 1.0e-5f
        );

        // Zero MiSS grads before backbone backward accumulates into them
        if (miss_total_elems > 0) {
            gpu_check(
                cudaMemsetAsync(miss_grad.p, 0, miss_total_elems * sizeof(float), stream),
                "zero miss_grad"
            );
        }

        // Backbone backward through L layers down to d_x0
        const bf16* d_x0_bf16_grad = rwkv_bf16_training::model_backward_state_only(
            stream,
            L,
            view.blocks.data(),
            tape_views.data(),
            state_grads.data(),
            grad_pong.p,
            grad_ping.p,
            grad_pong.p,
            block_workspace.p,
            block_workspace_elems,
            /*compute_input_gradient=*/true
        );

        gpu_check(
            cuda::launch_bf16_to_f32(
                d_x0_bf16_grad, d_grad_x0_f32.p, static_cast<size_t>(T) * C, stream
            ),
            "dx0 bf16->f32"
        );

        // Front-end ModalityFusion + LN0 backward
        gpu_check(
            cuda::launch_modality_fusion_ln0_bwd_train_bf16emb(
                d_grad_x0_f32.p,
                d_audio_proj.p,
                d_emb_base_bf16.p,
                emb_control.val.p,
                d_prev_text.p,
                d_prev_tool.p,
                V,
                cfg.control_token_base,
                cfg.num_control_tokens,
                fusion_scalars.val.p,
                d_ln0_w.p,
                d_pre_ln_u.p,
                d_save_mean.p,
                d_save_inv_std.p,
                d_grad_audio_proj.p,
                fusion_scalars.grad.p,
                emb_control.grad.p,
                d_grad_ln0_w_scratch.p,
                d_grad_ln0_b_scratch.p,
                T,
                C,
                cfg.apply_ln0,
                stream
            ),
            "modality fusion ln0 bwd bf16emb"
        );

        // Adapter Linear2 Backward + b2 grad
        gpu_check(
            cuda::launch_bias_grad_f32(d_grad_audio_proj.p, b2.grad.p, T, C, stream),
            "adapter b2 grad"
        );
        cublas_check(
            cublasSgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                H_adap, T, C, &one,
                W2.val.p, H_adap,
                d_grad_audio_proj.p, C,
                &zero, d_grad_y1.p, H_adap
            ),
            "adapter linear2 bwd dy1"
        );
        cublas_check(
            cublasSgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                H_adap, C, T, &one,
                d_y1.p, H_adap,
                d_grad_audio_proj.p, C,
                &zero, W2.grad.p, H_adap
            ),
            "adapter linear2 bwd dW2"
        );

        // Adapter SiLU Backward + Linear1 Backward
        gpu_check(
            cuda::launch_silu_bwd_bias_grad_f32(
                d_grad_y1.p, d_pre_act1.p, d_grad_z1.p, b1.grad.p, T, H_adap, stream
            ),
            "adapter silu bwd"
        );
        cublas_check(
            cublasSgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                F, H_adap, T, &one,
                d_audio_f32.p, F,
                d_grad_z1.p, H_adap,
                &zero, W1.grad.p, F
            ),
            "adapter linear1 bwd dW1"
        );

        // Per-module grad norm & non-finite check
        struct CheckTarget {
            const float* ptr;
            size_t elems;
        };
        const std::array<CheckTarget, kNumCheckSlots> targets = {{
            {W1.grad.p, W1.n},
            {b1.grad.p, b1.n},
            {W2.grad.p, W2.n},
            {b2.grad.p, b2.n},
            {fusion_scalars.grad.p, fusion_scalars.n},
            {emb_control.grad.p, emb_control.n},
            {head_control.grad.p, head_control.n},
            {miss_grad.p, miss_total_elems},
        }};

        for (int i = 0; i < kNumCheckSlots; ++i) {
            if (targets[i].elems > 0 && targets[i].ptr != nullptr) {
                rwkv_bf16_training::gradient_norm_and_check_f32(
                    stream, targets[i].ptr, targets[i].elems, d_norm_sq.p + i, d_bad_flag.p + i
                );
            } else {
                gpu_check(cudaMemsetAsync(d_norm_sq.p + i, 0, sizeof(double), stream), "zero slot norm_sq");
                gpu_check(cudaMemsetAsync(d_bad_flag.p + i, 0, sizeof(int), stream), "zero slot bad_flag");
            }
        }

        double host_norm_sq[kNumCheckSlots]{};
        int host_bad[kNumCheckSlots]{};
        float host_loss = 0.0f;
        gpu_check(
            cudaMemcpyAsync(
                host_norm_sq, d_norm_sq.p, sizeof(host_norm_sq), cudaMemcpyDeviceToHost, stream
            ),
            "copy norm_sq"
        );
        gpu_check(
            cudaMemcpyAsync(
                host_bad, d_bad_flag.p, sizeof(host_bad), cudaMemcpyDeviceToHost, stream
            ),
            "copy bad_flag"
        );
        gpu_check(
            cudaMemcpyAsync(&host_loss, d_loss.p, sizeof(float), cudaMemcpyDeviceToHost, stream),
            "copy host_loss"
        );
        gpu_check(cudaStreamSynchronize(stream), "sync before sentinel check");

        DuplexTrainStepMetrics m{};
        m.loss = host_loss;
        bool nonfinite = !std::isfinite(host_loss);
        double total_sq = 0.0;
        for (int i = 0; i < kNumCheckSlots; ++i) {
            if (host_bad[i] != 0 || !std::isfinite(host_norm_sq[i])) {
                nonfinite = true;
            } else {
                total_sq += host_norm_sq[i];
            }
        }

        m.w1_grad_norm = std::sqrt(host_norm_sq[0]);
        m.w2_grad_norm = std::sqrt(host_norm_sq[2]);
        m.adapter_grad_norm = std::sqrt(
            host_norm_sq[0] + host_norm_sq[1] + host_norm_sq[2] + host_norm_sq[3]
        );
        m.fusion_grad_norm = std::sqrt(host_norm_sq[4]);
        m.emb_control_grad_norm = std::sqrt(host_norm_sq[5]);
        m.head_control_grad_norm = std::sqrt(host_norm_sq[6]);
        m.miss_grad_norm = std::sqrt(host_norm_sq[7]);
        m.total_grad_norm = std::sqrt(total_sq);
        m.has_nonfinite = nonfinite;
        m.step_idx = step_idx;

        if (nonfinite) {
            m.step_applied = false;
            return m;
        }

        // Optional global gradient clipping
        if (cfg.max_grad_norm > 0.0f && m.total_grad_norm > static_cast<double>(cfg.max_grad_norm)) {
            const float clip_scale = static_cast<float>(
                static_cast<double>(cfg.max_grad_norm) / m.total_grad_norm
            );
            m.clipped = true;
            gpu_check(cuda::launch_scale_f32(W1.grad.p, W1.n, clip_scale, stream), "clip W1");
            gpu_check(cuda::launch_scale_f32(b1.grad.p, b1.n, clip_scale, stream), "clip b1");
            gpu_check(cuda::launch_scale_f32(W2.grad.p, W2.n, clip_scale, stream), "clip W2");
            gpu_check(cuda::launch_scale_f32(b2.grad.p, b2.n, clip_scale, stream), "clip b2");
            gpu_check(
                cuda::launch_scale_f32(fusion_scalars.grad.p, fusion_scalars.n, clip_scale, stream),
                "clip fusion_scalars"
            );
            gpu_check(
                cuda::launch_scale_f32(emb_control.grad.p, emb_control.n, clip_scale, stream),
                "clip emb_control"
            );
            gpu_check(
                cuda::launch_scale_f32(head_control.grad.p, head_control.n, clip_scale, stream),
                "clip head_control"
            );
            if (miss_total_elems > 0) {
                gpu_check(
                    cuda::launch_scale_f32(miss_grad.p, miss_total_elems, clip_scale, stream),
                    "clip miss"
                );
            }
        }

        // Optimizer step
        ++step_idx;
        W1.step(cfg.lr, cfg.beta1, cfg.beta2, cfg.adam_eps, step_idx, stream);
        b1.step(cfg.lr, cfg.beta1, cfg.beta2, cfg.adam_eps, step_idx, stream);
        W2.step(cfg.lr, cfg.beta1, cfg.beta2, cfg.adam_eps, step_idx, stream);
        b2.step(cfg.lr, cfg.beta1, cfg.beta2, cfg.adam_eps, step_idx, stream);
        if (cfg.train_fusion_scalars) {
            fusion_scalars.step(cfg.lr, cfg.beta1, cfg.beta2, cfg.adam_eps, step_idx, stream);
        }
        emb_control.step(cfg.lr, cfg.beta1, cfg.beta2, cfg.adam_eps, step_idx, stream);
        head_control.step(cfg.lr, cfg.beta1, cfg.beta2, cfg.adam_eps, step_idx, stream);

        if (miss_total_elems > 0) {
            gpu_check(
                cuda::launch_adamw_step_f32(
                    miss_master.p,
                    miss_grad.p,
                    miss_m.p,
                    miss_v.p,
                    miss_total_elems,
                    cfg.miss_lr,
                    cfg.beta1,
                    cfg.beta2,
                    cfg.adam_eps,
                    cfg.weight_decay,
                    step_idx,
                    stream
                ),
                "miss AdamW step"
            );
        }

        sync_head_control_bf16();
        sync_miss_bf16();
        gpu_check(cudaStreamSynchronize(stream), "sync optimizer step");

        m.step_applied = true;
        m.step_idx = step_idx;
        return m;
    }

    std::vector<float> download_f32(const DeviceBuffer<float>& buf) const {
        std::vector<float> out(buf.n);
        if (buf.n > 0) {
            gpu_check(
                cudaMemcpy(out.data(), buf.p, buf.n * sizeof(float), cudaMemcpyDeviceToHost),
                "download f32"
            );
        }
        return out;
    }

    std::vector<uint16_t> download_bf16_slice(const bf16* ptr, size_t n) const {
        std::vector<uint16_t> out(n);
        if (n > 0) {
            gpu_check(
                cudaMemcpy(out.data(), ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                "download bf16"
            );
        }
        return out;
    }

    void forward_sample_logits(const DuplexSample& sample, std::vector<float>& out_logits_txv) {
        int32_t T = 0;
        double valid_weight_sum = 0.0;
        forward_frontend_and_backbone(sample, /*record_tape=*/false, T, valid_weight_sum);
        const size_t total = static_cast<size_t>(T) * static_cast<size_t>(V);
        const std::vector<uint16_t> bf16_bits = download_bf16_slice(logits_bf16.p, total);
        out_logits_txv.resize(total);
        for (size_t i = 0; i < total; ++i) {
            out_logits_txv[i] = llm_infer::bf16_bits_to_float(bf16_bits[i]);
        }
    }
};

DuplexRwkv7Trainer::DuplexRwkv7Trainer(const DuplexRwkv7TrainConfig& cfg)
    : impl_(std::make_unique<Impl>(cfg)) {}

DuplexRwkv7Trainer::~DuplexRwkv7Trainer() = default;

DuplexTrainStepMetrics DuplexRwkv7Trainer::train_step_sample(const DuplexSample& sample) {
    return impl_->train_step(sample);
}

float DuplexRwkv7Trainer::evaluate_sample(const DuplexSample& sample) {
    int32_t T = 0;
    double valid_weight_sum = 0.0;
    return impl_->forward_frontend_and_backbone(sample, /*record_tape=*/false, T, valid_weight_sum);
}

void DuplexRwkv7Trainer::forward_sample_logits(
    const DuplexSample& sample,
    std::vector<float>& out_logits_txv
) {
    impl_->forward_sample_logits(sample, out_logits_txv);
}

void DuplexRwkv7Trainer::export_duplex_checkpoint_pth(const std::string& output_path) const {
    const auto& cfg = impl_->cfg;
    const int C = impl_->C;
    std::vector<llm_infer::WriteTensor> tensors;

    auto push_f32 = [&](const std::string& name, std::vector<int> shape, const DeviceBuffer<float>& buf) {
        llm_infer::WriteTensor t;
        t.name = name;
        t.shape = std::move(shape);
        t.data = floats_to_f32_bytes(impl_->download_f32(buf));
        tensors.push_back(std::move(t));
    };

    push_f32("duplex.audio_adapter.w1", {cfg.adapter_hidden_dim, cfg.audio_feat_dim}, impl_->W1.val);
    push_f32("duplex.audio_adapter.b1", {cfg.adapter_hidden_dim}, impl_->b1.val);
    push_f32("duplex.audio_adapter.w2", {C, cfg.adapter_hidden_dim}, impl_->W2.val);
    push_f32("duplex.audio_adapter.b2", {C}, impl_->b2.val);
    push_f32("duplex.fusion_scalars", {3}, impl_->fusion_scalars.val);
    push_f32("duplex.emb_control", {cfg.num_control_tokens, C}, impl_->emb_control.val);

    {
        llm_infer::WriteTensor t;
        t.name = "duplex.head_control";
        t.shape = {cfg.num_control_tokens, C};
        t.bf16 = true;
        t.data = u16_to_bytes(impl_->download_bf16_slice(
            impl_->d_head_weight_bf16.p + static_cast<size_t>(cfg.control_token_base) * C,
            static_cast<size_t>(cfg.num_control_tokens) * C
        ));
        tensors.push_back(std::move(t));
    }

    if (impl_->miss_total_elems > 0) {
        {
            llm_infer::WriteTensor meta;
            meta.name = "duplex.miss_meta";
            meta.shape = {2};
            meta.data = floats_to_f32_bytes({static_cast<float>(cfg.miss_rank), cfg.miss_alpha});
            tensors.push_back(std::move(meta));
        }
        const std::vector<uint16_t> all_miss_bf16 =
            impl_->download_bf16_slice(impl_->miss_fwd.p, impl_->miss_total_elems);
        for (const auto& s : impl_->miss_slots) {
            const size_t n = static_cast<size_t>(s.out) * s.rank;
            std::vector<uint16_t> slice(
                all_miss_bf16.begin() + static_cast<ptrdiff_t>(s.offset),
                all_miss_bf16.begin() + static_cast<ptrdiff_t>(s.offset + n)
            );
            llm_infer::WriteTensor t;
            t.name = "blocks." + std::to_string(s.layer) + "." +
                     rwkv7_miss::target_names[static_cast<size_t>(s.target)] + ".miss_D";
            t.shape = {s.out, s.rank};
            t.bf16 = true;
            t.data = u16_to_bytes(slice);
            tensors.push_back(std::move(t));
        }
    }

    llm_infer::write_pth(output_path, tensors);
}

void DuplexRwkv7Trainer::load_duplex_checkpoint_pth(const std::string& checkpoint_path) {
    auto opened = llm_infer::PthArchive::open(checkpoint_path, true);
    if (!opened.ok()) {
        throw std::runtime_error("open checkpoint failed: " + opened.status().message());
    }
    auto parsed = llm_infer::parse_pth_tensor_records(opened.value());
    if (!parsed.ok()) {
        throw std::runtime_error("parse checkpoint failed: " + parsed.status().message());
    }

    std::map<std::string, llm_infer::TensorRecord> recs;
    for (const auto& r : parsed.value()) {
        recs.emplace(r.name, r);
    }

    auto read_finite = [&](const std::string& name, size_t expected_elems) -> std::vector<float> {
        auto it = recs.find(name);
        if (it == recs.end()) {
            throw std::runtime_error("checkpoint missing tensor: " + name);
        }
        auto td = llm_infer::load_tensor_as_float(opened.value(), it->second);
        if (!td.ok()) {
            throw std::runtime_error("load checkpoint tensor " + name + ": " + td.status().message());
        }
        const auto& vals = td.value().values;
        if (vals.size() != expected_elems) {
            throw std::runtime_error("checkpoint tensor size mismatch: " + name);
        }
        for (float v : vals) {
            if (!std::isfinite(v)) {
                throw std::runtime_error("non-finite value in checkpoint tensor: " + name);
            }
        }
        return vals;
    };

    const cudaStream_t stream = impl_->stream;
    impl_->W1.upload_weights_reset_moments(read_finite("duplex.audio_adapter.w1", impl_->W1.n), stream);
    impl_->b1.upload_weights_reset_moments(read_finite("duplex.audio_adapter.b1", impl_->b1.n), stream);
    impl_->W2.upload_weights_reset_moments(read_finite("duplex.audio_adapter.w2", impl_->W2.n), stream);
    impl_->b2.upload_weights_reset_moments(read_finite("duplex.audio_adapter.b2", impl_->b2.n), stream);
    impl_->fusion_scalars.upload_weights_reset_moments(
        read_finite("duplex.fusion_scalars", impl_->fusion_scalars.n), stream
    );
    impl_->emb_control.upload_weights_reset_moments(
        read_finite("duplex.emb_control", impl_->emb_control.n), stream
    );
    impl_->head_control.upload_weights_reset_moments(
        read_finite("duplex.head_control", impl_->head_control.n), stream
    );

    if (impl_->miss_total_elems > 0) {
        std::vector<float> all_miss(impl_->miss_total_elems, 0.0f);
        for (const auto& s : impl_->miss_slots) {
            const size_t n = static_cast<size_t>(s.out) * s.rank;
            const std::string tname = "blocks." + std::to_string(s.layer) + "." +
                                      rwkv7_miss::target_names[static_cast<size_t>(s.target)] + ".miss_D";
            const auto slice = read_finite(tname, n);
            std::copy(slice.begin(), slice.end(), all_miss.begin() + static_cast<ptrdiff_t>(s.offset));
        }
        gpu_check(
            cudaMemcpyAsync(
                impl_->miss_master.p,
                all_miss.data(),
                impl_->miss_total_elems * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ),
            "load miss_master"
        );
        gpu_check(
            cudaMemsetAsync(impl_->miss_grad.p, 0, impl_->miss_total_elems * sizeof(float), stream),
            "zero miss_grad"
        );
        gpu_check(
            cudaMemsetAsync(impl_->miss_m.p, 0, impl_->miss_total_elems * sizeof(float), stream),
            "zero miss_m"
        );
        gpu_check(
            cudaMemsetAsync(impl_->miss_v.p, 0, impl_->miss_total_elems * sizeof(float), stream),
            "zero miss_v"
        );
        impl_->sync_miss_bf16();
    }

    impl_->sync_head_control_bf16();
    gpu_check(cudaStreamSynchronize(stream), "sync load_duplex_checkpoint_pth");
}

void DuplexRwkv7Trainer::export_patched_base_pth(const std::string& output_path) const {
    const auto& cfg = impl_->cfg;
    const int C = impl_->C;
    const std::vector<float> emb_ctrl = impl_->download_f32(impl_->emb_control.val);
    const std::vector<float> head_ctrl = impl_->download_f32(impl_->head_control.val);

    auto opened = llm_infer::PthArchive::open(cfg.base_model_path, true);
    if (!opened.ok()) {
        throw std::runtime_error("open base model for patching failed: " + opened.status().message());
    }
    auto parsed = llm_infer::parse_pth_tensor_records(opened.value());
    if (!parsed.ok()) {
        throw std::runtime_error("parse base model for patching failed: " + parsed.status().message());
    }

    std::vector<llm_infer::WriteTensor> out_tensors;
    out_tensors.reserve(parsed.value().size());

    for (const auto& rec : parsed.value()) {
        llm_infer::WriteTensor wt;
        wt.name = rec.name;
        for (int64_t d : rec.shape) {
            wt.shape.push_back(static_cast<int>(d));
        }

        if (rec.name == "emb.weight" || rec.name == "head.weight") {
            const size_t total = product_shape(rec.shape);
            std::vector<uint16_t> bf16_vals;
            if (rec.dtype == llm_infer::TensorDType::kBFloat16) {
                auto td = llm_infer::load_tensor_select(opened.value(), rec, true, false, false);
                if (!td.ok()) throw std::runtime_error("load " + rec.name + ": " + td.status().message());
                bf16_vals = std::move(td.value().values_bf16);
            } else {
                auto td = llm_infer::load_tensor_as_float(opened.value(), rec);
                if (!td.ok()) throw std::runtime_error("load " + rec.name + ": " + td.status().message());
                bf16_vals.resize(total);
                for (size_t i = 0; i < total; ++i) {
                    bf16_vals[i] = llm_infer::float_to_bf16_bits(td.value().values[i]);
                }
            }
            const auto& patch_src = (rec.name == "emb.weight") ? emb_ctrl : head_ctrl;
            const size_t off = static_cast<size_t>(cfg.control_token_base) * C;
            for (size_t i = 0; i < patch_src.size(); ++i) {
                bf16_vals[off + i] = llm_infer::float_to_bf16_bits(patch_src[i]);
            }
            wt.bf16 = true;
            wt.data = u16_to_bytes(bf16_vals);
        } else if (rec.dtype == llm_infer::TensorDType::kBFloat16) {
            auto td = llm_infer::load_tensor_select(opened.value(), rec, true, false, false);
            if (!td.ok()) throw std::runtime_error("load " + rec.name + ": " + td.status().message());
            wt.bf16 = true;
            wt.data = u16_to_bytes(td.value().values_bf16);
        } else if (rec.dtype == llm_infer::TensorDType::kFloat16) {
            auto td = llm_infer::load_tensor_select(opened.value(), rec, false, true, false);
            if (!td.ok()) throw std::runtime_error("load " + rec.name + ": " + td.status().message());
            wt.fp16 = true;
            wt.data = u16_to_bytes(td.value().values_f16);
        } else {
            auto td = llm_infer::load_tensor_as_float(opened.value(), rec);
            if (!td.ok()) throw std::runtime_error("load " + rec.name + ": " + td.status().message());
            wt.data = floats_to_f32_bytes(td.value().values);
        }
        out_tensors.push_back(std::move(wt));
    }

    llm_infer::write_pth(output_path, out_tensors);
}

int DuplexRwkv7Trainer::num_layers() const noexcept {
    return impl_->L;
}

int DuplexRwkv7Trainer::d_model() const noexcept {
    return impl_->C;
}

int DuplexRwkv7Trainer::vocab_size() const noexcept {
    return impl_->V;
}

int32_t DuplexRwkv7Trainer::step_count() const noexcept {
    return impl_->step_idx;
}

std::array<float, 3> DuplexRwkv7Trainer::get_fusion_scalars() const {
    const std::vector<float> v = impl_->download_f32(impl_->fusion_scalars.val);
    return {v[0], v[1], v[2]};
}

void DuplexRwkv7Trainer::set_learning_rates(float lr, float miss_lr) noexcept {
    impl_->cfg.lr = lr;
    impl_->cfg.miss_lr = miss_lr;
}

} // namespace duplex
