#include "duplex/train_step.hpp"
#include "duplex_train_ops.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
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
        throw std::runtime_error(std::string(what) + " (cublasStatus=" + std::to_string(static_cast<int>(st)) + ")");
    }
}

template <typename T>
struct GpuArray {
    T* ptr = nullptr;
    size_t count = 0;

    GpuArray() = default;
    ~GpuArray() {
        if (ptr) cudaFree(ptr);
    }
    GpuArray(const GpuArray&) = delete;
    GpuArray& operator=(const GpuArray&) = delete;

    void resize(size_t n) {
        if (n <= count) return;
        if (ptr) {
            cuda_check(cudaFree(ptr), "GpuArray cudaFree");
            ptr = nullptr;
        }
        count = n;
        if (n > 0) {
            cuda_check(cudaMalloc(&ptr, n * sizeof(T)), "GpuArray cudaMalloc");
        }
    }

    void alloc_zero(size_t n) {
        resize(n);
        if (n > 0) {
            cuda_check(cudaMemset(ptr, 0, n * sizeof(T)), "GpuArray cudaMemset");
        }
    }

    void upload(const std::vector<T>& host) {
        resize(host.size());
        if (!host.empty()) {
            cuda_check(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
                       "GpuArray upload");
        }
    }
};

struct AdamParam {
    GpuArray<float> val;
    GpuArray<float> grad;
    GpuArray<float> m;
    GpuArray<float> v;
    size_t n = 0;
    float weight_decay = 0.0f;

    void init(const std::vector<float>& host_init, float wd) {
        n = host_init.size();
        weight_decay = wd;
        val.upload(host_init);
        grad.alloc_zero(n);
        m.alloc_zero(n);
        v.alloc_zero(n);
    }

    void step(const DuplexTrainConfig& cfg, int32_t step_idx, cudaStream_t stream) {
        cuda_check(
            cuda::launch_adamw_step_f32(
                val.ptr, grad.ptr, m.ptr, v.ptr, n,
                cfg.lr, cfg.beta1, cfg.beta2, cfg.adam_eps, weight_decay, step_idx, stream
            ),
            "launch_adamw_step_f32"
        );
    }
};

std::vector<float> make_deterministic_init(size_t n, float scale, int seed) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = scale * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 31) * 0.071f);
    }
    return out;
}

} // namespace

struct DuplexFrontEndTrainer::Impl {
    DuplexTrainConfig cfg;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    int32_t step_idx = 0;

    // Trainable parameters + AdamW state
    AdamParam W1;
    AdamParam b1;
    AdamParam W2;
    AdamParam b2;
    AdamParam fusion_scalars;
    AdamParam emb_control;
    AdamParam head;

    // Frozen base embeddings & ln0 parameters on GPU
    GpuArray<float> emb_base;
    GpuArray<float> ln0_w;
    GpuArray<float> ln0_b;

    // Scratch / activation buffers (grown dynamically to sample num_frames)
    GpuArray<__half> d_audio_fp16;
    GpuArray<float> d_audio_f32;
    GpuArray<float> d_z1;
    GpuArray<float> d_pre_act1;
    GpuArray<float> d_y1;
    GpuArray<float> d_p_nobias;
    GpuArray<float> d_audio_proj;
    GpuArray<float> d_pre_ln_u;
    GpuArray<float> d_save_mean;
    GpuArray<float> d_save_inv_std;
    GpuArray<float> d_x0;
    GpuArray<float> d_logits;
    GpuArray<float> d_loss;

    GpuArray<int32_t> d_prev_text;
    GpuArray<int32_t> d_prev_tool;
    GpuArray<int32_t> d_targets;
    GpuArray<float> d_weights;

    GpuArray<float> d_grad_logits;
    GpuArray<float> d_grad_x0;
    GpuArray<float> d_grad_audio_proj;
    GpuArray<float> d_grad_y1;
    GpuArray<float> d_grad_z1;
    GpuArray<float> d_grad_ln0_w_scratch;
    GpuArray<float> d_grad_ln0_b_scratch;

    explicit Impl(const DuplexTrainConfig& c) : cfg(c) {
        if (cfg.audio_feat_dim <= 0 || cfg.adapter_hidden_dim <= 0 ||
            cfg.d_model <= 0 || cfg.vocab_size <= 0) {
            throw std::invalid_argument("DuplexTrainConfig dimensions must be positive");
        }

        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "trainer stream");
        cublas_check(cublasCreate(&cublas), "cublasCreate");
        cublas_check(cublasSetStream(cublas, stream), "cublasSetStream");

        const float s1 = std::sqrt(2.0f / static_cast<float>(cfg.audio_feat_dim));
        const float s2 = std::sqrt(2.0f / static_cast<float>(cfg.adapter_hidden_dim));
        const float s_head = std::sqrt(1.0f / static_cast<float>(cfg.d_model));

        W1.init(make_deterministic_init(
                    static_cast<size_t>(cfg.adapter_hidden_dim) * cfg.audio_feat_dim, s1 * 0.25f, 1),
                cfg.weight_decay);
        b1.init(std::vector<float>(static_cast<size_t>(cfg.adapter_hidden_dim), 0.0f), 0.0f);

        W2.init(make_deterministic_init(
                    static_cast<size_t>(cfg.d_model) * cfg.adapter_hidden_dim, s2 * 0.25f, 2),
                cfg.weight_decay);
        b2.init(std::vector<float>(static_cast<size_t>(cfg.d_model), 0.0f), 0.0f);

        fusion_scalars.init({cfg.alpha_init, cfg.beta_init, cfg.gamma_init}, 0.0f);
        emb_control.init(
            make_deterministic_init(static_cast<size_t>(cfg.num_control_tokens) * cfg.d_model, 0.1f, 3),
            0.0f
        );
        head.init(
            make_deterministic_init(static_cast<size_t>(cfg.vocab_size) * cfg.d_model, s_head * 0.25f, 4),
            cfg.weight_decay
        );

        emb_base.upload(
            make_deterministic_init(static_cast<size_t>(cfg.vocab_size) * cfg.d_model, 0.1f, 5)
        );
        ln0_w.upload(std::vector<float>(static_cast<size_t>(cfg.d_model), 1.0f));
        ln0_b.upload(std::vector<float>(static_cast<size_t>(cfg.d_model), 0.0f));
        d_loss.alloc_zero(1);
        d_grad_ln0_w_scratch.alloc_zero(static_cast<size_t>(cfg.d_model));
        d_grad_ln0_b_scratch.alloc_zero(static_cast<size_t>(cfg.d_model));
    }

    ~Impl() {
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }

    void ensure_batch_buffers(int32_t N) {
        const size_t nf = static_cast<size_t>(N) * cfg.audio_feat_dim;
        const size_t nh = static_cast<size_t>(N) * cfg.adapter_hidden_dim;
        const size_t nc = static_cast<size_t>(N) * cfg.d_model;
        const size_t nv = static_cast<size_t>(N) * cfg.vocab_size;

        d_audio_fp16.resize(nf);
        d_audio_f32.resize(nf);
        d_z1.resize(nh);
        d_pre_act1.resize(nh);
        d_y1.resize(nh);
        d_p_nobias.resize(nc);
        d_audio_proj.resize(nc);
        d_pre_ln_u.resize(nc);
        d_save_mean.resize(static_cast<size_t>(N));
        d_save_inv_std.resize(static_cast<size_t>(N));
        d_x0.resize(nc);
        d_logits.resize(nv);

        d_prev_text.resize(static_cast<size_t>(N));
        d_prev_tool.resize(static_cast<size_t>(N));
        d_targets.resize(static_cast<size_t>(N));
        d_weights.resize(static_cast<size_t>(N));

        d_grad_logits.resize(nv);
        d_grad_x0.resize(nc);
        d_grad_audio_proj.resize(nc);
        d_grad_y1.resize(nh);
        d_grad_z1.resize(nh);
    }
};

DuplexFrontEndTrainer::DuplexFrontEndTrainer(const DuplexTrainConfig& cfg)
    : impl_(std::make_unique<Impl>(cfg)) {}

DuplexFrontEndTrainer::~DuplexFrontEndTrainer() = default;

float DuplexFrontEndTrainer::train_step_sample(const DuplexSample& sample) {
    const auto& cfg = impl_->cfg;
    const int32_t N = static_cast<int32_t>(sample.num_frames);
    if (N <= 0) {
        throw std::invalid_argument("train_step_sample: sample has 0 frames");
    }
    if (static_cast<int>(sample.audio_feat_dim) != cfg.audio_feat_dim) {
        throw std::invalid_argument("train_step_sample: audio_feat_dim mismatch");
    }
    if (sample.audio_feat_fp16.size() != static_cast<size_t>(N) * cfg.audio_feat_dim) {
        throw std::invalid_argument("train_step_sample: audio_feat_fp16 missing or size mismatch");
    }

    impl_->ensure_batch_buffers(N);
    cudaStream_t stream = impl_->stream;

    // Normalize targets & compute total valid loss weight
    double valid_weight_sum = 0.0;
    for (int32_t n = 0; n < N; ++n) {
        const int32_t tgt = sample.target_text_tokens[static_cast<size_t>(n)];
        const float w = sample.text_loss_weights[static_cast<size_t>(n)];
        if (tgt >= 0 && tgt < cfg.vocab_size && w > 0.0f) {
            valid_weight_sum += static_cast<double>(w);
        }
    }
    const float inv_weight_sum = (valid_weight_sum > 0.0)
        ? static_cast<float>(1.0 / valid_weight_sum)
        : 0.0f;

    // Upload inputs
    cuda_check(
        cudaMemcpyAsync(
            impl_->d_audio_fp16.ptr,
            sample.audio_feat_fp16.data(),
            sample.audio_feat_fp16.size() * sizeof(__half),
            cudaMemcpyHostToDevice,
            stream
        ),
        "upload audio_feat_fp16"
    );
    cuda_check(
        cudaMemcpyAsync(impl_->d_prev_text.ptr, sample.prev_text_tokens.data(),
                        static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        "upload prev_text"
    );
    cuda_check(
        cudaMemcpyAsync(impl_->d_prev_tool.ptr, sample.prev_tool_tokens.data(),
                        static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        "upload prev_tool"
    );
    cuda_check(
        cudaMemcpyAsync(impl_->d_targets.ptr, sample.target_text_tokens.data(),
                        static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        "upload targets"
    );
    cuda_check(
        cudaMemcpyAsync(impl_->d_weights.ptr, sample.text_loss_weights.data(),
                        static_cast<size_t>(N) * sizeof(float), cudaMemcpyHostToDevice, stream),
        "upload weights"
    );

    cuda_check(
        cuda::launch_fp16_to_f32(
            impl_->d_audio_fp16.ptr,
            impl_->d_audio_f32.ptr,
            static_cast<size_t>(N) * cfg.audio_feat_dim,
            stream
        ),
        "launch_fp16_to_f32"
    );

    const float one = 1.0f;
    const float zero = 0.0f;
    const int F = cfg.audio_feat_dim;
    const int H = cfg.adapter_hidden_dim;
    const int C = cfg.d_model;
    const int V = cfg.vocab_size;

    // 1. Adapter Linear1 + SiLU: Z1 = X @ W1^T -> Y1 = SiLU(Z1 + b1)
    cublas_check(
        cublasSgemm(impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    H, N, F, &one,
                    impl_->W1.val.ptr, F,
                    impl_->d_audio_f32.ptr, F,
                    &zero, impl_->d_z1.ptr, H),
        "adapter linear1 fwd"
    );
    cuda_check(
        cuda::launch_add_bias_silu_fwd_f32(
            impl_->d_z1.ptr, impl_->b1.val.ptr, impl_->d_pre_act1.ptr, impl_->d_y1.ptr, N, H, stream
        ),
        "adapter silu fwd"
    );

    // 2. Adapter Linear2 + b2: P = Y1 @ W2^T + b2
    cublas_check(
        cublasSgemm(impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    C, N, H, &one,
                    impl_->W2.val.ptr, H,
                    impl_->d_y1.ptr, H,
                    &zero, impl_->d_p_nobias.ptr, C),
        "adapter linear2 fwd"
    );
    cuda_check(
        cuda::launch_add_bias_f32(
            impl_->d_p_nobias.ptr, impl_->b2.val.ptr, impl_->d_audio_proj.ptr, N, C, stream
        ),
        "adapter bias2 fwd"
    );

    // 3. Modality Fusion + LN0
    cuda_check(
        cuda::launch_modality_fusion_ln0_fwd_train(
            impl_->d_audio_proj.ptr,
            impl_->emb_base.ptr,
            impl_->emb_control.val.ptr,
            impl_->d_prev_text.ptr,
            impl_->d_prev_tool.ptr,
            V,
            cfg.control_token_base,
            cfg.num_control_tokens,
            impl_->fusion_scalars.val.ptr,
            impl_->ln0_w.ptr,
            impl_->ln0_b.ptr,
            impl_->d_pre_ln_u.ptr,
            impl_->d_save_mean.ptr,
            impl_->d_save_inv_std.ptr,
            impl_->d_x0.ptr,
            N,
            C,
            cfg.layer_norm_eps,
            cfg.apply_ln0,
            stream
        ),
        "modality fusion ln0 fwd"
    );

    // 4. Standalone projection head: Logits = X0 @ Head^T
    cublas_check(
        cublasSgemm(impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    V, N, C, &one,
                    impl_->head.val.ptr, C,
                    impl_->d_x0.ptr, C,
                    &zero, impl_->d_logits.ptr, V),
        "head fwd"
    );

    // 5. Frame-weighted Cross-Entropy Fwd + Bwd
    cuda_check(
        cuda::launch_weighted_ce_fwd_bwd_f32(
            impl_->d_logits.ptr,
            impl_->d_targets.ptr,
            impl_->d_weights.ptr,
            inv_weight_sum,
            impl_->d_loss.ptr,
            impl_->d_grad_logits.ptr,
            N,
            V,
            stream
        ),
        "weighted ce fwd_bwd"
    );

    // 6. Head Backward: dX0 = dLogits @ Head, dHead = dLogits^T @ X0
    cublas_check(
        cublasSgemm(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    C, N, V, &one,
                    impl_->head.val.ptr, C,
                    impl_->d_grad_logits.ptr, V,
                    &zero, impl_->d_grad_x0.ptr, C),
        "head bwd dx0"
    );
    cublas_check(
        cublasSgemm(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    C, V, N, &one,
                    impl_->d_x0.ptr, C,
                    impl_->d_grad_logits.ptr, V,
                    &zero, impl_->head.grad.ptr, C),
        "head bwd dhead"
    );

    // 7. Modality Fusion + LN0 Backward
    cuda_check(
        cuda::launch_modality_fusion_ln0_bwd_train(
            impl_->d_grad_x0.ptr,
            impl_->d_audio_proj.ptr,
            impl_->emb_base.ptr,
            impl_->emb_control.val.ptr,
            impl_->d_prev_text.ptr,
            impl_->d_prev_tool.ptr,
            V,
            cfg.control_token_base,
            cfg.num_control_tokens,
            impl_->fusion_scalars.val.ptr,
            impl_->ln0_w.ptr,
            impl_->d_pre_ln_u.ptr,
            impl_->d_save_mean.ptr,
            impl_->d_save_inv_std.ptr,
            impl_->d_grad_audio_proj.ptr,
            impl_->fusion_scalars.grad.ptr,
            impl_->emb_control.grad.ptr,
            impl_->d_grad_ln0_w_scratch.ptr,
            impl_->d_grad_ln0_b_scratch.ptr,
            N,
            C,
            cfg.apply_ln0,
            stream
        ),
        "modality fusion ln0 bwd"
    );

    // 8. Adapter Linear2 Backward + b2 grad
    cuda_check(
        cuda::launch_bias_grad_f32(impl_->d_grad_audio_proj.ptr, impl_->b2.grad.ptr, N, C, stream),
        "adapter bias2 bwd"
    );
    cublas_check(
        cublasSgemm(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    H, N, C, &one,
                    impl_->W2.val.ptr, H,
                    impl_->d_grad_audio_proj.ptr, C,
                    &zero, impl_->d_grad_y1.ptr, H),
        "adapter linear2 bwd dy1"
    );
    cublas_check(
        cublasSgemm(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    H, C, N, &one,
                    impl_->d_y1.ptr, H,
                    impl_->d_grad_audio_proj.ptr, C,
                    &zero, impl_->W2.grad.ptr, H),
        "adapter linear2 bwd dw2"
    );

    // 9. Adapter SiLU Backward + Linear1 Backward
    cuda_check(
        cuda::launch_silu_bwd_bias_grad_f32(
            impl_->d_grad_y1.ptr, impl_->d_pre_act1.ptr, impl_->d_grad_z1.ptr, impl_->b1.grad.ptr,
            N, H, stream
        ),
        "adapter silu bwd"
    );
    cublas_check(
        cublasSgemm(impl_->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    F, H, N, &one,
                    impl_->d_audio_f32.ptr, F,
                    impl_->d_grad_z1.ptr, H,
                    &zero, impl_->W1.grad.ptr, F),
        "adapter linear1 bwd dw1"
    );

    // 10. AdamW Update
    ++impl_->step_idx;
    impl_->W1.step(cfg, impl_->step_idx, stream);
    impl_->b1.step(cfg, impl_->step_idx, stream);
    impl_->W2.step(cfg, impl_->step_idx, stream);
    impl_->b2.step(cfg, impl_->step_idx, stream);
    impl_->fusion_scalars.step(cfg, impl_->step_idx, stream);
    impl_->emb_control.step(cfg, impl_->step_idx, stream);
    impl_->head.step(cfg, impl_->step_idx, stream);

    float host_loss = 0.0f;
    cuda_check(
        cudaMemcpyAsync(&host_loss, impl_->d_loss.ptr, sizeof(float), cudaMemcpyDeviceToHost, stream),
        "copy loss D2H"
    );
    cuda_check(cudaStreamSynchronize(stream), "sync train step");
    return host_loss;
}

std::array<float, 3> DuplexFrontEndTrainer::get_fusion_scalars() const {
    std::array<float, 3> out{};
    cuda_check(
        cudaMemcpy(out.data(), impl_->fusion_scalars.val.ptr, 3 * sizeof(float), cudaMemcpyDeviceToHost),
        "copy fusion scalars D2H"
    );
    return out;
}

int32_t DuplexFrontEndTrainer::step_count() const noexcept {
    return impl_->step_idx;
}

} // namespace duplex
