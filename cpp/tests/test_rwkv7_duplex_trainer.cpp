#include "duplex/dataset.hpp"
#include "duplex/lightning_thinker_engine.hpp"
#include "duplex/rwkv7_duplex_trainer.hpp"
#include "duplex/timeline_synthesizer.hpp"
#include "duplex/types.hpp"

#include "rwkv/io/pth_archive.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/io/pth_writer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#define TEST_CHECK(cond)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__,    \
                         #cond);                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

constexpr int kLayers = 2;
constexpr int kChannels = 128;
constexpr int kHeads = 2;
constexpr int kHeadSize = 64;
constexpr int kVocab = 65536;
constexpr int kFfn = 512;
constexpr int kRank = 32;
constexpr int kAudioFeatDim = 512;

struct TempFileGuard {
    std::string path;
    explicit TempFileGuard(std::string p) : path(std::move(p)) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

std::vector<uint8_t> to_bf16_bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint16_t bits = llm_infer::float_to_bf16_bits(vals[i]);
        out[i * 2] = static_cast<uint8_t>(bits & 0xFFu);
        out[i * 2 + 1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
    }
    return out;
}

llm_infer::WriteTensor make_bf16_tensor(
    const std::string& name,
    std::vector<int> shape,
    float scale,
    float bias,
    int seed
) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    std::vector<float> vals(n);
    for (size_t i = 0; i < n; ++i) {
        vals[i] = bias + scale * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 17) * 0.037f);
    }
    llm_infer::WriteTensor t;
    t.name = name;
    t.shape = std::move(shape);
    t.bf16 = true;
    t.data = to_bf16_bytes(vals);
    return t;
}

void write_synthetic_rwkv7_pth(const std::string& path) {
    std::vector<llm_infer::WriteTensor> tensors;
    int seed = 1;

    tensors.push_back(make_bf16_tensor("emb.weight", {kVocab, kChannels}, 0.15f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor("ln_out.weight", {kChannels}, 0.10f, 1.0f, seed++));
    tensors.push_back(make_bf16_tensor("ln_out.bias", {kChannels}, 0.05f, 0.0f, seed++));
    tensors.push_back(make_bf16_tensor("head.weight", {kVocab, kChannels}, 0.08f, 0.0f, seed++));

    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blocks." + std::to_string(l) + ".";
        if (l == 0) {
            tensors.push_back(make_bf16_tensor(p + "ln0.weight", {kChannels}, 0.15f, 1.15f, seed++));
            tensors.push_back(make_bf16_tensor(p + "ln0.bias", {kChannels}, 0.05f, -0.08f, seed++));
        }
        tensors.push_back(make_bf16_tensor(p + "ln1.weight", {kChannels}, 0.08f, 1.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "ln1.bias", {kChannels}, 0.03f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "ln2.weight", {kChannels}, 0.08f, 1.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "ln2.bias", {kChannels}, 0.03f, 0.0f, seed++));

        for (const char* mix : {"att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g"}) {
            tensors.push_back(make_bf16_tensor(p + mix, {kChannels}, 0.25f, 0.5f, seed++));
        }
        for (const char* proj : {"att.receptance.weight", "att.key.weight", "att.value.weight", "att.output.weight"}) {
            tensors.push_back(make_bf16_tensor(p + proj, {kChannels, kChannels}, 0.06f, 0.0f, seed++));
        }
        tensors.push_back(make_bf16_tensor(p + "att.w0", {kChannels}, 0.20f, -0.5f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.w1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.w2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.a0", {kChannels}, 0.15f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.a1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.a2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.g1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.g2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.k_k", {kChannels}, 0.15f, 0.8f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.k_a", {kChannels}, 0.15f, 0.5f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.r_k", {kHeads, kHeadSize}, 0.10f, 0.1f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.ln_x.weight", {kChannels}, 0.05f, 1.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "att.ln_x.bias", {kChannels}, 0.02f, 0.0f, seed++));

        if (l > 0) {
            tensors.push_back(make_bf16_tensor(p + "att.v0", {kChannels}, 0.15f, 0.2f, seed++));
            tensors.push_back(make_bf16_tensor(p + "att.v1", {kChannels, kRank}, 0.08f, 0.0f, seed++));
            tensors.push_back(make_bf16_tensor(p + "att.v2", {kRank, kChannels}, 0.08f, 0.0f, seed++));
        }

        tensors.push_back(make_bf16_tensor(p + "ffn.x_k", {kChannels}, 0.25f, 0.5f, seed++));
        tensors.push_back(make_bf16_tensor(p + "ffn.key.weight", {kFfn, kChannels}, 0.05f, 0.0f, seed++));
        tensors.push_back(make_bf16_tensor(p + "ffn.value.weight", {kChannels, kFfn}, 0.05f, 0.0f, seed++));
    }

    llm_infer::write_pth(path, tensors);
}

std::vector<uint16_t> make_synthetic_audio(int frames, int feat_dim, float amp, int seed) {
    std::vector<uint16_t> out(static_cast<size_t>(frames) * feat_dim);
    for (size_t i = 0; i < out.size(); ++i) {
        const float v = amp * std::sin(static_cast<float>(i + static_cast<size_t>(seed) * 19) * 0.031f);
        out[i] = __half_raw(__float2half(v)).x;
    }
    return out;
}

} // namespace

int main() {
    const std::string base_pth = "/tmp/rwkv7_duplex_trainer_base.pth";
    const std::string shard_path = "/tmp/rwkv7_duplex_trainer_shard.duplex";
    const std::string ckpt_pth = "/tmp/rwkv7_duplex_trainer_ckpt.pth";
    const std::string patched_pth = "/tmp/rwkv7_duplex_trainer_patched.pth";

    TempFileGuard g_base(base_pth);
    TempFileGuard g_shard(shard_path);
    TempFileGuard g_ckpt(ckpt_pth);
    TempFileGuard g_patched(patched_pth);

    write_synthetic_rwkv7_pth(base_pth);

    // 1. Synthesize bilingual barge-in + tool-call samples into a .duplex shard
    duplex::DuplexTimelineSynthesizer synth;

    duplex::TimedTurn s1_u1;
    s1_u1.is_user = true;
    s1_u1.start_ms = 80;
    s1_u1.end_ms = 320;
    s1_u1.audio_feat_fp16 = make_synthetic_audio(3, kAudioFeatDim, 0.8f, 11);

    duplex::TimedTurn s1_a1;
    s1_a1.is_user = false;
    s1_a1.start_ms = 400; // frame 5
    s1_a1.end_ms = 1120;
    s1_a1.tokens = {
        {42, 480, 560},
        {43, 560, 640},
        {44, 640, 720},
        {45, 720, 800},
    };

    duplex::TimedTurn s1_barge;
    s1_barge.is_user = true;
    s1_barge.start_ms = 720; // frame 9 -> <|agent_eos|> at frame 10
    s1_barge.end_ms = 1040;
    s1_barge.is_barge_in = true;
    s1_barge.barge_in_reaction_frames = 1;
    s1_barge.audio_feat_fp16 = make_synthetic_audio(4, kAudioFeatDim, 1.1f, 22);

    const auto sample_barge = synth.build_sample(
        "barge_in_ep", {s1_u1, s1_a1, s1_barge}, kAudioFeatDim, 160
    );

    duplex::TimedTurn s2_u1;
    s2_u1.is_user = true;
    s2_u1.start_ms = 80;
    s2_u1.end_ms = 240;
    s2_u1.audio_feat_fp16 = make_synthetic_audio(2, kAudioFeatDim, 0.7f, 33);

    duplex::TimedTurn s2_a1;
    s2_a1.is_user = false;
    s2_a1.start_ms = 320;
    s2_a1.end_ms = 880;
    s2_a1.tokens = {{77, 400, 480}, {78, 480, 560}, {79, 560, 640}};
    s2_a1.has_tool_call = true;
    s2_a1.tool_trigger_offset_ms = 80;
    s2_a1.tool_call_tokens = {900, 901};
    s2_a1.tool_exec_latency_ms = 160;
    s2_a1.tool_result_tokens = {950};

    const auto sample_tool = synth.build_sample(
        "tool_ep", {s2_u1, s2_a1}, kAudioFeatDim, 160
    );

    {
        duplex::DuplexShardWriter writer(shard_path);
        writer.write_sample(sample_barge);
        writer.write_sample(sample_tool);
        writer.close();
    }

    duplex::DuplexShardReader reader(shard_path);
    TEST_CHECK(reader.num_samples() == 2);
    const duplex::DuplexSample loaded_barge = reader.read_sample(0);
    const duplex::DuplexSample loaded_tool = reader.read_sample(1);
    TEST_CHECK(loaded_barge.sample_id == "barge_in_ep");
    TEST_CHECK(loaded_tool.sample_id == "tool_ep");

    // 2. End-to-end pure C++/CUDA joint training through real 2L RWKV-7 + MiSS + FrontEnd
    duplex::DuplexRwkv7TrainConfig cfg;
    cfg.base_model_path = base_pth;
    cfg.audio_feat_dim = kAudioFeatDim;
    cfg.adapter_hidden_dim = 256;
    cfg.miss_rank = 16;
    cfg.miss_alpha = 16.0f;
    cfg.lr = 3.0e-3f;
    cfg.miss_lr = 1.0e-3f;
    cfg.max_grad_norm = 10.0f;
    cfg.apply_ln0 = true;

    duplex::DuplexRwkv7Trainer trainer(cfg);
    TEST_CHECK(trainer.num_layers() == kLayers);
    TEST_CHECK(trainer.d_model() == kChannels);
    TEST_CHECK(trainer.vocab_size() == kVocab);

    float loss_first = 0.0f;
    float loss_last = 0.0f;
    constexpr int kSteps = 25;
    for (int step = 0; step < kSteps; ++step) {
        const auto m = trainer.train_step_sample(loaded_barge);
        TEST_CHECK(!m.has_nonfinite);
        TEST_CHECK(m.step_applied);
        TEST_CHECK(m.step_idx == step + 1);
        TEST_CHECK(std::isfinite(m.loss));

        if (step == 0) {
            loss_first = m.loss;
            TEST_CHECK(std::isfinite(m.w1_grad_norm) && m.w1_grad_norm > 0.0);
            TEST_CHECK(std::isfinite(m.w2_grad_norm) && m.w2_grad_norm > 0.0);
            TEST_CHECK(std::isfinite(m.fusion_grad_norm) && m.fusion_grad_norm > 0.0);
            TEST_CHECK(std::isfinite(m.emb_control_grad_norm) && m.emb_control_grad_norm > 0.0);
            TEST_CHECK(std::isfinite(m.head_control_grad_norm) && m.head_control_grad_norm > 0.0);
            TEST_CHECK(std::isfinite(m.miss_grad_norm) && m.miss_grad_norm > 0.0);
            std::printf(
                "[Step 1] loss=%.4f grad_norms: w1=%.4f w2=%.4f fusion=%.4f emb_ctrl=%.4f "
                "head_ctrl=%.4f miss=%.4f total=%.4f\n",
                m.loss, m.w1_grad_norm, m.w2_grad_norm, m.fusion_grad_norm,
                m.emb_control_grad_norm, m.head_control_grad_norm, m.miss_grad_norm,
                m.total_grad_norm
            );
        }
        loss_last = m.loss;
    }

    const float eval_orig = trainer.evaluate_sample(loaded_barge);
    std::printf("[Convergence] step1_loss=%.4f step%d_loss=%.4f eval_orig=%.4f\n",
                loss_first, kSteps, loss_last, eval_orig);
    TEST_CHECK(loss_last < loss_first * 0.5f);

    // 3. Export .pth checkpoint -> verify archive records -> reload into fresh trainer
    trainer.export_duplex_checkpoint_pth(ckpt_pth);
    {
        auto opened = llm_infer::PthArchive::open(ckpt_pth, true);
        TEST_CHECK(opened.ok());
        auto parsed = llm_infer::parse_pth_tensor_records(opened.value());
        TEST_CHECK(parsed.ok());

        std::map<std::string, llm_infer::TensorRecord> recs;
        for (const auto& r : parsed.value()) {
            recs.emplace(r.name, r);
        }
        TEST_CHECK(recs.count("duplex.audio_adapter.w1") == 1);
        TEST_CHECK(recs.at("duplex.audio_adapter.w1").shape == (std::vector<int64_t>{256, kAudioFeatDim}));
        TEST_CHECK(recs.count("duplex.audio_adapter.b1") == 1);
        TEST_CHECK(recs.count("duplex.audio_adapter.w2") == 1);
        TEST_CHECK(recs.at("duplex.audio_adapter.w2").shape == (std::vector<int64_t>{kChannels, 256}));
        TEST_CHECK(recs.count("duplex.audio_adapter.b2") == 1);
        TEST_CHECK(recs.count("duplex.fusion_scalars") == 1);
        TEST_CHECK(recs.at("duplex.fusion_scalars").shape == (std::vector<int64_t>{3}));
        TEST_CHECK(recs.count("duplex.emb_control") == 1);
        TEST_CHECK(recs.at("duplex.emb_control").shape == (std::vector<int64_t>{6, kChannels}));
        TEST_CHECK(recs.count("duplex.head_control") == 1);
        TEST_CHECK(recs.at("duplex.head_control").shape == (std::vector<int64_t>{6, kChannels}));
        TEST_CHECK(recs.count("blocks.0.att.receptance.weight.miss_D") == 1);
        TEST_CHECK(recs.at("blocks.0.att.receptance.weight.miss_D").shape == (std::vector<int64_t>{kChannels, 16}));
        TEST_CHECK(recs.count("blocks.1.ffn.key.weight.miss_D") == 1);
        TEST_CHECK(recs.at("blocks.1.ffn.key.weight.miss_D").shape == (std::vector<int64_t>{kFfn, 16}));
    }

    {
        duplex::DuplexRwkv7Trainer reloaded(cfg);
        reloaded.load_duplex_checkpoint_pth(ckpt_pth);
        const float eval_reloaded = reloaded.evaluate_sample(loaded_barge);
        std::printf("[Checkpoint] eval_orig=%.6f eval_reloaded=%.6f\n", eval_orig, eval_reloaded);
        TEST_CHECK(std::fabs(eval_reloaded - eval_orig) < 1.0e-4f);
    }

    // 4. NaN sentinel test: poison audio_feat_fp16[0] -> verify optimizer does not update
    {
        duplex::DuplexSample bad_sample = loaded_barge;
        bad_sample.audio_feat_fp16[0] = 0x7E00u; // IEEE 754 FP16 quiet NaN
        const int32_t step_before = trainer.step_count();
        const auto bad_m = trainer.train_step_sample(bad_sample);
        TEST_CHECK(bad_m.has_nonfinite);
        TEST_CHECK(!bad_m.step_applied);
        TEST_CHECK(trainer.step_count() == step_before);
        const float eval_after_nan = trainer.evaluate_sample(loaded_barge);
        TEST_CHECK(std::fabs(eval_after_nan - eval_orig) < 1.0e-5f);
        std::printf("[Pass] NaN sentinel rejected corrupted batch without mutating weights\n");
    }

    // 5. Inference round-trip test: patch control rows -> load in LightningThinkerEngine -> GPU forward
    trainer.export_patched_base_pth(patched_pth);
    {
        duplex::LightningThinkerOptions inf_opts;
        inf_opts.model_path = patched_pth;
        inf_opts.cmix_sparse = "off";
        const auto fusion = trainer.get_fusion_scalars();
        inf_opts.duplex_cfg.alpha_audio = fusion[0];
        inf_opts.duplex_cfg.beta_text = fusion[1];
        inf_opts.duplex_cfg.gamma_tool = fusion[2];
        inf_opts.duplex_cfg.keep_ln0_unfolded = true;

        auto engine = std::make_unique<duplex::LightningThinkerEngine>(inf_opts);
        TEST_CHECK(engine->d_model() == kChannels);

        cudaStream_t inf_stream = nullptr;
        TEST_CHECK(cudaStreamCreateWithFlags(&inf_stream, cudaStreamNonBlocking) == cudaSuccess);

        std::vector<__half> h_audio(kChannels);
        for (int i = 0; i < kChannels; ++i) {
            h_audio[static_cast<size_t>(i)] = __float2half(0.4f * std::cos(static_cast<float>(i) * 0.13f));
        }
        __half* d_audio = nullptr;
        TEST_CHECK(cudaMalloc(&d_audio, kChannels * sizeof(__half)) == cudaSuccess);
        TEST_CHECK(
            cudaMemcpy(d_audio, h_audio.data(), kChannels * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess
        );

        auto sess = engine->create_session("clean");
        duplex::ThinkerStepOutput out;
        engine->forward_duplex_step(
            sess,
            d_audio,
            duplex::to_id(duplex::ControlToken::kAgentBos),
            duplex::to_id(duplex::ControlToken::kToolPad),
            out,
            inf_stream
        );

        TEST_CHECK(out.d_hidden_out != nullptr);
        TEST_CHECK(out.text_token >= 0 && out.text_token < kVocab);

        std::vector<float> logits;
        engine->copy_last_text_logits_host(sess, logits);
        TEST_CHECK(logits.size() == kVocab);
        bool any_nonzero = false;
        for (float v : logits) {
            TEST_CHECK(std::isfinite(v));
            if (std::fabs(v) > 1e-6f) any_nonzero = true;
        }
        TEST_CHECK(any_nonzero);

        engine->destroy_session(sess);
        cudaFree(d_audio);
        cudaStreamDestroy(inf_stream);
        std::printf("[Pass] Patched inference round-trip valid (pred_token=%d)\n", out.text_token);
    }

    // 6. In-VRAM checkpoint overlay test (AudioAdapter + Control + Fusion + MiSS directly over base_pth)
    {
        duplex::LightningThinkerOptions base_opts;
        base_opts.model_path = base_pth;
        base_opts.cmix_sparse = "off";
        base_opts.duplex_cfg.keep_ln0_unfolded = true;
        auto base_engine = std::make_unique<duplex::LightningThinkerEngine>(base_opts);
        TEST_CHECK(!base_engine->has_duplex_checkpoint());
        TEST_CHECK(base_engine->audio_feat_dim() == 0);

        duplex::LightningThinkerOptions ov_opts = base_opts;
        ov_opts.duplex_checkpoint_path = ckpt_pth;
        auto ov_engine = std::make_unique<duplex::LightningThinkerEngine>(ov_opts);
        TEST_CHECK(ov_engine->has_duplex_checkpoint());
        TEST_CHECK(ov_engine->audio_feat_dim() == kAudioFeatDim);

        cudaStream_t st = nullptr;
        TEST_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);

        std::vector<__half> h_feat(kAudioFeatDim);
        for (int i = 0; i < kAudioFeatDim; ++i) {
            h_feat[static_cast<size_t>(i)] = __float2half(0.6f * std::sin(static_cast<float>(i) * 0.05f));
        }
        __half* d_feat = nullptr;
        __half* d_proj_emb = nullptr;
        TEST_CHECK(cudaMalloc(&d_feat, kAudioFeatDim * sizeof(__half)) == cudaSuccess);
        TEST_CHECK(cudaMalloc(&d_proj_emb, kChannels * sizeof(__half)) == cudaSuccess);
        TEST_CHECK(
            cudaMemcpy(d_feat, h_feat.data(), kAudioFeatDim * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess
        );

        ov_engine->project_audio_features_gpu(d_feat, d_proj_emb, st);

        auto s_base = base_engine->create_session("zero");
        auto s_ov = ov_engine->create_session("zero");
        duplex::ThinkerStepOutput out_base, out_ov;
        base_engine->forward_duplex_step(
            s_base, d_proj_emb,
            duplex::to_id(duplex::ControlToken::kAgentBos),
            duplex::to_id(duplex::ControlToken::kToolPad),
            out_base, st
        );
        ov_engine->forward_duplex_step(
            s_ov, d_proj_emb,
            duplex::to_id(duplex::ControlToken::kAgentBos),
            duplex::to_id(duplex::ControlToken::kToolPad),
            out_ov, st
        );

        std::vector<float> logits_base, logits_ov;
        base_engine->copy_last_text_logits_host(s_base, logits_base);
        ov_engine->copy_last_text_logits_host(s_ov, logits_ov);
        TEST_CHECK(logits_base.size() == kVocab && logits_ov.size() == kVocab);
        float max_diff = 0.0f;
        for (size_t i = 0; i < kVocab; ++i) {
            TEST_CHECK(std::isfinite(logits_ov[i]));
            max_diff = std::max(max_diff, std::fabs(logits_ov[i] - logits_base[i]));
        }
        TEST_CHECK(max_diff > 1e-3f);
        std::printf("[Pass] In-VRAM duplex checkpoint overlay verified (delta_vs_base=%.4f)\n", max_diff);

        base_engine->destroy_session(s_base);
        ov_engine->destroy_session(s_ov);
        cudaFree(d_feat);
        cudaFree(d_proj_emb);
        cudaStreamDestroy(st);
    }

    // 7. Cross-precision parity test: Trainer BF16 forward vs Overlay Inference FP16 forward
    {
        std::vector<float> train_logits;
        trainer.forward_sample_logits(loaded_barge, train_logits);
        const int T = loaded_barge.num_frames;
        TEST_CHECK(static_cast<int>(train_logits.size()) == T * kVocab);

        duplex::LightningThinkerOptions ov_opts;
        ov_opts.model_path = base_pth;
        ov_opts.duplex_checkpoint_path = ckpt_pth;
        ov_opts.cmix_sparse = "off";
        ov_opts.use_wkv32 = true;
        ov_opts.duplex_cfg.keep_ln0_unfolded = true;
        auto ov_engine = std::make_unique<duplex::LightningThinkerEngine>(ov_opts);

        cudaStream_t st = nullptr;
        TEST_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);

        __half* d_feat = nullptr;
        __half* d_proj_emb = nullptr;
        TEST_CHECK(cudaMalloc(&d_feat, static_cast<size_t>(kAudioFeatDim) * sizeof(__half)) == cudaSuccess);
        TEST_CHECK(cudaMalloc(&d_proj_emb, static_cast<size_t>(kChannels) * sizeof(__half)) == cudaSuccess);

        auto sess = ov_engine->create_session("zero");
        double min_cos_sim = 1.0;
        float worst_max_abs_err = 0.0f;
        double worst_mean_abs_err = 0.0;
        int argmax_matches = 0;

        for (int t = 0; t < T; ++t) {
            const uint16_t* frame_feat =
                loaded_barge.audio_feat_fp16.data() + static_cast<size_t>(t) * kAudioFeatDim;
            TEST_CHECK(
                cudaMemcpyAsync(
                    d_feat,
                    frame_feat,
                    static_cast<size_t>(kAudioFeatDim) * sizeof(__half),
                    cudaMemcpyHostToDevice,
                    st
                ) == cudaSuccess
            );
            ov_engine->project_audio_features_gpu(d_feat, d_proj_emb, st);

            duplex::ThinkerStepOutput out;
            ov_engine->forward_duplex_step(
                sess,
                d_proj_emb,
                loaded_barge.prev_text_tokens[static_cast<size_t>(t)],
                loaded_barge.prev_tool_tokens[static_cast<size_t>(t)],
                out,
                st
            );

            std::vector<float> inf_logits;
            ov_engine->copy_last_text_logits_host(sess, inf_logits);
            TEST_CHECK(static_cast<int>(inf_logits.size()) == kVocab);

            const float* tr = train_logits.data() + static_cast<size_t>(t) * kVocab;
            float max_abs = 0.0f;
            double sum_abs = 0.0;
            double dot = 0.0;
            double norm_tr = 0.0;
            double norm_inf = 0.0;
            int32_t tr_arg = 0;
            float tr_best = tr[0];
            for (int v = 0; v < kVocab; ++v) {
                const float a = tr[v];
                const float b = inf_logits[static_cast<size_t>(v)];
                TEST_CHECK(std::isfinite(a) && std::isfinite(b));
                if (a > tr_best) {
                    tr_best = a;
                    tr_arg = v;
                }
                const float diff = std::fabs(a - b);
                max_abs = std::max(max_abs, diff);
                sum_abs += static_cast<double>(diff);
                dot += static_cast<double>(a) * static_cast<double>(b);
                norm_tr += static_cast<double>(a) * static_cast<double>(a);
                norm_inf += static_cast<double>(b) * static_cast<double>(b);
            }
            const double cos_sim =
                (norm_tr > 0.0 && norm_inf > 0.0) ? (dot / (std::sqrt(norm_tr) * std::sqrt(norm_inf))) : 0.0;
            min_cos_sim = std::min(min_cos_sim, cos_sim);
            worst_max_abs_err = std::max(worst_max_abs_err, max_abs);
            worst_mean_abs_err = std::max(worst_mean_abs_err, sum_abs / static_cast<double>(kVocab));
            if (tr_arg == out.text_token) {
                ++argmax_matches;
            }
        }

        std::printf(
            "[CrossPrecision Parity] frames=%d min_cos_sim=%.6f worst_max_abs=%.6f worst_mean_abs=%.6f argmax_match=%d/%d\n",
            T, min_cos_sim, worst_max_abs_err, worst_mean_abs_err, argmax_matches, T
        );
        TEST_CHECK(min_cos_sim > 0.999);
        TEST_CHECK(worst_max_abs_err < 0.25f);
        TEST_CHECK(argmax_matches == T);

        ov_engine->destroy_session(sess);
        cudaFree(d_feat);
        cudaFree(d_proj_emb);
        cudaStreamDestroy(st);
    }

    std::printf("[ALL PASS] End-to-end RWKV-7 BF16 + MiSS + FrontEnd GPU trainer verified\n");
    return 0;
}
