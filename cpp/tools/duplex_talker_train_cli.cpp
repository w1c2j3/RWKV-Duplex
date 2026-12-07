#include "duplex/crypto_vault.hpp"
#include "duplex/dataset.hpp"
#include "duplex/lightning_thinker_engine.hpp"
#include "duplex/talker_depth_trainer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --talker-model <rwkv7_talker.pth> --shard <s0.duplex[,s1.duplex,...]> --out-ckpt <talker_ckpt.pth>\n"
        "          [--thinker <rwkv7_thinker.pth> --thinker-ckpt <stage2_ckpt.pth>]\n"
        "          [--resume <prev_ckpt.pth>] [--eval-shard <val.duplex>] [--eval-every 20]\n"
        "          [--save-every 0] [--log-every 50] [--thinker-dim 2560] [--depth-dim 512] [--depth-ffn 1024]\n"
        "          [--depth-layers 4] [--steps 100] [--warmup-steps 10] [--min-lr-ratio 0.1]\n"
        "          [--shuffle] [--seed 42] [--miss-rank 16] [--miss-alpha 16.0]\n"
        "          [--lr 1e-3] [--miss-lr 2e-4] [--max-grad-norm 5.0]\n",
        prog
    );
}

std::vector<uint16_t> extract_thinker_hidden_for_sample(
    duplex::LightningThinkerEngine& thinker,
    duplex::ILightningThinkerEngine::SessionHandle sess,
    const duplex::DuplexSample& ds,
    __half* d_feat_buf,
    __half* d_embed_buf,
    cudaStream_t stream
) {
    const int T = static_cast<int>(ds.num_frames);
    const int F = static_cast<int>(ds.audio_feat_dim);
    const int C = thinker.d_model();
    std::vector<uint16_t> out(static_cast<size_t>(T) * static_cast<size_t>(C), 0);
    if (T <= 0) return out;

    thinker.reset_session_to_cached_prompt(sess, "zero");
    const bool has_audio = !ds.audio_feat_fp16.empty() &&
                           static_cast<int>(ds.audio_feat_fp16.size()) == T * F;
    const int32_t kSil = duplex::to_id(duplex::ControlToken::kDuplexSil);
    const int32_t kToolPad = duplex::to_id(duplex::ControlToken::kToolPad);

    for (int t = 0; t < T; ++t) {
        if (has_audio) {
            cudaMemcpyAsync(
                d_feat_buf,
                ds.audio_feat_fp16.data() + static_cast<size_t>(t) * static_cast<size_t>(F),
                static_cast<size_t>(F) * sizeof(__half),
                cudaMemcpyHostToDevice,
                stream
            );
            thinker.project_audio_features_gpu(d_feat_buf, d_embed_buf, stream);
        } else {
            cudaMemsetAsync(d_embed_buf, 0, static_cast<size_t>(C) * sizeof(__half), stream);
        }
        const int32_t prev_txt = (t < static_cast<int>(ds.prev_text_tokens.size()))
            ? ds.prev_text_tokens[static_cast<size_t>(t)]
            : kSil;
        const int32_t prev_tool = (t < static_cast<int>(ds.prev_tool_tokens.size()))
            ? ds.prev_tool_tokens[static_cast<size_t>(t)]
            : kToolPad;

        duplex::ThinkerStepOutput th_out;
        thinker.forward_duplex_step(sess, d_embed_buf, prev_txt, prev_tool, th_out, stream);
        cudaMemcpyAsync(
            out.data() + static_cast<size_t>(t) * static_cast<size_t>(C),
            th_out.d_hidden_out,
            static_cast<size_t>(C) * sizeof(__half),
            cudaMemcpyDeviceToHost,
            stream
        );
    }
    cudaStreamSynchronize(stream);
    return out;
}

std::vector<std::string> split_comma_paths(const std::string& raw) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= raw.size()) {
        size_t pos = raw.find(',', start);
        if (pos == std::string::npos) pos = raw.size();
        if (pos > start) out.push_back(raw.substr(start, pos - start));
        if (pos == raw.size()) break;
        start = pos + 1;
    }
    return out;
}

float compute_lr_mult(int step, int total_steps, int warmup_steps, float min_lr_ratio) {
    if (warmup_steps > 0 && step < warmup_steps) {
        return static_cast<float>(step + 1) / static_cast<float>(warmup_steps);
    }
    if (total_steps <= warmup_steps) return 1.0f;
    const double progress = static_cast<double>(step - warmup_steps) /
                            static_cast<double>(std::max(1, total_steps - warmup_steps));
    const double clamped = std::clamp(progress, 0.0, 1.0);
    const double cos_val = 0.5 * (1.0 + std::cos(3.14159265358979323846 * clamped));
    return static_cast<float>(min_lr_ratio + (1.0 - min_lr_ratio) * cos_val);
}

} // namespace

int main(int argc, char** argv) {
    duplex::TalkerDepthTrainConfig cfg;
    std::string thinker_path;
    std::string thinker_ckpt;
    std::string shard_path;
    std::string eval_shard_path;
    std::string resume_ckpt;
    std::string out_ckpt;
    std::string encrypt_out_pubkey;
    int key_fd = -1;
    int steps = 20;
    int warmup_steps = 0;
    int eval_every = 20;
    int save_every = 0;
    int log_every = 50;
    float min_lr_ratio = 0.1f;
    bool do_shuffle = false;
    uint32_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--talker-model" && i + 1 < argc) {
            cfg.talker_base_model_path = argv[++i];
        } else if (arg == "--thinker" && i + 1 < argc) {
            thinker_path = argv[++i];
        } else if (arg == "--thinker-ckpt" && i + 1 < argc) {
            thinker_ckpt = argv[++i];
        } else if (arg == "--shard" && i + 1 < argc) {
            shard_path = argv[++i];
        } else if (arg == "--eval-shard" && i + 1 < argc) {
            eval_shard_path = argv[++i];
        } else if (arg == "--resume" && i + 1 < argc) {
            resume_ckpt = argv[++i];
        } else if (arg == "--out-ckpt" && i + 1 < argc) {
            out_ckpt = argv[++i];
        } else if (arg == "--thinker-dim" && i + 1 < argc) {
            cfg.thinker_d_model = std::stoi(argv[++i]);
        } else if (arg == "--depth-dim" && i + 1 < argc) {
            cfg.depth_dim = std::stoi(argv[++i]);
        } else if (arg == "--depth-ffn" && i + 1 < argc) {
            cfg.depth_ffn_dim = std::stoi(argv[++i]);
        } else if (arg == "--depth-layers" && i + 1 < argc) {
            cfg.depth_layers = std::stoi(argv[++i]);
        } else if (arg == "--steps" && i + 1 < argc) {
            steps = std::stoi(argv[++i]);
        } else if (arg == "--warmup-steps" && i + 1 < argc) {
            warmup_steps = std::stoi(argv[++i]);
        } else if (arg == "--eval-every" && i + 1 < argc) {
            eval_every = std::stoi(argv[++i]);
        } else if (arg == "--save-every" && i + 1 < argc) {
            save_every = std::stoi(argv[++i]);
        } else if (arg == "--log-every" && i + 1 < argc) {
            log_every = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--min-lr-ratio" && i + 1 < argc) {
            min_lr_ratio = std::stof(argv[++i]);
        } else if (arg == "--shuffle") {
            do_shuffle = true;
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--miss-rank" && i + 1 < argc) {
            cfg.miss_rank = std::stoi(argv[++i]);
        } else if (arg == "--miss-alpha" && i + 1 < argc) {
            cfg.miss_alpha = std::stof(argv[++i]);
        } else if (arg == "--lr" && i + 1 < argc) {
            cfg.lr = std::stof(argv[++i]);
        } else if (arg == "--miss-lr" && i + 1 < argc) {
            cfg.miss_lr = std::stof(argv[++i]);
        } else if (arg == "--max-grad-norm" && i + 1 < argc) {
            cfg.max_grad_norm = std::stof(argv[++i]);
        } else if (arg == "--key-fd" && i + 1 < argc) {
            key_fd = std::stoi(argv[++i]);
        } else if (arg == "--encrypt-out-pubkey" && i + 1 < argc) {
            encrypt_out_pubkey = argv[++i];
        } else if (arg == "--acoustic-delay" && i + 1 < argc) {
            cfg.acoustic_delay = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--weighted-codebooks") {
            cfg.use_codebook_weights = true;
        } else if (arg == "--text-scale" && i + 1 < argc) {
            cfg.text_scale = std::stof(argv[++i]);
        } else if (arg == "--acoustic-scale" && i + 1 < argc) {
            cfg.acoustic_scale = std::stof(argv[++i]);
        } else if (arg == "--train-text-emb") {
            cfg.train_text_emb = true;
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (cfg.talker_base_model_path.empty() || shard_path.empty() || out_ckpt.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        duplex::KeyRing keyring;
        const duplex::KeyRing* keyring_ptr = nullptr;
        if (key_fd >= 0) {
            keyring.load_from_fd(key_fd);
            keyring_ptr = &keyring;
            std::printf("[duplex_talker_train_cli] loaded %zu encrypted shard key(s) into locked RAM (zero-disk mode)\n",
                        keyring.size());
        }

        const auto shard_paths = split_comma_paths(shard_path);
        if (shard_paths.empty()) {
            std::fprintf(stderr, "No valid shard paths provided: %s\n", shard_path.c_str());
            return 1;
        }
        std::vector<std::unique_ptr<duplex::DuplexShardReader>> readers;
        std::vector<std::pair<size_t, size_t>> sample_index;
        readers.reserve(shard_paths.size());
        for (size_t r_idx = 0; r_idx < shard_paths.size(); ++r_idx) {
            auto r = std::make_unique<duplex::DuplexShardReader>(shard_paths[r_idx], keyring_ptr);
            const size_t cnt = r->num_samples();
            for (size_t s_idx = 0; s_idx < cnt; ++s_idx) {
                sample_index.emplace_back(r_idx, s_idx);
            }
            readers.push_back(std::move(r));
        }
        const size_t n_samples = sample_index.size();
        if (n_samples == 0) {
            std::fprintf(stderr, "Shards have 0 samples: %s\n", shard_path.c_str());
            return 1;
        }
        std::printf("[duplex_talker_train_cli] loaded %zu shard(s), total train samples=%zu\n",
                    readers.size(), n_samples);
        cfg.mimi_num_codebooks = static_cast<int>(readers[0]->mimi_num_codebooks());
        const float base_lr = cfg.lr;
        const float base_miss_lr = cfg.miss_lr;

        std::unique_ptr<duplex::DuplexShardReader> eval_reader;
        if (!eval_shard_path.empty()) {
            eval_reader = std::make_unique<duplex::DuplexShardReader>(eval_shard_path, keyring_ptr);
        }

        // Optional: Pre-extract REAL Thinker d_hidden_out [T, D_thinker] for every sample,
        // then release Thinker VRAM before constructing TalkerDepthTrainer.
        std::vector<std::vector<uint16_t>> train_hidden_cache;
        std::vector<std::vector<uint16_t>> eval_hidden_cache;
        if (!thinker_path.empty()) {
            std::printf("[duplex_talker_train_cli] Extracting real Thinker hidden states (%s)...\n",
                        thinker_path.c_str());
            std::fflush(stdout);
            duplex::LightningThinkerOptions th_opts;
            th_opts.model_path = thinker_path;
            th_opts.chunk_load = true;
            th_opts.cmix_sparse = "no-fc";
            th_opts.duplex_cfg.keep_ln0_unfolded = true;
            std::unique_ptr<duplex::LightningThinkerEngine> thinker;
            if (!thinker_ckpt.empty()) {
                duplex::load_checkpoint_maybe_encrypted_zero_disk(
                    thinker_ckpt, keyring_ptr,
                    [&](const std::string& pth_path) {
                        th_opts.duplex_checkpoint_path = pth_path;
                        thinker = std::make_unique<duplex::LightningThinkerEngine>(th_opts);
                    }
                );
            } else {
                thinker = std::make_unique<duplex::LightningThinkerEngine>(th_opts);
            }
            cfg.thinker_d_model = thinker->d_model();
            auto sess = thinker->create_session("zero");

            cudaStream_t ext_stream = nullptr;
            cudaStreamCreateWithFlags(&ext_stream, cudaStreamNonBlocking);
            __half* d_feat_buf = nullptr;
            __half* d_embed_buf = nullptr;
            const int feat_dim = std::max(1, thinker->audio_feat_dim());
            cudaMalloc(&d_feat_buf, static_cast<size_t>(feat_dim) * sizeof(__half));
            cudaMalloc(&d_embed_buf, static_cast<size_t>(cfg.thinker_d_model) * sizeof(__half));

            train_hidden_cache.resize(n_samples);
            for (size_t i = 0; i < n_samples; ++i) {
                const auto [r_idx, s_idx] = sample_index[i];
                const auto ds = readers[r_idx]->read_sample(s_idx);
                train_hidden_cache[i] = extract_thinker_hidden_for_sample(
                    *thinker, sess, ds, d_feat_buf, d_embed_buf, ext_stream
                );
                if ((i + 1) % 200 == 0 || i + 1 == n_samples) {
                    std::printf("[duplex_talker_train_cli] extracted train hidden %zu/%zu\n",
                                i + 1, n_samples);
                    std::fflush(stdout);
                }
            }
            if (eval_reader && eval_reader->num_samples() > 0) {
                eval_hidden_cache.resize(eval_reader->num_samples());
                for (size_t i = 0; i < eval_reader->num_samples(); ++i) {
                    const auto ds = eval_reader->read_sample(i);
                    eval_hidden_cache[i] = extract_thinker_hidden_for_sample(
                        *thinker, sess, ds, d_feat_buf, d_embed_buf, ext_stream
                    );
                }
                std::printf("[duplex_talker_train_cli] extracted eval hidden %zu samples\n",
                            eval_hidden_cache.size());
            }

            thinker->destroy_session(sess);
            cudaFree(d_feat_buf);
            cudaFree(d_embed_buf);
            cudaStreamDestroy(ext_stream);
            thinker.reset();
            std::printf("[duplex_talker_train_cli] Released Thinker VRAM; starting Talker trainer.\n");
            std::fflush(stdout);
        }

        duplex::TalkerDepthTrainer trainer(cfg);
        if (!resume_ckpt.empty()) {
            duplex::load_checkpoint_maybe_encrypted_zero_disk(
                resume_ckpt, keyring_ptr,
                [&](const std::string& pth_path) {
                    trainer.load_talker_weights_pth(pth_path);
                }
            );
            std::printf("[duplex_talker_train_cli] resumed weights from %s\n", resume_ckpt.c_str());
        }

        auto save_talker_checkpoint = [&](const std::string& path) {
            if (!encrypt_out_pubkey.empty()) {
                duplex::export_encrypted_checkpoint_zero_disk(
                    encrypt_out_pubkey, path,
                    [&](const std::string& mem_path) {
                        trainer.export_talker_weights_pth(mem_path);
                    }
                );
            } else {
                trainer.export_talker_weights_pth(path);
            }
        };

        double best_val_loss = 1e30;
        bool saved_best = false;
        auto run_eval = [&](int step_num) {
            if (!eval_reader || eval_reader->num_samples() == 0) return;
            double sum_loss = 0.0;
            std::array<double, duplex::kMimiNumCodebooks> q_sum{};
            std::array<int64_t, duplex::kMimiNumCodebooks> q_cnt{};
            for (size_t i = 0; i < eval_reader->num_samples(); ++i) {
                auto ts = duplex::make_talker_sample_from_duplex(
                    eval_reader->read_sample(i), cfg.thinker_d_model
                );
                if (i < eval_hidden_cache.size() && !eval_hidden_cache[i].empty()) {
                    ts.thinker_hidden_fp16 = eval_hidden_cache[i];
                }
                std::array<float, duplex::kMimiNumCodebooks> ql{};
                std::array<int32_t, duplex::kMimiNumCodebooks> qc{};
                sum_loss += static_cast<double>(trainer.evaluate_sample_per_codebook(ts, ql, qc));
                for (int q = 0; q < duplex::kMimiNumCodebooks; ++q) {
                    q_sum[static_cast<size_t>(q)] += static_cast<double>(ql[static_cast<size_t>(q)]) * qc[static_cast<size_t>(q)];
                    q_cnt[static_cast<size_t>(q)] += qc[static_cast<size_t>(q)];
                }
            }
            const double avg_val = sum_loss / static_cast<double>(eval_reader->num_samples());
            auto qavg = [&](int q) { return q_cnt[q] > 0 ? (q_sum[q] / q_cnt[q]) : 0.0; };
            const double q47 = (qavg(4) + qavg(5) + qavg(6) + qavg(7)) * 0.25;
            std::printf("[talker eval step %d] val_samples=%zu avg_val_loss=%.4f (q0=%.3f q1=%.3f q2=%.3f q3=%.3f q4..7=%.3f)\n",
                        step_num, eval_reader->num_samples(), avg_val,
                        qavg(0), qavg(1), qavg(2), qavg(3), q47);
            if (step_num > 0 && avg_val < best_val_loss) {
                best_val_loss = avg_val;
                save_talker_checkpoint(out_ckpt);
                saved_best = true;
                std::printf("[duplex_talker_train_cli] NEW BEST val=%.4f at step %d -> %s\n",
                            best_val_loss, step_num, out_ckpt.c_str());
            }
            std::fflush(stdout);
        };

        std::vector<size_t> order(n_samples);
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(seed);
        if (do_shuffle) std::shuffle(order.begin(), order.end(), rng);

        run_eval(0);

        for (int step = 0; step < steps; ++step) {
            const size_t pos = static_cast<size_t>(step) % n_samples;
            if (do_shuffle && step > 0 && pos == 0) {
                std::shuffle(order.begin(), order.end(), rng);
            }
            const float mult = compute_lr_mult(step, steps, warmup_steps, min_lr_ratio);
            trainer.set_learning_rates(base_lr * mult, base_miss_lr * mult);

            const size_t orig_idx = order[pos];
            const auto [r_idx, s_idx] = sample_index[orig_idx];
            const auto d_sample = readers[r_idx]->read_sample(s_idx);
            auto t_sample = duplex::make_talker_sample_from_duplex(d_sample, cfg.thinker_d_model);
            if (orig_idx < train_hidden_cache.size() && !train_hidden_cache[orig_idx].empty()) {
                t_sample.thinker_hidden_fp16 = train_hidden_cache[orig_idx];
            }
            const auto m = trainer.train_step_sample(t_sample);
            if (step < 5 || (step + 1) % log_every == 0 || step + 1 == steps) {
                std::printf(
                    "[talker step %d/%d] sample=%s lr=%.2e loss=%.4f valid=%d "
                    "grad(proj=%.3f ac=%.3f d_in=%.3f d_l=%.3f heads=%.3f d_ce=%.3f miss=%.3f total=%.3f) "
                    "clipped=%d applied=%d\n",
                    step + 1, steps, t_sample.sample_id.c_str(), base_lr * mult, m.loss, m.valid_code_targets,
                    m.proj_grad_norm, m.acoustic_emb_grad_norm, m.depth_in_grad_norm,
                    m.depth_layers_grad_norm, m.code_heads_grad_norm, m.depth_code_emb_grad_norm,
                    m.miss_grad_norm, m.total_grad_norm, m.clipped ? 1 : 0, m.step_applied ? 1 : 0
                );
            }
            if (m.has_nonfinite) {
                std::fprintf(stderr, "[warn] step %d detected non-finite gradients; skipped.\n", step + 1);
            }
            if (eval_every > 0 && (step + 1) % eval_every == 0) {
                run_eval(step + 1);
            }
            if (!eval_reader && save_every > 0 && (step + 1) % save_every == 0 && step + 1 < steps) {
                save_talker_checkpoint(out_ckpt);
                std::printf("[duplex_talker_train_cli] periodic save at step %d -> %s\n", step + 1, out_ckpt.c_str());
            }
        }

        if (!saved_best) {
            save_talker_checkpoint(out_ckpt);
            std::printf("[duplex_talker_train_cli] saved talker weights -> %s\n", out_ckpt.c_str());
        } else {
            std::printf("[duplex_talker_train_cli] kept BEST val=%.4f checkpoint at %s\n",
                        best_val_loss, out_ckpt.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "duplex_talker_train_cli error: %s\n", e.what());
        return 1;
    }

    return 0;
}
