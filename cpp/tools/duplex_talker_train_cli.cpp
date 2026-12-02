#include "duplex/dataset.hpp"
#include "duplex/talker_depth_trainer.hpp"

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
        "          [--resume <prev_ckpt.pth>] [--eval-shard <val.duplex>] [--eval-every 20]\n"
        "          [--save-every 0] [--log-every 50] [--thinker-dim 2560] [--depth-dim 512] [--depth-ffn 1024]\n"
        "          [--depth-layers 4] [--steps 100] [--warmup-steps 10] [--min-lr-ratio 0.1]\n"
        "          [--shuffle] [--seed 42] [--miss-rank 16] [--miss-alpha 16.0]\n"
        "          [--lr 1e-3] [--miss-lr 2e-4] [--max-grad-norm 5.0]\n",
        prog
    );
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
    std::string shard_path;
    std::string eval_shard_path;
    std::string resume_ckpt;
    std::string out_ckpt;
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
        const auto shard_paths = split_comma_paths(shard_path);
        if (shard_paths.empty()) {
            std::fprintf(stderr, "No valid shard paths provided: %s\n", shard_path.c_str());
            return 1;
        }
        std::vector<std::unique_ptr<duplex::DuplexShardReader>> readers;
        std::vector<std::pair<size_t, size_t>> sample_index;
        readers.reserve(shard_paths.size());
        for (size_t r_idx = 0; r_idx < shard_paths.size(); ++r_idx) {
            auto r = std::make_unique<duplex::DuplexShardReader>(shard_paths[r_idx]);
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
            eval_reader = std::make_unique<duplex::DuplexShardReader>(eval_shard_path);
        }

        duplex::TalkerDepthTrainer trainer(cfg);
        if (!resume_ckpt.empty()) {
            trainer.load_talker_weights_pth(resume_ckpt);
            std::printf("[duplex_talker_train_cli] resumed weights from %s\n", resume_ckpt.c_str());
        }

        auto run_eval = [&](int step_num) {
            if (!eval_reader || eval_reader->num_samples() == 0) return;
            double sum_loss = 0.0;
            for (size_t i = 0; i < eval_reader->num_samples(); ++i) {
                const auto ts = duplex::make_talker_sample_from_duplex(
                    eval_reader->read_sample(i), cfg.thinker_d_model
                );
                sum_loss += static_cast<double>(trainer.evaluate_sample(ts));
            }
            std::printf("[talker eval step %d] val_samples=%zu avg_val_loss=%.4f\n",
                        step_num, eval_reader->num_samples(),
                        sum_loss / static_cast<double>(eval_reader->num_samples()));
        };

        std::mt19937 rng(seed);
        if (do_shuffle) std::shuffle(sample_index.begin(), sample_index.end(), rng);

        run_eval(0);

        for (int step = 0; step < steps; ++step) {
            const size_t pos = static_cast<size_t>(step) % n_samples;
            if (do_shuffle && step > 0 && pos == 0) {
                std::shuffle(sample_index.begin(), sample_index.end(), rng);
            }
            const float mult = compute_lr_mult(step, steps, warmup_steps, min_lr_ratio);
            trainer.set_learning_rates(base_lr * mult, base_miss_lr * mult);

            const auto [r_idx, s_idx] = sample_index[pos];
            const auto d_sample = readers[r_idx]->read_sample(s_idx);
            const auto t_sample = duplex::make_talker_sample_from_duplex(d_sample, cfg.thinker_d_model);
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
            if (save_every > 0 && (step + 1) % save_every == 0 && step + 1 < steps) {
                trainer.export_talker_weights_pth(out_ckpt);
                std::printf("[duplex_talker_train_cli] periodic save at step %d -> %s\n", step + 1, out_ckpt.c_str());
            }
        }

        trainer.export_talker_weights_pth(out_ckpt);
        std::printf("[duplex_talker_train_cli] saved talker weights -> %s\n", out_ckpt.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "duplex_talker_train_cli error: %s\n", e.what());
        return 1;
    }

    return 0;
}
