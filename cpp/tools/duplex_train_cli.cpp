#include "duplex/dataset.hpp"
#include "duplex/rwkv7_duplex_trainer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --base-model <rwkv7.pth> --shard <train.duplex> --out-ckpt <ckpt.pth>\n"
        "          [--resume <prev_ckpt.pth>] [--eval-shard <val.duplex>] [--eval-every 20]\n"
        "          [--save-every 0] [--out-patched <patched_base.pth>]\n"
        "          [--steps 100] [--warmup-steps 10] [--min-lr-ratio 0.1]\n"
        "          [--shuffle] [--seed 42] [--miss-rank 16] [--miss-alpha 16.0]\n"
        "          [--adapter-hidden 2048] [--lr 3e-4] [--miss-lr 1e-4] [--max-grad-norm 5.0]\n",
        prog
    );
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
    duplex::DuplexRwkv7TrainConfig cfg;
    std::string shard_path;
    std::string eval_shard_path;
    std::string resume_ckpt;
    std::string out_ckpt;
    std::string out_patched;
    int steps = 10;
    int warmup_steps = 0;
    int eval_every = 20;
    int save_every = 0;
    float min_lr_ratio = 0.1f;
    bool do_shuffle = false;
    uint32_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--base-model" && i + 1 < argc) {
            cfg.base_model_path = argv[++i];
        } else if (arg == "--shard" && i + 1 < argc) {
            shard_path = argv[++i];
        } else if (arg == "--eval-shard" && i + 1 < argc) {
            eval_shard_path = argv[++i];
        } else if (arg == "--resume" && i + 1 < argc) {
            resume_ckpt = argv[++i];
        } else if (arg == "--out-ckpt" && i + 1 < argc) {
            out_ckpt = argv[++i];
        } else if (arg == "--out-patched" && i + 1 < argc) {
            out_patched = argv[++i];
        } else if (arg == "--steps" && i + 1 < argc) {
            steps = std::stoi(argv[++i]);
        } else if (arg == "--warmup-steps" && i + 1 < argc) {
            warmup_steps = std::stoi(argv[++i]);
        } else if (arg == "--eval-every" && i + 1 < argc) {
            eval_every = std::stoi(argv[++i]);
        } else if (arg == "--save-every" && i + 1 < argc) {
            save_every = std::stoi(argv[++i]);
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
        } else if (arg == "--adapter-hidden" && i + 1 < argc) {
            cfg.adapter_hidden_dim = std::stoi(argv[++i]);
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

    if (cfg.base_model_path.empty() || shard_path.empty() || out_ckpt.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        std::vector<std::unique_ptr<duplex::DuplexShardReader>> readers;
        std::vector<std::pair<size_t, size_t>> sample_index; // (reader_idx, local_sample_idx)
        {
            size_t start = 0;
            while (start <= shard_path.size()) {
                const size_t comma = shard_path.find(',', start);
                const std::string sp = (comma == std::string::npos)
                    ? shard_path.substr(start)
                    : shard_path.substr(start, comma - start);
                if (!sp.empty()) {
                    auto r = std::make_unique<duplex::DuplexShardReader>(sp);
                    const size_t ridx = readers.size();
                    for (size_t k = 0; k < r->num_samples(); ++k) {
                        sample_index.emplace_back(ridx, k);
                    }
                    readers.push_back(std::move(r));
                }
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
        const size_t n_samples = sample_index.size();
        if (n_samples == 0 || readers.empty()) {
            std::fprintf(stderr, "Shard(s) have 0 samples: %s\n", shard_path.c_str());
            return 1;
        }
        cfg.audio_feat_dim = static_cast<int>(readers[0]->audio_feat_dim());
        std::printf("[duplex_train_cli] loaded %zu shard(s), total train samples=%zu\n",
                    readers.size(), n_samples);
        const float base_lr = cfg.lr;
        const float base_miss_lr = cfg.miss_lr;

        std::unique_ptr<duplex::DuplexShardReader> eval_reader;
        if (!eval_shard_path.empty()) {
            eval_reader = std::make_unique<duplex::DuplexShardReader>(eval_shard_path);
        }

        duplex::DuplexRwkv7Trainer trainer(cfg);
        if (!resume_ckpt.empty()) {
            trainer.load_duplex_checkpoint_pth(resume_ckpt);
            std::printf("[duplex_train_cli] resumed weights from %s\n", resume_ckpt.c_str());
        }

        auto run_eval = [&](int step_num) {
            if (!eval_reader || eval_reader->num_samples() == 0) return;
            double sum_loss = 0.0;
            for (size_t i = 0; i < eval_reader->num_samples(); ++i) {
                sum_loss += static_cast<double>(trainer.evaluate_sample(eval_reader->read_sample(i)));
            }
            const double avg_val = sum_loss / static_cast<double>(eval_reader->num_samples());
            std::printf("[eval step %d] val_samples=%zu avg_val_loss=%.4f\n",
                        step_num, eval_reader->num_samples(), avg_val);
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

            const auto [ridx, sidx] = sample_index[order[pos]];
            const auto sample = readers[ridx]->read_sample(sidx);
            const auto m = trainer.train_step_sample(sample);
            if (step < 5 || (step + 1) % 100 == 0 || step + 1 == steps) {
                std::printf(
                    "[step %d/%d] sample=%s lr=%.2e loss=%.4f grad(w1=%.2f w2=%.2f fusion=%.3f "
                    "emb=%.2f head=%.2f miss=%.2f total=%.2f) clipped=%d applied=%d\n",
                    step + 1, steps, sample.sample_id.c_str(), base_lr * mult, m.loss,
                    m.w1_grad_norm, m.w2_grad_norm, m.fusion_grad_norm,
                    m.emb_control_grad_norm, m.head_control_grad_norm, m.miss_grad_norm,
                    m.total_grad_norm, m.clipped ? 1 : 0, m.step_applied ? 1 : 0
                );
            }
            if (m.has_nonfinite) {
                std::fprintf(stderr, "[warn] step %d detected non-finite gradients; skipped update.\n", step + 1);
            }
            if (eval_every > 0 && (step + 1) % eval_every == 0) {
                run_eval(step + 1);
            }
            if (save_every > 0 && (step + 1) % save_every == 0 && step + 1 < steps) {
                trainer.export_duplex_checkpoint_pth(out_ckpt);
                std::printf("[duplex_train_cli] periodic save at step %d -> %s\n", step + 1, out_ckpt.c_str());
            }
        }

        trainer.export_duplex_checkpoint_pth(out_ckpt);
        std::printf("[duplex_train_cli] saved duplex checkpoint -> %s\n", out_ckpt.c_str());
        if (!out_patched.empty()) {
            trainer.export_patched_base_pth(out_patched);
            std::printf("[duplex_train_cli] saved patched base model -> %s\n", out_patched.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "duplex_train_cli error: %s\n", e.what());
        return 1;
    }

    return 0;
}
