#include "duplex/crypto_vault.hpp"
#include "duplex/dataset.hpp"
#include "duplex/rwkv7_duplex_trainer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

// Append sample `b` after `a` (frame-wise concatenation of every per-frame stream).
void append_sample(duplex::DuplexSample& a, const duplex::DuplexSample& b) {
    a.num_frames += b.num_frames;
    a.flags = static_cast<uint16_t>(a.flags | b.flags);
    a.audio_feat_fp16.insert(a.audio_feat_fp16.end(), b.audio_feat_fp16.begin(), b.audio_feat_fp16.end());
    a.prev_text_tokens.insert(a.prev_text_tokens.end(), b.prev_text_tokens.begin(), b.prev_text_tokens.end());
    a.target_text_tokens.insert(a.target_text_tokens.end(), b.target_text_tokens.begin(), b.target_text_tokens.end());
    a.prev_tool_tokens.insert(a.prev_tool_tokens.end(), b.prev_tool_tokens.begin(), b.prev_tool_tokens.end());
    a.target_tool_tokens.insert(a.target_tool_tokens.end(), b.target_tool_tokens.begin(), b.target_tool_tokens.end());
    a.text_loss_weights.insert(a.text_loss_weights.end(), b.text_loss_weights.begin(), b.text_loss_weights.end());
    a.tool_loss_weights.insert(a.tool_loss_weights.end(), b.tool_loss_weights.begin(), b.tool_loss_weights.end());
    a.mimi_codes.insert(a.mimi_codes.end(), b.mimi_codes.begin(), b.mimi_codes.end());
}

} // namespace

int main(int argc, char** argv) {
    duplex::DuplexRwkv7TrainConfig cfg;
    std::string shard_path;
    std::string eval_shard_path;
    std::string resume_ckpt;
    std::string out_ckpt;
    std::string out_patched;
    std::string encrypt_out_pubkey;
    int key_fd = -1;
    int steps = 10;
    int warmup_steps = 0;
    int eval_every = 20;
    int save_every = 0;
    int pack_samples = 1;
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
        } else if (arg == "--pack-samples" && i + 1 < argc) {
            pack_samples = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--alpha-init" && i + 1 < argc) {
            cfg.alpha_init = std::stof(argv[++i]);
        } else if (arg == "--beta-init" && i + 1 < argc) {
            cfg.beta_init = std::stof(argv[++i]);
        } else if (arg == "--gamma-init" && i + 1 < argc) {
            cfg.gamma_init = std::stof(argv[++i]);
        } else if (arg == "--key-fd" && i + 1 < argc) {
            key_fd = std::stoi(argv[++i]);
        } else if (arg == "--encrypt-out-pubkey" && i + 1 < argc) {
            encrypt_out_pubkey = argv[++i];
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
        duplex::KeyRing keyring;
        const duplex::KeyRing* keyring_ptr = nullptr;
        if (key_fd >= 0) {
            keyring.load_from_fd(key_fd);
            keyring_ptr = &keyring;
            std::printf("[duplex_train_cli] loaded %zu encrypted shard key(s) into locked RAM (zero-disk mode)\n",
                        keyring.size());
        }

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
                    auto r = std::make_unique<duplex::DuplexShardReader>(sp, keyring_ptr);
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
            eval_reader = std::make_unique<duplex::DuplexShardReader>(eval_shard_path, keyring_ptr);
        }

        duplex::DuplexRwkv7Trainer trainer(cfg);
        if (!resume_ckpt.empty()) {
            duplex::load_checkpoint_maybe_encrypted_zero_disk(
                resume_ckpt, keyring_ptr,
                [&](const std::string& pth_path) {
                    trainer.load_duplex_checkpoint_pth(pth_path);
                }
            );
            std::printf("[duplex_train_cli] resumed weights from %s\n", resume_ckpt.c_str());
        }

        auto save_checkpoint = [&](const std::string& path) {
            if (!encrypt_out_pubkey.empty()) {
                duplex::export_encrypted_checkpoint_zero_disk(
                    encrypt_out_pubkey, path,
                    [&](const std::string& mem_path) {
                        trainer.export_duplex_checkpoint_pth(mem_path);
                    }
                );
            } else {
                trainer.export_duplex_checkpoint_pth(path);
            }
        };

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

        // Audio ablation diagnostic: does the model actually use the audio input?
        auto run_audio_ablation = [&]() {
            if (!eval_reader || eval_reader->num_samples() < 2) return;
            const size_t n = std::min<size_t>(eval_reader->num_samples(), 200);
            double l_normal = 0.0, l_zero = 0.0, l_shuf = 0.0;
            for (size_t i = 0; i < n; ++i) {
                auto s = eval_reader->read_sample(i);
                l_normal += static_cast<double>(trainer.evaluate_sample(s));
                auto sz = s;
                std::fill(sz.audio_feat_fp16.begin(), sz.audio_feat_fp16.end(), 0);
                l_zero += static_cast<double>(trainer.evaluate_sample(sz));
                auto other = eval_reader->read_sample((i + 137) % eval_reader->num_samples());
                auto ss = s;
                for (size_t k = 0; k < ss.audio_feat_fp16.size(); ++k) {
                    ss.audio_feat_fp16[k] = other.audio_feat_fp16.empty()
                        ? 0 : other.audio_feat_fp16[k % other.audio_feat_fp16.size()];
                }
                l_shuf += static_cast<double>(trainer.evaluate_sample(ss));
            }
            std::printf("[audio ablation] n=%zu normal=%.4f zero_audio=%.4f other_utterance_audio=%.4f\n",
                        n, l_normal / n, l_zero / n, l_shuf / n);
        };
        if (std::getenv("DUPLEX_AUDIO_ABLATION") != nullptr) {
            run_audio_ablation();
        }

        std::vector<size_t> order(n_samples);
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(seed);
        if (do_shuffle) std::shuffle(order.begin(), order.end(), rng);

        run_eval(0);

        size_t cursor = 0;
        for (int step = 0; step < steps; ++step) {
            const float mult = compute_lr_mult(step, steps, warmup_steps, min_lr_ratio);
            trainer.set_learning_rates(base_lr * mult, base_miss_lr * mult);

            // Sequence packing: concatenate `pack_samples` consecutive utterances into one
            // training sequence (continuous stream, like real conversation). Kernel launch
            // overhead dominates short sequences, so this multiplies samples/sec.
            duplex::DuplexSample sample;
            for (int j = 0; j < pack_samples; ++j) {
                if (cursor >= n_samples) {
                    cursor = 0;
                    if (do_shuffle) std::shuffle(order.begin(), order.end(), rng);
                }
                const auto [ridx, sidx] = sample_index[order[cursor++]];
                auto s = readers[ridx]->read_sample(sidx);
                if (j == 0) {
                    sample = std::move(s);
                } else {
                    append_sample(sample, s);
                }
            }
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
                save_checkpoint(out_ckpt);
                std::printf("[duplex_train_cli] periodic save at step %d -> %s\n", step + 1, out_ckpt.c_str());
            }
        }

        save_checkpoint(out_ckpt);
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
