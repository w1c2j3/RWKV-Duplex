#include "duplex/dataset.hpp"
#include "duplex/rwkv7_duplex_trainer.hpp"

#include <cstdio>
#include <exception>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --base-model <rwkv7.pth> --shard <data.duplex> --out-ckpt <ckpt.pth>\n"
        "          [--out-patched <patched_base.pth>] [--steps 10] [--miss-rank 16]\n"
        "          [--miss-alpha 16.0] [--adapter-hidden 2048] [--lr 3e-4]\n"
        "          [--miss-lr 1e-4] [--max-grad-norm 1.0]\n",
        prog
    );
}

} // namespace

int main(int argc, char** argv) {
    duplex::DuplexRwkv7TrainConfig cfg;
    std::string shard_path;
    std::string out_ckpt;
    std::string out_patched;
    int steps = 10;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--base-model" && i + 1 < argc) {
            cfg.base_model_path = argv[++i];
        } else if (arg == "--shard" && i + 1 < argc) {
            shard_path = argv[++i];
        } else if (arg == "--out-ckpt" && i + 1 < argc) {
            out_ckpt = argv[++i];
        } else if (arg == "--out-patched" && i + 1 < argc) {
            out_patched = argv[++i];
        } else if (arg == "--steps" && i + 1 < argc) {
            steps = std::stoi(argv[++i]);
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
        duplex::DuplexShardReader reader(shard_path);
        const size_t n_samples = reader.num_samples();
        if (n_samples == 0) {
            std::fprintf(stderr, "Shard has 0 samples: %s\n", shard_path.c_str());
            return 1;
        }
        cfg.audio_feat_dim = static_cast<int>(reader.audio_feat_dim());

        duplex::DuplexRwkv7Trainer trainer(cfg);
        for (int step = 0; step < steps; ++step) {
            const auto sample = reader.read_sample(static_cast<size_t>(step) % n_samples);
            const auto m = trainer.train_step_sample(sample);
            std::printf(
                "[step %d/%d] sample=%s loss=%.4f grad(w1=%.3f w2=%.3f fusion=%.3f "
                "emb=%.3f head=%.3f miss=%.3f total=%.3f) clipped=%d applied=%d\n",
                step + 1,
                steps,
                sample.sample_id.c_str(),
                m.loss,
                m.w1_grad_norm,
                m.w2_grad_norm,
                m.fusion_grad_norm,
                m.emb_control_grad_norm,
                m.head_control_grad_norm,
                m.miss_grad_norm,
                m.total_grad_norm,
                m.clipped ? 1 : 0,
                m.step_applied ? 1 : 0
            );
            if (m.has_nonfinite) {
                std::fprintf(stderr, "[warn] step %d detected non-finite gradients; skipped update.\n", step + 1);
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
