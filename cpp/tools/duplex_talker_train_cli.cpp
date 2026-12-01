#include "duplex/dataset.hpp"
#include "duplex/talker_depth_trainer.hpp"

#include <cstdio>
#include <exception>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --talker-model <rwkv7_talker.pth> --shard <data.duplex> --out-ckpt <talker_ckpt.pth>\n"
        "          [--thinker-dim 2560] [--depth-dim 512] [--depth-ffn 1024] [--depth-layers 4]\n"
        "          [--steps 20] [--miss-rank 16] [--miss-alpha 16.0]\n"
        "          [--lr 1e-3] [--miss-lr 2e-4] [--max-grad-norm 5.0]\n",
        prog
    );
}

} // namespace

int main(int argc, char** argv) {
    duplex::TalkerDepthTrainConfig cfg;
    std::string shard_path;
    std::string out_ckpt;
    int steps = 20;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--talker-model" && i + 1 < argc) {
            cfg.talker_base_model_path = argv[++i];
        } else if (arg == "--shard" && i + 1 < argc) {
            shard_path = argv[++i];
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
        duplex::DuplexShardReader reader(shard_path);
        const size_t n_samples = reader.num_samples();
        if (n_samples == 0) {
            std::fprintf(stderr, "Shard has 0 samples: %s\n", shard_path.c_str());
            return 1;
        }
        cfg.mimi_num_codebooks = static_cast<int>(reader.mimi_num_codebooks());

        duplex::TalkerDepthTrainer trainer(cfg);
        for (int step = 0; step < steps; ++step) {
            const auto d_sample = reader.read_sample(static_cast<size_t>(step) % n_samples);
            const auto t_sample = duplex::make_talker_sample_from_duplex(d_sample, cfg.thinker_d_model);
            const auto m = trainer.train_step_sample(t_sample);
            std::printf(
                "[talker step %d/%d] sample=%s loss=%.4f valid=%d grad(proj=%.3f ac=%.3f d_in=%.3f "
                "d_l=%.3f heads=%.3f d_ce=%.3f miss=%.3f total=%.3f) clipped=%d applied=%d\n",
                step + 1, steps, t_sample.sample_id.c_str(), m.loss, m.valid_code_targets,
                m.proj_grad_norm, m.acoustic_emb_grad_norm, m.depth_in_grad_norm,
                m.depth_layers_grad_norm, m.code_heads_grad_norm, m.depth_code_emb_grad_norm,
                m.miss_grad_norm, m.total_grad_norm, m.clipped ? 1 : 0, m.step_applied ? 1 : 0
            );
            if (m.has_nonfinite) {
                std::fprintf(stderr, "[warn] step %d detected non-finite gradients; skipped.\n", step + 1);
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
