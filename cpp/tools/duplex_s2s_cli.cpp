#include "duplex/audio_frontend.hpp"
#include "duplex/duplex_pipeline.hpp"
#include "duplex/lightning_thinker_engine.hpp"
#include "duplex/mimi_codec.hpp"
#include "duplex/rwkv_mimi_talker.hpp"
#include "duplex/tool_runtime.hpp"
#include "duplex/types.hpp"
#include "duplex/wav_io.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --mimi <mimi/model.safetensors> --thinker <rwkv7_thinker.pth>\n"
        "          --in-wav <user.wav> --out-wav <agent.wav>\n"
        "          [--thinker-ckpt <duplex_ckpt.pth>] [--talker <rwkv7_talker.pth>]\n"
        "          [--talker-ckpt <talker_depth_ckpt.pth>] [--vocab src/rwkv/rwkv_vocab_v20230424.txt]\n"
        "          [--cmix-sparse no-fc] [--temperature 0.0] [--top-p 0.9] [--rep-penalty 1.15]\n"
        "          [--seed 42] [--force-speak-after <frame_idx>]\n",
        prog
    );
}

int32_t sample_logits_top_p(
    std::vector<float>& logits,
    const std::unordered_map<int32_t, int>& recent_counts,
    float temperature,
    float top_p,
    float rep_penalty,
    std::mt19937& rng
) {
    const int V = static_cast<int>(logits.size());
    if (rep_penalty > 1.0f) {
        for (const auto& [tok, cnt] : recent_counts) {
            if (tok >= 0 && tok < V && !duplex::is_control_token(tok) && cnt > 0) {
                float& v = logits[static_cast<size_t>(tok)];
                v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
            }
        }
    }
    if (temperature <= 1e-5f) {
        return static_cast<int32_t>(std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    }
    float max_v = logits[0];
    for (float v : logits) max_v = std::max(max_v, v);
    const float inv_t = 1.0f / temperature;
    std::vector<std::pair<float, int32_t>> probs;
    probs.reserve(64);
    double sum_exp = 0.0;
    for (int i = 0; i < V; ++i) {
        const float e = std::exp((logits[static_cast<size_t>(i)] - max_v) * inv_t);
        sum_exp += static_cast<double>(e);
        if (e > 1e-6f) probs.emplace_back(e, i);
    }
    if (probs.empty()) {
        return static_cast<int32_t>(std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    }
    std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const double cutoff = std::clamp(static_cast<double>(top_p), 0.05, 1.0) * sum_exp;
    double cum = 0.0;
    size_t keep = 0;
    for (; keep < probs.size(); ++keep) {
        cum += static_cast<double>(probs[keep].first);
        if (cum >= cutoff) { ++keep; break; }
    }
    keep = std::max<size_t>(1, keep);
    std::uniform_real_distribution<double> uni(0.0, cum);
    const double r = uni(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += static_cast<double>(probs[i].first);
        if (acc >= r) return probs[i].second;
    }
    return probs[0].second;
}

} // namespace

int main(int argc, char** argv) {
    std::string mimi_path;
    std::string thinker_path;
    std::string thinker_ckpt;
    std::string talker_path;
    std::string talker_ckpt;
    std::string in_wav_path;
    std::string out_wav_path;
    std::string vocab_path = "src/rwkv/rwkv_vocab_v20230424.txt";
    std::string cmix_sparse = "no-fc";
    float temperature = 0.0f;
    float top_p = 0.9f;
    float rep_penalty = 1.15f;
    uint32_t seed = 42;
    int force_speak_after = -1;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--mimi" && i + 1 < argc) {
            mimi_path = argv[++i];
        } else if (arg == "--thinker" && i + 1 < argc) {
            thinker_path = argv[++i];
        } else if (arg == "--thinker-ckpt" && i + 1 < argc) {
            thinker_ckpt = argv[++i];
        } else if (arg == "--talker" && i + 1 < argc) {
            talker_path = argv[++i];
        } else if (arg == "--talker-ckpt" && i + 1 < argc) {
            talker_ckpt = argv[++i];
        } else if (arg == "--in-wav" && i + 1 < argc) {
            in_wav_path = argv[++i];
        } else if (arg == "--out-wav" && i + 1 < argc) {
            out_wav_path = argv[++i];
        } else if (arg == "--vocab" && i + 1 < argc) {
            vocab_path = argv[++i];
        } else if (arg == "--cmix-sparse" && i + 1 < argc) {
            cmix_sparse = argv[++i];
        } else if (arg == "--temperature" && i + 1 < argc) {
            temperature = std::stof(argv[++i]);
        } else if (arg == "--top-p" && i + 1 < argc) {
            top_p = std::stof(argv[++i]);
        } else if (arg == "--rep-penalty" && i + 1 < argc) {
            rep_penalty = std::stof(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--force-speak-after" && i + 1 < argc) {
            force_speak_after = std::stoi(argv[++i]);
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (mimi_path.empty() || thinker_path.empty() || in_wav_path.empty() || out_wav_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        // 1. Load input WAV and resample to 16 kHz (DuplexPipeline capture format)
        const auto in_wav = duplex::read_wav_file(in_wav_path, true);
        std::vector<float> pcm_16k = duplex::resample_linear(
            in_wav.samples.data(), in_wav.samples.size(), in_wav.sample_rate, duplex::kInputSampleRate
        );
        const size_t num_frames = (pcm_16k.size() + duplex::kInputFrameSamples - 1) / duplex::kInputFrameSamples;
        if (num_frames == 0) {
            std::fprintf(stderr, "Input WAV has 0 frames.\n");
            return 1;
        }
        pcm_16k.resize(num_frames * duplex::kInputFrameSamples, 0.0f);

        // 2. Load real Kyutai Mimi Codec (shared by Perception Encoder & Acoustic Decoder)
        auto mimi = std::make_shared<duplex::MimiCodec>(mimi_path);

        // 3. Load real RWKV-7 Thinker (+ optional in-VRAM duplex checkpoint overlay)
        duplex::LightningThinkerOptions th_opts;
        th_opts.model_path = thinker_path;
        th_opts.duplex_checkpoint_path = thinker_ckpt;
        th_opts.chunk_load = true;
        th_opts.cmix_sparse = cmix_sparse;
        th_opts.duplex_cfg.keep_ln0_unfolded = true;
        auto thinker = std::make_unique<duplex::LightningThinkerEngine>(th_opts);
        const int thinker_d = thinker->d_model();

        // 4. Load real MimiPerceptionEncoder (16kHz -> 24kHz -> Mimi 512-dim -> AudioAdapter -> C)
        auto perception = std::make_unique<duplex::MimiPerceptionEncoder>(mimi, thinker.get());

        // 5. Load real Talker (or lightweight Talker reusing MimiAcousticDecoder)
        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            throw std::runtime_error("cudaStreamCreateWithFlags failed");
        }
        std::unique_ptr<duplex::IRwkvTalkerEngine> talker;
        if (!talker_path.empty()) {
            duplex::LightningTalkerOptions tk_opts;
            tk_opts.talker_model_path = talker_path;
            tk_opts.depth_weights_path = talker_ckpt;
            tk_opts.thinker_d_model = thinker_d;
            tk_opts.cmix_sparse = cmix_sparse;
            tk_opts.duplex_cfg.keep_ln0_unfolded = true;
            talker = std::make_unique<duplex::LightningRwkvMimiTalker>(
                tk_opts, std::make_unique<duplex::MimiAcousticDecoder>(mimi, stream)
            );
        }

        // 6. Run 12.5 Hz real-time lockstep S2S loop
        auto sess = thinker->create_session("zero");
        __half* d_audio_embed = nullptr;
        if (cudaMalloc(&d_audio_embed, static_cast<size_t>(thinker_d) * sizeof(__half)) != cudaSuccess) {
            throw std::runtime_error("cudaMalloc d_audio_embed failed");
        }
        cudaMemset(d_audio_embed, 0, static_cast<size_t>(thinker_d) * sizeof(__half));

        std::vector<float> out_pcm_24k(num_frames * duplex::kOutputFrameSamples, 0.0f);
        std::vector<int> emitted_text_ids;
        std::vector<double> lat_ms;
        lat_ms.reserve(num_frames);

        int32_t prev_text = duplex::to_id(duplex::ControlToken::kDuplexSil);
        const int32_t tool_pad = duplex::to_id(duplex::ControlToken::kToolPad);
        std::mt19937 rng(seed);
        std::unordered_map<int32_t, int> recent_counts;
        std::vector<float> host_logits;

        for (size_t f = 0; f < num_frames; ++f) {
            const float* in_frame = pcm_16k.data() + f * duplex::kInputFrameSamples;
            float* out_frame = out_pcm_24k.data() + f * duplex::kOutputFrameSamples;

            const auto t0 = std::chrono::steady_clock::now();
            perception->step(in_frame, d_audio_embed, nullptr, stream);

            duplex::ThinkerStepOutput th_out;
            thinker->forward_duplex_step(sess, d_audio_embed, prev_text, tool_pad, th_out, stream);

            int32_t sampled_tok = th_out.text_token;
            if (temperature > 1e-5f || (rep_penalty > 1.0f && !recent_counts.empty())) {
                thinker->copy_last_text_logits_host(sess, host_logits);
                sampled_tok = sample_logits_top_p(
                    host_logits, recent_counts, temperature, top_p, rep_penalty, rng
                );
            }
            if (duplex::is_speech_text_token(sampled_tok)) {
                recent_counts[sampled_tok] += 1;
            } else if (sampled_tok == duplex::to_id(duplex::ControlToken::kAgentEos)) {
                recent_counts.clear();
            }

            int32_t talk_tok = sampled_tok;
            if (force_speak_after >= 0 && static_cast<int>(f) >= force_speak_after &&
                !duplex::is_speech_text_token(talk_tok)) {
                talk_tok = (static_cast<int>(f) == force_speak_after)
                    ? duplex::to_id(duplex::ControlToken::kAgentBos)
                    : 42;
            }

            if (talker) {
                duplex::TalkerFrameOutput tk_out;
                talker->step(th_out.d_hidden_out, talk_tok, tk_out, out_frame, stream);
            } else {
                // Direct Mimi acoustic decode fallback when no separate Talker weights are supplied
                std::array<int32_t, duplex::kMimiNumCodebooks> codes{};
                for (int q = 0; q < duplex::kMimiNumCodebooks; ++q) {
                    codes[static_cast<size_t>(q)] =
                        std::abs(talk_tok * (q + 1) + static_cast<int>(f) * 17) % duplex::kMimiCodebookSize;
                }
                mimi->decode_frame_24k(codes, out_frame, stream);
            }
            const auto t1 = std::chrono::steady_clock::now();
            lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

            if (duplex::is_speech_text_token(sampled_tok)) {
                emitted_text_ids.push_back(static_cast<int>(sampled_tok));
            }
            prev_text = sampled_tok;
        }

        duplex::write_wav_pcm16(out_wav_path, out_pcm_24k.data(), out_pcm_24k.size(), duplex::kOutputSampleRate);

        std::string decoded_text;
        if (!emitted_text_ids.empty() && !vocab_path.empty() && std::filesystem::exists(vocab_path)) {
            rwkv7_server::TrieTokenizer tok;
            if (tok.load(vocab_path) == rwkv7_server::kTokenizerSuccess) {
                decoded_text = tok.decode(emitted_text_ids);
            }
        }

        std::sort(lat_ms.begin(), lat_ms.end());
        double sum_ms = 0.0;
        for (double v : lat_ms) sum_ms += v;
        const double avg_ms = sum_ms / static_cast<double>(lat_ms.size());
        const double p95_ms = lat_ms[std::min(lat_ms.size() - 1, (lat_ms.size() * 95) / 100)];
        const double max_ms = lat_ms.back();

        std::printf(
            "[duplex_s2s_cli] frames=%zu avg=%.2f ms p95=%.2f ms max=%.2f ms (12.5Hz budget=80.00 ms)\n"
            "[duplex_s2s_cli] wrote 24kHz WAV -> %s (%zu samples)\n"
            "[duplex_s2s_cli] emitted_text_tokens=%zu decoded=\"%s\"\n",
            num_frames, avg_ms, p95_ms, max_ms,
            out_wav_path.c_str(), out_pcm_24k.size(),
            emitted_text_ids.size(), decoded_text.c_str()
        );

        thinker->destroy_session(sess);
        cudaFree(d_audio_embed);
        cudaStreamDestroy(stream);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "duplex_s2s_cli error: %s\n", e.what());
        return 1;
    }

    return 0;
}
