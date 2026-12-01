#include "duplex/dataset.hpp"
#include "duplex/mimi_codec.hpp"
#include "duplex/types.hpp"
#include "duplex/wav_io.hpp"

#ifdef HAVE_RWKV_LIGHTNING_CUDA
#include "rwkv/inference/rwkv_tokenizer.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --mimi <mimi/model.safetensors> --user-wav <user.wav> --out-shard <out.duplex>\n"
        "          [--agent-wav <agent.wav>] [--agent-text <utf8_text>]\n"
        "          [--vocab src/rwkv/rwkv_vocab_v20230424.txt] [--sample-id sample_0001]\n"
        "          [--vad-rms 0.01]\n",
        prog
    );
}

float frame_rms(const float* pcm, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(pcm[i]) * static_cast<double>(pcm[i]);
    return static_cast<float>(std::sqrt(s / static_cast<double>(std::max<size_t>(1, n))));
}

} // namespace

int main(int argc, char** argv) {
    std::string mimi_path;
    std::string user_wav_path;
    std::string agent_wav_path;
    std::string agent_text;
    std::string vocab_path = "src/rwkv/rwkv_vocab_v20230424.txt";
    std::string out_shard;
    std::string sample_id = "wav_sample_0001";
    float vad_rms = 0.01f;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--mimi" && i + 1 < argc) {
            mimi_path = argv[++i];
        } else if (arg == "--user-wav" && i + 1 < argc) {
            user_wav_path = argv[++i];
        } else if (arg == "--agent-wav" && i + 1 < argc) {
            agent_wav_path = argv[++i];
        } else if (arg == "--agent-text" && i + 1 < argc) {
            agent_text = argv[++i];
        } else if (arg == "--vocab" && i + 1 < argc) {
            vocab_path = argv[++i];
        } else if (arg == "--out-shard" && i + 1 < argc) {
            out_shard = argv[++i];
        } else if (arg == "--sample-id" && i + 1 < argc) {
            sample_id = argv[++i];
        } else if (arg == "--vad-rms" && i + 1 < argc) {
            vad_rms = std::stof(argv[++i]);
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (mimi_path.empty() || user_wav_path.empty() || out_shard.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        // 1. Load & resample user and optional agent WAVs to 24 kHz mono
        const auto user_wav = duplex::read_wav_file(user_wav_path, true);
        std::vector<float> user_24k = duplex::resample_linear(
            user_wav.samples.data(), user_wav.samples.size(), user_wav.sample_rate, duplex::kOutputSampleRate
        );

        std::vector<float> agent_24k;
        if (!agent_wav_path.empty()) {
            const auto agent_wav = duplex::read_wav_file(agent_wav_path, true);
            agent_24k = duplex::resample_linear(
                agent_wav.samples.data(), agent_wav.samples.size(), agent_wav.sample_rate, duplex::kOutputSampleRate
            );
        }

        const size_t max_samples = std::max(user_24k.size(), agent_24k.size());
        const size_t num_frames = (max_samples + duplex::kOutputFrameSamples - 1) / duplex::kOutputFrameSamples;
        if (num_frames == 0) {
            std::fprintf(stderr, "Input audio has 0 frames.\n");
            return 1;
        }
        user_24k.resize(num_frames * duplex::kOutputFrameSamples, 0.0f);
        if (!agent_24k.empty()) {
            agent_24k.resize(num_frames * duplex::kOutputFrameSamples, 0.0f);
        }

        // 2. Encode user 12.5 Hz 512-dim Mimi features and optional agent 8-RVQ Mimi codes
        duplex::MimiCodec codec(mimi_path);
        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            throw std::runtime_error("cudaStreamCreateWithFlags failed");
        }
        __half* d_feat_512 = nullptr;
        if (cudaMalloc(&d_feat_512, duplex::MimiCodec::kLatentDim * sizeof(__half)) != cudaSuccess) {
            cudaStreamDestroy(stream);
            throw std::runtime_error("cudaMalloc d_feat_512 failed");
        }

        duplex::DuplexSample sample;
        sample.sample_id = sample_id;
        sample.num_frames = static_cast<uint32_t>(num_frames);
        sample.audio_feat_dim = duplex::MimiCodec::kLatentDim;
        sample.mimi_num_codebooks = duplex::kMimiNumCodebooks;
        sample.flags = duplex::kFlagHasAudioFeat;
        sample.audio_feat_fp16.resize(num_frames * duplex::MimiCodec::kLatentDim, 0);

        std::vector<bool> user_active(num_frames, false);
        codec.reset_encoder();
        for (size_t f = 0; f < num_frames; ++f) {
            const float* frame_ptr = user_24k.data() + f * duplex::kOutputFrameSamples;
            user_active[f] = frame_rms(frame_ptr, duplex::kOutputFrameSamples) >= vad_rms;
            codec.encode_frame_24k(frame_ptr, d_feat_512, nullptr, stream);
            if (cudaMemcpyAsync(
                    sample.audio_feat_fp16.data() + f * duplex::MimiCodec::kLatentDim,
                    d_feat_512,
                    duplex::MimiCodec::kLatentDim * sizeof(__half),
                    cudaMemcpyDeviceToHost,
                    stream
                ) != cudaSuccess) {
                throw std::runtime_error("D2H copy audio_feat_fp16 failed");
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            throw std::runtime_error("cudaStreamSynchronize failed");
        }

        std::vector<bool> agent_active(num_frames, false);
        if (!agent_24k.empty()) {
            sample.flags |= duplex::kFlagHasMimiCodes;
            sample.mimi_codes.assign(num_frames * duplex::kMimiNumCodebooks, -1);
            codec.reset_encoder();
            for (size_t f = 0; f < num_frames; ++f) {
                const float* frame_ptr = agent_24k.data() + f * duplex::kOutputFrameSamples;
                const bool active = frame_rms(frame_ptr, duplex::kOutputFrameSamples) >= vad_rms;
                agent_active[f] = active;
                std::array<int32_t, duplex::kMimiNumCodebooks> codes{};
                codec.encode_frame_24k(frame_ptr, nullptr, &codes, stream);
                if (active) {
                    for (int q = 0; q < duplex::kMimiNumCodebooks; ++q) {
                        sample.mimi_codes[f * duplex::kMimiNumCodebooks + q] =
                            static_cast<int16_t>(codes[static_cast<size_t>(q)]);
                    }
                }
            }
        }

        cudaFree(d_feat_512);
        cudaStreamDestroy(stream);

        // 3. Build frame-locked 12.5 Hz text & control token trajectories
        std::vector<int32_t> text_ids;
#ifdef HAVE_RWKV_LIGHTNING_CUDA
        if (!agent_text.empty() && !vocab_path.empty() && std::filesystem::exists(vocab_path)) {
            rwkv7_server::TrieTokenizer tok;
            if (tok.load(vocab_path) == rwkv7_server::kTokenizerSuccess) {
                for (int id : tok.encode(agent_text)) {
                    text_ids.push_back(static_cast<int32_t>(id));
                }
            }
        }
#endif
        if (text_ids.empty() && !agent_text.empty()) {
            for (unsigned char ch : agent_text) {
                text_ids.push_back(static_cast<int32_t>(ch));
            }
        }

        const int32_t kSil = duplex::to_id(duplex::ControlToken::kDuplexSil);
        const int32_t kBos = duplex::to_id(duplex::ControlToken::kAgentBos);
        const int32_t kEos = duplex::to_id(duplex::ControlToken::kAgentEos);
        const int32_t kToolPad = duplex::to_id(duplex::ControlToken::kToolPad);

        sample.prev_text_tokens.assign(num_frames, kSil);
        sample.target_text_tokens.assign(num_frames, kSil);
        sample.prev_tool_tokens.assign(num_frames, kToolPad);
        sample.target_tool_tokens.assign(num_frames, kToolPad);
        sample.text_loss_weights.assign(num_frames, 0.25f);
        sample.tool_loss_weights.assign(num_frames, 0.0f);

        size_t first_agent = num_frames;
        size_t last_agent = 0;
        for (size_t f = 0; f < num_frames; ++f) {
            if (agent_active[f]) {
                if (first_agent == num_frames) first_agent = f;
                last_agent = f;
            }
        }
        if (first_agent == num_frames && !text_ids.empty()) {
            // Place agent text right after user speech ends (or halfway if continuous)
            size_t last_user = 0;
            for (size_t f = 0; f < num_frames; ++f) {
                if (user_active[f]) last_user = f;
            }
            first_agent = std::min(num_frames - 1, last_user + 1);
            last_agent = std::min(num_frames - 1, first_agent + text_ids.size() + 1);
        }

        if (first_agent < num_frames) {
            sample.target_text_tokens[first_agent] = kBos;
            sample.text_loss_weights[first_agent] = 2.0f;
            size_t tok_idx = 0;
            for (size_t f = first_agent + 1; f < num_frames && tok_idx < text_ids.size(); ++f) {
                if (user_active[f] && agent_active[f]) {
                    sample.target_text_tokens[f] = kEos;
                    sample.text_loss_weights[f] = 4.0f;
                    sample.flags |= duplex::kFlagBargeIn;
                    break;
                }
                sample.target_text_tokens[f] = text_ids[tok_idx++];
                sample.text_loss_weights[f] = 1.0f;
            }
            const size_t eos_f = std::min(num_frames - 1, std::max(last_agent, first_agent + tok_idx + 1));
            if (sample.target_text_tokens[eos_f] == kSil) {
                sample.target_text_tokens[eos_f] = kEos;
                sample.text_loss_weights[eos_f] = 2.0f;
            }
        }

        for (size_t f = 1; f < num_frames; ++f) {
            sample.prev_text_tokens[f] = sample.target_text_tokens[f - 1];
        }

        duplex::DuplexShardWriter writer(
            out_shard, duplex::MimiCodec::kLatentDim, duplex::kMimiNumCodebooks
        );
        writer.write_sample(sample);
        writer.close();

        std::printf(
            "[duplex_wav_pack] wrote %s (sample=%s frames=%zu feat_dim=%u text_toks=%zu has_mimi_codes=%d)\n",
            out_shard.c_str(), sample.sample_id.c_str(), num_frames, sample.audio_feat_dim,
            text_ids.size(), (sample.flags & duplex::kFlagHasMimiCodes) ? 1 : 0
        );
    } catch (const std::exception& e) {
        std::fprintf(stderr, "duplex_wav_pack error: %s\n", e.what());
        return 1;
    }

    return 0;
}
