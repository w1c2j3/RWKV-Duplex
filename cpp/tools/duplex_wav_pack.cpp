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
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct PackItem {
    std::string sample_id;
    std::string user_wav;
    std::string agent_wav;
    std::string agent_text;
};

void print_usage(const char* prog) {
    std::printf(
        "Usage:\n"
        "  Single item:\n"
        "    %s --mimi <mimi/model.safetensors> --user-wav <user.wav> --out-shard <out.duplex>\n"
        "       [--agent-wav <agent.wav>] [--agent-text <utf8_text>]\n"
        "       [--vocab src/rwkv/rwkv_vocab_v20230424.txt] [--sample-id sample_0001] [--vad-rms 0.01]\n"
        "  Batch manifest (TSV: sample_id<TAB>user_wav<TAB>agent_wav_or_dash<TAB>agent_text):\n"
        "    %s --mimi <mimi/model.safetensors> --manifest <manifest.tsv> --out-shard <out.duplex>\n"
        "       [--vocab src/rwkv/rwkv_vocab_v20230424.txt] [--vad-rms 0.01]\n",
        prog, prog
    );
}

float frame_rms(const float* pcm, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(pcm[i]) * static_cast<double>(pcm[i]);
    return static_cast<float>(std::sqrt(s / static_cast<double>(std::max<size_t>(1, n))));
}

std::vector<PackItem> load_manifest_tsv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open manifest: " + path);
    std::vector<PackItem> items;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> cols;
        size_t start = 0;
        while (true) {
            const size_t tab = line.find('\t', start);
            if (tab == std::string::npos) {
                cols.push_back(line.substr(start));
                break;
            }
            cols.push_back(line.substr(start, tab - start));
            start = tab + 1;
        }
        if (cols.size() < 2) continue;
        PackItem it;
        it.sample_id = cols[0];
        it.user_wav = cols[1];
        if (cols.size() >= 3 && cols[2] != "-") it.agent_wav = cols[2];
        if (cols.size() >= 4) it.agent_text = cols[3];
        items.push_back(std::move(it));
    }
    return items;
}

} // namespace

int main(int argc, char** argv) {
    std::string mimi_path;
    std::string manifest_path;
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
        } else if (arg == "--manifest" && i + 1 < argc) {
            manifest_path = argv[++i];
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

    if (mimi_path.empty() || out_shard.empty() || (manifest_path.empty() && user_wav_path.empty())) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        std::vector<PackItem> items;
        if (!manifest_path.empty()) {
            items = load_manifest_tsv(manifest_path);
        } else {
            items.push_back(PackItem{sample_id, user_wav_path, agent_wav_path, agent_text});
        }
        if (items.empty()) {
            std::fprintf(stderr, "No items to pack.\n");
            return 1;
        }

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

#ifdef HAVE_RWKV_LIGHTNING_CUDA
        std::unique_ptr<rwkv7_server::TrieTokenizer> tokenizer;
        if (!vocab_path.empty() && std::filesystem::exists(vocab_path)) {
            auto tok = std::make_unique<rwkv7_server::TrieTokenizer>();
            if (tok->load(vocab_path) == rwkv7_server::kTokenizerSuccess) {
                tokenizer = std::move(tok);
            }
        }
#endif

        const int32_t kSil = duplex::to_id(duplex::ControlToken::kDuplexSil);
        const int32_t kBos = duplex::to_id(duplex::ControlToken::kAgentBos);
        const int32_t kEos = duplex::to_id(duplex::ControlToken::kAgentEos);
        const int32_t kToolPad = duplex::to_id(duplex::ControlToken::kToolPad);

        duplex::DuplexShardWriter writer(
            out_shard, duplex::MimiCodec::kLatentDim, duplex::kMimiNumCodebooks
        );

        size_t total_frames = 0;
        for (const auto& item : items) {
            const auto user_wav = duplex::read_wav_file(item.user_wav, true);
            std::vector<float> user_24k = duplex::resample_linear(
                user_wav.samples.data(), user_wav.samples.size(), user_wav.sample_rate, duplex::kOutputSampleRate
            );

            std::vector<float> agent_24k;
            if (!item.agent_wav.empty()) {
                const auto agent_wav = duplex::read_wav_file(item.agent_wav, true);
                agent_24k = duplex::resample_linear(
                    agent_wav.samples.data(), agent_wav.samples.size(), agent_wav.sample_rate, duplex::kOutputSampleRate
                );
            }

            const size_t max_samples = std::max(user_24k.size(), agent_24k.size());
            const size_t num_frames = (max_samples + duplex::kOutputFrameSamples - 1) / duplex::kOutputFrameSamples;
            if (num_frames == 0) continue;
            user_24k.resize(num_frames * duplex::kOutputFrameSamples, 0.0f);
            if (!agent_24k.empty()) {
                agent_24k.resize(num_frames * duplex::kOutputFrameSamples, 0.0f);
            }

            duplex::DuplexSample sample;
            sample.sample_id = item.sample_id;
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

            std::vector<int32_t> text_ids;
#ifdef HAVE_RWKV_LIGHTNING_CUDA
            if (tokenizer && !item.agent_text.empty()) {
                for (int id : tokenizer->encode(item.agent_text)) {
                    text_ids.push_back(static_cast<int32_t>(id));
                }
            }
#endif
            if (text_ids.empty() && !item.agent_text.empty()) {
                for (unsigned char ch : item.agent_text) {
                    text_ids.push_back(static_cast<int32_t>(ch));
                }
            }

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

            writer.write_sample(sample);
            total_frames += num_frames;
        }
        writer.close();

        cudaFree(d_feat_512);
        cudaStreamDestroy(stream);

        std::printf(
            "[duplex_wav_pack] wrote %s (samples=%llu total_frames=%zu feat_dim=%d)\n",
            out_shard.c_str(), static_cast<unsigned long long>(writer.num_samples()),
            total_frames, duplex::MimiCodec::kLatentDim
        );
    } catch (const std::exception& e) {
        std::fprintf(stderr, "duplex_wav_pack error: %s\n", e.what());
        return 1;
    }

    return 0;
}
