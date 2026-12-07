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
#include <cctype>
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

struct AlignedWord {
    std::string word;
    double start_s = 0.0;
    double end_s = 0.0;
    std::string speaker;
};

struct AsrPackItem {
    std::string sample_id;
    std::string audio_wav;
    std::string transcript;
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
        "       [--vocab src/rwkv/rwkv_vocab_v20230424.txt] [--vad-rms 0.01]\n"
        "  Stage-1 ASR Alignment Manifest (TSV: sample_id<TAB>audio_wav<TAB>transcript_utf8):\n"
        "    %s --mimi <mimi/model.safetensors> --asr-manifest <asr.tsv> --out-shard <out.duplex>\n"
        "       [--vocab src/rwkv/rwkv_vocab_v20230424.txt] [--max-frames 512]\n"
        "  Kyutai Stereo Full-Duplex Directory (data_stereo/*.wav + *.json word timestamps):\n"
        "    %s --mimi <mimi/model.safetensors> --stereo-dir <dir> --out-shard <out.duplex>\n"
        "       [--vocab src/rwkv/rwkv_vocab_v20230424.txt] [--window-frames 128]\n"
        "       [--start-index 0] [--max-files 250] [--vad-rms 0.008]\n",
        prog, prog, prog, prog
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

std::vector<AsrPackItem> load_asr_manifest_tsv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open asr manifest: " + path);
    std::vector<AsrPackItem> items;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const size_t t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        const size_t t2 = line.find('\t', t1 + 1);
        if (t2 == std::string::npos) continue;
        AsrPackItem it;
        it.sample_id = line.substr(0, t1);
        it.audio_wav = line.substr(t1 + 1, t2 - t1 - 1);
        it.transcript = line.substr(t2 + 1);
        if (!it.sample_id.empty() && !it.audio_wav.empty() && !it.transcript.empty()) {
            items.push_back(std::move(it));
        }
    }
    return items;
}

// Parse Kyutai DailyTalkContiguous JSON: {"alignments": [["word", [t0, t1], "SPEAKER_MAIN"], ...]}
std::vector<AlignedWord> parse_alignments_json(const std::string& json_path) {
    std::ifstream f(json_path);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();

    auto skip_ws = [&](size_t& i) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    };
    auto parse_str = [&](size_t& i) -> std::string {
        skip_ws(i);
        if (i >= s.size() || s[i] != '"') return {};
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                const char c = s[i++];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else out.push_back(c);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i < s.size() && s[i] == '"') ++i;
        return out;
    };
    auto parse_num = [&](size_t& i) -> double {
        skip_ws(i);
        size_t j = i;
        while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) ||
                                s[j] == '.' || s[j] == '-' || s[j] == '+' || s[j] == 'e' || s[j] == 'E')) {
            ++j;
        }
        if (j == i) return 0.0;
        const double v = std::stod(s.substr(i, j - i));
        i = j;
        return v;
    };

    std::vector<AlignedWord> out;
    size_t pos = s.find("\"alignments\"");
    if (pos == std::string::npos) return out;
    pos = s.find('[', pos);
    if (pos == std::string::npos) return out;
    ++pos;

    while (pos < s.size()) {
        skip_ws(pos);
        if (pos >= s.size() || s[pos] == ']') break;
        if (s[pos] == ',') { ++pos; continue; }
        if (s[pos] != '[') { ++pos; continue; }
        ++pos; // enter ["word", [t0, t1], "SPEAKER_MAIN"]
        AlignedWord w;
        w.word = parse_str(pos);
        skip_ws(pos);
        if (pos < s.size() && s[pos] == ',') ++pos;
        skip_ws(pos);
        if (pos < s.size() && s[pos] == '[') {
            ++pos;
            w.start_s = parse_num(pos);
            skip_ws(pos);
            if (pos < s.size() && s[pos] == ',') ++pos;
            w.end_s = parse_num(pos);
            skip_ws(pos);
            if (pos < s.size() && s[pos] == ']') ++pos;
        }
        skip_ws(pos);
        if (pos < s.size() && s[pos] == ',') ++pos;
        w.speaker = parse_str(pos);
        while (pos < s.size() && s[pos] != ']') ++pos;
        if (pos < s.size() && s[pos] == ']') ++pos;
        if (!w.word.empty()) out.push_back(std::move(w));
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string mimi_path;
    std::string manifest_path;
    std::string asr_manifest_path;
    std::string tts_manifest_path;
    std::string aligned_tts_manifest_path;
    std::string stereo_dir;
    std::string user_wav_path;
    std::string agent_wav_path;
    std::string agent_text;
    std::string vocab_path = "src/rwkv/rwkv_vocab_v20230424.txt";
    std::string out_shard;
    std::string sample_id = "wav_sample_0001";
    float vad_rms = 0.01f;
    float normalize_dbfs = -18.0f;
    int text_lead_frames = 1;
    bool aligned_asr = false;      // Thinker streaming-ASR layout for --aligned-tts-manifest items
    int asr_delay_frames = 2;      // text token emitted this many frames after its audio ends
    bool mask_silence = false;
    int window_frames = 128;
    int max_frames = 512;
    int start_index = 0;
    int max_files = 1000000;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--mimi" && i + 1 < argc) {
            mimi_path = argv[++i];
        } else if (arg == "--manifest" && i + 1 < argc) {
            manifest_path = argv[++i];
        } else if (arg == "--asr-manifest" && i + 1 < argc) {
            asr_manifest_path = argv[++i];
        } else if (arg == "--tts-manifest" && i + 1 < argc) {
            tts_manifest_path = argv[++i];
        } else if (arg == "--aligned-tts-manifest" && i + 1 < argc) {
            aligned_tts_manifest_path = argv[++i];
        } else if (arg == "--normalize-dbfs" && i + 1 < argc) {
            normalize_dbfs = std::stof(argv[++i]);
        } else if (arg == "--aligned-asr") {
            aligned_asr = true;
        } else if (arg == "--asr-delay-frames" && i + 1 < argc) {
            asr_delay_frames = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--text-lead-frames" && i + 1 < argc) {
            text_lead_frames = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--stereo-dir" && i + 1 < argc) {
            stereo_dir = argv[++i];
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
        } else if (arg == "--mask-silence") {
            mask_silence = true;
        } else if (arg == "--window-frames" && i + 1 < argc) {
            window_frames = std::stoi(argv[++i]);
        } else if (arg == "--max-frames" && i + 1 < argc) {
            max_frames = std::max(32, std::stoi(argv[++i]));
        } else if (arg == "--start-index" && i + 1 < argc) {
            start_index = std::stoi(argv[++i]);
        } else if (arg == "--max-files" && i + 1 < argc) {
            max_files = std::stoi(argv[++i]);
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (mimi_path.empty() || out_shard.empty() ||
        (manifest_path.empty() && asr_manifest_path.empty() && tts_manifest_path.empty() &&
         aligned_tts_manifest_path.empty() && user_wav_path.empty() && stereo_dir.empty())) {
        print_usage(argv[0]);
        return 1;
    }

    try {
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

        // Mode A: Kyutai Stereo Full-Duplex Directory (*.wav + *.json word timestamps)
        if (!stereo_dir.empty()) {
            std::vector<std::filesystem::path> wavs;
            for (const auto& entry : std::filesystem::directory_iterator(stereo_dir)) {
                if (entry.is_regular_file() && entry.path().extension() == ".wav") {
                    wavs.push_back(entry.path());
                }
            }
            std::sort(wavs.begin(), wavs.end(), [](const auto& a, const auto& b) {
                const std::string sa = a.stem().string();
                const std::string sb = b.stem().string();
                try {
                    return std::stoi(sa) < std::stoi(sb);
                } catch (...) {
                    return sa < sb;
                }
            });

            const size_t begin_idx = std::min(wavs.size(), static_cast<size_t>(std::max(0, start_index)));
            const size_t end_idx = std::min(wavs.size(), begin_idx + static_cast<size_t>(std::max(0, max_files)));

            for (size_t wi = begin_idx; wi < end_idx; ++wi) {
                const auto& wpath = wavs[wi];
                const auto jpath = wpath.parent_path() / (wpath.stem().string() + ".json");
                const auto wav = duplex::read_wav_file(wpath.string(), /*force_mono=*/false);
                if (wav.num_channels != 2) continue;

                const size_t n_in = wav.samples.size() / 2;
                std::vector<float> agent_ch(n_in);
                std::vector<float> user_ch(n_in);
                for (size_t i = 0; i < n_in; ++i) {
                    agent_ch[i] = wav.samples[2 * i];     // Left = SPEAKER_MAIN (Agent)
                    user_ch[i] = wav.samples[2 * i + 1];  // Right = User
                }
                std::vector<float> agent_24k = duplex::resample_linear(
                    agent_ch.data(), agent_ch.size(), wav.sample_rate, duplex::kOutputSampleRate
                );
                std::vector<float> user_24k = duplex::resample_linear(
                    user_ch.data(), user_ch.size(), wav.sample_rate, duplex::kOutputSampleRate
                );

                const size_t num_frames = (user_24k.size() + duplex::kOutputFrameSamples - 1) / duplex::kOutputFrameSamples;
                if (num_frames < 8) continue;
                user_24k.resize(num_frames * duplex::kOutputFrameSamples, 0.0f);
                agent_24k.resize(num_frames * duplex::kOutputFrameSamples, 0.0f);

                // Encode full conversation once with streaming MimiCodec
                std::vector<uint16_t> full_feat(num_frames * duplex::MimiCodec::kLatentDim, 0);
                std::vector<int16_t> full_codes(num_frames * duplex::kMimiNumCodebooks, -1);

                codec.reset_encoder();
                for (size_t f = 0; f < num_frames; ++f) {
                    const float* ptr = user_24k.data() + f * duplex::kOutputFrameSamples;
                    codec.encode_frame_24k(ptr, d_feat_512, nullptr, stream);
                    cudaMemcpyAsync(
                        full_feat.data() + f * duplex::MimiCodec::kLatentDim,
                        d_feat_512,
                        duplex::MimiCodec::kLatentDim * sizeof(__half),
                        cudaMemcpyDeviceToHost,
                        stream
                    );
                }
                cudaStreamSynchronize(stream);

                codec.reset_encoder();
                for (size_t f = 0; f < num_frames; ++f) {
                    const float* ptr = agent_24k.data() + f * duplex::kOutputFrameSamples;
                    const bool active = !mask_silence || (frame_rms(ptr, duplex::kOutputFrameSamples) >= vad_rms);
                    std::array<int32_t, duplex::kMimiNumCodebooks> codes{};
                    codec.encode_frame_24k(ptr, nullptr, &codes, stream);
                    if (active) {
                        for (int q = 0; q < duplex::kMimiNumCodebooks; ++q) {
                            full_codes[f * duplex::kMimiNumCodebooks + q] =
                                static_cast<int16_t>(codes[static_cast<size_t>(q)]);
                        }
                    }
                }

                // Align word-level SPEAKER_MAIN timestamps onto 12.5 Hz frame grid
                std::vector<int32_t> target_text(num_frames, kSil);
                std::vector<float> loss_w(num_frames, 0.15f);
                const auto words = parse_alignments_json(jpath.string());

                double prev_end = -10.0;
                size_t cursor = 0;
                for (size_t idx = 0; idx < words.size(); ++idx) {
                    const auto& w = words[idx];
                    if (w.speaker != "SPEAKER_MAIN") continue;
                    const size_t start_f = static_cast<size_t>(std::max(0.0, std::floor(w.start_s * 12.5)));
                    if (start_f >= num_frames) break;

                    const bool new_turn = (w.start_s - prev_end) > 0.6;
                    if (new_turn) {
                        if (prev_end >= 0.0) {
                            const size_t eos_f = std::min(num_frames - 1, std::max(cursor, static_cast<size_t>(std::floor(prev_end * 12.5))));
                            if (eos_f < start_f && target_text[eos_f] == kSil) {
                                target_text[eos_f] = kEos;
                                loss_w[eos_f] = 2.0f;
                            }
                        }
                        const size_t bos_f = (start_f > 0 && target_text[start_f - 1] == kSil) ? (start_f - 1) : start_f;
                        target_text[bos_f] = kBos;
                        loss_w[bos_f] = 2.0f;
                        cursor = bos_f + 1;
                    }

                    const bool is_ascii_start =
                        !w.word.empty() && static_cast<unsigned char>(w.word[0]) < 0x80;
                    const std::string piece = (new_turn || !is_ascii_start) ? w.word : (" " + w.word);
                    std::vector<int32_t> tids;
#ifdef HAVE_RWKV_LIGHTNING_CUDA
                    if (tokenizer) {
                        for (int id : tokenizer->encode(piece)) tids.push_back(static_cast<int32_t>(id));
                    }
#endif
                    if (tids.empty()) {
                        for (unsigned char ch : piece) tids.push_back(static_cast<int32_t>(ch));
                    }

                    size_t f = std::max(cursor, start_f);
                    for (int32_t tid : tids) {
                        if (f >= num_frames) break;
                        target_text[f] = tid;
                        loss_w[f] = 1.0f;
                        ++f;
                    }
                    cursor = f;
                    prev_end = w.end_s;
                }
                if (prev_end >= 0.0) {
                    const size_t eos_f = std::min(num_frames - 1, std::max(cursor, static_cast<size_t>(std::floor(prev_end * 12.5))));
                    if (target_text[eos_f] == kSil) {
                        target_text[eos_f] = kEos;
                        loss_w[eos_f] = 2.0f;
                    }
                }

                // Slice into fixed window_frames samples
                const size_t win = static_cast<size_t>(std::max(16, window_frames));
                for (size_t off = 0; off < num_frames; off += win) {
                    const size_t len = std::min(win, num_frames - off);
                    if (len < 16) break;

                    // Require at least 2 non-silence target tokens in window
                    int active_toks = 0;
                    for (size_t f = 0; f < len; ++f) {
                        if (target_text[off + f] != kSil) ++active_toks;
                    }
                    if (active_toks < 2) continue;

                    duplex::DuplexSample s;
                    s.sample_id = "dt_" + wpath.stem().string() + "_w" + std::to_string(off / win);
                    s.num_frames = static_cast<uint32_t>(len);
                    s.audio_feat_dim = duplex::MimiCodec::kLatentDim;
                    s.mimi_num_codebooks = duplex::kMimiNumCodebooks;
                    s.flags = duplex::kFlagHasAudioFeat | duplex::kFlagHasMimiCodes;

                    s.audio_feat_fp16.assign(
                        full_feat.begin() + static_cast<std::ptrdiff_t>(off * duplex::MimiCodec::kLatentDim),
                        full_feat.begin() + static_cast<std::ptrdiff_t>((off + len) * duplex::MimiCodec::kLatentDim)
                    );
                    s.mimi_codes.assign(
                        full_codes.begin() + static_cast<std::ptrdiff_t>(off * duplex::kMimiNumCodebooks),
                        full_codes.begin() + static_cast<std::ptrdiff_t>((off + len) * duplex::kMimiNumCodebooks)
                    );
                    s.target_text_tokens.assign(
                        target_text.begin() + static_cast<std::ptrdiff_t>(off),
                        target_text.begin() + static_cast<std::ptrdiff_t>(off + len)
                    );
                    s.text_loss_weights.assign(
                        loss_w.begin() + static_cast<std::ptrdiff_t>(off),
                        loss_w.begin() + static_cast<std::ptrdiff_t>(off + len)
                    );
                    s.prev_text_tokens.assign(len, kSil);
                    s.prev_text_tokens[0] = (off > 0) ? target_text[off - 1] : kSil;
                    for (size_t f = 1; f < len; ++f) s.prev_text_tokens[f] = s.target_text_tokens[f - 1];
                    s.prev_tool_tokens.assign(len, kToolPad);
                    s.target_tool_tokens.assign(len, kToolPad);
                    s.tool_loss_weights.assign(len, 0.0f);

                    writer.write_sample(s);
                    total_frames += len;
                }

                if ((wi - begin_idx + 1) % 25 == 0 || wi + 1 == end_idx) {
                    std::printf("[duplex_wav_pack] processed %zu/%zu stereo files -> samples=%llu frames=%zu\n",
                                wi - begin_idx + 1, end_idx - begin_idx,
                                static_cast<unsigned long long>(writer.num_samples()), total_frames);
                }
            }
        } else if (!asr_manifest_path.empty()) {
            // Mode B: Stage-1 ASR Auditory Alignment (TSV: sample_id<TAB>audio_wav<TAB>transcript_utf8)
            const auto items = load_asr_manifest_tsv(asr_manifest_path);
            if (items.empty()) {
                std::fprintf(stderr, "No items in ASR manifest: %s\n", asr_manifest_path.c_str());
                return 1;
            }
            size_t skipped_long = 0;
            for (size_t idx = 0; idx < items.size(); ++idx) {
                const auto& item = items[idx];
                const auto wav = duplex::read_wav_file(item.audio_wav, true);
                std::vector<float> audio_24k = duplex::resample_linear(
                    wav.samples.data(), wav.samples.size(), wav.sample_rate, duplex::kOutputSampleRate
                );
                const size_t n_audio = (audio_24k.size() + duplex::kOutputFrameSamples - 1) / duplex::kOutputFrameSamples;
                if (n_audio == 0) continue;

                std::vector<int32_t> text_ids;
#ifdef HAVE_RWKV_LIGHTNING_CUDA
                if (tokenizer) {
                    for (int id : tokenizer->encode(item.transcript)) {
                        text_ids.push_back(static_cast<int32_t>(id));
                    }
                }
#endif
                if (text_ids.empty()) {
                    for (unsigned char ch : item.transcript) {
                        text_ids.push_back(static_cast<int32_t>(ch));
                    }
                }
                if (text_ids.empty()) continue;

                // Layout: [0..n_audio-1: listen (kSil)] [n_audio: kBos] [transcript tokens] [kEos]
                const size_t num_frames = n_audio + 1 + text_ids.size() + 1;
                if (num_frames > static_cast<size_t>(max_frames)) {
                    ++skipped_long;
                    continue;
                }
                // Encode speech frames, then keep encoding digital silence for the response frames
                // so train-time features match real Mimi-encoded silence at inference (not zeros).
                audio_24k.resize(num_frames * duplex::kOutputFrameSamples, 0.0f);

                duplex::DuplexSample sample;
                sample.sample_id = item.sample_id;
                sample.num_frames = static_cast<uint32_t>(num_frames);
                sample.audio_feat_dim = duplex::MimiCodec::kLatentDim;
                sample.mimi_num_codebooks = duplex::kMimiNumCodebooks;
                sample.flags = duplex::kFlagHasAudioFeat;
                sample.audio_feat_fp16.assign(num_frames * duplex::MimiCodec::kLatentDim, 0);

                codec.reset_encoder();
                for (size_t f = 0; f < num_frames; ++f) {
                    const float* frame_ptr = audio_24k.data() + f * duplex::kOutputFrameSamples;
                    codec.encode_frame_24k(frame_ptr, d_feat_512, nullptr, stream);
                    cudaMemcpyAsync(
                        sample.audio_feat_fp16.data() + f * duplex::MimiCodec::kLatentDim,
                        d_feat_512,
                        duplex::MimiCodec::kLatentDim * sizeof(__half),
                        cudaMemcpyDeviceToHost,
                        stream
                    );
                }
                cudaStreamSynchronize(stream);

                sample.prev_text_tokens.assign(num_frames, kSil);
                sample.target_text_tokens.assign(num_frames, kSil);
                sample.prev_tool_tokens.assign(num_frames, kToolPad);
                sample.target_tool_tokens.assign(num_frames, kToolPad);
                sample.text_loss_weights.assign(num_frames, 0.05f);
                sample.tool_loss_weights.assign(num_frames, 0.0f);

                sample.target_text_tokens[n_audio] = kBos;
                sample.text_loss_weights[n_audio] = 2.0f;
                for (size_t ti = 0; ti < text_ids.size(); ++ti) {
                    sample.target_text_tokens[n_audio + 1 + ti] = text_ids[ti];
                    sample.text_loss_weights[n_audio + 1 + ti] = 1.0f;
                }
                sample.target_text_tokens[n_audio + 1 + text_ids.size()] = kEos;
                sample.text_loss_weights[n_audio + 1 + text_ids.size()] = 2.0f;

                for (size_t f = 1; f < num_frames; ++f) {
                    sample.prev_text_tokens[f] = sample.target_text_tokens[f - 1];
                }

                writer.write_sample(sample);
                total_frames += num_frames;

                if ((idx + 1) % 200 == 0 || idx + 1 == items.size()) {
                    std::printf("[duplex_wav_pack] ASR %zu/%zu -> samples=%llu frames=%zu (skipped_long=%zu)\n",
                                idx + 1, items.size(),
                                static_cast<unsigned long long>(writer.num_samples()),
                                total_frames, skipped_long);
                }
            }
        } else if (!tts_manifest_path.empty()) {
            // Mode D: Talker Acoustic / Studio Voice Pretraining & Fine-tuning
            // TSV: sample_id<TAB>audio_wav<TAB>transcript_utf8
            // Prepends 2 silence frames + appends 4 silence frames and encodes ALL frames
            // with real Mimi 8-codebook RVQ (including clean 0 dB silence codes, NO -1 masking).
            const auto items = load_asr_manifest_tsv(tts_manifest_path);
            if (items.empty()) {
                std::fprintf(stderr, "No items in TTS manifest: %s\n", tts_manifest_path.c_str());
                return 1;
            }
            constexpr size_t kLeadSil = 2;
            constexpr size_t kTailSil = 4;
            size_t skipped_long = 0;
            for (size_t idx = 0; idx < items.size(); ++idx) {
                const auto& item = items[idx];
                const auto wav = duplex::read_wav_file(item.audio_wav, true);
                std::vector<float> audio_24k = duplex::resample_linear(
                    wav.samples.data(), wav.samples.size(), wav.sample_rate, duplex::kOutputSampleRate
                );
                const size_t n_audio = (audio_24k.size() + duplex::kOutputFrameSamples - 1) / duplex::kOutputFrameSamples;
                if (n_audio < 2) continue;
                const size_t num_frames = kLeadSil + n_audio + kTailSil;
                if (num_frames > static_cast<size_t>(max_frames)) {
                    ++skipped_long;
                    continue;
                }

                std::vector<int32_t> text_ids;
#ifdef HAVE_RWKV_LIGHTNING_CUDA
                if (tokenizer) {
                    for (int id : tokenizer->encode(item.transcript)) {
                        text_ids.push_back(static_cast<int32_t>(id));
                    }
                }
#endif
                if (text_ids.empty()) {
                    for (unsigned char ch : item.transcript) {
                        text_ids.push_back(static_cast<int32_t>(ch));
                    }
                }
                if (text_ids.empty()) continue;

                std::vector<float> padded_24k(num_frames * duplex::kOutputFrameSamples, 0.0f);
                std::copy(
                    audio_24k.begin(),
                    audio_24k.end(),
                    padded_24k.begin() + static_cast<std::ptrdiff_t>(kLeadSil * duplex::kOutputFrameSamples)
                );

                duplex::DuplexSample sample;
                sample.sample_id = item.sample_id;
                sample.num_frames = static_cast<uint32_t>(num_frames);
                sample.audio_feat_dim = duplex::MimiCodec::kLatentDim;
                sample.mimi_num_codebooks = duplex::kMimiNumCodebooks;
                sample.flags = duplex::kFlagHasMimiCodes;
                sample.mimi_codes.assign(num_frames * duplex::kMimiNumCodebooks, 0);

                codec.reset_encoder();
                for (size_t f = 0; f < num_frames; ++f) {
                    const float* frame_ptr = padded_24k.data() + f * duplex::kOutputFrameSamples;
                    std::array<int32_t, duplex::kMimiNumCodebooks> codes{};
                    codec.encode_frame_24k(frame_ptr, nullptr, &codes, stream);
                    for (int q = 0; q < duplex::kMimiNumCodebooks; ++q) {
                        sample.mimi_codes[f * duplex::kMimiNumCodebooks + q] =
                            static_cast<int16_t>(codes[static_cast<size_t>(q)]);
                    }
                }

                sample.prev_text_tokens.assign(num_frames, kSil);
                sample.target_text_tokens.assign(num_frames, kSil);
                sample.prev_tool_tokens.assign(num_frames, kToolPad);
                sample.target_tool_tokens.assign(num_frames, kToolPad);
                sample.text_loss_weights.assign(num_frames, 0.0f);
                sample.tool_loss_weights.assign(num_frames, 0.0f);

                sample.target_text_tokens[kLeadSil - 1] = kBos;
                size_t cursor = kLeadSil;
                for (size_t ti = 0; ti < text_ids.size(); ++ti) {
                    const size_t ideal = kLeadSil + (ti * n_audio) / std::max<size_t>(1, text_ids.size());
                    const size_t pos = std::min(num_frames - 2, std::max(cursor, ideal));
                    sample.target_text_tokens[pos] = text_ids[ti];
                    cursor = pos + 1;
                }
                const size_t eos_pos = std::min(num_frames - 1, std::max(cursor, kLeadSil + n_audio));
                sample.target_text_tokens[eos_pos] = kEos;
                for (size_t f = 1; f < num_frames; ++f) {
                    sample.prev_text_tokens[f] = sample.target_text_tokens[f - 1];
                }

                writer.write_sample(sample);
                total_frames += num_frames;

                if ((idx + 1) % 500 == 0 || idx + 1 == items.size()) {
                    std::printf("[duplex_wav_pack] TTS %zu/%zu -> samples=%llu frames=%zu (skipped_long=%zu)\n",
                                idx + 1, items.size(),
                                static_cast<unsigned long long>(writer.num_samples()),
                                total_frames, skipped_long);
                }
            }
        } else if (!aligned_tts_manifest_path.empty()) {
            // Mode E: CTC Character-Level Forced-Aligned & RMS-Normalized Talker TTS Packing
            // TSV: sample_id<TAB>audio_wav<TAB>tok1@start1:end1|tok2@start2:end2|...
            const auto items = load_asr_manifest_tsv(aligned_tts_manifest_path);
            if (items.empty()) {
                std::fprintf(stderr, "No items in aligned TTS manifest: %s\n", aligned_tts_manifest_path.c_str());
                return 1;
            }
            constexpr size_t kLeadSil = 2;
            constexpr size_t kTailSil = 4;
            const float target_rms = (normalize_dbfs < -0.5f) ? std::pow(10.0f, normalize_dbfs / 20.0f) : 0.0f;
            size_t skipped_long = 0;

            for (size_t idx = 0; idx < items.size(); ++idx) {
                const auto& item = items[idx];
                const auto wav = duplex::read_wav_file(item.audio_wav, true);
                std::vector<float> audio_24k = duplex::resample_linear(
                    wav.samples.data(), wav.samples.size(), wav.sample_rate, duplex::kOutputSampleRate
                );
                const size_t n_audio = (audio_24k.size() + duplex::kOutputFrameSamples - 1) / duplex::kOutputFrameSamples;
                if (n_audio < 2) continue;
                const size_t num_frames = kLeadSil + n_audio + kTailSil;
                if (num_frames > static_cast<size_t>(max_frames)) {
                    ++skipped_long;
                    continue;
                }

                // Active-speech RMS loudness normalization (prevents quiet -45 dBFS RAMC murmurs)
                if (target_rms > 0.0f && !audio_24k.empty()) {
                    double active_sq = 0.0;
                    size_t active_n = 0;
                    float peak = 0.0f;
                    for (float v : audio_24k) {
                        const float av = std::fabs(v);
                        if (av > peak) peak = av;
                        if (av > 0.003f) {
                            active_sq += static_cast<double>(v) * static_cast<double>(v);
                            ++active_n;
                        }
                    }
                    if (active_n > 400 && peak > 1e-4f) {
                        const float cur_rms = static_cast<float>(std::sqrt(active_sq / static_cast<double>(active_n)));
                        float gain = target_rms / std::max(cur_rms, 1e-5f);
                        gain = std::clamp(gain, 0.2f, std::min(12.0f, 0.92f / peak));
                        for (float& v : audio_24k) v *= gain;
                    }
                }

                // Parse pipe-separated "piece@start_s:end_s"
                struct CharSpan { std::string text; double start_s; double end_s; };
                std::vector<CharSpan> spans;
                {
                    size_t p = 0;
                    const std::string& spec = item.transcript;
                    while (p < spec.size()) {
                        size_t sep = spec.find('|', p);
                        if (sep == std::string::npos) sep = spec.size();
                        const std::string seg = spec.substr(p, sep - p);
                        p = (sep < spec.size()) ? (sep + 1) : spec.size();
                        const size_t at = seg.rfind('@');
                        if (at == std::string::npos || at == 0) continue;
                        const size_t col = seg.find(':', at + 1);
                        if (col == std::string::npos) continue;
                        try {
                            CharSpan cs;
                            cs.text = seg.substr(0, at);
                            cs.start_s = std::stod(seg.substr(at + 1, col - at - 1));
                            cs.end_s = std::stod(seg.substr(col + 1));
                            if (!cs.text.empty()) spans.push_back(std::move(cs));
                        } catch (...) {}
                    }
                }
                if (spans.empty()) continue;

                std::vector<float> padded_24k(num_frames * duplex::kOutputFrameSamples, 0.0f);
                std::copy(
                    audio_24k.begin(),
                    audio_24k.end(),
                    padded_24k.begin() + static_cast<std::ptrdiff_t>(kLeadSil * duplex::kOutputFrameSamples)
                );

                duplex::DuplexSample sample;
                sample.sample_id = item.sample_id;
                sample.num_frames = static_cast<uint32_t>(num_frames);
                sample.audio_feat_dim = duplex::MimiCodec::kLatentDim;
                sample.mimi_num_codebooks = duplex::kMimiNumCodebooks;
                sample.flags = aligned_asr ? duplex::kFlagHasAudioFeat : duplex::kFlagHasMimiCodes;
                if (aligned_asr) {
                    sample.audio_feat_fp16.assign(num_frames * duplex::MimiCodec::kLatentDim, 0);
                } else {
                    sample.mimi_codes.assign(num_frames * duplex::kMimiNumCodebooks, 0);
                }

                codec.reset_encoder();
                for (size_t f = 0; f < num_frames; ++f) {
                    const float* frame_ptr = padded_24k.data() + f * duplex::kOutputFrameSamples;
                    if (aligned_asr) {
                        codec.encode_frame_24k(frame_ptr, d_feat_512, nullptr, stream);
                        cudaMemcpyAsync(
                            sample.audio_feat_fp16.data() + f * duplex::MimiCodec::kLatentDim,
                            d_feat_512,
                            duplex::MimiCodec::kLatentDim * sizeof(__half),
                            cudaMemcpyDeviceToHost,
                            stream
                        );
                        cudaStreamSynchronize(stream);
                        continue;
                    }
                    std::array<int32_t, duplex::kMimiNumCodebooks> codes{};
                    codec.encode_frame_24k(frame_ptr, nullptr, &codes, stream);
                    for (int q = 0; q < duplex::kMimiNumCodebooks; ++q) {
                        sample.mimi_codes[f * duplex::kMimiNumCodebooks + q] =
                            static_cast<int16_t>(codes[static_cast<size_t>(q)]);
                    }
                }

                sample.prev_text_tokens.assign(num_frames, kSil);
                sample.target_text_tokens.assign(num_frames, kSil);
                sample.prev_tool_tokens.assign(num_frames, kToolPad);
                sample.target_tool_tokens.assign(num_frames, kToolPad);
                sample.text_loss_weights.assign(num_frames, aligned_asr ? 0.3f : 0.0f);
                sample.tool_loss_weights.assign(num_frames, 0.0f);

                if (aligned_asr) {
                    // Streaming ASR: each character is emitted `asr_delay_frames` after its audio ends.
                    const int first_onset = static_cast<int>(kLeadSil) +
                        static_cast<int>(std::floor(std::max(0.0, spans.front().start_s) * 12.5));
                    const size_t bos_pos = static_cast<size_t>(std::clamp(first_onset, 1, static_cast<int>(num_frames) - 3));
                    sample.target_text_tokens[bos_pos] = kBos;
                    sample.text_loss_weights[bos_pos] = 2.0f;
                    size_t cursor = bos_pos + 1;
                    double last_end_s = spans.front().end_s;
                    for (const auto& sp : spans) {
                        last_end_s = std::max(last_end_s, sp.end_s);
                        std::vector<int32_t> tids;
#ifdef HAVE_RWKV_LIGHTNING_CUDA
                        if (tokenizer) {
                            for (int id : tokenizer->encode(sp.text)) tids.push_back(static_cast<int32_t>(id));
                        }
#endif
                        if (tids.empty()) {
                            for (unsigned char ch : sp.text) tids.push_back(static_cast<int32_t>(ch));
                        }
                        const int ideal_i = static_cast<int>(kLeadSil) +
                            static_cast<int>(std::ceil(std::max(0.0, sp.end_s) * 12.5)) + asr_delay_frames;
                        size_t f = std::max(cursor, static_cast<size_t>(std::max<int>(static_cast<int>(kLeadSil), ideal_i)));
                        for (int32_t tid : tids) {
                            if (f >= num_frames - 1) break;
                            sample.target_text_tokens[f] = tid;
                            sample.text_loss_weights[f] = 1.0f;
                            ++f;
                        }
                        cursor = f;
                    }
                    const size_t eos_ideal = kLeadSil + static_cast<size_t>(std::ceil(std::max(0.0, last_end_s) * 12.5)) +
                        static_cast<size_t>(asr_delay_frames) + 1;
                    const size_t eos_pos = std::min(num_frames - 1, std::max(cursor, eos_ideal));
                    sample.target_text_tokens[eos_pos] = kEos;
                    sample.text_loss_weights[eos_pos] = 2.0f;
                    for (size_t f = 1; f < num_frames; ++f) {
                        sample.prev_text_tokens[f] = sample.target_text_tokens[f - 1];
                    }
                    writer.write_sample(sample);
                    total_frames += num_frames;
                    if ((idx + 1) % 500 == 0 || idx + 1 == items.size()) {
                        std::printf("[duplex_wav_pack] Aligned-ASR %zu/%zu -> samples=%llu frames=%zu (skipped_long=%zu)\n",
                                    idx + 1, items.size(),
                                    static_cast<unsigned long long>(writer.num_samples()),
                                    total_frames, skipped_long);
                    }
                    continue;
                }

                const int first_onset = static_cast<int>(kLeadSil) +
                    static_cast<int>(std::floor(std::max(0.0, spans.front().start_s) * 12.5)) - text_lead_frames;
                const size_t bos_pos = static_cast<size_t>(std::clamp(first_onset - 1, 1, static_cast<int>(num_frames) - 3));
                sample.target_text_tokens[bos_pos] = kBos;

                size_t cursor = bos_pos + 1;
                double last_end_s = spans.front().end_s;
                for (const auto& sp : spans) {
                    last_end_s = std::max(last_end_s, sp.end_s);
                    std::vector<int32_t> tids;
#ifdef HAVE_RWKV_LIGHTNING_CUDA
                    if (tokenizer) {
                        for (int id : tokenizer->encode(sp.text)) tids.push_back(static_cast<int32_t>(id));
                    }
#endif
                    if (tids.empty()) {
                        for (unsigned char ch : sp.text) tids.push_back(static_cast<int32_t>(ch));
                    }
                    const int ideal_i = static_cast<int>(kLeadSil) +
                        static_cast<int>(std::floor(std::max(0.0, sp.start_s) * 12.5)) - text_lead_frames;
                    size_t f = std::max(cursor, static_cast<size_t>(std::max<int>(static_cast<int>(kLeadSil), ideal_i)));
                    for (int32_t tid : tids) {
                        if (f >= num_frames - 1) break;
                        sample.target_text_tokens[f] = tid;
                        ++f;
                    }
                    cursor = f;
                }
                const size_t eos_ideal = kLeadSil + static_cast<size_t>(std::ceil(std::max(0.0, last_end_s) * 12.5));
                const size_t eos_pos = std::min(num_frames - 1, std::max(cursor, eos_ideal));
                sample.target_text_tokens[eos_pos] = kEos;
                for (size_t f = 1; f < num_frames; ++f) {
                    sample.prev_text_tokens[f] = sample.target_text_tokens[f - 1];
                }

                writer.write_sample(sample);
                total_frames += num_frames;

                if ((idx + 1) % 500 == 0 || idx + 1 == items.size()) {
                    std::printf("[duplex_wav_pack] Aligned-TTS %zu/%zu -> samples=%llu frames=%zu (skipped_long=%zu)\n",
                                idx + 1, items.size(),
                                static_cast<unsigned long long>(writer.num_samples()),
                                total_frames, skipped_long);
                }
            }
        } else {
            // Mode C: Single item or TSV manifest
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
                    cudaMemcpyAsync(
                        sample.audio_feat_fp16.data() + f * duplex::MimiCodec::kLatentDim,
                        d_feat_512,
                        duplex::MimiCodec::kLatentDim * sizeof(__half),
                        cudaMemcpyDeviceToHost,
                        stream
                    );
                }
                cudaStreamSynchronize(stream);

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
