#include "duplex/audio_frontend.hpp"
#include "duplex/conv_duplex_engine.hpp"
#include "duplex/duplex_pipeline.hpp"
#include "duplex/kokoro_talker.hpp"
#include "duplex/lightning_thinker_engine.hpp"
#include "duplex/mimi_codec.hpp"
#include "duplex/rwkv_mimi_talker.hpp"
#include "duplex/sensevoice_encoder.hpp"
#include "duplex/tool_runtime.hpp"
#include "duplex/types.hpp"
#include "duplex/wav_io.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

bool read_exact_fd(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::read(fd, p + got, n - got);
        if (r <= 0) {
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

bool write_exact_fd(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        const ssize_t w = ::write(fd, p + sent, n - sent);
        if (w <= 0) {
            return false;
        }
        sent += static_cast<size_t>(w);
    }
    return true;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --mimi <mimi/model.safetensors> --thinker <rwkv7_thinker.pth>\n"
        "          [--in-wav <user.wav> --out-wav <agent.wav> | --stream-stdio]\n"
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
    if (V > 0) {
        // Mask RWKV World <EOD> (token 0); duplex turn endings use <|agent_eos|> (65532) instead.
        logits[0] = -1.0e9f;
    }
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
    std::string sensevoice_enc_path;
    std::string thinker_path;
    std::string thinker_ckpt;
    std::string talker_path;
    std::string talker_ckpt;
    std::string talker_kokoro_dir;
    std::string talker_ref_wav = "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/ref_nahida_24k.wav";
    std::string talker_ref_text = "在以前的研究里，";
    int kokoro_sid = 47;
    float kokoro_speed = 0.96f;
    std::string in_wav_path;
    std::string out_wav_path;
    std::string vocab_path = "src/rwkv/rwkv_vocab_v20230424.txt";
    std::string cmix_sparse = "no-fc";
    float temperature = 0.0f;
    float top_p = 0.9f;
    float rep_penalty = 1.15f;
    float talker_temp = 0.0f;
    int talker_top_k = 250;
    bool talker_ignore_thinker_hidden = false;
    bool talker_continuous = false;
    bool allow_synthetic_fallback = false;
    int trailing_silence_frames = 0;
    std::string talker_only_text;
    uint32_t seed = 42;
    int force_speak_after = -1;
    int barge_in_frames = 4;      // sustained user voice frames (320ms) while speaking -> state-synced EOS yield (0=off)
    float barge_in_rms = 0.030f;  // active foreground speech RMS threshold (catches natural consonant valleys, ignores quiet noise)
    bool stream_stdio = false;
    bool stream_v2 = false;
    bool conv_mode = false;
    std::string vad_model_path = "models/silero_vad/silero_vad.onnx";
    std::string asr_dir = "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17";
    std::string online_asr_dir = "models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20";
    std::string system_prompt;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--mimi" && i + 1 < argc) {
            mimi_path = argv[++i];
        } else if (arg == "--sensevoice-enc" && i + 1 < argc) {
            sensevoice_enc_path = argv[++i];
        } else if (arg == "--thinker" && i + 1 < argc) {
            thinker_path = argv[++i];
        } else if (arg == "--thinker-ckpt" && i + 1 < argc) {
            thinker_ckpt = argv[++i];
        } else if (arg == "--talker" && i + 1 < argc) {
            talker_path = argv[++i];
        } else if (arg == "--talker-ckpt" && i + 1 < argc) {
            talker_ckpt = argv[++i];
        } else if (arg == "--talker-kokoro" && i + 1 < argc) {
            talker_kokoro_dir = argv[++i];
        } else if (arg == "--talker-ref-wav" && i + 1 < argc) {
            talker_ref_wav = argv[++i];
        } else if (arg == "--talker-ref-text" && i + 1 < argc) {
            talker_ref_text = argv[++i];
        } else if (arg == "--kokoro-sid" && i + 1 < argc) {
            kokoro_sid = std::stoi(argv[++i]);
        } else if (arg == "--kokoro-speed" && i + 1 < argc) {
            kokoro_speed = std::stof(argv[++i]);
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
        } else if (arg == "--talker-temp" && i + 1 < argc) {
            talker_temp = std::stof(argv[++i]);
        } else if (arg == "--talker-top-k" && i + 1 < argc) {
            talker_top_k = std::stoi(argv[++i]);
        } else if (arg == "--talker-ignore-thinker-hidden") {
            talker_ignore_thinker_hidden = true;
        } else if (arg == "--talker-continuous") {
            talker_continuous = true;
        } else if (arg == "--allow-synthetic-fallback") {
            allow_synthetic_fallback = true;
        } else if (arg == "--trailing-silence-frames" && i + 1 < argc) {
            trailing_silence_frames = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--wav-qa") {
            if (trailing_silence_frames <= 0) trailing_silence_frames = 125;
        } else if (arg == "--talker-only-text" && i + 1 < argc) {
            talker_only_text = argv[++i];
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--force-speak-after" && i + 1 < argc) {
            force_speak_after = std::stoi(argv[++i]);
        } else if (arg == "--barge-in-frames" && i + 1 < argc) {
            barge_in_frames = std::stoi(argv[++i]);
        } else if (arg == "--barge-in-rms" && i + 1 < argc) {
            barge_in_rms = std::stof(argv[++i]);
        } else if (arg == "--stream-stdio") {
            stream_stdio = true;
        } else if (arg == "--stream-v2") {
            stream_stdio = true;
            stream_v2 = true;
        } else if (arg == "--conv-mode") {
            conv_mode = true;
        } else if (arg == "--vad-model" && i + 1 < argc) {
            vad_model_path = argv[++i];
        } else if (arg == "--asr-dir" && i + 1 < argc) {
            asr_dir = argv[++i];
        } else if (arg == "--online-asr-dir" && i + 1 < argc) {
            online_asr_dir = argv[++i];
        } else if (arg == "--system-prompt" && i + 1 < argc) {
            system_prompt = argv[++i];
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    const bool need_mimi = !conv_mode && (sensevoice_enc_path.empty() || (!talker_path.empty() && talker_kokoro_dir.empty()));
    if ((need_mimi && mimi_path.empty()) ||
        (talker_only_text.empty() && (thinker_path.empty() || (!stream_stdio && (in_wav_path.empty() || out_wav_path.empty())))) ||
        (!talker_only_text.empty() && (talker_path.empty() || out_wav_path.empty()))) {
        print_usage(argv[0]);
        return 1;
    }

    int proto_out_fd = -1;
    if (stream_stdio) {
        std::fflush(stdout);
        proto_out_fd = ::dup(STDOUT_FILENO);
        if (proto_out_fd < 0) {
            std::fprintf(stderr, "Failed to dup stdout for --stream-stdio\n");
            return 1;
        }
        if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            std::fprintf(stderr, "Failed to redirect stdout to stderr\n");
            return 1;
        }
    }

    try {
        // Route 1: Real Conversational Full-Duplex S2S Mode (SileroVAD + SenseVoice + RWKV-7 2.9B Fast-Chat + Fast Clause TTS)
        if (conv_mode) {
            duplex::ConvDuplexOptions c_opts;
            c_opts.thinker_model_path = thinker_path;
            c_opts.vocab_path = vocab_path;
            c_opts.vad_model_path = vad_model_path;
            c_opts.sense_voice_dir = asr_dir;
            c_opts.online_zipformer_dir = online_asr_dir;
            if (!talker_kokoro_dir.empty()) {
                c_opts.tts_model_dir = talker_kokoro_dir;
            }
            c_opts.tts_ref_wav = talker_ref_wav;
            c_opts.tts_ref_text = talker_ref_text;
            c_opts.tts_speaker_id = kokoro_sid;
            c_opts.tts_speed = kokoro_speed;
            c_opts.cmix_sparse = cmix_sparse;
            if (!system_prompt.empty()) {
                c_opts.system_prompt = system_prompt;
            }
            c_opts.temperature = (temperature > 1e-5f) ? temperature : 0.65f;
            c_opts.top_p = top_p;
            c_opts.rep_penalty = rep_penalty;
            c_opts.seed = seed;

            duplex::ConversationalDuplexEngine conv_eng(c_opts);

            if (stream_stdio) {
                struct ReadyHeader {
                    char magic[4];
                    int32_t in_sr;
                    int32_t out_sr;
                    int32_t in_frame_samples;
                    int32_t out_frame_samples;
                };
                const ReadyHeader ready{
                    {'R', 'D', 'X', stream_v2 ? '2' : '1'},
                    duplex::kInputSampleRate,
                    duplex::kOutputSampleRate,
                    duplex::kInputFrameSamples,
                    duplex::kOutputFrameSamples
                };
                if (!write_exact_fd(proto_out_fd, &ready, sizeof(ready))) {
                    throw std::runtime_error("Failed writing RDX ready header");
                }

                std::vector<float> in_frame(duplex::kInputFrameSamples, 0.0f);
                std::vector<float> out_frame(duplex::kOutputFrameSamples, 0.0f);
                uint8_t cmd = 0;
                while (read_exact_fd(STDIN_FILENO, &cmd, 1)) {
                    if (cmd == 0) {
                        break;
                    } else if (cmd == 2) {
                        conv_eng.reset();
                        const uint8_t ack = 2;
                        if (!write_exact_fd(proto_out_fd, &ack, 1)) break;
                    } else if (cmd == 3) {
                        float params[3] = {c_opts.temperature, c_opts.top_p, c_opts.rep_penalty};
                        if (!read_exact_fd(STDIN_FILENO, params, sizeof(params))) break;
                        conv_eng.set_sampling_params(params[0], params[1], params[2]);
                        const uint8_t ack = 3;
                        if (!write_exact_fd(proto_out_fd, &ack, 1)) break;
                    } else if (cmd == 1) {
                        if (!read_exact_fd(STDIN_FILENO, in_frame.data(), in_frame.size() * sizeof(float))) {
                            break;
                        }
                        duplex::ConvDuplexStepResult res;
                        conv_eng.step_80ms(in_frame.data(), out_frame.data(), res);

                        uint8_t hdr[20];
                        const uint32_t text_len = static_cast<uint32_t>(res.agent_delta_text.size());
                        hdr[0] = 1;
                        hdr[1] = res.is_silent ? 1 : 0;
                        hdr[2] = res.trigger_fade_out ? 1 : 0;
                        hdr[3] = res.user_is_final ? 2 : (!res.user_text.empty() ? 1 : 0);
                        std::memcpy(hdr + 4, &res.token_id, 4);
                        std::memcpy(hdr + 8, &res.tool_token_id, 4);
                        std::memcpy(hdr + 12, &res.step_latency_ms, 4);
                        std::memcpy(hdr + 16, &text_len, 4);

                        if (!write_exact_fd(proto_out_fd, hdr, sizeof(hdr))) break;
                        if (text_len > 0 && !write_exact_fd(proto_out_fd, res.agent_delta_text.data(), text_len)) break;
                        if (stream_v2) {
                            const uint32_t user_len = static_cast<uint32_t>(res.user_text.size());
                            if (!write_exact_fd(proto_out_fd, &user_len, 4)) break;
                            if (!write_exact_fd(proto_out_fd, &res.last_ttfa_ms, 4)) break;
                            if (user_len > 0 && !write_exact_fd(proto_out_fd, res.user_text.data(), user_len)) break;
                        }
                        if (!write_exact_fd(proto_out_fd, out_frame.data(), out_frame.size() * sizeof(float))) break;
                    } else {
                        std::fprintf(stderr, "[duplex_s2s_cli] Unknown stream cmd=%u\n", static_cast<unsigned>(cmd));
                        break;
                    }
                }
                if (proto_out_fd >= 0) ::close(proto_out_fd);
                return 0;
            }

            // Offline WAV-to-WAV conversational evaluation mode
            const auto in_wav = duplex::read_wav_file(in_wav_path, true);
            std::vector<float> pcm_16k = duplex::resample_linear(
                in_wav.samples.data(), in_wav.samples.size(), in_wav.sample_rate, duplex::kInputSampleRate
            );
            size_t n_in_frames = (pcm_16k.size() + duplex::kInputFrameSamples - 1) / duplex::kInputFrameSamples;
            pcm_16k.resize(std::max<size_t>(1, n_in_frames) * duplex::kInputFrameSamples, 0.0f);
            n_in_frames = pcm_16k.size() / duplex::kInputFrameSamples;

            std::vector<float> out_pcm_24k;
            out_pcm_24k.reserve((n_in_frames + 125) * duplex::kOutputFrameSamples);
            std::string user_transcripts;
            std::string agent_reply;
            std::vector<double> lat_ms;
            float ttfa_ms = 0.0f;
            std::vector<float> out_fr(duplex::kOutputFrameSamples, 0.0f);

            for (size_t f = 0; f < n_in_frames; ++f) {
                duplex::ConvDuplexStepResult res;
                conv_eng.step_80ms(pcm_16k.data() + f * duplex::kInputFrameSamples, out_fr.data(), res);
                out_pcm_24k.insert(out_pcm_24k.end(), out_fr.begin(), out_fr.end());
                lat_ms.push_back(res.step_latency_ms);
                if (res.user_is_final && !res.user_text.empty()) {
                    if (!user_transcripts.empty()) user_transcripts += " | ";
                    user_transcripts += res.user_text;
                }
                agent_reply += res.agent_delta_text;
                if (res.last_ttfa_ms > 0.0f) ttfa_ms = res.last_ttfa_ms;
            }

            conv_eng.flush_input();
            const std::vector<float> sil_fr(duplex::kInputFrameSamples, 0.0f);
            for (int drain = 0; drain < 250; ++drain) {
                duplex::ConvDuplexStepResult res;
                conv_eng.step_80ms(sil_fr.data(), out_fr.data(), res);
                out_pcm_24k.insert(out_pcm_24k.end(), out_fr.begin(), out_fr.end());
                lat_ms.push_back(res.step_latency_ms);
                if (res.user_is_final && !res.user_text.empty()) {
                    if (!user_transcripts.empty()) user_transcripts += " | ";
                    user_transcripts += res.user_text;
                }
                agent_reply += res.agent_delta_text;
                if (res.last_ttfa_ms > 0.0f) ttfa_ms = res.last_ttfa_ms;
                if (!conv_eng.has_pending_work() && res.is_silent && drain >= 4) {
                    break;
                }
            }

            duplex::write_wav_pcm16(out_wav_path, out_pcm_24k.data(), out_pcm_24k.size(), duplex::kOutputSampleRate);
            std::sort(lat_ms.begin(), lat_ms.end());
            double sum_ms = 0.0;
            for (double v : lat_ms) sum_ms += v;
            const double avg_ms = sum_ms / std::max<size_t>(1, lat_ms.size());
            const double p95_ms = lat_ms[std::min(lat_ms.size() - 1, (lat_ms.size() * 95) / 100)];
            std::printf(
                "[duplex_s2s_cli conv] frames=%zu avg=%.2f ms p95=%.2f ms ttfa=%.1f ms\n"
                "[duplex_s2s_cli conv] user=\"%s\"\n"
                "[duplex_s2s_cli conv] decoded=\"%s\"\n"
                "[duplex_s2s_cli conv] wrote 24kHz WAV -> %s (%.2fs)\n",
                lat_ms.size(), avg_ms, p95_ms, ttfa_ms,
                user_transcripts.c_str(), agent_reply.c_str(),
                out_wav_path.c_str(), static_cast<double>(out_pcm_24k.size()) / duplex::kOutputSampleRate
            );
            return 0;
        }

        // Mode 0: Direct Talker-only TTS audition mode (no Thinker loaded, tests pure Talker acoustic fidelity!)
        if (!talker_only_text.empty()) {
            auto mimi = std::make_shared<duplex::MimiCodec>(mimi_path);
            cudaStream_t stream = nullptr;
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                throw std::runtime_error("cudaStreamCreateWithFlags failed");
            }
            duplex::LightningTalkerOptions tk_opts;
            tk_opts.talker_model_path = talker_path;
            tk_opts.depth_weights_path = talker_ckpt;
            tk_opts.thinker_d_model = 2560;
            tk_opts.cmix_sparse = cmix_sparse;
            tk_opts.ignore_thinker_hidden = true;
            tk_opts.continuous_stream = talker_continuous;
            tk_opts.allow_random_depth_init = allow_synthetic_fallback;
            tk_opts.code_temperature = talker_temp;
            tk_opts.code_top_k = talker_top_k;
            tk_opts.sample_seed = seed;
            tk_opts.duplex_cfg.keep_ln0_unfolded = true;
            auto talker = std::make_unique<duplex::LightningRwkvMimiTalker>(
                tk_opts, std::make_unique<duplex::MimiAcousticDecoder>(mimi, stream)
            );
            rwkv7_server::TrieTokenizer tok;
            const bool has_tok = (!vocab_path.empty() && std::filesystem::exists(vocab_path) &&
                                  tok.load(vocab_path) == rwkv7_server::kTokenizerSuccess);
            // Natural Chinese spoken pacing: 2 lead sil + BOS + ~2.5 frames (200ms) per char + 3-frame pauses at punctuation + EOS + 6 tail sil
            const int32_t kSil = duplex::to_id(duplex::ControlToken::kDuplexSil);
            const int32_t kBos = duplex::to_id(duplex::ControlToken::kAgentBos);
            const int32_t kEos = duplex::to_id(duplex::ControlToken::kAgentEos);
            std::vector<int32_t> seq = {kSil, kBos};
            for (size_t i = 0; i < talker_only_text.size(); ) {
                const unsigned char b = static_cast<unsigned char>(talker_only_text[i]);
                size_t clen = 1;
                if ((b & 0xE0) == 0xC0) clen = 2;
                else if ((b & 0xF0) == 0xE0) clen = 3;
                else if ((b & 0xF8) == 0xF0) clen = 4;
                const std::string ch = talker_only_text.substr(i, std::min(clen, talker_only_text.size() - i));
                i += ch.size();
                if (ch == "，" || ch == "、" || ch == ",") {
                    seq.push_back(kSil);
                    seq.push_back(kSil);
                    continue;
                }
                if (ch == "。" || ch == "？" || ch == "！" || ch == "." || ch == "?" || ch == "!") {
                    seq.push_back(kSil);
                    seq.push_back(kSil);
                    seq.push_back(kSil);
                    continue;
                }
                if (ch == " " || ch == "\t" || ch == "\n") continue;
                if (has_tok) {
                    for (int id : tok.encode(ch)) seq.push_back(static_cast<int32_t>(id));
                } else {
                    seq.push_back(static_cast<int32_t>(b));
                }
                // 1-2 silence continuation frames per Chinese character (~200ms/syllable)
                seq.push_back(kSil);
                if (seq.size() % 2 == 0) seq.push_back(kSil);
            }
            seq.push_back(kEos);
            for (int t = 0; t < 6; ++t) seq.push_back(kSil);
            const size_t num_frames = seq.size();
            std::vector<float> out_pcm(num_frames * duplex::kOutputFrameSamples, 0.0f);
            for (size_t f = 0; f < num_frames; ++f) {
                duplex::TalkerFrameOutput tk_out;
                talker->step(nullptr, seq[f], tk_out, out_pcm.data() + f * duplex::kOutputFrameSamples, stream);
            }
            duplex::write_wav_pcm16(out_wav_path, out_pcm.data(), out_pcm.size(), duplex::kOutputSampleRate);
            cudaStreamDestroy(stream);
            std::printf("[duplex_s2s_cli] Talker-only TTS wrote %zu frames -> %s\n", num_frames, out_wav_path.c_str());
            return 0;
        }

        // 1. Load input WAV (offline mode only)
        std::vector<float> pcm_16k;
        size_t num_frames = 0;
        if (!stream_stdio) {
            const auto in_wav = duplex::read_wav_file(in_wav_path, true);
            pcm_16k = duplex::resample_linear(
                in_wav.samples.data(), in_wav.samples.size(), in_wav.sample_rate, duplex::kInputSampleRate
            );
            num_frames = (pcm_16k.size() + duplex::kInputFrameSamples - 1) / duplex::kInputFrameSamples;
            if (num_frames == 0) {
                std::fprintf(stderr, "Input WAV has 0 frames.\n");
                return 1;
            }
            pcm_16k.resize(num_frames * duplex::kInputFrameSamples, 0.0f);
        }

        // 2. Load real Kyutai Mimi Codec (when needed by Perception Encoder or Mimi Acoustic Decoder)
        std::shared_ptr<duplex::MimiCodec> mimi;
        if (!mimi_path.empty()) {
            mimi = std::make_shared<duplex::MimiCodec>(mimi_path);
        }

        // 3. Load real RWKV-7 Thinker (+ optional in-VRAM duplex checkpoint overlay)
        duplex::LightningThinkerOptions th_opts;
        th_opts.model_path = thinker_path;
        th_opts.duplex_checkpoint_path = thinker_ckpt;
        th_opts.chunk_load = true;
        th_opts.cmix_sparse = cmix_sparse;
        th_opts.duplex_cfg.keep_ln0_unfolded = true;
        auto thinker = std::make_unique<duplex::LightningThinkerEngine>(th_opts);
        const int thinker_d = thinker->d_model();

        // 4. Load 12.5 Hz Perception Encoder (SenseVoice-Small Causal 512-dim or Mimi 512-dim -> AudioAdapter -> C)
        std::unique_ptr<duplex::IPerceptionEncoder> perception;
        if (!sensevoice_enc_path.empty()) {
            perception = std::make_unique<duplex::SenseVoicePerceptionEncoder>(sensevoice_enc_path, thinker.get());
        } else {
            perception = std::make_unique<duplex::MimiPerceptionEncoder>(mimi, thinker.get());
        }

        // 5. Load real Talker (or lightweight Talker reusing MimiAcousticDecoder)
        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            throw std::runtime_error("cudaStreamCreateWithFlags failed");
        }
        std::unique_ptr<duplex::IRwkvTalkerEngine> talker;
        if (!talker_kokoro_dir.empty()) {
            duplex::KokoroTalkerOptions k_opts;
            k_opts.model_dir = talker_kokoro_dir;
            k_opts.ref_wav = talker_ref_wav;
            k_opts.ref_text = talker_ref_text;
            k_opts.speaker_id = kokoro_sid;
            k_opts.speed = kokoro_speed;
            talker = std::make_unique<duplex::KokoroTalkerEngine>(k_opts);
        } else if (!talker_path.empty()) {
            duplex::LightningTalkerOptions tk_opts;
            tk_opts.talker_model_path = talker_path;
            tk_opts.depth_weights_path = talker_ckpt;
            tk_opts.thinker_d_model = thinker_d;
            tk_opts.cmix_sparse = cmix_sparse;
            tk_opts.ignore_thinker_hidden = talker_ignore_thinker_hidden;
            tk_opts.continuous_stream = talker_continuous;
            tk_opts.allow_random_depth_init = allow_synthetic_fallback;
            tk_opts.code_temperature = talker_temp;
            tk_opts.code_top_k = talker_top_k;
            tk_opts.sample_seed = seed;
            tk_opts.duplex_cfg.keep_ln0_unfolded = true;
            talker = std::make_unique<duplex::LightningRwkvMimiTalker>(
                tk_opts, std::make_unique<duplex::MimiAcousticDecoder>(mimi, stream)
            );
        } else if (!allow_synthetic_fallback) {
            throw std::runtime_error(
                "No Talker weights supplied (--talker or --talker-kokoro is required; "
                "pass --allow-synthetic-fallback only for demo/testing)"
            );
        }

        // 6. Run 12.5 Hz real-time lockstep S2S loop
        auto sess = thinker->create_session("zero");
        __half* d_audio_embed = nullptr;
        if (cudaMalloc(&d_audio_embed, static_cast<size_t>(thinker_d) * sizeof(__half)) != cudaSuccess) {
            throw std::runtime_error("cudaMalloc d_audio_embed failed");
        }
        cudaMemset(d_audio_embed, 0, static_cast<size_t>(thinker_d) * sizeof(__half));

        int32_t prev_text = duplex::to_id(duplex::ControlToken::kDuplexSil);
        const int32_t tool_pad = duplex::to_id(duplex::ControlToken::kToolPad);
        std::mt19937 rng(seed);
        std::unordered_map<int32_t, int> recent_counts;
        std::vector<float> host_logits;

        if (stream_stdio) {
            rwkv7_server::TrieTokenizer tok;
            bool tok_ready = false;
            if (!vocab_path.empty() && std::filesystem::exists(vocab_path)) {
                tok_ready = (tok.load(vocab_path) == rwkv7_server::kTokenizerSuccess);
            }

            // Detect Continuous Soft-Semantic SenseVoice -> RWKV-7 Native Embedding Bridge!
            auto* sv_enc = dynamic_cast<duplex::SenseVoicePerceptionEncoder*>(perception.get());
            const bool use_soft_semantic = (sv_enc != nullptr && sv_enc->has_soft_semantic_bridge() && tok_ready);
            __half* d_soft_embeds = nullptr;
            std::vector<int32_t> to_assistant_ids;
            std::vector<int32_t> to_user_ids;
            std::vector<int32_t> to_user_interrupted_ids;
            std::string prompt_cache_key = "zero";
            if (use_soft_semantic) {
                if (cudaMalloc(&d_soft_embeds, static_cast<size_t>(2) * thinker_d * sizeof(__half)) != cudaSuccess) {
                    throw std::runtime_error("cudaMalloc d_soft_embeds failed");
                }
                const std::string sys_str = !system_prompt.empty()
                    ? (system_prompt + "\n\nUser: ")
                    : "User: 你好，我们用中文自然地语音聊聊天，回答直接针对我说的内容，简洁口语化，一两句话就行，不要重复我说过的话，不要输出表情符号或Markdown。\n\n"
                      "Assistant: <think>\n</think>\n"
                      "好呀，没问题，你想聊什么直接说就行！\n\n"
                      "User: ";
                std::vector<int64_t> sys_ids64;
                for (int id : tok.encode(sys_str)) sys_ids64.push_back(static_cast<int64_t>(id));
                thinker->cache_system_prompt("duplex_sys", sys_ids64);
                prompt_cache_key = "duplex_sys";
                for (int id : tok.encode("\n\nAssistant: <think>\n</think>\n")) to_assistant_ids.push_back(static_cast<int32_t>(id));
                for (int id : tok.encode("\n\nUser: ")) to_user_ids.push_back(static_cast<int32_t>(id));
                for (int id : tok.encode("。\n\nUser: ")) to_user_interrupted_ids.push_back(static_cast<int32_t>(id));
                thinker->reset_session_to_cached_prompt(sess, prompt_cache_key);
                std::fprintf(stderr, "[duplex_s2s_cli] Continuous Soft-Semantic SenseVoice->RWKV7 Bridge ACTIVE (zero-shot 25K vocab, 240ms lookahead)\n");
            }

            std::vector<float> in_frame(duplex::kInputFrameSamples, 0.0f);
            std::vector<float> out_frame(duplex::kOutputFrameSamples, 0.0f);

            // Warmup one silent frame so first real frame hits steady-state ~15ms latency
            {
                if (!use_soft_semantic) {
                    perception->step(in_frame.data(), d_audio_embed, nullptr, stream);
                    duplex::ThinkerStepOutput warm_th;
                    thinker->forward_duplex_step(sess, d_audio_embed, prev_text, tool_pad, warm_th, stream);
                    if (talker) {
                        duplex::TalkerFrameOutput warm_tk;
                        talker->step(warm_th.d_hidden_out, warm_th.text_token, warm_tk, out_frame.data(), stream);
                    }
                } else {
                    duplex::ThinkerStepOutput warm_th;
                    thinker->forward_duplex_step(sess, nullptr, 11, -1, warm_th, stream);
                    if (talker) {
                        duplex::TalkerFrameOutput warm_tk;
                        talker->step(nullptr, duplex::to_id(duplex::ControlToken::kDuplexSil), warm_tk, out_frame.data(), stream);
                    }
                }
                cudaStreamSynchronize(stream);
                if (mimi) mimi->reset();
                perception->reset_cache();
                thinker->reset_session_to_cached_prompt(sess, prompt_cache_key);
                if (talker) talker->reset_state();
                prev_text = duplex::to_id(duplex::ControlToken::kDuplexSil);
                recent_counts.clear();
            }

            // Send binary ready header ("RDX1" + 4 int32 metadata fields)
            struct ReadyHeader {
                char magic[4];
                int32_t in_sr;
                int32_t out_sr;
                int32_t in_frame_samples;
                int32_t out_frame_samples;
            };
            static_assert(sizeof(ReadyHeader) == 20, "ReadyHeader must be 20 bytes");
            const ReadyHeader ready{
                {'R', 'D', 'X', '1'},
                duplex::kInputSampleRate,
                duplex::kOutputSampleRate,
                duplex::kInputFrameSamples,
                duplex::kOutputFrameSamples
            };
            if (!write_exact_fd(proto_out_fd, &ready, sizeof(ready))) {
                throw std::runtime_error("Failed writing RDX1 ready header");
            }

            uint64_t frame_counter = 0;
            int user_voice_streak = 0;
            int quiet_idle_streak = 0;
            int user_speech_frames_since_turn = 0;
            int post_user_sil_frames = 0;
            int turn_sem_spikes = 0;
            int agent_toks_emitted = 0;
            bool agent_turn_active = false;
            bool heard_user_since_idle = false;
            uint8_t cmd = 0;
            while (read_exact_fd(STDIN_FILENO, &cmd, 1)) {
                if (cmd == 0) {
                    break;
                } else if (cmd == 2) {
                    if (mimi) mimi->reset();
                    perception->reset_cache();
                    thinker->reset_session_to_cached_prompt(sess, prompt_cache_key);
                    if (talker) talker->reset_state();
                    prev_text = duplex::to_id(duplex::ControlToken::kDuplexSil);
                    recent_counts.clear();
                    frame_counter = 0;
                    user_voice_streak = 0;
                    quiet_idle_streak = 0;
                    user_speech_frames_since_turn = 0;
                    post_user_sil_frames = 0;
                    turn_sem_spikes = 0;
                    agent_toks_emitted = 0;
                    agent_turn_active = false;
                    heard_user_since_idle = false;
                    const uint8_t ack = 2;
                    if (!write_exact_fd(proto_out_fd, &ack, 1)) break;
                } else if (cmd == 3) {
                    float params[3] = {temperature, top_p, rep_penalty};
                    if (!read_exact_fd(STDIN_FILENO, params, sizeof(params))) break;
                    temperature = std::clamp(params[0], 0.0f, 2.0f);
                    top_p = std::clamp(params[1], 0.05f, 1.0f);
                    rep_penalty = std::clamp(params[2], 1.0f, 2.0f);
                    const uint8_t ack = 3;
                    if (!write_exact_fd(proto_out_fd, &ack, 1)) break;
                } else if (cmd == 1) {
                    if (!read_exact_fd(STDIN_FILENO, in_frame.data(), in_frame.size() * sizeof(float))) {
                        break;
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    double sq = 0.0;
                    for (float v : in_frame) sq += static_cast<double>(v) * v;
                    const float in_rms = static_cast<float>(std::sqrt(sq / static_cast<double>(in_frame.size())));
                    if (in_rms < 1e-5f) {
                        // Prevent out-of-distribution exact digital zero in Mimi encoder (-78 dBFS dither)
                        for (size_t di = 0; di < in_frame.size(); ++di) {
                            in_frame[di] += 1.2e-4f * (static_cast<float>((di + frame_counter) % 5) - 2.0f) * 0.5f;
                        }
                    }
                    int32_t sampled_tok = duplex::to_id(duplex::ControlToken::kDuplexSil);
                    std::string delta_text;
                    duplex::ThinkerStepOutput th_out{};
                    bool force_talker_eos = false;

                    if (use_soft_semantic) {
                        // Continuous Soft-Semantic SenseVoice -> RWKV-7 2.9B Full-Duplex Core!
                        const int n_sem = sv_enc->step_soft_semantic(in_frame.data(), in_rms, d_soft_embeds, stream);
                        if (in_rms >= 0.010f) {
                            ++user_speech_frames_since_turn;
                            post_user_sil_frames = 0;
                        } else if (!agent_turn_active && (turn_sem_spikes >= 2 || user_speech_frames_since_turn >= 4)) {
                            ++post_user_sil_frames;
                        }

                        // Barge-in & 160ms backchannel tolerance (identical acoustic thresholds!)
                        bool barged_in = false;
                        if (barge_in_frames > 0) {
                            user_voice_streak = (in_rms >= barge_in_rms)
                                ? std::min(barge_in_frames, user_voice_streak + 1)
                                : std::max(0, user_voice_streak - 1);
                            if (user_voice_streak >= barge_in_frames) {
                                barged_in = true;
                                if (agent_turn_active) {
                                    if (prev_text > 0 && prev_text < 65530) {
                                        thinker->forward_duplex_step(sess, nullptr, prev_text, -1, th_out, stream);
                                    }
                                    for (int32_t uid : to_user_interrupted_ids) {
                                        thinker->forward_duplex_step(sess, nullptr, uid, -1, th_out, stream);
                                    }
                                    agent_turn_active = false;
                                    recent_counts.clear();
                                    agent_toks_emitted = 0;
                                    turn_sem_spikes = 0;
                                    sampled_tok = duplex::to_id(duplex::ControlToken::kAgentEos);
                                    if (talker) talker->request_barge_in();
                                } else {
                                    sampled_tok = duplex::to_id(duplex::ControlToken::kDuplexSil);
                                    if (talker) talker->request_barge_in();
                                }
                            }
                        }

                        auto sample_rwkv_reply_tok = [&](bool allow_end) -> int32_t {
                            thinker->copy_last_text_logits_host(sess, host_logits);
                            const size_t V = host_logits.size();
                            // Suppress duplex control tokens [65530..65535]
                            for (size_t c_id = 65530; c_id < V; ++c_id) host_logits[c_id] = -1.0e9f;
                            if (!allow_end) {
                                if (11 < V) host_logits[11] = -1.0e9f;
                                if (261 < V) host_logits[261] = -1.0e9f;
                            }
                            // True additive RWKV presence + frequency penalty (prevents "嗯嗯嗯..." or phrase loops!)
                            for (const auto& [rtok, rcnt] : recent_counts) {
                                if (rtok > 0 && static_cast<size_t>(rtok) < V && rcnt > 0) {
                                    host_logits[static_cast<size_t>(rtok)] -= (0.45f + 0.50f * static_cast<float>(rcnt));
                                }
                            }
                            // Never emit exact duplicate token twice in a row during spoken reply
                            if (prev_text > 0 && static_cast<size_t>(prev_text) < V && agent_turn_active) {
                                host_logits[static_cast<size_t>(prev_text)] -= 2.5f;
                            }
                            std::unordered_map<int32_t, int> empty_counts;
                            return sample_logits_top_p(
                                host_logits, empty_counts,
                                temperature > 1e-5f ? temperature : 0.45f,
                                top_p, 1.0f, rng
                            );
                        };

                        if (!agent_turn_active) {
                            // Stream continuous soft-semantic RWKV-7 embeddings live while user is speaking!
                            for (int sk = 0; sk < n_sem; ++sk) {
                                thinker->forward_duplex_step(
                                    sess,
                                    d_soft_embeds + static_cast<size_t>(sk) * thinker_d,
                                    -1, -1, th_out, stream
                                );
                                ++turn_sem_spikes;
                            }
                            // Wait 640ms (8 frames) of post-speech silence so natural mid-sentence comma breaths (250-450ms)
                            // never cause premature interruption, while end-of-turn responses remain crisp & snappy!
                            if (!barged_in && turn_sem_spikes >= 3 && post_user_sil_frames >= 8) {
                                for (int32_t aid : to_assistant_ids) {
                                    thinker->forward_duplex_step(sess, nullptr, aid, -1, th_out, stream);
                                }
                                recent_counts.clear();
                                sampled_tok = sample_rwkv_reply_tok(/*allow_end=*/false);
                                agent_turn_active = true;
                                turn_sem_spikes = 0;
                                user_speech_frames_since_turn = 0;
                                post_user_sil_frames = 0;
                                agent_toks_emitted = 1;
                                recent_counts[sampled_tok] += 1;
                                delta_text = tok.decode(std::vector<int>{static_cast<int>(sampled_tok)});
                            }
                        } else {
                            // Zero-corruption speaking step (`d_audio_embed = nullptr` -> 100% native RWKV-7 PPL!)
                            thinker->forward_duplex_step(sess, nullptr, prev_text, -1, th_out, stream);
                            int32_t next_tok = sample_rwkv_reply_tok(/*allow_end=*/(agent_toks_emitted >= 6));
                            std::string cand_text = (next_tok > 0 && next_tok < 65530)
                                ? tok.decode(std::vector<int>{static_cast<int>(next_tok)})
                                : std::string();
                            const bool has_nl = (next_tok == 0 || next_tok == 11 || next_tok == 261 ||
                                                 cand_text.find('\n') != std::string::npos);
                            if (has_nl) {
                                sampled_tok = duplex::to_id(duplex::ControlToken::kAgentEos);
                                for (int32_t uid : to_user_ids) {
                                    thinker->forward_duplex_step(sess, nullptr, uid, -1, th_out, stream);
                                }
                                agent_turn_active = false;
                                recent_counts.clear();
                                agent_toks_emitted = 0;
                                turn_sem_spikes = 0;
                                user_speech_frames_since_turn = 0;
                                post_user_sil_frames = 0;
                            } else {
                                sampled_tok = next_tok;
                                ++agent_toks_emitted;
                                recent_counts[sampled_tok] += 1;
                                delta_text = std::move(cand_text);
                                const bool is_sent_end =
                                    (delta_text.find("。") != std::string::npos) ||
                                    (delta_text.find("！") != std::string::npos) ||
                                    (delta_text.find("？") != std::string::npos);
                                const bool is_clause_end =
                                    is_sent_end || (delta_text.find("，") != std::string::npos);
                                if ((agent_toks_emitted >= 30 && is_sent_end) ||
                                    (agent_toks_emitted >= 58 && is_clause_end) ||
                                    agent_toks_emitted >= 76) {
                                    force_talker_eos = true;
                                    // Feed this final token into RWKV-7 before switching back to User!
                                    thinker->forward_duplex_step(sess, nullptr, sampled_tok, -1, th_out, stream);
                                    for (int32_t uid : to_user_ids) {
                                        thinker->forward_duplex_step(sess, nullptr, uid, -1, th_out, stream);
                                    }
                                    agent_turn_active = false;
                                    recent_counts.clear();
                                    agent_toks_emitted = 0;
                                    turn_sem_spikes = 0;
                                    user_speech_frames_since_turn = 0;
                                    post_user_sil_frames = 0;
                                }
                            }
                        }
                    } else {
                        if (in_rms >= 0.018f) {
                            ++user_speech_frames_since_turn;
                            post_user_sil_frames = 0;
                        } else if (!agent_turn_active && user_speech_frames_since_turn >= 6) {
                            ++post_user_sil_frames;
                        }

                        perception->step(in_frame.data(), d_audio_embed, nullptr, stream);
                        if (agent_turn_active && in_rms < 0.025f) {
                            cudaMemsetAsync(d_audio_embed, 0, static_cast<size_t>(thinker_d) * sizeof(__half), stream);
                        }

                        thinker->forward_duplex_step(sess, d_audio_embed, prev_text, tool_pad, th_out, stream);

                        const bool nudge_turn_start = (!agent_turn_active &&
                                                       user_speech_frames_since_turn >= 6 &&
                                                       post_user_sil_frames >= 4 &&
                                                       post_user_sil_frames <= 45);
                        sampled_tok = th_out.text_token;
                        if (sampled_tok == 0 || temperature > 1e-5f || (rep_penalty > 1.0f && !recent_counts.empty()) || nudge_turn_start) {
                            thinker->copy_last_text_logits_host(sess, host_logits);
                            if (nudge_turn_start) {
                                const size_t bos_id = static_cast<size_t>(duplex::to_id(duplex::ControlToken::kAgentBos));
                                const size_t sil_id = static_cast<size_t>(duplex::to_id(duplex::ControlToken::kDuplexSil));
                                if (bos_id < host_logits.size() && sil_id < host_logits.size()) {
                                    host_logits[bos_id] += 1.8f;
                                    host_logits[sil_id] -= 1.2f;
                                }
                            }
                            sampled_tok = sample_logits_top_p(
                                host_logits, recent_counts,
                                std::max(temperature, nudge_turn_start ? 0.65f : temperature),
                                top_p, rep_penalty, rng
                            );
                        }

                        {
                            if (in_rms >= 0.012f) {
                                heard_user_since_idle = true;
                                quiet_idle_streak = 0;
                            } else if (!agent_turn_active) {
                                ++quiet_idle_streak;
                                if (quiet_idle_streak > 150) {
                                    heard_user_since_idle = false;
                                }
                            }
                            if (!heard_user_since_idle && !agent_turn_active) {
                                sampled_tok = duplex::to_id(duplex::ControlToken::kDuplexSil);
                            }
                            if (barge_in_frames > 0) {
                                user_voice_streak = (in_rms >= barge_in_rms) ? (user_voice_streak + 1) : 0;
                                if (user_voice_streak >= barge_in_frames) {
                                    if (agent_turn_active) {
                                        sampled_tok = duplex::to_id(duplex::ControlToken::kAgentEos);
                                        agent_turn_active = false;
                                        recent_counts.clear();
                                        if (talker) talker->request_barge_in();
                                    } else {
                                        sampled_tok = duplex::to_id(duplex::ControlToken::kDuplexSil);
                                        if (talker) talker->request_barge_in();
                                    }
                                }
                            }
                        }

                        if (sampled_tok == duplex::to_id(duplex::ControlToken::kAgentBos) ||
                            duplex::is_speech_text_token(sampled_tok)) {
                            agent_turn_active = true;
                            user_speech_frames_since_turn = 0;
                            post_user_sil_frames = 0;
                            if (duplex::is_speech_text_token(sampled_tok)) recent_counts[sampled_tok] += 1;
                        } else if (sampled_tok == duplex::to_id(duplex::ControlToken::kAgentEos)) {
                            agent_turn_active = false;
                            recent_counts.clear();
                        }

                        if (tok_ready && duplex::is_speech_text_token(sampled_tok)) {
                            delta_text = tok.decode(std::vector<int>{static_cast<int>(sampled_tok)});
                        }
                    }

                    uint8_t is_silent = 1;
                    uint8_t fade_out = 0;
                    if (talker) {
                        int32_t talk_step_tok = force_talker_eos
                            ? duplex::to_id(duplex::ControlToken::kAgentEos)
                            : sampled_tok;
                        if (tok_ready && duplex::is_speech_text_token(sampled_tok) && !delta_text.empty()) {
                            if (!talker_kokoro_dir.empty()) {
                                talker->enqueue_utf8_text(delta_text);
                            }
                            if (talker->uses_continuous_queue()) {
                                // Decompose multi-char RWKV World tokens into single UTF-8 characters
                                // only when Talker is running in continuous char-queue mode.
                                std::vector<int32_t> char_ids;
                                for (size_t bi = 0; bi < delta_text.size(); ) {
                                    const unsigned char b = static_cast<unsigned char>(delta_text[bi]);
                                    size_t clen = 1;
                                    if ((b & 0xE0) == 0xC0) clen = 2;
                                    else if ((b & 0xF0) == 0xE0) clen = 3;
                                    else if ((b & 0xF8) == 0xF0) clen = 4;
                                    const std::string ch = delta_text.substr(bi, std::min(clen, delta_text.size() - bi));
                                    bi += ch.size();
                                    if (ch == " " || ch == "\t" || ch == "\n") continue;
                                    for (int cid : tok.encode(ch)) char_ids.push_back(static_cast<int32_t>(cid));
                                }
                                if (!char_ids.empty()) {
                                    talker->enqueue_speech_tokens(char_ids.data(), char_ids.size());
                                    if (talker_kokoro_dir.empty()) {
                                        talk_step_tok = duplex::to_id(duplex::ControlToken::kDuplexSil);
                                    }
                                }
                            }
                        }
                        duplex::TalkerFrameOutput tk_out;
                        talker->step(th_out.d_hidden_out, talk_step_tok, tk_out, out_frame.data(), stream);
                        is_silent = tk_out.is_silent ? 1 : 0;
                        fade_out = tk_out.trigger_fade_out ? 1 : 0;
                    } else {
                        std::array<int32_t, duplex::kMimiNumCodebooks> codes{};
                        for (int q = 0; q < duplex::kMimiNumCodebooks; ++q) {
                            codes[static_cast<size_t>(q)] =
                                std::abs(sampled_tok * (q + 1) + static_cast<int>(frame_counter) * 17) %
                                duplex::kMimiCodebookSize;
                        }
                        if (mimi) {
                            mimi->decode_frame_24k(codes, out_frame.data(), stream);
                        } else {
                            std::fill(out_frame.begin(), out_frame.end(), 0.0f);
                        }
                        is_silent = duplex::is_speech_text_token(sampled_tok) ? 0 : 1;
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    const float step_ms = static_cast<float>(
                        std::chrono::duration<double, std::milli>(t1 - t0).count()
                    );

                    prev_text = sampled_tok;
                    ++frame_counter;

                    uint8_t hdr[20];
                    const uint32_t text_len = static_cast<uint32_t>(delta_text.size());
                    hdr[0] = 1;
                    hdr[1] = is_silent;
                    hdr[2] = fade_out;
                    hdr[3] = 0;
                    std::memcpy(hdr + 4, &sampled_tok, 4);
                    std::memcpy(hdr + 8, &th_out.tool_token, 4);
                    std::memcpy(hdr + 12, &step_ms, 4);
                    std::memcpy(hdr + 16, &text_len, 4);
                    if (!write_exact_fd(proto_out_fd, hdr, sizeof(hdr))) break;
                    if (text_len > 0 && !write_exact_fd(proto_out_fd, delta_text.data(), text_len)) break;
                    if (!write_exact_fd(proto_out_fd, out_frame.data(), out_frame.size() * sizeof(float))) break;
                } else {
                    std::fprintf(stderr, "[duplex_s2s_cli] Unknown stream cmd=%u\n", static_cast<unsigned>(cmd));
                    break;
                }
            }

            if (proto_out_fd >= 0) ::close(proto_out_fd);
            thinker->destroy_session(sess);
            if (d_soft_embeds) cudaFree(d_soft_embeds);
            cudaFree(d_audio_embed);
            cudaStreamDestroy(stream);
            return 0;
        }

        const size_t total_max_frames = num_frames + static_cast<size_t>(std::max(0, trailing_silence_frames));
        std::vector<float> out_pcm_24k;
        out_pcm_24k.reserve(total_max_frames * duplex::kOutputFrameSamples);
        std::vector<float> silence_in_frame(duplex::kInputFrameSamples, 0.0f);
        std::vector<float> out_frame_buf(duplex::kOutputFrameSamples, 0.0f);
        std::vector<int> emitted_text_ids;
        std::vector<double> lat_ms;
        lat_ms.reserve(total_max_frames);

        rwkv7_server::TrieTokenizer wav_tok;
        const bool wav_tok_ready =
            (!vocab_path.empty() && std::filesystem::exists(vocab_path) &&
             wav_tok.load(vocab_path) == rwkv7_server::kTokenizerSuccess);
        bool wav_agent_active = false;
        bool wav_saw_agent_speech_after_eof = false;
        int wav_post_eos_sil = 0;

        for (size_t f = 0; f < total_max_frames; ++f) {
            const float* in_frame = (f < num_frames)
                ? (pcm_16k.data() + f * duplex::kInputFrameSamples)
                : silence_in_frame.data();
            float* out_frame = out_frame_buf.data();

            const auto t0 = std::chrono::steady_clock::now();
            double off_sq = 0.0;
            for (size_t di = 0; di < duplex::kInputFrameSamples; ++di) {
                off_sq += static_cast<double>(in_frame[di]) * in_frame[di];
            }
            const float off_rms = static_cast<float>(std::sqrt(off_sq / static_cast<double>(duplex::kInputFrameSamples)));
            perception->step(in_frame, d_audio_embed, nullptr, stream);
            if (prev_text != duplex::to_id(duplex::ControlToken::kDuplexSil) &&
                prev_text != duplex::to_id(duplex::ControlToken::kAgentEos) &&
                off_rms < 0.025f) {
                cudaMemsetAsync(d_audio_embed, 0, static_cast<size_t>(thinker_d) * sizeof(__half), stream);
            }

            duplex::ThinkerStepOutput th_out;
            thinker->forward_duplex_step(sess, d_audio_embed, prev_text, tool_pad, th_out, stream);

            int32_t sampled_tok = th_out.text_token;
            if (sampled_tok == 0 || temperature > 1e-5f || (rep_penalty > 1.0f && !recent_counts.empty())) {
                thinker->copy_last_text_logits_host(sess, host_logits);
                sampled_tok = sample_logits_top_p(
                    host_logits, recent_counts, temperature, top_p, rep_penalty, rng
                );
            }
            if (sampled_tok == duplex::to_id(duplex::ControlToken::kAgentBos) ||
                duplex::is_speech_text_token(sampled_tok)) {
                wav_agent_active = true;
                if (f >= num_frames) wav_saw_agent_speech_after_eof = true;
                if (duplex::is_speech_text_token(sampled_tok)) {
                    recent_counts[sampled_tok] += 1;
                }
            } else if (sampled_tok == duplex::to_id(duplex::ControlToken::kAgentEos)) {
                wav_agent_active = false;
                recent_counts.clear();
            }

            int32_t talk_tok = sampled_tok;
            if (force_speak_after >= 0 && static_cast<int>(f) >= force_speak_after &&
                !duplex::is_speech_text_token(talk_tok)) {
                talk_tok = (static_cast<int>(f) == force_speak_after)
                    ? duplex::to_id(duplex::ControlToken::kAgentBos)
                    : 42;
            }

            bool frame_is_silent = true;
            if (talker) {
                if (wav_tok_ready && duplex::is_speech_text_token(talk_tok)) {
                    const std::string delta_text = wav_tok.decode(std::vector<int>{static_cast<int>(talk_tok)});
                    if (!delta_text.empty()) {
                        if (!talker_kokoro_dir.empty()) {
                            talker->enqueue_utf8_text(delta_text);
                        }
                        if (talker->uses_continuous_queue()) {
                            std::vector<int32_t> char_ids;
                            for (size_t bi = 0; bi < delta_text.size(); ) {
                                const unsigned char b = static_cast<unsigned char>(delta_text[bi]);
                                size_t clen = 1;
                                if ((b & 0xE0) == 0xC0) clen = 2;
                                else if ((b & 0xF0) == 0xE0) clen = 3;
                                else if ((b & 0xF8) == 0xF0) clen = 4;
                                const std::string ch = delta_text.substr(bi, std::min(clen, delta_text.size() - bi));
                                bi += ch.size();
                                if (ch == " " || ch == "\t" || ch == "\n") continue;
                                for (int cid : wav_tok.encode(ch)) char_ids.push_back(static_cast<int32_t>(cid));
                            }
                            if (!char_ids.empty()) {
                                talker->enqueue_speech_tokens(char_ids.data(), char_ids.size());
                                if (talker_kokoro_dir.empty()) {
                                    talk_tok = duplex::to_id(duplex::ControlToken::kDuplexSil);
                                }
                            }
                        }
                    }
                }
                duplex::TalkerFrameOutput tk_out;
                talker->step(th_out.d_hidden_out, talk_tok, tk_out, out_frame, stream);
                frame_is_silent = tk_out.is_silent;
            } else {
                // Explicit --allow-synthetic-fallback demo mode only
                std::array<int32_t, duplex::kMimiNumCodebooks> codes{};
                for (int q = 0; q < duplex::kMimiNumCodebooks; ++q) {
                    codes[static_cast<size_t>(q)] =
                        std::abs(talk_tok * (q + 1) + static_cast<int>(f) * 17) % duplex::kMimiCodebookSize;
                }
                mimi->decode_frame_24k(codes, out_frame, stream);
                frame_is_silent = !duplex::is_speech_text_token(talk_tok);
            }
            const auto t1 = std::chrono::steady_clock::now();
            lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            out_pcm_24k.insert(out_pcm_24k.end(), out_frame_buf.begin(), out_frame_buf.end());

            if (duplex::is_speech_text_token(sampled_tok)) {
                emitted_text_ids.push_back(static_cast<int>(sampled_tok));
            }
            prev_text = sampled_tok;

            if (f >= num_frames) {
                const bool talker_busy = talker ? talker->has_pending_audio() : false;
                if (wav_saw_agent_speech_after_eof && !wav_agent_active && !talker_busy && frame_is_silent) {
                    ++wav_post_eos_sil;
                    if (wav_post_eos_sil >= 4) break;
                } else {
                    wav_post_eos_sil = 0;
                }
            }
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
            "[duplex_s2s_cli] frames=%zu (input=%zu) avg=%.2f ms p95=%.2f ms max=%.2f ms (12.5Hz budget=80.00 ms)\n"
            "[duplex_s2s_cli] wrote 24kHz WAV -> %s (%zu samples)\n"
            "[duplex_s2s_cli] emitted_text_tokens=%zu decoded=\"%s\"\n",
            lat_ms.size(), num_frames, avg_ms, p95_ms, max_ms,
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
