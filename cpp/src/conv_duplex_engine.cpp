#include "duplex/conv_duplex_engine.hpp"
#include "duplex/audio_frontend.hpp"
#include "duplex/lightning_thinker_engine.hpp"
#include "duplex/types.hpp"
#include "duplex/wav_io.hpp"

#ifdef HAVE_RWKV_LIGHTNING_CUDA
#include "rwkv/inference/rwkv_tokenizer.hpp"
#endif

#ifdef HAVE_SHERPA_ONNX_HEADER
#include "sherpa-onnx/c-api/c-api.h"
#endif

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <initializer_list>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duplex {

#if defined(HAVE_SHERPA_ONNX_HEADER) && defined(HAVE_RWKV_LIGHTNING_CUDA)

namespace {

std::vector<std::string> split_utf8_codepoints(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if ((b & 0xE0) == 0xC0) len = 2;
        else if ((b & 0xF0) == 0xE0) len = 3;
        else if ((b & 0xF8) == 0xF0) len = 4;
        len = std::min(len, s.size() - i);
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

size_t count_utf8_cp(const std::string& s) {
    size_t n = 0;
    for (unsigned char b : s) {
        if ((b & 0xC0) != 0x80) ++n;
    }
    return n;
}

bool is_cjk_cp(const std::string& cp) {
    if (cp.size() != 3) return false;
    const uint32_t u = ((static_cast<uint32_t>(static_cast<unsigned char>(cp[0])) & 0x0Fu) << 12) |
                       ((static_cast<uint32_t>(static_cast<unsigned char>(cp[1])) & 0x3Fu) << 6) |
                       (static_cast<uint32_t>(static_cast<unsigned char>(cp[2])) & 0x3Fu);
    return (u >= 0x4E00u && u <= 0x9FFFu) || (u >= 0x3400u && u <= 0x4DBFu);
}

size_t count_cjk_chars(const std::string& s) {
    size_t n = 0;
    for (const auto& cp : split_utf8_codepoints(s)) {
        if (is_cjk_cp(cp)) ++n;
    }
    return n;
}

size_t count_ascii_alnum(const std::string& s) {
    size_t n = 0;
    for (unsigned char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) ++n;
    }
    return n;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string strip_sensevoice_tags(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
        if (i + 1 < raw.size() && raw[i] == '<' && raw[i + 1] == '|') {
            const size_t end = raw.find("|>", i + 2);
            if (end != std::string::npos) {
                i = end + 2;
                continue;
            }
        }
        out.push_back(raw[i++]);
    }
    return trim_ws(out);
}

std::string lowercase_ascii_letters(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>(c - 'A' + 'a'));
        else if (c >= 'a' && c <= 'z') out.push_back(static_cast<char>(c));
    }
    return out;
}

bool is_short_noise_hallucination(const std::string& txt, float dur_s) {
    const size_t cjk = count_cjk_chars(txt);
    const size_t aln = count_ascii_alnum(txt);
    if (cjk == 0 && aln < 2) return true;
    if (cjk == 0 && dur_s < 0.75f) {
        const std::string lw = lowercase_ascii_letters(txt);
        for (const char* noise_word : {"oh", "yeah", "mm", "hmm", "uh", "ah", "um", "eh", "ha", "huh"}) {
            if (lw == noise_word) return true;
        }
    }
    return false;
}

bool is_pure_backchannel_text(const std::string& txt) {
    static const std::initializer_list<const char*> kFillers = {
        "嗯", "啊", "哦", "呃", "对", "好", "是", "行", "诶", "唉", "噢", "喔", "哇", "哈", "呢", "吧", "嘛", "呀"
    };
    size_t content_cjk = 0;
    for (const auto& cp : split_utf8_codepoints(txt)) {
        if (!is_cjk_cp(cp)) continue;
        bool is_fil = false;
        for (const char* f : kFillers) {
            if (cp == f) {
                is_fil = true;
                break;
            }
        }
        if (!is_fil) ++content_cjk;
    }
    if (content_cjk > 0) return false;
    const std::string lw = lowercase_ascii_letters(txt);
    if (lw.empty()) return true;
    return (lw == "ok" || lw == "okay" || lw == "yeah" || lw == "yes" || lw == "uhhuh" || lw == "mm" || lw == "oh");
}

bool ends_with_any_str(const std::string& s, std::initializer_list<const char*> suffixes) {
    for (const char* p : suffixes) {
        const size_t plen = std::strlen(p);
        if (s.size() >= plen && s.compare(s.size() - plen, plen, p) == 0) {
            return true;
        }
    }
    return false;
}

bool ends_with_clause_punct(const std::string& s) {
    return ends_with_any_str(s, {"，", "。", "？", "！", "；", "、", "：", ",", ".", "?", "!", ";", ":"});
}

bool ends_with_dangling_prefix(const std::string& s) {
    return ends_with_any_str(s, {
        "不", "没", "第", "很", "太", "最", "更", "把", "被", "给", "在", "比", "的", "地", "得",
        "这", "那", "一", "两", "三", "几", "个", "种", "是", "有", "可", "能", "会", "什", "怎", "哪"
    });
}

std::string clean_llm_clause_for_tts(const std::string& raw, bool end_sentence) {
    // Strip Markdown symbols and stage directions like （笑） / (smile)
    std::string cleaned;
    cleaned.reserve(raw.size() + 4);
    bool in_ascii_paren = false;
    bool in_zh_paren = false;
    for (const auto& cp : split_utf8_codepoints(raw)) {
        if (cp == "(") { in_ascii_paren = true; continue; }
        if (cp == ")") { in_ascii_paren = false; continue; }
        if (cp == "（") { in_zh_paren = true; continue; }
        if (cp == "）") { in_zh_paren = false; continue; }
        if (in_ascii_paren || in_zh_paren) continue;
        if (cp == "*" || cp == "#" || cp == "`" || cp == "~" || cp == "\r" || cp == "\n") continue;
        cleaned += cp;
    }
    cleaned = trim_ws(cleaned);
    if (count_cjk_chars(cleaned) == 0 && count_ascii_alnum(cleaned) == 0) {
        return "";
    }
    if (!ends_with_any_str(cleaned, {"。", "？", "！", ".", "?", "!", "，", ","})) {
        if (ends_with_any_str(cleaned, {"、", "；", "：", ";", ":"})) {
            while (ends_with_any_str(cleaned, {"、", "；", "："})) {
                cleaned.erase(cleaned.size() - 3);
            }
            while (ends_with_any_str(cleaned, {";", ":"})) {
                cleaned.pop_back();
            }
        }
        cleaned += end_sentence ? "。" : "，";
    }
    return cleaned;
}

std::string find_sherpa_lib_dir(const std::string& hint) {
    namespace fs = std::filesystem;
    if (!hint.empty() && fs::exists(fs::path(hint) / "libsherpa-onnx-c-api.so")) {
        return hint;
    }
    for (const fs::path& base : {fs::current_path(), fs::current_path().parent_path()}) {
        const fs::path venv_lib = base / ".venv" / "lib";
        if (!fs::exists(venv_lib)) continue;
        for (const auto& entry : fs::directory_iterator(venv_lib)) {
            const fs::path cand = entry.path() / "site-packages" / "sherpa_onnx" / "lib";
            if (fs::exists(cand / "libsherpa-onnx-c-api.so")) {
                return cand.string();
            }
        }
    }
    return "";
}

std::string find_zh_rule_fsts(const std::filesystem::path& md) {
    namespace fs = std::filesystem;
    for (const fs::path& dir : {md, fs::path("models/kokoro-multi-lang-v1_1")}) {
        const fs::path p1 = dir / "phone-zh.fst";
        const fs::path p2 = dir / "date-zh.fst";
        const fs::path p3 = dir / "number-zh.fst";
        if (fs::exists(p1) && fs::exists(p2) && fs::exists(p3)) {
            return p1.string() + "," + p2.string() + "," + p3.string();
        }
    }
    return "";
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
    // Mask reserved duplex control slots [65530..65535] during pure text chat
    for (int c = to_id(ControlToken::kDuplexSil); c < V; ++c) {
        logits[static_cast<size_t>(c)] = -1e9f;
    }
    if (rep_penalty > 1.0f) {
        for (const auto& [tok, cnt] : recent_counts) {
            if (tok > 0 && tok < to_id(ControlToken::kDuplexSil) && cnt > 0) {
                float& v = logits[static_cast<size_t>(tok)];
                v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
            }
        }
    }
    if (temperature <= 1e-5f) {
        return static_cast<int32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.begin() + to_id(ControlToken::kDuplexSil)))
        );
    }
    float max_v = logits[0];
    for (int i = 1; i < to_id(ControlToken::kDuplexSil); ++i) {
        max_v = std::max(max_v, logits[static_cast<size_t>(i)]);
    }
    const float inv_t = 1.0f / temperature;
    std::vector<std::pair<float, int32_t>> probs;
    probs.reserve(64);
    double sum_exp = 0.0;
    for (int i = 0; i < to_id(ControlToken::kDuplexSil); ++i) {
        const float e = std::exp((logits[static_cast<size_t>(i)] - max_v) * inv_t);
        sum_exp += static_cast<double>(e);
        if (e > 1e-6f) probs.emplace_back(e, i);
    }
    if (probs.empty()) {
        return static_cast<int32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.begin() + to_id(ControlToken::kDuplexSil)))
        );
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

struct SherpaApi {
    void* ort_handle = nullptr;
    void* sherpa_handle = nullptr;

    // VAD
    const SherpaOnnxVoiceActivityDetector* (*CreateVad)(const SherpaOnnxVadModelConfig*, float) = nullptr;
    void (*DestroyVad)(const SherpaOnnxVoiceActivityDetector*) = nullptr;
    void (*VadAccept)(const SherpaOnnxVoiceActivityDetector*, const float*, int32_t) = nullptr;
    int32_t (*VadEmpty)(const SherpaOnnxVoiceActivityDetector*) = nullptr;
    int32_t (*VadDetected)(const SherpaOnnxVoiceActivityDetector*) = nullptr;
    const SherpaOnnxSpeechSegment* (*VadFront)(const SherpaOnnxVoiceActivityDetector*) = nullptr;
    void (*VadPop)(const SherpaOnnxVoiceActivityDetector*) = nullptr;
    void (*VadReset)(const SherpaOnnxVoiceActivityDetector*) = nullptr;
    void (*VadFlush)(const SherpaOnnxVoiceActivityDetector*) = nullptr;
    void (*DestroySegment)(const SherpaOnnxSpeechSegment*) = nullptr;

    // Offline ASR (SenseVoice)
    const SherpaOnnxOfflineRecognizer* (*CreateOfflineRec)(const SherpaOnnxOfflineRecognizerConfig*) = nullptr;
    void (*DestroyOfflineRec)(const SherpaOnnxOfflineRecognizer*) = nullptr;
    const SherpaOnnxOfflineStream* (*CreateOfflineStream)(const SherpaOnnxOfflineRecognizer*) = nullptr;
    void (*DestroyOfflineStream)(const SherpaOnnxOfflineStream*) = nullptr;
    void (*AcceptOffline)(const SherpaOnnxOfflineStream*, int32_t, const float*, int32_t) = nullptr;
    void (*DecodeOffline)(const SherpaOnnxOfflineRecognizer*, const SherpaOnnxOfflineStream*) = nullptr;
    const SherpaOnnxOfflineRecognizerResult* (*GetOfflineResult)(const SherpaOnnxOfflineStream*) = nullptr;
    void (*DestroyOfflineResult)(const SherpaOnnxOfflineRecognizerResult*) = nullptr;

    // Online ASR (Streaming Zipformer)
    const SherpaOnnxOnlineRecognizer* (*CreateOnlineRec)(const SherpaOnnxOnlineRecognizerConfig*) = nullptr;
    void (*DestroyOnlineRec)(const SherpaOnnxOnlineRecognizer*) = nullptr;
    const SherpaOnnxOnlineStream* (*CreateOnlineStream)(const SherpaOnnxOnlineRecognizer*) = nullptr;
    void (*DestroyOnlineStream)(const SherpaOnnxOnlineStream*) = nullptr;
    void (*AcceptOnline)(const SherpaOnnxOnlineStream*, int32_t, const float*, int32_t) = nullptr;
    int32_t (*IsOnlineReady)(const SherpaOnnxOnlineRecognizer*, const SherpaOnnxOnlineStream*) = nullptr;
    void (*DecodeOnline)(const SherpaOnnxOnlineRecognizer*, const SherpaOnnxOnlineStream*) = nullptr;
    const SherpaOnnxOnlineRecognizerResult* (*GetOnlineResult)(
        const SherpaOnnxOnlineRecognizer*, const SherpaOnnxOnlineStream*) = nullptr;
    void (*DestroyOnlineResult)(const SherpaOnnxOnlineRecognizerResult*) = nullptr;

    // Offline TTS (ZipVoice / Kokoro)
    const SherpaOnnxOfflineTts* (*CreateTts)(const SherpaOnnxOfflineTtsConfig*) = nullptr;
    void (*DestroyTts)(const SherpaOnnxOfflineTts*) = nullptr;
    const SherpaOnnxGeneratedAudio* (*TtsGenerate)(const SherpaOnnxOfflineTts*, const char*, int32_t, float) = nullptr;
    const SherpaOnnxGeneratedAudio* (*TtsGenerateCfg)(
        const SherpaOnnxOfflineTts*,
        const char*,
        const SherpaOnnxGenerationConfig*,
        SherpaOnnxGeneratedAudioProgressCallbackWithArg,
        void*) = nullptr;
    void (*DestroyTtsAudio)(const SherpaOnnxGeneratedAudio*) = nullptr;

    void load(const std::string& hint_dir) {
        namespace fs = std::filesystem;
        const std::string lib_dir = find_sherpa_lib_dir(hint_dir);
        if (lib_dir.empty()) {
            throw std::runtime_error("ConversationalDuplexEngine: could not find libsherpa-onnx-c-api.so in .venv");
        }
        const std::string ort_so = (fs::path(lib_dir) / "libonnxruntime.so").string();
        const std::string sh_so = (fs::path(lib_dir) / "libsherpa-onnx-c-api.so").string();
        ort_handle = ::dlopen(ort_so.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (!ort_handle) {
            throw std::runtime_error(std::string("dlopen libonnxruntime.so failed: ") + ::dlerror());
        }
        sherpa_handle = ::dlopen(sh_so.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!sherpa_handle) {
            throw std::runtime_error(std::string("dlopen libsherpa-onnx-c-api.so failed: ") + ::dlerror());
        }

        auto sym = [this](auto& fn, const char* name) {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(::dlsym(sherpa_handle, name));
            if (!fn) {
                throw std::runtime_error(std::string("Missing sherpa-onnx symbol: ") + name);
            }
        };

        sym(CreateVad, "SherpaOnnxCreateVoiceActivityDetector");
        sym(DestroyVad, "SherpaOnnxDestroyVoiceActivityDetector");
        sym(VadAccept, "SherpaOnnxVoiceActivityDetectorAcceptWaveform");
        sym(VadEmpty, "SherpaOnnxVoiceActivityDetectorEmpty");
        sym(VadDetected, "SherpaOnnxVoiceActivityDetectorDetected");
        sym(VadFront, "SherpaOnnxVoiceActivityDetectorFront");
        sym(VadPop, "SherpaOnnxVoiceActivityDetectorPop");
        sym(VadReset, "SherpaOnnxVoiceActivityDetectorReset");
        sym(VadFlush, "SherpaOnnxVoiceActivityDetectorFlush");
        sym(DestroySegment, "SherpaOnnxDestroySpeechSegment");

        sym(CreateOfflineRec, "SherpaOnnxCreateOfflineRecognizer");
        sym(DestroyOfflineRec, "SherpaOnnxDestroyOfflineRecognizer");
        sym(CreateOfflineStream, "SherpaOnnxCreateOfflineStream");
        sym(DestroyOfflineStream, "SherpaOnnxDestroyOfflineStream");
        sym(AcceptOffline, "SherpaOnnxAcceptWaveformOffline");
        sym(DecodeOffline, "SherpaOnnxDecodeOfflineStream");
        sym(GetOfflineResult, "SherpaOnnxGetOfflineStreamResult");
        sym(DestroyOfflineResult, "SherpaOnnxDestroyOfflineRecognizerResult");

        sym(CreateOnlineRec, "SherpaOnnxCreateOnlineRecognizer");
        sym(DestroyOnlineRec, "SherpaOnnxDestroyOnlineRecognizer");
        sym(CreateOnlineStream, "SherpaOnnxCreateOnlineStream");
        sym(DestroyOnlineStream, "SherpaOnnxDestroyOnlineStream");
        sym(AcceptOnline, "SherpaOnnxOnlineStreamAcceptWaveform");
        sym(IsOnlineReady, "SherpaOnnxIsOnlineStreamReady");
        sym(DecodeOnline, "SherpaOnnxDecodeOnlineStream");
        sym(GetOnlineResult, "SherpaOnnxGetOnlineStreamResult");
        sym(DestroyOnlineResult, "SherpaOnnxDestroyOnlineRecognizerResult");

        sym(CreateTts, "SherpaOnnxCreateOfflineTts");
        sym(DestroyTts, "SherpaOnnxDestroyOfflineTts");
        sym(TtsGenerate, "SherpaOnnxOfflineTtsGenerate");
        TtsGenerateCfg = reinterpret_cast<decltype(TtsGenerateCfg)>(
            ::dlsym(sherpa_handle, "SherpaOnnxOfflineTtsGenerateWithConfig"));
        sym(DestroyTtsAudio, "SherpaOnnxDestroyOfflineTtsGeneratedAudio");
    }
};

} // namespace

struct ConversationalDuplexEngine::Impl {
    struct TtsJob {
        uint64_t epoch = 0;
        int clause_idx = 0;
        std::string display_text;
        std::string tts_text;
    };

    struct AudioClauseChunk {
        uint64_t epoch = 0;
        std::vector<std::string> codepoints;
        std::vector<float> pcm;
        size_t sample_cursor = 0;
        size_t committed_cp = 0;
    };

    struct TtsProgressCtx {
        Impl* self = nullptr;
        uint64_t epoch = 0;
    };

    static int32_t on_tts_progress(const float*, int32_t, float, void* arg) {
        auto* ctx = static_cast<TtsProgressCtx*>(arg);
        if (!ctx || !ctx->self) return 1;
        return (!ctx->self->stop_workers.load() && ctx->epoch == ctx->self->turn_epoch.load()) ? 1 : 0;
    }

    ConvDuplexOptions opts;
    SherpaApi api;

    // Models
    rwkv7_server::TrieTokenizer tokenizer;
    std::unique_ptr<LightningThinkerEngine> thinker;
    ILightningThinkerEngine::SessionHandle sess = 0;

    const SherpaOnnxVoiceActivityDetector* vad = nullptr;
    const SherpaOnnxOfflineRecognizer* sense_rec = nullptr;
    const SherpaOnnxOnlineRecognizer* online_rec = nullptr;
    const SherpaOnnxOnlineStream* online_stream = nullptr;
    const SherpaOnnxOfflineTts* tts = nullptr;
    bool is_zipvoice = false;

    // Persistent config strings & reference audio
    std::string tts_rule_fsts;
    std::string tts_encoder_path;
    std::string tts_decoder_path;
    std::string tts_vocoder_path;
    std::string tts_model_path;
    std::string tts_voices_path;
    std::string tts_tokens_path;
    std::string tts_lexicon_path;
    std::string tts_data_dir;
    std::vector<float> ref_samples;
    int32_t ref_sr = 24000;

    // Main-thread VAD & Barge-In state
    std::vector<float> vad_carry;
    bool vad_was_active = false;
    int active_barge_streak = 0;
    std::string last_partial_user;
    bool was_playing = false;
    std::chrono::steady_clock::time_point last_step_tp{};
    std::chrono::steady_clock::time_point speech_end_tp{};
    bool awaiting_first_audio_ttfa = false;
    float latest_ttfa_ms = 0.0f;

    // Conversation & Rollback state (protected by llm_mtx when worker runs)
    std::mutex llm_mtx;
    std::condition_variable llm_cv;
    bool has_prior_turn = false;
    bool ended_with_double_nl = false;
    bool needs_rollback = false;
    std::string rollback_spoken_text;
    std::string pending_user_turn_text;
    uint64_t pending_user_turn_epoch = 0;
    bool has_pending_llm_job = false;
    std::atomic<bool> llm_busy{false};

    // Sampling parameters
    std::atomic<float> temperature{0.65f};
    std::atomic<float> top_p{0.85f};
    std::atomic<float> rep_penalty{1.15f};

    // Streaming output queues (protected by out_mtx)
    std::mutex out_mtx;
    std::condition_variable out_cv;
    std::deque<std::pair<int32_t, std::string>> delta_text_fifo;
    std::deque<TtsJob> tts_queue;
    std::deque<AudioClauseChunk> audio_chunks;
    std::string spoken_text_this_turn;
    bool emitted_bos_this_turn = false;
    std::atomic<bool> tts_busy{false};

    std::atomic<uint64_t> turn_epoch{1};
    std::atomic<bool> stop_workers{false};
    std::thread llm_thread;
    std::thread tts_thread;

    explicit Impl(const ConvDuplexOptions& o) : opts(o) {
        namespace fs = std::filesystem;
        temperature.store(opts.temperature);
        top_p.store(opts.top_p);
        rep_penalty.store(opts.rep_penalty);

        if (tokenizer.load(opts.vocab_path) != rwkv7_server::kTokenizerSuccess) {
            throw std::runtime_error("ConversationalDuplexEngine: failed to load vocab " + opts.vocab_path);
        }

        // 1. Load sherpa-onnx C-API + Silero VAD + SenseVoice + OnlineZipformer + ZipVoice/Kokoro TTS
        api.load(opts.sherpa_lib_dir);

        {
            if (!fs::exists(opts.vad_model_path)) {
                throw std::runtime_error("Missing Silero VAD model: " + opts.vad_model_path);
            }
            SherpaOnnxVadModelConfig vcfg;
            std::memset(&vcfg, 0, sizeof(vcfg));
            vcfg.silero_vad.model = opts.vad_model_path.c_str();
            vcfg.silero_vad.threshold = opts.vad_threshold;
            vcfg.silero_vad.min_silence_duration = opts.vad_min_silence_s;
            vcfg.silero_vad.min_speech_duration = opts.vad_min_speech_s;
            vcfg.silero_vad.max_speech_duration = 15.0f;
            vcfg.silero_vad.window_size = 512;
            vcfg.sample_rate = kInputSampleRate;
            vcfg.num_threads = 1;
            vcfg.provider = "cpu";
            vad = api.CreateVad(&vcfg, 30.0f);
            if (!vad) {
                throw std::runtime_error("Failed to create Silero VAD");
            }
        }

        {
            const fs::path sv(opts.sense_voice_dir);
            const std::string sv_model = fs::exists(sv / "model.int8.onnx")
                ? (sv / "model.int8.onnx").string()
                : (sv / "model.onnx").string();
            const std::string sv_tokens = (sv / "tokens.txt").string();
            if (!fs::exists(sv_model) || !fs::exists(sv_tokens)) {
                throw std::runtime_error("Missing SenseVoice model under " + opts.sense_voice_dir);
            }
            SherpaOnnxOfflineRecognizerConfig rcfg;
            std::memset(&rcfg, 0, sizeof(rcfg));
            rcfg.feat_config.sample_rate = kInputSampleRate;
            rcfg.feat_config.feature_dim = 80;
            rcfg.model_config.sense_voice.model = sv_model.c_str();
            rcfg.model_config.sense_voice.language = "auto";
            rcfg.model_config.sense_voice.use_itn = 1;
            rcfg.model_config.tokens = sv_tokens.c_str();
            rcfg.model_config.num_threads = std::max(1, opts.asr_threads);
            rcfg.model_config.provider = "cpu";
            rcfg.decoding_method = "greedy_search";
            sense_rec = api.CreateOfflineRec(&rcfg);
            if (!sense_rec) {
                throw std::runtime_error("Failed to create SenseVoice recognizer");
            }
            // Warmup SenseVoice graph once
            std::vector<float> warm_pcm(8000, 0.0f);
            const auto* ws = api.CreateOfflineStream(sense_rec);
            api.AcceptOffline(ws, kInputSampleRate, warm_pcm.data(), static_cast<int32_t>(warm_pcm.size()));
            api.DecodeOffline(sense_rec, ws);
            api.DestroyOfflineStream(ws);
        }

        if (!opts.online_zipformer_dir.empty() && fs::exists(opts.online_zipformer_dir)) {
            const fs::path zf(opts.online_zipformer_dir);
            const std::string enc = (zf / "encoder-epoch-99-avg-1.int8.onnx").string();
            const std::string dec = (zf / "decoder-epoch-99-avg-1.int8.onnx").string();
            const std::string joi = (zf / "joiner-epoch-99-avg-1.int8.onnx").string();
            const std::string tok = (zf / "tokens.txt").string();
            if (fs::exists(enc) && fs::exists(dec) && fs::exists(joi) && fs::exists(tok)) {
                SherpaOnnxOnlineRecognizerConfig ocfg;
                std::memset(&ocfg, 0, sizeof(ocfg));
                ocfg.feat_config.sample_rate = kInputSampleRate;
                ocfg.feat_config.feature_dim = 80;
                ocfg.model_config.transducer.encoder = enc.c_str();
                ocfg.model_config.transducer.decoder = dec.c_str();
                ocfg.model_config.transducer.joiner = joi.c_str();
                ocfg.model_config.tokens = tok.c_str();
                ocfg.model_config.num_threads = 2;
                ocfg.model_config.provider = "cpu";
                ocfg.decoding_method = "greedy_search";
                online_rec = api.CreateOnlineRec(&ocfg);
                if (online_rec) {
                    online_stream = api.CreateOnlineStream(online_rec);
                }
            }
        }

        {
            const fs::path md(opts.tts_model_dir);
            is_zipvoice = fs::exists(md / "encoder.int8.onnx") || fs::exists(md / "encoder.onnx");
            tts_rule_fsts = find_zh_rule_fsts(md);

            SherpaOnnxOfflineTtsConfig tcfg;
            std::memset(&tcfg, 0, sizeof(tcfg));
            tcfg.model.num_threads = std::max(1, opts.tts_threads);
            tcfg.model.provider = "cpu";
            tcfg.model.debug = 0;
            if (!tts_rule_fsts.empty()) {
                tcfg.rule_fsts = tts_rule_fsts.c_str();
            }
            tcfg.max_num_sentences = 1;

            if (is_zipvoice) {
                tts_encoder_path = fs::exists(md / "encoder.int8.onnx")
                    ? (md / "encoder.int8.onnx").string()
                    : (md / "encoder.onnx").string();
                tts_decoder_path = fs::exists(md / "decoder.int8.onnx")
                    ? (md / "decoder.int8.onnx").string()
                    : (md / "decoder.onnx").string();
                tts_vocoder_path = (md / "vocos_24khz.onnx").string();
                tts_tokens_path = (md / "tokens.txt").string();
                tts_lexicon_path = (md / "lexicon.txt").string();
                tts_data_dir = fs::exists(md / "espeak-ng-data") ? (md / "espeak-ng-data").string() : "";

                tcfg.model.zipvoice.tokens = tts_tokens_path.c_str();
                tcfg.model.zipvoice.encoder = tts_encoder_path.c_str();
                tcfg.model.zipvoice.decoder = tts_decoder_path.c_str();
                tcfg.model.zipvoice.vocoder = tts_vocoder_path.c_str();
                tcfg.model.zipvoice.lexicon = tts_lexicon_path.c_str();

                WavAudio w = read_wav_file(opts.tts_ref_wav, true);
                ref_samples = std::move(w.samples);
                ref_sr = w.sample_rate;
            } else {
                tts_model_path = (md / "model.onnx").string();
                tts_voices_path = (md / "voices.bin").string();
                tts_tokens_path = (md / "tokens.txt").string();
                tts_lexicon_path = (md / "lexicon-zh.txt").string() + "," + (md / "lexicon-us-en.txt").string();

                tcfg.model.kokoro.model = tts_model_path.c_str();
                tcfg.model.kokoro.voices = tts_voices_path.c_str();
                tcfg.model.kokoro.tokens = tts_tokens_path.c_str();
                tcfg.model.kokoro.lexicon = tts_lexicon_path.c_str();
                tcfg.model.kokoro.length_scale = 1.0f;
            }

            tts = api.CreateTts(&tcfg);
            if (!tts) {
                throw std::runtime_error("Failed to create SherpaOnnx TTS for " + opts.tts_model_dir);
            }
            if (const auto* warm = synthesize_clause("你好。", turn_epoch.load(), 2)) {
                api.DestroyTtsAudio(warm);
            }
        }

        // 2. Load Pristine RWKV-7 G1m 2.9B Thinker with FP32 WKV state for sharp multi-turn memory
        LightningThinkerOptions th_opts;
        th_opts.model_path = opts.thinker_model_path;
        th_opts.load_tool_head_from_model = false;
        th_opts.use_wkv32 = true;
        th_opts.chunk_load = true;
        th_opts.cmix_sparse = opts.cmix_sparse;
        th_opts.duplex_cfg.keep_ln0_unfolded = true;
        thinker = std::make_unique<LightningThinkerEngine>(th_opts);

        // Prime L1 VRAM cache with canonical RWKV-7 G1 spoken format (ends with \n\n ready for User:)
        const std::string sys_text =
            "User: " + opts.system_prompt +
            "\n\nAssistant: <think>\n</think>好呀，我是纳西妲！有什么想聊的随时跟我说吧。\n\n";
        const auto sys_toks_i32 = tokenizer.encode(sys_text);
        std::vector<int64_t> sys_toks(sys_toks_i32.begin(), sys_toks_i32.end());
        thinker->cache_system_prompt("conv_sys", sys_toks);
        sess = thinker->create_session("conv_sys");
        has_prior_turn = true;
        ended_with_double_nl = true;

        // Warmup one prefill+decode on temporary session so CUDA kernels are hot
        {
            auto warm_sess = thinker->create_session("conv_sys");
            std::vector<float> warm_logits;
            const auto wt = tokenizer.encode("User: 你好\n\nAssistant: <think></think");
            std::vector<int64_t> wt64(wt.begin(), wt.end());
            thinker->forward_tokens_prefill(warm_sess, wt64, warm_logits);
            thinker->destroy_session(warm_sess);
        }

        llm_thread = std::thread([this]() { llm_worker_loop(); });
        tts_thread = std::thread([this]() { tts_worker_loop(); });
    }

    ~Impl() {
        stop_workers.store(true);
        turn_epoch.fetch_add(1);
        llm_cv.notify_all();
        out_cv.notify_all();
        if (llm_thread.joinable()) llm_thread.join();
        if (tts_thread.joinable()) tts_thread.join();

        if (sess && thinker) thinker->destroy_session(sess);
        if (online_stream && api.DestroyOnlineStream) api.DestroyOnlineStream(online_stream);
        if (online_rec && api.DestroyOnlineRec) api.DestroyOnlineRec(online_rec);
        if (sense_rec && api.DestroyOfflineRec) api.DestroyOfflineRec(sense_rec);
        if (vad && api.DestroyVad) api.DestroyVad(vad);
        if (tts && api.DestroyTts) api.DestroyTts(tts);
        if (api.sherpa_handle) ::dlclose(api.sherpa_handle);
        if (api.ort_handle) ::dlclose(api.ort_handle);
    }

    void wait_llm_idle() {
        std::unique_lock<std::mutex> lk(llm_mtx);
        llm_cv.wait(lk, [this]() { return !llm_busy.load() && !has_pending_llm_job; });
    }

    void reset_online_stream() {
        if (online_rec && api.DestroyOnlineStream && api.CreateOnlineStream) {
            if (online_stream) api.DestroyOnlineStream(online_stream);
            online_stream = api.CreateOnlineStream(online_rec);
        }
        last_partial_user.clear();
    }

    void reset_all() {
        turn_epoch.fetch_add(1);
        out_cv.notify_all();
        wait_llm_idle();

        {
            std::lock_guard<std::mutex> lk(llm_mtx);
            thinker->reset_session_to_cached_prompt(sess, "conv_sys");
            has_prior_turn = true;
            ended_with_double_nl = true;
            needs_rollback = false;
            rollback_spoken_text.clear();
        }
        {
            std::lock_guard<std::mutex> lk(out_mtx);
            delta_text_fifo.clear();
            tts_queue.clear();
            audio_chunks.clear();
            spoken_text_this_turn.clear();
            emitted_bos_this_turn = false;
        }
        vad_carry.clear();
        vad_was_active = false;
        active_barge_streak = 0;
        was_playing = false;
        awaiting_first_audio_ttfa = false;
        latest_ttfa_ms = 0.0f;
        if (vad) api.VadReset(vad);
        reset_online_stream();
    }

    const SherpaOnnxGeneratedAudio* synthesize_clause(const std::string& text, uint64_t epoch, int num_steps) {
        const size_t n_cp = count_utf8_cp(text);
        const float eff_speed = (is_zipvoice && n_cp <= 5) ? (opts.tts_speed * 0.90f) : opts.tts_speed;
        if (api.TtsGenerateCfg) {
            SherpaOnnxGenerationConfig gc;
            std::memset(&gc, 0, sizeof(gc));
            gc.speed = eff_speed;
            gc.sid = opts.tts_speaker_id;
            gc.silence_scale = 0.22f;
            if (is_zipvoice) {
                gc.reference_audio = ref_samples.data();
                gc.reference_audio_len = static_cast<int32_t>(ref_samples.size());
                gc.reference_sample_rate = ref_sr;
                gc.reference_text = opts.tts_ref_text.c_str();
                gc.num_steps = std::max(2, num_steps);
            }
            TtsProgressCtx ctx{this, epoch};
            return api.TtsGenerateCfg(tts, text.c_str(), &gc, &Impl::on_tts_progress, &ctx);
        }
        return api.TtsGenerate(tts, text.c_str(), opts.tts_speaker_id, eff_speed);
    }

    void enqueue_tts_clause(uint64_t epoch, int& clause_idx, const std::string& raw_clause, bool end_sentence) {
        const std::string tts_str = clean_llm_clause_for_tts(raw_clause, end_sentence);
        if (tts_str.empty()) return;
        TtsJob job;
        job.epoch = epoch;
        job.clause_idx = clause_idx++;
        job.display_text = trim_ws(raw_clause);
        job.tts_text = tts_str;
        {
            std::lock_guard<std::mutex> lk(out_mtx);
            if (epoch != turn_epoch.load()) return;
            tts_queue.push_back(std::move(job));
        }
        out_cv.notify_all();
    }

    void llm_worker_loop() {
        std::mt19937 rng(opts.seed);
        while (!stop_workers.load()) {
            std::string user_text;
            uint64_t my_epoch = 0;
            {
                std::unique_lock<std::mutex> lk(llm_mtx);
                llm_cv.wait(lk, [this]() { return stop_workers.load() || has_pending_llm_job; });
                if (stop_workers.load()) break;
                user_text = std::move(pending_user_turn_text);
                my_epoch = pending_user_turn_epoch;
                has_pending_llm_job = false;
                llm_busy.store(true);
            }

            if (my_epoch == turn_epoch.load() && !user_text.empty()) {
                run_single_llm_turn(user_text, my_epoch, rng);
            }

            {
                std::lock_guard<std::mutex> lk(llm_mtx);
                llm_busy.store(false);
            }
            llm_cv.notify_all();
            out_cv.notify_all();
        }
    }

    void run_single_llm_turn(const std::string& user_text, uint64_t my_epoch, std::mt19937& rng) {
        std::string prompt;
        {
            std::lock_guard<std::mutex> lk(llm_mtx);
            if (needs_rollback) {
                if (rollback_spoken_text.empty()) {
                    // Interrupted before a single syllable was played -> restore pre-turn state cleanly
                    thinker->reset_session_to_cached_prompt(sess, "pre_user_turn");
                    prompt = (has_prior_turn ? (ended_with_double_nl ? "" : "\n\n") : "\n\n") +
                             std::string("User: ") + user_text + "\n\nAssistant: <think></think";
                } else {
                    thinker->reset_session_to_cached_prompt(sess, "turn_assistant_start");
                    prompt = rollback_spoken_text + "\n\nUser: " + user_text + "\n\nAssistant: <think></think";
                }
                needs_rollback = false;
                rollback_spoken_text.clear();
                has_prior_turn = true;
            } else if (!has_prior_turn) {
                thinker->snapshot_session(sess, "pre_user_turn");
                prompt = "\n\nUser: " + user_text + "\n\nAssistant: <think></think";
                has_prior_turn = true;
            } else {
                thinker->snapshot_session(sess, "pre_user_turn");
                prompt = (ended_with_double_nl ? "" : "\n\n") +
                         std::string("User: ") + user_text + "\n\nAssistant: <think></think";
            }
            ended_with_double_nl = false;
        }

        const auto prompt_i32 = tokenizer.encode(prompt);
        std::vector<int64_t> prompt_i64(prompt_i32.begin(), prompt_i32.end());
        std::vector<float> logits;
        thinker->forward_tokens_prefill(sess, prompt_i64, logits);

        std::unordered_map<int32_t, int> recent_counts;
        bool passed_think_close = false;
        bool snapshotted_turn_start = false;
        std::string header_accum;
        std::string raw_reply;
        std::string clause_buf;
        std::string held_piece;
        int32_t held_tok = 0;
        int clause_idx = 0;

        auto emit_visible = [&](int32_t tok_id, const std::string& vis) {
            if (vis.empty()) return;
            std::string clean_vis = vis;
            for (char& ch : clean_vis) {
                if (ch == '\n' || ch == '\r') ch = ' ';
            }
            clause_buf += clean_vis;
            {
                std::lock_guard<std::mutex> lk(out_mtx);
                if (my_epoch == turn_epoch.load()) {
                    delta_text_fifo.emplace_back(tok_id, clean_vis);
                }
            }
            out_cv.notify_all();
        };

        const int max_steps = std::max(24, opts.max_new_tokens);
        for (int step = 0; step < max_steps; ++step) {
            if (stop_workers.load() || my_epoch != turn_epoch.load()) {
                return;
            }

            const int32_t tok = sample_logits_top_p(
                logits,
                recent_counts,
                temperature.load(),
                top_p.load(),
                rep_penalty.load(),
                rng
            );
            if (tok <= 0) {
                break;
            }

            const std::string piece = tokenizer.decode(std::vector<int>{static_cast<int>(tok)});

            if (!passed_think_close) {
                header_accum += piece;
                thinker->reference_decode_step(sess, tok, logits);
                const size_t gt_pos = header_accum.find('>');
                if (gt_pos != std::string::npos) {
                    std::string rem = header_accum.substr(gt_pos + 1);
                    while (!rem.empty() && (rem.front() == '\n' || rem.front() == '\r' || rem.front() == ' ')) {
                        rem.erase(rem.begin());
                    }
                    passed_think_close = true;
                    thinker->snapshot_session(sess, "turn_assistant_start");
                    snapshotted_turn_start = true;
                    if (!rem.empty()) {
                        raw_reply += rem;
                        emit_visible(tok, rem);
                    }
                } else if (step >= 6) {
                    passed_think_close = true;
                    thinker->snapshot_session(sess, "turn_assistant_start");
                    snapshotted_turn_start = true;
                }
                continue;
            }

            const std::string candidate = raw_reply + piece;
            const size_t dnl = candidate.find("\n\n");
            const size_t u_tag = candidate.find("User:");
            const size_t sys_tag = candidate.find("System:");
            if (dnl != std::string::npos || u_tag != std::string::npos || sys_tag != std::string::npos) {
                size_t cut = candidate.size();
                if (dnl != std::string::npos) cut = std::min(cut, dnl);
                if (u_tag != std::string::npos) cut = std::min(cut, u_tag);
                if (sys_tag != std::string::npos) cut = std::min(cut, sys_tag);

                // Emit any safe prefix before the stop sequence (excluding held "User"/"\n")
                const size_t prev_emitted_end = raw_reply.size() - held_piece.size();
                if (cut > prev_emitted_end) {
                    const std::string safe_tail = candidate.substr(prev_emitted_end, cut - prev_emitted_end);
                    emit_visible(tok, safe_tail);
                }
                held_piece.clear();

                if (dnl != std::string::npos && dnl <= cut) {
                    thinker->reference_decode_step(sess, tok, logits);
                    std::lock_guard<std::mutex> lk(llm_mtx);
                    ended_with_double_nl = true;
                }
                break;
            }

            raw_reply = candidate;
            recent_counts[tok] += 1;
            thinker->reference_decode_step(sess, tok, logits);

            // Hold back potential stop-sequence prefixes ("\n", "User", " User", "System") by 1 step
            // so they never leak into spoken text or TTS!
            const std::string combined_hold = held_piece + piece;
            if (ends_with_any_str(combined_hold, {"\n", "\r", "User", " User", "System", " System"})) {
                held_piece = combined_hold;
                held_tok = tok;
                continue;
            }
            if (!held_piece.empty()) {
                emit_visible(held_tok, held_piece);
                held_piece.clear();
            }
            emit_visible(tok, piece);

            // Ultra-fast First-Clause Dispatch:
            // Clause #0 dispatches at the very first punctuation (>=2 chars) OR >=8 safe chars (~25ms LLM!)
            // Subsequent clauses dispatch at explicit punctuation (>=5 chars) or >=24 safe chars.
            const size_t cp_len = count_utf8_cp(trim_ws(clause_buf));
            const bool has_punct = ends_with_clause_punct(clause_buf);
            const bool safe_end = !ends_with_dangling_prefix(clause_buf);
            const bool flush_first = (clause_idx == 0) &&
                                     ((has_punct && cp_len >= 5) || (cp_len >= 9 && safe_end));
            const bool flush_later = (clause_idx > 0) &&
                                     ((has_punct && cp_len >= 5) || (cp_len >= 24 && safe_end));

            if (flush_first || flush_later) {
                const bool end_sent = ends_with_any_str(clause_buf, {"。", "？", "！", ".", "?", "!"});
                enqueue_tts_clause(my_epoch, clause_idx, clause_buf, end_sent);
                clause_buf.clear();
            }
        }

        if (!snapshotted_turn_start) {
            thinker->snapshot_session(sess, "turn_assistant_start");
        }
        if (!trim_ws(clause_buf).empty() && my_epoch == turn_epoch.load()) {
            enqueue_tts_clause(my_epoch, clause_idx, clause_buf, true);
            clause_buf.clear();
        }
    }

    void tts_worker_loop() {
        while (!stop_workers.load()) {
            TtsJob job;
            {
                std::unique_lock<std::mutex> lk(out_mtx);
                out_cv.wait(lk, [this]() { return stop_workers.load() || !tts_queue.empty(); });
                if (stop_workers.load()) break;
                job = std::move(tts_queue.front());
                tts_queue.pop_front();
                tts_busy.store(true);
            }

            if (job.epoch == turn_epoch.load() && !job.tts_text.empty()) {
                // Fast 2-step flow-matching on Clause #0 (~100ms), 3-step on subsequent clauses
                const int steps = (job.clause_idx == 0) ? 2 : 3;
                const SherpaOnnxGeneratedAudio* audio = synthesize_clause(job.tts_text, job.epoch, steps);
                if (audio != nullptr) {
                    if (audio->samples != nullptr && audio->n > 0 && job.epoch == turn_epoch.load()) {
                        const int n = audio->n;
                        const int lead_pad = (job.clause_idx == 0) ? 240 : 480; // 10ms on first clause!
                        const int tail_pad = 1200; // 50ms natural breath
                        int first = 0;
                        while (first < n && std::fabs(audio->samples[first]) < 0.0015f) ++first;
                        int last = n - 1;
                        while (last > first && std::fabs(audio->samples[last]) < 0.0015f) --last;
                        if (first <= last) {
                            const int beg = std::max(0, first - lead_pad);
                            const int end = std::min(n, last + tail_pad);
                            AudioClauseChunk chunk;
                            chunk.epoch = job.epoch;
                            chunk.codepoints = split_utf8_codepoints(job.display_text);
                            chunk.pcm.assign(audio->samples + beg, audio->samples + end);
                            {
                                std::lock_guard<std::mutex> lk(out_mtx);
                                if (job.epoch == turn_epoch.load()) {
                                    audio_chunks.push_back(std::move(chunk));
                                }
                            }
                        }
                    }
                    api.DestroyTtsAudio(audio);
                }
            }

            {
                std::lock_guard<std::mutex> lk(out_mtx);
                tts_busy.store(false);
            }
            out_cv.notify_all();
        }
    }

    std::string transcribe_segment_sensevoice(const float* samples, int32_t n, std::string& event_out) {
        event_out.clear();
        if (!sense_rec || !samples || n <= 0) return "";
        const auto* s = api.CreateOfflineStream(sense_rec);
        api.AcceptOffline(s, kInputSampleRate, samples, n);
        api.DecodeOffline(sense_rec, s);
        const auto* r = api.GetOfflineResult(s);
        std::string txt = (r && r->text) ? strip_sensevoice_tags(r->text) : "";
        if (r && r->event) {
            event_out = r->event;
        }
        if (r) api.DestroyOfflineResult(r);
        api.DestroyOfflineStream(s);
        return txt;
    }

    void trigger_barge_in_cutoff(float* out_pcm_1920, ConvDuplexStepResult& out) {
        turn_epoch.fetch_add(1);
        out_cv.notify_all();
        wait_llm_idle();

        bool had_audio = false;
        std::string spoken_prefix;
        {
            std::lock_guard<std::mutex> lk(out_mtx);
            spoken_prefix = spoken_text_this_turn;
            delta_text_fifo.clear();
            tts_queue.clear();
            if (!audio_chunks.empty() && out_pcm_1920 != nullptr) {
                size_t filled = 0;
                while (filled < kOutputFrameSamples && !audio_chunks.empty()) {
                    auto& front = audio_chunks.front();
                    const size_t avail = front.pcm.size() - front.sample_cursor;
                    const size_t take = std::min<size_t>(kOutputFrameSamples - filled, avail);
                    std::copy_n(front.pcm.data() + front.sample_cursor, take, out_pcm_1920 + filled);
                    filled += take;
                    front.sample_cursor += take;
                    if (front.sample_cursor >= front.pcm.size()) audio_chunks.pop_front();
                }
                std::fill(out_pcm_1920 + filled, out_pcm_1920 + kOutputFrameSamples, 0.0f);
                had_audio = (filled > 0);
            }
            audio_chunks.clear();
            spoken_text_this_turn.clear();
            emitted_bos_this_turn = false;
        }
        {
            std::lock_guard<std::mutex> lk(llm_mtx);
            needs_rollback = true;
            rollback_spoken_text = std::move(spoken_prefix);
        }
        awaiting_first_audio_ttfa = false;

        if (had_audio || was_playing) {
            if (out_pcm_1920 != nullptr) {
                if (!had_audio) std::fill_n(out_pcm_1920, kOutputFrameSamples, 0.0f);
                apply_cosine_fade_out(out_pcm_1920, kFadeOutSamples);
                std::fill(out_pcm_1920 + kFadeOutSamples, out_pcm_1920 + kOutputFrameSamples, 0.0f);
            }
            was_playing = false;
            out.is_silent = false;
            out.trigger_fade_out = true;
            out.token_id = to_id(ControlToken::kAgentEos);
        } else {
            if (out_pcm_1920 != nullptr) {
                std::fill_n(out_pcm_1920, kOutputFrameSamples, 0.0f);
            }
            was_playing = false;
            out.is_silent = true;
            out.trigger_fade_out = false;
            out.token_id = to_id(ControlToken::kDuplexSil);
        }
    }

    void dispatch_completed_user_segment(const float* samples, int32_t n, ConvDuplexStepResult& out) {
        const auto seg_pop_tp = std::chrono::steady_clock::now();
        const float dur_s = static_cast<float>(n) / static_cast<float>(kInputSampleRate);
        std::string event_tag;
        const std::string user_txt = transcribe_segment_sensevoice(samples, n, event_tag);
        reset_online_stream();

        if (user_txt.empty() || is_short_noise_hallucination(user_txt, dur_s)) {
            return;
        }
        if (!event_tag.empty() && event_tag != "<|Speech|>" && event_tag != "Speech" &&
            count_cjk_chars(user_txt) == 0 && count_ascii_alnum(user_txt) < 4) {
            return;
        }

        // Backchannel tolerance: if Agent is actively speaking and user only uttered a short filler ("嗯"/"对"),
        // keep speaking smoothly without interrupting!
        if (was_playing && dur_s < 0.55f && is_pure_backchannel_text(user_txt)) {
            return;
        }

        // Valid user conversational turn!
        out.user_is_final = true;
        out.user_text = user_txt;

        // Honest end-of-speech timestamp (includes VAD silence tail + SenseVoice + LLM + TTS!)
        speech_end_tp = seg_pop_tp -
            std::chrono::milliseconds(static_cast<int>(opts.vad_min_silence_s * 1000.0f));
        awaiting_first_audio_ttfa = true;

        const uint64_t next_ep = turn_epoch.fetch_add(1) + 1;
        out_cv.notify_all();
        wait_llm_idle();

        {
            std::lock_guard<std::mutex> lk(out_mtx);
            if (!spoken_text_this_turn.empty() && was_playing) {
                std::lock_guard<std::mutex> llk(llm_mtx);
                needs_rollback = true;
                rollback_spoken_text = spoken_text_this_turn;
            }
            delta_text_fifo.clear();
            tts_queue.clear();
            audio_chunks.clear();
            spoken_text_this_turn.clear();
            emitted_bos_this_turn = false;
        }
        was_playing = false;

        {
            std::lock_guard<std::mutex> lk(llm_mtx);
            pending_user_turn_text = user_txt;
            pending_user_turn_epoch = next_ep;
            has_pending_llm_job = true;
        }
        llm_cv.notify_one();
    }

    void process_step(const float* in_pcm_1280, float* out_pcm_1920, ConvDuplexStepResult& out) {
        const auto t0 = std::chrono::steady_clock::now();
        const double dt_since_prev_ms = (last_step_tp.time_since_epoch().count() > 0)
            ? std::chrono::duration<double, std::milli>(t0 - last_step_tp).count()
            : 80.0;
        last_step_tp = t0;

        out = ConvDuplexStepResult{};
        out.token_id = to_id(ControlToken::kDuplexSil);
        out.tool_token_id = to_id(ControlToken::kToolPad);
        out.last_ttfa_ms = latest_ttfa_ms;

        // 1. Compute frame RMS & feed Silero VAD in 512-sample windows
        double sq = 0.0;
        if (in_pcm_1280 != nullptr) {
            for (int i = 0; i < kInputFrameSamples; ++i) {
                sq += static_cast<double>(in_pcm_1280[i]) * in_pcm_1280[i];
            }
            vad_carry.insert(vad_carry.end(), in_pcm_1280, in_pcm_1280 + kInputFrameSamples);
        }
        const float in_rms = static_cast<float>(std::sqrt(sq / static_cast<double>(kInputFrameSamples)));

        while (vad_carry.size() >= 512) {
            api.VadAccept(vad, vad_carry.data(), 512);
            vad_carry.erase(vad_carry.begin(), vad_carry.begin() + 512);
        }
        const bool vad_speech_now = (api.VadDetected(vad) != 0);

        // 2. Live partial streaming Zipformer preview while speech is active
        if (online_rec && online_stream && (vad_speech_now || vad_was_active) && in_pcm_1280 != nullptr) {
            api.AcceptOnline(online_stream, kInputSampleRate, in_pcm_1280, kInputFrameSamples);
            while (api.IsOnlineReady(online_rec, online_stream)) {
                api.DecodeOnline(online_rec, online_stream);
            }
            const auto* or_res = api.GetOnlineResult(online_rec, online_stream);
            if (or_res && or_res->text) {
                const std::string ptxt = trim_ws(or_res->text);
                if (!ptxt.empty() && ptxt != last_partial_user) {
                    last_partial_user = ptxt;
                    out.user_is_final = false;
                    out.user_text = ptxt;
                }
            }
            if (or_res) api.DestroyOnlineResult(or_res);
        }
        vad_was_active = vad_speech_now;

        // 3. Barge-In vs Backchannel check while Agent is actively speaking
        bool agent_active_now = was_playing;
        if (!agent_active_now) {
            std::lock_guard<std::mutex> lk(out_mtx);
            agent_active_now = !audio_chunks.empty() || !tts_queue.empty() || tts_busy.load() || llm_busy.load();
        }
        if (agent_active_now && opts.barge_in_frames > 0) {
            const bool foreground_voice = (in_rms >= opts.barge_in_rms) ||
                                          (vad_speech_now && in_rms >= 0.025f);
            active_barge_streak = foreground_voice ? (active_barge_streak + 1) : 0;
            if (active_barge_streak >= opts.barge_in_frames) {
                active_barge_streak = 0;
                trigger_barge_in_cutoff(out_pcm_1920, out);
                const auto t1 = std::chrono::steady_clock::now();
                out.step_latency_ms = static_cast<float>(
                    std::chrono::duration<double, std::milli>(t1 - t0).count()
                );
                return;
            }
        } else {
            active_barge_streak = 0;
        }

        // 4. Drain any completed speech segments from Silero VAD -> SenseVoice -> RWKV-7 2.9B
        while (!api.VadEmpty(vad)) {
            const SherpaOnnxSpeechSegment* seg = api.VadFront(vad);
            if (seg && seg->samples && seg->n > 0) {
                dispatch_completed_user_segment(seg->samples, seg->n, out);
            }
            if (seg) api.DestroySegment(seg);
            api.VadPop(vad);
        }

        // 5. If caller is running faster-than-realtime (e.g. unpaced batch eval), yield briefly (~8ms)
        //    so background LLM/TTS workers make steady progress while keeping step_ms << 80ms!
        if (dt_since_prev_ms < 15.0) {
            std::unique_lock<std::mutex> lk(out_mtx);
            if (delta_text_fifo.empty() && audio_chunks.empty() &&
                (llm_busy.load() || has_pending_llm_job || tts_busy.load() || !tts_queue.empty())) {
                out_cv.wait_for(lk, std::chrono::milliseconds(8));
            }
        }

        // 6. Pop streaming Agent text & 1920-sample (80ms @ 24kHz) PCM audio
        size_t n_pcm = 0;
        bool fifo_empty_after = true;
        bool more_coming = false;
        {
            std::lock_guard<std::mutex> lk(out_mtx);
            if (!emitted_bos_this_turn && (!delta_text_fifo.empty() || !audio_chunks.empty())) {
                emitted_bos_this_turn = true;
                out.token_id = to_id(ControlToken::kAgentBos);
            }
            while (!delta_text_fifo.empty()) {
                out.token_id = delta_text_fifo.front().first;
                out.agent_delta_text += delta_text_fifo.front().second;
                delta_text_fifo.pop_front();
            }

            if (out_pcm_1920 != nullptr) {
                while (n_pcm < kOutputFrameSamples && !audio_chunks.empty()) {
                    auto& chunk = audio_chunks.front();
                    const size_t avail = chunk.pcm.size() - chunk.sample_cursor;
                    const size_t take = std::min<size_t>(kOutputFrameSamples - n_pcm, avail);
                    std::copy_n(chunk.pcm.data() + chunk.sample_cursor, take, out_pcm_1920 + n_pcm);
                    chunk.sample_cursor += take;
                    n_pcm += take;

                    // Advance exact spoken UTF-8 prefix proportional to samples played
                    if (!chunk.codepoints.empty() && chunk.pcm.size() > 0) {
                        const size_t target_cp = std::min(
                            chunk.codepoints.size(),
                            (chunk.codepoints.size() * chunk.sample_cursor + chunk.pcm.size() / 2) / chunk.pcm.size()
                        );
                        while (chunk.committed_cp < target_cp) {
                            spoken_text_this_turn += chunk.codepoints[chunk.committed_cp++];
                        }
                    }

                    if (chunk.sample_cursor >= chunk.pcm.size()) {
                        while (chunk.committed_cp < chunk.codepoints.size()) {
                            spoken_text_this_turn += chunk.codepoints[chunk.committed_cp++];
                        }
                        audio_chunks.pop_front();
                    }
                }
                std::fill(out_pcm_1920 + n_pcm, out_pcm_1920 + kOutputFrameSamples, 0.0f);
            }

            fifo_empty_after = audio_chunks.empty();
            more_coming = !tts_queue.empty() || tts_busy.load() || llm_busy.load() || has_pending_llm_job;
        }

        if (n_pcm > 0) {
            if (awaiting_first_audio_ttfa) {
                awaiting_first_audio_ttfa = false;
                const double ttfa = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - speech_end_tp
                ).count();
                latest_ttfa_ms = static_cast<float>(std::max(1.0, ttfa));
                out.last_ttfa_ms = latest_ttfa_ms;
            }

            if (!was_playing && out_pcm_1920 != nullptr) {
                constexpr int kFadeIn = 120; // 5ms smooth onset
                const int lim = std::min<int>(kFadeIn, static_cast<int>(n_pcm));
                for (int i = 0; i < lim; ++i) {
                    const float g = 0.5f * (1.0f - std::cos(3.14159265358979323846f *
                                    static_cast<float>(i) / static_cast<float>(kFadeIn)));
                    out_pcm_1920[i] *= g;
                }
            }
            was_playing = true;
            out.is_silent = false;

            if (fifo_empty_after && !more_coming) {
                if (out_pcm_1920 != nullptr) {
                    const int fade_n = std::min<int>(kFadeOutSamples, static_cast<int>(n_pcm));
                    apply_cosine_fade_out(out_pcm_1920 + (static_cast<int>(n_pcm) - fade_n), fade_n);
                }
                was_playing = false;
                out.trigger_fade_out = true;
                if (out.agent_delta_text.empty()) {
                    out.token_id = to_id(ControlToken::kAgentEos);
                }
                std::lock_guard<std::mutex> lk(out_mtx);
                spoken_text_this_turn.clear();
                emitted_bos_this_turn = false;
            }
        } else {
            if (out_pcm_1920 != nullptr) {
                std::fill_n(out_pcm_1920, kOutputFrameSamples, 0.0f);
            }
            was_playing = false;
            out.is_silent = true;
            out.trigger_fade_out = false;
        }

        const auto t1 = std::chrono::steady_clock::now();
        out.step_latency_ms = static_cast<float>(
            std::chrono::duration<double, std::milli>(t1 - t0).count()
        );
    }
};

ConversationalDuplexEngine::ConversationalDuplexEngine(const ConvDuplexOptions& opts)
    : impl_(std::make_unique<Impl>(opts)) {}

ConversationalDuplexEngine::~ConversationalDuplexEngine() = default;

void ConversationalDuplexEngine::reset() {
    impl_->reset_all();
}

void ConversationalDuplexEngine::set_sampling_params(float temperature, float top_p, float rep_penalty) {
    impl_->temperature.store(std::clamp(temperature, 0.0f, 2.0f));
    impl_->top_p.store(std::clamp(top_p, 0.05f, 1.0f));
    impl_->rep_penalty.store(std::clamp(rep_penalty, 1.0f, 2.0f));
}

void ConversationalDuplexEngine::step_80ms(
    const float* in_pcm_1280_16k,
    float* out_pcm_1920_24k,
    ConvDuplexStepResult& out
) {
    impl_->process_step(in_pcm_1280_16k, out_pcm_1920_24k, out);
}

void ConversationalDuplexEngine::flush_input() {
    if (impl_->vad) {
        impl_->api.VadFlush(impl_->vad);
    }
}

bool ConversationalDuplexEngine::has_pending_work() {
    std::lock_guard<std::mutex> lk(impl_->out_mtx);
    return !impl_->api.VadEmpty(impl_->vad) ||
           impl_->llm_busy.load() ||
           impl_->has_pending_llm_job ||
           impl_->tts_busy.load() ||
           !impl_->tts_queue.empty() ||
           !impl_->audio_chunks.empty() ||
           !impl_->delta_text_fifo.empty();
}

#else

struct ConversationalDuplexEngine::Impl {};
ConversationalDuplexEngine::ConversationalDuplexEngine(const ConvDuplexOptions&) {
    throw std::runtime_error("ConversationalDuplexEngine requires HAVE_SHERPA_ONNX_HEADER and HAVE_RWKV_LIGHTNING_CUDA");
}
ConversationalDuplexEngine::~ConversationalDuplexEngine() = default;
void ConversationalDuplexEngine::reset() {}
void ConversationalDuplexEngine::set_sampling_params(float, float, float) {}
void ConversationalDuplexEngine::step_80ms(const float*, float* pcm, ConvDuplexStepResult& out) {
    out = ConvDuplexStepResult{};
    if (pcm) std::fill_n(pcm, kOutputFrameSamples, 0.0f);
}
void ConversationalDuplexEngine::flush_input() {}
bool ConversationalDuplexEngine::has_pending_work() { return false; }

#endif

} // namespace duplex
