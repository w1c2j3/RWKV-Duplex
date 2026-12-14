#include "duplex/kokoro_talker.hpp"
#include "duplex/audio_frontend.hpp"
#include "duplex/wav_io.hpp"

#ifdef HAVE_SHERPA_ONNX_HEADER
#include "sherpa-onnx/c-api/c-api.h"
#endif

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace duplex {
namespace {

size_t count_utf8_codepoints(const std::string& s) {
    size_t n = 0;
    for (unsigned char b : s) {
        if ((b & 0xC0) != 0x80) ++n;
    }
    return n;
}

bool ends_with_any(const std::string& s, std::initializer_list<const char*> suffixes) {
    for (const char* p : suffixes) {
        const size_t plen = std::strlen(p);
        if (s.size() >= plen && s.compare(s.size() - plen, plen, p) == 0) {
            return true;
        }
    }
    return false;
}

bool ends_with_explicit_punct(const std::string& s) {
    return ends_with_any(s, {"，", "。", "？", "！", "；", ",", ".", "?", "!", ";"});
}

// True sentence-final conversational modal particles (never "的" or "了", which appear mid-phrase).
bool ends_with_modal_particle(const std::string& s) {
    return ends_with_any(s, {"啊", "呀", "呢", "吧", "嘛", "吗", "啦", "哦", "噢"});
}

bool ends_with_unfinished_prefix(const std::string& s) {
    return ends_with_any(s, {
        "不", "没", "第", "很", "太", "最", "更", "把", "被", "给", "在", "比", "的",
        "这", "那", "一", "两", "三", "几", "个", "种", "条", "道", "张", "块", "些",
        "求", "是", "有", "可", "能", "会", "什", "怎", "哪", "样", "分", "之", "点"
    });
}

// Lookahead-free syntax split: if pending_text just entered a new spoken clause connector
// after a grammatical prefix, return byte index right BEFORE that connector (0 if none).
size_t find_connector_split_bytes(const std::string& s, size_t total_chars, size_t min_prefix_chars) {
    if (total_chars >= min_prefix_chars + 1 && s.size() >= 9 &&
        ends_with_any(s, {"的话那", "的话你", "的话我", "的话咱", "完了那", "时候那", "时候你"})) {
        return s.size() - 3; // keep "...的话" in current clause, start next with "那/你/我/咱"
    }
    if (total_chars >= min_prefix_chars + 2 && s.size() >= 12 &&
        ends_with_any(s, {"那么", "然后", "但是", "所以", "因为", "而且", "或者",
                          "其实", "比如", "咱们", "我们", "你们", "他们", "你看"})) {
        const std::string prefix = s.substr(0, s.size() - 6);
        if (!ends_with_unfinished_prefix(prefix)) {
            return s.size() - 6; // start next clause with the 2-char connector
        }
    }
    return 0;
}

void replace_all(std::string& s, const char* from, const char* to) {
    const size_t flen = std::strlen(from);
    const size_t tlen = std::strlen(to);
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, flen, to);
        pos += tlen;
    }
}

std::string sanitize_clause_for_tts(std::string s, bool end_with_period) {
    replace_all(s, "嗯", "");
    replace_all(s, "呃", "");
    while (!s.empty()) {
        if (ends_with_any(s, {"，", "、", "；", ",", ";", " ", "\t", "\n", "\r"})) {
            if (ends_with_any(s, {"，", "、", "；"})) {
                s.erase(s.size() - 3);
            } else {
                s.pop_back();
            }
        } else {
            break;
        }
    }
    if (count_utf8_codepoints(s) < 2) {
        return "";
    }
    if (!ends_with_any(s, {"。", "？", "！", ".", "?", "!"})) {
        s += end_with_period ? "。" : "，";
    }
    return s;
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

} // namespace

#ifdef HAVE_SHERPA_ONNX_HEADER

struct KokoroTalkerEngine::Impl {
    using CreateFn = const SherpaOnnxOfflineTts* (*)(const SherpaOnnxOfflineTtsConfig*);
    using DestroyFn = void (*)(const SherpaOnnxOfflineTts*);
    using GenerateFn = const SherpaOnnxGeneratedAudio* (*)(const SherpaOnnxOfflineTts*, const char*, int32_t, float);
    using GenerateWithCfgFn = const SherpaOnnxGeneratedAudio* (*)(
        const SherpaOnnxOfflineTts*,
        const char*,
        const SherpaOnnxGenerationConfig*,
        SherpaOnnxGeneratedAudioProgressCallbackWithArg,
        void*
    );
    using DestroyAudioFn = void (*)(const SherpaOnnxGeneratedAudio*);

    struct ProgressCtx {
        Impl* self = nullptr;
        uint64_t job_epoch = 0;
    };

    static int32_t on_progress(const float* samples, int32_t n, float p, void* arg) {
        (void)samples;
        (void)n;
        (void)p;
        auto* ctx = static_cast<ProgressCtx*>(arg);
        if (!ctx || !ctx->self) return 1;
        return (!ctx->self->stop_worker.load() && ctx->job_epoch == ctx->self->epoch.load()) ? 1 : 0;
    }

    KokoroTalkerOptions opts;
    bool is_zipvoice = false;
    void* ort_handle = nullptr;
    void* sherpa_handle = nullptr;
    CreateFn fn_create = nullptr;
    DestroyFn fn_destroy = nullptr;
    GenerateFn fn_generate = nullptr;
    GenerateWithCfgFn fn_generate_cfg = nullptr;
    DestroyAudioFn fn_destroy_audio = nullptr;
    const SherpaOnnxOfflineTts* tts = nullptr;

    // Persistent strings & reference prompt buffers
    std::string model_path;
    std::string encoder_path;
    std::string decoder_path;
    std::string vocoder_path;
    std::string voices_path;
    std::string tokens_path;
    std::string data_dir_path;
    std::string lexicon_paths;
    std::string rule_fsts;
    std::vector<float> ref_samples;
    int32_t ref_sr = 24000;

    // Clause accumulation state (accessed on main 12.5 Hz thread)
    std::string pending_text;
    size_t pending_chars = 0;
    int sil_frames_since_text = 0;
    bool enqueued_this_step = false;
    bool saw_eos = false;
    bool was_playing = false;
    std::atomic<bool> pending_barge_in{false};

    // Async TTS worker & PCM FIFO (24 kHz mono)
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::pair<uint64_t, std::string>> job_queue;
    std::deque<float> pcm_fifo;
    std::atomic<uint64_t> epoch{1};
    std::atomic<bool> worker_busy{false};
    std::atomic<bool> stop_worker{false};
    std::thread worker;

    explicit Impl(const KokoroTalkerOptions& o) : opts(o) {
        namespace fs = std::filesystem;
        const std::string lib_dir = find_sherpa_lib_dir(opts.sherpa_lib_dir);
        if (lib_dir.empty()) {
            throw std::runtime_error("KokoroTalkerEngine: could not locate libsherpa-onnx-c-api.so in .venv");
        }
        const std::string ort_so = (fs::path(lib_dir) / "libonnxruntime.so").string();
        const std::string sherpa_so = (fs::path(lib_dir) / "libsherpa-onnx-c-api.so").string();

        ort_handle = ::dlopen(ort_so.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (!ort_handle) {
            throw std::runtime_error(std::string("dlopen libonnxruntime.so failed: ") + ::dlerror());
        }
        sherpa_handle = ::dlopen(sherpa_so.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!sherpa_handle) {
            throw std::runtime_error(std::string("dlopen libsherpa-onnx-c-api.so failed: ") + ::dlerror());
        }

        fn_create = reinterpret_cast<CreateFn>(::dlsym(sherpa_handle, "SherpaOnnxCreateOfflineTts"));
        fn_destroy = reinterpret_cast<DestroyFn>(::dlsym(sherpa_handle, "SherpaOnnxDestroyOfflineTts"));
        fn_generate = reinterpret_cast<GenerateFn>(::dlsym(sherpa_handle, "SherpaOnnxOfflineTtsGenerate"));
        fn_generate_cfg = reinterpret_cast<GenerateWithCfgFn>(
            ::dlsym(sherpa_handle, "SherpaOnnxOfflineTtsGenerateWithConfig"));
        fn_destroy_audio = reinterpret_cast<DestroyAudioFn>(
            ::dlsym(sherpa_handle, "SherpaOnnxDestroyOfflineTtsGeneratedAudio"));
        if (!fn_create || !fn_destroy || (!fn_generate && !fn_generate_cfg) || !fn_destroy_audio) {
            throw std::runtime_error("KokoroTalkerEngine: missing required C API symbols in libsherpa-onnx-c-api.so");
        }

        const fs::path md(opts.model_dir);
        is_zipvoice = fs::exists(md / "encoder.int8.onnx") || fs::exists(md / "encoder.onnx");
        rule_fsts = find_zh_rule_fsts(md);

        SherpaOnnxOfflineTtsConfig cfg;
        std::memset(&cfg, 0, sizeof(cfg));
        cfg.model.num_threads = std::max(1, opts.num_threads);
        cfg.model.provider = "cpu";
        cfg.model.debug = 0;
        if (!rule_fsts.empty()) {
            cfg.rule_fsts = rule_fsts.c_str();
        }
        cfg.max_num_sentences = 1;

        if (is_zipvoice) {
            encoder_path = fs::exists(md / "encoder.int8.onnx")
                ? (md / "encoder.int8.onnx").string()
                : (md / "encoder.onnx").string();
            decoder_path = fs::exists(md / "decoder.int8.onnx")
                ? (md / "decoder.int8.onnx").string()
                : (md / "decoder.onnx").string();
            vocoder_path = (md / "vocos_24khz.onnx").string();
            tokens_path = (md / "tokens.txt").string();
            lexicon_paths = (md / "lexicon.txt").string();
            data_dir_path = fs::exists(md / "espeak-ng-data") ? (md / "espeak-ng-data").string() : "";

            cfg.model.zipvoice.tokens = tokens_path.c_str();
            cfg.model.zipvoice.encoder = encoder_path.c_str();
            cfg.model.zipvoice.decoder = decoder_path.c_str();
            cfg.model.zipvoice.vocoder = vocoder_path.c_str();
            if (!data_dir_path.empty()) {
                cfg.model.zipvoice.data_dir = data_dir_path.c_str();
            }
            cfg.model.zipvoice.lexicon = lexicon_paths.c_str();

            if (opts.ref_wav.empty() || !fs::exists(opts.ref_wav)) {
                throw std::runtime_error("KokoroTalkerEngine (ZipVoice): missing ref_wav " + opts.ref_wav);
            }
            WavAudio w = read_wav_file(opts.ref_wav, true);
            ref_samples = std::move(w.samples);
            ref_sr = w.sample_rate;
        } else {
            model_path = (md / "model.onnx").string();
            voices_path = (md / "voices.bin").string();
            tokens_path = (md / "tokens.txt").string();
            lexicon_paths = (md / "lexicon-zh.txt").string() + "," + (md / "lexicon-us-en.txt").string();

            cfg.model.kokoro.model = model_path.c_str();
            cfg.model.kokoro.voices = voices_path.c_str();
            cfg.model.kokoro.tokens = tokens_path.c_str();
            cfg.model.kokoro.lexicon = lexicon_paths.c_str();
            cfg.model.kokoro.length_scale = 1.0f;
        }

        tts = fn_create(&cfg);
        if (!tts) {
            throw std::runtime_error("KokoroTalkerEngine: SherpaOnnxCreateOfflineTts failed for " + opts.model_dir);
        }

        // Warmup ONNX graph once on startup so first live utterance has zero cold-start lag
        if (const auto* warm = synthesize_once("你好。", epoch.load())) {
            fn_destroy_audio(warm);
        }

        worker = std::thread([this]() { worker_loop(); });
    }

    ~Impl() {
        stop_worker.store(true);
        epoch.fetch_add(1);
        cv.notify_all();
        if (worker.joinable()) worker.join();
        if (tts && fn_destroy) fn_destroy(tts);
        if (sherpa_handle) ::dlclose(sherpa_handle);
        if (ort_handle) ::dlclose(ort_handle);
    }

    const SherpaOnnxGeneratedAudio* synthesize_once(const std::string& text, uint64_t job_epoch) {
        const size_t n_cp = count_utf8_codepoints(text);
        const float eff_speed = (is_zipvoice && n_cp <= 5) ? (opts.speed * 0.86f) : opts.speed;
        if (fn_generate_cfg) {
            SherpaOnnxGenerationConfig gc;
            std::memset(&gc, 0, sizeof(gc));
            gc.speed = eff_speed;
            gc.sid = opts.speaker_id;
            gc.silence_scale = 0.25f;
            if (is_zipvoice) {
                gc.reference_audio = ref_samples.data();
                gc.reference_audio_len = static_cast<int32_t>(ref_samples.size());
                gc.reference_sample_rate = ref_sr;
                gc.reference_text = opts.ref_text.c_str();
                gc.num_steps = std::max(1, opts.num_steps);
            }
            ProgressCtx ctx{this, job_epoch};
            return fn_generate_cfg(tts, text.c_str(), &gc, &Impl::on_progress, &ctx);
        }
        return fn_generate(tts, text.c_str(), opts.speaker_id, opts.speed);
    }

    void worker_loop() {
        while (!stop_worker.load()) {
            std::pair<uint64_t, std::string> job;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [this]() { return stop_worker.load() || !job_queue.empty(); });
                if (stop_worker.load()) break;
                job = std::move(job_queue.front());
                job_queue.pop_front();
                worker_busy.store(true);
            }

            if (job.first == epoch.load() && !job.second.empty()) {
                const SherpaOnnxGeneratedAudio* audio = synthesize_once(job.second, job.first);
                if (audio != nullptr) {
                    if (audio->samples != nullptr && audio->n > 0 && job.first == epoch.load()) {
                        // Trim digital zero while preserving natural conversational breath (~30ms lead, ~65ms tail)
                        const int n = audio->n;
                        const int lead_pad = 720;  // 30ms @ 24kHz
                        const int tail_pad = 1560; // 65ms @ 24kHz
                        int first = 0;
                        while (first < n && std::fabs(audio->samples[first]) < 0.0015f) ++first;
                        int last = n - 1;
                        while (last > first && std::fabs(audio->samples[last]) < 0.0015f) --last;
                        if (first <= last) {
                            const int beg = std::max(0, first - lead_pad);
                            const int end = std::min(n, last + tail_pad);
                            std::lock_guard<std::mutex> lk(mtx);
                            if (job.first == epoch.load()) {
                                pcm_fifo.insert(pcm_fifo.end(), audio->samples + beg, audio->samples + end);
                            }
                        }
                    }
                    fn_destroy_audio(audio);
                }
            }
            worker_busy.store(false);
        }
    }
};

KokoroTalkerEngine::KokoroTalkerEngine(const KokoroTalkerOptions& opts)
    : impl_(std::make_unique<Impl>(opts)) {}

KokoroTalkerEngine::~KokoroTalkerEngine() = default;

void KokoroTalkerEngine::reset_state() {
    auto& s = *impl_;
    s.epoch.fetch_add(1);
    s.pending_text.clear();
    s.pending_chars = 0;
    s.sil_frames_since_text = 0;
    s.enqueued_this_step = false;
    s.saw_eos = false;
    s.was_playing = false;
    s.pending_barge_in.store(false);
    std::lock_guard<std::mutex> lk(s.mtx);
    s.job_queue.clear();
    s.pcm_fifo.clear();
}

void KokoroTalkerEngine::request_barge_in() noexcept {
    impl_->pending_barge_in.store(true);
}

void KokoroTalkerEngine::enqueue_utf8_text(const std::string& utf8) {
    if (utf8.empty()) return;
    auto& s = *impl_;
    s.pending_text += utf8;
    s.pending_chars += count_utf8_codepoints(utf8);
    s.sil_frames_since_text = 0;
    s.enqueued_this_step = true;
}

void KokoroTalkerEngine::step(
    const __half* /*d_thinker_hidden*/,
    int32_t text_token,
    TalkerFrameOutput& out,
    float* host_pcm_1920_out,
    cudaStream_t /*stream*/
) {
    auto& s = *impl_;
    out.mimi_codes.fill(0);

    // 1. Immediate barge-in fade-out & queue flush
    if (s.pending_barge_in.exchange(false)) {
        s.epoch.fetch_add(1);
        s.pending_text.clear();
        s.pending_chars = 0;
        s.sil_frames_since_text = 0;
        s.enqueued_this_step = false;
        s.saw_eos = false;

        bool had_audio = false;
        {
            std::lock_guard<std::mutex> lk(s.mtx);
            s.job_queue.clear();
            if (!s.pcm_fifo.empty() && host_pcm_1920_out != nullptr) {
                const size_t take = std::min<size_t>(kOutputFrameSamples, s.pcm_fifo.size());
                for (size_t i = 0; i < take; ++i) {
                    host_pcm_1920_out[i] = s.pcm_fifo[i];
                }
                std::fill(host_pcm_1920_out + take, host_pcm_1920_out + kOutputFrameSamples, 0.0f);
                had_audio = true;
            }
            s.pcm_fifo.clear();
        }
        if (had_audio || s.was_playing) {
            if (host_pcm_1920_out != nullptr) {
                if (!had_audio) std::fill_n(host_pcm_1920_out, kOutputFrameSamples, 0.0f);
                apply_cosine_fade_out(host_pcm_1920_out, kFadeOutSamples);
                std::fill(host_pcm_1920_out + kFadeOutSamples, host_pcm_1920_out + kOutputFrameSamples, 0.0f);
            }
            s.was_playing = false;
            out.is_silent = false;
            out.trigger_fade_out = true;
            return;
        }
        if (host_pcm_1920_out != nullptr) {
            std::fill_n(host_pcm_1920_out, kOutputFrameSamples, 0.0f);
        }
        s.was_playing = false;
        out.is_silent = true;
        out.trigger_fade_out = false;
        return;
    }

    // 2. Conversational syntax-aware clause detection & background dispatch
    if (!s.enqueued_this_step) {
        ++s.sil_frames_since_text;
    }
    s.enqueued_this_step = false;
    if (text_token == to_id(ControlToken::kAgentEos) && s.pending_chars > 0) {
        s.saw_eos = true;
    }

    if (s.pending_chars > 0) {
        bool idle_now = false;
        {
            std::lock_guard<std::mutex> lk(s.mtx);
            idle_now = s.pcm_fifo.empty() && s.job_queue.empty() && !s.worker_busy.load();
        }
        const bool safe_end = !ends_with_unfinished_prefix(s.pending_text);
        const size_t conn_split = find_connector_split_bytes(
            s.pending_text, s.pending_chars, idle_now ? 6 : 7);

        const bool punct_flush = (s.pending_chars >= 3) && ends_with_explicit_punct(s.pending_text);
        const bool eos_flush = s.saw_eos && ((s.pending_chars >= 3 && safe_end) || s.sil_frames_since_text >= 5);
        const bool modal_flush = (idle_now ? (s.pending_chars >= 5) : (s.pending_chars >= 8)) &&
                                 ends_with_modal_particle(s.pending_text);
        const int pause_need = idle_now ? 5 : 7;
        const bool pause_flush = (s.pending_chars >= 3 && safe_end && s.sil_frames_since_text >= pause_need) ||
                                 (s.pending_chars >= 2 && s.sil_frames_since_text >= 10);
        const bool hard_max_flush = (s.pending_chars >= 28) && safe_end;

        if (conn_split > 0) {
            std::string head = s.pending_text.substr(0, conn_split);
            std::string tail = s.pending_text.substr(conn_split);
            s.pending_text = std::move(tail);
            s.pending_chars = count_utf8_codepoints(s.pending_text);
            std::string clause = sanitize_clause_for_tts(std::move(head), false);
            if (!clause.empty()) {
                {
                    std::lock_guard<std::mutex> lk(s.mtx);
                    s.job_queue.emplace_back(s.epoch.load(), std::move(clause));
                }
                s.cv.notify_one();
            }
        } else if (punct_flush || eos_flush || modal_flush || pause_flush || hard_max_flush) {
            const bool end_period = eos_flush || pause_flush;
            std::string clause = sanitize_clause_for_tts(std::move(s.pending_text), end_period);
            s.pending_text.clear();
            s.pending_chars = 0;
            s.sil_frames_since_text = 0;
            s.saw_eos = false;
            if (!clause.empty()) {
                {
                    std::lock_guard<std::mutex> lk(s.mtx);
                    s.job_queue.emplace_back(s.epoch.load(), std::move(clause));
                }
                s.cv.notify_one();
            }
        }
    }

    // 3. Stream exact 1920-sample (80ms @ 24kHz) frame from PCM FIFO
    size_t n_take = 0;
    bool fifo_empty_after = true;
    bool more_coming = false;
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        if (!s.pcm_fifo.empty()) {
            n_take = std::min<size_t>(kOutputFrameSamples, s.pcm_fifo.size());
            if (host_pcm_1920_out != nullptr) {
                for (size_t i = 0; i < n_take; ++i) {
                    host_pcm_1920_out[i] = s.pcm_fifo.front();
                    s.pcm_fifo.pop_front();
                }
                std::fill(host_pcm_1920_out + n_take, host_pcm_1920_out + kOutputFrameSamples, 0.0f);
            } else {
                s.pcm_fifo.erase(s.pcm_fifo.begin(), s.pcm_fifo.begin() + static_cast<std::ptrdiff_t>(n_take));
            }
        }
        fifo_empty_after = s.pcm_fifo.empty();
        more_coming = !s.job_queue.empty() || s.worker_busy.load() || (s.pending_chars > 0);
    }

    if (n_take == 0) {
        if (host_pcm_1920_out != nullptr) {
            std::fill_n(host_pcm_1920_out, kOutputFrameSamples, 0.0f);
        }
        s.was_playing = false;
        out.is_silent = true;
        out.trigger_fade_out = false;
        return;
    }

    if (!s.was_playing && host_pcm_1920_out != nullptr) {
        constexpr int kFadeIn = 120; // 5ms cosine fade-in
        const int lim = std::min<int>(kFadeIn, static_cast<int>(n_take));
        for (int i = 0; i < lim; ++i) {
            const float g = 0.5f * (1.0f - std::cos(3.14159265358979323846f *
                            static_cast<float>(i) / static_cast<float>(kFadeIn)));
            host_pcm_1920_out[i] *= g;
        }
    }
    s.was_playing = true;

    if (fifo_empty_after && !more_coming) {
        if (host_pcm_1920_out != nullptr && n_take > 0) {
            const int fade_n = std::min<int>(kFadeOutSamples, static_cast<int>(n_take));
            const int start = static_cast<int>(n_take) - fade_n;
            apply_cosine_fade_out(host_pcm_1920_out + start, fade_n);
        }
        s.was_playing = false;
        out.is_silent = false;
        out.trigger_fade_out = true;
        return;
    }

    out.is_silent = false;
    out.trigger_fade_out = false;
}

#else

struct KokoroTalkerEngine::Impl {};
KokoroTalkerEngine::KokoroTalkerEngine(const KokoroTalkerOptions&) {
    throw std::runtime_error("KokoroTalkerEngine: built without sherpa-onnx header in .venv");
}
KokoroTalkerEngine::~KokoroTalkerEngine() = default;
void KokoroTalkerEngine::reset_state() {}
void KokoroTalkerEngine::request_barge_in() noexcept {}
void KokoroTalkerEngine::enqueue_utf8_text(const std::string&) {}
void KokoroTalkerEngine::step(const __half*, int32_t, TalkerFrameOutput& out, float* pcm, cudaStream_t) {
    out.mimi_codes.fill(0);
    out.is_silent = true;
    out.trigger_fade_out = false;
    if (pcm) std::fill_n(pcm, kOutputFrameSamples, 0.0f);
}

#endif

} // namespace duplex
