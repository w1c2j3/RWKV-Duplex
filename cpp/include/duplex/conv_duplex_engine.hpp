#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace duplex {

struct ConvDuplexOptions {
    std::string thinker_model_path = "models/rwkv7-g1m-2.9b-20261130-ctx65536.pth";
    std::string vocab_path = "src/rwkv/rwkv_vocab_v20230424.txt";
    std::string vad_model_path = "models/silero_vad/silero_vad.onnx";
    std::string sense_voice_dir = "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17";
    std::string online_zipformer_dir = "models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20";
    std::string tts_model_dir = "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia";
    std::string tts_ref_wav = "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/ref_nahida_24k.wav";
    std::string tts_ref_text = "在以前的研究里，";
    std::string sherpa_lib_dir;
    std::string cmix_sparse = "no-fc";
    std::string system_prompt =
        "请用简短、亲切、自然的中文口语和我实时语音对话。你叫纳西妲，"
        "每次回答控制在1到3句日常口语以内，绝对不要使用1、2、3数字列表、星号或书面套话。";

    int tts_speaker_id = 47;
    float tts_speed = 0.98f;
    int asr_threads = 8;
    int tts_threads = 8;

    float temperature = 0.60f;
    float top_p = 0.85f;
    float rep_penalty = 1.15f;
    int max_new_tokens = 140;
    uint32_t seed = 42;

    float vad_threshold = 0.45f;
    float vad_min_silence_s = 0.38f;
    float vad_min_speech_s = 0.18f;
    int barge_in_frames = 4;      // 320ms sustained speech -> smooth fade-out & state rollback
    float barge_in_rms = 0.048f;  // foreground energy floor paired with neural VAD
};

struct ConvDuplexStepResult {
    int32_t token_id = 65530;
    int32_t tool_token_id = 65533;
    bool is_silent = true;
    bool trigger_fade_out = false;
    bool user_is_final = false;
    float step_latency_ms = 0.0f;
    float last_ttfa_ms = 0.0f;
    std::string agent_delta_text;
    std::string user_text;
};

/**
 * Low-latency Full-Duplex Conversational S2S Engine (Route 1):
 *   1. Silero Neural VAD + Streaming Zipformer (live preview) + SenseVoiceSmall-int8 (<3% CER)
 *   2. Pristine RWKV-7 G1m 2.9B in native Fast-Chat mode (>250 tok/s, persistent multi-turn state)
 *   3. Exact spoken-prefix RWKV-7 state rollback on user barge-in (ignores short backchannels)
 *   4. Ultra-low-latency short first-clause TTS dispatch (<400ms post-speech TTFA)
 */
class ConversationalDuplexEngine {
public:
    explicit ConversationalDuplexEngine(const ConvDuplexOptions& opts);
    ~ConversationalDuplexEngine();

    ConversationalDuplexEngine(const ConversationalDuplexEngine&) = delete;
    ConversationalDuplexEngine& operator=(const ConversationalDuplexEngine&) = delete;

    void reset();
    void set_sampling_params(float temperature, float top_p, float rep_penalty);

    /**
     * Processes one 80ms frame (1280 samples @ 16kHz in, 1920 samples @ 24kHz out).
     */
    void step_80ms(
        const float* in_pcm_1280_16k,
        float* out_pcm_1920_24k,
        ConvDuplexStepResult& out
    );

    /**
     * Flushes any trailing speech at end of an offline file and drains remaining output frames.
     */
    void flush_input();
    bool has_pending_work();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace duplex
