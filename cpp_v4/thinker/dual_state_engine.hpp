#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "audio/sensevoice_hip.hpp"
#include "common/ctrl_shard_format.hpp"
#include "thinker/content_audio_ops.hpp"
#include "thinker/ctrl_head_ops.hpp"

namespace v4 {

struct DualStateConfig {
  std::string model_pth;              // rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth
  std::string vocab_txt;              // src/rwkv/rwkv_vocab_v20230424.txt
  std::string sensevoice_st;          // sensevoice_encoder_512.safetensors
  std::string sv_tokens_txt;          // optional CTC tokens.txt for Stage A Hybrid
  std::string ctrl_adapter_pth;       // ctrl_adapter_best.pth
  std::string ctrl_miss_pth;          // optional S_ctrl-only MiSS adapter (.pth)
  // Stage B True Zero-ASR Content Branch (Audio -> RWKV-7 S_content directly, NO CTC ASR!)
  std::string content_proj_pth;       // content_proj_best.pth
  std::string content_miss_pth;       // optional S_content MiSS/NoRA adapter (.pth)
  int content_stack_k = 0;            // 0 = auto-detect from content_proj_pth (default 2 -> 120ms/tok)
  int content_hidden_dim = 0;         // 0 = auto-detect from content_proj_pth (4096 for 2.9B, 3072 for 1.5B)
  int ctrl_hidden_dim = 0;            // 0 = auto-detect from ctrl_adapter_pth (2048 for 2.9B & 1.5B)
  bool use_emo_branch = true;
  bool use_prosody_branch = true;     // V4.2: explicit 8-dim causal prosody (auto zero-safe for v1 .pth)
  bool use_wkv32 = true;              // false = FP16 WKV state (halves state VRAM)
  bool gpu_embedding = false;         // false = keep emb+ln0 on CPU RAM (saves 256-320 MiB VRAM at B=1)
  bool offload_snapshot_states = true;// keep read-only S_sys & S_pre_turn snapshots in host RAM (-24..40 MiB VRAM)
  bool load_sv_tp_encoders = true;    // false = skip SenseVoice 20-layer tp_encoders (-121 MiB, for 50L ablation)
#ifdef RWKV_USE_HIP
  std::string cmix_sparse = "no-fc";  // MI250 sparse FFN acceleration
#else
  // The CUDA sparse path can produce different states on identical audio replays.
  std::string cmix_sparse = "off";
#endif
  int hop_lfr = 6;                    // 6 = 360ms, 4 = 240ms
  int lookahead_lfr = 0;              // 0 = strict causal, 1 = +60ms
  float soft_duck_gain = 0.35f;       // V4.2: TTS volume gain during ambiguous 1st-tick barge-in confirm
  float turn_complete_thresh = 0.55f;
  // Calibrated arbiter thresholds (tunable via CLI)
  float bc_prob_mult = 3.5f;
  float tc_prob_mult = 1.0f;
  float barge_in_thresh = 0.55f;
  float backchannel_thresh = 0.45f;
  float max_pause_timeout_s = 2.0f;
  float vad_rms_onset = 0.015f;       // fallback RMS gate when Silero ONNX not linked
  float barge_in_rms = 0.030f;
  // V4.2 Arbiter settings (calibrated for V4.2 Prosody8d + 5-state + 24-LFR HIP Graph)
  bool arbiter_v2 = false;
  int sv_left_ctx_lfr = 24;           // SenseVoice streaming left context (24=1.44s HIP Graph, 58=3.48s legacy)
  float tc_fast_thresh = 0.54f;       // single-step majority impulse turn-complete threshold
  float tc_confirm_thresh = 0.42f;    // boundary impulse confirmed by sustained >=0.52s silence
  float min_tc_silence_s = 0.24f;     // minimum genuine silence before firing TC (prevents comma cut-in)
  float bc_mult_step1 = 3.5f;         // overlap tick 1 (0..360ms): backchannel guard
  float bc_mult_step2 = 2.5f;         // overlap tick 2 (720ms): guard 2-word Chinese backchannels ("嗯嗯好的")
  float bc_mult_step3 = 1.0f;         // overlap tick 3+ (>=1.08s): full barge-in sensitivity
  int max_history_turns = 8;
  bool offline_voice_direct = false;  // disable <tool_call> and cap <think> tokens for low-latency offline speech
  int max_think_tokens = 48;
  std::string system_prompt;
};

struct CtrlDecision {
  CtrlAction action = kCtrlIdle;
  float probs[kNumCtrlClasses]{};
  double ctrl_ms = 0.0;
  bool triggered_turn_complete = false;
  bool triggered_barge_in = false;
  bool ignored_backchannel = false;
  bool soft_ducking = false;
  float tts_gain = 1.0f;
};

struct SpokenSegment {
  uint64_t turn_id = 0;
  int seg_idx = 0;
  std::string emotion = "自然";
  std::string text;
};

struct ConfirmedTurn {
  uint64_t turn_id = 0;
  bool is_audio_turn = false;
  std::string user_text;
  std::vector<uint16_t> user_audio_embeds_f16;  // Stage B: [N_aud * C] pre-LN0 FP16 audio embeddings
  std::string assistant_emotion = "自然";
  std::string confirmed_assistant_text;
};

/**
 * Pure C++/HIP Single-Weight Dual-State Full-Duplex Engine (Zero PyTorch!).
 *
 * Shares ONE RWKV-7 2.9B `v3-merged` weight in HBM2e across independent states:
 *   - `S_ctrl`      : receives continuous 360ms SenseVoice embeddings via `forward_embeds(apply_ln0=true)`,
 *                     optionally binds `ctrl_miss` adapter (`S_content` NEVER binds it -> 0% v3 degradation!).
 *   - `S_sys`       : cached System prompt state (~20.3 MiB)
 *   - `S_confirmed` : confirmed multi-turn history (advanced strictly by contiguous client playback ACK)
 *   - `S_pre_turn`  : immutable pre-turn snapshot for exact <5ms tokenizer-safe turn commit / rollback
 *   - `S_content`   : isolated draft state for `<think>`, `<tool_call>`, and streaming spoken reply
 */
class DualStateDuplexEngine {
 public:
  explicit DualStateDuplexEngine(const DualStateConfig& cfg);
  ~DualStateDuplexEngine();

  DualStateDuplexEngine(const DualStateDuplexEngine&) = delete;
  DualStateDuplexEngine& operator=(const DualStateDuplexEngine&) = delete;

  void reset_session();

  // Updates S_sys with a new character/persona system prompt (~15ms) and resets session cleanly.
  void set_system_prompt(const std::string& system_prompt);

  // Feeds one 20ms (320-sample) or 80ms (1280-sample) 16kHz mono float PCM chunk.
  // Advances S_ctrl at hop_lfr cadence (or event-driven on speaking-period voice onset).
  CtrlDecision push_audio_16k(const float* pcm_16k, size_t num_samples, AgentState agent_state);

  // Generates a spoken reply (and optional DSH tool call) from `S_content` cloned off `S_confirmed`.
  // `<think>` stays strictly inside `S_content` and never contaminates `S_confirmed`.
  struct TurnOutput {
    uint64_t turn_id = 0;
    std::string raw_output;
    std::string think_text;
    std::string emotion_tag = "自然";
    std::string spoken_text;
    bool is_tool_call = false;
    std::string tool_name;
    std::string tool_args_json;
    std::vector<SpokenSegment> segments;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double first_segment_ms = 0.0;
    int generated_tokens = 0;
    int audio_tokens = 0;
    bool zero_asr = false;
  };

  // Optional callback invoked immediately whenever a complete spoken clause/sentence is decoded.
  // Return false to abort remaining token decoding early.
  using SegmentCallback = std::function<bool(const SpokenSegment&)>;

  TurnOutput run_content_turn(const std::string& user_text,
                              int max_tokens = 220,
                              float temperature = 0.55f,
                              SegmentCallback on_segment = nullptr);

  // Stage B True Zero-ASR: runs S_content directly from raw 16kHz PCM audio embeddings (NO CTC ASR!).
  TurnOutput run_content_turn_audio(const float* pcm_16k,
                                    size_t num_samples,
                                    int max_tokens = 220,
                                    float temperature = 0.45f,
                                    SegmentCallback on_segment = nullptr);

  // Stage B Zero-ASR from pre-extracted SenseVoice [2 + L_ac, 512] BF16 features (for offline V4CB eval).
  TurnOutput run_content_turn_sv_features(const uint16_t* frames_bf16,
                                          int total_frames,
                                          int max_tokens = 220,
                                          float temperature = 0.45f,
                                          SegmentCallback on_segment = nullptr);

  // Phase B1 Zero-ASR Dictation Decode (greedy, zero state -> B1 system prompt -> audio embeds -> text).
  // NEVER calls SenseVoice CTC head! Used for official AISHELL-1 test CER% benchmarking.
  std::string dictate_zero_asr_from_features(const uint16_t* frames_bf16,
                                             int total_frames,
                                             int max_tokens = 96);

  bool has_zero_asr_content() const noexcept;

  // Continues an active tool-call turn inside `S_content` after external web_search / web_fetch
  // completes, using the exact DSH `<tool_response>` + voice post-tool reminder protocol.
  TurnOutput continue_after_tool(const std::string& tool_name,
                                 bool ok,
                                 const std::string& result_text,
                                 int max_tokens = 220,
                                 float temperature = 0.55f,
                                 SegmentCallback on_segment = nullptr);

  // Full-utterance Stage A Hybrid CTC ASR via the loaded C++/HIP SenseVoiceHipEncoder.
  struct AsrResult {
    std::string text;
    std::string emotion = "<|NEUTRAL|>";
    double ms = 0.0;
  };
  AsrResult transcribe_pcm_16k(const float* pcm_16k, size_t num_samples);

  // Contiguous-ACK playback confirmation (ignores out-of-order holes until prefix completes).
  // Replays only the current turn from `S_pre_turn` so longest-match tokenizer boundaries
  // (`。` + `\n\n`) are 100% bit-exact with full-history rendering!
  bool confirm_played(uint64_t turn_id, int seg_idx);

  // Finalizes or interrupts the active turn: drops `S_content`, clears sampler/stop state,
  // commits only contiguous confirmed segments to `S_confirmed`, and increments `turn_epoch`.
  void finalize_or_abort_turn(bool aborted);

  // Verifies `S_confirmed` matches a fresh full replay from `S_sys` (for exactness tests).
  float verify_confirmed_state_parity();

  uint64_t current_epoch() const noexcept;
  const std::vector<ConfirmedTurn>& confirmed_history() const noexcept;
  int model_layers() const noexcept;
  int model_hidden_size() const noexcept;
  double gpu_vram_used_mib() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Strips truncated/ill-formed UTF-8 byte sequences so JSON stdout & TTS never receive invalid UTF-8.
std::string sanitize_utf8(const std::string& s);

}  // namespace v4
