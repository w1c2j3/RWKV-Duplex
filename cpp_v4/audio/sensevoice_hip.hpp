#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rwkv/bf16_training/runtime.hpp"

namespace v4 {

constexpr int kSvLfrDim = 560;
constexpr int kSvHiddenDim = 512;
constexpr int kSvPrefixTokens = 4;
constexpr int kSvMaxSeqLen = 512;

struct SenseVoiceWindowOutput {
  std::array<uint16_t, kSvHiddenDim> acoustic_bf16;     // mean-pooled newly matured acoustic rows
  std::array<uint16_t, kSvHiddenDim * 2> prefix_bf16;   // x[1] emotion + x[2] event
};

// Stage B Zero-ASR full-utterance continuous SenseVoice features (NO CTC head invoked!).
// Row layout in `frames_bf16` ([2 + num_acoustic, 512]):
//   row 0               : x[1] emotion prefix (512-dim BF16)
//   row 1               : x[2] acoustic event prefix (512-dim BF16)
//   rows 2..num_acoustic+1 : x[4..4+num_acoustic-1] 60ms LFR acoustic hidden states (512-dim BF16)
struct SenseVoiceFullOutput {
  int num_acoustic = 0;
  std::vector<uint16_t> frames_bf16;
};

/**
 * Pure C++/HIP/CUDA BF16 SenseVoice-Small (70-layer SAN-M Conformer) Encoder.
 *
 * - Zero PyTorch, zero ONNX/MIGraphX dependency.
 * - Matches `py_duplex/sensevoice_encoder.py` (`_NativeSafetensorsSenseVoiceGPU`) in BF16.
 * - Single source of truth shared between offline `duplex_extract_ctrl` and online `DualStateDuplexEngine`.
 * - Uses exact absolute LFR frame indexing (fixes legacy `min(2, newly_pushed)` truncation).
 */
class SenseVoiceHipEncoder {
 public:
  explicit SenseVoiceHipEncoder(const std::string& safetensors_path,
                                int max_batch = 64,
                                bool load_ctc = true,
                                bool load_tp_encoders = true);
  ~SenseVoiceHipEncoder();

  SenseVoiceHipEncoder(const SenseVoiceHipEncoder&) = delete;
  SenseVoiceHipEncoder& operator=(const SenseVoiceHipEncoder&) = delete;

  // Extracts Kaldi 80-bin log-Mel + LFR(7, 6) + CMVN frames [T_lfr, 560] from 16kHz float PCM in [-1, 1].
  // Bit-identical to `_NativeSafetensorsSenseVoiceGPU` (cross-frame pre-emphasis, Povey window, 512-pt FFT).
  std::vector<std::array<float, kSvLfrDim>> extract_lfr_16k(const float* pcm_16k,
                                                            size_t num_samples) const;

  // O(chunk) incremental streaming frontend state (bit-identical to extract_lfr_16k, <0.1ms per 80ms chunk).
  struct StreamLfrState {
    std::vector<float> pcm_tail;
    std::vector<std::array<float, 80>> mel_queue;
    float prev_sample = 0.0f;
    bool started = false;
    void reset() {
      pcm_tail.clear();
      mel_queue.clear();
      prev_sample = 0.0f;
      started = false;
    }
  };
  void push_pcm_incremental(StreamLfrState& st,
                            const float* pcm_16k,
                            size_t num_samples,
                            std::vector<std::array<float, kSvLfrDim>>& out_new_lfr) const;

  // Batched sliding-window evaluation for a full utterance's LFR frames at fixed `hop_lfr`
  // (e.g. hop_lfr=6 -> 360ms, hop_lfr=4 -> 240ms) with `lookahead_lfr` (0 = strict causal).
  // Window k covers newly matured acoustic frames [k*hop_lfr, (k+1)*hop_lfr) using causal left
  // context `left_ctx_lfr` (default 40 = 2.4s). Pools ONLY the newly matured acoustic rows,
  // and extracts x[1:3] emotion+event prefixes from the same window.
  std::vector<SenseVoiceWindowOutput> encode_lfr_steps(
      const std::vector<std::array<float, kSvLfrDim>>& lfr_frames,
      int hop_lfr,
      int lookahead_lfr,
      cudaStream_t stream = nullptr);

  // Evaluates a single causal window on GPU (online streaming path, B=1, identical math to batched).
  // `pool_count` specifies how many trailing acoustic frames (before `lookahead_lfr`) to average.
  SenseVoiceWindowOutput encode_single_window(
      const std::array<float, kSvLfrDim>* lfr_ptr,
      int num_lfr,
      int pool_count,
      int lookahead_lfr,
      cudaStream_t stream = nullptr);

  // Same math as `encode_single_window`, but pools and writes directly into GPU buffers
  // (`d_acoustic_out[512]` and `d_prefix_out[1024]`) without any D2H/CPU/H2D roundtrip or sync!
  void encode_single_window_to_device(
      const std::array<float, kSvLfrDim>* lfr_ptr,
      int num_lfr,
      int pool_count,
      int lookahead_lfr,
      bf16* d_acoustic_out,
      bf16* d_prefix_out,
      cudaStream_t stream = nullptr);

  // Full-utterance single-pass GPU encoding + greedy CTC token IDs (Stage A Hybrid content text, ~6ms).
  // Returns raw CTC token IDs (after blank=0 and consecutive-repeat collapse).
  std::vector<int32_t> decode_full_lfr_ctc_ids(
      const std::vector<std::array<float, kSvLfrDim>>& lfr_frames,
      int* out_emotion_id = nullptr,
      cudaStream_t stream = nullptr);

  // Stage B True Zero-ASR: Full-utterance continuous acoustic + emotion/event features (NO CTC head!).
  // Single utterance (online inference) and batched (offline shard extraction) produce bit-identical math.
  SenseVoiceFullOutput encode_full_lfr_features(
      const std::vector<std::array<float, kSvLfrDim>>& lfr_frames,
      cudaStream_t stream = nullptr);

  std::vector<SenseVoiceFullOutput> encode_batch_lfr_features(
      const std::vector<std::vector<std::array<float, kSvLfrDim>>>& batch_lfrs,
      cudaStream_t stream = nullptr);

  bool is_rwkv_causal_ear() const noexcept;
  bool has_ctc_head() const noexcept;
  int left_ctx_lfr() const noexcept;
  void set_left_ctx_lfr(int ctx_lfr) noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace v4
