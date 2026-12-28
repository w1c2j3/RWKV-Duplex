#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "rwkv/bf16_training/runtime.hpp"

namespace v4 {

constexpr int kEarLfrDim = 560;
constexpr int kEarStemInDim = 3 * kEarLfrDim;  // 1680 (3-frame causal stack)
constexpr int kEarAcousticDim = 512;
constexpr int kEarPrefixDim = 1024;

struct StTensorMeta {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0;
  uint64_t end = 0;
};

// Zero-dependency Safetensors Loader supporting F16, BF16, and F32 tensors.
struct SafeTensorsReader {
  std::string path;
  uint64_t file_size = 0;
  uint64_t base_offset = 0;
  std::map<std::string, StTensorMeta> entries;

  explicit SafeTensorsReader(const std::string& p);

  bool has(const std::string& name) const;
  const std::vector<int64_t>& shape_of(const std::string& name) const;
  size_t validate_and_calc_numel(const std::string& name,
                                 const StTensorMeta& m,
                                 size_t elem_bytes) const;
  std::vector<float> load_f32(const std::string& name) const;
  std::vector<bf16> load_bf16(const std::string& name) const;

 private:
  void parse_header(const std::string& s);
};

/**
 * Pure C++/CUDA/HIP 100% Causal RWKV-7 Audio Encoder (`rwkv7_causal_ear_v1`).
 *
 * - Zero PyTorch, zero SAN-M Conformer / Self-Attention tensors allocated or executed.
 * - Register-resident FP32 WKV-7 state (`float state[64]` per thread across 64 threads/head).
 * - Supports batched variable-length causal utterances, batched sliding windows, and zero-sync
 *   single-window device output (`d_acoustic_out[512]`, `d_prefix_out[1024]`).
 */
class RwkvCausalEarGpu {
 public:
  RwkvCausalEarGpu(const SafeTensorsReader& st, int max_batch);
  ~RwkvCausalEarGpu();

  RwkvCausalEarGpu(const RwkvCausalEarGpu&) = delete;
  RwkvCausalEarGpu& operator=(const RwkvCausalEarGpu&) = delete;

  int n_layers() const noexcept;
  int d_model() const noexcept;
  int head_size() const noexcept;
  int n_heads() const noexcept;

  // Runs batched causal forward on `[B, max_T, 560]` row-major FP32 LFR inputs with per-item
  // valid lengths `h_lens[B]` (`1 <= h_lens[b] <= max_T`).
  // After enqueueing on `stream`:
  //   - `d_acoustic_bf16()` holds `[B, max_T, 512]` BF16
  //   - `d_acoustic_f32()`  holds `[B, max_T, 512]` FP32 (pre-BF16-quantization for exact mean-pooling)
  //   - `d_prefix_f32()`    holds `[B, max_T, 1024]` FP32 (if `compute_prefix == true`)
  void forward_batch_gpu(cudaStream_t stream,
                         int B,
                         int max_T,
                         const float* h_lfr_f32,
                         const int32_t* h_lens,
                         bool compute_prefix = true);

  // Zero-sync single causal window `[0..num_lfr)` forward + GPU mean-pooling over `[p_lo, p_hi)`
  // directly into `d_acoustic_out[512]` and `d_prefix_out[1024]`.
  void encode_window_to_device(cudaStream_t stream,
                               const std::array<float, kEarLfrDim>* lfr_ptr,
                               int num_lfr,
                               int p_lo,
                               int p_hi,
                               bf16* d_acoustic_out,
                               bf16* d_prefix_out);

  // Helper device buffers for `encode_single_window` D2H copy.
  bf16* single_acoustic_buf() noexcept;
  bf16* single_prefix_buf() noexcept;

  const bf16* d_acoustic_bf16() const noexcept;
  const float* d_acoustic_f32() const noexcept;
  const float* d_prefix_f32() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace v4
