#include "rwkv_duplex_bridge.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "rwkv/inference/rwkv_sampler.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) {
  g_last_error = msg;
}

void clear_error() {
  g_last_error.clear();
}

void require_cuda_ok(cudaError_t err, const char* context) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(err));
  }
}

std::string safe_str(const char* s) {
  return s ? std::string(s) : std::string();
}

}  // namespace

struct RwkvEngineHandle {
  std::shared_ptr<rwkv7_server::ModelBackend> model;
  std::shared_ptr<rwkv7_server::TrieTokenizer> tokenizer;
  bool use_wkv32 = false;
  uint64_t shift_bytes = 0;
  uint64_t wkv_bytes = 0;
  uint64_t elapsed_bytes = 0;
};

struct RwkvStateHandle {
  rwkv7_server::GenerationState gen_state;
  rwkv7_server::DeviceLogits logits;
  rwkv7_server::SamplerPenaltyState penalties;
  rwkv7_fast_v4::DeviceBuffer<half> embed_staging;
  std::vector<float> host_logits_scratch;
  bool has_logits = false;
};

struct PinnedStateSlot {
  bool valid = false;
  bool has_logits = false;
  bool wkv32 = false;
  bool advanced = false;
  uint8_t* shift_host = nullptr;
  uint8_t* wkv_host = nullptr;
  int32_t* elapsed_host = nullptr;
  float* logits_host = nullptr;
  float* penalties_host = nullptr;
};

struct RwkvRingBufferHandle {
  int32_t capacity = 0;
  uint64_t shift_bytes = 0;
  uint64_t wkv_bytes = 0;
  uint64_t elapsed_bytes = 0;
  uint64_t logits_bytes = 0;
  uint64_t penalties_bytes = 0;
  uint64_t slot_stride_bytes = 0;
  bool use_wkv32 = false;
  uint8_t* pinned_arena = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t order_event = nullptr;
  std::vector<PinnedStateSlot> slots;

  ~RwkvRingBufferHandle() {
    if (copy_stream) {
      cudaStreamSynchronize(copy_stream);
      cudaStreamDestroy(copy_stream);
      copy_stream = nullptr;
    }
    if (order_event) {
      cudaEventDestroy(order_event);
      order_event = nullptr;
    }
    if (pinned_arena) {
      cudaFreeHost(pinned_arena);
      pinned_arena = nullptr;
    }
  }
};

static uint64_t align_up_64(uint64_t n) {
  return (n + 63u) & ~uint64_t(63u);
}

static void init_state_buffers(const RwkvEngineHandle* engine, RwkvStateHandle* st) {
  const int vocab = engine->model->vocab_size();
  st->penalties = rwkv7_server::make_sampler_penalties(vocab, 1);
  st->logits.rows = 1;
  st->logits.vocab_size = vocab;
  st->logits.values.resize(static_cast<std::size_t>(vocab), "alloc duplex logits");
  st->logits.values.zero("zero duplex logits");
  st->has_logits = false;
}

extern "C" {

RWKV_DUPLEX_API const char* rwkv_duplex_last_error(void) {
  return g_last_error.c_str();
}

RWKV_DUPLEX_API RwkvEngineHandle* rwkv_duplex_engine_create(
    const char* model_path,
    const char* vocab_path,
    int32_t use_wkv32,
    int32_t chunk_load,
    const char* cmix_sparse,
    const char* tune_cache,
    int32_t retune,
    const char* tune_cache_dir) {
  clear_error();
  try {
    if (!model_path || !model_path[0]) {
      throw std::runtime_error("model_path is required");
    }
    if (!vocab_path || !vocab_path[0]) {
      throw std::runtime_error("vocab_path is required");
    }

    auto handle = std::make_unique<RwkvEngineHandle>();
    handle->use_wkv32 = (use_wkv32 != 0);

    handle->tokenizer = std::make_shared<rwkv7_server::TrieTokenizer>();
    if (handle->tokenizer->load(vocab_path) != rwkv7_server::kTokenizerSuccess) {
      throw std::runtime_error(std::string("failed to load vocab: ") + vocab_path);
    }

    const std::string sparse_mode =
        (cmix_sparse && cmix_sparse[0]) ? std::string(cmix_sparse) : std::string("no-fc");
    handle->model = std::make_shared<rwkv7_server::ModelBackend>(
        std::string(model_path),
        handle->use_wkv32,
        chunk_load != 0,
        sparse_mode,
        safe_str(tune_cache),
        retune != 0,
        safe_str(tune_cache_dir));

    auto probe = handle->model->create_state(1);
    handle->shift_bytes = probe.shift.n * sizeof(half);
    handle->wkv_bytes = handle->use_wkv32
                            ? probe.wkv_state32.n * sizeof(float)
                            : probe.wkv_state.n * sizeof(half);
    handle->elapsed_bytes = probe.elapsed.n * sizeof(int32_t);
    return handle.release();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown exception in rwkv_duplex_engine_create");
    return nullptr;
  }
}

RWKV_DUPLEX_API void rwkv_duplex_engine_destroy(RwkvEngineHandle* engine) {
  delete engine;
}

RWKV_DUPLEX_API int32_t rwkv_duplex_engine_info(
    const RwkvEngineHandle* engine,
    RwkvModelInfo* out_info) {
  clear_error();
  try {
    if (!engine || !out_info) {
      throw std::runtime_error("null pointer passed to rwkv_duplex_engine_info");
    }
    out_info->vocab_size = engine->model->vocab_size();
    out_info->hidden_size = engine->model->hidden_size();
    out_info->num_layers = engine->model->num_layers();
    out_info->use_wkv32 = engine->use_wkv32 ? 1 : 0;
    out_info->shift_bytes = engine->shift_bytes;
    out_info->wkv_bytes = engine->wkv_bytes;
    out_info->elapsed_bytes = engine->elapsed_bytes;
    out_info->total_state_bytes =
        engine->shift_bytes + engine->wkv_bytes + engine->elapsed_bytes;
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_encode(
    const RwkvEngineHandle* engine,
    const char* utf8_text,
    int32_t text_len,
    int32_t* out_ids,
    int32_t capacity,
    int32_t* out_len) {
  clear_error();
  try {
    if (!engine || !out_len) {
      throw std::runtime_error("null pointer passed to rwkv_duplex_encode");
    }
    const std::string_view sv =
        (utf8_text && text_len > 0)
            ? std::string_view(utf8_text, static_cast<std::size_t>(text_len))
            : std::string_view();
    const auto ids = engine->tokenizer->encode(sv);
    *out_len = static_cast<int32_t>(ids.size());
    if (!out_ids || capacity < *out_len) {
      return 1;  // caller should allocate >= *out_len and retry
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
      out_ids[i] = static_cast<int32_t>(ids[i]);
    }
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_decode(
    const RwkvEngineHandle* engine,
    const int32_t* ids,
    int32_t count,
    char* out_buf,
    int32_t buf_capacity,
    int32_t* out_len) {
  clear_error();
  try {
    if (!engine || !out_len) {
      throw std::runtime_error("null pointer passed to rwkv_duplex_decode");
    }
    std::vector<int> vec;
    if (ids && count > 0) {
      vec.reserve(static_cast<std::size_t>(count));
      for (int32_t i = 0; i < count; ++i) {
        vec.push_back(static_cast<int>(ids[i]));
      }
    }
    const std::string decoded = engine->tokenizer->decode(vec);
    *out_len = static_cast<int32_t>(decoded.size());
    if (!out_buf || buf_capacity < *out_len) {
      return 1;
    }
    if (!decoded.empty()) {
      std::memcpy(out_buf, decoded.data(), decoded.size());
    }
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API RwkvStateHandle* rwkv_duplex_state_create(
    const RwkvEngineHandle* engine) {
  clear_error();
  try {
    if (!engine) {
      throw std::runtime_error("null engine");
    }
    auto st = std::make_unique<RwkvStateHandle>();
    st->gen_state = engine->model->create_state(1);
    init_state_buffers(engine, st.get());
    return st.release();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

RWKV_DUPLEX_API RwkvStateHandle* rwkv_duplex_state_load_pth(
    const RwkvEngineHandle* engine,
    const char* pth_path) {
  clear_error();
  try {
    if (!engine || !pth_path || !pth_path[0]) {
      throw std::runtime_error("invalid engine or pth_path");
    }
    auto st = std::make_unique<RwkvStateHandle>();
    st->gen_state = engine->model->load_state_from_pth(pth_path, 1);
    init_state_buffers(engine, st.get());
    return st.release();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_state_reset(
    const RwkvEngineHandle* engine,
    RwkvStateHandle* state) {
  clear_error();
  try {
    if (!engine || !state) {
      throw std::runtime_error("null pointer in rwkv_duplex_state_reset");
    }
    state->gen_state = engine->model->create_state(1);
    state->penalties.penalties.zero("reset sampler penalties");
    state->logits.values.zero("reset logits");
    state->has_logits = false;
    require_cuda_ok(cudaStreamSynchronize(0), "sync state reset");
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_state_reset_sampler(
    RwkvStateHandle* state) {
  clear_error();
  try {
    if (!state) {
      throw std::runtime_error("null state");
    }
    state->penalties.penalties.zero("reset sampler penalties");
    require_cuda_ok(cudaStreamSynchronize(0), "sync sampler reset");
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_state_copy_d2d(
    const RwkvEngineHandle* engine,
    const RwkvStateHandle* src,
    RwkvStateHandle* dst) {
  clear_error();
  try {
    if (!engine || !src || !dst) {
      throw std::runtime_error("null pointer in rwkv_duplex_state_copy_d2d");
    }
    engine->model->copy_state_slice(src->gen_state, 0, dst->gen_state, 0, 1);
    if (src->has_logits && src->logits.values.p && dst->logits.values.p) {
      engine->model->copy_logits_slice(src->logits, 0, dst->logits, 0, 1);
      dst->has_logits = true;
    } else {
      dst->has_logits = false;
    }
    rwkv7_server::copy_sampler_row(src->penalties, 0, dst->penalties, 0);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_state_get_elapsed(
    const RwkvStateHandle* state,
    int32_t* out_elapsed) {
  clear_error();
  try {
    if (!state || !out_elapsed) {
      throw std::runtime_error("null pointer in rwkv_duplex_state_get_elapsed");
    }
    int32_t val = 0;
    if (state->gen_state.elapsed.p && state->gen_state.elapsed.n > 0) {
      require_cuda_ok(
          cudaMemcpy(&val, state->gen_state.elapsed.p, sizeof(int32_t), cudaMemcpyDeviceToHost),
          "copy elapsed D2H");
    }
    *out_elapsed = val;
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API void rwkv_duplex_state_destroy(RwkvStateHandle* state) {
  delete state;
}

RWKV_DUPLEX_API int32_t rwkv_duplex_forward_prefill(
    const RwkvEngineHandle* engine,
    RwkvStateHandle* state,
    const int64_t* tokens,
    int32_t count,
    int32_t chunk_size) {
  clear_error();
  try {
    if (!engine || !state || (!tokens && count > 0)) {
      throw std::runtime_error("invalid arguments to rwkv_duplex_forward_prefill");
    }
    if (count <= 0) {
      return 0;
    }
    const int32_t step = chunk_size > 0 ? chunk_size : 128;
    for (int32_t offset = 0; offset < count; offset += step) {
      const int32_t n = std::min(step, count - offset);
      std::vector<int64_t> chunk(tokens + offset, tokens + offset + n);
      if (n == 1) {
        engine->model->forward_decode(chunk, state->gen_state, state->logits);
      } else {
        engine->model->forward_prefill({std::move(chunk)}, state->gen_state, state->logits);
      }
    }
    state->has_logits = true;
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_forward_decode(
    const RwkvEngineHandle* engine,
    RwkvStateHandle* state,
    int64_t token_id) {
  clear_error();
  try {
    if (!engine || !state) {
      throw std::runtime_error("null pointer in rwkv_duplex_forward_decode");
    }
    engine->model->forward_decode({token_id}, state->gen_state, state->logits);
    state->has_logits = true;
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_forward_embeds_host_f16(
    const RwkvEngineHandle* engine,
    RwkvStateHandle* state,
    const uint16_t* host_embeds_f16,
    int32_t seq_len,
    int32_t apply_ln0) {
  clear_error();
  try {
    if (!engine || !state || !host_embeds_f16 || seq_len <= 0) {
      throw std::runtime_error("invalid arguments to rwkv_duplex_forward_embeds_host_f16");
    }
    const std::size_t hidden = static_cast<std::size_t>(engine->model->hidden_size());
    const std::size_t elems = static_cast<std::size_t>(seq_len) * hidden;
    state->embed_staging.resize(elems, "alloc host embeds staging");
    require_cuda_ok(
        cudaMemcpy(
            state->embed_staging.p,
            host_embeds_f16,
            elems * sizeof(uint16_t),
            cudaMemcpyHostToDevice),
        "upload host embeds H2D");
    engine->model->forward_embeds(
        state->embed_staging.p,
        1,
        seq_len,
        apply_ln0 != 0,
        state->gen_state,
        state->logits,
        nullptr,
        nullptr);
    state->has_logits = true;
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_forward_embeds_device_f16(
    const RwkvEngineHandle* engine,
    RwkvStateHandle* state,
    const void* device_embeds_f16,
    int32_t seq_len,
    int32_t apply_ln0) {
  clear_error();
  try {
    if (!engine || !state || !device_embeds_f16 || seq_len <= 0) {
      throw std::runtime_error("invalid arguments to rwkv_duplex_forward_embeds_device_f16");
    }
    engine->model->forward_embeds(
        reinterpret_cast<const half*>(device_embeds_f16),
        1,
        seq_len,
        apply_ln0 != 0,
        state->gen_state,
        state->logits,
        nullptr,
        nullptr);
    state->has_logits = true;
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_lookup_raw_embeds_host_f16(
    const RwkvEngineHandle* engine,
    const int32_t* token_ids,
    int32_t count,
    uint16_t* out_host_f16) {
  clear_error();
  try {
    if (!engine || !token_ids || !out_host_f16 || count <= 0) {
      throw std::runtime_error("invalid arguments to rwkv_duplex_lookup_raw_embeds_host_f16");
    }
    const half* raw_emb = engine->model->raw_embedding_table_gpu();
    const int vocab = engine->model->vocab_size();
    const std::size_t hidden = static_cast<std::size_t>(engine->model->hidden_size());
    for (int32_t i = 0; i < count; ++i) {
      const int32_t tok = token_ids[i];
      if (tok < 0 || tok >= vocab) {
        throw std::runtime_error("token_id out of range in lookup_raw_embeds");
      }
      require_cuda_ok(
          cudaMemcpy(
              out_host_f16 + static_cast<std::size_t>(i) * hidden,
              raw_emb + static_cast<std::size_t>(tok) * hidden,
              hidden * sizeof(half),
              cudaMemcpyDeviceToHost),
          "copy raw embedding row D2H");
    }
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_sample(
    RwkvStateHandle* state,
    const RwkvSampleParams* params,
    int32_t* out_token_id) {
  clear_error();
  try {
    if (!state || !out_token_id) {
      throw std::runtime_error("null pointer in rwkv_duplex_sample");
    }
    if (!state->has_logits || state->logits.vocab_size <= 0) {
      throw std::runtime_error("cannot sample before forward pass produces logits");
    }

    const double temperature = params ? params->temperature : 0.7;
    const int32_t top_k = params ? params->top_k : 20;
    const double top_p = params ? params->top_p : 0.3;
    const double alpha_presence = params ? params->alpha_presence : 0.4;
    const double alpha_frequency = params ? params->alpha_frequency : 0.2;
    const double alpha_decay = params ? params->alpha_decay : 0.996;

    // Exact deterministic greedy argmax path when temperature <= 0 and no repetition penalty
    if (temperature <= 0.0 && alpha_presence == 0.0 && alpha_frequency == 0.0) {
      const int vocab = state->logits.vocab_size;
      state->host_logits_scratch.resize(static_cast<std::size_t>(vocab));
      require_cuda_ok(
          cudaMemcpy(
              state->host_logits_scratch.data(),
              state->logits.values.p,
              static_cast<std::size_t>(vocab) * sizeof(float),
              cudaMemcpyDeviceToHost),
          "copy logits for greedy argmax");
      int32_t best = 0;
      float best_val = -std::numeric_limits<float>::infinity();
      for (int32_t i = 0; i < vocab; ++i) {
        const float v = state->host_logits_scratch[static_cast<std::size_t>(i)];
        if (v > best_val) {
          best_val = v;
          best = i;
        }
      }
      *out_token_id = best;
      return 0;
    }

    rwkv7_server::GenerateOptions opts;
    opts.temperature = temperature > 0.0 ? temperature : 1e-5;
    opts.top_k = temperature <= 0.0 ? 1 : std::max<int32_t>(1, top_k);
    opts.top_p = top_p;
    opts.alpha_presence = alpha_presence;
    opts.alpha_frequency = alpha_frequency;
    opts.alpha_decay = alpha_decay;

    const int tok = rwkv7_server::sample_repetition_temperature_topk_topp(
        state->logits, state->penalties, opts);
    *out_token_id = static_cast<int32_t>(tok);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_get_logits_f32(
    const RwkvStateHandle* state,
    float* out_logits,
    int32_t vocab_size) {
  clear_error();
  try {
    if (!state || !out_logits) {
      throw std::runtime_error("null pointer in rwkv_duplex_get_logits_f32");
    }
    if (!state->has_logits || vocab_size < state->logits.vocab_size) {
      throw std::runtime_error("logits unavailable or buffer too small");
    }
    require_cuda_ok(
        cudaMemcpy(
            out_logits,
            state->logits.values.p,
            static_cast<std::size_t>(state->logits.vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost),
        "copy logits D2H");
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_get_token_logits_f32(
    const RwkvStateHandle* state,
    const int32_t* token_ids,
    int32_t count,
    float* out_values) {
  clear_error();
  try {
    if (!state || !token_ids || !out_values || count <= 0) {
      throw std::runtime_error("invalid arguments to rwkv_duplex_get_token_logits_f32");
    }
    if (!state->has_logits) {
      throw std::runtime_error("logits unavailable");
    }
    const int vocab = state->logits.vocab_size;
    for (int32_t i = 0; i < count; ++i) {
      const int32_t tid = token_ids[i];
      if (tid < 0 || tid >= vocab) {
        throw std::runtime_error("token_id out of range in get_token_logits_f32");
      }
      require_cuda_ok(
          cudaMemcpy(
              out_values + i,
              state->logits.values.p + tid,
              sizeof(float),
              cudaMemcpyDeviceToHost),
          "copy token logit D2H");
    }
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API RwkvRingBufferHandle* rwkv_duplex_ring_create(
    const RwkvEngineHandle* engine,
    int32_t capacity) {
  clear_error();
  try {
    if (!engine || capacity <= 0) {
      throw std::runtime_error("invalid engine or ring capacity");
    }
    auto ring = std::make_unique<RwkvRingBufferHandle>();
    ring->capacity = capacity;
    ring->use_wkv32 = engine->use_wkv32;
    ring->shift_bytes = engine->shift_bytes;
    ring->wkv_bytes = engine->wkv_bytes;
    ring->elapsed_bytes = engine->elapsed_bytes;
    const uint64_t vocab = static_cast<uint64_t>(engine->model->vocab_size());
    ring->logits_bytes = vocab * sizeof(float);
    ring->penalties_bytes = vocab * sizeof(float);

    const uint64_t off_shift = 0;
    const uint64_t off_wkv = align_up_64(off_shift + ring->shift_bytes);
    const uint64_t off_elapsed = align_up_64(off_wkv + ring->wkv_bytes);
    const uint64_t off_logits = align_up_64(off_elapsed + ring->elapsed_bytes);
    const uint64_t off_penalties = align_up_64(off_logits + ring->logits_bytes);
    ring->slot_stride_bytes = align_up_64(off_penalties + ring->penalties_bytes);

    const uint64_t total_bytes =
        ring->slot_stride_bytes * static_cast<uint64_t>(capacity);
    require_cuda_ok(
        cudaHostAlloc(
            reinterpret_cast<void**>(&ring->pinned_arena),
            static_cast<std::size_t>(total_bytes),
            cudaHostAllocDefault),
        "cudaHostAlloc ring buffer arena");

    require_cuda_ok(
        cudaStreamCreateWithFlags(&ring->copy_stream, cudaStreamNonBlocking),
        "create ring copy stream");
    require_cuda_ok(
        cudaEventCreateWithFlags(&ring->order_event, cudaEventDisableTiming),
        "create ring order event");

    ring->slots.resize(static_cast<std::size_t>(capacity));
    for (int32_t i = 0; i < capacity; ++i) {
      uint8_t* base = ring->pinned_arena + static_cast<uint64_t>(i) * ring->slot_stride_bytes;
      auto& s = ring->slots[static_cast<std::size_t>(i)];
      s.valid = false;
      s.shift_host = base + off_shift;
      s.wkv_host = base + off_wkv;
      s.elapsed_host = reinterpret_cast<int32_t*>(base + off_elapsed);
      s.logits_host = reinterpret_cast<float*>(base + off_logits);
      s.penalties_host = reinterpret_cast<float*>(base + off_penalties);
    }
    return ring.release();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_ring_capture(
    RwkvRingBufferHandle* ring,
    int32_t slot_index,
    const RwkvStateHandle* src_state,
    double* out_elapsed_ms) {
  clear_error();
  try {
    if (!ring || !src_state || slot_index < 0 || slot_index >= ring->capacity) {
      throw std::runtime_error("invalid arguments to rwkv_duplex_ring_capture");
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto& slot = ring->slots[static_cast<std::size_t>(slot_index)];
    const auto& gs = src_state->gen_state;

    // Order D2H copies after any pending work on legacy stream 0
    require_cuda_ok(cudaEventRecord(ring->order_event, 0), "record compute event");
    require_cuda_ok(
        cudaStreamWaitEvent(ring->copy_stream, ring->order_event, 0),
        "wait compute event on copy stream");

    require_cuda_ok(
        cudaMemcpyAsync(
            slot.shift_host, gs.shift.p, static_cast<std::size_t>(ring->shift_bytes),
            cudaMemcpyDeviceToHost, ring->copy_stream),
        "capture shift D2H");

    if (ring->use_wkv32) {
      require_cuda_ok(
          cudaMemcpyAsync(
              slot.wkv_host, gs.wkv_state32.p, static_cast<std::size_t>(ring->wkv_bytes),
              cudaMemcpyDeviceToHost, ring->copy_stream),
          "capture wkv32 D2H");
    } else {
      require_cuda_ok(
          cudaMemcpyAsync(
              slot.wkv_host, gs.wkv_state.p, static_cast<std::size_t>(ring->wkv_bytes),
              cudaMemcpyDeviceToHost, ring->copy_stream),
          "capture wkv16 D2H");
    }

    require_cuda_ok(
        cudaMemcpyAsync(
            slot.elapsed_host, gs.elapsed.p, static_cast<std::size_t>(ring->elapsed_bytes),
            cudaMemcpyDeviceToHost, ring->copy_stream),
        "capture elapsed D2H");

    if (src_state->has_logits && src_state->logits.values.p) {
      require_cuda_ok(
          cudaMemcpyAsync(
              slot.logits_host, src_state->logits.values.p,
              static_cast<std::size_t>(ring->logits_bytes),
              cudaMemcpyDeviceToHost, ring->copy_stream),
          "capture logits D2H");
    }

    if (src_state->penalties.penalties.p) {
      require_cuda_ok(
          cudaMemcpyAsync(
              slot.penalties_host, src_state->penalties.penalties.p,
              static_cast<std::size_t>(ring->penalties_bytes),
              cudaMemcpyDeviceToHost, ring->copy_stream),
          "capture penalties D2H");
    }

    require_cuda_ok(cudaStreamSynchronize(ring->copy_stream), "sync ring capture");

    slot.valid = true;
    slot.has_logits = src_state->has_logits;
    slot.wkv32 = gs.wkv32;
    slot.advanced = gs.advanced;

    const auto t1 = std::chrono::steady_clock::now();
    if (out_elapsed_ms) {
      *out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_ring_restore(
    RwkvRingBufferHandle* ring,
    int32_t slot_index,
    RwkvStateHandle* dst_state,
    int32_t restore_sampler_penalties,
    double* out_elapsed_ms) {
  clear_error();
  try {
    if (!ring || !dst_state || slot_index < 0 || slot_index >= ring->capacity) {
      throw std::runtime_error("invalid arguments to rwkv_duplex_ring_restore");
    }
    const auto& slot = ring->slots[static_cast<std::size_t>(slot_index)];
    if (!slot.valid) {
      throw std::runtime_error("cannot restore uninitialized ring buffer slot");
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto& gs = dst_state->gen_state;

    require_cuda_ok(cudaEventRecord(ring->order_event, 0), "record pre-restore event");
    require_cuda_ok(
        cudaStreamWaitEvent(ring->copy_stream, ring->order_event, 0),
        "wait pre-restore event");

    require_cuda_ok(
        cudaMemcpyAsync(
            gs.shift.p, slot.shift_host, static_cast<std::size_t>(ring->shift_bytes),
            cudaMemcpyHostToDevice, ring->copy_stream),
        "restore shift H2D");

    if (ring->use_wkv32) {
      require_cuda_ok(
          cudaMemcpyAsync(
              gs.wkv_state32.p, slot.wkv_host, static_cast<std::size_t>(ring->wkv_bytes),
              cudaMemcpyHostToDevice, ring->copy_stream),
          "restore wkv32 H2D");
    } else {
      require_cuda_ok(
          cudaMemcpyAsync(
              gs.wkv_state.p, slot.wkv_host, static_cast<std::size_t>(ring->wkv_bytes),
              cudaMemcpyHostToDevice, ring->copy_stream),
          "restore wkv16 H2D");
    }

    require_cuda_ok(
        cudaMemcpyAsync(
            gs.elapsed.p, slot.elapsed_host, static_cast<std::size_t>(ring->elapsed_bytes),
            cudaMemcpyHostToDevice, ring->copy_stream),
        "restore elapsed H2D");

    if (slot.has_logits && dst_state->logits.values.p) {
      require_cuda_ok(
          cudaMemcpyAsync(
              dst_state->logits.values.p, slot.logits_host,
              static_cast<std::size_t>(ring->logits_bytes),
              cudaMemcpyHostToDevice, ring->copy_stream),
          "restore logits H2D");
    }

    if (dst_state->penalties.penalties.p) {
      if (restore_sampler_penalties) {
        require_cuda_ok(
            cudaMemcpyAsync(
                dst_state->penalties.penalties.p, slot.penalties_host,
                static_cast<std::size_t>(ring->penalties_bytes),
                cudaMemcpyHostToDevice, ring->copy_stream),
            "restore penalties H2D");
      } else {
        require_cuda_ok(
            cudaMemsetAsync(
                dst_state->penalties.penalties.p, 0,
                static_cast<std::size_t>(ring->penalties_bytes),
                ring->copy_stream),
            "zero penalties on restore");
      }
    }

    require_cuda_ok(cudaStreamSynchronize(ring->copy_stream), "sync ring restore");

    dst_state->has_logits = slot.has_logits;
    gs.wkv32 = slot.wkv32;
    gs.advanced = slot.advanced;

    const auto t1 = std::chrono::steady_clock::now();
    if (out_elapsed_ms) {
      *out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

RWKV_DUPLEX_API int32_t rwkv_duplex_ring_bytes_per_slot(
    const RwkvRingBufferHandle* ring,
    uint64_t* out_bytes) {
  clear_error();
  if (!ring || !out_bytes) {
    set_error("null pointer in rwkv_duplex_ring_bytes_per_slot");
    return -1;
  }
  *out_bytes = ring->slot_stride_bytes;
  return 0;
}

RWKV_DUPLEX_API void rwkv_duplex_ring_destroy(RwkvRingBufferHandle* ring) {
  delete ring;
}

RWKV_DUPLEX_API int32_t rwkv_duplex_cuda_mem_info(
    uint64_t* out_free_bytes,
    uint64_t* out_total_bytes) {
  clear_error();
  try {
    if (!out_free_bytes || !out_total_bytes) {
      throw std::runtime_error("null pointer in rwkv_duplex_cuda_mem_info");
    }
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    require_cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    *out_free_bytes = static_cast<uint64_t>(free_b);
    *out_total_bytes = static_cast<uint64_t>(total_b);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

}  // extern "C"
