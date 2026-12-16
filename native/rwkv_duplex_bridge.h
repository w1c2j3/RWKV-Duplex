#pragma once

#include <stdint.h>

#ifdef _WIN32
#  ifdef RWKV_DUPLEX_BRIDGE_EXPORTS
#    define RWKV_DUPLEX_API __declspec(dllexport)
#  else
#    define RWKV_DUPLEX_API __declspec(dllimport)
#  endif
#else
#  define RWKV_DUPLEX_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RwkvEngineHandle RwkvEngineHandle;
typedef struct RwkvStateHandle RwkvStateHandle;
typedef struct RwkvRingBufferHandle RwkvRingBufferHandle;

typedef struct RwkvModelInfo {
  int32_t vocab_size;
  int32_t hidden_size;
  int32_t num_layers;
  int32_t use_wkv32;
  uint64_t shift_bytes;
  uint64_t wkv_bytes;
  uint64_t elapsed_bytes;
  uint64_t total_state_bytes;
} RwkvModelInfo;

typedef struct RwkvSampleParams {
  double temperature;
  int32_t top_k;
  double top_p;
  double alpha_presence;
  double alpha_frequency;
  double alpha_decay;
} RwkvSampleParams;

/* Last thread-local error message (UTF-8, empty string if none). */
RWKV_DUPLEX_API const char* rwkv_duplex_last_error(void);

/* Engine lifecycle */
RWKV_DUPLEX_API RwkvEngineHandle* rwkv_duplex_engine_create(
    const char* model_path,
    const char* vocab_path,
    int32_t use_wkv32,
    int32_t chunk_load,
    const char* cmix_sparse,
    const char* tune_cache,
    int32_t retune,
    const char* tune_cache_dir);

RWKV_DUPLEX_API void rwkv_duplex_engine_destroy(RwkvEngineHandle* engine);

RWKV_DUPLEX_API int32_t rwkv_duplex_engine_info(
    const RwkvEngineHandle* engine,
    RwkvModelInfo* out_info);

/* Tokenizer */
RWKV_DUPLEX_API int32_t rwkv_duplex_encode(
    const RwkvEngineHandle* engine,
    const char* utf8_text,
    int32_t text_len,
    int32_t* out_ids,
    int32_t capacity,
    int32_t* out_len);

RWKV_DUPLEX_API int32_t rwkv_duplex_decode(
    const RwkvEngineHandle* engine,
    const int32_t* ids,
    int32_t count,
    char* out_buf,
    int32_t buf_capacity,
    int32_t* out_len);

/* Working GPU state lifecycle (B=1 per duplex stream) */
RWKV_DUPLEX_API RwkvStateHandle* rwkv_duplex_state_create(
    const RwkvEngineHandle* engine);

RWKV_DUPLEX_API RwkvStateHandle* rwkv_duplex_state_load_pth(
    const RwkvEngineHandle* engine,
    const char* pth_path);

RWKV_DUPLEX_API int32_t rwkv_duplex_state_reset(
    const RwkvEngineHandle* engine,
    RwkvStateHandle* state);

RWKV_DUPLEX_API int32_t rwkv_duplex_state_reset_sampler(
    RwkvStateHandle* state);

RWKV_DUPLEX_API int32_t rwkv_duplex_state_copy_d2d(
    const RwkvEngineHandle* engine,
    const RwkvStateHandle* src,
    RwkvStateHandle* dst);

RWKV_DUPLEX_API int32_t rwkv_duplex_state_get_elapsed(
    const RwkvStateHandle* state,
    int32_t* out_elapsed);

RWKV_DUPLEX_API void rwkv_duplex_state_destroy(RwkvStateHandle* state);

/* Forward passes & sampling */
RWKV_DUPLEX_API int32_t rwkv_duplex_forward_prefill(
    const RwkvEngineHandle* engine,
    RwkvStateHandle* state,
    const int64_t* tokens,
    int32_t count,
    int32_t chunk_size);

RWKV_DUPLEX_API int32_t rwkv_duplex_forward_decode(
    const RwkvEngineHandle* engine,
    RwkvStateHandle* state,
    int64_t token_id);

RWKV_DUPLEX_API int32_t rwkv_duplex_forward_embeds_host_f16(
    const RwkvEngineHandle* engine,
    RwkvStateHandle* state,
    const uint16_t* host_embeds_f16,
    int32_t seq_len,
    int32_t apply_ln0);

RWKV_DUPLEX_API int32_t rwkv_duplex_forward_embeds_device_f16(
    const RwkvEngineHandle* engine,
    RwkvStateHandle* state,
    const void* device_embeds_f16,
    int32_t seq_len,
    int32_t apply_ln0);

/* Copies embedding rows for token_ids from GPU raw embedding table to host fp16 buffer (for testing/Phase 2). */
RWKV_DUPLEX_API int32_t rwkv_duplex_lookup_raw_embeds_host_f16(
    const RwkvEngineHandle* engine,
    const int32_t* token_ids,
    int32_t count,
    uint16_t* out_host_f16);

RWKV_DUPLEX_API int32_t rwkv_duplex_sample(
    RwkvStateHandle* state,
    const RwkvSampleParams* params,
    int32_t* out_token_id);

RWKV_DUPLEX_API int32_t rwkv_duplex_get_logits_f32(
    const RwkvStateHandle* state,
    float* out_logits,
    int32_t vocab_size);

RWKV_DUPLEX_API int32_t rwkv_duplex_get_token_logits_f32(
    const RwkvStateHandle* state,
    const int32_t* token_ids,
    int32_t count,
    float* out_values);

/* Zero-VRAM Pinned CPU RAM State Ring Buffer for sub-millisecond State Rollback */
RWKV_DUPLEX_API RwkvRingBufferHandle* rwkv_duplex_ring_create(
    const RwkvEngineHandle* engine,
    int32_t capacity);

RWKV_DUPLEX_API int32_t rwkv_duplex_ring_capture(
    RwkvRingBufferHandle* ring,
    int32_t slot_index,
    const RwkvStateHandle* src_state,
    double* out_elapsed_ms);

RWKV_DUPLEX_API int32_t rwkv_duplex_ring_restore(
    RwkvRingBufferHandle* ring,
    int32_t slot_index,
    RwkvStateHandle* dst_state,
    int32_t restore_sampler_penalties,
    double* out_elapsed_ms);

RWKV_DUPLEX_API int32_t rwkv_duplex_ring_bytes_per_slot(
    const RwkvRingBufferHandle* ring,
    uint64_t* out_bytes);

RWKV_DUPLEX_API void rwkv_duplex_ring_destroy(RwkvRingBufferHandle* ring);

/* GPU memory query helper */
RWKV_DUPLEX_API int32_t rwkv_duplex_cuda_mem_info(
    uint64_t* out_free_bytes,
    uint64_t* out_total_bytes);

#ifdef __cplusplus
}
#endif
