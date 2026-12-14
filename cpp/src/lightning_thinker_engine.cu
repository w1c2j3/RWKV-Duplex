#include "backend/rwkv7_fast_v4.cu"

#include "duplex/lightning_thinker_engine.hpp"
#include "modality_fusion.cuh"

#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rwkv7_server {
namespace duplex_detail {

constexpr int kArgmaxBlockThreads = 256;

__global__ void f16_add_bias_silu_kernel(
    const half* d_x,
    const half* d_bias,
    half* d_out,
    int32_t D
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < D) {
        const float z = __half2float(d_x[i]) + (d_bias ? __half2float(d_bias[i]) : 0.0f);
        const float s = 1.0f / (1.0f + expf(-z));
        d_out[i] = __float2half(z * s);
    }
}

__global__ void f16_add_bias_vec_kernel(
    const half* d_x,
    const half* d_bias,
    half* d_out,
    int32_t D
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < D) {
        const float v = __half2float(d_x[i]) + (d_bias ? __half2float(d_bias[i]) : 0.0f);
        d_out[i] = __float2half(v);
    }
}

__global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    int32_t* __restrict__ out_idx
) {
    __shared__ float s_val[kArgmaxBlockThreads];
    __shared__ int32_t s_idx[kArgmaxBlockThreads];

    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int32_t i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float r_val = s_val[threadIdx.x + stride];
            const int32_t r_idx = s_idx[threadIdx.x + stride];
            if (r_val > s_val[threadIdx.x] ||
                (r_val == s_val[threadIdx.x] && r_idx < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = r_val;
                s_idx[threadIdx.x] = r_idx;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        *out_idx = s_idx[0];
    }
}

inline void load_raw_emb_f16_gpu(
    const std::string& model_path,
    const ModelDims& dims,
    DeviceBuffer<half>& d_emb_raw,
    DeviceBuffer<__nv_bfloat16>& d_emb_raw_bf16,
    DeviceBuffer<__nv_bfloat16>& d_ln0_w_bf16,
    DeviceBuffer<__nv_bfloat16>& d_ln0_b_bf16
) {
    const std::size_t elems = static_cast<std::size_t>(dims.vocab) * dims.channels;
    d_emb_raw.resize(elems, "alloc unfolded emb.weight_raw");

    if (llm_infer::is_quantized_archive(model_path)) {
        auto archive = llm_infer::QuantizedArchive::open(model_path);
        if (!archive.ok()) {
            throw std::runtime_error("open quantized archive for raw emb: " + archive.status().message());
        }
        const auto* emb = archive.value().find("emb.weight");
        if (!emb) {
            throw std::runtime_error("quantized archive missing emb.weight");
        }
        std::vector<std::uint8_t> emb_data;
        const auto st = archive.value().read_data(*emb, &emb_data);
        if (!st.ok_status()) {
            throw std::runtime_error("read quantized emb.weight: " + st.message());
        }
        if (emb_data.size() != elems * sizeof(std::uint16_t)) {
            throw std::runtime_error("quantized emb.weight byte size mismatch");
        }
        if (emb->dtype == llm_infer::QuantizedDType::kFloat16) {
            check_cuda(
                cudaMemcpy(d_emb_raw.p, emb_data.data(), emb_data.size(), cudaMemcpyHostToDevice),
                "copy f16 raw emb"
            );
            return;
        }
        if (emb->dtype != llm_infer::QuantizedDType::kBFloat16) {
            throw std::runtime_error("emb.weight must be BF16 or FP16");
        }
        const std::size_t max_chunk_elems = kWeightLoadChunkBytes / sizeof(std::uint16_t);
        DeviceBuffer<std::uint16_t> gpu_bf16;
        gpu_bf16.resize(std::min<std::size_t>(elems, max_chunk_elems), "alloc raw emb bf16 chunk");
        for (std::size_t off = 0; off < elems; off += max_chunk_elems) {
            const std::size_t chunk_elems = std::min(max_chunk_elems, elems - off);
            check_cuda(
                cudaMemcpy(
                    gpu_bf16.p,
                    emb_data.data() + off * sizeof(std::uint16_t),
                    chunk_elems * sizeof(std::uint16_t),
                    cudaMemcpyHostToDevice
                ),
                "copy quantized raw emb chunk"
            );
            rwkv7_v4_bf16_to_f16_launch(
                nullptr,
                gpu_bf16.p,
                reinterpret_cast<std::uint16_t*>(d_emb_raw.p) + off,
                static_cast<long long>(chunk_elems)
            );
            check_cuda(cudaGetLastError(), "convert quantized raw emb bf16->f16");
        }
        check_cuda(cudaDeviceSynchronize(), "sync quantized raw emb load");
        return;
    }

    auto archive = llm_infer::PthArchive::open(model_path, true);
    if (!archive.ok()) {
        throw std::runtime_error("open pth archive for raw emb: " + archive.status().message());
    }
    auto records = llm_infer::parse_pth_tensor_records(archive.value());
    if (!records.ok()) {
        throw std::runtime_error("parse pth records for raw emb: " + records.status().message());
    }
    const llm_infer::TensorRecord* emb_rec = nullptr;
    const llm_infer::TensorRecord* ln0_w_rec = nullptr;
    const llm_infer::TensorRecord* ln0_b_rec = nullptr;
    for (const auto& rec : records.value()) {
        if (rec.name == "emb.weight") emb_rec = &rec;
        else if (rec.name == "blocks.0.ln0.weight") ln0_w_rec = &rec;
        else if (rec.name == "blocks.0.ln0.bias") ln0_b_rec = &rec;
    }
    if (!emb_rec) {
        throw std::runtime_error("pth archive missing emb.weight");
    }
    if (emb_rec->shape != std::vector<std::int64_t>{dims.vocab, dims.channels}) {
        throw std::runtime_error("emb.weight shape mismatch");
    }

    const TensorStorageSource source = tensor_storage_source(archive.value(), *emb_rec);
    const std::size_t max_chunk_elems = kWeightLoadChunkBytes / sizeof(std::uint16_t);
    std::vector<std::uint16_t> host_chunk(std::min<std::size_t>(elems, max_chunk_elems));
    DeviceBuffer<std::uint16_t> gpu_bf16;
    const bool is_bf16_emb = (emb_rec->dtype == llm_infer::TensorDType::kBFloat16);
    if (is_bf16_emb) {
        gpu_bf16.resize(host_chunk.size(), "alloc pth raw emb bf16 chunk");
        d_emb_raw_bf16.resize(elems, "alloc unfolded emb.weight_raw bf16");
    } else if (emb_rec->dtype != llm_infer::TensorDType::kFloat16) {
        throw std::runtime_error("unsupported emb.weight dtype (expected BF16 or FP16)");
    }

    for (std::size_t off = 0; off < elems; off += max_chunk_elems) {
        const std::size_t chunk_elems = std::min(max_chunk_elems, elems - off);
        const std::size_t chunk_bytes = chunk_elems * sizeof(std::uint16_t);
        const auto st = archive.value().read_stored_entry_range(
            *source.entry,
            source.byte_offset + static_cast<std::uint64_t>(off) * sizeof(std::uint16_t),
            host_chunk.data(),
            chunk_bytes
        );
        if (!st.ok_status()) {
            throw std::runtime_error("read emb.weight chunk: " + st.message());
        }
        if (emb_rec->dtype == llm_infer::TensorDType::kFloat16) {
            check_cuda(
                cudaMemcpy(
                    reinterpret_cast<std::uint16_t*>(d_emb_raw.p) + off,
                    host_chunk.data(),
                    chunk_bytes,
                    cudaMemcpyHostToDevice
                ),
                "copy pth f16 raw emb chunk"
            );
        } else {
            check_cuda(
                cudaMemcpy(gpu_bf16.p, host_chunk.data(), chunk_bytes, cudaMemcpyHostToDevice),
                "copy pth bf16 raw emb chunk"
            );
            check_cuda(
                cudaMemcpyAsync(
                    reinterpret_cast<std::uint16_t*>(d_emb_raw_bf16.p) + off,
                    gpu_bf16.p,
                    chunk_bytes,
                    cudaMemcpyDeviceToDevice
                ),
                "copy pth bf16 raw emb to bf16 buf"
            );
            rwkv7_v4_bf16_to_f16_launch(
                nullptr,
                gpu_bf16.p,
                reinterpret_cast<std::uint16_t*>(d_emb_raw.p) + off,
                static_cast<long long>(chunk_elems)
            );
            check_cuda(cudaGetLastError(), "convert pth raw emb bf16->f16");
        }
    }

    if (is_bf16_emb && ln0_w_rec && ln0_b_rec &&
        ln0_w_rec->dtype == llm_infer::TensorDType::kBFloat16 &&
        ln0_b_rec->dtype == llm_infer::TensorDType::kBFloat16) {
        auto upload_bf16_vec = [&](const llm_infer::TensorRecord& rec,
                                   DeviceBuffer<__nv_bfloat16>& dst,
                                   const char* label) {
            auto td = llm_infer::load_tensor_select(archive.value(), rec, true, false, false);
            if (!td.ok() || static_cast<int>(td.value().values_bf16.size()) != dims.channels) {
                return;
            }
            dst.resize(static_cast<std::size_t>(dims.channels), label);
            check_cuda(
                cudaMemcpy(dst.p, td.value().values_bf16.data(),
                           static_cast<std::size_t>(dims.channels) * sizeof(std::uint16_t),
                           cudaMemcpyHostToDevice),
                label
            );
        };
        upload_bf16_vec(*ln0_w_rec, d_ln0_w_bf16, "upload raw ln0_w bf16");
        upload_bf16_vec(*ln0_b_rec, d_ln0_b_bf16, "upload raw ln0_b bf16");
    }

    check_cuda(cudaDeviceSynchronize(), "sync pth raw emb load");
}

inline std::unique_ptr<GpuTensor> load_optional_tool_head_gpu(
    const std::string& pth_path,
    const ModelDims& dims,
    bool required_if_present_file
) {
    if (pth_path.empty() || llm_infer::is_quantized_archive(pth_path)) {
        return nullptr;
    }
    auto archive = llm_infer::PthArchive::open(pth_path, true);
    if (!archive.ok()) {
        if (required_if_present_file) {
            throw std::runtime_error("open tool_head pth failed: " + archive.status().message());
        }
        return nullptr;
    }
    auto records = llm_infer::parse_pth_tensor_records(archive.value());
    if (!records.ok()) {
        if (required_if_present_file) {
            throw std::runtime_error("parse tool_head pth failed: " + records.status().message());
        }
        return nullptr;
    }
    const llm_infer::TensorRecord* rec_ptr = nullptr;
    for (const auto& rec : records.value()) {
        if (rec.name == "tool_head.weight") {
            rec_ptr = &rec;
            break;
        }
    }
    if (!rec_ptr) {
        if (required_if_present_file) {
            throw std::runtime_error("tool_head_path missing tensor 'tool_head.weight'");
        }
        return nullptr;
    }
    if (rec_ptr->shape != std::vector<std::int64_t>{dims.vocab, dims.channels}) {
        throw std::runtime_error("tool_head.weight shape mismatch");
    }

    auto tensor = std::make_unique<GpuTensor>();
    tensor->name = rec_ptr->name;
    tensor->shape = rec_ptr->shape;
    tensor->dtype = GpuTensor::DType::F16;
    const std::size_t elems = static_cast<std::size_t>(dims.vocab) * dims.channels;
    tensor->f16.resize(elems, "alloc tool_head f16");

    if (rec_ptr->dtype == llm_infer::TensorDType::kBFloat16) {
        auto loaded = llm_infer::load_tensor_select(archive.value(), *rec_ptr, true, false, false);
        if (!loaded.ok()) throw std::runtime_error("load tool_head bf16: " + loaded.status().message());
        DeviceBuffer<std::uint16_t> gpu_bf16;
        gpu_bf16.resize(elems, "alloc tool_head bf16 staging");
        check_cuda(
            cudaMemcpy(gpu_bf16.p, loaded.value().values_bf16.data(),
                       elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
            "copy tool_head bf16"
        );
        rwkv7_v4_bf16_to_f16_launch(
            nullptr, gpu_bf16.p, reinterpret_cast<std::uint16_t*>(tensor->f16.p),
            static_cast<long long>(elems)
        );
        check_cuda(cudaGetLastError(), "convert tool_head bf16->f16");
    } else if (rec_ptr->dtype == llm_infer::TensorDType::kFloat16) {
        auto loaded = llm_infer::load_tensor_select(archive.value(), *rec_ptr, false, true, false);
        if (!loaded.ok()) throw std::runtime_error("load tool_head f16: " + loaded.status().message());
        check_cuda(
            cudaMemcpy(tensor->f16.p, loaded.value().values_f16.data(),
                       elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
            "copy tool_head f16"
        );
    } else {
        auto loaded = llm_infer::load_tensor_as_float(archive.value(), *rec_ptr);
        if (!loaded.ok()) throw std::runtime_error("load tool_head f32: " + loaded.status().message());
        std::vector<std::uint16_t> f16_vals(elems);
        for (std::size_t i = 0; i < elems; ++i) {
            f16_vals[i] = llm_infer::float_to_f16_bits(loaded.value().values[i]);
        }
        check_cuda(
            cudaMemcpy(tensor->f16.p, f16_vals.data(), elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
            "copy tool_head f32->f16"
        );
    }
    check_cuda(cudaDeviceSynchronize(), "sync tool_head load");
    return tensor;
}

inline GenerationState create_zero_state_b1(
    const ModelDims& dims,
    bool use_wkv32,
    const std::string& runtime_identity,
    const std::shared_ptr<const rwkv7_miss::AdapterHandle>& adapter
) {
    GenerationState state;
    state.batch_size = 1;
    state.wkv32 = use_wkv32;
    const std::size_t shift_elems = static_cast<std::size_t>(dims.layers) * 2 * dims.channels;
    const std::size_t state_elems =
        static_cast<std::size_t>(dims.layers) * dims.heads * dims.head_size * dims.head_size;
    state.shift.resize(shift_elems, "alloc duplex shift state");
    if (use_wkv32) {
        state.wkv_state32.resize(state_elems, "alloc duplex wkv32 state");
        check_cuda(
            cudaMemset(state.wkv_state32.p, 0, state.wkv_state32.n * sizeof(float)),
            "zero duplex wkv32"
        );
    } else {
        state.wkv_state.resize(state_elems, "alloc duplex wkv state");
        state.wkv_state.zero("zero duplex wkv");
    }
    state.elapsed.resize(1, "alloc duplex elapsed");
    state.shift.zero("zero duplex shift");
    check_cuda(cudaMemset(state.elapsed.p, 0, sizeof(int)), "zero duplex elapsed");
    check_cuda(cudaDeviceSynchronize(), "sync duplex state init");

    if (adapter) {
        bind_adapter(state, adapter);
        state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(*adapter, &state.adapter_cold);
    }
    state.effective_key = rwkv7_miss::effective_model_key(
        runtime_identity, state.adapter.get(), state.initial_state_identity, state.wkv32
    );
    return state;
}

inline void copy_state_from_cache(
    const GenerationState& src,
    GenerationState& dst,
    cudaStream_t stream
) {
    dst.batch_size = src.batch_size;
    dst.row_capacity = src.row_capacity;
    dst.wkv32 = src.wkv32;
    dst.adapter = src.adapter;
    dst.adapter_gpu = src.adapter_gpu;
    dst.effective_key = src.effective_key;
    dst.adapter_identity = src.adapter_identity;
    dst.initial_state_identity = src.initial_state_identity;
    dst.advanced = src.advanced;

    dst.shift.resize(src.shift.n, "clone shift");
    if (src.shift.n > 0) {
        check_cuda(
            cudaMemcpyAsync(
                dst.shift.p, src.shift.p, src.shift.n * sizeof(half),
                cudaMemcpyDeviceToDevice, stream
            ),
            "clone shift D2D"
        );
    }
    if (src.wkv32) {
        dst.wkv_state32.resize(src.wkv_state32.n, "clone wkv32");
        if (src.wkv_state32.n > 0) {
            check_cuda(
                cudaMemcpyAsync(
                    dst.wkv_state32.p, src.wkv_state32.p, src.wkv_state32.n * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream
                ),
                "clone wkv32 D2D"
            );
        }
    } else {
        dst.wkv_state.resize(src.wkv_state.n, "clone wkv");
        if (src.wkv_state.n > 0) {
            check_cuda(
                cudaMemcpyAsync(
                    dst.wkv_state.p, src.wkv_state.p, src.wkv_state.n * sizeof(half),
                    cudaMemcpyDeviceToDevice, stream
                ),
                "clone wkv D2D"
            );
        }
    }
    dst.elapsed.resize(src.elapsed.n, "clone elapsed");
    if (src.elapsed.n > 0) {
        check_cuda(
            cudaMemcpyAsync(
                dst.elapsed.p, src.elapsed.p, src.elapsed.n * sizeof(int),
                cudaMemcpyDeviceToDevice, stream
            ),
            "clone elapsed D2D"
        );
    }
    check_cuda(cudaStreamSynchronize(stream), "sync cloned state");
}

struct B1T1ArenaLayout {
    PathConfig path;
    std::shared_ptr<ForwardResources> resources;
    const rwkv7_miss::GpuLease* uniform_adapter = nullptr;
    half* x0 = nullptr;
    half* final_x = nullptr;
    half* logits_f16 = nullptr;
};

inline B1T1ArenaLayout prepare_b1t1_layout(
    const CudaWeights& weights,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out_logits,
    cudaStream_t stream
) {
    const auto& dims = weights.dims;
    if (state.adapter && !state.adapter_gpu) {
        validate_adapter_dims(*state.adapter, dims);
        state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(*state.adapter, &state.adapter_cold);
    }
    Case run;
    run.B = 1;
    run.T = 1;
    run.wkv32 = use_wkv32;
    run.cmix_sparse = cmix_sparse;

    B1T1ArenaLayout layout;
    layout.path = select_path(run, dims.channels);

    if (!out_logits.backend_workspace) {
        out_logits.backend_workspace = std::make_shared<ForwardResources>();
    }
    layout.resources = std::static_pointer_cast<ForwardResources>(out_logits.backend_workspace);
    layout.resources->arena.allocate(
        static_cast<std::size_t>(dims.channels) * 21 +
        static_cast<std::size_t>(dims.channels) +
        static_cast<std::size_t>(dims.ffn) +
        static_cast<std::size_t>(kLowrankMax) * 4 +
        static_cast<std::size_t>(dims.vocab)
    );
    layout.resources->lt_workspace.resize(
        static_cast<std::size_t>(128) << 20, "alloc duplex cublasLt workspace"
    );

    layout.uniform_adapter = state.adapter ? state.adapter_gpu.get() : nullptr;
    if (layout.uniform_adapter && state.adapter->scale == 0.0f) {
        layout.uniform_adapter = nullptr;
    }
    if (layout.uniform_adapter) {
        refresh_uniform_table(*layout.resources, *layout.uniform_adapter, state.adapter->scale, dims, stream);
    }

    layout.x0 = layout.resources->arena.take(static_cast<std::size_t>(dims.channels), "x0");
    return layout;
}

inline void run_layers_b1t1_from_x0(
    const CudaWeights& weights,
    bool use_wkv32,
    const std::string& cmix_sparse,
    const B1T1ArenaLayout& layout,
    GenerationState& state,
    cudaStream_t stream,
    half*& out_final_x,
    half*& out_logits_f16
) {
    const auto& dims = weights.dims;
    constexpr int B = 1;
    constexpr int T = 1;
    constexpr int rows = 1;
    constexpr int output_rows = 1;
    const int S = state_row_stride(state);
    const int C = dims.channels;
    const int H = dims.heads;
    const int N = dims.head_size;
    const int V = dims.vocab;
    const int F = dims.ffn;

    HalfArena& arena = layout.resources->arena;
    DeviceBuffer<unsigned char>& lt_workspace = layout.resources->lt_workspace;
    const PathConfig& path = layout.path;
    const rwkv7_miss::GpuLease* uniform_adapter = layout.uniform_adapter;
    auto& resources = layout.resources;

    Case run;
    run.B = B;
    run.T = T;
    run.wkv32 = use_wkv32;
    run.cmix_sparse = cmix_sparse;

    const std::size_t row_elems = static_cast<std::size_t>(rows) * C;
    half* x0 = layout.x0;
    half* x1 = arena.take(row_elems, "x1");
    half* xx0 = arena.take(row_elems, "xx0");
    half* xx1 = arena.take(row_elems, "xx1");
    half* xr = arena.take(row_elems, "xr");
    half* xw = arena.take(row_elems, "xw");
    half* xk = arena.take(row_elems, "xk");
    half* xv = arena.take(row_elems, "xv");
    half* xa = arena.take(row_elems, "xa");
    half* xg = arena.take(row_elems, "xg");
    half* r = arena.take(row_elems, "r");
    half* k = arena.take(row_elems, "k");
    half* v_base = arena.take(row_elems, "v_base");
    half* v_first = arena.take(row_elems, "v_first");
    half* v_out = arena.take(row_elems, "v_out");
    half* w1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "w1");
    half* a1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "a1");
    half* g1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "g1");
    half* v1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "v1");
    half* w12 = arena.take(row_elems, "w12");
    half* a12 = arena.take(row_elems, "a12");
    half* g = arena.take(row_elems, "g");
    half* w_raw = arena.take(row_elems, "w_raw");
    half* k2 = xr;
    half* neg_kk = xw;
    half* kka = xk;
    half* y = xv;
    half* y2 = xa;
    half* att_out = xg;
    half* x_after_att = w12;
    half* mixed = k;
    half* hid = arena.take(static_cast<std::size_t>(rows) * F, "ffn_hid");
    half* cmix_out = v_base;
    half* final_x = arena.take(static_cast<std::size_t>(output_rows) * C, "final_x");
    half* logits_f16 = arena.take(static_cast<std::size_t>(output_rows) * V, "logits_f16");

    rwkv7_v3a_layer_norm_f16_launch(
        stream, rows, C, x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), xx0, kLnEps
    );

    half* x_cur = x0;
    half* xx_cur = xx0;
    half* x_next = x1;
    half* xx_next = xx1;
    bool pre_mix_ready = false;

    if (uniform_adapter) {
        resources->adapter_latent.resize(
            rwkv7_miss::forward_rows_scratch(rows, std::max(C, F), resources->uniform_max_rank),
            "duplex adapter latent"
        );
    }

    for (int layer = 0; layer < dims.layers; ++layer) {
        const LayerWeights& w = weights.layers[layer];
        const auto miss_add = [&](int target, const half* input, half* output, bool relu2_input = false) {
            if (!uniform_adapter) return;
            const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
            if (!resources->uniform_present[index]) return;
            const rwkv7_miss::Linear* table = resources->uniform_table.p + index;
            const int max_rank = resources->uniform_max_rank;
            const int in = target == rwkv7_miss::FfnValue ? F : C;
            const int out_features = target == rwkv7_miss::FfnKey ? F : C;
            rwkv7_miss::forward_rows(
                stream, rows, in, out_features, max_rank, nullptr, table,
                input, output, resources->adapter_latent.p, relu2_input
            );
        };

        const int Rw = static_cast<int>(w.att_w1_t->shape[0]);
        const int Ra = static_cast<int>(w.att_a1_t->shape[0]);
        const int Rg = static_cast<int>(w.att_g1_t->shape[0]);
        const int Rv = (layer == 0) ? 0 : static_cast<int>(w.att_v1_t->shape[0]);
        if (Rw > kLowrankMax || Ra > kLowrankMax || Rg > kLowrankMax || Rv > kLowrankMax) {
            throw std::runtime_error("lowrank exceeds arena max");
        }

        half* shift0 = state.shift.p + static_cast<std::size_t>(layer) * 2 * S * C;
        half* shift1 = shift0 + static_cast<std::size_t>(S) * C;
        half* layer_state16 = nullptr;
        float* layer_state32 = nullptr;
        if (use_wkv32) {
            layer_state32 = state.wkv_state32.p + static_cast<std::size_t>(layer) * S * H * N * N;
        } else {
            layer_state16 = state.wkv_state.p + static_cast<std::size_t>(layer) * S * H * N * N;
        }

        if (!pre_mix_ready) {
            rwkv7_tmix_mix6_launch(
                stream, B, T, C, xx_cur, shift0,
                hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
                hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
                xr, xw, xk, xv, xa, xg
            );
        } else {
            pre_mix_ready = false;
        }

        linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xr, w.att_receptance_w, lt_workspace.p, lt_workspace.n, r);
        miss_add(0, xr, r);
        linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xk, w.att_key_w, lt_workspace.p, lt_workspace.n, k);
        miss_add(1, xk, k);
        linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, xv, w.att_value_w, lt_workspace.p, lt_workspace.n, v_base);
        miss_add(2, xv, v_base);
        half* v_use = v_base;
        bool v_done = false;

        if (C >= kLowrankFusedMinC && rows <= kLowrankInRowsT && rows <= kLowrankOutRowsT && layer != 0) {
            rwkv7_v3a_linear_wagv_rank_in_f16_launch(
                stream, rows, C, Rw, Ra, Rg, Rv, xw, xa, xg, xv,
                hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t), w1, a1, g1, v1
            );
        } else if (C >= kLowrankFusedMinC && rows <= kLowrankInRowsT) {
            rwkv7_v3a_linear_wag_rank_in_f16_launch(
                stream, rows, C, Rw, Ra, Rg, xw, xa, xg,
                hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), w1, a1, g1
            );
        } else {
            linear_rank_in_launch(stream, rows, C, Rw, xw, hp(w.att_w1), hp(w.att_w1_t), w1);
            linear_rank_in_launch(stream, rows, C, Ra, xa, hp(w.att_a1), hp(w.att_a1_t), a1);
            linear_rank_in_launch(stream, rows, C, Rg, xg, hp(w.att_g1), hp(w.att_g1_t), g1);
        }

        if (C >= kLowrankFusedMinC && rows <= kLowrankOutRowsT && layer != 0 && rows <= kLowrankInRowsT) {
            rwkv7_v3a_linear_wagv_rank_out_f16_launch(
                stream, rows, C, Rw, Ra, Rg, Rv, w1, a1, g1, v1,
                hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
                v_base, v_first, hp(w.att_v0), w12, a12, g, v_out
            );
            v_use = v_out;
            v_done = true;
        } else if (C >= kLowrankFusedMinC && rows <= kLowrankOutRowsT) {
            rwkv7_v3a_linear_wag_rank_out_f16_launch(
                stream, rows, C, Rw, Ra, Rg, w1, a1, g1,
                hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), w12, a12, g
            );
        } else {
            linear_rank_out_act_launch(stream, rows, Rw, C, w1, hp(w.att_w2), hp(w.att_w2_t), 1, w_raw, w12);
            linear_rank_out_launch(stream, rows, Ra, C, a1, hp(w.att_a2), hp(w.att_a2_t), a12);
            linear_rank_out_act_launch(stream, rows, Rg, C, g1, hp(w.att_g2), hp(w.att_g2_t), 2, w_raw, g);
        }

        if (layer == 0) {
            check_cuda(
                cudaMemcpyAsync(v_first, v_base, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
                "copy v_first"
            );
        } else if (!v_done) {
            if (C >= kLowrankFusedMinC && rows <= kLowrankOutRowsT) {
                rwkv7_v3a_linear_t_vres_f16_launch(
                    stream, rows, Rv, C, v1, hp(w.att_v2_t), v_base, v_first, hp(w.att_v0), v_out
                );
            } else {
                linear_rank_in_launch(stream, rows, C, Rv, xv, hp(w.att_v1), hp(w.att_v1_t), v1);
                linear_rank_out_launch(stream, rows, Rv, C, v1, hp(w.att_v2), hp(w.att_v2_t), w_raw);
                rwkv7_tmix_vres_gate_launch(stream, B, T, C, v_base, v_first, hp(w.att_v0), w_raw, v_out);
            }
            v_use = v_out;
        }

        rwkv7_tmix_kk_a_gate_launch(stream, B, T, C, H, k, hp(w.att_k_k), hp(w.att_a0), a12, hp(w.att_k_a), k2, neg_kk, kka);
        if (use_wkv32) {
            rwkv7_add_vec_launch(stream, C, w12, hp(w.att_w0), w_raw, row_elems);
            rwkv7_wkv_fp32io16_launch(stream, B, T, C, H, 0, layer_state32, r, w_raw, k2, v_use, neg_kk, kka, y);
        } else {
            rwkv7_wkv_fp16_seq_w0_launch(stream, B, T, C, H, layer_state16, r, w12, hp(w.att_w0), k2, v_use, neg_kk, kka, y, state.elapsed.p);
        }

        rwkv7_tmix_lnx_rkvres_xg_launch(stream, B, T, C, H, y, r, k2, v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), g, y2);
        linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, y2, w.att_output_w, lt_workspace.p, lt_workspace.n, att_out);
        miss_add(3, y2, att_out);

        rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(
            stream, rows, C, x_cur, att_out, shift1, hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k), x_after_att, mixed, kLnEps
        );

        linear_orig_layout_launch(stream, path, LinearGroup::FfnKey, rows, C, F, mixed, w.ffn_key_w, lt_workspace.p, lt_workspace.n, hid);
        miss_add(4, mixed, hid);

        const int layer_sparse_max_rows =
            layer < static_cast<int>(weights.cmix_sparse_max_rows_by_layer.size())
                ? weights.cmix_sparse_max_rows_by_layer[static_cast<std::size_t>(layer)]
                : weights.cmix_sparse_max_rows;
        CmixMode cmix_mode = w.ffn_value_w->is_asym() ? CmixMode::Dense : path.cmix;
        if (run.cmix_sparse != "off" && cmix_mode == CmixMode::Dense &&
            w.ffn_value_w->is_int8() && C >= 4096 && rows <= layer_sparse_max_rows) {
            cmix_mode = CmixMode::NoFcRows2;
        }
        if (cmix_mode == CmixMode::NoFcOne) {
            if (w.ffn_value_w->is_int8()) {
                rwkv7_cmix_sparse_down_relu_one_i8_launch(
                    stream, C, F, hid, w.ffn_value_w->i8.p,
                    reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out
                );
            } else {
                rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, hid, hp(w.ffn_value_w), cmix_out);
            }
        } else if (cmix_mode == CmixMode::NoFcRows2) {
            if (w.ffn_value_w->is_int8()) {
                rwkv7_cmix_sparse_down_relu_rows_i8_launch(
                    stream, B, T, C, F, hid, w.ffn_value_w->i8.p,
                    reinterpret_cast<const half*>(w.ffn_value_w->scale.p), cmix_out
                );
            } else {
                rwkv7_cmix_sparse_down_relu_rows_launch(stream, B, T, C, F, hid, hp(w.ffn_value_w), cmix_out);
            }
        } else {
            rwkv7_relu_square_launch(stream, hid, hid, static_cast<long long>(rows) * F);
            if (w.ffn_value_w->is_int8()) {
                rwkv7_w8a16_linear_launch(
                    stream, rows, F, C, hid, w.ffn_value_w->i8.p,
                    reinterpret_cast<const half*>(w.ffn_value_w->scale.p),
                    w.ffn_value_w->i8_packed ? W8BLayout::PackedNK
                                             : (w.ffn_value_w->i8_transposed ? W8BLayout::KN : W8BLayout::NK),
                    cmix_out, lt_workspace.p, lt_workspace.n
                );
            } else if (w.ffn_value_w->is_asym()) {
                rwkv7_asym_linear_launch(
                    stream, rows, F, C, hid, w.ffn_value_w->planes.p,
                    reinterpret_cast<const half2*>(w.ffn_value_w->scale.p), cmix_out,
                    w.ffn_value_w->quant_bits, lt_workspace.p, lt_workspace.n
                );
            } else {
                rwkv7_v3a_linear_f16_launch(stream, rows, F, C, hid, hp(w.ffn_value_w), cmix_out);
            }
        }
        miss_add(5, hid, cmix_out, cmix_mode != CmixMode::Dense);

        if (layer + 1 < dims.layers) {
            const LayerWeights& next = weights.layers[layer + 1];
            if (C != 4096) {
                half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
                rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
                    stream, rows, C, x_after_att, cmix_out, next_shift0,
                    hp(next.ln1_w), hp(next.ln1_b),
                    hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k),
                    hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
                    x_next, xr, xw, xk, xv, xa, xg, kLnEps
                );
                xx_next = x_next;
                pre_mix_ready = true;
            } else {
                rwkv7_v3a_add_layer_norm_f16_launch(
                    stream, rows, C, x_after_att, cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps
                );
            }
            std::swap(x_cur, x_next);
            std::swap(xx_cur, xx_next);
        } else {
            rwkv7_v3a_add_last_layer_norm_f16_launch(
                stream, B, T, C, x_after_att, cmix_out, hp(weights.ln_out_w), hp(weights.ln_out_b), final_x, kLnEps
            );
        }
        check_cuda(cudaGetLastError(), "launch duplex layer");
    }

    rwkv7_v3a_advance_i32_launch(stream, state.elapsed.p, T, B);
    state.advanced = true;
    out_final_x = final_x;
    out_logits_f16 = logits_f16;
}

inline void compute_head_and_argmax(
    const CudaWeights& weights,
    const GpuTensor* head_tensor,
    DeviceBuffer<unsigned char>& lt_workspace,
    const half* final_x,
    half* logits_f16,
    DeviceLogits& out_logits,
    DeviceBuffer<int32_t>& argmax_dev,
    cudaStream_t stream
) {
    const int C = weights.dims.channels;
    const int V = weights.dims.vocab;
    PathConfig head_path;
    head_path.rows = 1;
    head_path.use_batched_rkv = false;
    head_path.cmix = CmixMode::Dense;

    linear_orig_layout_launch(
        stream, head_path, LinearGroup::Head, 1, C, V, final_x,
        head_tensor, lt_workspace.p, lt_workspace.n, logits_f16
    );
    check_cuda(cudaGetLastError(), "launch duplex head");

    out_logits.rows = 1;
    out_logits.vocab_size = V;
    out_logits.values.resize(static_cast<std::size_t>(V), "alloc duplex logits f32");
    rwkv7_v4_f16_to_f32_launch(stream, logits_f16, out_logits.values.p, static_cast<std::size_t>(V));
    check_cuda(cudaGetLastError(), "launch duplex logits f16->f32");

    argmax_dev.resize(1, "alloc duplex argmax");
    argmax_f32_kernel<<<1, kArgmaxBlockThreads, 0, stream>>>(out_logits.values.p, V, argmax_dev.p);
    check_cuda(cudaGetLastError(), "launch duplex argmax");
}

inline void run_duplex_embed_step_b1t1(
    const CudaWeights& weights,
    const DeviceBuffer<half>& d_emb_raw,
    const DeviceBuffer<__nv_bfloat16>& d_emb_raw_bf16,
    const DeviceBuffer<__nv_bfloat16>& d_ln0_w_bf16,
    const DeviceBuffer<__nv_bfloat16>& d_ln0_b_bf16,
    const GpuTensor* tool_head_w,
    bool use_wkv32,
    const std::string& cmix_sparse,
    const duplex::DuplexConfig& cfg,
    const half* d_audio_embed,
    int32_t prev_text_token,
    int32_t prev_tool_token,
    GenerationState& state,
    DeviceLogits& out_text_logits,
    DeviceLogits& out_tool_logits,
    DeviceBuffer<half>& hidden_out,
    DeviceBuffer<int32_t>& text_argmax_dev,
    DeviceBuffer<int32_t>& tool_argmax_dev,
    int32_t& out_text_tok,
    int32_t& out_tool_tok,
    cudaStream_t stream
) {
    const auto& dims = weights.dims;
    const int C = dims.channels;
    const int V = dims.vocab;

    B1T1ArenaLayout layout = prepare_b1t1_layout(
        weights, use_wkv32, cmix_sparse, state, out_text_logits, stream
    );

    if (d_emb_raw_bf16.p != nullptr && d_ln0_w_bf16.p != nullptr && d_ln0_b_bf16.p != nullptr) {
        check_cuda(
            duplex::cuda::launch_modality_fusion_ln0_bf16emb(
                d_audio_embed,
                d_emb_raw_bf16.p,
                prev_text_token,
                prev_tool_token,
                V,
                cfg.alpha_audio,
                cfg.beta_text,
                cfg.gamma_tool,
                d_ln0_w_bf16.p,
                d_ln0_b_bf16.p,
                layout.x0,
                C,
                cfg.layer_norm_eps,
                cfg.keep_ln0_unfolded,
                stream
            ),
            "launch_modality_fusion_ln0_bf16emb"
        );
    } else {
        check_cuda(
            duplex::cuda::launch_modality_fusion_ln0(
                d_audio_embed,
                d_emb_raw.p,
                prev_text_token,
                prev_tool_token,
                V,
                cfg.alpha_audio,
                cfg.beta_text,
                cfg.gamma_tool,
                hp(weights.layers[0].ln0_w),
                hp(weights.layers[0].ln0_b),
                layout.x0,
                C,
                cfg.layer_norm_eps,
                cfg.keep_ln0_unfolded,
                stream
            ),
            "launch_modality_fusion_ln0"
        );
    }

    half* final_x = nullptr;
    half* logits_f16 = nullptr;
    run_layers_b1t1_from_x0(
        weights, use_wkv32, cmix_sparse, layout, state, stream, final_x, logits_f16
    );

    hidden_out.resize(static_cast<std::size_t>(C), "alloc duplex hidden_out");
    check_cuda(
        cudaMemcpyAsync(hidden_out.p, final_x, static_cast<std::size_t>(C) * sizeof(half),
                        cudaMemcpyDeviceToDevice, stream),
        "copy duplex hidden_out"
    );

    compute_head_and_argmax(
        weights, weights.head_w, layout.resources->lt_workspace, final_x, logits_f16,
        out_text_logits, text_argmax_dev, stream
    );

    int32_t host_text = 0;
    int32_t host_tool = duplex::to_id(duplex::ControlToken::kToolPad);
    check_cuda(
        cudaMemcpyAsync(&host_text, text_argmax_dev.p, sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
        "copy duplex text argmax D2H"
    );

    if (tool_head_w != nullptr) {
        compute_head_and_argmax(
            weights, tool_head_w, layout.resources->lt_workspace, final_x, logits_f16,
            out_tool_logits, tool_argmax_dev, stream
        );
        check_cuda(
            cudaMemcpyAsync(&host_tool, tool_argmax_dev.p, sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
            "copy duplex tool argmax D2H"
        );
    }

    check_cuda(cudaStreamSynchronize(stream), "sync duplex step stream");
    out_text_tok = host_text;
    out_tool_tok = host_tool;
}

inline void run_raw_embed_step_b1t1(
    const CudaWeights& weights,
    bool use_wkv32,
    const std::string& cmix_sparse,
    const half* d_embed_in,
    bool apply_ln0,
    GenerationState& state,
    DeviceLogits& workspace_logits,
    half* d_hidden_out,
    cudaStream_t stream
) {
    const int C = weights.dims.channels;
    B1T1ArenaLayout layout = prepare_b1t1_layout(
        weights, use_wkv32, cmix_sparse, state, workspace_logits, stream
    );

    if (apply_ln0) {
        rwkv7_v3a_layer_norm_f16_launch(
            stream, 1, C, d_embed_in, hp(weights.layers[0].ln0_w),
            hp(weights.layers[0].ln0_b), layout.x0, kLnEps
        );
    } else {
        check_cuda(
            cudaMemcpyAsync(layout.x0, d_embed_in, static_cast<std::size_t>(C) * sizeof(half),
                            cudaMemcpyDeviceToDevice, stream),
            "copy raw embed x0"
        );
    }

    half* final_x = nullptr;
    half* logits_f16 = nullptr;
    run_layers_b1t1_from_x0(
        weights, use_wkv32, cmix_sparse, layout, state, stream, final_x, logits_f16
    );
    (void)logits_f16;

    if (d_hidden_out != nullptr) {
        check_cuda(
            cudaMemcpyAsync(d_hidden_out, final_x, static_cast<std::size_t>(C) * sizeof(half),
                            cudaMemcpyDeviceToDevice, stream),
            "copy raw embed hidden_out"
        );
    }
}

struct EngineCore {
    duplex::ILightningThinkerEngine::SessionHandle next_handle = 1;
    std::string runtime_identity = rwkv7_miss::new_runtime_identity();
    bool use_wkv32 = false;
    std::string cmix_sparse = "no-fc";
    duplex::DuplexConfig cfg;
    CudaWeights weights;
    DeviceBuffer<half> d_emb_raw;
    DeviceBuffer<__nv_bfloat16> d_emb_raw_bf16;
    DeviceBuffer<__nv_bfloat16> d_ln0_w_bf16;
    DeviceBuffer<__nv_bfloat16> d_ln0_b_bf16;
    std::unique_ptr<GpuTensor> tool_head_w;
    std::shared_ptr<const rwkv7_miss::AdapterHandle> peft_adapter;
    std::unordered_map<std::string, GenerationState> prompt_cache;

    // Optional duplex checkpoint overlay (AudioAdapter + control tokens + MiSS)
    bool has_duplex_ckpt = false;
    int adap_feat_dim = 0;
    int adap_hidden_dim = 0;
    cublasHandle_t adap_cublas = nullptr;
    DeviceBuffer<half> d_adap_w1;
    DeviceBuffer<half> d_adap_b1;
    DeviceBuffer<half> d_adap_w2;
    DeviceBuffer<half> d_adap_b2;
    DeviceBuffer<half> d_adap_hid;

    struct SessionSlot {
        GenerationState state;
        DeviceLogits logits;
        DeviceLogits tool_logits;
        DeviceBuffer<half> hidden_out;
        DeviceBuffer<int32_t> argmax_dev;
        DeviceBuffer<int32_t> tool_argmax_dev;
    };
    std::unordered_map<duplex::ILightningThinkerEngine::SessionHandle, SessionSlot> sessions;
    std::mutex mu;

    EngineCore(const duplex::LightningThinkerOptions& opt)
        : use_wkv32(opt.use_wkv32),
          cmix_sparse(opt.cmix_sparse),
          cfg(opt.duplex_cfg),
          weights(load_backend_weights(opt.model_path, opt.chunk_load)) {
        configure_w8a16_tuning(weights, opt.model_path, opt.tune_cache, opt.tune_cache_directory, false);
        cfg.thinker_d_model = weights.dims.channels;
        cfg.vocab_size = weights.dims.vocab;

        load_raw_emb_f16_gpu(
            opt.model_path, weights.dims, d_emb_raw, d_emb_raw_bf16, d_ln0_w_bf16, d_ln0_b_bf16
        );

        if (!opt.tool_head_path.empty()) {
            tool_head_w = load_optional_tool_head_gpu(opt.tool_head_path, weights.dims, true);
        } else if (opt.load_tool_head_from_model) {
            tool_head_w = load_optional_tool_head_gpu(opt.model_path, weights.dims, false);
        }

        if (!opt.peft_adapter_path.empty()) {
            auto pkg = rwkv7_miss::load_package(opt.peft_adapter_path);
            peft_adapter = std::make_shared<rwkv7_miss::AdapterHandle>(
                std::move(pkg), opt.peft_adapter_scale
            );
            validate_adapter_dims(*peft_adapter, weights.dims);
        }

        if (!opt.duplex_checkpoint_path.empty()) {
            apply_duplex_checkpoint_overlay(opt.duplex_checkpoint_path);
        }
    }

    ~EngineCore() {
        if (adap_cublas) {
            cublasDestroy(adap_cublas);
            adap_cublas = nullptr;
        }
    }

    void apply_duplex_checkpoint_overlay(const std::string& ckpt_path) {
        auto opened = llm_infer::PthArchive::open(ckpt_path, true);
        if (!opened.ok()) {
            throw std::runtime_error("open duplex checkpoint failed: " + opened.status().message());
        }
        auto parsed = llm_infer::parse_pth_tensor_records(opened.value());
        if (!parsed.ok()) {
            throw std::runtime_error("parse duplex checkpoint failed: " + parsed.status().message());
        }

        std::map<std::string, llm_infer::TensorRecord> recs;
        for (const auto& r : parsed.value()) {
            recs.emplace(r.name, r);
        }

        const int C = weights.dims.channels;
        const int V = weights.dims.vocab;
        const int ctrl_base = duplex::to_id(duplex::ControlToken::kDuplexSil);

        auto load_f32 = [&](const llm_infer::TensorRecord& r) -> std::vector<float> {
            auto td = llm_infer::load_tensor_as_float(opened.value(), r);
            if (!td.ok()) {
                throw std::runtime_error("load ckpt tensor " + r.name + ": " + td.status().message());
            }
            for (float v : td.value().values) {
                if (!std::isfinite(v)) {
                    throw std::runtime_error("non-finite value in duplex checkpoint: " + r.name);
                }
            }
            return std::move(td.value().values);
        };

        auto to_f16_vec = [](const std::vector<float>& vals) -> std::vector<std::uint16_t> {
            std::vector<std::uint16_t> out(vals.size());
            for (std::size_t i = 0; i < vals.size(); ++i) {
                out[i] = llm_infer::float_to_f16_bits(vals[i]);
            }
            return out;
        };

        // 1. Fusion scalars
        if (auto it = recs.find("duplex.fusion_scalars"); it != recs.end()) {
            const auto vals = load_f32(it->second);
            if (vals.size() != 3) {
                throw std::runtime_error("duplex.fusion_scalars must have 3 elements");
            }
            cfg.alpha_audio = vals[0];
            cfg.beta_text = vals[1];
            cfg.gamma_tool = vals[2];
        }

        // 2. Control embeddings [num_ctrl, C] -> GPU d_emb_raw[65530..] & d_emb_raw_bf16[65530..]
        if (auto it = recs.find("duplex.emb_control"); it != recs.end()) {
            if (it->second.shape.size() != 2 || it->second.shape[1] != C ||
                ctrl_base + it->second.shape[0] > V) {
                throw std::runtime_error("duplex.emb_control shape mismatch");
            }
            const auto vals = load_f32(it->second);
            const auto f16 = to_f16_vec(vals);
            check_cuda(
                cudaMemcpy(
                    reinterpret_cast<std::uint16_t*>(d_emb_raw.p) +
                        static_cast<std::size_t>(ctrl_base) * C,
                    f16.data(),
                    f16.size() * sizeof(std::uint16_t),
                    cudaMemcpyHostToDevice
                ),
                "patch duplex.emb_control"
            );
            if (d_emb_raw_bf16.p != nullptr) {
                std::vector<std::uint16_t> bf16(vals.size());
                for (std::size_t i = 0; i < vals.size(); ++i) {
                    bf16[i] = llm_infer::float_to_bf16_bits(vals[i]);
                }
                check_cuda(
                    cudaMemcpy(
                        reinterpret_cast<std::uint16_t*>(d_emb_raw_bf16.p) +
                            static_cast<std::size_t>(ctrl_base) * C,
                        bf16.data(),
                        bf16.size() * sizeof(std::uint16_t),
                        cudaMemcpyHostToDevice
                    ),
                    "patch duplex.emb_control bf16"
                );
            }
        }

        // 3. Control head rows [num_ctrl, C] -> GPU weights.head_w->f16[65530..]
        if (auto it = recs.find("duplex.head_control"); it != recs.end()) {
            if (it->second.shape.size() != 2 || it->second.shape[1] != C ||
                ctrl_base + it->second.shape[0] > V) {
                throw std::runtime_error("duplex.head_control shape mismatch");
            }
            if (!weights.head_w->is_int8() && !weights.head_w->is_asym()) {
                const auto f16 = to_f16_vec(load_f32(it->second));
                check_cuda(
                    cudaMemcpy(
                        reinterpret_cast<std::uint16_t*>(weights.head_w->f16.p) +
                            static_cast<std::size_t>(ctrl_base) * C,
                        f16.data(),
                        f16.size() * sizeof(std::uint16_t),
                        cudaMemcpyHostToDevice
                    ),
                    "patch duplex.head_control"
                );
            }
        }

        // 4. Audio Adapter MLP (W1/b1/W2/b2)
        if (auto w1_it = recs.find("duplex.audio_adapter.w1"); w1_it != recs.end()) {
            auto b1_it = recs.find("duplex.audio_adapter.b1");
            auto w2_it = recs.find("duplex.audio_adapter.w2");
            auto b2_it = recs.find("duplex.audio_adapter.b2");
            if (b1_it == recs.end() || w2_it == recs.end() || b2_it == recs.end()) {
                throw std::runtime_error("incomplete duplex.audio_adapter tensors in checkpoint");
            }
            if (w1_it->second.shape.size() != 2 || w2_it->second.shape.size() != 2) {
                throw std::runtime_error("invalid audio_adapter weight rank");
            }
            const int H_adap = static_cast<int>(w1_it->second.shape[0]);
            const int F_in = static_cast<int>(w1_it->second.shape[1]);
            if (H_adap <= 0 || F_in <= 0 ||
                b1_it->second.shape != std::vector<std::int64_t>{H_adap} ||
                w2_it->second.shape != std::vector<std::int64_t>{C, H_adap} ||
                b2_it->second.shape != std::vector<std::int64_t>{C}) {
                throw std::runtime_error("audio_adapter shape mismatch against model channels");
            }

            adap_hidden_dim = H_adap;
            adap_feat_dim = F_in;
            auto upload_f16 = [&](DeviceBuffer<half>& dst, const llm_infer::TensorRecord& r, const char* lbl) {
                const auto f16 = to_f16_vec(load_f32(r));
                dst.resize(f16.size(), lbl);
                check_cuda(
                    cudaMemcpy(dst.p, f16.data(), f16.size() * sizeof(half), cudaMemcpyHostToDevice),
                    lbl
                );
            };
            upload_f16(d_adap_w1, w1_it->second, "upload adap w1");
            upload_f16(d_adap_b1, b1_it->second, "upload adap b1");
            upload_f16(d_adap_w2, w2_it->second, "upload adap w2");
            upload_f16(d_adap_b2, b2_it->second, "upload adap b2");
            d_adap_hid.resize(static_cast<std::size_t>(H_adap), "alloc adap hid");

            if (cublasCreate(&adap_cublas) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("adap_cublas create failed");
            }
        }

        // 5. MiSS Adapter weights (blocks.{l}.{target_name}.miss_D)
        float miss_scale = 1.0f;
        if (auto meta_it = recs.find("duplex.miss_meta"); meta_it != recs.end()) {
            const auto meta = load_f32(meta_it->second);
            if (meta.size() >= 2 && meta[0] > 0.0f) {
                miss_scale = meta[1] / meta[0];
            }
        }

        auto pkg = std::make_shared<rwkv7_miss::Package>();
        pkg->version = rwkv7_miss::fingerprint_file(ckpt_path);
        for (int l = 0; l < weights.dims.layers; ++l) {
            for (int t = 0; t < rwkv7_miss::TargetCount; ++t) {
                const std::string tname = "blocks." + std::to_string(l) + "." +
                                          rwkv7_miss::target_names[static_cast<std::size_t>(t)] + ".miss_D";
                auto it = recs.find(tname);
                if (it == recs.end()) continue;
                const auto& r = it->second;
                if (r.shape.size() != 2) {
                    throw std::runtime_error("invalid miss_D tensor shape: " + tname);
                }
                const int expected_in = (t == rwkv7_miss::FfnValue) ? weights.dims.ffn : C;
                const int expected_out = (t == rwkv7_miss::FfnKey) ? weights.dims.ffn : C;
                const int out_dim = static_cast<int>(r.shape[0]);
                const int rank = static_cast<int>(r.shape[1]);
                if (out_dim != expected_out || rank <= 0) {
                    throw std::runtime_error("miss_D dims mismatch: " + tname);
                }
                rwkv7_miss::HostTensor ht;
                ht.layer = l;
                ht.target = t;
                ht.in = expected_in;
                ht.out = out_dim;
                ht.rank = rank;
                ht.offset = pkg->data.size();
                ht.a_offset = 0;
                const auto f16 = to_f16_vec(load_f32(r));
                pkg->data.insert(pkg->data.end(), f16.begin(), f16.end());
                pkg->tensors.push_back(ht);
            }
        }
        if (!pkg->tensors.empty()) {
            peft_adapter = std::make_shared<rwkv7_miss::AdapterHandle>(std::move(pkg), miss_scale);
            validate_adapter_dims(*peft_adapter, weights.dims);
        }

        has_duplex_ckpt = true;
    }
};

} // namespace duplex_detail
} // namespace rwkv7_server

namespace duplex {

struct LightningThinkerEngine::Impl {
    explicit Impl(const LightningThinkerOptions& options)
        : core(options) {}

    rwkv7_server::duplex_detail::EngineCore core;
};

LightningThinkerEngine::LightningThinkerEngine(const LightningThinkerOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

LightningThinkerEngine::~LightningThinkerEngine() = default;

ILightningThinkerEngine::SessionHandle LightningThinkerEngine::create_session(
    const std::string& system_prompt_cache_key
) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    const SessionHandle handle = impl_->core.next_handle++;
    auto& slot = impl_->core.sessions[handle];
    auto it = impl_->core.prompt_cache.find(system_prompt_cache_key);
    if (it != impl_->core.prompt_cache.end()) {
        rwkv7_server::duplex_detail::copy_state_from_cache(it->second, slot.state, nullptr);
    } else {
        slot.state = rwkv7_server::duplex_detail::create_zero_state_b1(
            impl_->core.weights.dims,
            impl_->core.use_wkv32,
            impl_->core.runtime_identity,
            impl_->core.peft_adapter
        );
    }
    return handle;
}

void LightningThinkerEngine::destroy_session(SessionHandle session) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    impl_->core.sessions.erase(session);
}

void LightningThinkerEngine::reset_session_to_cached_prompt(
    SessionHandle session,
    const std::string& system_prompt_cache_key
) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    auto s_it = impl_->core.sessions.find(session);
    if (s_it == impl_->core.sessions.end()) {
        throw std::runtime_error("reset_session_to_cached_prompt: invalid session handle");
    }
    auto c_it = impl_->core.prompt_cache.find(system_prompt_cache_key);
    if (c_it != impl_->core.prompt_cache.end()) {
        rwkv7_server::duplex_detail::copy_state_from_cache(c_it->second, s_it->second.state, nullptr);
    } else {
        s_it->second.state = rwkv7_server::duplex_detail::create_zero_state_b1(
            impl_->core.weights.dims,
            impl_->core.use_wkv32,
            impl_->core.runtime_identity,
            impl_->core.peft_adapter
        );
    }
}

void LightningThinkerEngine::forward_duplex_step(
    SessionHandle session,
    const __half* d_audio_embed,
    int32_t prev_text_token,
    int32_t prev_tool_token,
    ThinkerStepOutput& out,
    cudaStream_t stream
) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    auto it = impl_->core.sessions.find(session);
    if (it == impl_->core.sessions.end()) {
        throw std::runtime_error("forward_duplex_step: invalid session handle");
    }
    auto& slot = it->second;
    int32_t next_text = 0;
    int32_t next_tool = to_id(ControlToken::kToolPad);
    rwkv7_server::duplex_detail::run_duplex_embed_step_b1t1(
        impl_->core.weights,
        impl_->core.d_emb_raw,
        impl_->core.d_emb_raw_bf16,
        impl_->core.d_ln0_w_bf16,
        impl_->core.d_ln0_b_bf16,
        impl_->core.tool_head_w.get(),
        impl_->core.use_wkv32,
        impl_->core.cmix_sparse,
        impl_->core.cfg,
        d_audio_embed,
        prev_text_token,
        prev_tool_token,
        slot.state,
        slot.logits,
        slot.tool_logits,
        slot.hidden_out,
        slot.argmax_dev,
        slot.tool_argmax_dev,
        next_text,
        next_tool,
        stream
    );
    out.d_hidden_out = slot.hidden_out.p;
    out.text_token = next_text;
    out.tool_token = next_tool;
}

int LightningThinkerEngine::d_model() const noexcept {
    return impl_->core.weights.dims.channels;
}

const __half* LightningThinkerEngine::raw_emb_table_gpu() const noexcept {
    return impl_->core.d_emb_raw.p;
}

const __half* LightningThinkerEngine::ln0_weight_gpu() const noexcept {
    return reinterpret_cast<const __half*>(
        impl_->core.weights.layers[0].ln0_w->f16.p
    );
}

const __half* LightningThinkerEngine::ln0_bias_gpu() const noexcept {
    return reinterpret_cast<const __half*>(
        impl_->core.weights.layers[0].ln0_b->f16.p
    );
}

void LightningThinkerEngine::cache_system_prompt(
    const std::string& cache_key,
    const std::vector<int64_t>& token_ids
) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    auto state = rwkv7_server::duplex_detail::create_zero_state_b1(
        impl_->core.weights.dims,
        impl_->core.use_wkv32,
        impl_->core.runtime_identity,
        impl_->core.peft_adapter
    );
    if (!token_ids.empty()) {
        rwkv7_server::DeviceLogits tmp_logits;
        constexpr std::size_t kChunk = 128;
        for (std::size_t off = 0; off < token_ids.size(); off += kChunk) {
            const std::size_t n = std::min(kChunk, token_ids.size() - off);
            std::vector<int64_t> chunk(
                token_ids.begin() + static_cast<std::ptrdiff_t>(off),
                token_ids.begin() + static_cast<std::ptrdiff_t>(off + n)
            );
            rwkv7_server::run_backend_forward(
                impl_->core.weights,
                {std::move(chunk)},
                impl_->core.use_wkv32,
                impl_->core.cmix_sparse,
                state,
                tmp_logits
            );
        }
        state.advanced = true;
    }
    impl_->core.prompt_cache[cache_key] = std::move(state);
}

void LightningThinkerEngine::snapshot_session(
    SessionHandle session,
    const std::string& cache_key
) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    auto s_it = impl_->core.sessions.find(session);
    if (s_it == impl_->core.sessions.end()) {
        throw std::runtime_error("snapshot_session: invalid session handle");
    }
    rwkv7_server::GenerationState dst;
    rwkv7_server::duplex_detail::copy_state_from_cache(s_it->second.state, dst, nullptr);
    impl_->core.prompt_cache[cache_key] = std::move(dst);
}

void LightningThinkerEngine::forward_tokens_prefill(
    SessionHandle session,
    const std::vector<int64_t>& token_ids,
    std::vector<float>& host_logits_out
) {
    if (token_ids.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    auto it = impl_->core.sessions.find(session);
    if (it == impl_->core.sessions.end()) {
        throw std::runtime_error("forward_tokens_prefill: invalid session handle");
    }
    auto& slot = it->second;
    constexpr std::size_t kChunk = 128;
    for (std::size_t off = 0; off < token_ids.size(); off += kChunk) {
        const std::size_t n = std::min(kChunk, token_ids.size() - off);
        std::vector<int64_t> chunk(
            token_ids.begin() + static_cast<std::ptrdiff_t>(off),
            token_ids.begin() + static_cast<std::ptrdiff_t>(off + n)
        );
        rwkv7_server::run_backend_forward(
            impl_->core.weights,
            {std::move(chunk)},
            impl_->core.use_wkv32,
            impl_->core.cmix_sparse,
            slot.state,
            slot.logits
        );
    }
    slot.state.advanced = true;
    host_logits_out.resize(slot.logits.values.n);
    if (slot.logits.values.n > 0) {
        rwkv7_fast_v4::check_cuda(
            cudaMemcpy(
                host_logits_out.data(),
                slot.logits.values.p,
                slot.logits.values.n * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            "copy prefill logits D2H"
        );
    }
}

void LightningThinkerEngine::set_fusion_weights(
    float alpha_audio,
    float beta_text,
    float gamma_tool
) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    impl_->core.cfg.alpha_audio = alpha_audio;
    impl_->core.cfg.beta_text = beta_text;
    impl_->core.cfg.gamma_tool = gamma_tool;
}

void LightningThinkerEngine::set_cmix_sparse(const std::string& mode) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    impl_->core.cmix_sparse = mode;
}

int LightningThinkerEngine::vocab_size() const noexcept {
    return impl_->core.weights.dims.vocab;
}

int LightningThinkerEngine::num_layers() const noexcept {
    return impl_->core.weights.dims.layers;
}

bool LightningThinkerEngine::has_tool_head() const noexcept {
    return impl_->core.tool_head_w != nullptr;
}

bool LightningThinkerEngine::has_duplex_checkpoint() const noexcept {
    return impl_->core.has_duplex_ckpt;
}

int LightningThinkerEngine::audio_feat_dim() const noexcept {
    return impl_->core.adap_feat_dim;
}

void LightningThinkerEngine::project_audio_features_gpu(
    const __half* d_audio_feat_F,
    __half* d_embed_C_out,
    cudaStream_t stream
) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    auto& c = impl_->core;
    if (!c.adap_cublas || c.adap_feat_dim <= 0 || c.adap_hidden_dim <= 0) {
        throw std::runtime_error("project_audio_features_gpu called without loaded duplex audio_adapter");
    }
    if (!d_audio_feat_F || !d_embed_C_out) {
        throw std::invalid_argument("project_audio_features_gpu null pointer");
    }
    if (cublasSetStream(c.adap_cublas, stream) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("adap_cublas SetStream failed");
    }
    const int F = c.adap_feat_dim;
    const int H_adap = c.adap_hidden_dim;
    const int C = c.weights.dims.channels;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // 1. hidden = W1[H_adap, F] @ x[F]
    if (cublasGemmEx(
            c.adap_cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            H_adap,
            1,
            F,
            &alpha,
            c.d_adap_w1.p,
            CUDA_R_16F,
            F,
            d_audio_feat_F,
            CUDA_R_16F,
            F,
            &beta,
            c.d_adap_hid.p,
            CUDA_R_16F,
            H_adap,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("adap_cublas w1 gemm failed");
    }
    rwkv7_server::duplex_detail::f16_add_bias_silu_kernel<<<(H_adap + 255) / 256, 256, 0, stream>>>(
        c.d_adap_hid.p, c.d_adap_b1.p, c.d_adap_hid.p, H_adap
    );
    rwkv7_fast_v4::check_cuda(cudaGetLastError(), "adap silu kernel");

    // 2. out = W2[C, H_adap] @ hidden + b2
    if (cublasGemmEx(
            c.adap_cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            C,
            1,
            H_adap,
            &alpha,
            c.d_adap_w2.p,
            CUDA_R_16F,
            H_adap,
            c.d_adap_hid.p,
            CUDA_R_16F,
            H_adap,
            &beta,
            d_embed_C_out,
            CUDA_R_16F,
            C,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("adap_cublas w2 gemm failed");
    }
    rwkv7_server::duplex_detail::f16_add_bias_vec_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
        d_embed_C_out, c.d_adap_b2.p, d_embed_C_out, C
    );
    rwkv7_fast_v4::check_cuda(cudaGetLastError(), "adap b2 kernel");
}

const float* LightningThinkerEngine::last_text_logits_gpu(SessionHandle session) const {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    auto it = impl_->core.sessions.find(session);
    if (it == impl_->core.sessions.end()) {
        throw std::runtime_error("last_text_logits_gpu: invalid session handle");
    }
    return it->second.logits.values.p;
}

void LightningThinkerEngine::copy_last_text_logits_host(
    SessionHandle session,
    std::vector<float>& out
) const {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    auto it = impl_->core.sessions.find(session);
    if (it == impl_->core.sessions.end()) {
        throw std::runtime_error("copy_last_text_logits_host: invalid session handle");
    }
    const auto& vals = it->second.logits.values;
    out.resize(vals.n);
    if (vals.n > 0) {
        rwkv7_fast_v4::check_cuda(
            cudaMemcpy(out.data(), vals.p, vals.n * sizeof(float), cudaMemcpyDeviceToHost),
            "copy last_text_logits D2H"
        );
    }
}

void LightningThinkerEngine::copy_last_tool_logits_host(
    SessionHandle session,
    std::vector<float>& out
) const {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    auto it = impl_->core.sessions.find(session);
    if (it == impl_->core.sessions.end()) {
        throw std::runtime_error("copy_last_tool_logits_host: invalid session handle");
    }
    const auto& vals = it->second.tool_logits.values;
    out.resize(vals.n);
    if (vals.n > 0) {
        rwkv7_fast_v4::check_cuda(
            cudaMemcpy(out.data(), vals.p, vals.n * sizeof(float), cudaMemcpyDeviceToHost),
            "copy last_tool_logits D2H"
        );
    }
}

void LightningThinkerEngine::forward_raw_embed_step(
    SessionHandle session,
    const __half* d_embed_in,
    bool apply_ln0,
    __half* d_hidden_out,
    cudaStream_t stream
) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    auto it = impl_->core.sessions.find(session);
    if (it == impl_->core.sessions.end()) {
        throw std::runtime_error("forward_raw_embed_step: invalid session handle");
    }
    auto& slot = it->second;
    rwkv7_server::duplex_detail::run_raw_embed_step_b1t1(
        impl_->core.weights,
        impl_->core.use_wkv32,
        impl_->core.cmix_sparse,
        d_embed_in,
        apply_ln0,
        slot.state,
        slot.logits,
        d_hidden_out,
        stream
    );
}

void LightningThinkerEngine::reference_decode_step(
    SessionHandle session,
    int64_t token_id,
    std::vector<float>& host_logits_out
) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    auto it = impl_->core.sessions.find(session);
    if (it == impl_->core.sessions.end()) {
        throw std::runtime_error("reference_decode_step: invalid session handle");
    }
    auto& slot = it->second;
    rwkv7_server::run_backend_forward(
        impl_->core.weights,
        {{token_id}},
        impl_->core.use_wkv32,
        impl_->core.cmix_sparse,
        slot.state,
        slot.logits
    );
    slot.state.advanced = true;
    host_logits_out.resize(slot.logits.values.n);
    if (slot.logits.values.n > 0) {
        rwkv7_fast_v4::check_cuda(
            cudaMemcpy(
                host_logits_out.data(),
                slot.logits.values.p,
                slot.logits.values.n * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            "copy reference logits D2H"
        );
    }
}

} // namespace duplex
