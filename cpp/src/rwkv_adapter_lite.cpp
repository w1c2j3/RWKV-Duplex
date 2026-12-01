#include "rwkv/io/fingerprint.hpp"
#include "rwkv/runtime/rwkv_adapter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <openssl/evp.h>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace rwkv7_miss {

const std::array<const char*, TargetCount> target_names = {
    "att.receptance.weight", "att.key.weight", "att.value.weight",
    "att.output.weight",     "ffn.key.weight", "ffn.value.weight"};

namespace {

std::string extract_json_string(const std::string& json_str, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const size_t pos = json_str.find(needle);
    if (pos == std::string::npos) return {};
    const size_t colon = json_str.find(':', pos + needle.size());
    if (colon == std::string::npos) return {};
    const size_t q1 = json_str.find('"', colon + 1);
    if (q1 == std::string::npos) return {};
    const size_t q2 = json_str.find('"', q1 + 1);
    if (q2 == std::string::npos) return {};
    return json_str.substr(q1 + 1, q2 - q1 - 1);
}

bool has_format_version_1(const std::string& json_str) {
    const size_t pos = json_str.find("\"format_version\"");
    if (pos == std::string::npos) return false;
    const size_t colon = json_str.find(':', pos);
    if (colon == std::string::npos) return false;
    size_t idx = colon + 1;
    while (idx < json_str.size() && (json_str[idx] == ' ' || json_str[idx] == '\t')) ++idx;
    return idx < json_str.size() && json_str[idx] == '1';
}

} // namespace

std::string fingerprint_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot fingerprint " + path);
    }
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(
        EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
        throw std::runtime_error("SHA256 init");
    }
    std::vector<char> buf(4 << 20);
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        if (EVP_DigestUpdate(ctx.get(), buf.data(), static_cast<size_t>(f.gcount())) != 1) {
            throw std::runtime_error("SHA256 update");
        }
    }
    if (!f.eof()) {
        throw std::runtime_error("fingerprint read error");
    }
    unsigned char digest[32];
    unsigned int n = 0;
    if (EVP_DigestFinal_ex(ctx.get(), digest, &n) != 1 || n != 32) {
        throw std::runtime_error("SHA256 finalize");
    }
    std::ostringstream out;
    for (unsigned char x : digest) {
        out << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(x);
    }
    return out.str();
}

void write_source_fingerprint(const std::string& source, const std::string& output) {
    const std::string src_hash = fingerprint_file(source);
    const std::string dst_hash = fingerprint_file(output);
    const std::string path = output + ".source.json";
    {
        std::ofstream f(path + ".tmp");
        f << "{\"format_version\":1,\"source_sha256\":\"" << src_hash
          << "\",\"runtime_sha256\":\"" << dst_hash << "\"}\n";
        if (!f) {
            throw std::runtime_error("source manifest write failed");
        }
    }
    std::filesystem::rename(path + ".tmp", path);
}

std::string source_fingerprint(const std::string& path) {
    const std::string digest = fingerprint_file(path);
    std::ifstream f(path + ".source.json");
    if (!f) {
        return digest;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string content = ss.str();
    const std::string rt_sha = extract_json_string(content, "runtime_sha256");
    const std::string src_sha = extract_json_string(content, "source_sha256");
    if (!has_format_version_1(content) || rt_sha != digest || src_sha.size() != 64) {
        throw std::runtime_error("invalid quantized source identity");
    }
    return src_sha;
}

std::string new_runtime_identity() {
    static const std::string process = [] {
        std::random_device rd;
        std::ostringstream out;
        for (int i = 0; i < 4; ++i) {
            out << std::hex << std::setw(8) << std::setfill('0') << rd();
        }
        return out.str();
    }();
    static std::atomic<std::uint64_t> next{0};
    return process + ":" + std::to_string(++next);
}

std::string effective_model_key(
    const std::string& runtime,
    const AdapterHandle* adapter,
    const std::string& initial_state,
    bool fp32
) {
    return runtime + "|" + (adapter ? adapter->identity : std::string{"base"}) + "|" +
           initial_state + "|" + (fp32 ? "fp32" : "fp16");
}

AdapterHandle::AdapterHandle(std::shared_ptr<const Package> pkg, float s)
    : package(std::move(pkg)),
      scale(s),
      identity((package ? package->version : std::string{"empty"}) + "@" + std::to_string(s)) {}

std::shared_ptr<const Package> load_package(const std::string& directory, std::size_t /*max_bytes*/) {
    throw std::runtime_error(
        "MiSS JSON package loading requires system libjsoncpp-dev (directory: " + directory + ")"
    );
}

AdapterCache::AdapterCache(std::size_t ram, std::size_t gpu, std::size_t staging)
    : ram_budget_(ram), gpu_budget_(gpu), staging_budget_(staging) {}

std::shared_ptr<const GpuLease> AdapterCache::acquire(const AdapterHandle& handle, bool* cold) {
    if (!handle.package) {
        throw std::runtime_error("cannot acquire GPU lease for null adapter package");
    }
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = gpu_.find(handle.identity);
    if (it != gpu_.end() && it->second.lease) {
        it->second.used = ++clock_;
        ++stats_.gpu_hits;
        if (cold) *cold = false;
        return it->second.lease;
    }

    ++stats_.gpu_misses;
    const auto t0 = std::chrono::steady_clock::now();
    auto lease = std::make_shared<GpuLease>();
    lease->version = handle.package->version;
    const auto& data = handle.package->data;
    if (!data.empty()) {
        lease->data.resize(data.size(), "alloc adapter lease");
        const cudaError_t err = cudaMemcpy(
            lease->data.p, data.data(), data.size() * sizeof(half), cudaMemcpyHostToDevice
        );
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("adapter H2D failed: ") + cudaGetErrorString(err));
        }
    }
    int max_layer = -1;
    for (const auto& t : handle.package->tensors) {
        max_layer = std::max(max_layer, t.layer);
    }
    if (max_layer >= 0) {
        lease->blocks.resize(static_cast<size_t>(max_layer + 1));
        for (const auto& t : handle.package->tensors) {
            if (t.layer < 0 || t.target < 0 || t.target >= TargetCount) continue;
            Linear lin;
            lin.in = t.in;
            lin.out = t.out;
            lin.rank = t.rank;
            lin.scale = handle.scale;
            lin.d = lease->data.p + t.offset;
            lin.a = nullptr;
            lin.at = (t.a_offset != 0) ? (lease->data.p + t.a_offset) : nullptr;
            lease->blocks[static_cast<size_t>(t.layer)][static_cast<size_t>(t.target)] = lin;
        }
    }
    lease->h2d_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0
    ).count();
    gpu_[handle.identity] = Resident{lease, ++clock_};
    if (cold) *cold = true;
    return lease;
}

AdapterCache& adapter_cache() {
    static AdapterCache instance;
    return instance;
}

} // namespace rwkv7_miss
