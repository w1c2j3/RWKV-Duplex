#include "duplex/tool_runtime.hpp"

#include <cctype>
#include <utility>

namespace duplex {

namespace {

std::vector<int32_t> default_encode(const std::string& text) {
    std::vector<int32_t> ids;
    ids.reserve(text.size());
    for (unsigned char c : text) {
        ids.push_back(static_cast<int32_t>(c) + 1);
    }
    return ids;
}

std::string default_decode(const std::vector<int32_t>& tokens) {
    std::string out;
    out.reserve(tokens.size());
    for (int32_t t : tokens) {
        if (t >= 1 && t <= 256) {
            out.push_back(static_cast<char>(t - 1));
        }
    }
    return out;
}

std::string extract_tool_name(const std::string& payload) {
    // Support simple JSON {"name":"weather",...} or "weather:..."
    const auto key_pos = payload.find("\"name\"");
    if (key_pos != std::string::npos) {
        const auto colon = payload.find(':', key_pos);
        if (colon != std::string::npos) {
            const auto q1 = payload.find('"', colon + 1);
            if (q1 != std::string::npos) {
                const auto q2 = payload.find('"', q1 + 1);
                if (q2 != std::string::npos && q2 > q1 + 1) {
                    return payload.substr(q1 + 1, q2 - q1 - 1);
                }
            }
        }
    }
    const auto colon = payload.find(':');
    if (colon != std::string::npos) {
        return payload.substr(0, colon);
    }
    return payload;
}

} // namespace

ToolRuntime::ToolRuntime()
    : encode_fn_(default_encode),
      decode_fn_(default_decode) {}

ToolRuntime::~ToolRuntime() {
    stop();
}

void ToolRuntime::set_tokenizer(TokenizeFn encode_fn, DetokenizeFn decode_fn) {
    if (encode_fn) encode_fn_ = std::move(encode_fn);
    if (decode_fn) decode_fn_ = std::move(decode_fn);
}

void ToolRuntime::register_tool(const std::string& name, ToolCallback cb) {
    registry_[name] = std::move(cb);
}

void ToolRuntime::start() {
    std::lock_guard<std::mutex> lk(job_mu_);
    if (running_) return;
    running_ = true;
    worker_ = std::thread(&ToolRuntime::worker_loop, this);
}

void ToolRuntime::stop() {
    {
        std::lock_guard<std::mutex> lk(job_mu_);
        if (!running_) return;
        running_ = false;
    }
    job_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void ToolRuntime::on_tool_token(int32_t token) {
    if (token == to_id(ControlToken::kToolBos)) {
        collecting_ = true;
        active_tokens_.clear();
        return;
    }

    if (token == to_id(ControlToken::kToolEos)) {
        if (collecting_) {
            const std::string payload = decode_fn_(active_tokens_);
            collecting_ = false;
            active_tokens_.clear();
            {
                std::lock_guard<std::mutex> lk(job_mu_);
                pending_payloads_.push_back(payload);
            }
            job_cv_.notify_one();
        }
        return;
    }

    if (collecting_ && is_speech_text_token(token)) {
        active_tokens_.push_back(token);
    }
}

bool ToolRuntime::try_pop_injected_token(int32_t& out_token) {
    std::lock_guard<std::mutex> lk(inject_mu_);
    if (injected_tokens_.empty()) {
        return false;
    }
    out_token = injected_tokens_.front();
    injected_tokens_.pop_front();
    return true;
}

std::string ToolRuntime::dispatch_payload(const std::string& payload) {
    const std::string name = extract_tool_name(payload);
    auto it = registry_.find(name);
    if (it == registry_.end() || !it->second) {
        return R"({"error":"unknown_tool"})";
    }
    return it->second(payload);
}

void ToolRuntime::worker_loop() {
    while (true) {
        std::string payload;
        {
            std::unique_lock<std::mutex> lk(job_mu_);
            job_cv_.wait(lk, [this] {
                return !running_ || !pending_payloads_.empty();
            });
            if (!running_ && pending_payloads_.empty()) {
                return;
            }
            payload = std::move(pending_payloads_.front());
            pending_payloads_.pop_front();
        }

        const std::string result = dispatch_payload(payload);
        std::vector<int32_t> tokens = encode_fn_(result);
        {
            std::lock_guard<std::mutex> lk(inject_mu_);
            for (int32_t t : tokens) {
                injected_tokens_.push_back(t);
            }
            injected_tokens_.push_back(to_id(ControlToken::kToolEos));
        }
        completed_calls_.fetch_add(1, std::memory_order_release);
    }
}

} // namespace duplex
