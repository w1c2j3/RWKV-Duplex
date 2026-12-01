#pragma once

#include "duplex/types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace duplex {

/**
 * Thread-3 Asynchronous Tool Runtime.
 * Receives parallel tool-channel tokens from Thread 2 without blocking the 80ms clock,
 * executes registered tool callbacks out-of-band, and pushes encoded tool-result tokens
 * into an injection queue consumed by Thread 2 via `prev_tool_token`.
 */
class ToolRuntime {
public:
    using ToolCallback = std::function<std::string(const std::string& json_payload)>;
    using TokenizeFn = std::function<std::vector<int32_t>(const std::string& text)>;
    using DetokenizeFn = std::function<std::string(const std::vector<int32_t>& tokens)>;

    ToolRuntime();
    ~ToolRuntime();

    ToolRuntime(const ToolRuntime&) = delete;
    ToolRuntime& operator=(const ToolRuntime&) = delete;

    void set_tokenizer(TokenizeFn encode_fn, DetokenizeFn decode_fn);
    void register_tool(const std::string& name, ToolCallback cb);

    void start();
    void stop();

    /** Called by Thread 2 (GPU engine) on every 80ms frame. Never blocks on tool execution. */
    void on_tool_token(int32_t token);

    /** Non-blocking pop called by Thread 2 to fetch the next result token for prev_tool_token. */
    bool try_pop_injected_token(int32_t& out_token);

    uint64_t completed_calls() const noexcept {
        return completed_calls_.load(std::memory_order_acquire);
    }

private:
    void worker_loop();
    std::string dispatch_payload(const std::string& payload);

    std::unordered_map<std::string, ToolCallback> registry_;
    TokenizeFn encode_fn_;
    DetokenizeFn decode_fn_;

    bool collecting_ = false;
    std::vector<int32_t> active_tokens_;

    std::mutex job_mu_;
    std::condition_variable job_cv_;
    std::deque<std::string> pending_payloads_;
    bool running_ = false;
    std::thread worker_;

    std::mutex inject_mu_;
    std::deque<int32_t> injected_tokens_;

    std::atomic<uint64_t> completed_calls_{0};
};

} // namespace duplex
