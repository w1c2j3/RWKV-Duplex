#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <vector>

namespace duplex {

/**
 * Lock-free Single-Producer Single-Consumer (SPSC) ring buffer.
 * Capacity is rounded up or required to be a power of two for bitmask indexing.
 */
template <typename T>
class SpscRingBuffer {
public:
    explicit SpscRingBuffer(size_t capacity_pow2)
        : capacity_(next_pow2(capacity_pow2)),
          mask_(capacity_ - 1),
          buffer_(capacity_) {
        assert((capacity_ & mask_) == 0 && capacity_ >= 2);
    }

    size_t capacity() const noexcept { return capacity_; }

    size_t available_read() const noexcept {
        const size_t head = head_.load(std::memory_order_acquire);
        const size_t tail = tail_.load(std::memory_order_relaxed);
        return head - tail;
    }

    size_t available_write() const noexcept {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t tail = tail_.load(std::memory_order_acquire);
        return capacity_ - (head - tail);
    }

    size_t push(const T* data, size_t count) noexcept {
        if (count == 0 || data == nullptr) return 0;

        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t tail = tail_.load(std::memory_order_acquire);
        const size_t free_space = capacity_ - (head - tail);
        const size_t to_write = std::min(count, free_space);
        if (to_write == 0) return 0;

        const size_t first_idx = head & mask_;
        const size_t first_chunk = std::min(to_write, capacity_ - first_idx);
        std::copy_n(data, first_chunk, buffer_.data() + first_idx);

        const size_t second_chunk = to_write - first_chunk;
        if (second_chunk > 0) {
            std::copy_n(data + first_chunk, second_chunk, buffer_.data());
        }

        head_.store(head + to_write, std::memory_order_release);
        return to_write;
    }

    size_t pop(T* out, size_t count) noexcept {
        if (count == 0 || out == nullptr) return 0;

        const size_t head = head_.load(std::memory_order_acquire);
        const size_t tail = tail_.load(std::memory_order_relaxed);
        const size_t avail = head - tail;
        const size_t to_read = std::min(count, avail);
        if (to_read == 0) return 0;

        const size_t first_idx = tail & mask_;
        const size_t first_chunk = std::min(to_read, capacity_ - first_idx);
        std::copy_n(buffer_.data() + first_idx, first_chunk, out);

        const size_t second_chunk = to_read - first_chunk;
        if (second_chunk > 0) {
            std::copy_n(buffer_.data(), second_chunk, out + first_chunk);
        }

        tail_.store(tail + to_read, std::memory_order_release);
        return to_read;
    }

    void clear() noexcept {
        const size_t head = head_.load(std::memory_order_acquire);
        tail_.store(head, std::memory_order_release);
    }

private:
    static size_t next_pow2(size_t n) noexcept {
        size_t p = 2;
        while (p < n) p <<= 1;
        return p;
    }

    const size_t capacity_;
    const size_t mask_;
    std::vector<T> buffer_;

    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
};

} // namespace duplex
