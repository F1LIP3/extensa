#pragma once

#include "extensa/core/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace extensa::kit {

inline void cpu_spin_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ __volatile__("yield");
#else
    std::this_thread::yield();
#endif
}

// RAII abort guard for GPU-mailbox routed decode/verify scopes:
// runs `action()` on every early return unless disarmed by `finish(true)`.
template <typename AbortFn>
struct RouteGuard {
    AbortFn action;
    bool armed{true};

    bool finish(bool ok) {
        armed = !ok;
        return ok;
    }

    ~RouteGuard() {
        if (armed) action();
    }
};
template <typename AbortFn>
RouteGuard(AbortFn) -> RouteGuard<AbortFn>;

// Zero-copy pinned-mapped GPU->Host route mailbox + FIFO launch queue.
// Block 0 holds `[0]=host_abort_flag, [1]=gpu_timeout_flag`; block `1 + layer` holds
// `[0]=posted_flag, [1..k]=routed_expert_ids`.
// Default-constructed state is 100% CUDA-free (safe under headless/no-GPU CPU tests).
class GpuRouteMailbox {
public:
    struct QueuedRoute {
        uint32_t layer{0u};
        uint32_t rows{0u};
    };

    GpuRouteMailbox() = default;
    ~GpuRouteMailbox() { release(); }

    GpuRouteMailbox(const GpuRouteMailbox&) = delete;
    GpuRouteMailbox& operator=(const GpuRouteMailbox&) = delete;

    bool init(uint32_t num_layers, uint32_t words_per_slot, size_t queue_reserve, std::string& err) {
        release();
        const uint64_t total_words =
            static_cast<uint64_t>(words_per_slot) * (static_cast<uint64_t>(num_layers) + 1ull);
        const uint64_t bytes = total_words * sizeof(uint32_t);
        void* host = nullptr;
        void* mapped = nullptr;
        if (!cuda_alloc_pinned_mapped(host, mapped, bytes, err)) return false;
        host_ = static_cast<uint32_t*>(host);
        dev_ = static_cast<uint32_t*>(mapped);
        num_layers_ = num_layers;
        words_per_slot_ = words_per_slot;
        std::fill_n(host_, static_cast<size_t>(total_words), 0u);
        queued_.reserve(queue_reserve);
        served_ = 0u;
        return true;
    }

    void release() {
        if (host_ != nullptr) {
            cuda_free_pinned_small(host_);
            host_ = nullptr;
        }
        dev_ = nullptr;
        num_layers_ = 0u;
        words_per_slot_ = 0u;
        queued_.clear();
        served_ = 0u;
    }

    bool is_initialized() const noexcept { return host_ != nullptr && dev_ != nullptr; }
    uint32_t words_per_slot() const noexcept { return words_per_slot_; }
    uint32_t num_layers() const noexcept { return num_layers_; }

    uint32_t* host_control() const noexcept { return host_; }
    uint32_t* dev_control() const noexcept { return dev_; }
    uint32_t* host_slot(uint32_t layer) const noexcept {
        return host_ + static_cast<size_t>(words_per_slot_) * (1u + layer);
    }
    uint32_t* dev_slot(uint32_t layer) const noexcept {
        return dev_ + static_cast<size_t>(words_per_slot_) * (1u + layer);
    }

    void push_route(uint32_t layer, uint32_t rows) { queued_.push_back({layer, rows}); }
    size_t pending_count() const noexcept { return queued_.size() - served_; }
    bool has_pending() const noexcept { return served_ < queued_.size(); }

    // Return how many routes may stay queued before `layer` is overwritten (or `limit` if `layer` is not queued).
    size_t keep_budget_for_layer(uint32_t layer, size_t limit) const noexcept {
        const auto open = std::find_if(queued_.begin() + static_cast<ptrdiff_t>(served_), queued_.end(),
                                       [&](const QueuedRoute& r) { return r.layer == layer; });
        if (open == queued_.end()) return limit;
        const size_t dist = static_cast<size_t>(queued_.end() - open) - 1u;
        return std::min(dist, limit);
    }

    void maybe_compact_queue() noexcept {
        if (served_ == queued_.size()) {
            queued_.clear();
            served_ = 0u;
        }
    }

    // Poll or spin-wait on the oldest queued route.
    // Returns: 1 = consumed (`out_route` & `out_payload` populated, posted flag cleared),
    //          0 = not ready yet (only when `block == false`),
    //         -1 = timed out (`err` set).
    int poll_next(bool block,
                  QueuedRoute& out_route,
                  const uint32_t*& out_payload,
                  std::string& err,
                  std::chrono::seconds timeout = std::chrono::seconds(10)) {
        out_payload = nullptr;
        if (!has_pending()) return 0;
        const QueuedRoute r = queued_[served_];
        uint32_t* mail = host_slot(r.layer);
        std::atomic_ref<uint32_t> posted(*mail);
        if (!posted.load(std::memory_order_acquire)) {
            if (!block) return 0;
            const auto start = std::chrono::steady_clock::now();
            for (uint32_t spins = 1u; !posted.load(std::memory_order_acquire); ++spins) {
                cpu_spin_pause();
                if ((spins & 0xfffffu) == 0u && (std::chrono::steady_clock::now() - start) > timeout) {
                    err = "timed out waiting for a routed expert layer";
                    return -1;
                }
            }
        }
        posted.store(0u, std::memory_order_relaxed);
        ++served_;
        out_route = r;
        out_payload = mail + 1u;
        return 1;
    }

    bool gpu_timed_out() const noexcept {
        if (host_ == nullptr) return false;
        return std::atomic_ref<uint32_t>(host_[1]).load(std::memory_order_acquire) != 0u;
    }

    // Signal GPU abort flag, synchronize all streams that may touch the mailbox, and zero-reset state.
    void abort_and_sync(std::initializer_list<void*> streams) {
        if (host_ == nullptr) return;
        std::atomic_ref<uint32_t>(*host_).store(1u, std::memory_order_release);
        std::string ignored;
        for (void* s : streams) {
            if (s != nullptr) (void) cuda_stream_sync(s, ignored);
        }
        const size_t total_words =
            static_cast<size_t>(words_per_slot_) * (static_cast<size_t>(num_layers_) + 1u);
        std::fill_n(host_, total_words, 0u);
        queued_.clear();
        served_ = 0u;
    }

private:
    uint32_t* host_{nullptr};
    uint32_t* dev_{nullptr};
    uint32_t num_layers_{0u};
    uint32_t words_per_slot_{0u};
    std::vector<QueuedRoute> queued_;
    size_t served_{0u};
};

}  // namespace extensa::kit
