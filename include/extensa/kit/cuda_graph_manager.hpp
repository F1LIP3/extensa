#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/dispatch_counters.hpp"
#include "extensa/core/memory.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace extensa::kit {

// Standard 64-byte per-round dynamic GPU parameter block (updated once/round via a 4-slot fenced
// pinned ring so captured graphs NEVER need recapture as `base_pos` increments or dense->sparse flips).
struct alignas(64) StandardGraphParams {
    int32_t base_pos{0};         // Dynamic token position (read by kernels via *d_base_pos)
    uint32_t n_tok{0};           // Active batch / verify window size V
    uint32_t is_sparse{0};       // 0 = dense (base_pos + n_tok <= budget), 1 = sparse (> budget)
    uint32_t has_hits{1};        // 1 = GPU MoE hits active, 0 = skip
    int32_t rope_delta{0};       // Dynamic RoPE delta (0 for text-only)
    uint32_t pad[11]{};          // Pad to 64 B
};
static_assert(sizeof(StandardGraphParams) == 64u, "StandardGraphParams must be 64 bytes");

namespace detail {

// Plain function-pointer trampoline (zero std::function overhead or heap allocation on hot paths).
using CaptureStepFn = bool (*)(void* ctx, std::string& err);

template <typename Fn>
bool invoke_capture_fn(void* ctx, std::string& err) {
    return (*static_cast<Fn*>(ctx))(err);
}

// Capture a flat stream region into a single executable CUDA graph.
bool capture_linear_graph(void* stream, CaptureStepFn fn, void* ctx, void*& out_exec, std::string& err);

// Capture a CUDA 12.8+ structured graph with up to two IF/ELSE conditional subgraphs.
bool capture_conditional_graph(void* stream,
                               CaptureStepFn pre_fn,
                               void* pre_ctx,
                               const uint32_t* branch1_cond_dev,
                               CaptureStepFn b1_true_fn,
                               void* b1_true_ctx,
                               CaptureStepFn b1_false_fn,
                               void* b1_false_ctx,
                               CaptureStepFn mid_fn,
                               void* mid_ctx,
                               const uint32_t* branch2_cond_dev,
                               CaptureStepFn b2_true_fn,
                               void* b2_true_ctx,
                               CaptureStepFn b2_false_fn,
                               void* b2_false_ctx,
                               void*& out_exec,
                               std::string& err);

// Non-templated 4-slot fenced pinned parameter ring (shared across all CudaGraphManager<KeyT, ParamsT>).
class ParamRingBuffer {
public:
    static constexpr size_t kSlots = 4u;

    ParamRingBuffer() = default;
    ~ParamRingBuffer() { release(); }

    ParamRingBuffer(const ParamRingBuffer&) = delete;
    ParamRingBuffer& operator=(const ParamRingBuffer&) = delete;

    bool init(size_t param_bytes, size_t param_align, std::string& err);
    void release();
    bool update_async(const void* src, size_t param_bytes, void* stream, std::string& err);

    bool is_initialized() const noexcept { return d_params_ != nullptr && h_params_ != nullptr; }
    bool uses_conditional_nodes() const noexcept { return use_conditionals_; }
    void* device_ptr() const noexcept { return d_params_; }

private:
    VramArena vram_;
    void* d_params_{nullptr};
    uint8_t* h_params_{nullptr};
    size_t slot_stride_{0u};
    std::array<void*, kSlots> events_{};
    std::array<bool, kSlots> recorded_{};
    uint32_t ring_idx_{0u};
    bool use_conditionals_{false};
};

}  // namespace detail

// Default no-op callback when graph capture fails and falls back to eager replay.
struct NoopCaptureFail {
    template <typename KeyT>
    void operator()(const KeyT&, const std::string&) const noexcept {}
};

// Zero-virtual, policy-keyed CUDA Graph Manager supporting:
// - Arbitrary POD KeyT (operator==) & ParamsT (e.g. StandardGraphParams)
// - Separate LRU bucket classes (e.g., hybrid per-layer vs all_vram whole-step)
// - 4-slot fenced pinned param ring (zero overwrite races on async H2D)
// - Templated RecordFn&& callables (ZERO std::function overhead in hot capture/replay)
// - Sticky failed_keys_ eager fallback + clean release() for --idle-sleep
template <typename KeyT,
          typename ParamsT = StandardGraphParams,
          uint32_t MaxSegments = 40u,
          uint32_t MaxVariants = 2u>
class CudaGraphManager {
public:
    static constexpr uint32_t kMaxSegments = MaxSegments;
    static constexpr uint32_t kMaxVariants = MaxVariants;
    static constexpr size_t kParamRingSlots = detail::ParamRingBuffer::kSlots;

    CudaGraphManager() = default;
    ~CudaGraphManager() { release(); }

    CudaGraphManager(const CudaGraphManager&) = delete;
    CudaGraphManager& operator=(const CudaGraphManager&) = delete;

    bool init(size_t max_buckets_class0, std::string& err, size_t max_buckets_class1 = 0u) {
        release();
        if (!ring_.init(sizeof(ParamsT), alignof(ParamsT), err)) return false;
        class_caps_[0] = max_buckets_class0;
        class_caps_[1] = max_buckets_class1;
        buckets_.reserve(max_buckets_class0 + max_buckets_class1);
        return true;
    }

    void invalidate_graphs() {
        for (auto& b : buckets_) destroy_bucket(b);
        buckets_.clear();
        lru_tick_ = 0u;
    }

    void release() {
        invalidate_graphs();
        failed_keys_.clear();
        ring_.release();
    }

    bool is_initialized() const noexcept { return ring_.is_initialized(); }
    bool uses_conditional_nodes() const noexcept { return ring_.uses_conditional_nodes(); }
    ParamsT* device_params() const noexcept { return static_cast<ParamsT*>(ring_.device_ptr()); }

    bool update_params(const ParamsT& params, void* stream, std::string& err) {
        return ring_.update_async(&params, sizeof(ParamsT), stream, err);
    }

    bool is_failed(const KeyT& key) const {
        return std::find(failed_keys_.begin(), failed_keys_.end(), key) != failed_keys_.end();
    }

    void mark_failed(const KeyT& key) {
        if (!is_failed(key)) failed_keys_.push_back(key);
    }

    // Lookup/capture/launch a flat graph segment [segment_idx][variant_idx] using a zero-overhead
    // templated callable `record_fn(std::string& err) -> bool`.
    // Optional `on_capture_fail(const KeyT&, const std::string&)` is invoked before eager fallback.
    template <typename RecordFn, typename OnFailFn = NoopCaptureFail>
    bool run_or_capture(const KeyT& key,
                        uint32_t segment_idx,
                        uint32_t variant_idx,
                        void* stream,
                        RecordFn&& record_fn,
                        std::string& err,
                        uint8_t lru_class = 0u,
                        void* aux_recover_stream = nullptr,
                        OnFailFn&& on_fail = OnFailFn{}) {
        if (!is_initialized() || segment_idx >= kMaxSegments || variant_idx >= kMaxVariants || lru_class > 1u) {
            err = "CudaGraphManager::run_or_capture invalid state or slot index";
            return false;
        }
        if (is_failed(key)) {
            return record_fn(err);
        }
        Bucket* bucket = find_or_create_bucket(key, lru_class, stream, err);
        if (bucket == nullptr) return false;
        void*& target_exec = bucket->execs[segment_idx][variant_idx];

        if (target_exec == nullptr) {
            if (!cuda_stream_sync(stream, err)) return false;
            auto fn_ref = [&](std::string& e) -> bool { return record_fn(e); };
            using FnT = decltype(fn_ref);
            const bool cap_ok = detail::capture_linear_graph(
                stream, &detail::invoke_capture_fn<FnT>, &fn_ref, target_exec, err);
            if (!cap_ok) {
                target_exec = nullptr;
                if (!recover_failed_bucket(bucket, stream, aux_recover_stream, err, on_fail)) {
                    return false;
                }
                return record_fn(err);
            }
            ++total_captures_;
        }

        if (!cuda_graph_launch(target_exec, stream, err)) return false;
        ++total_replays_;
        extensa::dispatch::record_dispatch(extensa::dispatch::KernelId::cuda_graph_replay);
        return true;
    }

    // Lookup/capture/launch a CUDA 12.8+ conditional graph segment with up to 2 IF/ELSE branches.
    template <typename PreFn,
              typename B1TrueFn,
              typename B1FalseFn,
              typename MidFn,
              typename B2TrueFn,
              typename B2FalseFn,
              typename EagerFn,
              typename OnFailFn = NoopCaptureFail>
    bool run_or_capture_conditional(const KeyT& key,
                                    uint32_t segment_idx,
                                    uint32_t variant_idx,
                                    void* stream,
                                    PreFn&& pre_fn,
                                    const uint32_t* branch1_cond_dev,
                                    B1TrueFn&& b1_true_fn,
                                    B1FalseFn&& b1_false_fn,
                                    MidFn&& mid_fn,
                                    const uint32_t* branch2_cond_dev,
                                    B2TrueFn&& b2_true_fn,
                                    B2FalseFn&& b2_false_fn,
                                    EagerFn&& eager_fn,
                                    std::string& err,
                                    uint8_t lru_class = 0u,
                                    void* aux_recover_stream = nullptr,
                                    OnFailFn&& on_fail = OnFailFn{}) {
        if (!is_initialized() || segment_idx >= kMaxSegments || variant_idx >= kMaxVariants || lru_class > 1u) {
            err = "CudaGraphManager::run_or_capture_conditional invalid state or slot index";
            return false;
        }
        if (is_failed(key)) {
            return eager_fn(err);
        }
        Bucket* bucket = find_or_create_bucket(key, lru_class, stream, err);
        if (bucket == nullptr) return false;
        void*& target_exec = bucket->execs[segment_idx][variant_idx];

        if (target_exec == nullptr) {
            if (!cuda_stream_sync(stream, err)) return false;
            auto pre_w = [&](std::string& e) -> bool { return pre_fn(e); };
            auto b1t_w = [&](std::string& e) -> bool { return b1_true_fn(e); };
            auto b1f_w = [&](std::string& e) -> bool { return b1_false_fn(e); };
            auto mid_w = [&](std::string& e) -> bool { return mid_fn(e); };
            auto b2t_w = [&](std::string& e) -> bool { return b2_true_fn(e); };
            auto b2f_w = [&](std::string& e) -> bool { return b2_false_fn(e); };
            const bool cap_ok = detail::capture_conditional_graph(
                stream,
                &detail::invoke_capture_fn<decltype(pre_w)>, &pre_w,
                branch1_cond_dev,
                &detail::invoke_capture_fn<decltype(b1t_w)>, &b1t_w,
                &detail::invoke_capture_fn<decltype(b1f_w)>, &b1f_w,
                &detail::invoke_capture_fn<decltype(mid_w)>, &mid_w,
                branch2_cond_dev,
                &detail::invoke_capture_fn<decltype(b2t_w)>, &b2t_w,
                &detail::invoke_capture_fn<decltype(b2f_w)>, &b2f_w,
                target_exec, err);
            if (!cap_ok) {
                target_exec = nullptr;
                if (!recover_failed_bucket(bucket, stream, aux_recover_stream, err, on_fail)) {
                    return false;
                }
                return eager_fn(err);
            }
            ++total_captures_;
        }

        if (!cuda_graph_launch(target_exec, stream, err)) return false;
        ++total_replays_;
        extensa::dispatch::record_dispatch(extensa::dispatch::KernelId::cuda_graph_replay);
        return true;
    }

    // Optional segment metadata check/record (e.g., assert cached segment keeps identical [begin, end) range).
    bool has_cached_segment(const KeyT& key, uint32_t segment_idx, uint32_t& out_meta0, uint32_t& out_meta1) const {
        if (segment_idx >= kMaxSegments) return false;
        for (const auto& b : buckets_) {
            if (b.key == key) {
                for (uint32_t v = 0u; v < kMaxVariants; ++v) {
                    if (b.execs[segment_idx][v] != nullptr) {
                        out_meta0 = b.meta0[segment_idx];
                        out_meta1 = b.meta1[segment_idx];
                        return true;
                    }
                }
                return false;
            }
        }
        return false;
    }

    void set_segment_meta(const KeyT& key, uint32_t segment_idx, uint32_t m0, uint32_t m1) {
        if (segment_idx >= kMaxSegments) return;
        for (auto& b : buckets_) {
            if (b.key == key) {
                b.meta0[segment_idx] = m0;
                b.meta1[segment_idx] = m1;
                return;
            }
        }
    }

    size_t cached_bucket_count() const noexcept { return buckets_.size(); }
    uint64_t total_captures() const noexcept { return total_captures_; }
    uint64_t total_replays() const noexcept { return total_replays_; }
    uint64_t total_evictions() const noexcept { return total_evictions_; }

private:
    struct Bucket {
        KeyT key{};
        uint8_t lru_class{0u};
        uint64_t last_use{0u};
        std::array<std::array<void*, kMaxVariants>, kMaxSegments> execs{};
        std::array<uint32_t, kMaxSegments> meta0{};
        std::array<uint32_t, kMaxSegments> meta1{};
    };

    static void destroy_bucket(Bucket& b) {
        for (auto& seg : b.execs) {
            for (void*& exec : seg) {
                cuda_graph_exec_destroy(exec);
                exec = nullptr;
            }
        }
        b.meta0.fill(0u);
        b.meta1.fill(0u);
    }

    template <typename OnFailFn>
    bool recover_failed_bucket(Bucket* bucket,
                               void* stream,
                               void* aux_recover_stream,
                               std::string& err,
                               OnFailFn&& on_fail) {
        const std::string cap_err = err;
        if (!cuda_stream_recover_capture(stream, err)) return false;
        if (aux_recover_stream != nullptr && !cuda_stream_recover_capture(aux_recover_stream, err)) {
            return false;
        }
        const KeyT failed_key = bucket->key;
        on_fail(failed_key, cap_err);
        mark_failed(failed_key);
        destroy_bucket(*bucket);
        buckets_.erase(buckets_.begin() + (bucket - buckets_.data()));
        err.clear();
        return true;
    }

    Bucket* find_or_create_bucket(const KeyT& key, uint8_t lru_class, void* stream, std::string& err) {
        ++lru_tick_;
        for (auto& b : buckets_) {
            if (b.key == key) {
                b.last_use = lru_tick_;
                return &b;
            }
        }
        const size_t cap = class_caps_[lru_class];
        EXTENSA_ASSERT(cap > 0u);
        const size_t class_count = static_cast<size_t>(
            std::count_if(buckets_.begin(), buckets_.end(),
                          [&](const Bucket& b) { return b.lru_class == lru_class; }));
        EXTENSA_ASSERT(class_count <= cap);
        if (class_count >= cap) {
            if (stream != nullptr && !cuda_stream_sync(stream, err)) return nullptr;
            Bucket* victim = nullptr;
            for (auto& b : buckets_) {
                if (b.lru_class != lru_class) continue;
                if (victim == nullptr || b.last_use < victim->last_use) victim = &b;
            }
            EXTENSA_ASSERT(victim != nullptr);
            destroy_bucket(*victim);
            *victim = Bucket{};
            victim->key = key;
            victim->lru_class = lru_class;
            victim->last_use = lru_tick_;
            ++total_evictions_;
            return victim;
        }
        buckets_.push_back(Bucket{});
        buckets_.back().key = key;
        buckets_.back().lru_class = lru_class;
        buckets_.back().last_use = lru_tick_;
        return &buckets_.back();
    }

    detail::ParamRingBuffer ring_;
    std::array<size_t, 2> class_caps_{16u, 0u};
    uint64_t lru_tick_{0u};
    uint64_t total_captures_{0u};
    uint64_t total_replays_{0u};
    uint64_t total_evictions_{0u};
    std::vector<Bucket> buckets_;
    std::vector<KeyT> failed_keys_;
};

}  // namespace extensa::kit
