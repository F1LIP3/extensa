#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"

#include <cstdint>
#include <limits>
#include <string>

namespace extensa::kit {

// Two-pass deterministic TigerStyle VRAM/Host arena binder.
// Pass 1: WorkspaceBinder b(nullptr); layout(b); uint64_t need = b.bytes();
// Pass 2: WorkspaceBinder b(arena.alloc(need)); layout(b);  // every T*& bound with identical alignment!
// Eliminates manual byte-sum vs pointer-slice drift across engines with zero runtime allocations.
class WorkspaceBinder {
public:
    explicit WorkspaceBinder(uint8_t* base = nullptr) noexcept : base_(base) {}

    template <typename T>
    void bind(T*& ptr, uint64_t count, uint64_t align = 256ull) noexcept {
        EXTENSA_ASSERT(align > 0ull && (align & (align - 1ull)) == 0ull);
        EXTENSA_ASSERT(count <= std::numeric_limits<uint64_t>::max() / sizeof(T));
        const uint64_t nbytes = sizeof(T) * count;
        const uint64_t aligned = align_up(offset_, align);
        EXTENSA_ASSERT(aligned >= offset_);
        EXTENSA_ASSERT(aligned <= std::numeric_limits<uint64_t>::max() - nbytes);
        offset_ = aligned;
        ptr = (base_ != nullptr && count > 0ull) ? reinterpret_cast<T*>(base_ + offset_) : nullptr;
        offset_ += nbytes;
    }

    void bind_raw(void*& ptr, uint64_t nbytes, uint64_t align = 256ull) noexcept {
        uint8_t* p = nullptr;
        bind(p, nbytes, align);
        ptr = p;
    }

    template <typename T>
    void bind_if(bool cond, T*& ptr, uint64_t count, uint64_t align = 256ull) noexcept {
        if (cond) {
            bind(ptr, count, align);
        }
    }

    void bind_raw_if(bool cond, void*& ptr, uint64_t nbytes, uint64_t align = 256ull) noexcept {
        if (cond) {
            bind_raw(ptr, nbytes, align);
        }
    }

    uint64_t offset() const noexcept { return offset_; }

    uint64_t bytes(uint64_t final_align = 256ull) const noexcept {
        EXTENSA_ASSERT(final_align > 0ull && (final_align & (final_align - 1ull)) == 0ull);
        const uint64_t aligned = align_up(offset_, final_align);
        EXTENSA_ASSERT(aligned >= offset_);
        return aligned;
    }

    bool is_binding() const noexcept { return base_ != nullptr; }

private:
    uint8_t* base_{nullptr};
    uint64_t offset_{0ull};
};

// Unified VRAM headroom + step-down expert cache allocator (avoids fragmentation OOMs across models).
struct VramBudgetResult {
    uint32_t expert_cache_slots{0u};
    uint64_t expert_cache_bytes{0ull};
    uint64_t vram_free_before{0ull};
    uint64_t vram_total{0ull};
};

inline bool allocate_expert_cache_stepdown(VramArena& cache_arena,
                                           uint64_t slot_bytes,
                                           uint32_t max_slots,
                                           uint64_t headroom_bytes,
                                           VramBudgetResult& out,
                                           std::string& err,
                                           uint32_t step_down = 4u) {
    out = VramBudgetResult{};
    if (slot_bytes == 0ull || max_slots == 0u) return true;
    uint64_t free_b = 0ull;
    uint64_t total_b = 0ull;
    if (!query_vram_usage(free_b, total_b, err)) return false;
    out.vram_free_before = free_b;
    out.vram_total = total_b;
    if (free_b <= headroom_bytes) return true;

    const uint64_t usable = free_b - headroom_bytes;
    uint32_t target = static_cast<uint32_t>(
        std::min<uint64_t>(max_slots, usable / slot_bytes));
    const uint32_t step = (step_down > 0u) ? step_down : 1u;
    std::string last_err;
    while (target > 0u) {
        const uint64_t need = static_cast<uint64_t>(target) * slot_bytes;
        if (cache_arena.init(need, last_err)) {
            out.expert_cache_slots = target;
            out.expert_cache_bytes = need;
            return true;
        }
        target = (target > step) ? (target - step) : 0u;
    }
    err = last_err.empty() ? "insufficient VRAM for expert cache arena" : last_err;
    return false;
}

}  // namespace extensa::kit
