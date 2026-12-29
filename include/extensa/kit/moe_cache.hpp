#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace extensa::kit {

// Geometry of an MoE expert cache (total experts = num_layers * experts_per_layer).
struct MoeCacheGeometry {
    uint32_t num_layers{0u};          // MoE layers (including optional MTP MoE layer)
    uint32_t experts_per_layer{0u};   // E (256 for Qwen4, 512 for Mistral 5)
    uint32_t top_k{0u};               // K (8 for Qwen4, 10 for Mistral 5)
    uint64_t slot_bytes{0ull};        // Kernel payload bytes per expert
    uint64_t file_stride_bytes{0ull}; // 4096-aligned stride for direct I/O / mmap

    uint32_t total_experts() const noexcept { return num_layers * experts_per_layer; }
    uint32_t gid(uint32_t layer, uint32_t expert) const noexcept {
        return layer * experts_per_layer + expert;
    }
    uint64_t effective_stride() const noexcept {
        return file_stride_bytes ? file_stride_bytes : ((slot_bytes + 4095ull) & ~4095ull);
    }
};

// Compile-time eviction policy concept (ZERO virtual dispatch; inlined directly into hot route loops).
template <typename P>
concept EvictionPolicy = requires(P& p,
                                  uint32_t total_experts,
                                  uint32_t active_slots,
                                  uint32_t slot,
                                  uint32_t gid,
                                  float score,
                                  uint32_t round,
                                  std::span<const int32_t> slot_to_expert) {
    { p.reset(total_experts, active_slots) } -> std::same_as<void>;
    { p.on_hit(slot, gid, round) } -> std::same_as<void>;
    { p.on_admit(slot, gid, round) } -> std::same_as<void>;
    { p.select_victim(score, round) } -> std::same_as<int32_t>;
    { p.rebuild(slot_to_expert) } -> std::same_as<void>;
};

// O(1) intrusive circular doubly-linked LRU keyed by global expert ID (Mistral 5 DMA/mailbox path).
// Sentinel lives at `total_experts`: `next[sentinel]` = least-recent, `prev[sentinel]` = most-recent.
// Permanently pinned experts are never inserted and ignored by `touch()` / `on_hit()`.
struct LruListPolicy {
    std::vector<uint32_t> next;
    std::vector<uint32_t> prev;
    std::vector<uint8_t> pinned;
    uint32_t sentinel{0u};

    void reset(uint32_t total_experts, uint32_t /*active_slots*/) {
        sentinel = total_experts;
        next.assign(static_cast<size_t>(total_experts) + 1u, sentinel);
        prev.assign(static_cast<size_t>(total_experts) + 1u, sentinel);
        pinned.assign(total_experts, 0u);
    }

    void set_pinned_mask(std::span<const uint8_t> mask) {
        pinned.assign(mask.begin(), mask.end());
        if (pinned.size() < sentinel) pinned.resize(sentinel, 0u);
    }

    void set_pinned(uint32_t gid, bool is_pinned = true) noexcept {
        if (gid < pinned.size()) pinned[gid] = is_pinned ? 1u : 0u;
    }

    bool is_pinned(uint32_t gid) const noexcept {
        return gid < pinned.size() && pinned[gid] != 0u;
    }

    bool empty() const noexcept {
        return next.empty() || next[sentinel] == sentinel;
    }

    // Move a resident (or self-linked) unpinned expert to the MRU end (before sentinel).
    void touch(uint32_t gid) noexcept {
        if (gid >= sentinel || is_pinned(gid)) return;
        next[prev[gid]] = next[gid];
        prev[next[gid]] = prev[gid];
        prev[gid] = prev[sentinel];
        next[gid] = sentinel;
        next[prev[sentinel]] = gid;
        prev[sentinel] = gid;
    }

    // Insert a previously non-resident unpinned expert at the MRU end.
    void insert_mru(uint32_t gid) noexcept {
        if (gid >= sentinel || is_pinned(gid)) return;
        next[gid] = gid;
        prev[gid] = gid;
        touch(gid);
    }

    // Unlink an expert from the list (e.g. when evicted).
    void unlink(uint32_t gid) noexcept {
        if (gid >= sentinel) return;
        next[prev[gid]] = next[gid];
        prev[next[gid]] = prev[gid];
        next[gid] = sentinel;
        prev[gid] = sentinel;
    }

    // Return the least-recently-used expert ID without removing it, or -1 if empty.
    int32_t peek_lru() const noexcept {
        if (empty()) return -1;
        return static_cast<int32_t>(next[sentinel]);
    }

    // Remove and return the least-recently-used expert ID, or -1 if empty.
    int32_t evict_lru() noexcept {
        if (empty()) return -1;
        const uint32_t victim = next[sentinel];
        unlink(victim);
        return static_cast<int32_t>(victim);
    }

    // Dump all resident unpinned expert IDs from least-recent to most-recent.
    void dump_lru_order(std::vector<uint32_t>& out_gids) const {
        out_gids.clear();
        if (next.empty()) return;
        for (uint32_t id = next[sentinel]; id != sentinel; id = next[id]) {
            out_gids.push_back(id);
        }
    }

    // EvictionPolicy concept hooks (zero virtual dispatch).
    void on_hit(uint32_t /*slot*/, uint32_t gid, uint32_t /*round*/) noexcept { touch(gid); }
    void on_admit(uint32_t /*slot*/, uint32_t gid, uint32_t /*round*/) noexcept { insert_mru(gid); }
    int32_t select_victim(float /*min_cand_score*/, uint32_t /*round*/) noexcept { return peek_lru(); }

    void rebuild(std::span<const int32_t> slot_to_expert) {
        next.assign(static_cast<size_t>(sentinel) + 1u, sentinel);
        prev.assign(static_cast<size_t>(sentinel) + 1u, sentinel);
        for (int32_t gid : slot_to_expert) {
            if (gid >= 0 && static_cast<uint32_t>(gid) < sentinel && !is_pinned(static_cast<uint32_t>(gid))) {
                insert_mru(static_cast<uint32_t>(gid));
            }
        }
    }
};
static_assert(EvictionPolicy<LruListPolicy>);

// Anti-thrashing victim lock — never evict a VRAM slot hit within the last `lock_rounds` (default 4) rounds.
inline bool is_slot_victim_locked(uint32_t slot_last_hit_round,
                                  uint32_t current_round,
                                  uint32_t lock_rounds = 4u) noexcept {
    return slot_last_hit_round > 0u && current_round >= slot_last_hit_round &&
           (current_round - slot_last_hit_round) <= lock_rounds;
}

// O(log N) L1-resident indexed binary min-heap LRFU policy + 4-round victim lock (Qwen4 hybrid path).
struct LrfuMinHeapPolicy {
    std::vector<uint32_t> heap_slot;
    std::vector<int32_t> slot_heap_pos;
    std::vector<uint32_t> slot_last_hit_round;
    std::vector<float> expert_lrfu;
    std::vector<int32_t> slot_to_expert_cache;  // Used when invoked via generic EvictionPolicy concept hooks
    double inv_decay{1.0};
    uint32_t lock_rounds{4u};
    float hysteresis{1.15f};

    void reset(uint32_t total_experts, uint32_t active_slots) {
        heap_slot.clear();
        heap_slot.reserve(active_slots);
        slot_heap_pos.assign(active_slots, -1);
        slot_last_hit_round.assign(active_slots, 0u);
        expert_lrfu.assign(total_experts, 0.0f);
        slot_to_expert_cache.assign(active_slots, -1);
        inv_decay = 1.0;
    }

    void clear_heap() noexcept {
        heap_slot.clear();
        std::fill(slot_heap_pos.begin(), slot_heap_pos.end(), -1);
    }

    bool empty() const noexcept { return heap_slot.empty(); }
    size_t size() const noexcept { return heap_slot.size(); }
    uint32_t top_slot() const noexcept { return heap_slot[0]; }

    bool is_slot_locked(uint32_t slot, uint32_t current_round) const noexcept {
        return slot < slot_last_hit_round.size() &&
               is_slot_victim_locked(slot_last_hit_round[slot], current_round, lock_rounds);
    }

    void touch_slot_round(uint32_t slot, uint32_t current_round) noexcept {
        if (slot < slot_last_hit_round.size()) slot_last_hit_round[slot] = current_round;
    }

    void maybe_rescale_decay() noexcept {
        if (inv_decay > 1e12) {
            const float inv = static_cast<float>(1.0 / inv_decay);
            for (float& s : expert_lrfu) s *= inv;
            inv_decay = 1.0;
        }
    }

    void sift_up(size_t pos, std::span<const int32_t> slot_to_expert, std::span<const float> scores) noexcept {
        while (pos > 0u) {
            const size_t parent = (pos - 1u) >> 1;
            const uint32_t s_cur = heap_slot[pos];
            const uint32_t s_par = heap_slot[parent];
            const int32_t g_cur = slot_to_expert[s_cur];
            const int32_t g_par = slot_to_expert[s_par];
            const float k_cur = (g_cur >= 0) ? scores[static_cast<size_t>(g_cur)] : -1.0f;
            const float k_par = (g_par >= 0) ? scores[static_cast<size_t>(g_par)] : -1.0f;
            if (k_cur >= k_par) break;
            heap_slot[pos] = s_par;
            heap_slot[parent] = s_cur;
            slot_heap_pos[s_par] = static_cast<int32_t>(pos);
            slot_heap_pos[s_cur] = static_cast<int32_t>(parent);
            pos = parent;
        }
    }

    void sift_down(size_t pos, std::span<const int32_t> slot_to_expert, std::span<const float> scores) noexcept {
        const size_t n = heap_slot.size();
        while (true) {
            const size_t left = (pos << 1) + 1u;
            if (left >= n) break;
            size_t best = left;
            const size_t right = left + 1u;
            const int32_t gl = slot_to_expert[heap_slot[left]];
            float kl = (gl >= 0) ? scores[static_cast<size_t>(gl)] : -1.0f;
            if (right < n) {
                const int32_t gr = slot_to_expert[heap_slot[right]];
                const float kr = (gr >= 0) ? scores[static_cast<size_t>(gr)] : -1.0f;
                if (kr < kl) {
                    best = right;
                    kl = kr;
                }
            }
            const uint32_t s_cur = heap_slot[pos];
            const int32_t g_cur = slot_to_expert[s_cur];
            const float k_cur = (g_cur >= 0) ? scores[static_cast<size_t>(g_cur)] : -1.0f;
            if (k_cur <= kl) break;
            const uint32_t s_best = heap_slot[best];
            heap_slot[pos] = s_best;
            heap_slot[best] = s_cur;
            slot_heap_pos[s_best] = static_cast<int32_t>(pos);
            slot_heap_pos[s_cur] = static_cast<int32_t>(best);
            pos = best;
        }
    }

    void push(uint32_t slot, std::span<const int32_t> slot_to_expert, std::span<const float> scores) {
        if (slot >= slot_heap_pos.size()) return;
        if (slot_heap_pos[slot] >= 0) {
            update(slot, slot_to_expert, scores);
            return;
        }
        const size_t pos = heap_slot.size();
        heap_slot.push_back(slot);
        slot_heap_pos[slot] = static_cast<int32_t>(pos);
        sift_up(pos, slot_to_expert, scores);
    }

    void remove(uint32_t slot, std::span<const int32_t> slot_to_expert, std::span<const float> scores) noexcept {
        if (slot >= slot_heap_pos.size()) return;
        const int32_t ipos = slot_heap_pos[slot];
        if (ipos < 0) return;
        const size_t pos = static_cast<size_t>(ipos);
        const size_t last = heap_slot.size() - 1u;
        slot_heap_pos[slot] = -1;
        if (pos == last) {
            heap_slot.pop_back();
            return;
        }
        const uint32_t moved = heap_slot[last];
        heap_slot[pos] = moved;
        slot_heap_pos[moved] = static_cast<int32_t>(pos);
        heap_slot.pop_back();
        sift_up(pos, slot_to_expert, scores);
        sift_down(static_cast<size_t>(slot_heap_pos[moved]), slot_to_expert, scores);
    }

    void update(uint32_t slot, std::span<const int32_t> slot_to_expert, std::span<const float> scores) noexcept {
        if (slot >= slot_heap_pos.size()) return;
        const int32_t ipos = slot_heap_pos[slot];
        if (ipos < 0) return;
        sift_up(static_cast<size_t>(ipos), slot_to_expert, scores);
        sift_down(static_cast<size_t>(slot_heap_pos[slot]), slot_to_expert, scores);
    }

    int32_t pop_min(std::span<const int32_t> slot_to_expert, std::span<const float> scores) noexcept {
        if (heap_slot.empty()) return -1;
        const uint32_t s = heap_slot[0];
        remove(s, slot_to_expert, scores);
        return static_cast<int32_t>(s);
    }

    float min_score(std::span<const int32_t> slot_to_expert, std::span<const float> scores) const noexcept {
        if (heap_slot.empty()) return 1e30f;
        const int32_t g = slot_to_expert[heap_slot[0]];
        return (g >= 0) ? scores[static_cast<size_t>(g)] : -1.0f;
    }

    void rebuild_with(std::span<const int32_t> slot_to_expert, uint32_t active_slots, std::span<const float> scores) {
        if (slot_heap_pos.size() < active_slots) slot_heap_pos.assign(active_slots, -1);
        clear_heap();
        const uint32_t n = std::min<uint32_t>(active_slots, static_cast<uint32_t>(slot_to_expert.size()));
        for (uint32_t s = 0u; s < n; ++s) {
            if (slot_to_expert[s] >= 0) {
                slot_heap_pos[s] = static_cast<int32_t>(heap_slot.size());
                heap_slot.push_back(s);
            }
        }
        for (size_t i = heap_slot.size() / 2u; i > 0u; --i) {
            sift_down(i - 1u, slot_to_expert, scores);
        }
    }

    // Pop the lowest-LRFU unlocked victim slot whose score * hyst <= cand_score (scans up to `max_scan` slots).
    // Returns the popped victim slot (already removed from heap) or -1 if none qualifies.
    int32_t pop_victim_with_lock(float cand_score,
                                 uint32_t current_round,
                                 float hyst,
                                 std::span<const int32_t> slot_to_expert,
                                 std::span<const float> scores,
                                 size_t max_scan = 64u) {
        if (heap_slot.empty()) return -1;
        constexpr size_t kHardMaxScan = 64u;
        const size_t limit = std::min(max_scan, kHardMaxScan);
        uint32_t skipped[kHardMaxScan];
        size_t n_skipped = 0u;
        int32_t victim = -1;
        while (!heap_slot.empty() && n_skipped < limit) {
            const int32_t cand = pop_min(slot_to_expert, scores);
            if (cand < 0) break;
            const int32_t old_g = slot_to_expert[static_cast<size_t>(cand)];
            if (old_g < 0) {
                victim = cand;
                break;
            }
            if (cand_score < scores[static_cast<size_t>(old_g)] * hyst) {
                skipped[n_skipped++] = static_cast<uint32_t>(cand);
                break;
            }
            if (is_slot_locked(static_cast<uint32_t>(cand), current_round)) {
                skipped[n_skipped++] = static_cast<uint32_t>(cand);
                continue;
            }
            victim = cand;
            break;
        }
        for (size_t i = 0u; i < n_skipped; ++i) {
            push(skipped[i], slot_to_expert, scores);
        }
        return victim;
    }

    // Pop the lowest-LRFU unlocked victim slot holding an expert from an earlier layer (`old_layer < cur_layer`).
    int32_t pop_victim_earlier_layer(uint32_t cur_layer,
                                     uint32_t experts_per_layer,
                                     float cand_score,
                                     uint32_t current_round,
                                     float hyst,
                                     std::span<const int32_t> slot_to_expert,
                                     std::span<const float> scores,
                                     size_t max_scan = 32u) {
        if (heap_slot.empty() || cur_layer == 0u || experts_per_layer == 0u) return -1;
        if (cand_score < min_score(slot_to_expert, scores) * hyst) return -1;
        constexpr size_t kHardMaxScan = 64u;
        const size_t limit = std::min(max_scan, kHardMaxScan);
        uint32_t skipped[kHardMaxScan];
        size_t n_skipped = 0u;
        int32_t victim = -1;
        while (!heap_slot.empty() && n_skipped < limit) {
            const int32_t cand = pop_min(slot_to_expert, scores);
            if (cand < 0) break;
            const int32_t old_g = slot_to_expert[static_cast<size_t>(cand)];
            if (old_g < 0) {
                victim = cand;
                break;
            }
            if (cand_score < scores[static_cast<size_t>(old_g)] * hyst) {
                skipped[n_skipped++] = static_cast<uint32_t>(cand);
                break;
            }
            if (is_slot_locked(static_cast<uint32_t>(cand), current_round)) {
                skipped[n_skipped++] = static_cast<uint32_t>(cand);
                continue;
            }
            const uint32_t old_layer = static_cast<uint32_t>(old_g) / experts_per_layer;
            if (old_layer < cur_layer) {
                victim = cand;
                break;
            }
            skipped[n_skipped++] = static_cast<uint32_t>(cand);
        }
        for (size_t i = 0u; i < n_skipped; ++i) {
            push(skipped[i], slot_to_expert, scores);
        }
        return victim;
    }

    // EvictionPolicy concept hooks (operate on internal `expert_lrfu` & `slot_to_expert_cache`).
    void on_hit(uint32_t slot, uint32_t gid, uint32_t round) noexcept {
        if (gid < expert_lrfu.size()) expert_lrfu[gid] += static_cast<float>(inv_decay);
        touch_slot_round(slot, round);
        update(slot, slot_to_expert_cache, expert_lrfu);
    }

    void on_admit(uint32_t slot, uint32_t gid, uint32_t round) noexcept {
        if (slot < slot_to_expert_cache.size()) slot_to_expert_cache[slot] = static_cast<int32_t>(gid);
        touch_slot_round(slot, round);
        push(slot, slot_to_expert_cache, expert_lrfu);
    }

    int32_t select_victim(float cand_score, uint32_t round) noexcept {
        return pop_victim_with_lock(cand_score, round, hysteresis, slot_to_expert_cache, expert_lrfu);
    }

    void rebuild(std::span<const int32_t> slot_to_expert) {
        slot_to_expert_cache.assign(slot_to_expert.begin(), slot_to_expert.end());
        rebuild_with(slot_to_expert_cache, static_cast<uint32_t>(slot_to_expert_cache.size()), expert_lrfu);
    }
};
static_assert(EvictionPolicy<LrfuMinHeapPolicy>);

// Unified Warm Profile V2 ("EXWP0002"): stores per-expert decayed hit weights AND optional LRU rank,
// with backward-compatible readers for legacy "EXWP0001" (Qwen4) and "M5LW" (Mistral 5).
struct WarmProfileV2 {
    enum class Format : uint8_t { None = 0, Exwp0001 = 1, M5Lw = 2, Exwp0002 = 3 };

    struct Loaded {
        Format format{Format::None};
        uint64_t total_samples{0ull};
        std::vector<float> scores;        // Size == total_experts (0-filled if absent)
        std::vector<uint32_t> lru_order;  // Valid IDs in [0, total_experts), least -> most recent
    };

    // Load EXWP0002, legacy EXWP0001, or legacy M5LW. Missing/corrupted files return false with empty `out`.
    static bool load(const std::string& path, uint32_t total_experts, Loaded& out);

    // Save unified EXWP0002 (merges existing EXWP0001/EXWP0002 scores with `history_decay`, writes atomically).
    static bool save_atomic_v2(const std::string& path,
                               uint32_t total_experts,
                               std::span<const double> session_hits,
                               std::span<const uint32_t> lru_order,
                               float history_decay,
                               std::string& err);

    // Save legacy-compatible EXWP0001 (Qwen4 format; reads EXWP0001 or EXWP0002 when merging history).
    static bool save_atomic_exwp0001(const std::string& path,
                                     uint32_t total_experts,
                                     std::span<const double> session_hits,
                                     float history_decay,
                                     double min_session_sum,
                                     std::string& err);

    // Save legacy-compatible M5LW LRU order (Mistral 5 format, atomic pid-safe rename).
    static bool save_atomic_m5lw(const std::string& path,
                                 std::span<const uint32_t> lru_order,
                                 std::string& err);
};

// Reusable bulk-prefill unpinned-prefix slot lender (extracted from Mistral 5 lend_slots/reclaim_slots).
// Moves experts out of the first `count` cache slots without disturbing LRU order, parking displaced
// experts in host RAM when the host store holds only cold copies, and restores them verbatim on reclaim().
class SlotLender {
public:
    static constexpr uint32_t kEmptySlot = std::numeric_limits<uint32_t>::max();

    void reset() {
        lent_gids_.clear();
        lent_host_.clear();
        lent_base_ = nullptr;
    }

    // Reserve optional host-side parking slots (cold-only RAM tier where host doesn't mirror resident experts).
    void init_host_parking(uint32_t max_lend_slots) {
        lent_host_.assign(max_lend_slots, kEmptySlot);
    }

    bool has_host_parking() const noexcept { return !lent_host_.empty(); }
    uint32_t host_parking_capacity() const noexcept { return static_cast<uint32_t>(lent_host_.size()); }
    bool is_lending() const noexcept { return !lent_gids_.empty(); }
    uint32_t lent_count() const noexcept { return static_cast<uint32_t>(lent_gids_.size()); }
    uint8_t* lent_base() const noexcept { return lent_base_; }
    std::span<const uint32_t> lent_gids() const noexcept { return lent_gids_; }

    // CPU-only plan step: identify which resident experts occupy `[base, base + count * slot_bytes)`.
    void plan_lend(uint8_t* base,
                   uint32_t count,
                   uint64_t slot_bytes,
                   std::span<const uint8_t* const> slots) {
        lent_base_ = base;
        lent_gids_.assign(count, kEmptySlot);
        if (base == nullptr || count == 0u || slot_bytes == 0ull) return;
        const uint8_t* end = base + static_cast<uint64_t>(count) * slot_bytes;
        for (uint32_t id = 0u; id < static_cast<uint32_t>(slots.size()); ++id) {
            const uint8_t* ptr = slots[id];
            if (ptr < base || ptr >= end) continue;
            const uint32_t j = static_cast<uint32_t>((ptr - base) / slot_bytes);
            if (j < count) lent_gids_[j] = id;
        }
    }

    // Full CUDA lend: sync streams, park displaced experts D2H when host_parking is active, clear `slots[id]`.
    bool lend_prefix(uint8_t* cache_base,
                     uint32_t count,
                     uint64_t slot_bytes,
                     uint64_t file_stride,
                     uint32_t first_host_park_slot,
                     uint8_t* host_base,
                     std::span<const uint8_t*> slots,
                     std::vector<uint32_t>& cold_index,
                     void* copy_stream,
                     void* evict_stream,
                     std::string& err);

    // Full CUDA reclaim: H2D restore every lent expert back to its exact original VRAM slot.
    bool reclaim_prefix(uint64_t slot_bytes,
                        uint64_t file_stride,
                        const uint8_t* host_base,
                        std::span<const uint8_t*> slots,
                        std::span<const uint32_t> cold_index,
                        void* copy_stream,
                        std::string& err);

private:
    std::vector<uint32_t> lent_gids_;
    std::vector<uint32_t> lent_host_;
    uint8_t* lent_base_{nullptr};
};

// Unified zero-virtual VRAM Expert Cache + Pinning + Bulk-Prefill Slot Lender + EvictionPolicy.
template <EvictionPolicy Policy>
class MoeCache {
public:
    void init_metadata(const MoeCacheGeometry& geom, uint32_t active_slots, uint8_t* cache_base = nullptr) {
        geom_ = geom;
        active_slots_ = active_slots;
        unpinned_slots_ = active_slots;
        cache_base_ = cache_base;
        const uint32_t total = geom_.total_experts();
        expert_to_slot_.assign(total, -1);
        slot_to_expert_.assign(active_slots, -1);
        pinned_layer_.assign(geom_.num_layers, 0u);
        pinned_expert_.assign(total, 0u);
        lender_.reset();
        device_map_dirty_ = true;
        policy_.reset(total, active_slots);
    }

    bool init(const MoeCacheGeometry& geom,
              uint32_t active_slots,
              VramArena& cache_vram,
              std::string& err) {
        if (active_slots > 0u && geom.slot_bytes > 0ull) {
            const uint64_t need = static_cast<uint64_t>(active_slots) * geom.slot_bytes;
            if (cache_vram.capacity() < need && !cache_vram.init(need, err)) return false;
        }
        init_metadata(geom, active_slots, cache_vram.base());
        return true;
    }

    void pin_layer(uint32_t layer) {
        if (layer >= pinned_layer_.size() || pinned_layer_[layer] != 0u) return;
        pinned_layer_[layer] = 1u;
        const uint32_t base = geom_.gid(layer, 0u);
        for (uint32_t e = 0u; e < geom_.experts_per_layer; ++e) {
            pinned_expert_[base + e] = 1u;
        }
        unpinned_slots_ = (unpinned_slots_ > geom_.experts_per_layer)
                              ? (unpinned_slots_ - geom_.experts_per_layer)
                              : 0u;
        if constexpr (requires(Policy& p, uint32_t gid) { p.set_pinned(gid, true); }) {
            for (uint32_t e = 0u; e < geom_.experts_per_layer; ++e) policy_.set_pinned(base + e, true);
        }
    }

    bool is_layer_pinned(uint32_t layer) const noexcept {
        return layer < pinned_layer_.size() && pinned_layer_[layer] != 0u;
    }

    bool is_expert_pinned(uint32_t gid) const noexcept {
        return gid < pinned_expert_.size() && pinned_expert_[gid] != 0u;
    }

    bool is_all_vram() const noexcept { return active_slots_ >= geom_.total_experts(); }
    uint32_t active_slots() const noexcept { return active_slots_; }
    uint32_t unpinned_slots() const noexcept { return unpinned_slots_; }
    const MoeCacheGeometry& geometry() const noexcept { return geom_; }

    int32_t slot_of(uint32_t gid) const noexcept { return expert_to_slot_[gid]; }
    int32_t expert_at(uint32_t slot) const noexcept { return slot_to_expert_[slot]; }
    uint8_t* vram_ptr(uint32_t slot) const noexcept {
        return cache_base_ ? (cache_base_ + static_cast<uint64_t>(slot) * geom_.slot_bytes) : nullptr;
    }

    void bind_slot(uint32_t slot, uint32_t gid, uint32_t round = 0u) {
        EXTENSA_ASSERT(slot < active_slots_ && gid < geom_.total_experts());
        const int32_t prev_g = slot_to_expert_[slot];
        if (prev_g >= 0 && static_cast<uint32_t>(prev_g) < expert_to_slot_.size()) {
            expert_to_slot_[static_cast<size_t>(prev_g)] = -1;
        }
        slot_to_expert_[slot] = static_cast<int32_t>(gid);
        expert_to_slot_[gid] = static_cast<int32_t>(slot);
        policy_.on_admit(slot, gid, round);
        device_map_dirty_ = true;
    }

    void record_hit(uint32_t gid, uint32_t round = 0u) noexcept {
        const int32_t s = expert_to_slot_[gid];
        if (s >= 0) policy_.on_hit(static_cast<uint32_t>(s), gid, round);
    }

    bool device_map_dirty() const noexcept { return device_map_dirty_; }
    void mark_device_map_dirty() noexcept { device_map_dirty_ = true; }

    bool sync_device_slot_ids_async(int32_t* dev_expert_to_slot, void* stream, std::string& err) {
        if (!device_map_dirty_) return true;
        if (!cuda_copy_h2d_async(dev_expert_to_slot, expert_to_slot_.data(),
                                 expert_to_slot_.size() * sizeof(int32_t), stream, err)) {
            return false;
        }
        device_map_dirty_ = false;
        return true;
    }

    Policy& policy() noexcept { return policy_; }
    const Policy& policy() const noexcept { return policy_; }
    SlotLender& lender() noexcept { return lender_; }
    const SlotLender& lender() const noexcept { return lender_; }
    std::span<const int32_t> expert_to_slot() const noexcept { return expert_to_slot_; }
    std::span<const int32_t> slot_to_expert() const noexcept { return slot_to_expert_; }

private:
    MoeCacheGeometry geom_{};
    uint32_t active_slots_{0u};
    uint32_t unpinned_slots_{0u};
    uint8_t* cache_base_{nullptr};
    std::vector<int32_t> expert_to_slot_;
    std::vector<int32_t> slot_to_expert_;
    std::vector<uint8_t> pinned_layer_;
    std::vector<uint8_t> pinned_expert_;
    SlotLender lender_{};
    bool device_map_dirty_{true};
    Policy policy_{};
};

// Reusable closed-loop CPU/GPU prefill pacer (extracted from Qwen4 PrefillS57Pacer):
// Dynamically adjusts the CPU vs GPU expert split multiplier from previous layers' measured
// (cpu_ms, gpu_ms) so CPU misses finish ~8% ahead of GPU waves (zero tail stall).
struct PrefillHybridPacer {
    static constexpr float kTargetRatio = 0.92f;
    static constexpr float kMinScale = 0.20f;
    static constexpr float kMaxScale = 2.50f;

    float pace_scale{1.0f};
    double ema_cpu_ms{0.0};
    double ema_gpu_ms{0.0};
    uint32_t samples{0u};

    void reset() noexcept {
        pace_scale = 1.0f;
        ema_cpu_ms = 0.0;
        ema_gpu_ms = 0.0;
        samples = 0u;
    }

    float observe(double cpu_ms, double gpu_ms) noexcept {
        if (!(cpu_ms > 0.005 && gpu_ms > 0.05)) return pace_scale;
        if (samples == 0u) {
            ema_cpu_ms = cpu_ms;
            ema_gpu_ms = gpu_ms;
        } else {
            ema_cpu_ms = 0.65 * ema_cpu_ms + 0.35 * cpu_ms;
            ema_gpu_ms = 0.65 * ema_gpu_ms + 0.35 * gpu_ms;
        }
        ++samples;
        const double ratio = std::clamp(cpu_ms / gpu_ms, 0.15, 4.0);
        const double gain = (ratio > static_cast<double>(kTargetRatio)) ? 0.55 : 0.30;
        const double mult = std::pow(static_cast<double>(kTargetRatio) / ratio, gain);
        pace_scale = std::clamp(static_cast<float>(static_cast<double>(pace_scale) * mult), kMinScale, kMaxScale);
        return pace_scale;
    }
};

}  // namespace extensa::kit
