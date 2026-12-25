#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

namespace extensa::models::qwen4_moe {

// 3-layer-ahead async sparse KV prefetch toggle (EXTENSA_KV_PREFETCH_3L, default ON).
// Unset or empty -> enabled; "0" -> disabled; any non-zero integer -> enabled.
// Zero VRAM cost when all KV pages fit in VRAM (staging allocates lazily only when host_kv_pages_ > 0).
inline bool read_kv_prefetch_3l_env() {
    const char* e = std::getenv("EXTENSA_KV_PREFETCH_3L");
    if (!e || e[0] == '\0') return true;
    return std::atoi(e) != 0;
}

// Qwen4-35B-A3B alternates 3 GDN layers (fixed-size state, zero KV cache) before every 1 QSA layer
// (layers 3, 7, 11, ..., 39; 10 QSA layers total).
// Returns the upcoming QSA layer index [0..9] to prefetch when entering layer `layer_idx` (3 layers ahead),
// or -1 if `layer_idx` is not a prefetch launch point.
inline constexpr int32_t kv_prefetch_target_qsa_for_layer(uint32_t layer_idx) {
    using S = Qwen4A3BShape;
    constexpr uint32_t kLeadLayers = S::kFullAttnInterval - 1u;  // 3 GDN layers
    if (layer_idx + kLeadLayers >= S::kNumLayers) return -1;
    const uint32_t target_layer = layer_idx + kLeadLayers;
    if (!S::is_qsa_layer(target_layer)) return -1;
    return static_cast<int32_t>(target_layer / S::kFullAttnInterval);
}

struct KvPrefetchPlan {
    uint32_t slots_per_buf{0u};
    uint32_t borrowed_expert_slots{0u};
    uint64_t total_vram_bytes{0ull};
    uint64_t data_bytes{0ull};
    uint64_t ptr_table_bytes{0ull};
};

// Size the double-buffered VRAM staging pool for 3-layer-ahead async KV prefetch.
// Tries descending power-of-2 slot counts from `max_slots_per_buf` down to 1 so constrained GPUs
// degrade gracefully without ever violating `expert_floor` or `min_keep_slots`.
inline KvPrefetchPlan plan_kv_prefetch_slots_per_buf(uint64_t layer_stride,
                                                     uint32_t max_kv_pages,
                                                     uint64_t expert_slot_bytes,
                                                     uint32_t active_expert_slots,
                                                     uint32_t expert_floor,
                                                     uint32_t min_keep_slots,
                                                     uint32_t max_slots_per_buf = 8u) {
    KvPrefetchPlan plan{};
    if (layer_stride == 0ull || max_kv_pages == 0u || expert_slot_bytes == 0ull || max_slots_per_buf == 0u) {
        return plan;
    }
    const uint32_t floor_slots = std::max(expert_floor, min_keep_slots);
    const uint64_t ptr_table_bytes = align_up(static_cast<uint64_t>(max_kv_pages) * sizeof(uint8_t*), 256ull);
    const uint64_t both_ptr_tables = 2ull * ptr_table_bytes;
    for (uint32_t s = max_slots_per_buf; s >= 1u; s >>= 1u) {
        const uint64_t data_bytes = align_up(2ull * static_cast<uint64_t>(s) * layer_stride, 256ull);
        const uint64_t total_bytes = data_bytes + both_ptr_tables;
        const uint32_t need_slots =
            static_cast<uint32_t>((total_bytes + expert_slot_bytes - 1ull) / expert_slot_bytes);
        if (active_expert_slots >= floor_slots + need_slots) {
            plan.slots_per_buf = s;
            plan.borrowed_expert_slots = need_slots;
            plan.total_vram_bytes = total_bytes;
            plan.data_bytes = data_bytes;
            plan.ptr_table_bytes = ptr_table_bytes;
            return plan;
        }
        if (s == 1u) break;
    }
    return plan;
}

// Compute standalone VRAM bytes required for `slots_per_buf` double-buffered staging slots + 2 pointer tables.
inline KvPrefetchPlan compute_kv_prefetch_layout(uint64_t layer_stride,
                                                 uint32_t max_kv_pages,
                                                 uint32_t slots_per_buf) {
    KvPrefetchPlan plan{};
    if (layer_stride == 0ull || max_kv_pages == 0u || slots_per_buf == 0u) return plan;
    plan.slots_per_buf = slots_per_buf;
    plan.data_bytes = align_up(2ull * static_cast<uint64_t>(slots_per_buf) * layer_stride, 256ull);
    plan.ptr_table_bytes = align_up(static_cast<uint64_t>(max_kv_pages) * sizeof(uint8_t*), 256ull);
    plan.total_vram_bytes = plan.data_bytes + 2ull * plan.ptr_table_bytes;
    return plan;
}

// Select up to `max_slots` immutable cold host-RAM KV page IDs (< `write_start_page`) to prefetch for an upcoming
// QSA layer. Ranks pages touched by the previous step's sparse indexer cells (`cells[0..n_cells-1]`) by selection
// count descending (tie-broken by higher/more-recent page ID), then fills any remaining slots with the most-recent
// immutable cold host-RAM pages (and optional `seed_pages` prior working set).
// Zero heap allocations; O(n_cells + max_slots * unique_pages + write_start_page).
template <uint32_t kMaxPages = 1024u, typename Pred>
inline uint32_t select_kv_prefetch_pages(const int32_t* cells,
                                         uint32_t n_cells,
                                         const uint32_t* seed_pages,
                                         uint32_t n_seed,
                                         uint32_t write_start_page,
                                         uint32_t max_slots,
                                         Pred&& is_cold_host_page,
                                         uint32_t* out_pids) {
    if (max_slots == 0u || write_start_page == 0u || out_pids == nullptr) return 0u;
    const uint32_t limit = std::min<uint32_t>(write_start_page, kMaxPages);

    std::array<uint16_t, kMaxPages> counts{};
    std::array<uint16_t, kMaxPages> touched{};
    std::array<uint8_t, kMaxPages> chosen{};
    uint32_t n_touched = 0u;

    if (cells != nullptr && n_cells > 0u) {
        for (uint32_t i = 0u; i < n_cells; ++i) {
            const int32_t c = cells[i];
            if (c < 0) continue;
            const uint32_t pid = static_cast<uint32_t>(c) >> kernels::QsaKvView::kPageShift;
            if (pid >= limit || !is_cold_host_page(pid)) continue;
            if (counts[pid] == 0u) {
                touched[n_touched++] = static_cast<uint16_t>(pid);
            }
            if (counts[pid] < 0xFFFFu) ++counts[pid];
        }
    }

    uint32_t n_out = 0u;
    const uint32_t top_k = std::min<uint32_t>(n_touched, max_slots);
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t best_idx = k;
        uint16_t best_pid = touched[k];
        uint16_t best_cnt = counts[best_pid];
        for (uint32_t j = k + 1u; j < n_touched; ++j) {
            const uint16_t pid = touched[j];
            const uint16_t cnt = counts[pid];
            if (cnt > best_cnt || (cnt == best_cnt && pid > best_pid)) {
                best_idx = j;
                best_pid = pid;
                best_cnt = cnt;
            }
        }
        if (best_idx != k) std::swap(touched[k], touched[best_idx]);
        out_pids[n_out++] = static_cast<uint32_t>(best_pid);
        chosen[best_pid] = 1u;
    }

    // Carry over previous hot working set if this step had fewer touched cold pages than slots.
    if (n_out < max_slots && seed_pages != nullptr && n_seed > 0u) {
        for (uint32_t i = 0u; i < n_seed && n_out < max_slots; ++i) {
            const uint32_t pid = seed_pages[i];
            if (pid < limit && !chosen[pid] && is_cold_host_page(pid)) {
                out_pids[n_out++] = pid;
                chosen[pid] = 1u;
            }
        }
    }

    // Backfill remaining slots with the most-recent immutable cold host-RAM pages (warmest evicted pages).
    for (uint32_t p = limit; p > 0u && n_out < max_slots; --p) {
        const uint32_t pid = p - 1u;
        if (!chosen[pid] && is_cold_host_page(pid)) {
            out_pids[n_out++] = pid;
            chosen[pid] = 1u;
        }
    }

    return n_out;
}

}  // namespace extensa::models::qwen4_moe
