#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/config.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __linux__
struct io_uring;
#endif

namespace extensa::models::qwen4_moe {

constexpr uint64_t kNvmePageAlign = 4096ull;
constexpr uint32_t kNvmeSpillUringQd = 64u;
constexpr uint32_t kNvmeStageChunkSlots = 64u;
// Proactive cross-layer staging ceiling: 5 chunks * 64 = 320 slots (~217 MiB INT4, ~388 MiB INT8).
// Covers 32 spilled pages/layer across all 10 QSA layers simultaneously while staying within
// conservative host/WDDM pinned-memory reserves. Single-layer calls with n_needed > 320 still
// satisfy their mandatory n_needed floor.
constexpr uint32_t kMaxProactiveNvmeStageSlots = 320u;

struct NvmeAlignedRange {
    uint64_t offset{0};
    uint64_t length{0};
    bool empty() const { return length == 0u; }
};

// Covering 4 KiB-aligned range [floor_4k(offset), ceil_4k(offset + nbytes)).
// Linux posix_fadvise(POSIX_FADV_DONTNEED) rounds start UP and end DOWN to PAGE_SIZE; passing
// unaligned 512 B-strided slice bounds would leak the first and last 4 KiB pages of every read.
inline NvmeAlignedRange nvme_align_covering_range(uint64_t offset, uint64_t nbytes) {
    if (nbytes == 0u) return {};
    const uint64_t start = offset & ~(kNvmePageAlign - 1ull);
    const uint64_t end_raw = (offset > UINT64_MAX - nbytes) ? UINT64_MAX : (offset + nbytes);
    const uint64_t end =
        (end_raw > UINT64_MAX - (kNvmePageAlign - 1ull))
            ? (UINT64_MAX & ~(kNvmePageAlign - 1ull))
            : ((end_raw + (kNvmePageAlign - 1ull)) & ~(kNvmePageAlign - 1ull));
    if (end <= start) return {};
    return NvmeAlignedRange{start, end - start};
}

struct NvmeWriteEvictAction {
    NvmeAlignedRange wait_range{};
    NvmeAlignedRange evict_range{};
};

// Rolling lagged page-cache eviction planner for Linux spill writes.
// Each sequential write kicks async SYNC_FILE_RANGE_WRITE immediately; once the next write
// advances past the lag window (1 write), we wait for writeback on the newly closed prefix
// [evicted_prefix_end, floor_4k(prev_write_end)) and evict the cumulative page-aligned prefix
// [0, floor_4k(prev_write_end)) via POSIX_FADV_DONTNEED so zero dirty or 4 KiB straddle pages leak.
// Non-sequential overwrites (offset < prev_write_end) flush and evict their covering 4 KiB range.
struct NvmeWriteEvictTracker {
    uint64_t prev_write_end{0};
    uint64_t evicted_prefix_end{0};

    void reset() {
        prev_write_end = 0;
        evicted_prefix_end = 0;
    }

    NvmeWriteEvictAction on_write(uint64_t offset, uint64_t nbytes) {
        NvmeWriteEvictAction act{};
        if (nbytes == 0u) return act;
        const uint64_t write_end = (offset > UINT64_MAX - nbytes) ? UINT64_MAX : (offset + nbytes);
        if (offset < prev_write_end) {
            const NvmeAlignedRange cov = nvme_align_covering_range(offset, nbytes);
            act.wait_range = cov;
            act.evict_range = cov;
            if (write_end > prev_write_end) {
                prev_write_end = write_end;
            }
            return act;
        }
        const uint64_t aligned_prev_end = prev_write_end & ~(kNvmePageAlign - 1ull);
        if (aligned_prev_end > evicted_prefix_end) {
            act.wait_range = NvmeAlignedRange{evicted_prefix_end, aligned_prev_end - evicted_prefix_end};
            act.evict_range = NvmeAlignedRange{0u, aligned_prev_end};
            evicted_prefix_end = aligned_prev_end;
        }
        prev_write_end = write_end;
        return act;
    }
};

// Compute target NVMe staging slot pool size shared across all QSA layers.
// Fixes the 64-slot cross-layer LRU thrash bug: previously the pool only grew when
// slots < n_needed (a single layer's page count), leaving 10 QSA layers fighting over
// 64 total slots (6.4 slots/layer) and causing ~100% miss rates when 7 <= n_needed <= 64.
//
// Cap math:
//   mandatory     = ceil_chunks(n_needed)                               (always satisfied for correctness)
//   cross_layer   = min(n_needed, nvme_spilled_pages) * num_qsa_layers  (working set across all 10 layers)
//   proactive_cap = min(ceil_chunks(cross_layer), max_proactive_slots)  (default ceiling: 320 slots = 5 chunks)
//   RAM guard     : proactive growth above current_slots uses at most 25% of host MemAvailable
//                   above (min_free_ram_bytes + 512 MiB) = 3.0 GiB so we never worsen OOM pressure.
//                   When MemAvailable == 0 (unreadable), proactive cap is conservatively limited to 2 chunks (128).
inline uint32_t compute_nvme_stage_target_slots(
    uint32_t n_needed,
    uint32_t nvme_spilled_pages,
    uint32_t current_slots,
    uint64_t layer_stride,
    uint64_t mem_avail_bytes,
    uint32_t num_qsa_layers = Qwen4A3BShape::kNumQsaLayers,
    uint32_t chunk_slots = kNvmeStageChunkSlots,
    uint32_t max_proactive_slots = kMaxProactiveNvmeStageSlots,
    uint64_t min_free_ram_bytes = (2560ull << 20)) {
    if (n_needed == 0u || chunk_slots == 0u || num_qsa_layers == 0u) return current_slots;
    auto ceil_chunks = [chunk_slots](uint64_t slots) -> uint32_t {
        if (slots == 0u) return 0u;
        const uint64_t chunks = (slots + chunk_slots - 1ull) / chunk_slots;
        const uint64_t rounded = chunks * chunk_slots;
        return static_cast<uint32_t>(std::min<uint64_t>(rounded, UINT32_MAX));
    };

    const uint32_t mandatory = ceil_chunks(n_needed);
    const uint64_t effective_pages =
        (nvme_spilled_pages > 0u) ? std::min<uint64_t>(n_needed, nvme_spilled_pages)
                                  : static_cast<uint64_t>(n_needed);
    const uint64_t cross_layer_slots = effective_pages * static_cast<uint64_t>(num_qsa_layers);
    const uint32_t proactive_want =
        std::min<uint32_t>(ceil_chunks(cross_layer_slots), max_proactive_slots);

    uint32_t allowed = std::max<uint32_t>(current_slots, mandatory);
    if (proactive_want > allowed && layer_stride > 0u) {
        const uint64_t chunk_total_slots =
            static_cast<uint64_t>(num_qsa_layers - 1u) + static_cast<uint64_t>(chunk_slots);
        const uint64_t chunk_bytes =
            (chunk_total_slots > UINT64_MAX / layer_stride)
                ? UINT64_MAX
                : (chunk_total_slots * layer_stride);
        constexpr uint64_t kRamBufferBytes = 512ull << 20;
        const uint64_t safe_floor =
            (min_free_ram_bytes > UINT64_MAX - kRamBufferBytes)
                ? UINT64_MAX
                : (min_free_ram_bytes + kRamBufferBytes);
        if (mem_avail_bytes == 0u) {
            const uint32_t conservative = static_cast<uint32_t>(
                std::min<uint64_t>(proactive_want, static_cast<uint64_t>(chunk_slots) * 2ull));
            allowed = std::max<uint32_t>(allowed, conservative);
        } else if (mem_avail_bytes > safe_floor && chunk_bytes > 0u) {
            const uint64_t surplus = mem_avail_bytes - safe_floor;
            const uint64_t max_extra_bytes = surplus / 4ull;
            const uint64_t extra_chunks = max_extra_bytes / chunk_bytes;
            const uint64_t budget_slots =
                static_cast<uint64_t>(current_slots) + extra_chunks * static_cast<uint64_t>(chunk_slots);
            const uint32_t capped = static_cast<uint32_t>(
                std::min<uint64_t>(proactive_want, budget_slots));
            allowed = std::max<uint32_t>(allowed, capped);
        }
    }
    return allowed;
}

struct NvmeStageSlot {
    uint8_t* host_ptr{nullptr};      // chunk.host_ptr + (kNumQsaLayers - 1 + local_idx) * layer_stride
    uint8_t* chunk_dev_base{nullptr};
    uint32_t local_idx{0};
    int32_t page_id{-1};
    int32_t qsa_layer{-1};
    uint64_t last_used{0};
    uint64_t pinned_gen{0};
};

struct NvmePendingStageRead {
    int32_t victim_idx{-1};
    uint32_t pid{0};
    uint64_t file_off{0};
    void* dst_ptr{nullptr};
};

// Phase A of 3-phase atomic NVMe staging:
// Select distinct victims for `miss_pages[0..n_miss-1]`, detach ONLY their old mappings,
// mark them reserved with `stage_gen`, and populate `out_pending[0..n_miss-1]`.
// New page mappings are NOT published until Phase B reads complete and Phase C commits.
inline uint32_t nvme_stage_phase_a_reserve(
    const uint32_t* miss_pages,
    uint32_t n_miss,
    uint32_t qsa_layer,
    uint32_t num_qsa_layers,
    uint64_t page_bytes,
    uint64_t layer_stride,
    uint64_t stage_gen,
    uint32_t allocated_kv_pages,
    const void* slot_ctx,
    int32_t (*get_nvme_slot)(const void* ctx, uint32_t pid),
    std::vector<NvmeStageSlot>& stage_slots,
    std::vector<int32_t>& page_layer_to_slot,
    uint8_t** h_kv_page_ptrs,
    NvmePendingStageRead* out_pending) {
    uint32_t n_read_miss = 0u;
    for (uint32_t m = 0u; m < n_miss; ++m) {
        const uint32_t pid = miss_pages[m];
        int32_t victim_idx = -1;
        uint64_t best_tick = UINT64_MAX;
        for (size_t s = 0u; s < stage_slots.size(); ++s) {
            const auto& sl = stage_slots[s];
            if (sl.pinned_gen == stage_gen) continue;
            if (sl.page_id < 0) {
                victim_idx = static_cast<int32_t>(s);
                break;
            }
            if (sl.last_used < best_tick) {
                best_tick = sl.last_used;
                victim_idx = static_cast<int32_t>(s);
            }
        }
        EXTENSA_ASSERT(victim_idx >= 0);
        auto& sl = stage_slots[static_cast<size_t>(victim_idx)];
        if (sl.page_id >= 0) {
            const size_t old_key =
                static_cast<size_t>(sl.page_id) * num_qsa_layers + static_cast<size_t>(sl.qsa_layer);
            page_layer_to_slot[old_key] = -1;
            if (sl.qsa_layer == static_cast<int32_t>(qsa_layer) &&
                static_cast<uint32_t>(sl.page_id) < allocated_kv_pages &&
                get_nvme_slot(slot_ctx, static_cast<uint32_t>(sl.page_id)) >= 0) {
                h_kv_page_ptrs[sl.page_id] = nullptr;
            }
            sl.page_id = -1;
            sl.qsa_layer = -1;
        }
        sl.pinned_gen = stage_gen;
        const int32_t nvme_slot = get_nvme_slot(slot_ctx, pid);
        EXTENSA_ASSERT(nvme_slot >= 0);
        out_pending[n_read_miss++] = NvmePendingStageRead{
            victim_idx,
            pid,
            static_cast<uint64_t>(nvme_slot) * page_bytes + static_cast<uint64_t>(qsa_layer) * layer_stride,
            sl.host_ptr,
        };
    }
    return n_read_miss;
}

inline int32_t nvme_slot_from_array(const void* ctx, uint32_t pid) {
    return static_cast<const int32_t*>(ctx)[pid];
}

// Phase B rollback: release slot reservations after an I/O failure.
// Reserved slots already have page_id == -1, qsa_layer == -1, and no reverse-map entry.
inline void nvme_stage_phase_b_rollback(const NvmePendingStageRead* pending,
                                        uint32_t n_read_miss,
                                        std::vector<NvmeStageSlot>& stage_slots) {
    for (uint32_t i = 0u; i < n_read_miss; ++i) {
        auto& sl = stage_slots[static_cast<size_t>(pending[i].victim_idx)];
        sl.page_id = -1;
        sl.qsa_layer = -1;
        sl.pinned_gen = 0u;
    }
}

// Phase C atomic commit: publish newly verified stage slots and update host page pointers.
inline void nvme_stage_phase_c_commit(const NvmePendingStageRead* pending,
                                      uint32_t n_read_miss,
                                      uint32_t qsa_layer,
                                      uint32_t num_qsa_layers,
                                      uint64_t layer_stride,
                                      uint64_t stage_gen,
                                      uint64_t& lru_tick,
                                      uint64_t& nvme_kv_page_reads,
                                      std::vector<NvmeStageSlot>& stage_slots,
                                      std::vector<int32_t>& page_layer_to_slot,
                                      uint8_t** h_kv_page_ptrs) {
    const uint32_t pad_layers = num_qsa_layers - 1u;
    for (uint32_t i = 0u; i < n_read_miss; ++i) {
        const auto& pr = pending[i];
        auto& sl = stage_slots[static_cast<size_t>(pr.victim_idx)];
        sl.page_id = static_cast<int32_t>(pr.pid);
        sl.qsa_layer = static_cast<int32_t>(qsa_layer);
        sl.pinned_gen = stage_gen;
        sl.last_used = ++lru_tick;
        page_layer_to_slot[static_cast<size_t>(pr.pid) * num_qsa_layers + qsa_layer] = pr.victim_idx;
        h_kv_page_ptrs[pr.pid] =
            sl.chunk_dev_base + static_cast<size_t>(pad_layers + sl.local_idx - qsa_layer) * layer_stride;
        ++nvme_kv_page_reads;
    }
}

#ifdef __linux__
struct NvmeReadSlice {
    uint64_t file_off{0};
    void* dst_ptr{nullptr};
    uint64_t nbytes{0};
};

// Lazy-initialized QD=64 Linux io_uring reader operating directly on an unlinked spill fd.
// - n <= 1 or ring init failure -> pread() fallback
// - n > 1 -> batched io_uring_prep_read (QD=64, IOSQE_ASYNC), partial short-read completion
//   via pread, -EINTR/-EAGAIN retry, -ETIME ring teardown + pread fallback, and 4 KiB-aligned
//   POSIX_FADV_DONTNEED after verified reads.
class NvmeLinuxBatchReader {
public:
    NvmeLinuxBatchReader() = default;
    ~NvmeLinuxBatchReader() { close(); }

    NvmeLinuxBatchReader(const NvmeLinuxBatchReader&) = delete;
    NvmeLinuxBatchReader& operator=(const NvmeLinuxBatchReader&) = delete;

    void close();
    void force_pread_fallback_for_test(bool force) {
        if (force) close();
        ring_failed_ = force;
    }
    void set_timeout_ms_for_test(uint32_t ms) { timeout_ms_ = ms; }
    bool ring_active() const { return ring_ != nullptr; }
    bool ring_failed() const { return ring_failed_; }
    uint64_t uring_batches() const { return uring_batches_; }
    uint64_t pread_fallbacks() const { return pread_fallbacks_; }

    bool read_single_pread(int fd, uint64_t offset, void* dst, uint64_t nbytes,
                           bool evict_page_cache, std::string& err) const;
    bool read_batch(int fd, const NvmeReadSlice* slices, uint32_t count,
                    bool evict_page_cache, std::string& err);

private:
    bool ensure_ring();

    ::io_uring* ring_{nullptr};
    bool ring_failed_{false};
    uint32_t timeout_ms_{30000u};
    uint64_t uring_batches_{0};
    uint64_t pread_fallbacks_{0};
};
#endif

}  // namespace extensa::models::qwen4_moe
