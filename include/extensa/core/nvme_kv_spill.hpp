#pragma once

// Shared, 100% CUDA-free cross-platform NVMe Cold-KV Spill backend.
//
// Backends:
// - Linux: O_DIRECT (when supported by filesystem and 4 KiB-aligned) + batched io_uring
//   (IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG, NEVER DEFER_TASKRUN per DEAD_ENDS #34)
//   with bounded io-wq workers, zero-UAF uring_cancel_and_drain(), transparent aligned bounce for
//   unaligned host buffers, and automatic fallback to buffered pwrite/pread + sync_file_range +
//   lagged 4 KiB-covering POSIX_FADV_DONTNEED when O_DIRECT is rejected (e.g. tmpfs).
// - Windows: CreateFileA with FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_OVERLAPPED |
//   FILE_FLAG_RANDOM_ACCESS (explicitly omitting FILE_ATTRIBUTE_TEMPORARY so Windows Cache Manager
//   never pins cold KV pages in RAM), chunked overlapped WriteFile/ReadFile, and 32-deep batched
//   overlapped ReadFile draining every submitted request before returning.
// - Other POSIX: unlinked 0600 file with pread/pwrite.

#include "extensa/core/assert.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __linux__
struct io_uring;
#endif

namespace extensa {

inline constexpr uint64_t kNvmeKvPageAlign = 4096ull;
inline constexpr uint32_t kNvmeKvUringQd = 64u;
inline constexpr uint32_t kNvmeKvStageChunkSlots = 64u;
inline constexpr uint32_t kNvmeKvMaxProactiveStageSlots = 320u;
inline constexpr uint64_t kNvmeKvMinFreeDiskBytes = 4ull << 30;      // 4 GiB disk headroom floor
inline constexpr uint64_t kNvmeKvMinFreeRamBytes = 2560ull << 20;    // 2.5 GiB OS RAM floor
inline constexpr uint64_t kNvmeKvAutoRamReserveBytes = 4ull << 30;   // 4.0 GiB reserve for auto RAM KV cap
inline constexpr uint32_t kNvmeKvDefaultAutoRamCapPages = 240u;      // ~240K tokens @ 4.125 MiB/page (~1 GiB)
inline constexpr uint32_t kNvmeKvMinAutoRamCapPages = 64u;

inline bool nvme_is_4k_aligned(uint64_t offset, uint64_t nbytes, const void* ptr) noexcept {
    constexpr uint64_t kMask = kNvmeKvPageAlign - 1ull;
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    return ((offset & kMask) == 0ull) && ((nbytes & kMask) == 0ull) && ((addr & kMask) == 0u);
}

struct NvmeAlignedRange {
    uint64_t offset{0};
    uint64_t length{0};
    bool empty() const noexcept { return length == 0u; }
};

// Covering 4 KiB-aligned range [floor_4k(offset), ceil_4k(offset + nbytes)).
// Linux posix_fadvise(POSIX_FADV_DONTNEED) rounds start UP and end DOWN to PAGE_SIZE; passing
// unaligned slice bounds would leak the first and last 4 KiB pages of every read.
inline NvmeAlignedRange nvme_align_covering_range(uint64_t offset, uint64_t nbytes) noexcept {
    if (nbytes == 0u) return {};
    const uint64_t start = offset & ~(kNvmeKvPageAlign - 1ull);
    const uint64_t end_raw = (offset > UINT64_MAX - nbytes) ? UINT64_MAX : (offset + nbytes);
    const uint64_t end =
        (end_raw > UINT64_MAX - (kNvmeKvPageAlign - 1ull))
            ? (UINT64_MAX & ~(kNvmeKvPageAlign - 1ull))
            : ((end_raw + (kNvmeKvPageAlign - 1ull)) & ~(kNvmeKvPageAlign - 1ull));
    if (end <= start) return {};
    return NvmeAlignedRange{start, end - start};
}

struct NvmeWriteEvictAction {
    NvmeAlignedRange wait_range{};
    NvmeAlignedRange evict_range{};
};

// Rolling lagged page-cache eviction planner for Linux buffered spill writes.
// Each sequential write kicks async SYNC_FILE_RANGE_WRITE immediately; once the next write
// advances past the 1-write lag window, we wait for writeback on the newly closed prefix
// [evicted_prefix_end, floor_4k(prev_write_end)) and evict [0, floor_4k(prev_write_end)) via
// POSIX_FADV_DONTNEED so zero dirty or 4 KiB straddle pages leak.
// Non-sequential overwrites (offset < prev_write_end) flush and evict their covering 4 KiB range.
struct NvmeWriteEvictTracker {
    uint64_t prev_write_end{0};
    uint64_t evicted_prefix_end{0};

    void reset() noexcept {
        prev_write_end = 0u;
        evicted_prefix_end = 0u;
    }

    NvmeWriteEvictAction on_write(uint64_t offset, uint64_t nbytes) noexcept {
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
        const uint64_t aligned_prev_end = prev_write_end & ~(kNvmeKvPageAlign - 1ull);
        if (aligned_prev_end > evicted_prefix_end) {
            act.wait_range = NvmeAlignedRange{evicted_prefix_end, aligned_prev_end - evicted_prefix_end};
            act.evict_range = NvmeAlignedRange{0u, aligned_prev_end};
            evicted_prefix_end = aligned_prev_end;
        }
        prev_write_end = write_end;
        return act;
    }
};

// Dynamic host-RAM KV page cap for 32 GB / 64 GB hosts before NVMe spill activates.
// - On 32 GB hosts running a ~23 GiB compact expert arena (~5 GiB MemAvailable post-init):
//   (5 GiB - 4 GiB) / 4.125 MiB ~= 248 pages (~248K tokens).
// - On 64 GB hosts (~30+ GiB MemAvailable post-init): saturates at max_pages (0 NVMe spill).
// - When MemAvailable is unreadable (0): conservative fallback (~240 pages).
inline uint32_t compute_nvme_kv_ram_cap_pages(
    uint32_t max_pages,
    uint64_t page_bytes,
    uint64_t mem_avail_bytes,
    uint64_t reserve_bytes = kNvmeKvAutoRamReserveBytes,
    uint32_t min_cap_pages = kNvmeKvMinAutoRamCapPages,
    uint32_t fallback_pages = kNvmeKvDefaultAutoRamCapPages) noexcept {
    if (max_pages == 0u || page_bytes == 0u) return 0u;
    const uint32_t clamped_min = std::min<uint32_t>(max_pages, min_cap_pages);
    if (mem_avail_bytes == 0u) return std::min<uint32_t>(max_pages, fallback_pages);
    if (mem_avail_bytes <= reserve_bytes) return clamped_min;
    const uint64_t surplus = mem_avail_bytes - reserve_bytes;
    const uint64_t pages = surplus / page_bytes;
    return static_cast<uint32_t>(
        std::clamp<uint64_t>(pages, static_cast<uint64_t>(clamped_min), static_cast<uint64_t>(max_pages)));
}

// Compute target NVMe staging slot pool size shared across all attention layers.
// Prevents cross-layer LRU thrashing when `n_needed * num_layers` exceeds one 64-slot chunk
// while capping proactive growth at 25% of host MemAvailable above (min_free_ram_bytes + 512 MiB).
inline uint32_t compute_nvme_stage_target_slots(
    uint32_t n_needed,
    uint32_t nvme_spilled_pages,
    uint32_t current_slots,
    uint64_t layer_stride,
    uint64_t mem_avail_bytes,
    uint32_t num_layers,
    uint32_t chunk_slots = kNvmeKvStageChunkSlots,
    uint32_t max_proactive_slots = kNvmeKvMaxProactiveStageSlots,
    uint64_t min_free_ram_bytes = kNvmeKvMinFreeRamBytes) noexcept {
    if (n_needed == 0u || chunk_slots == 0u || num_layers == 0u) return current_slots;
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
    const uint64_t cross_layer_slots = effective_pages * static_cast<uint64_t>(num_layers);
    const uint32_t proactive_want =
        std::min<uint32_t>(ceil_chunks(cross_layer_slots), max_proactive_slots);

    uint32_t allowed = std::max<uint32_t>(current_slots, mandatory);
    if (proactive_want > allowed && layer_stride > 0u) {
        const uint64_t chunk_total_slots =
            static_cast<uint64_t>(num_layers - 1u) + static_cast<uint64_t>(chunk_slots);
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

struct NvmeReadSlice {
    uint64_t file_off{0};
    void* dst_ptr{nullptr};
    uint64_t nbytes{0};
};

struct NvmeStageSlot {
    uint8_t* host_ptr{nullptr};       // chunk.host_ptr + ((num_layers - 1) + local_idx) * layer_stride
    uint8_t* chunk_dev_base{nullptr};
    uint32_t local_idx{0};
    int32_t page_id{-1};
    int32_t layer_idx{-1};
    uint64_t last_used{0};
    uint64_t pinned_gen{0};
};

struct NvmePendingStageRead {
    int32_t victim_idx{-1};
    uint32_t pid{0};
    uint64_t file_off{0};
    void* dst_ptr{nullptr};
};

inline int32_t nvme_slot_from_array(const void* ctx, uint32_t pid) noexcept {
    return static_cast<const int32_t*>(ctx)[pid];
}

// Phase A of 3-phase atomic NVMe staging:
// Select distinct unpinned victim slots for `miss_pages[0..n_miss-1]`, detach ONLY their old
// mappings, reserve them with `stage_gen`, and populate `out_pending[0..n_miss-1]`.
// New mappings are NOT published until Phase B reads succeed and Phase C commits.
inline uint32_t nvme_stage_phase_a_reserve(
    const uint32_t* miss_pages,
    uint32_t n_miss,
    uint32_t layer_idx,
    uint32_t num_layers,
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
                static_cast<size_t>(sl.page_id) * num_layers + static_cast<size_t>(sl.layer_idx);
            page_layer_to_slot[old_key] = -1;
            if (sl.layer_idx == static_cast<int32_t>(layer_idx) &&
                static_cast<uint32_t>(sl.page_id) < allocated_kv_pages &&
                get_nvme_slot(slot_ctx, static_cast<uint32_t>(sl.page_id)) >= 0) {
                h_kv_page_ptrs[sl.page_id] = nullptr;
            }
            sl.page_id = -1;
            sl.layer_idx = -1;
        }
        sl.pinned_gen = stage_gen;
        const int32_t nvme_slot = get_nvme_slot(slot_ctx, pid);
        EXTENSA_ASSERT(nvme_slot >= 0);
        out_pending[n_read_miss++] = NvmePendingStageRead{
            victim_idx,
            pid,
            static_cast<uint64_t>(nvme_slot) * page_bytes + static_cast<uint64_t>(layer_idx) * layer_stride,
            sl.host_ptr,
        };
    }
    return n_read_miss;
}

// Phase B rollback: release slot reservations after an I/O failure.
inline void nvme_stage_phase_b_rollback(const NvmePendingStageRead* pending,
                                        uint32_t n_read_miss,
                                        std::vector<NvmeStageSlot>& stage_slots) noexcept {
    for (uint32_t i = 0u; i < n_read_miss; ++i) {
        auto& sl = stage_slots[static_cast<size_t>(pending[i].victim_idx)];
        sl.page_id = -1;
        sl.layer_idx = -1;
        sl.pinned_gen = 0u;
    }
}

// Phase C atomic commit: publish verified staging slots and shifted device page base pointers.
inline void nvme_stage_phase_c_commit(const NvmePendingStageRead* pending,
                                      uint32_t n_read_miss,
                                      uint32_t layer_idx,
                                      uint32_t num_layers,
                                      uint64_t layer_stride,
                                      uint64_t stage_gen,
                                      uint64_t& lru_tick,
                                      uint64_t& nvme_kv_page_reads,
                                      std::vector<NvmeStageSlot>& stage_slots,
                                      std::vector<int32_t>& page_layer_to_slot,
                                      uint8_t** h_kv_page_ptrs) noexcept {
    const uint32_t pad_layers = num_layers - 1u;
    for (uint32_t i = 0u; i < n_read_miss; ++i) {
        const auto& pr = pending[i];
        auto& sl = stage_slots[static_cast<size_t>(pr.victim_idx)];
        sl.page_id = static_cast<int32_t>(pr.pid);
        sl.layer_idx = static_cast<int32_t>(layer_idx);
        sl.pinned_gen = stage_gen;
        sl.last_used = ++lru_tick;
        page_layer_to_slot[static_cast<size_t>(pr.pid) * num_layers + layer_idx] = pr.victim_idx;
        h_kv_page_ptrs[pr.pid] =
            sl.chunk_dev_base + static_cast<size_t>(pad_layers + sl.local_idx - layer_idx) * layer_stride;
        ++nvme_kv_page_reads;
    }
}

// Resolve NVMe KV spill directory: explicit_dir -> EXTENSA_KV_SPILL_DIR -> fallback_dir ->
// $XDG_CACHE_HOME/extensa/kv-spill -> temp directory.
std::string resolve_nvme_kv_spill_dir(const std::string& explicit_dir = {},
                                      const std::string& fallback_dir = {});

#ifdef __linux__
// Low-level Linux io_uring (COOP_TASKRUN) + pread/O_DIRECT helpers shared by NvmeLinuxBatchReader
// and Qwen4's legacy adapter.
void nvme_linux_ring_close(::io_uring*& ring, bool& ring_failed) noexcept;
bool nvme_linux_ring_ensure(::io_uring*& ring, bool& ring_failed) noexcept;
bool nvme_linux_pread_exact(int fd,
                            uint64_t offset,
                            void* dst,
                            uint64_t nbytes,
                            bool evict_page_cache,
                            bool direct_io,
                            std::string& err);
bool nvme_linux_read_batch(::io_uring*& ring,
                           bool& ring_failed,
                           bool* drain_failed,
                           uint32_t timeout_ms,
                           uint64_t& uring_batches,
                           uint64_t& pread_fallbacks,
                           int fd,
                           const NvmeReadSlice* slices,
                           uint32_t count,
                           bool evict_page_cache,
                           bool direct_io,
                           std::string& err);

// Lazy-initialized QD=64 Linux io_uring batch reader operating directly on an unlinked spill fd.
// Uses IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG (never DEFER_TASKRUN) + IOSQE_ASYNC,
// with zero-UAF uring_cancel_and_drain() on submit error, hard error, and -ETIME timeout.
class NvmeLinuxBatchReader {
public:
    NvmeLinuxBatchReader() = default;
    ~NvmeLinuxBatchReader() { close(); }

    NvmeLinuxBatchReader(const NvmeLinuxBatchReader&) = delete;
    NvmeLinuxBatchReader& operator=(const NvmeLinuxBatchReader&) = delete;

    void close() noexcept;
    void force_pread_fallback_for_test(bool force) noexcept {
        if (force) close();
        ring_failed_ = force;
    }
    void set_timeout_ms_for_test(uint32_t ms) noexcept { timeout_ms_ = ms; }
    bool ring_active() const noexcept { return ring_ != nullptr; }
    bool ring_failed() const noexcept { return ring_failed_; }
    bool drain_failed() const noexcept { return drain_failed_; }
    uint64_t uring_batches() const noexcept { return uring_batches_; }
    uint64_t pread_fallbacks() const noexcept { return pread_fallbacks_; }

    bool read_single_pread(int fd,
                           uint64_t offset,
                           void* dst,
                           uint64_t nbytes,
                           bool evict_page_cache,
                           std::string& err,
                           bool direct_io = false) const;
    bool read_batch(int fd,
                    const NvmeReadSlice* slices,
                    uint32_t count,
                    bool evict_page_cache,
                    std::string& err,
                    bool direct_io = false);

private:
    ::io_uring* ring_{nullptr};
    bool ring_failed_{false};
    bool drain_failed_{false};
    uint32_t timeout_ms_{30000u};
    uint64_t uring_batches_{0};
    uint64_t pread_fallbacks_{0};
};
#endif

#ifdef _WIN32
// Low-level Windows asynchronous overlapped spill file helpers (NO FILE_ATTRIBUTE_TEMPORARY).
bool nvme_win32_open_spill_file(const std::string& path, void*& out_handle, std::string& err);
void nvme_win32_close_spill_file(void*& handle) noexcept;
bool nvme_win32_write_overlapped(void* handle, uint64_t offset, const void* src, uint64_t nbytes, std::string& err);
bool nvme_win32_read_overlapped(void* handle, uint64_t offset, void* dst, uint64_t nbytes, std::string& err);
bool nvme_win32_read_batch_overlapped(void* handle, const NvmeReadSlice* slices, uint32_t count, std::string& err);
#endif

struct NvmeSpillFileOptions {
    std::string dir;
    std::string fallback_dir;
    uint64_t min_free_disk_bytes{kNvmeKvMinFreeDiskBytes};
    uint64_t initial_headroom_bytes{0};
    bool prefer_direct_io{true};
};

// Cross-platform unlinked NVMe cold-KV spill file (Linux O_DIRECT+io_uring, Windows overlapped
// CreateFileA without FILE_ATTRIBUTE_TEMPORARY, POSIX pread/pwrite fallback).
class NvmeKvSpillFile {
public:
    NvmeKvSpillFile() = default;
    ~NvmeKvSpillFile() { close(); }

    NvmeKvSpillFile(const NvmeKvSpillFile&) = delete;
    NvmeKvSpillFile& operator=(const NvmeKvSpillFile&) = delete;

    bool open(const NvmeSpillFileOptions& opts, std::string& err);
    void close() noexcept;

    bool is_open() const noexcept {
#ifdef _WIN32
        return handle_ != nullptr;
#else
        return fd_ >= 0;
#endif
    }
    bool direct_io() const noexcept { return direct_io_; }
    bool drain_failed() const noexcept {
#ifdef __linux__
        return linux_reader_.drain_failed();
#else
        return false;
#endif
    }
    const std::string& dir() const noexcept { return dir_; }

    bool check_disk_headroom(uint64_t extra_bytes, std::string& err) const;
    bool write_bytes(uint64_t offset, const void* src, uint64_t nbytes, std::string& err);
    bool read_bytes(uint64_t offset, void* dst, uint64_t nbytes, std::string& err);
    bool read_batch(const NvmeReadSlice* slices, uint32_t count, std::string& err);

#ifdef __linux__
    NvmeLinuxBatchReader& linux_reader() noexcept { return linux_reader_; }
    const NvmeLinuxBatchReader& linux_reader() const noexcept { return linux_reader_; }
    int native_fd() const noexcept { return fd_; }
#endif

private:
#ifdef __linux__
    bool disable_direct_io_fallback() noexcept;
    bool ensure_direct_bounce(std::string& err);
#endif

    std::string dir_;
    uint64_t min_free_disk_bytes_{kNvmeKvMinFreeDiskBytes};
    bool direct_io_{false};
#ifdef _WIN32
    void* handle_{nullptr};
#else
    int fd_{-1};
#ifdef __linux__
    NvmeLinuxBatchReader linux_reader_;
    NvmeWriteEvictTracker write_evict_;
    uint8_t* direct_bounce_{nullptr};
    size_t direct_bounce_bytes_{0};
#endif
#endif
};

}  // namespace extensa
