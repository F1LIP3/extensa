#include "extensa/models/qwen4_moe/engine.hpp"
#include "engine_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/nvme_kv_spill.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <vector>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
static_assert(sizeof(off_t) >= 8, "64-bit off_t is required for >2 GiB NVMe spill files");
#endif

namespace extensa::models::qwen4_moe {

bool Qwen4Engine::open_nvme_spill_file(std::string& err) {
#ifdef _WIN32
    if (nvme_spill_handle_ != nullptr) return true;
#else
    if (nvme_spill_fd_ >= 0) return true;
#endif
    std::string dir;
    if (!shared_.cfg.kv_spill_dir.empty()) {
        dir = shared_.cfg.kv_spill_dir;
    } else if (disk_cache_.enabled() && !disk_cache_.cache_dir().empty()) {
        dir = disk_cache_.cache_dir();
    } else {
        const std::string pcd = default_prefix_cache_dir();
        if (!pcd.empty()) {
            dir = (std::filesystem::path(pcd).parent_path() / "kv-spill").string();
        } else {
            std::error_code ec;
#ifdef _WIN32
            dir = (std::filesystem::temp_directory_path(ec) / "extensa-kv-spill").string();
#else
            dir = (std::filesystem::temp_directory_path(ec) /
                   ("extensa-kv-spill-" + std::to_string(::geteuid()))).string();
#endif
        }
    }
    if (dir.empty()) {
        err = "cannot resolve NVMe KV spill directory";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        err = "cannot create NVMe KV spill directory '" + dir + "': " + ec.message();
        return false;
    }
#ifndef _WIN32
    {
        struct stat dst{};
        if (::lstat(dir.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode) || dst.st_uid != ::geteuid()) {
            err = "NVMe KV spill directory '" + dir + "' is not a directory owned by current user";
            return false;
        }
        (void) ::chmod(dir.c_str(), 0700);
    }
#endif
    uint64_t avail_disk = 0;
    if (query_free_disk_bytes_for_path(dir, avail_disk) &&
        avail_disk < kNvmeKvSpillMinFreeDiskBytes + kv_page_bytes()) {
        err = "insufficient free disk space for NVMe cold-KV spill (need >= 4 GiB headroom in " + dir + ")";
        return false;
    }

    static std::atomic<uint64_t> s_spill_seq{0};
    const uint64_t seq = ++s_spill_seq;
    const std::string fname =
        "extensa-kv-spill-" + std::to_string(compat::current_pid()) + "-" + std::to_string(seq) + ".tmp";
    const std::string path = (std::filesystem::path(dir) / fname).string();

#ifdef _WIN32
    if (!extensa::nvme_win32_open_spill_file(path, nvme_spill_handle_, err)) {
        return false;
    }
#else
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "cannot create NVMe KV spill file '" + path + "': " + std::strerror(errno);
        return false;
    }
    (void) ::unlink(path.c_str());  // Crash-safe: OS reclaims space automatically on close or process exit.
#ifdef __linux__
    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    if (nvme_linux_reader_.drain_failed()) {
        nvme_stage_quarantined_ = true;
    }
    nvme_linux_reader_.close();
    nvme_write_evict_.reset();
#endif
    nvme_spill_fd_ = fd;
#endif
    nvme_spill_dir_ = dir;
    return true;
}

void Qwen4Engine::close_nvme_spill_file() {
#ifdef _WIN32
    extensa::nvme_win32_close_spill_file(nvme_spill_handle_);
#else
#ifdef __linux__
    if (nvme_linux_reader_.drain_failed()) {
        nvme_stage_quarantined_ = true;
    }
    nvme_linux_reader_.close();
    nvme_write_evict_.reset();
#endif
    if (nvme_spill_fd_ >= 0) {
        ::close(nvme_spill_fd_);
        nvme_spill_fd_ = -1;
    }
#endif
    nvme_spill_dir_.clear();
    if (nvme_stage_quarantined_) {
        // Quarantine affected staging buffers without freeing or recycling them so any
        // lingering kernel io-wq worker can never write into freed or reused memory.
        release_nvme_stage_chunks();
    }
}

#ifdef __linux__
void NvmeLinuxBatchReader::close() {
    extensa::nvme_linux_ring_close(ring_, ring_failed_);
}

bool NvmeLinuxBatchReader::ensure_ring() {
    return extensa::nvme_linux_ring_ensure(ring_, ring_failed_);
}

bool NvmeLinuxBatchReader::read_single_pread(int fd, uint64_t offset, void* dst, uint64_t nbytes,
                                             bool evict_page_cache, std::string& err) const {
    return extensa::nvme_linux_pread_exact(fd, offset, dst, nbytes, evict_page_cache,
                                           /*direct_io=*/false, err);
}

bool NvmeLinuxBatchReader::read_batch(int fd, const NvmeReadSlice* slices, uint32_t count,
                                      bool evict_page_cache, std::string& err) {
    if (count == 0u) return true;
    extensa::NvmeReadSlice stack_buf[kNvmeSpillUringQd];
    std::vector<extensa::NvmeReadSlice> heap_buf;
    extensa::NvmeReadSlice* core_slices = stack_buf;
    if (count > kNvmeSpillUringQd) {
        heap_buf.resize(count);
        core_slices = heap_buf.data();
    }
    for (uint32_t i = 0u; i < count; ++i) {
        core_slices[i] = extensa::NvmeReadSlice{slices[i].file_off, slices[i].dst_ptr, slices[i].nbytes};
    }
    bool drain_failed = false;
    const bool ok = extensa::nvme_linux_read_batch(ring_, ring_failed_, &drain_failed, timeout_ms_, uring_batches_,
                                                   pread_fallbacks_, fd, core_slices, count, evict_page_cache,
                                                   /*direct_io=*/false, err);
    if (drain_failed) {
        ring_failed_ = true;
    }
    return ok;
}
#endif

bool Qwen4Engine::write_nvme_spill_bytes(uint64_t offset, const void* src, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
#ifdef _WIN32
    return extensa::nvme_win32_write_overlapped(nvme_spill_handle_, offset, src, nbytes, err);
#else
    if (nvme_spill_fd_ < 0) {
        err = "NVMe KV spill file not open";
        return false;
    }
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (offset > max_off || nbytes > max_off - offset) {
        err = "NVMe KV spill pwrite range overflows off_t";
        return false;
    }
    const auto* p = static_cast<const uint8_t*>(src);
    uint64_t done = 0u;
    while (done < nbytes) {
        const ssize_t w = ::pwrite(nvme_spill_fd_, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            err = std::string("NVMe KV spill pwrite failed: ") + std::strerror(w < 0 ? errno : EIO);
            return false;
        }
        done += static_cast<uint64_t>(w);
    }
#ifdef __linux__
    // Kick async NVMe writeback immediately and perform rolling lagged page-cache eviction so
    // cold spilled pages never accumulate in Linux page cache when host MemAvailable is tight.
    (void) ::sync_file_range(nvme_spill_fd_, static_cast<off_t>(offset), static_cast<off_t>(nbytes),
                             SYNC_FILE_RANGE_WRITE);
    const NvmeWriteEvictAction evict_act = nvme_write_evict_.on_write(offset, nbytes);
    if (!evict_act.wait_range.empty() &&
        evict_act.wait_range.offset <= max_off &&
        evict_act.wait_range.length <= max_off - evict_act.wait_range.offset &&
        evict_act.evict_range.offset <= max_off &&
        evict_act.evict_range.length <= max_off - evict_act.evict_range.offset) {
        (void) ::sync_file_range(nvme_spill_fd_,
                                 static_cast<off_t>(evict_act.wait_range.offset),
                                 static_cast<off_t>(evict_act.wait_range.length),
                                 SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
        (void) ::posix_fadvise(nvme_spill_fd_,
                               static_cast<off_t>(evict_act.evict_range.offset),
                               static_cast<off_t>(evict_act.evict_range.length),
                               POSIX_FADV_DONTNEED);
    }
#endif
    return true;
#endif
}

bool Qwen4Engine::read_nvme_spill_bytes(uint64_t offset, void* dst, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
#ifdef _WIN32
    return extensa::nvme_win32_read_overlapped(nvme_spill_handle_, offset, dst, nbytes, err);
#elif defined(__linux__)
    return nvme_linux_reader_.read_single_pread(nvme_spill_fd_, offset, dst, nbytes,
                                                /*evict_page_cache=*/true, err);
#else
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0u;
    if (nvme_spill_fd_ < 0) {
        err = "NVMe KV spill file not open";
        return false;
    }
    while (done < nbytes) {
        const ssize_t r = ::pread(nvme_spill_fd_, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            err = std::string("NVMe KV spill pread failed: ") + std::strerror(r < 0 ? errno : EIO);
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
    return true;
#endif
}

bool Qwen4Engine::alloc_nvme_stage_chunk(std::string& err) {
    using S = Qwen4A3BShape;
    const uint64_t layer_stride = kv_layer_stride();
    constexpr uint32_t kPadLayers = S::kNumQsaLayers - 1u;
    const uint64_t chunk_bytes = static_cast<uint64_t>(kPadLayers + kNvmeStageChunkSlots) * layer_stride;
    void* hp = nullptr;
    void* dp = nullptr;
    if (!alloc_kv_pinned_mapped(hp, dp, chunk_bytes, err)) return false;
    auto* h_base = static_cast<uint8_t*>(hp);
    auto* d_base = static_cast<uint8_t*>(dp);
    nvme_stage_chunks_.push_back(NvmeStageChunk{hp, d_base, layer_stride});
    nvme_stage_slots_.reserve(nvme_stage_slots_.size() + kNvmeStageChunkSlots);
    for (uint32_t i = 0u; i < kNvmeStageChunkSlots; ++i) {
        NvmeStageSlot sl;
        sl.host_ptr = h_base + static_cast<size_t>(kPadLayers + i) * layer_stride;
        sl.chunk_dev_base = d_base;
        sl.local_idx = i;
        nvme_stage_slots_.push_back(sl);
    }
    return true;
}

void Qwen4Engine::release_nvme_stage_chunks() {
#if !defined(_WIN32) && defined(__linux__)
    if (nvme_linux_reader_.drain_failed()) {
        nvme_stage_quarantined_ = true;
    }
#endif
    if (!nvme_stage_quarantined_) {
        for (auto& ch : nvme_stage_chunks_) {
            if (ch.host_ptr) {
                cuda_free_pinned_small(ch.host_ptr);
                ch.host_ptr = nullptr;
            }
        }
    }
    nvme_stage_chunks_.clear();
    nvme_stage_slots_.clear();
    std::fill(nvme_page_layer_to_slot_.begin(), nvme_page_layer_to_slot_.end(), -1);
    nvme_lru_tick_ = 0;
    nvme_stage_gen_ = 0;
    nvme_stage_quarantined_ = false;
}

bool Qwen4Engine::stage_nvme_kv_pages(uint32_t qsa_layer,
                                      const int32_t* d_cells,
                                      uint32_t count,
                                      bool /*compact_blocks*/,
                                      uint32_t max_token_pos,
                                      std::string& err) {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    if (seq_.nvme_spilled_pages == 0u) return true;
    EXTENSA_ASSERT(qsa_layer < S::kNumQsaLayers);
    if (nvme_stage_quarantined_) {
        err = "Qwen4Engine::stage_nvme_kv_pages: NVMe staging pool quarantined after io_uring drain failure; reset() required";
        return false;
    }

    uint64_t needed_mask[16]{};
    if (d_cells != nullptr && count > 0u) {
        if (h_nvme_cells_buf_.size() < count) h_nvme_cells_buf_.resize(count);
        if (!cuda_copy_d2h_async(h_nvme_cells_buf_.data(), d_cells,
                                 static_cast<uint64_t>(count) * sizeof(int32_t), dev_.stream, err)) {
            return false;
        }
        if (!cuda_stream_sync(dev_.stream, err)) return false;
        for (uint32_t i = 0u; i < count; ++i) {
            const int32_t cell = h_nvme_cells_buf_[i];
            if (cell < 0) continue;
            const uint32_t tok = static_cast<uint32_t>(cell);
            if (tok > max_token_pos) continue;
            const uint32_t pid = tok >> KV::kPageShift;
            if (pid < seq_.allocated_kv_pages) {
                needed_mask[pid >> 6] |= (1ull << (pid & 63u));
            }
        }
        // Always include the causal tail page in case sparse attention attends directly to trailing tokens.
        const uint32_t tail_pid = max_token_pos >> KV::kPageShift;
        if (tail_pid < seq_.allocated_kv_pages) {
            needed_mask[tail_pid >> 6] |= (1ull << (tail_pid & 63u));
        }
    } else {
        if (!cuda_stream_sync(dev_.stream, err)) return false;
        const uint32_t max_pid = std::min<uint32_t>(seq_.allocated_kv_pages, (max_token_pos >> KV::kPageShift) + 1u);
        for (uint32_t pid = 0u; pid < max_pid; ++pid) {
            needed_mask[pid >> 6] |= (1ull << (pid & 63u));
        }
    }

    uint32_t needed_pages[kMaxKvPages];
    uint32_t n_needed = 0u;
    for (uint32_t w = 0u; w < 16u; ++w) {
        uint64_t m = needed_mask[w] & nvme_page_mask_[w];
        while (m != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
            const uint32_t pid = (w << 6) + bit;
            if (pid < seq_.allocated_kv_pages) {
                needed_pages[n_needed++] = pid;
            }
            m &= (m - 1ull);
        }
    }
    if (n_needed == 0u) return true;

    const auto t_stage0 = std::chrono::steady_clock::now();
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    constexpr uint32_t kPadLayers = S::kNumQsaLayers - 1u;
    const size_t map_size = static_cast<size_t>(seq_.max_kv_pages) * S::kNumQsaLayers;
    if (nvme_page_layer_to_slot_.size() != map_size) {
        nvme_page_layer_to_slot_.assign(map_size, -1);
    }

    ++nvme_stage_gen_;
    uint32_t miss_pages[kMaxKvPages];
    uint32_t n_miss = 0u;
    for (uint32_t i = 0u; i < n_needed; ++i) {
        const uint32_t pid = needed_pages[i];
        const size_t key = static_cast<size_t>(pid) * S::kNumQsaLayers + qsa_layer;
        const int32_t s_idx = nvme_page_layer_to_slot_[key];
        if (s_idx >= 0) {
            auto& sl = nvme_stage_slots_[static_cast<size_t>(s_idx)];
            sl.pinned_gen = nvme_stage_gen_;
            sl.last_used = ++nvme_lru_tick_;
            seq_.h_kv_page_ptrs[pid] =
                sl.chunk_dev_base + static_cast<size_t>(kPadLayers + sl.local_idx - qsa_layer) * layer_stride;
        } else {
            miss_pages[n_miss++] = pid;
        }
    }
    ++stats_.nvme_kv_stage_calls;
    stats_.nvme_kv_stage_hits += static_cast<uint64_t>(n_needed - n_miss);

    // Mandatory correctness floor: a single layer must always fit all `n_needed` pages simultaneously.
    while (nvme_stage_slots_.size() < n_needed) {
        if (!alloc_nvme_stage_chunk(err)) return false;
    }

    // Proactive cross-layer pool growth (fixes the 64-slot cross-layer LRU thrash across 10 QSA layers).
    const uint64_t desired_cross_layer =
        static_cast<uint64_t>(std::min<uint32_t>(n_needed, seq_.nvme_spilled_pages)) * S::kNumQsaLayers;
    const uint32_t proactive_ceiling = static_cast<uint32_t>(
        std::min<uint64_t>(desired_cross_layer, kMaxProactiveNvmeStageSlots));
    if (nvme_stage_slots_.size() < proactive_ceiling) {
        const uint64_t mem_avail = query_host_mem_available();
        const uint32_t target_slots = compute_nvme_stage_target_slots(
            n_needed, seq_.nvme_spilled_pages, static_cast<uint32_t>(nvme_stage_slots_.size()),
            layer_stride, mem_avail, S::kNumQsaLayers, kNvmeStageChunkSlots,
            kMaxProactiveNvmeStageSlots, kNvmeKvSpillMinFreeRamBytes);
        while (nvme_stage_slots_.size() < target_slots) {
            std::string grow_err;
            if (!alloc_nvme_stage_chunk(grow_err)) break;
        }
    }

    if (n_miss > 0u) {
        // Phase A: reserve distinct victim stage slots and evict their OLD mappings only.
        auto get_slot_fn = [](const void* ctx, uint32_t pid) -> int32_t {
            return static_cast<const KvPageMeta*>(ctx)[pid].nvme_slot;
        };
        NvmePendingStageRead pending[kMaxKvPages];
        const uint32_t n_read_miss = nvme_stage_phase_a_reserve(
            miss_pages, n_miss, qsa_layer, S::kNumQsaLayers, page_bytes, layer_stride,
            nvme_stage_gen_, seq_.allocated_kv_pages, seq_.kv_pages.data(), +get_slot_fn,
            nvme_stage_slots_, nvme_page_layer_to_slot_, seq_.h_kv_page_ptrs, pending);

        // Phase B: read all missed layer slices directly into pinned-mapped staging buffers.
#if defined(_WIN32)
        std::vector<extensa::NvmeReadSlice> win_slices(n_read_miss);
        for (uint32_t i = 0u; i < n_read_miss; ++i) {
            win_slices[i] = extensa::NvmeReadSlice{pending[i].file_off, pending[i].dst_ptr, layer_stride};
        }
        if (!extensa::nvme_win32_read_batch_overlapped(nvme_spill_handle_, win_slices.data(), n_read_miss, err)) {
            nvme_stage_phase_b_rollback(pending, n_read_miss, nvme_stage_slots_);
            return false;
        }
#elif defined(__linux__)
        for (uint32_t base = 0u; base < n_read_miss; base += kNvmeSpillUringQd) {
            const uint32_t cnt = std::min<uint32_t>(kNvmeSpillUringQd, n_read_miss - base);
            extensa::NvmeReadSlice slices[kNvmeSpillUringQd];
            for (uint32_t i = 0u; i < cnt; ++i) {
                slices[i] = extensa::NvmeReadSlice{pending[base + i].file_off, pending[base + i].dst_ptr, layer_stride};
            }
            if (!nvme_linux_reader_.read_batch(nvme_spill_fd_, slices, cnt,
                                               /*evict_page_cache=*/true, err)) {
                nvme_stage_phase_b_rollback(pending, n_read_miss, nvme_stage_slots_);
                if (nvme_linux_reader_.drain_failed()) {
                    nvme_stage_quarantined_ = true;
                }
                // Push any Phase-A victim nullifications in h_kv_page_ptrs to d_kv_page_ptrs so
                // the GPU never holds a stale pointer to an evicted/partially overwritten slot.
                std::string sync_err;
                if (cuda_copy_h2d_async(seq_.d_kv_page_ptrs, seq_.h_kv_page_ptrs,
                                        static_cast<uint64_t>(seq_.allocated_kv_pages) * sizeof(uint8_t*),
                                        dev_.stream, sync_err)) {
                    (void) cuda_stream_sync(dev_.stream, sync_err);
                }
                return false;
            }
        }
#else
        for (uint32_t i = 0u; i < n_read_miss; ++i) {
            if (!read_nvme_spill_bytes(pending[i].file_off, pending[i].dst_ptr, layer_stride, err)) {
                nvme_stage_phase_b_rollback(pending, n_read_miss, nvme_stage_slots_);
                return false;
            }
        }
#endif

        // Phase C: publish verified staging slots only after every read in the staging call succeeded.
        nvme_stage_phase_c_commit(pending, n_read_miss, qsa_layer, S::kNumQsaLayers, layer_stride,
                                  nvme_stage_gen_, nvme_lru_tick_, stats_.nvme_kv_page_reads,
                                  nvme_stage_slots_, nvme_page_layer_to_slot_, seq_.h_kv_page_ptrs);
    }

    const bool ok = cuda_copy_h2d_async(seq_.d_kv_page_ptrs, seq_.h_kv_page_ptrs,
                                        static_cast<uint64_t>(seq_.allocated_kv_pages) * sizeof(uint8_t*),
                                        dev_.stream, err);
    stats_.nvme_kv_stage_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stage0).count();
    return ok;
}

bool Qwen4Engine::read_live_kv_page(uint32_t page_idx, uint8_t* dst, std::string& err) {
    using S = Qwen4A3BShape;
    EXTENSA_ASSERT(page_idx < seq_.allocated_kv_pages);
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    const auto& pm = seq_.kv_pages[page_idx];
    if (pm.in_vram) {
        if (!cuda_copy_d2h_async(dst, pm.dev_ptr, page_bytes, dev_.stream, err)) return false;
        return cuda_stream_sync(dev_.stream, err);
    }
    if (pm.host_ptr != nullptr) {
        std::memcpy(dst, pm.host_ptr, static_cast<size_t>(page_bytes));
    } else if (pm.nvme_slot >= 0) {
        if (!read_nvme_spill_bytes(static_cast<uint64_t>(pm.nvme_slot) * page_bytes, dst, page_bytes, err)) {
            return false;
        }
    } else {
        err = "live KV page has no backing storage";
        return false;
    }
    if (pm.idx_vram_ptr != nullptr) {
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            const uint8_t* src_idx = pm.idx_vram_ptr + static_cast<size_t>(ql) * idx_layer_stride;
            uint8_t* dst_idx = dst + static_cast<size_t>(ql) * layer_stride + idx_pool_off;
            if (!cuda_copy_d2h_async(dst_idx, src_idx, idx_layer_stride, dev_.stream, err)) return false;
        }
        return cuda_stream_sync(dev_.stream, err);
    }
    if (pm.idx_host_ptr != nullptr) {
        const auto* idx_src = static_cast<const uint8_t*>(pm.idx_host_ptr);
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            std::memcpy(dst + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                        idx_src + static_cast<size_t>(ql) * idx_layer_stride,
                        static_cast<size_t>(idx_layer_stride));
        }
    }
    return true;
}

bool Qwen4Engine::write_live_kv_page(uint32_t page_idx, const uint8_t* src, std::string& err) {
    using S = Qwen4A3BShape;
    EXTENSA_ASSERT(page_idx < seq_.allocated_kv_pages);
    const uint64_t page_bytes = kv_page_bytes();
    const uint64_t layer_stride = kv_layer_stride();
    const uint64_t idx_pool_off = kv_idx_pool_off();
    const uint64_t idx_layer_stride = kv_idx_layer_stride();
    const auto& pm = seq_.kv_pages[page_idx];
    if (pm.in_vram) {
        if (!cuda_copy_h2d_async(pm.dev_ptr, src, page_bytes, dev_.stream, err)) return false;
        return cuda_stream_sync(dev_.stream, err);
    }
    if (pm.host_ptr != nullptr) {
        std::memcpy(pm.host_ptr, src, static_cast<size_t>(page_bytes));
    } else if (pm.nvme_slot >= 0) {
        if (!nvme_spill_dir_.empty()) {
            uint64_t avail_disk = 0;
            if (query_free_disk_bytes_for_path(nvme_spill_dir_, avail_disk) &&
                avail_disk < kNvmeKvSpillMinFreeDiskBytes + page_bytes) {
                err = "insufficient free disk space for NVMe cold-KV write (< 4 GiB headroom in " + nvme_spill_dir_ + ")";
                return false;
            }
        }
        if (!write_nvme_spill_bytes(static_cast<uint64_t>(pm.nvme_slot) * page_bytes, src, page_bytes, err)) {
            return false;
        }
        // Invalidate any cached staging slots for this page.
        if (nvme_page_layer_to_slot_.size() == static_cast<size_t>(seq_.max_kv_pages) * S::kNumQsaLayers) {
            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                const size_t key = static_cast<size_t>(page_idx) * S::kNumQsaLayers + ql;
                const int32_t s = nvme_page_layer_to_slot_[key];
                if (s >= 0) {
                    nvme_stage_slots_[static_cast<size_t>(s)].page_id = -1;
                    nvme_stage_slots_[static_cast<size_t>(s)].qsa_layer = -1;
                    nvme_page_layer_to_slot_[key] = -1;
                }
            }
        }
    } else {
        err = "live KV page has no backing storage";
        return false;
    }
    if (pm.idx_vram_ptr != nullptr) {
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            const uint8_t* src_idx = src + static_cast<size_t>(ql) * layer_stride + idx_pool_off;
            uint8_t* dst_idx = pm.idx_vram_ptr + static_cast<size_t>(ql) * idx_layer_stride;
            if (!cuda_copy_h2d_async(dst_idx, src_idx, idx_layer_stride, dev_.stream, err)) return false;
        }
        return cuda_stream_sync(dev_.stream, err);
    }
    if (pm.idx_host_ptr != nullptr) {
        auto* idx_dst = static_cast<uint8_t*>(pm.idx_host_ptr);
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            std::memcpy(idx_dst + static_cast<size_t>(ql) * idx_layer_stride,
                        src + static_cast<size_t>(ql) * layer_stride + idx_pool_off,
                        static_cast<size_t>(idx_layer_stride));
        }
    }
    return true;
}

}  // namespace extensa::models::qwen4_moe
