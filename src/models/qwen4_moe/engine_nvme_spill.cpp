#include "extensa/models/qwen4_moe/engine.hpp"
#include "engine_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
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
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#ifdef __linux__
#include <liburing.h>
#endif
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
        err = "cannot resolve NVMe KV spill directory (set EXTENSA_KV_SPILL_DIR)";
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
    // True asynchronous handle (previous code passed OVERLAPPED on a synchronous handle, serializing I/O).
    // Omit FILE_ATTRIBUTE_TEMPORARY (which instructs Windows Cache Manager to keep data pinned in RAM);
    // keep OS buffering + RANDOM_ACCESS rather than NO_BUFFERING because layer_stride and stage slot
    // addresses are not 4 KiB aligned.
    HANDLE h = ::CreateFileA(path.c_str(),
                             GENERIC_READ | GENERIC_WRITE,
                             0,
                             nullptr,
                             CREATE_NEW,
                             FILE_FLAG_DELETE_ON_CLOSE |
                                 FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                             nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot create NVMe KV spill file '" + path + "': " + compat::win32_error_string(::GetLastError());
        return false;
    }
    nvme_spill_handle_ = static_cast<void*>(h);
#else
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "cannot create NVMe KV spill file '" + path + "': " + std::strerror(errno);
        return false;
    }
    (void) ::unlink(path.c_str());  // Crash-safe: OS reclaims space automatically on close or process exit.
#ifdef __linux__
    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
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
    if (nvme_spill_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(nvme_spill_handle_));
        nvme_spill_handle_ = nullptr;
    }
#else
#ifdef __linux__
    nvme_linux_reader_.close();
    nvme_write_evict_.reset();
#endif
    if (nvme_spill_fd_ >= 0) {
        ::close(nvme_spill_fd_);
        nvme_spill_fd_ = -1;
    }
#endif
    nvme_spill_dir_.clear();
}

#ifdef __linux__
void NvmeLinuxBatchReader::close() {
    if (ring_ != nullptr) {
        io_uring_queue_exit(ring_);
        delete ring_;
        ring_ = nullptr;
    }
    ring_failed_ = false;
}

bool NvmeLinuxBatchReader::ensure_ring() {
    if (ring_ != nullptr) return true;
    if (ring_failed_) return false;
    auto* ring = new ::io_uring{};
    int rc = -1;
    {
        io_uring_params params{};
#if defined(IORING_SETUP_COOP_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG)
        params.flags = IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG;
#elif defined(IORING_SETUP_COOP_TASKRUN)
        params.flags = IORING_SETUP_COOP_TASKRUN;
#endif
        if (params.flags != 0u) {
            rc = io_uring_queue_init_params(kNvmeSpillUringQd, ring, &params);
        }
        if (rc < 0) {
            *ring = ::io_uring{};
            rc = io_uring_queue_init(kNvmeSpillUringQd, ring, 0);
        }
    }
    if (rc < 0) {
        delete ring;
        ring_failed_ = true;
        return false;
    }
    const uint32_t nw = std::clamp<uint32_t>(std::max<uint32_t>(1u, std::thread::hardware_concurrency()), 8u, 24u);
    unsigned iowq_vals[2] = {nw, 0u};
    (void) io_uring_register_iowq_max_workers(ring, iowq_vals);
    ring_ = ring;
    return true;
}

bool NvmeLinuxBatchReader::read_single_pread(int fd, uint64_t offset, void* dst, uint64_t nbytes,
                                             bool evict_page_cache, std::string& err) const {
    if (nbytes == 0u) return true;
    if (fd < 0) {
        err = "NVMe KV spill file not open";
        return false;
    }
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (offset > max_off || nbytes > max_off - offset) {
        err = "NVMe KV spill pread range overflows off_t";
        return false;
    }
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0u;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) {
            err = std::string("NVMe KV spill pread failed: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            err = "NVMe KV spill pread returned unexpected EOF (0 bytes)";
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
    if (evict_page_cache) {
        const NvmeAlignedRange r = nvme_align_covering_range(offset, nbytes);
        if (!r.empty() && r.offset <= max_off && r.length <= max_off - r.offset) {
            (void) ::posix_fadvise(fd, static_cast<off_t>(r.offset), static_cast<off_t>(r.length),
                                   POSIX_FADV_DONTNEED);
        }
    }
    return true;
}

bool NvmeLinuxBatchReader::read_batch(int fd, const NvmeReadSlice* slices, uint32_t count,
                                      bool evict_page_cache, std::string& err) {
    if (count == 0u) return true;
    if (fd < 0) {
        err = "NVMe KV spill file not open";
        return false;
    }
    if (count == 1u || !ensure_ring()) {
        if (count > 1u) ++pread_fallbacks_;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!read_single_pread(fd, slices[i].file_off, slices[i].dst_ptr, slices[i].nbytes,
                                   evict_page_cache, err)) {
                return false;
            }
        }
        return true;
    }

    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    for (uint32_t base = 0u; base < count; base += kNvmeSpillUringQd) {
        const uint32_t cnt = std::min<uint32_t>(kNvmeSpillUringQd, count - base);
        if (cnt == 1u || ring_ == nullptr) {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const auto& s = slices[base + i];
                if (!read_single_pread(fd, s.file_off, s.dst_ptr, s.nbytes, evict_page_cache, err)) {
                    return false;
                }
            }
            continue;
        }

        uint8_t done[kNvmeSpillUringQd]{};
        uint8_t need_pread[kNvmeSpillUringQd]{};
        uint64_t short_done[kNvmeSpillUringQd]{};
        uint32_t queued = 0u;

        for (uint32_t i = 0u; i < cnt; ++i) {
            const auto& s = slices[base + i];
            if (s.nbytes == 0u) {
                done[i] = 1u;
                continue;
            }
            if (s.nbytes > UINT32_MAX) {
                done[i] = 1u;
                need_pread[i] = 1u;
                continue;
            }
            io_uring_sqe* sqe = io_uring_get_sqe(ring_);
            if (sqe == nullptr) {
                need_pread[i] = 1u;
                done[i] = 1u;
                continue;
            }
            io_uring_prep_read(sqe, fd, s.dst_ptr, static_cast<unsigned>(s.nbytes), s.file_off);
            sqe->flags |= IOSQE_ASYNC;
            io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(i));
            ++queued;
        }

        uint32_t submitted = 0u;
        bool submit_failed = false;
        while (submitted < queued) {
            const int rc = io_uring_submit(ring_);
            if (rc == -EINTR) continue;
            if (rc <= 0) {
                submit_failed = true;
                break;
            }
            submitted += static_cast<uint32_t>(rc);
        }
        if (submit_failed) {
            // Cancel and drain any already-submitted SQEs before tearing down the ring
            // or falling back to pread() into the same destination buffers.
            if (submitted > 0u) {
                uint8_t inflight[kNvmeSpillUringQd]{};
                for (uint32_t i = 0u; i < cnt; ++i) inflight[i] = done[i] ? 0u : 1u;
                const bool drained_ok = uring_cancel_and_drain(ring_, inflight, cnt, submitted,
                                                               static_cast<uint64_t>(kNvmeSpillUringQd));
                if (!drained_ok) {
                    close();
                    ring_failed_ = true;
                    err = "NVMe KV spill io_uring cancel_and_drain failed after submit error";
                    return false;
                }
            }
            close();
            ring_failed_ = true;
            ++pread_fallbacks_;
            for (uint32_t i = base; i < count; ++i) {
                if (!read_single_pread(fd, slices[i].file_off, slices[i].dst_ptr, slices[i].nbytes,
                                       evict_page_cache, err)) {
                    return false;
                }
            }
            return true;
        }

        uint32_t reaped = 0u;
        bool timed_out = false;
        bool hard_err = false;
        std::string batch_err;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_);
        while (reaped < submitted && !hard_err) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                timed_out = true;
                break;
            }
            const auto rem_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
            io_uring_cqe* cqe_ptr = nullptr;
            __kernel_timespec ts{};
            ts.tv_sec = static_cast<long long>(rem_ns / 1000000000ll);
            ts.tv_nsec = static_cast<long long>(rem_ns % 1000000000ll);
            const int wrc = io_uring_wait_cqe_timeout(ring_, &cqe_ptr, &ts);
            if (wrc == -EINTR) continue;
            if (wrc == -ETIME) {
                timed_out = true;
                break;
            }
            if (wrc < 0) {
                hard_err = true;
                if (batch_err.empty()) {
                    batch_err = std::string("NVMe KV spill io_uring_wait_cqe_timeout failed: ") +
                                std::strerror(-wrc);
                }
                break;
            }
            unsigned head = 0u;
            unsigned drained = 0u;
            io_uring_cqe* cqe = nullptr;
            io_uring_for_each_cqe(ring_, head, cqe) {
                const uint64_t idx = io_uring_cqe_get_data64(cqe);
                const int32_t res = cqe->res;
                ++drained;
#ifdef LIBURING_UDATA_TIMEOUT
                // Pre-5.11 kernels without IORING_FEAT_EXT_ARG emit internal timeout CQEs.
                if (idx == LIBURING_UDATA_TIMEOUT) continue;
#endif
                ++reaped;
                if (idx >= cnt) {
                    hard_err = true;
                    if (batch_err.empty()) {
                        batch_err = "NVMe KV spill io_uring out-of-range CQE user_data";
                    }
                    continue;
                }
                done[idx] = 1u;
                const uint64_t expected = slices[base + idx].nbytes;
                if (res == -EINTR || res == -EAGAIN) {
                    need_pread[idx] = 1u;
                } else if (res < 0) {
                    hard_err = true;
                    if (batch_err.empty()) {
                        batch_err = std::string("NVMe KV spill io_uring read failed: ") + std::strerror(-res);
                    }
                } else if (res == 0) {
                    hard_err = true;
                    if (batch_err.empty()) {
                        batch_err = "NVMe KV spill io_uring read returned unexpected EOF (0 bytes)";
                    }
                } else if (static_cast<uint64_t>(res) < expected) {
                    // Partial short read: complete remaining tail via pread after draining CQEs.
                    short_done[idx] = static_cast<uint64_t>(res);
                    need_pread[idx] = 1u;
                }
            }
            if (drained > 0u) {
                io_uring_cq_advance(ring_, drained);
            }
        }

        // Check hard_err BEFORE timed_out so a failed slice is never silently masked as success
        // by a subsequent timeout fallback on another slice.
        if (hard_err) {
            if (reaped < submitted || timed_out) {
                // Cancel and drain all remaining in-flight SQEs before tearing down the ring
                // so kernel io-wq can never write into caller staging buffers after return.
                uint8_t inflight[kNvmeSpillUringQd]{};
                for (uint32_t i = 0u; i < cnt; ++i) inflight[i] = done[i] ? 0u : 1u;
                const uint32_t rem = (reaped < submitted) ? (submitted - reaped) : 0u;
                (void) uring_cancel_and_drain(ring_, inflight, cnt, rem,
                                              static_cast<uint64_t>(kNvmeSpillUringQd));
                close();
                ring_failed_ = true;
            }
            err = batch_err.empty() ? "NVMe KV spill io_uring read failed" : batch_err;
            return false;
        }

        if (timed_out) {
            uint8_t inflight[kNvmeSpillUringQd]{};
            for (uint32_t i = 0u; i < cnt; ++i) inflight[i] = done[i] ? 0u : 1u;
            const uint32_t rem = (reaped < submitted) ? (submitted - reaped) : 0u;
            const bool drained_ok = uring_cancel_and_drain(ring_, inflight, cnt, rem,
                                                           static_cast<uint64_t>(kNvmeSpillUringQd));
            close();
            ring_failed_ = true;
            if (!drained_ok) {
                err = "NVMe KV spill io_uring cancel_and_drain failed after timeout";
                return false;
            }
            ++pread_fallbacks_;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const auto& s = slices[base + i];
                if (!done[i] || need_pread[i]) {
                    const uint64_t already = done[i] ? short_done[i] : 0u;
                    if (!read_single_pread(fd, s.file_off + already,
                                           static_cast<uint8_t*>(s.dst_ptr) + already,
                                           s.nbytes - already, /*evict_page_cache=*/false, err)) {
                        return false;
                    }
                }
                if (evict_page_cache) {
                    const NvmeAlignedRange r = nvme_align_covering_range(s.file_off, s.nbytes);
                    if (!r.empty() && r.offset <= max_off && r.length <= max_off - r.offset) {
                        (void) ::posix_fadvise(fd, static_cast<off_t>(r.offset),
                                               static_cast<off_t>(r.length), POSIX_FADV_DONTNEED);
                    }
                }
            }
            for (uint32_t i = base + cnt; i < count; ++i) {
                const auto& s = slices[i];
                if (!read_single_pread(fd, s.file_off, s.dst_ptr, s.nbytes, evict_page_cache, err)) {
                    return false;
                }
            }
            return true;
        }

        for (uint32_t i = 0u; i < cnt; ++i) {
            if (need_pread[i]) {
                const auto& s = slices[base + i];
                const uint64_t already = short_done[i];
                if (!read_single_pread(fd, s.file_off + already,
                                       static_cast<uint8_t*>(s.dst_ptr) + already,
                                       s.nbytes - already, /*evict_page_cache=*/false, err)) {
                    return false;
                }
            }
        }
        if (evict_page_cache) {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const auto& s = slices[base + i];
                const NvmeAlignedRange r = nvme_align_covering_range(s.file_off, s.nbytes);
                if (!r.empty() && r.offset <= max_off && r.length <= max_off - r.offset) {
                    (void) ::posix_fadvise(fd, static_cast<off_t>(r.offset),
                                           static_cast<off_t>(r.length), POSIX_FADV_DONTNEED);
                }
            }
        }
        if (queued > 0u) ++uring_batches_;
    }
    return true;
}
#endif

bool Qwen4Engine::write_nvme_spill_bytes(uint64_t offset, const void* src, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
    const auto* p = static_cast<const uint8_t*>(src);
    uint64_t done = 0u;
#ifdef _WIN32
    if (nvme_spill_handle_ == nullptr) {
        err = "NVMe KV spill file not open";
        return false;
    }
    HANDLE h = static_cast<HANDLE>(nvme_spill_handle_);
    HANDLE ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) {
        err = "NVMe KV spill CreateEvent failed: " + compat::win32_error_string(::GetLastError());
        return false;
    }
    bool ok = true;
    while (done < nbytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(nbytes - done, 1ull << 30));
        OVERLAPPED ov{};
        ov.hEvent = ev;
        const uint64_t cur_off = offset + done;
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        ::ResetEvent(ev);
        DWORD written = 0;
        const BOOL started = ::WriteFile(h, p + done, chunk, &written, &ov);
        if (!started) {
            const DWORD gle = ::GetLastError();
            if (gle != ERROR_IO_PENDING) {
                err = "NVMe KV spill WriteFile failed: " + compat::win32_error_string(gle);
                ok = false;
                break;
            }
        }
        DWORD transferred = 0;
        if (!::GetOverlappedResult(h, &ov, &transferred, TRUE)) {
            err = "NVMe KV spill WriteFile wait failed: " + compat::win32_error_string(::GetLastError());
            ok = false;
            break;
        }
        if (transferred == 0) {
            err = "NVMe KV spill WriteFile transferred 0 bytes";
            ok = false;
            break;
        }
        done += transferred;
    }
    ::CloseHandle(ev);
    if (!ok) return false;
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
#endif
    return true;
}

bool Qwen4Engine::read_nvme_spill_bytes(uint64_t offset, void* dst, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
#ifdef _WIN32
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0u;
    if (nvme_spill_handle_ == nullptr) {
        err = "NVMe KV spill file not open";
        return false;
    }
    HANDLE h = static_cast<HANDLE>(nvme_spill_handle_);
    HANDLE ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) {
        err = "NVMe KV spill CreateEvent failed: " + compat::win32_error_string(::GetLastError());
        return false;
    }
    bool ok = true;
    while (done < nbytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(nbytes - done, 1ull << 30));
        OVERLAPPED ov{};
        ov.hEvent = ev;
        const uint64_t cur_off = offset + done;
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        ::ResetEvent(ev);
        DWORD rd = 0;
        const BOOL started = ::ReadFile(h, p + done, chunk, &rd, &ov);
        if (!started) {
            const DWORD gle = ::GetLastError();
            if (gle != ERROR_IO_PENDING) {
                err = "NVMe KV spill ReadFile failed: " + compat::win32_error_string(gle);
                ok = false;
                break;
            }
        }
        DWORD transferred = 0;
        if (!::GetOverlappedResult(h, &ov, &transferred, TRUE)) {
            err = "NVMe KV spill ReadFile wait failed: " + compat::win32_error_string(::GetLastError());
            ok = false;
            break;
        }
        if (transferred == 0) {
            err = "NVMe KV spill ReadFile returned unexpected EOF (0 bytes)";
            ok = false;
            break;
        }
        done += transferred;
    }
    ::CloseHandle(ev);
    if (!ok) return false;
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
#endif
    return true;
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
    for (auto& ch : nvme_stage_chunks_) {
        if (ch.host_ptr) {
            cuda_free_pinned_small(ch.host_ptr);
            ch.host_ptr = nullptr;
        }
    }
    nvme_stage_chunks_.clear();
    nvme_stage_slots_.clear();
    std::fill(nvme_page_layer_to_slot_.begin(), nvme_page_layer_to_slot_.end(), -1);
    nvme_lru_tick_ = 0;
    nvme_stage_gen_ = 0;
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
    // Only queries host MemAvailable when current pool is below the bounded cross-layer working set,
    // so steady-state tokens pay zero /proc/meminfo overhead; extra growth is soft/best-effort.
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
        // Do NOT publish new page_id / reverse-map / h_kv_page_ptrs_ until Phase B reads are verified,
        // so a failed or partial batch never turns uninitialized staging memory into a valid cache hit.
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
        HANDLE hfile = static_cast<HANDLE>(nvme_spill_handle_);
        if (hfile == nullptr) {
            nvme_stage_phase_b_rollback(pending, n_read_miss, nvme_stage_slots_);
            err = "NVMe KV spill file not open";
            return false;
        }
        constexpr uint32_t kBatch = 32u;
        const uint32_t ev_need = std::min<uint32_t>(kBatch, n_read_miss);
        HANDLE evs[kBatch]{};
        uint32_t ev_created = 0u;
        for (uint32_t i = 0u; i < ev_need; ++i) {
            evs[i] = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (evs[i] == nullptr) break;
            ++ev_created;
        }
        if (ev_created != ev_need) {
            const DWORD ev_err = ::GetLastError();
            for (uint32_t i = 0u; i < ev_created; ++i) ::CloseHandle(evs[i]);
            nvme_stage_phase_b_rollback(pending, n_read_miss, nvme_stage_slots_);
            err = "NVMe KV spill batch CreateEvent failed: " + compat::win32_error_string(ev_err);
            return false;
        }
        bool all_ok = true;
        std::string batch_err;
        for (uint32_t base = 0u; base < n_read_miss && all_ok; base += kBatch) {
            const uint32_t cnt = std::min<uint32_t>(kBatch, n_read_miss - base);
            OVERLAPPED ovs[kBatch]{};
            uint32_t started_cnt = 0u;
            for (uint32_t i = 0u; i < cnt; ++i) {
                ::ResetEvent(evs[i]);
                ovs[i].hEvent = evs[i];
                const uint64_t off = pending[base + i].file_off;
                ovs[i].Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
                ovs[i].OffsetHigh = static_cast<DWORD>(off >> 32);
                DWORD rd_now = 0;
                const BOOL started = ::ReadFile(hfile, pending[base + i].dst_ptr,
                                                static_cast<DWORD>(layer_stride), &rd_now, &ovs[i]);
                if (!started) {
                    const DWORD gle = ::GetLastError();
                    if (gle != ERROR_IO_PENDING) {
                        all_ok = false;
                        batch_err = "NVMe KV spill batch ReadFile failed: " + compat::win32_error_string(gle);
                        break;
                    }
                }
                ++started_cnt;
            }
            // Always drain every submitted request BEFORE closing/reusing events or returning.
            for (uint32_t i = 0u; i < started_cnt; ++i) {
                DWORD transferred = 0;
                if (!::GetOverlappedResult(hfile, &ovs[i], &transferred, TRUE)) {
                    if (all_ok) {
                        batch_err =
                            "NVMe KV spill batch GetOverlappedResult failed: " +
                            compat::win32_error_string(::GetLastError());
                    }
                    all_ok = false;
                } else if (transferred != static_cast<DWORD>(layer_stride)) {
                    if (all_ok) {
                        batch_err = "NVMe KV spill batch short read (" + std::to_string(transferred) +
                                    " / " + std::to_string(layer_stride) + " bytes)";
                    }
                    all_ok = false;
                }
            }
        }
        for (uint32_t i = 0u; i < ev_created; ++i) ::CloseHandle(evs[i]);
        if (!all_ok) {
            nvme_stage_phase_b_rollback(pending, n_read_miss, nvme_stage_slots_);
            err = batch_err.empty() ? "NVMe KV spill batch ReadFile failed" : batch_err;
            return false;
        }
#elif defined(__linux__)
        for (uint32_t base = 0u; base < n_read_miss; base += kNvmeSpillUringQd) {
            const uint32_t cnt = std::min<uint32_t>(kNvmeSpillUringQd, n_read_miss - base);
            NvmeReadSlice slices[kNvmeSpillUringQd];
            for (uint32_t i = 0u; i < cnt; ++i) {
                slices[i] = NvmeReadSlice{pending[base + i].file_off, pending[base + i].dst_ptr, layer_stride};
            }
            if (!nvme_linux_reader_.read_batch(nvme_spill_fd_, slices, cnt,
                                               /*evict_page_cache=*/true, err)) {
                nvme_stage_phase_b_rollback(pending, n_read_miss, nvme_stage_slots_);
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
                                        static_cast<uint64_t>(seq_.allocated_kv_pages) * sizeof(uint8_t*), dev_.stream, err);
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
        // Invalidate any cached staging slots for this page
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
