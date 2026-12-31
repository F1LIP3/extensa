#include "extensa/core/nvme_kv_spill.hpp"

#include "extensa/core/auto_config.hpp"
#include "extensa/core/detail/cache_paths.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>
#include <thread>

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

namespace extensa {

std::string resolve_nvme_kv_spill_dir(const std::string& explicit_dir,
                                      const std::string& fallback_dir) {
    if (!explicit_dir.empty()) return explicit_dir;
    const std::string env_dir = env::parse_env_string("EXTENSA_KV_SPILL_DIR");
    if (!env_dir.empty()) return env_dir;
    if (!fallback_dir.empty()) return fallback_dir;

    const std::filesystem::path root = extensa_cache_root();
    if (!root.empty()) {
        return (root / "extensa" / "kv-spill").string();
    }

    std::error_code ec;
    const auto tmp = std::filesystem::temp_directory_path(ec);
    if (ec || tmp.empty()) return {};
#ifdef _WIN32
    return (tmp / "extensa-kv-spill").string();
#else
    return (tmp / ("extensa-kv-spill-" + std::to_string(::geteuid()))).string();
#endif
}

#ifdef __linux__

namespace {

constexpr size_t kDirectBounceChunkBytes = 1ull << 20;  // 1 MiB 4 KiB-aligned bounce chunk

bool pread_direct_bounced(int fd,
                          uint64_t offset,
                          void* dst,
                          uint64_t nbytes,
                          std::string& err) {
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    const NvmeAlignedRange cov = nvme_align_covering_range(offset, nbytes);
    if (cov.empty() || cov.offset > max_off || cov.length > max_off - cov.offset) {
        err = "NVMe KV spill O_DIRECT bounced pread range overflows off_t";
        return false;
    }

    const size_t buf_cap = static_cast<size_t>(std::min<uint64_t>(cov.length, kDirectBounceChunkBytes));
    auto* bounce = static_cast<uint8_t*>(compat::aligned_alloc_bytes(kNvmeKvPageAlign, buf_cap));
    if (bounce == nullptr) {
        err = "NVMe KV spill failed to allocate 4 KiB-aligned O_DIRECT read bounce buffer";
        return false;
    }
    struct BounceGuard {
        uint8_t* ptr;
        ~BounceGuard() { compat::aligned_free_bytes(ptr); }
    } guard{bounce};

    auto* out = static_cast<uint8_t*>(dst);
    uint64_t cur_req_off = offset;
    uint64_t rem_req = nbytes;
    while (rem_req > 0u) {
        const uint64_t aligned_off = cur_req_off & ~(kNvmeKvPageAlign - 1ull);
        const uint64_t head_skip = cur_req_off - aligned_off;
        const uint64_t max_copy = static_cast<uint64_t>(buf_cap) - head_skip;
        const uint64_t copy_len = std::min<uint64_t>(rem_req, max_copy);
        const uint64_t aligned_len =
            ((head_skip + copy_len + (kNvmeKvPageAlign - 1ull)) & ~(kNvmeKvPageAlign - 1ull));
        EXTENSA_ASSERT(aligned_len <= buf_cap);
        if (aligned_off > max_off || aligned_len > max_off - aligned_off) {
            err = "NVMe KV spill O_DIRECT bounced pread overflows off_t";
            return false;
        }

        uint64_t got = 0u;
        const uint64_t min_needed = head_skip + copy_len;
        while (got < aligned_len) {
            const ssize_t r = ::pread(fd, bounce + got, aligned_len - got,
                                      static_cast<off_t>(aligned_off + got));
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) {
                err = std::string("NVMe KV spill O_DIRECT pread failed: ") + std::strerror(errno);
                return false;
            }
            if (r == 0) break;
            got += static_cast<uint64_t>(r);
        }
        if (got < min_needed) {
            err = "NVMe KV spill O_DIRECT pread returned unexpected EOF";
            return false;
        }
        std::memcpy(out, bounce + head_skip, static_cast<size_t>(copy_len));
        out += copy_len;
        cur_req_off += copy_len;
        rem_req -= copy_len;
    }
    return true;
}

}  // namespace

void nvme_linux_ring_close(::io_uring*& ring, bool& ring_failed) noexcept {
    if (ring != nullptr) {
        io_uring_queue_exit(ring);
        delete ring;
        ring = nullptr;
    }
    ring_failed = false;
}

bool nvme_linux_ring_ensure(::io_uring*& ring, bool& ring_failed) noexcept {
    if (ring != nullptr) return true;
    if (ring_failed) return false;
    auto* r = new (std::nothrow) ::io_uring{};
    if (r == nullptr) {
        ring_failed = true;
        return false;
    }
    int rc = -1;
    {
        io_uring_params params{};
        // Strictly COOP_TASKRUN (+ TASKRUN_FLAG), NEVER DEFER_TASKRUN (DEAD_ENDS #34).
#if defined(IORING_SETUP_COOP_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG)
        params.flags = IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG;
#elif defined(IORING_SETUP_COOP_TASKRUN)
        params.flags = IORING_SETUP_COOP_TASKRUN;
#endif
        if (params.flags != 0u) {
            rc = io_uring_queue_init_params(kNvmeKvUringQd, r, &params);
        }
        if (rc < 0) {
            *r = ::io_uring{};
            rc = io_uring_queue_init(kNvmeKvUringQd, r, 0);
        }
    }
    if (rc < 0) {
        delete r;
        ring_failed = true;
        return false;
    }
    const uint32_t nw =
        std::clamp<uint32_t>(std::max<uint32_t>(1u, std::thread::hardware_concurrency()), 8u, 24u);
    unsigned iowq_vals[2] = {nw, 0u};
    (void) io_uring_register_iowq_max_workers(r, iowq_vals);
    ring = r;
    return true;
}

bool nvme_linux_pread_exact(int fd,
                            uint64_t offset,
                            void* dst,
                            uint64_t nbytes,
                            bool evict_page_cache,
                            bool direct_io,
                            std::string& err) {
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
    if (direct_io && !nvme_is_4k_aligned(offset, nbytes, dst)) {
        return pread_direct_bounced(fd, offset, dst, nbytes, err);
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
    if (evict_page_cache && !direct_io) {
        const NvmeAlignedRange r = nvme_align_covering_range(offset, nbytes);
        if (!r.empty() && r.offset <= max_off && r.length <= max_off - r.offset) {
            (void) ::posix_fadvise(fd, static_cast<off_t>(r.offset), static_cast<off_t>(r.length),
                                   POSIX_FADV_DONTNEED);
        }
    }
    return true;
}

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
                           std::string& err) {
    if (count == 0u) return true;
    if (fd < 0) {
        err = "NVMe KV spill file not open";
        return false;
    }
    if (count == 1u || !nvme_linux_ring_ensure(ring, ring_failed)) {
        if (count > 1u) ++pread_fallbacks;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!nvme_linux_pread_exact(fd, slices[i].file_off, slices[i].dst_ptr, slices[i].nbytes,
                                        evict_page_cache, direct_io, err)) {
                return false;
            }
        }
        return true;
    }

    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    const bool do_evict = evict_page_cache && !direct_io;

    for (uint32_t base = 0u; base < count; base += kNvmeKvUringQd) {
        const uint32_t cnt = std::min<uint32_t>(kNvmeKvUringQd, count - base);
        if (cnt == 1u || ring == nullptr) {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const auto& s = slices[base + i];
                if (!nvme_linux_pread_exact(fd, s.file_off, s.dst_ptr, s.nbytes,
                                            evict_page_cache, direct_io, err)) {
                    return false;
                }
            }
            continue;
        }

        uint8_t done[kNvmeKvUringQd]{};
        uint8_t need_pread[kNvmeKvUringQd]{};
        uint64_t short_done[kNvmeKvUringQd]{};
        uint32_t queued = 0u;

        for (uint32_t i = 0u; i < cnt; ++i) {
            const auto& s = slices[base + i];
            if (s.nbytes == 0u) {
                done[i] = 1u;
                continue;
            }
            if (s.nbytes > UINT32_MAX || (direct_io && !nvme_is_4k_aligned(s.file_off, s.nbytes, s.dst_ptr))) {
                done[i] = 1u;
                need_pread[i] = 1u;
                continue;
            }
            io_uring_sqe* sqe = io_uring_get_sqe(ring);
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
            const int rc = io_uring_submit(ring);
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
                uint8_t inflight[kNvmeKvUringQd]{};
                for (uint32_t i = 0u; i < cnt; ++i) inflight[i] = done[i] ? 0u : 1u;
                const bool drained_ok = uring_cancel_and_drain(ring, inflight, cnt, submitted,
                                                               static_cast<uint64_t>(kNvmeKvUringQd));
                if (!drained_ok) {
                    if (drain_failed != nullptr) *drain_failed = true;
                    nvme_linux_ring_close(ring, ring_failed);
                    ring_failed = true;
                    err = "NVMe KV spill io_uring cancel_and_drain failed after submit error";
                    return false;
                }
            }
            nvme_linux_ring_close(ring, ring_failed);
            ring_failed = true;
            ++pread_fallbacks;
            for (uint32_t i = base; i < count; ++i) {
                if (!nvme_linux_pread_exact(fd, slices[i].file_off, slices[i].dst_ptr, slices[i].nbytes,
                                            evict_page_cache, direct_io, err)) {
                    return false;
                }
            }
            return true;
        }

        uint32_t reaped = 0u;
        bool timed_out = false;
        bool hard_err = false;
        std::string batch_err;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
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
            const int wrc = io_uring_wait_cqe_timeout(ring, &cqe_ptr, &ts);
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
            io_uring_for_each_cqe(ring, head, cqe) {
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
                io_uring_cq_advance(ring, drained);
            }
        }

        // Check hard_err BEFORE timed_out so a failed slice is never silently masked as success
        // by a subsequent timeout fallback on another slice.
        if (hard_err) {
            if (reaped < submitted || timed_out) {
                uint8_t inflight[kNvmeKvUringQd]{};
                for (uint32_t i = 0u; i < cnt; ++i) inflight[i] = done[i] ? 0u : 1u;
                const uint32_t rem = (reaped < submitted) ? (submitted - reaped) : 0u;
                const bool drained_ok = uring_cancel_and_drain(ring, inflight, cnt, rem,
                                                               static_cast<uint64_t>(kNvmeKvUringQd));
                if (!drained_ok && drain_failed != nullptr) *drain_failed = true;
                nvme_linux_ring_close(ring, ring_failed);
                ring_failed = true;
            }
            err = batch_err.empty() ? "NVMe KV spill io_uring read failed" : batch_err;
            return false;
        }

        if (timed_out) {
            uint8_t inflight[kNvmeKvUringQd]{};
            for (uint32_t i = 0u; i < cnt; ++i) inflight[i] = done[i] ? 0u : 1u;
            const uint32_t rem = (reaped < submitted) ? (submitted - reaped) : 0u;
            const bool drained_ok = uring_cancel_and_drain(ring, inflight, cnt, rem,
                                                           static_cast<uint64_t>(kNvmeKvUringQd));
            nvme_linux_ring_close(ring, ring_failed);
            ring_failed = true;
            if (!drained_ok) {
                if (drain_failed != nullptr) *drain_failed = true;
                err = "NVMe KV spill io_uring cancel_and_drain failed after timeout";
                return false;
            }
            ++pread_fallbacks;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const auto& s = slices[base + i];
                if (!done[i] || need_pread[i]) {
                    const uint64_t already = done[i] ? short_done[i] : 0u;
                    if (!nvme_linux_pread_exact(fd, s.file_off + already,
                                                static_cast<uint8_t*>(s.dst_ptr) + already,
                                                s.nbytes - already, /*evict_page_cache=*/false, direct_io, err)) {
                        return false;
                    }
                }
                if (do_evict) {
                    const NvmeAlignedRange r = nvme_align_covering_range(s.file_off, s.nbytes);
                    if (!r.empty() && r.offset <= max_off && r.length <= max_off - r.offset) {
                        (void) ::posix_fadvise(fd, static_cast<off_t>(r.offset),
                                               static_cast<off_t>(r.length), POSIX_FADV_DONTNEED);
                    }
                }
            }
            for (uint32_t i = base + cnt; i < count; ++i) {
                const auto& s = slices[i];
                if (!nvme_linux_pread_exact(fd, s.file_off, s.dst_ptr, s.nbytes,
                                            evict_page_cache, direct_io, err)) {
                    return false;
                }
            }
            return true;
        }

        for (uint32_t i = 0u; i < cnt; ++i) {
            if (need_pread[i]) {
                const auto& s = slices[base + i];
                const uint64_t already = short_done[i];
                if (!nvme_linux_pread_exact(fd, s.file_off + already,
                                            static_cast<uint8_t*>(s.dst_ptr) + already,
                                            s.nbytes - already, /*evict_page_cache=*/false, direct_io, err)) {
                    return false;
                }
            }
        }
        if (do_evict) {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const auto& s = slices[base + i];
                const NvmeAlignedRange r = nvme_align_covering_range(s.file_off, s.nbytes);
                if (!r.empty() && r.offset <= max_off && r.length <= max_off - r.offset) {
                    (void) ::posix_fadvise(fd, static_cast<off_t>(r.offset),
                                           static_cast<off_t>(r.length), POSIX_FADV_DONTNEED);
                }
            }
        }
        if (queued > 0u) ++uring_batches;
    }
    return true;
}

void NvmeLinuxBatchReader::close() noexcept {
    nvme_linux_ring_close(ring_, ring_failed_);
    drain_failed_ = false;
}

bool NvmeLinuxBatchReader::read_single_pread(int fd,
                                             uint64_t offset,
                                             void* dst,
                                             uint64_t nbytes,
                                             bool evict_page_cache,
                                             std::string& err,
                                             bool direct_io) const {
    return nvme_linux_pread_exact(fd, offset, dst, nbytes, evict_page_cache, direct_io, err);
}

bool NvmeLinuxBatchReader::read_batch(int fd,
                                      const NvmeReadSlice* slices,
                                      uint32_t count,
                                      bool evict_page_cache,
                                      std::string& err,
                                      bool direct_io) {
    return nvme_linux_read_batch(ring_, ring_failed_, &drain_failed_, timeout_ms_, uring_batches_, pread_fallbacks_,
                                 fd, slices, count, evict_page_cache, direct_io, err);
}

#endif  // __linux__

#ifdef _WIN32

bool nvme_win32_open_spill_file(const std::string& path, void*& out_handle, std::string& err) {
    out_handle = nullptr;
    // True asynchronous handle. Explicitly OMIT FILE_ATTRIBUTE_TEMPORARY so Windows Cache Manager
    // does not pin cold spilled KV pages in host RAM.
    HANDLE h = ::CreateFileA(path.c_str(),
                             GENERIC_READ | GENERIC_WRITE,
                             0,
                             nullptr,
                             CREATE_NEW,
                             FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                             nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot create NVMe KV spill file '" + path + "': " + compat::win32_error_string(::GetLastError());
        return false;
    }
    out_handle = static_cast<void*>(h);
    return true;
}

void nvme_win32_close_spill_file(void*& handle) noexcept {
    if (handle != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(handle));
        handle = nullptr;
    }
}

bool nvme_win32_write_overlapped(void* handle, uint64_t offset, const void* src, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
    if (handle == nullptr) {
        err = "NVMe KV spill file not open";
        return false;
    }
    HANDLE h = static_cast<HANDLE>(handle);
    HANDLE ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) {
        err = "NVMe KV spill CreateEvent failed: " + compat::win32_error_string(::GetLastError());
        return false;
    }
    const auto* p = static_cast<const uint8_t*>(src);
    uint64_t done = 0u;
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
    return ok;
}

bool nvme_win32_read_overlapped(void* handle, uint64_t offset, void* dst, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
    if (handle == nullptr) {
        err = "NVMe KV spill file not open";
        return false;
    }
    HANDLE h = static_cast<HANDLE>(handle);
    HANDLE ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) {
        err = "NVMe KV spill CreateEvent failed: " + compat::win32_error_string(::GetLastError());
        return false;
    }
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0u;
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
    return ok;
}

bool nvme_win32_read_batch_overlapped(void* handle, const NvmeReadSlice* slices, uint32_t count, std::string& err) {
    if (count == 0u) return true;
    if (handle == nullptr) {
        err = "NVMe KV spill file not open";
        return false;
    }
    HANDLE hfile = static_cast<HANDLE>(handle);
    constexpr uint32_t kBatch = 32u;
    const uint32_t ev_need = std::min<uint32_t>(kBatch, count);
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
        err = "NVMe KV spill batch CreateEvent failed: " + compat::win32_error_string(ev_err);
        return false;
    }

    bool all_ok = true;
    std::string batch_err;
    for (uint32_t base = 0u; base < count && all_ok; base += kBatch) {
        const uint32_t cnt = std::min<uint32_t>(kBatch, count - base);
        OVERLAPPED ovs[kBatch]{};
        uint32_t started_cnt = 0u;
        uint8_t is_async[kBatch]{};
        for (uint32_t i = 0u; i < cnt; ++i) {
            const auto& sl = slices[base + i];
            if (sl.nbytes == 0u) {
                ++started_cnt;
                continue;
            }
            if (sl.nbytes > (1ull << 30)) {
                all_ok = false;
                batch_err = "NVMe KV spill batch slice exceeds 1 GiB Win32 chunk limit";
                break;
            }
            ::ResetEvent(evs[i]);
            ovs[i].hEvent = evs[i];
            ovs[i].Offset = static_cast<DWORD>(sl.file_off & 0xFFFFFFFFull);
            ovs[i].OffsetHigh = static_cast<DWORD>(sl.file_off >> 32);
            DWORD rd_now = 0;
            const BOOL started = ::ReadFile(hfile, sl.dst_ptr, static_cast<DWORD>(sl.nbytes), &rd_now, &ovs[i]);
            if (!started) {
                const DWORD gle = ::GetLastError();
                if (gle != ERROR_IO_PENDING) {
                    all_ok = false;
                    batch_err = "NVMe KV spill batch ReadFile failed: " + compat::win32_error_string(gle);
                    break;
                }
            }
            is_async[i] = 1u;
            ++started_cnt;
        }
        // Always drain every submitted overlapped request BEFORE closing/reusing events or returning.
        for (uint32_t i = 0u; i < started_cnt; ++i) {
            if (!is_async[i]) continue;
            DWORD transferred = 0;
            if (!::GetOverlappedResult(hfile, &ovs[i], &transferred, TRUE)) {
                if (all_ok) {
                    batch_err = "NVMe KV spill batch GetOverlappedResult failed: " +
                                compat::win32_error_string(::GetLastError());
                }
                all_ok = false;
            } else if (transferred != static_cast<DWORD>(slices[base + i].nbytes)) {
                if (all_ok) {
                    batch_err = "NVMe KV spill batch short read (" + std::to_string(transferred) +
                                " / " + std::to_string(slices[base + i].nbytes) + " bytes)";
                }
                all_ok = false;
            }
        }
    }
    for (uint32_t i = 0u; i < ev_created; ++i) ::CloseHandle(evs[i]);
    if (!all_ok) {
        err = batch_err.empty() ? "NVMe KV spill batch ReadFile failed" : batch_err;
        return false;
    }
    return true;
}

#endif  // _WIN32

// ---------------------------------------------------------------------------
// NvmeKvSpillFile
// ---------------------------------------------------------------------------

bool NvmeKvSpillFile::open(const NvmeSpillFileOptions& opts, std::string& err) {
    if (is_open()) return true;

    const std::string dir = resolve_nvme_kv_spill_dir(opts.dir, opts.fallback_dir);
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

    uint64_t avail_disk = 0u;
    const uint64_t need_disk =
        (opts.min_free_disk_bytes > UINT64_MAX - opts.initial_headroom_bytes)
            ? UINT64_MAX
            : (opts.min_free_disk_bytes + opts.initial_headroom_bytes);
    if (need_disk > 0u && query_free_disk_bytes_for_path(dir, avail_disk) && avail_disk < need_disk) {
        err = "insufficient free disk space for NVMe cold-KV spill in '" + dir + "'";
        return false;
    }

    static std::atomic<uint64_t> s_spill_seq{0};
    const uint64_t seq = ++s_spill_seq;
    const std::string fname =
        "extensa-kv-spill-" + std::to_string(compat::current_pid()) + "-" + std::to_string(seq) + ".tmp";
    const std::string path = (std::filesystem::path(dir) / fname).string();

    min_free_disk_bytes_ = opts.min_free_disk_bytes;
    direct_io_ = false;

#ifdef _WIN32
    if (!nvme_win32_open_spill_file(path, handle_, err)) return false;
#else
    int fd = -1;
#ifdef __linux__
    if (opts.prefer_direct_io) {
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0600);
        if (fd >= 0) {
            direct_io_ = true;
        } else if (errno == EINVAL || errno == EOPNOTSUPP || errno == ENOSYS || errno == EPERM) {
            fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            direct_io_ = false;
        }
    } else {
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    }
#else
    fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
#endif
    if (fd < 0) {
        err = "cannot create NVMe KV spill file '" + path + "': " + std::strerror(errno);
        return false;
    }
    (void) ::unlink(path.c_str());  // Crash-safe: OS reclaims space automatically on close or process exit.
#ifdef __linux__
    if (!direct_io_) {
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    }
    linux_reader_.close();
    write_evict_.reset();
#endif
    fd_ = fd;
#endif
    dir_ = dir;
    return true;
}

void NvmeKvSpillFile::close() noexcept {
#ifdef _WIN32
    nvme_win32_close_spill_file(handle_);
#else
#ifdef __linux__
    linux_reader_.close();
    write_evict_.reset();
    if (direct_bounce_ != nullptr) {
        compat::aligned_free_bytes(direct_bounce_);
        direct_bounce_ = nullptr;
        direct_bounce_bytes_ = 0u;
    }
#endif
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    dir_.clear();
    direct_io_ = false;
}

bool NvmeKvSpillFile::check_disk_headroom(uint64_t extra_bytes, std::string& err) const {
    if (dir_.empty() || min_free_disk_bytes_ == 0u) return true;
    uint64_t avail_disk = 0u;
    const uint64_t need =
        (min_free_disk_bytes_ > UINT64_MAX - extra_bytes) ? UINT64_MAX : (min_free_disk_bytes_ + extra_bytes);
    if (query_free_disk_bytes_for_path(dir_, avail_disk) && avail_disk < need) {
        err = "insufficient free disk space for NVMe cold-KV spill in '" + dir_ + "'";
        return false;
    }
    return true;
}

#ifdef __linux__
bool NvmeKvSpillFile::disable_direct_io_fallback() noexcept {
    if (!direct_io_ || fd_ < 0) return false;
    const int fl = ::fcntl(fd_, F_GETFL);
    if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) {
        return false;
    }
    direct_io_ = false;
    (void) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
    return true;
}

bool NvmeKvSpillFile::ensure_direct_bounce(std::string& err) {
    if (direct_bounce_ != nullptr) return true;
    auto* p = static_cast<uint8_t*>(compat::aligned_alloc_bytes(kNvmeKvPageAlign, kDirectBounceChunkBytes));
    if (p == nullptr) {
        err = "NVMe KV spill failed to allocate 4 KiB-aligned O_DIRECT write bounce buffer";
        return false;
    }
    direct_bounce_ = p;
    direct_bounce_bytes_ = kDirectBounceChunkBytes;
    return true;
}
#endif

bool NvmeKvSpillFile::write_bytes(uint64_t offset, const void* src, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
#ifdef _WIN32
    return nvme_win32_write_overlapped(handle_, offset, src, nbytes, err);
#else
    if (fd_ < 0) {
        err = "NVMe KV spill file not open";
        return false;
    }
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (offset > max_off || nbytes > max_off - offset) {
        err = "NVMe KV spill pwrite range overflows off_t";
        return false;
    }

    const auto* p = static_cast<const uint8_t*>(src);

#ifdef __linux__
    if (direct_io_) {
        const bool off_len_aligned =
            ((offset & (kNvmeKvPageAlign - 1ull)) == 0ull) && ((nbytes & (kNvmeKvPageAlign - 1ull)) == 0ull);
        if (!off_len_aligned) {
            if (!disable_direct_io_fallback()) {
                err = "NVMe KV spill O_DIRECT write requires 4 KiB-aligned offset and length";
                return false;
            }
        } else {
            const bool ptr_aligned = (reinterpret_cast<uintptr_t>(src) & (kNvmeKvPageAlign - 1ull)) == 0u;
            uint64_t done = 0u;
            bool fell_back_buffered = false;
            while (done < nbytes) {
                const uint8_t* wptr = nullptr;
                uint64_t wlen = 0u;
                if (ptr_aligned) {
                    wptr = p + done;
                    wlen = nbytes - done;
                } else {
                    if (!ensure_direct_bounce(err)) return false;
                    wlen = std::min<uint64_t>(nbytes - done, direct_bounce_bytes_);
                    std::memcpy(direct_bounce_, p + done, static_cast<size_t>(wlen));
                    wptr = direct_bounce_;
                }
                const ssize_t w = ::pwrite(fd_, wptr, wlen, static_cast<off_t>(offset + done));
                if (w < 0 && errno == EINTR) continue;
                if (w < 0 && errno == EINVAL && disable_direct_io_fallback()) {
                    // Filesystem accepted O_DIRECT open() but rejected 4 KiB-aligned dio write;
                    // continue seamlessly via buffered write + sync_file_range + DONTNEED.
                    fell_back_buffered = true;
                    break;
                }
                if (w <= 0) {
                    err = std::string("NVMe KV spill O_DIRECT pwrite failed: ") +
                          std::strerror(w < 0 ? errno : EIO);
                    return false;
                }
                done += static_cast<uint64_t>(w);
            }
            if (!fell_back_buffered) {
                // O_DIRECT writes bypass Linux page cache completely (0 Dirty MiB).
                return true;
            }
            // Complete remaining bytes [done .. nbytes) on the newly-buffered fd.
            while (done < nbytes) {
                const ssize_t w = ::pwrite(fd_, p + done, nbytes - done, static_cast<off_t>(offset + done));
                if (w < 0 && errno == EINTR) continue;
                if (w <= 0) {
                    err = std::string("NVMe KV spill pwrite failed: ") + std::strerror(w < 0 ? errno : EIO);
                    return false;
                }
                done += static_cast<uint64_t>(w);
            }
            (void) ::sync_file_range(fd_, static_cast<off_t>(offset), static_cast<off_t>(nbytes),
                                     SYNC_FILE_RANGE_WRITE);
            const NvmeWriteEvictAction evict_act = write_evict_.on_write(offset, nbytes);
            if (!evict_act.wait_range.empty() &&
                evict_act.wait_range.offset <= max_off &&
                evict_act.wait_range.length <= max_off - evict_act.wait_range.offset &&
                evict_act.evict_range.offset <= max_off &&
                evict_act.evict_range.length <= max_off - evict_act.evict_range.offset) {
                (void) ::sync_file_range(fd_,
                                         static_cast<off_t>(evict_act.wait_range.offset),
                                         static_cast<off_t>(evict_act.wait_range.length),
                                         SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE |
                                             SYNC_FILE_RANGE_WAIT_AFTER);
                (void) ::posix_fadvise(fd_,
                                       static_cast<off_t>(evict_act.evict_range.offset),
                                       static_cast<off_t>(evict_act.evict_range.length),
                                       POSIX_FADV_DONTNEED);
            }
            return true;
        }
    }
#endif

    uint64_t done = 0u;
    while (done < nbytes) {
        const ssize_t w = ::pwrite(fd_, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            err = std::string("NVMe KV spill pwrite failed: ") + std::strerror(w < 0 ? errno : EIO);
            return false;
        }
        done += static_cast<uint64_t>(w);
    }
#ifdef __linux__
    (void) ::sync_file_range(fd_, static_cast<off_t>(offset), static_cast<off_t>(nbytes),
                             SYNC_FILE_RANGE_WRITE);
    const NvmeWriteEvictAction evict_act = write_evict_.on_write(offset, nbytes);
    if (!evict_act.wait_range.empty() &&
        evict_act.wait_range.offset <= max_off &&
        evict_act.wait_range.length <= max_off - evict_act.wait_range.offset &&
        evict_act.evict_range.offset <= max_off &&
        evict_act.evict_range.length <= max_off - evict_act.evict_range.offset) {
        (void) ::sync_file_range(fd_,
                                 static_cast<off_t>(evict_act.wait_range.offset),
                                 static_cast<off_t>(evict_act.wait_range.length),
                                 SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
        (void) ::posix_fadvise(fd_,
                               static_cast<off_t>(evict_act.evict_range.offset),
                               static_cast<off_t>(evict_act.evict_range.length),
                               POSIX_FADV_DONTNEED);
    }
#endif
    return true;
#endif
}

bool NvmeKvSpillFile::read_bytes(uint64_t offset, void* dst, uint64_t nbytes, std::string& err) {
    if (nbytes == 0u) return true;
#ifdef _WIN32
    return nvme_win32_read_overlapped(handle_, offset, dst, nbytes, err);
#elif defined(__linux__)
    return linux_reader_.read_single_pread(fd_, offset, dst, nbytes,
                                           /*evict_page_cache=*/!direct_io_, err, direct_io_);
#else
    if (fd_ < 0) {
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
        const ssize_t r = ::pread(fd_, p + done, nbytes - done, static_cast<off_t>(offset + done));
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

bool NvmeKvSpillFile::read_batch(const NvmeReadSlice* slices, uint32_t count, std::string& err) {
    if (count == 0u) return true;
#ifdef _WIN32
    return nvme_win32_read_batch_overlapped(handle_, slices, count, err);
#elif defined(__linux__)
    return linux_reader_.read_batch(fd_, slices, count,
                                    /*evict_page_cache=*/!direct_io_, err, direct_io_);
#else
    for (uint32_t i = 0u; i < count; ++i) {
        if (!read_bytes(slices[i].file_off, slices[i].dst_ptr, slices[i].nbytes, err)) {
            return false;
        }
    }
    return true;
#endif
}

}  // namespace extensa
