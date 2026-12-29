#include "disk_prefix_prefetch.hpp"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

namespace extensa::disk_prefix_prefetch {

using disk_prefix_format::format_kvpg_path;
using disk_prefix_format::read_and_verify_kvpg_file;

namespace {

ExternalPrefetchResult stream_external_pages_serial(const std::string& pdir,
                                                    uint64_t page_bytes,
                                                    const std::vector<uint64_t>& ext_hashes,
                                                    std::vector<uint8_t>& buf,
                                                    const DiskPrefixCache::PageConsumerFn& consumer_fn,
                                                    std::string& err) {
    ExternalPrefetchResult res{};
    if (buf.size() < static_cast<size_t>(page_bytes)) {
        try {
            buf.resize(static_cast<size_t>(page_bytes));
        } catch (const std::exception& ex) {
            res.status = KvpgReadStatus::TransientIo;
            res.why = std::string("page buffer allocation failed: ") + ex.what();
            return res;
        }
    }
    const uint32_t total = static_cast<uint32_t>(ext_hashes.size());
    for (uint32_t p = 0u; p < total; ++p) {
        const std::string pg_path = format_kvpg_path(pdir, ext_hashes[p], page_bytes);
        std::string pwhy;
        const KvpgReadStatus st = read_and_verify_kvpg_file(pg_path, buf.data(), page_bytes, ext_hashes[p], pwhy);
        if (st != KvpgReadStatus::Ok) {
            res.status = st;
            res.failed_page = p;
            res.why = std::move(pwhy);
            return res;
        }
        if (consumer_fn && !consumer_fn(p, buf.data(), page_bytes, err)) {
            res.consumer_failed = true;
            res.failed_page = p;
            return res;
        }
    }
    res.ok = true;
    return res;
}

enum class PrefetchSlotState : uint8_t { Free = 0, Loading = 1, Ready = 2 };

struct PrefetchSlot {
    std::vector<uint8_t> buf;
    uint32_t page_idx{UINT32_MAX};
    PrefetchSlotState state{PrefetchSlotState::Free};
    KvpgReadStatus status{KvpgReadStatus::Ok};
    std::string why;
};

}  // namespace

// Parallel read-ahead with an ordered ring of reusable page buffers (bounded RAM: slots * page_bytes).
// Worker threads overlap disk open/read/hash-verify latency across pages; the consumer is called strictly
// in page order 0..N-1 on the caller thread (CUDA stream ownership and pointer tables stay single-threaded).
// Each ring slot uses an explicit Free -> Loading -> Ready -> Free state machine and exact page_idx check
// so wraparound can never deliver a stale slot or race with workers. All worker threads are joined on EVERY
// exit path before local buffers go out of scope, and allocation/thread-spawn failures fall back cleanly to serial.
ExternalPrefetchResult stream_external_pages_prefetch(const std::string& pdir,
                                                      uint64_t page_bytes,
                                                      const std::vector<uint64_t>& ext_hashes,
                                                      uint32_t worker_count,
                                                      std::vector<uint8_t>& fallback_buf,
                                                      const DiskPrefixCache::PageConsumerFn& consumer_fn,
                                                      std::string& err) {
    ExternalPrefetchResult res{};
    const uint32_t total = static_cast<uint32_t>(ext_hashes.size());
    if (total == 0u || page_bytes == 0) {
        res.ok = true;
        return res;
    }
    const uint32_t workers = std::clamp<uint32_t>(worker_count, 1u, 4u);
    if (total <= 1u || workers <= 1u) {
        return stream_external_pages_serial(pdir, page_bytes, ext_hashes, fallback_buf, consumer_fn, err);
    }
    const uint32_t ring_n = std::min<uint32_t>(total, std::max<uint32_t>(workers * 2u, 4u));

    std::vector<PrefetchSlot> slots;
    try {
        slots.resize(ring_n);
        for (auto& s : slots) s.buf.resize(static_cast<size_t>(page_bytes));
    } catch (const std::bad_alloc&) {
        // Under tight RAM, fall back to the already-allocated single-page serial buffer instead of aborting restore.
        slots.clear();
        return stream_external_pages_serial(pdir, page_bytes, ext_hashes, fallback_buf, consumer_fn, err);
    }

    std::mutex mu;
    std::condition_variable cv_free, cv_ready;
    uint32_t next_issue = 0u;
    bool stop = false;

    auto worker_fn = [&]() {
        while (true) {
            uint32_t p = 0u;
            size_t si = 0u;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_free.wait(lk, [&]() {
                    return stop || next_issue >= total || slots[next_issue % ring_n].state == PrefetchSlotState::Free;
                });
                if (stop || next_issue >= total) return;
                p = next_issue++;
                si = p % ring_n;
                slots[si].state = PrefetchSlotState::Loading;
                slots[si].page_idx = p;
                slots[si].status = KvpgReadStatus::Ok;
                slots[si].why.clear();
            }
            std::string why;
            KvpgReadStatus st = KvpgReadStatus::TransientIo;
            try {
                const std::string pg_path = format_kvpg_path(pdir, ext_hashes[p], page_bytes);
                st = read_and_verify_kvpg_file(pg_path, slots[si].buf.data(), page_bytes, ext_hashes[p], why);
            } catch (const std::exception& ex) {
                st = KvpgReadStatus::TransientIo;
                why = std::string("prefetch worker exception: ") + ex.what();
            } catch (...) {
                st = KvpgReadStatus::TransientIo;
                why = "prefetch worker unknown exception";
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                slots[si].status = st;
                slots[si].why = std::move(why);
                slots[si].state = PrefetchSlotState::Ready;
            }
            cv_ready.notify_all();
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(workers);
    try {
        for (uint32_t w = 0u; w < workers; ++w) threads.emplace_back(worker_fn);
    } catch (...) {
        if (threads.empty()) {
            // Failed to spawn even one worker thread: fall back cleanly to serial I/O on caller thread.
            return stream_external_pages_serial(pdir, page_bytes, ext_hashes, fallback_buf, consumer_fn, err);
        }
        // At least one worker started; proceed cleanly with the workers that did spawn.
    }

    struct JoinGuard {
        std::vector<std::thread>& th;
        std::mutex& mtx;
        std::condition_variable& cvf;
        bool& stop_flag;
        ~JoinGuard() {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop_flag = true;
            }
            cvf.notify_all();
            for (auto& t : th) {
                if (t.joinable()) t.join();
            }
        }
    } join_guard{threads, mu, cv_free, stop};

    for (uint32_t p = 0u; p < total; ++p) {
        PrefetchSlot* s = &slots[p % ring_n];
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_ready.wait(lk, [&]() { return (s->state == PrefetchSlotState::Ready && s->page_idx == p) || stop; });
            if (stop || s->state != PrefetchSlotState::Ready || s->page_idx != p) {
                stop = true;
                lk.unlock();
                cv_free.notify_all();
                res.ok = false;
                res.status = KvpgReadStatus::TransientIo;
                res.failed_page = p;
                res.why = "prefetch interrupted before page became ready";
                return res;
            }
            if (s->status != KvpgReadStatus::Ok) {
                res.ok = false;
                res.status = s->status;
                res.failed_page = p;
                res.why = std::move(s->why);
                s->state = PrefetchSlotState::Free;
                s->page_idx = UINT32_MAX;
                stop = true;
                lk.unlock();
                cv_free.notify_all();
                return res;
            }
        }
        // Exclusive consumer ownership: state stays Ready so no worker can reclaim s until we set Free.
        const bool c_ok = !consumer_fn || consumer_fn(p, s->buf.data(), page_bytes, err);
        {
            std::lock_guard<std::mutex> lk(mu);
            s->state = PrefetchSlotState::Free;
            s->page_idx = UINT32_MAX;
            if (!c_ok) stop = true;
        }
        cv_free.notify_all();
        if (!c_ok) {
            res.ok = false;
            res.consumer_failed = true;
            res.failed_page = p;
            return res;
        }
    }
    res.ok = true;
    return res;
}

}  // namespace extensa::disk_prefix_prefetch
