// CPU-only unit tests for shared, CUDA-free cross-platform NVMe Cold-KV Spill
// (include/extensa/core/nvme_kv_spill.hpp + src/core/nvme_kv_spill.cpp).

#include "../support/temp_dir.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/detail/cache_paths.hpp"
#include "extensa/core/nvme_kv_spill.hpp"
#include "extensa/core/win_compat.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#ifdef __linux__
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

using namespace extensa;

struct ScopedEnvVar {
    std::string key;
    bool had_old{false};
    std::string old_val;

    ScopedEnvVar(std::string k, const char* new_val) : key(std::move(k)) {
        if (const char* prev = std::getenv(key.c_str())) {
            had_old = true;
            old_val = prev;
        }
        if (new_val != nullptr) {
            compat::set_env(key.c_str(), new_val);
        } else {
            compat::unset_env(key.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (had_old) {
            compat::set_env(key.c_str(), old_val.c_str());
        } else {
            compat::unset_env(key.c_str());
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

void fill_pattern(uint8_t* dst, size_t nbytes, uint64_t seed) {
    for (size_t i = 0; i < nbytes; ++i) {
        const uint64_t v = (seed * 1315423911ull) ^ (static_cast<uint64_t>(i) * 2654435761ull);
        dst[i] = static_cast<uint8_t>((v ^ (v >> 8) ^ (v >> 16)) & 0xFFu);
    }
}

void test_alignment_and_sizing_helpers() {
    // 1. 4 KiB alignment predicate + Mistral 5 exact 4 KiB page strides.
    {
        constexpr uint64_t kM5LayerStride = 1024ull * 528ull;  // 540,672 B = 132 * 4096
        constexpr uint64_t kM5PageBytes = 8ull * kM5LayerStride;
        void* aligned = compat::aligned_alloc_bytes(kNvmeKvPageAlign, kM5LayerStride);
        EXTENSA_ASSERT(aligned != nullptr);
        EXTENSA_ASSERT(nvme_is_4k_aligned(0ull, kM5LayerStride, aligned));
        EXTENSA_ASSERT(nvme_is_4k_aligned(kM5PageBytes, kM5LayerStride, aligned));
        EXTENSA_ASSERT(!nvme_is_4k_aligned(512ull, kM5LayerStride, aligned));
        EXTENSA_ASSERT(!nvme_is_4k_aligned(0ull, 528ull, aligned));
        EXTENSA_ASSERT(!nvme_is_4k_aligned(0ull, kM5LayerStride, static_cast<uint8_t*>(aligned) + 16));
        compat::aligned_free_bytes(aligned);
    }

    // 2. Covering 4 KiB range + overflow guard.
    {
        const auto empty = nvme_align_covering_range(4096ull, 0ull);
        EXTENSA_ASSERT(empty.empty());
        const auto exact = nvme_align_covering_range(8192ull, 540672ull);
        EXTENSA_ASSERT(exact.offset == 8192ull && exact.length == 540672ull);
        const auto unaligned = nvme_align_covering_range(512ull, 5000ull);
        EXTENSA_ASSERT(unaligned.offset == 0ull && unaligned.length == 8192ull);
        const auto hi = nvme_align_covering_range(UINT64_MAX - 8000ull, 100000ull);
        EXTENSA_ASSERT((hi.offset % kNvmeKvPageAlign) == 0ull);
        EXTENSA_ASSERT((hi.length % kNvmeKvPageAlign) == 0ull);
    }

    // 3. Rolling write eviction tracker.
    {
        NvmeWriteEvictTracker tr;
        const uint64_t P = 4325376ull;  // 4.125 MiB (exact 4 KiB multiple)
        const auto a0 = tr.on_write(0ull, P);
        EXTENSA_ASSERT(a0.wait_range.empty() && a0.evict_range.empty());
        const auto a1 = tr.on_write(P, P);
        EXTENSA_ASSERT(a1.wait_range.offset == 0ull && a1.wait_range.length == P);
        EXTENSA_ASSERT(a1.evict_range.offset == 0ull && a1.evict_range.length == P);
        const auto ov = tr.on_write(0ull, P);
        EXTENSA_ASSERT(ov.wait_range.offset == 0ull && ov.wait_range.length == P);
        EXTENSA_ASSERT(ov.evict_range.offset == 0ull && ov.evict_range.length == P);
        EXTENSA_ASSERT(tr.prev_write_end == 2ull * P);
    }

    // 4. Dynamic host-RAM KV cap sizing (32 GB ~240 pages, 64 GB max_pages, tight floor 64, unreadable 0).
    {
        constexpr uint64_t kGiB = 1ull << 30;
        constexpr uint64_t kM5PageBytes = 8ull * 1024ull * 528ull;  // 4,325,376 B
        // 32 GB host with ~5 GiB MemAvailable post-init -> (~1 GiB surplus) / 4.125 MiB = 248 pages.
        const uint32_t cap_32g = compute_nvme_kv_ram_cap_pages(1024u, kM5PageBytes, 5ull * kGiB);
        EXTENSA_ASSERT(cap_32g >= 240u && cap_32g <= 260u);
        // 64 GB host with ~30 GiB MemAvailable -> saturates at max_pages (1024).
        EXTENSA_ASSERT(compute_nvme_kv_ram_cap_pages(1024u, kM5PageBytes, 30ull * kGiB) == 1024u);
        // Tight host RAM (<= 4 GiB available) -> conservative floor 64 (or max_pages if smaller).
        EXTENSA_ASSERT(compute_nvme_kv_ram_cap_pages(1024u, kM5PageBytes, 3ull * kGiB) == 64u);
        EXTENSA_ASSERT(compute_nvme_kv_ram_cap_pages(16u, kM5PageBytes, 3ull * kGiB) == 16u);
        // Unreadable MemAvailable (0) -> conservative fallback 240 (clamped to max_pages).
        EXTENSA_ASSERT(compute_nvme_kv_ram_cap_pages(1024u, kM5PageBytes, 0ull) == 240u);
        EXTENSA_ASSERT(compute_nvme_kv_ram_cap_pages(32u, kM5PageBytes, 0ull) == 32u);
    }

    // 5. Cross-layer staging pool sizing for Mistral 5 (8 DSA layers, 540,672 B/slice).
    {
        constexpr uint64_t kGiB = 1ull << 30;
        constexpr uint64_t kM5Slice = 1024ull * 528ull;
        const uint32_t target = compute_nvme_stage_target_slots(24u, 200u, 64u, kM5Slice, 12ull * kGiB, 8u);
        EXTENSA_ASSERT(target == 192u);  // ceil_64(24 * 8 = 192)
        const uint32_t tight = compute_nvme_stage_target_slots(24u, 200u, 64u, kM5Slice, 2ull * kGiB, 8u);
        EXTENSA_ASSERT(tight == 64u);    // RAM tight -> mandatory floor only
        const uint32_t big = compute_nvme_stage_target_slots(80u, 200u, 64u, kM5Slice, 2ull * kGiB, 8u);
        EXTENSA_ASSERT(big == 128u);     // mandatory ceil_64(80) even under tight RAM
    }

    // 6. Spill directory precedence: explicit > EXTENSA_KV_SPILL_DIR > fallback > cache root.
    {
        ScopedEnvVar guard("EXTENSA_KV_SPILL_DIR", "/tmp/extensa-env-spill-check");
        EXTENSA_ASSERT(resolve_nvme_kv_spill_dir("/explicit/dir", "/fallback/dir") == "/explicit/dir");
        EXTENSA_ASSERT(resolve_nvme_kv_spill_dir("", "/fallback/dir") == "/tmp/extensa-env-spill-check");
    }
    {
        ScopedEnvVar guard("EXTENSA_KV_SPILL_DIR", nullptr);
        EXTENSA_ASSERT(resolve_nvme_kv_spill_dir("", "/fallback/dir") == "/fallback/dir");
        const std::string def = resolve_nvme_kv_spill_dir("", "");
        EXTENSA_ASSERT(!def.empty());
    }
}

void test_three_phase_staging_atomicity() {
    constexpr uint32_t kNumPages = 16u;
    constexpr uint32_t kLayers = 8u;
    constexpr uint32_t kPoolSlots = 4u;
    constexpr uint64_t kLayerStride = 256u;
    constexpr uint64_t kPageBytes = kLayerStride * kLayers;

    std::vector<uint8_t> backing((kPoolSlots + kLayers) * kLayerStride, 0u);
    std::vector<NvmeStageSlot> slots(kPoolSlots);
    for (uint32_t i = 0u; i < kPoolSlots; ++i) {
        slots[i].host_ptr = backing.data() + static_cast<size_t>((kLayers - 1u) + i) * kLayerStride;
        slots[i].chunk_dev_base = backing.data();
        slots[i].local_idx = i;
    }
    std::vector<int32_t> page_slots(kNumPages, -1);
    for (uint32_t p = 0u; p < kNumPages; ++p) page_slots[p] = static_cast<int32_t>(p);
    std::vector<int32_t> map(static_cast<size_t>(kNumPages) * kLayers, -1);
    std::vector<uint8_t*> h_ptrs(kNumPages, nullptr);
    uint64_t gen = 1u, tick = 0u, reads = 0u;

    // Commit pages 1 & 2 for layer 0.
    const uint32_t m0[2] = {1u, 2u};
    NvmePendingStageRead p0[2];
    const uint32_t n0 = nvme_stage_phase_a_reserve(
        m0, 2u, 0u, kLayers, kPageBytes, kLayerStride, gen, kNumPages,
        page_slots.data(), &nvme_slot_from_array, slots, map, h_ptrs.data(), p0);
    EXTENSA_ASSERT(n0 == 2u);
    nvme_stage_phase_c_commit(p0, n0, 0u, kLayers, kLayerStride, gen, tick, reads, slots, map, h_ptrs.data());
    EXTENSA_ASSERT(reads == 2u);
    EXTENSA_ASSERT(h_ptrs[1] != nullptr && h_ptrs[2] != nullptr);
    // Verify shifted pointer identity: h_ptrs[pid] + layer * stride == slot.host_ptr!
    EXTENSA_ASSERT(h_ptrs[1] + 0u * kLayerStride == slots[0].host_ptr);
    EXTENSA_ASSERT(h_ptrs[2] + 0u * kLayerStride == slots[1].host_ptr);

    // Next gen on layer 7: pin nothing, miss pages 3 & 4 -> fail Phase B -> rollback cleanly.
    ++gen;
    const uint32_t m1[2] = {3u, 4u};
    NvmePendingStageRead p1[2];
    const uint32_t n1 = nvme_stage_phase_a_reserve(
        m1, 2u, 7u, kLayers, kPageBytes, kLayerStride, gen, kNumPages,
        page_slots.data(), &nvme_slot_from_array, slots, map, h_ptrs.data(), p1);
    EXTENSA_ASSERT(n1 == 2u);
    nvme_stage_phase_b_rollback(p1, n1, slots);
    EXTENSA_ASSERT(map[3u * kLayers + 7u] == -1 && map[4u * kLayers + 7u] == -1);
    EXTENSA_ASSERT(h_ptrs[3] == nullptr && h_ptrs[4] == nullptr);
    EXTENSA_ASSERT(slots[2].page_id == -1 && slots[3].page_id == -1);
    // Layer 0 entries remain intact.
    EXTENSA_ASSERT(map[1u * kLayers + 0u] == 0 && map[2u * kLayers + 0u] == 1);

    // Retry layer 7 and commit -> verify shifted pointer stays >= backing.data() (strictly in-bounds!).
    ++gen;
    const uint32_t n2 = nvme_stage_phase_a_reserve(
        m1, 2u, 7u, kLayers, kPageBytes, kLayerStride, gen, kNumPages,
        page_slots.data(), &nvme_slot_from_array, slots, map, h_ptrs.data(), p1);
    EXTENSA_ASSERT(n2 == 2u);
    nvme_stage_phase_c_commit(p1, n2, 7u, kLayers, kLayerStride, gen, tick, reads, slots, map, h_ptrs.data());
    EXTENSA_ASSERT(h_ptrs[3] >= backing.data() && h_ptrs[3] + 7u * kLayerStride == slots[2].host_ptr);
    EXTENSA_ASSERT(h_ptrs[4] >= backing.data() && h_ptrs[4] + 7u * kLayerStride == slots[3].host_ptr);
}

bool run_spill_file_roundtrip(const std::string& dir, bool prefer_direct_io) {
    NvmeKvSpillFile sf;
    NvmeSpillFileOptions opts{};
    opts.dir = dir;
    opts.min_free_disk_bytes = 0u;  // unit test runs on small tmpfs/CI filesystems too
    opts.prefer_direct_io = prefer_direct_io;
    std::string err;
    EXTENSA_ASSERT(sf.open(opts, err));
    EXTENSA_ASSERT(sf.is_open());
    const bool opened_direct = sf.direct_io();

    // Use 80 slices of 16 KiB each (> kNvmeKvUringQd = 64 -> exercises multi-batch io_uring!).
    constexpr uint32_t kNumSlices = 80u;
    constexpr uint64_t kSliceBytes = 16384ull;
    const uint64_t total_bytes = static_cast<uint64_t>(kNumSlices) * kSliceBytes;

    auto* write_buf = static_cast<uint8_t*>(compat::aligned_alloc_bytes(kNvmeKvPageAlign, total_bytes));
    auto* read_buf = static_cast<uint8_t*>(compat::aligned_alloc_bytes(kNvmeKvPageAlign, total_bytes));
    EXTENSA_ASSERT(write_buf != nullptr && read_buf != nullptr);

    for (uint32_t i = 0u; i < kNumSlices; ++i) {
        fill_pattern(write_buf + static_cast<size_t>(i) * kSliceBytes, kSliceBytes, 0xA000u + i);
        EXTENSA_ASSERT(sf.write_bytes(static_cast<uint64_t>(i) * kSliceBytes,
                                      write_buf + static_cast<size_t>(i) * kSliceBytes,
                                      kSliceBytes, err));
    }

    // 1. Scrambled 80-slice aligned batch read (tests multi-batch QD=64 io_uring / Win32 32-deep overlapped).
    std::memset(read_buf, 0, total_bytes);
    std::vector<NvmeReadSlice> slices(kNumSlices);
    for (uint32_t i = 0u; i < kNumSlices; ++i) {
        const uint32_t src_idx = (i * 29u + 7u) % kNumSlices;
        slices[i] = NvmeReadSlice{
            static_cast<uint64_t>(src_idx) * kSliceBytes,
            read_buf + static_cast<size_t>(i) * kSliceBytes,
            kSliceBytes,
        };
    }
    EXTENSA_ASSERT(sf.read_batch(slices.data(), kNumSlices, err));
#ifdef __linux__
    // 80 slices > QD=64 MUST execute at least 2 io_uring batches with 0 silent pread fallbacks.
    EXTENSA_ASSERT(sf.linux_reader().uring_batches() >= 2u);
    EXTENSA_ASSERT(sf.linux_reader().pread_fallbacks() == 0u);
    EXTENSA_ASSERT(!sf.drain_failed());
#endif
    for (uint32_t i = 0u; i < kNumSlices; ++i) {
        const uint32_t src_idx = (i * 29u + 7u) % kNumSlices;
        EXTENSA_ASSERT(std::memcmp(read_buf + static_cast<size_t>(i) * kSliceBytes,
                                   write_buf + static_cast<size_t>(src_idx) * kSliceBytes,
                                   kSliceBytes) == 0);
    }

    // 2. Unaligned host buffer write + unaligned host buffer single & batch read (must bounce cleanly even under O_DIRECT).
    std::vector<uint8_t> unaligned_backing(kSliceBytes + 64u, 0u);
    uint8_t* unaligned_src = unaligned_backing.data() + 13u;
    fill_pattern(unaligned_src, kSliceBytes, 0xBEEF42u);
    const uint64_t ov_off = 3ull * kSliceBytes;
    EXTENSA_ASSERT(sf.write_bytes(ov_off, unaligned_src, kSliceBytes, err));

    std::vector<uint8_t> unaligned_rd_backing(kSliceBytes + 64u, 0u);
    uint8_t* unaligned_dst = unaligned_rd_backing.data() + 29u;
    EXTENSA_ASSERT(sf.read_bytes(ov_off, unaligned_dst, kSliceBytes, err));
    EXTENSA_ASSERT(std::memcmp(unaligned_dst, unaligned_src, kSliceBytes) == 0);

    // Sub-range unaligned offset/len read from an O_DIRECT file (bounced read).
    std::vector<uint8_t> sub_dst(3000u, 0u);
    EXTENSA_ASSERT(sf.read_bytes(ov_off + 333u, sub_dst.data(), sub_dst.size(), err));
    EXTENSA_ASSERT(std::memcmp(sub_dst.data(), unaligned_src + 333u, sub_dst.size()) == 0);

    // Mixed aligned + unaligned batch read.
    std::vector<uint8_t> unaligned_batch_dst(kSliceBytes + 64u, 0u);
    NvmeReadSlice mixed[2] = {
        {0ull, read_buf, kSliceBytes},
        {ov_off, unaligned_batch_dst.data() + 17u, kSliceBytes},
    };
    EXTENSA_ASSERT(sf.read_batch(mixed, 2u, err));
    EXTENSA_ASSERT(std::memcmp(read_buf, write_buf, kSliceBytes) == 0);
    EXTENSA_ASSERT(std::memcmp(unaligned_batch_dst.data() + 17u, unaligned_src, kSliceBytes) == 0);

    // 3. Past-EOF read must fail cleanly (never return silent zeroes).
    err.clear();
    EXTENSA_ASSERT(!sf.read_bytes(total_bytes + 4096ull, read_buf, kSliceBytes, err));
    EXTENSA_ASSERT(!err.empty());

    // 4. Unaligned offset/length write disables O_DIRECT transparently and remains bit-exact.
    std::vector<uint8_t> tiny_src(777u, 0u);
    fill_pattern(tiny_src.data(), tiny_src.size(), 0x777u);
    EXTENSA_ASSERT(sf.write_bytes(total_bytes + 123u, tiny_src.data(), tiny_src.size(), err));
    EXTENSA_ASSERT(!sf.direct_io());
    std::vector<uint8_t> tiny_dst(777u, 0u);
    EXTENSA_ASSERT(sf.read_bytes(total_bytes + 123u, tiny_dst.data(), tiny_dst.size(), err));
    EXTENSA_ASSERT(std::memcmp(tiny_dst.data(), tiny_src.data(), tiny_src.size()) == 0);

    sf.close();
    EXTENSA_ASSERT(!sf.is_open());
    compat::aligned_free_bytes(write_buf);
    compat::aligned_free_bytes(read_buf);
    return opened_direct;
}

#ifdef __linux__
void test_linux_iouring_cancel_and_drain_zero_uaf() {
    // 1. Hard error (-EBADF) + stalled pipe SQE -> cancel_and_drain MUST drain cleanly before returning
    //    and ring must be torn down without UAF.
    {
        int pfd[2] = {-1, -1};
        EXTENSA_ASSERT(::pipe(pfd) == 0);
        const int bad_fd = ::dup(pfd[0]);
        EXTENSA_ASSERT(bad_fd >= 0);
        ::close(bad_fd);  // guaranteed invalid fd -> immediate -EBADF CQE

        NvmeLinuxBatchReader reader;
        reader.set_timeout_ms_for_test(500u);
        uint8_t buf0[64]{};
        uint8_t buf1[64]{};
        // First test hard error with an out-of-range offset on pipe + valid stalled read:
        // Pipe reads with non-zero offset fail or stall; use two reads on pfd[0] with short timeout
        // for pure -ETIME cancel-and-drain, and an EOF pipe for immediate hard_err + stalled SQE!
        ::close(pfd[1]);  // write end closed -> read returns 0 (EOF hard_err) immediately!

        NvmeReadSlice slices[2] = {
            {0u, buf0, sizeof(buf0)},
            {0u, buf1, sizeof(buf1)},
        };
        std::string err;
        EXTENSA_ASSERT(!reader.read_batch(pfd[0], slices, 2u, false, err, false));
        EXTENSA_ASSERT(!err.empty());
        EXTENSA_ASSERT(!reader.drain_failed());
        ::close(pfd[0]);
    }

    // 2. Pure -ETIME timeout on blocking pipe -> cancel_and_drain succeeds cleanly, falls back to pread,
    //    and tears down the ring safely without UAF on stack buffers!
    {
        int pfd[2] = {-1, -1};
        EXTENSA_ASSERT(::pipe(pfd) == 0);
        const int fl = ::fcntl(pfd[0], F_GETFL);
        EXTENSA_ASSERT(fl >= 0 && ::fcntl(pfd[0], F_SETFL, fl | O_NONBLOCK) == 0);
        // Make sure blocking pipe read stalls in io_uring by using a second blocking pipe.
        int bpipe[2] = {-1, -1};
        EXTENSA_ASSERT(::pipe(bpipe) == 0);

        NvmeLinuxBatchReader reader;
        reader.set_timeout_ms_for_test(40u);
        uint8_t b0[32]{};
        uint8_t b1[32]{};
        NvmeReadSlice slices[2] = {
            {0u, b0, sizeof(b0)},
            {0u, b1, sizeof(b1)},
        };
        // Note: after cancel_and_drain succeeds, read_batch falls back to pread(bpipe[0], ...),
        // which immediately returns -ESPIPE on a pipe (fast deterministic error without hanging!).
        std::string err;
        const bool ok = reader.read_batch(bpipe[0], slices, 2u, false, err, false);
        EXTENSA_ASSERT(!ok);
        EXTENSA_ASSERT(reader.ring_failed());
        EXTENSA_ASSERT(!reader.ring_active());
        EXTENSA_ASSERT(!reader.drain_failed());
        EXTENSA_ASSERT(reader.pread_fallbacks() >= 1u);
        ::close(bpipe[0]);
        ::close(bpipe[1]);
        ::close(pfd[0]);
        ::close(pfd[1]);
    }

    // 2b. Partial short-read + stalled SQE timeout -> cancel_and_drain zero-UAF on stack buffers.
    {
        int bpipe[2] = {-1, -1};
        EXTENSA_ASSERT(::pipe(bpipe) == 0);
        const char msg[16] = "0123456789abcde";
        EXTENSA_ASSERT(::write(bpipe[1], msg, sizeof(msg)) == static_cast<ssize_t>(sizeof(msg)));

        NvmeLinuxBatchReader reader;
        reader.set_timeout_ms_for_test(40u);
        uint8_t b0[64]{};
        uint8_t b1[64]{};
        NvmeReadSlice slices[2] = {
            {0u, b0, sizeof(b0)},
            {0u, b1, sizeof(b1)},
        };
        std::string err;
        EXTENSA_ASSERT(!reader.read_batch(bpipe[0], slices, 2u, false, err, false));
        EXTENSA_ASSERT(reader.ring_failed() && !reader.ring_active() && !reader.drain_failed());
        ::close(bpipe[0]);
        ::close(bpipe[1]);
    }

    // 3. off_t overflow guard on single pread.
    {
        NvmeLinuxBatchReader reader;
        uint8_t b[16]{};
        std::string err;
        EXTENSA_ASSERT(!reader.read_single_pread(0, static_cast<uint64_t>(std::numeric_limits<off_t>::max()),
                                                 b, sizeof(b), false, err, false));
        EXTENSA_ASSERT(err.find("overflow") != std::string::npos);
    }
}
#endif

}  // namespace

void test_core_nvme_kv_spill() {
    test_alignment_and_sizing_helpers();
    test_three_phase_staging_atomicity();

    // 1. Standard TempDir (tmpfs on Linux -> exercises buffered + sync_file_range + DONTNEED fallback;
    //    Windows -> overlapped CreateFileA without FILE_ATTRIBUTE_TEMPORARY).
    bool tmp_direct = false;
    {
        extensa::tests::TempDir tmp("extensa-core-nvme-tmp");
        tmp_direct = run_spill_file_roundtrip(tmp.path().string(), /*prefer_direct_io=*/true);
        (void)run_spill_file_roundtrip(tmp.path().string(), /*prefer_direct_io=*/false);
    }

    // 2. Real disk filesystem under cache root (exercises genuine Linux O_DIRECT + COOP_TASKRUN io_uring
    //    when cache root is on ext4/btrfs/xfs, and falls back gracefully on tmpfs-only containers).
    bool disk_direct = false;
    {
        const auto root = extensa::extensa_cache_root();
        if (!root.empty()) {
            const auto disk_dir =
                root / "extensa" / ("test-nvme-spill-" + std::to_string(compat::current_pid()));
            std::error_code ec;
            std::filesystem::create_directories(disk_dir, ec);
            if (!ec) {
                disk_direct = run_spill_file_roundtrip(disk_dir.string(), /*prefer_direct_io=*/true);
                std::filesystem::remove_all(disk_dir, ec);
            }
        }
    }

#ifdef __linux__
    test_linux_iouring_cancel_and_drain_zero_uaf();
#endif
    std::printf("[PASS] test_core_nvme_kv_spill (disk_direct_io=%d tmp_direct_io=%d)\n",
                disk_direct ? 1 : 0, tmp_direct ? 1 : 0);
}
