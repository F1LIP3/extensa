// Phase 1 NVMe Cold-KV Spill CPU-only unit tests (HorizonKV A/B + cross-layer stage pool fix).
// Directly exercises the production helpers in include/extensa/models/qwen4_moe/nvme_spill.hpp
// and src/models/qwen4_moe/engine_init.cpp with zero GPU/CUDA dependency.

#include "../support/temp_dir.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/nvme_kv_spill.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/nvme_spill.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifdef __linux__
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace extensa::tests {

using extensa::models::qwen4_moe::compute_nvme_stage_target_slots;
using extensa::models::qwen4_moe::kMaxProactiveNvmeStageSlots;
using extensa::models::qwen4_moe::kNvmePageAlign;
using extensa::models::qwen4_moe::nvme_align_covering_range;
using extensa::models::qwen4_moe::nvme_slot_from_array;
using extensa::models::qwen4_moe::nvme_stage_phase_a_reserve;
using extensa::models::qwen4_moe::nvme_stage_phase_b_rollback;
using extensa::models::qwen4_moe::nvme_stage_phase_c_commit;
using extensa::models::qwen4_moe::NvmePendingStageRead;
using extensa::models::qwen4_moe::NvmeStageSlot;
using extensa::models::qwen4_moe::NvmeWriteEvictTracker;
using extensa::models::qwen4_moe::Qwen4A3BShape;
namespace kernels = extensa::models::qwen4_moe::kernels;

void test_nvme_spill_page_cache_alignment_and_lag_cpu() {
    using KV = kernels::QsaKvView;

    // 1. Covering 4 KiB range helper: handles zero-length, aligned, 512 B-unaligned INT4/INT8 slices, and overflow.
    {
        const auto empty = nvme_align_covering_range(12345ull, 0ull);
        EXTENSA_ASSERT(empty.empty() && empty.offset == 0ull && empty.length == 0ull);

        const auto exact = nvme_align_covering_range(8192ull, 16384ull);
        EXTENSA_ASSERT(exact.offset == 8192ull && exact.length == 16384ull);

        // INT4 layer slice: kQ4LayerStride = 623,104 B (% 4096 == 512).
        // Layer 1 starts at 623,104 (offset % 4096 == 512) and ends at 1,246,208 (end % 4096 == 1024).
        const uint64_t l1_off = KV::kQ4LayerStride;
        const auto l1 = nvme_align_covering_range(l1_off, KV::kQ4LayerStride);
        EXTENSA_ASSERT((l1.offset % kNvmePageAlign) == 0ull);
        EXTENSA_ASSERT((l1.length % kNvmePageAlign) == 0ull);
        EXTENSA_ASSERT(l1.offset <= l1_off);
        EXTENSA_ASSERT(l1.offset + l1.length >= l1_off + KV::kQ4LayerStride);
        EXTENSA_ASSERT(l1_off - l1.offset < kNvmePageAlign);
        EXTENSA_ASSERT((l1.offset + l1.length) - (l1_off + KV::kQ4LayerStride) < kNvmePageAlign);
        EXTENSA_ASSERT(l1.offset == 622592ull && l1.offset + l1.length == 1249280ull);

        // INT8 layer slice: kI8Fp8LayerStride = 1,114,624 B (% 4096 == 512).
        const uint64_t i8_off = 3ull * KV::kI8Fp8LayerStride;
        const auto i8 = nvme_align_covering_range(i8_off, KV::kI8Fp8LayerStride);
        EXTENSA_ASSERT((i8.offset % kNvmePageAlign) == 0ull && (i8.length % kNvmePageAlign) == 0ull);
        EXTENSA_ASSERT(i8.offset <= i8_off && i8.offset + i8.length >= i8_off + KV::kI8Fp8LayerStride);

        // Near-UINT64_MAX overflow safety.
        const auto hi = nvme_align_covering_range(UINT64_MAX - 8000ull, 100000ull);
        EXTENSA_ASSERT((hi.offset % kNvmePageAlign) == 0ull);
        EXTENSA_ASSERT((hi.length % kNvmePageAlign) == 0ull);
    }

    // 2. Rolling lagged write eviction across unaligned INT4 pages (6,231,040 B, % 4096 == 1024).
    // Verifies zero dirty or 4 KiB straddle-page leaks across consecutive sequential spills.
    {
        NvmeWriteEvictTracker tr;
        const uint64_t P = KV::kQ4PageBytes;  // 6,231,040 B (% 4096 == 1024)
        EXTENSA_ASSERT((P % kNvmePageAlign) == 1024ull);

        // Write 0: [0, P) -> lagged, no wait/evict yet.
        const auto a0 = tr.on_write(0ull, P);
        EXTENSA_ASSERT(a0.wait_range.empty() && a0.evict_range.empty());
        EXTENSA_ASSERT(tr.prev_write_end == P && tr.evicted_prefix_end == 0ull);

        // Write 1: [P, 2P) -> waits & evicts cumulative prefix [0, floor_4k(P)) = [0, 6230016).
        const auto a1 = tr.on_write(P, P);
        const uint64_t f1 = P & ~(kNvmePageAlign - 1ull);
        EXTENSA_ASSERT(a1.wait_range.offset == 0ull && a1.wait_range.length == f1);
        EXTENSA_ASSERT(a1.evict_range.offset == 0ull && a1.evict_range.length == f1);
        EXTENSA_ASSERT((a1.evict_range.length % kNvmePageAlign) == 0ull);
        EXTENSA_ASSERT(tr.evicted_prefix_end == f1);

        // Write 2: [2P, 3P) -> waits on [f1, floor_4k(2P)) (starts right at the straddle page f1!)
        // and evicts cumulative [0, floor_4k(2P)).
        const auto a2 = tr.on_write(2ull * P, P);
        const uint64_t f2 = (2ull * P) & ~(kNvmePageAlign - 1ull);
        EXTENSA_ASSERT(a2.wait_range.offset == f1 && a2.wait_range.length == f2 - f1);
        EXTENSA_ASSERT(a2.evict_range.offset == 0ull && a2.evict_range.length == f2);
        EXTENSA_ASSERT(f2 > P);  // Covers the straddle page [f1, f1 + 4096) completely!

        // Write 3 & Write 4: after 4 pages (4 * 1024 == 4096), floor_4k(4P) == 4P exactly.
        const auto a3 = tr.on_write(3ull * P, P);
        const uint64_t f3 = (3ull * P) & ~(kNvmePageAlign - 1ull);
        EXTENSA_ASSERT(a3.wait_range.offset == f2 && a3.wait_range.length == f3 - f2);
        EXTENSA_ASSERT(a3.evict_range.offset == 0ull && a3.evict_range.length == f3);

        const auto a4 = tr.on_write(4ull * P, P);
        EXTENSA_ASSERT(a4.evict_range.offset == 0ull && a4.evict_range.length == 4ull * P);
        EXTENSA_ASSERT(tr.evicted_prefix_end == 4ull * P);

        // Out-of-order overwrite (e.g. write_live_kv_page rewriting slot 1):
        // must immediately wait & evict the covering 4 KiB range without regressing prev_write_end.
        const auto ov = tr.on_write(P, P);
        const auto cov = nvme_align_covering_range(P, P);
        EXTENSA_ASSERT(ov.wait_range.offset == cov.offset && ov.wait_range.length == cov.length);
        EXTENSA_ASSERT(ov.evict_range.offset == cov.offset && ov.evict_range.length == cov.length);
        EXTENSA_ASSERT(tr.prev_write_end == 5ull * P);
    }

    // 3. Sub-4 KiB sequential writes accumulate cleanly until crossing a 4 KiB boundary.
    {
        NvmeWriteEvictTracker tr;
        for (uint64_t i = 0u; i < 4u; ++i) {
            const auto a = tr.on_write(i * 1000ull, 1000ull);
            EXTENSA_ASSERT(a.evict_range.empty());
        }
        // prev_write_end is now 4000; next write [4000, 5000) still has floor_4k(4000) == 0.
        const auto a4 = tr.on_write(4000ull, 1000ull);
        EXTENSA_ASSERT(a4.evict_range.empty());
        // Now prev_write_end == 5000 -> next write evicts [0, 4096).
        const auto a5 = tr.on_write(5000ull, 1000ull);
        EXTENSA_ASSERT(a5.wait_range.offset == 0ull && a5.wait_range.length == 4096ull);
        EXTENSA_ASSERT(a5.evict_range.offset == 0ull && a5.evict_range.length == 4096ull);
    }
}

void test_nvme_stage_pool_sizing_and_multilayer_cpu() {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    const uint64_t kQ4Stride = KV::kQ4LayerStride;
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint64_t kMiB = 1ull << 20;

    // 1. Small spill (4 spilled pages -> 40 total (page, layer) slices <= 64): stays at 64 slots.
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(4u, 4u, 0u, kQ4Stride, 16ull * kGiB) == 64u);

    // 2. Medium spill (116 spilled pages, 24 needed/layer -> 240 cross-layer slices): grows to 256 slots!
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(24u, 116u, 64u, kQ4Stride, 16ull * kGiB) == 256u);

    // 3. Large spill (500 spilled pages, 40 needed/layer -> 400 desired): capped at kMaxProactiveNvmeStageSlots (320).
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(40u, 500u, 64u, kQ4Stride, 16ull * kGiB) ==
                   kMaxProactiveNvmeStageSlots);

    // 4. Tight host RAM (2.6 GiB <= 3.0 GiB safe floor): 0 extra proactive chunks -> never worsens OOM pressure!
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(24u, 116u, 64u, kQ4Stride, 2662ull * kMiB) == 64u);

    // 5. Moderate host RAM (3.25 GiB -> surplus 256 MiB -> 25% = 64 MiB -> 1 extra INT4 chunk of 43.4 MiB): 64 -> 128.
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(24u, 116u, 64u, kQ4Stride, 3328ull * kMiB) == 128u);

    // 6. Unknown MemAvailable (0): conservative cap of 2 chunks (128).
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(24u, 116u, 64u, kQ4Stride, 0ull) == 128u);

    // 7. Mandatory single-layer correctness floor (n_needed = 400 > 320, even under tight RAM): must return 448.
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(400u, 500u, 64u, kQ4Stride, 2662ull * kMiB) == 448u);

    // 7b. Overflow & zero-division hardening (huge chunk_slots / zero args / huge layer_stride).
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(0u, 100u, 64u, kQ4Stride, 16ull * kGiB) == 64u);
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(10u, 100u, 64u, kQ4Stride, 16ull * kGiB, 0u, 64u) == 64u);
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(10u, 100u, 64u, kQ4Stride, 16ull * kGiB, 10u, 0u) == 64u);
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(10u, 100u, 64u, UINT64_MAX / 2ull, 16ull * kGiB) == 64u);
    EXTENSA_ASSERT(compute_nvme_stage_target_slots(1u, 100u, 0u, kQ4Stride, 0ull, 10u, 0x90000000u, 0xA0000000u) ==
                   0x90000000u);

    // 8. End-to-end 10-layer LRU staging simulation proving cross-layer thrashing is eliminated.
    auto run_multilayer_sim = [](uint32_t pool_slots, uint32_t n_needed_per_layer,
                                 uint32_t& out_tok0_misses, uint32_t& out_tok1_misses,
                                 uint32_t& out_tok2_misses) {
        constexpr uint32_t kNumPages = 128u;
        constexpr uint32_t kLayers = S::kNumQsaLayers;
        constexpr uint64_t kLayerStride = 64u;
        constexpr uint64_t kPageBytes = kLayerStride * kLayers;

        std::vector<uint8_t> backing((pool_slots + kLayers) * kLayerStride, 0u);
        std::vector<NvmeStageSlot> slots(pool_slots);
        for (uint32_t i = 0u; i < pool_slots; ++i) {
            slots[i].host_ptr = backing.data() + static_cast<size_t>((kLayers - 1u) + i) * kLayerStride;
            slots[i].chunk_dev_base = backing.data();
            slots[i].local_idx = i;
        }
        std::vector<int32_t> page_nvme_slots(kNumPages, -1);
        for (uint32_t p = 0u; p < kNumPages; ++p) page_nvme_slots[p] = static_cast<int32_t>(p);
        std::vector<int32_t> page_layer_to_slot(static_cast<size_t>(kNumPages) * kLayers, -1);
        std::vector<uint8_t*> h_kv_page_ptrs(kNumPages, nullptr);
        uint64_t stage_gen = 0u;
        uint64_t lru_tick = 0u;
        uint64_t total_reads = 0u;

        uint32_t token_misses[3]{};
        for (uint32_t tok = 0u; tok < 3u; ++tok) {
            for (uint32_t ql = 0u; ql < kLayers; ++ql) {
                ++stage_gen;
                uint32_t miss_pages[kNumPages];
                uint32_t n_miss = 0u;
                for (uint32_t i = 0u; i < n_needed_per_layer; ++i) {
                    const uint32_t pid = 10u + i;
                    const size_t key = static_cast<size_t>(pid) * kLayers + ql;
                    const int32_t s_idx = page_layer_to_slot[key];
                    if (s_idx >= 0) {
                        auto& sl = slots[static_cast<size_t>(s_idx)];
                        sl.pinned_gen = stage_gen;
                        sl.last_used = ++lru_tick;
                        h_kv_page_ptrs[pid] =
                            sl.chunk_dev_base + static_cast<size_t>((kLayers - 1u) + sl.local_idx - ql) * kLayerStride;
                    } else {
                        miss_pages[n_miss++] = pid;
                    }
                }
                token_misses[tok] += n_miss;
                if (n_miss > 0u) {
                    NvmePendingStageRead pending[kNumPages];
                    const uint32_t nr = nvme_stage_phase_a_reserve(
                        miss_pages, n_miss, ql, kLayers, kPageBytes, kLayerStride,
                        stage_gen, kNumPages, page_nvme_slots.data(), &nvme_slot_from_array,
                        slots, page_layer_to_slot, h_kv_page_ptrs.data(), pending);
                    EXTENSA_ASSERT(nr == n_miss);
                    nvme_stage_phase_c_commit(pending, nr, ql, kLayers, kLayerStride,
                                              stage_gen, lru_tick, total_reads,
                                              slots, page_layer_to_slot, h_kv_page_ptrs.data());
                }
            }
        }
        out_tok0_misses = token_misses[0];
        out_tok1_misses = token_misses[1];
        out_tok2_misses = token_misses[2];
    };

    // Old 64-slot pool thrashes 100% on tokens 1 and 2 when n_needed = 24.
    uint32_t old_m0 = 0, old_m1 = 0, old_m2 = 0;
    run_multilayer_sim(64u, 24u, old_m0, old_m1, old_m2);
    EXTENSA_ASSERT(old_m0 == 240u && old_m1 == 240u && old_m2 == 240u);

    // Fixed RAM-aware pool sizing (256 slots) eliminates cross-layer thrashing completely (0 misses on tokens 1 & 2!).
    const uint32_t sized_slots = compute_nvme_stage_target_slots(24u, 116u, 64u, kQ4Stride, 16ull * kGiB);
    EXTENSA_ASSERT(sized_slots == 256u);
    uint32_t new_m0 = 0, new_m1 = 0, new_m2 = 0;
    run_multilayer_sim(sized_slots, 24u, new_m0, new_m1, new_m2);
    EXTENSA_ASSERT(new_m0 == 240u && new_m1 == 0u && new_m2 == 0u);
}

void test_nvme_spill_phase_b_error_rollback_cpu() {
    using S = Qwen4A3BShape;
    constexpr uint32_t kNumPages = 16u;
    constexpr uint32_t kLayers = S::kNumQsaLayers;
    constexpr uint32_t kPoolSlots = 4u;
    constexpr uint64_t kLayerStride = 128u;
    constexpr uint64_t kPageBytes = kLayerStride * kLayers;

    std::vector<uint8_t> backing((kPoolSlots + kLayers) * kLayerStride, 0u);
    std::vector<NvmeStageSlot> slots(kPoolSlots);
    for (uint32_t i = 0u; i < kPoolSlots; ++i) {
        slots[i].host_ptr = backing.data() + static_cast<size_t>((kLayers - 1u) + i) * kLayerStride;
        slots[i].chunk_dev_base = backing.data();
        slots[i].local_idx = i;
    }
    std::vector<int32_t> page_nvme_slots(kNumPages, -1);
    for (uint32_t p = 0u; p < kNumPages; ++p) page_nvme_slots[p] = static_cast<int32_t>(p);
    std::vector<int32_t> page_layer_to_slot(static_cast<size_t>(kNumPages) * kLayers, -1);
    std::vector<uint8_t*> h_kv_page_ptrs(kNumPages, nullptr);
    uint64_t stage_gen = 1u;
    uint64_t lru_tick = 0u;
    uint64_t total_reads = 0u;

    // Seed 3 valid live entries: (pid=2, ql=0), (pid=3, ql=0), (pid=4, ql=1).
    {
        const uint32_t m0[2] = {2u, 3u};
        NvmePendingStageRead p0[2];
        const uint32_t n0 = nvme_stage_phase_a_reserve(
            m0, 2u, 0u, kLayers, kPageBytes, kLayerStride, stage_gen, kNumPages,
            page_nvme_slots.data(), &nvme_slot_from_array, slots, page_layer_to_slot, h_kv_page_ptrs.data(), p0);
        nvme_stage_phase_c_commit(p0, n0, 0u, kLayers, kLayerStride, stage_gen, lru_tick, total_reads,
                                  slots, page_layer_to_slot, h_kv_page_ptrs.data());
        ++stage_gen;
        const uint32_t m1[1] = {4u};
        NvmePendingStageRead p1[1];
        const uint32_t n1 = nvme_stage_phase_a_reserve(
            m1, 1u, 1u, kLayers, kPageBytes, kLayerStride, stage_gen, kNumPages,
            page_nvme_slots.data(), &nvme_slot_from_array, slots, page_layer_to_slot, h_kv_page_ptrs.data(), p1);
        nvme_stage_phase_c_commit(p1, n1, 1u, kLayers, kLayerStride, stage_gen, lru_tick, total_reads,
                                  slots, page_layer_to_slot, h_kv_page_ptrs.data());
    }
    EXTENSA_ASSERT(total_reads == 3u);
    EXTENSA_ASSERT(page_layer_to_slot[2u * kLayers + 0u] == 0);
    EXTENSA_ASSERT(page_layer_to_slot[3u * kLayers + 0u] == 1);
    EXTENSA_ASSERT(page_layer_to_slot[4u * kLayers + 1u] == 2);

    // Next staging call on layer 0: pid=3 is a HIT (pinned), pids 5 & 6 are MISSES.
    // Pool has 4 slots: slot 3 is empty, slot 0 holds LRU (pid=2, ql=0) -> gets evicted.
    // Slot 1 holds HIT (pid=3, ql=0), slot 2 holds newer (pid=4, ql=1).
    ++stage_gen;
    slots[1].pinned_gen = stage_gen;
    slots[1].last_used = ++lru_tick;
    const uint32_t misses[2] = {5u, 6u};
    NvmePendingStageRead pending[2];
    const uint32_t nr = nvme_stage_phase_a_reserve(
        misses, 2u, 0u, kLayers, kPageBytes, kLayerStride, stage_gen, kNumPages,
        page_nvme_slots.data(), &nvme_slot_from_array, slots, page_layer_to_slot, h_kv_page_ptrs.data(), pending);
    EXTENSA_ASSERT(nr == 2u);
    EXTENSA_ASSERT(pending[0].victim_idx == 3 && pending[1].victim_idx == 0);

    // Simulate Phase B I/O failure -> rollback WITHOUT calling Phase C.
    nvme_stage_phase_b_rollback(pending, nr, slots);

    // Verify invariants:
    // - Failed miss pages 5 & 6 MUST NOT appear in page_layer_to_slot or h_kv_page_ptrs.
    EXTENSA_ASSERT(page_layer_to_slot[5u * kLayers + 0u] == -1);
    EXTENSA_ASSERT(page_layer_to_slot[6u * kLayers + 0u] == -1);
    EXTENSA_ASSERT(h_kv_page_ptrs[5u] == nullptr && h_kv_page_ptrs[6u] == nullptr);
    // - Evicted slot 0 (old pid=2, ql=0) and unused slot 3 are completely detached & clean.
    EXTENSA_ASSERT(page_layer_to_slot[2u * kLayers + 0u] == -1);
    EXTENSA_ASSERT(h_kv_page_ptrs[2u] == nullptr);
    EXTENSA_ASSERT(slots[0].page_id == -1 && slots[0].qsa_layer == -1 && slots[0].pinned_gen == 0u);
    EXTENSA_ASSERT(slots[3].page_id == -1 && slots[3].qsa_layer == -1 && slots[3].pinned_gen == 0u);
    // - Untouched live entries (pid=3, ql=0) and (pid=4, ql=1) are 100% intact.
    EXTENSA_ASSERT(page_layer_to_slot[3u * kLayers + 0u] == 1 && slots[1].page_id == 3 && slots[1].qsa_layer == 0);
    EXTENSA_ASSERT(page_layer_to_slot[4u * kLayers + 1u] == 2 && slots[2].page_id == 4 && slots[2].qsa_layer == 1);
    EXTENSA_ASSERT(total_reads == 3u);

    // - Subsequent retry succeeds cleanly and reuses the rolled-back slots (0 & 3).
    ++stage_gen;
    slots[1].pinned_gen = stage_gen;
    const uint32_t nr2 = nvme_stage_phase_a_reserve(
        misses, 2u, 0u, kLayers, kPageBytes, kLayerStride, stage_gen, kNumPages,
        page_nvme_slots.data(), &nvme_slot_from_array, slots, page_layer_to_slot, h_kv_page_ptrs.data(), pending);
    EXTENSA_ASSERT(nr2 == 2u);
    nvme_stage_phase_c_commit(pending, nr2, 0u, kLayers, kLayerStride, stage_gen, lru_tick, total_reads,
                              slots, page_layer_to_slot, h_kv_page_ptrs.data());
    EXTENSA_ASSERT(page_layer_to_slot[5u * kLayers + 0u] >= 0);
    EXTENSA_ASSERT(page_layer_to_slot[6u * kLayers + 0u] >= 0);
    EXTENSA_ASSERT(h_kv_page_ptrs[5u] != nullptr && h_kv_page_ptrs[6u] != nullptr);
    EXTENSA_ASSERT(total_reads == 5u);
}

#ifdef __linux__
void test_nvme_spill_linux_iouring_and_fallback_cpu() {
    const TempDir temp("extensa-nvme-uring-test");
    const auto path = temp.path() / "spill.tmp";
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    EXTENSA_ASSERT(fd >= 0);
    (void) ::unlink(path.c_str());  // Unlinked fd: exact same lifecycle as production spill file!
    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);

    // Use 512 B-unaligned stride (12,800 B, % 4096 == 512) matching INT4/INT8 layer_stride alignment.
    constexpr uint32_t kNumSlices = 70u;  // > kNvmeSpillUringQd (64) to exercise multi-batch splitting!
    constexpr uint64_t kSliceBytes = 12800ull;
    EXTENSA_ASSERT((kSliceBytes % kNvmePageAlign) == 512ull);

    auto expected_byte = [](uint32_t slice_idx, uint64_t off) -> uint8_t {
        return static_cast<uint8_t>(((slice_idx * 97u) ^ static_cast<uint32_t>(off * 131u + (off >> 7))) & 0xFFu);
    };

    // Write all 70 slices with rolling lagged sync_file_range + POSIX_FADV_DONTNEED.
    NvmeWriteEvictTracker evict_tr;
    std::vector<uint8_t> wbuf(static_cast<size_t>(kSliceBytes));
    for (uint32_t s = 0u; s < kNumSlices; ++s) {
        for (uint64_t j = 0u; j < kSliceBytes; ++j) wbuf[static_cast<size_t>(j)] = expected_byte(s, j);
        const uint64_t off = static_cast<uint64_t>(s) * kSliceBytes;
        uint64_t done = 0u;
        while (done < kSliceBytes) {
            const ssize_t w = ::pwrite(fd, wbuf.data() + done, kSliceBytes - done, static_cast<off_t>(off + done));
            if (w < 0 && errno == EINTR) continue;
            EXTENSA_ASSERT(w > 0);
            done += static_cast<uint64_t>(w);
        }
        (void) ::sync_file_range(fd, static_cast<off_t>(off), static_cast<off_t>(kSliceBytes), SYNC_FILE_RANGE_WRITE);
        const auto act = evict_tr.on_write(off, kSliceBytes);
        if (!act.wait_range.empty()) {
            (void) ::sync_file_range(fd, static_cast<off_t>(act.wait_range.offset),
                                     static_cast<off_t>(act.wait_range.length),
                                     SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
            (void) ::posix_fadvise(fd, static_cast<off_t>(act.evict_range.offset),
                                   static_cast<off_t>(act.evict_range.length), POSIX_FADV_DONTNEED);
        }
    }

    NvmeLinuxBatchReader reader;
    std::string err;

    // 1. Multi-miss parallel batch (> 64 slices = 2 batches: 64 + 6) in scrambled order.
    std::vector<uint8_t> rbuf(static_cast<size_t>(kNumSlices) * static_cast<size_t>(kSliceBytes), 0xAAu);
    std::vector<NvmeReadSlice> slices(kNumSlices);
    for (uint32_t i = 0u; i < kNumSlices; ++i) {
        const uint32_t s = (i * 29u + 7u) % kNumSlices;
        slices[i] = NvmeReadSlice{
            static_cast<uint64_t>(s) * kSliceBytes,
            rbuf.data() + static_cast<size_t>(i) * static_cast<size_t>(kSliceBytes),
            kSliceBytes,
        };
    }
    EXTENSA_ASSERT_MSG(reader.read_batch(fd, slices.data(), kNumSlices, /*evict_page_cache=*/true, err), err.c_str());
    for (uint32_t i = 0u; i < kNumSlices; ++i) {
        const uint32_t s = (i * 29u + 7u) % kNumSlices;
        const uint8_t* got = rbuf.data() + static_cast<size_t>(i) * static_cast<size_t>(kSliceBytes);
        for (uint64_t j = 0u; j < kSliceBytes; ++j) {
            EXTENSA_ASSERT(got[j] == expected_byte(s, j));
        }
    }
    // Either io_uring succeeded across 2 batches (normal Linux kernel) or transparently fell back to pread (restricted sandbox).
    EXTENSA_ASSERT((reader.ring_active() && reader.uring_batches() >= 2u) ||
                   (reader.ring_failed() && reader.pread_fallbacks() >= 1u));

    // 2. Single-slice read (count == 1) takes direct pread path without incrementing uring_batches().
    const uint64_t batches_before = reader.uring_batches();
    std::vector<uint8_t> single_buf(static_cast<size_t>(kSliceBytes), 0x55u);
    const NvmeReadSlice one{5ull * kSliceBytes, single_buf.data(), kSliceBytes};
    EXTENSA_ASSERT_MSG(reader.read_batch(fd, &one, 1u, /*evict_page_cache=*/true, err), err.c_str());
    EXTENSA_ASSERT(reader.uring_batches() == batches_before);
    for (uint64_t j = 0u; j < kSliceBytes; ++j) {
        EXTENSA_ASSERT(single_buf[static_cast<size_t>(j)] == expected_byte(5u, j));
    }

    // 3. Truncated / EOF read in multi-miss batch MUST fail cleanly (partial short read at EOF + pure EOF).
    {
        const uint64_t file_size = static_cast<uint64_t>(kNumSlices) * kSliceBytes;
        std::vector<uint8_t> bad_a(static_cast<size_t>(kSliceBytes), 0u);
        std::vector<uint8_t> bad_b(static_cast<size_t>(kSliceBytes), 0u);
        const NvmeReadSlice bad_slices[2] = {
            NvmeReadSlice{file_size - 512ull, bad_a.data(), kSliceBytes},  // straddles EOF -> short read -> EOF fail
            NvmeReadSlice{file_size + 4096ull, bad_b.data(), kSliceBytes}, // past EOF -> 0 bytes -> EOF fail
        };
        err.clear();
        EXTENSA_ASSERT(!reader.read_batch(fd, bad_slices, 2u, /*evict_page_cache=*/true, err));
        EXTENSA_ASSERT(!err.empty());
    }

    // 4. Forced io_uring fallback -> pread completes multi-miss batch bit-exactly.
    {
        reader.force_pread_fallback_for_test(true);
        EXTENSA_ASSERT(!reader.ring_active() && reader.ring_failed());
        const uint64_t fb_before = reader.pread_fallbacks();
        std::fill(rbuf.begin(), rbuf.end(), 0xCCu);
        err.clear();
        EXTENSA_ASSERT_MSG(reader.read_batch(fd, slices.data(), 16u, /*evict_page_cache=*/true, err), err.c_str());
        EXTENSA_ASSERT(reader.pread_fallbacks() == fb_before + 1u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t s = (i * 29u + 7u) % kNumSlices;
            const uint8_t* got = rbuf.data() + static_cast<size_t>(i) * static_cast<size_t>(kSliceBytes);
            for (uint64_t j = 0u; j < kSliceBytes; ++j) {
                EXTENSA_ASSERT(got[j] == expected_byte(s, j));
            }
        }
    }

    // 5. Regression: mixed hard error + stalled SQE in one io_uring batch MUST fail immediately,
    // cancel and drain remaining in-flight SQEs cleanly (so buffers are never written after return),
    // and NEVER fall into timed_out fallback and return true.
    {
        int pfd[2]{-1, -1};
        if (::pipe(pfd) == 0) {
            NvmeLinuxBatchReader pipe_reader;
            pipe_reader.set_timeout_ms_for_test(100u);
            uint8_t b0[64]{};
            uint8_t b1[64]{};
            std::memset(b1, 0xA5, sizeof(b1));
            // Non-zero offset (4096) on a pipe returns immediate -ESPIPE (hard_err);
            // offset -1 blocks on empty pipe until cancelled and drained before ring teardown.
            const NvmeReadSlice mixed[2] = {
                NvmeReadSlice{4096ull, b0, sizeof(b0)},
                NvmeReadSlice{static_cast<uint64_t>(-1), b1, sizeof(b1)},
            };
            err.clear();
            const bool ok = pipe_reader.read_batch(pfd[0], mixed, 2u, /*evict_page_cache=*/false, err);
            EXTENSA_ASSERT(!ok);
            EXTENSA_ASSERT(!err.empty());
            // When io_uring ran (not pre-failed in sandbox), ring must be torn down after cancel+drain.
            EXTENSA_ASSERT(!pipe_reader.ring_active());
            // Write into the pipe write-end after return: if the stalled SQE was properly cancelled
            // and drained, no lingering kernel io-wq read can overwrite b1.
            uint8_t payload[64];
            std::memset(payload, 0x5A, sizeof(payload));
            const ssize_t wr = ::write(pfd[1], payload, sizeof(payload));
            EXTENSA_ASSERT(wr == static_cast<ssize_t>(sizeof(payload)));
            for (uint8_t byte : b1) {
                EXTENSA_ASSERT(byte == 0xA5u);
            }
            ::close(pfd[0]);
            ::close(pfd[1]);
        }
    }

    // 5b. Regression: pure stalled io_uring batch hits -ETIME timeout, cancels+drains SQEs,
    // tears down ring, and falls back to pread without leaving lingering kernel writes.
    {
        int pfd[2]{-1, -1};
        if (::pipe(pfd) == 0) {
            NvmeLinuxBatchReader stall_reader;
            stall_reader.set_timeout_ms_for_test(40u);
            uint8_t b0[64]{};
            uint8_t b1[64]{};
            std::memset(b0, 0xA5, sizeof(b0));
            std::memset(b1, 0xA5, sizeof(b1));
            const NvmeReadSlice stalled[2] = {
                NvmeReadSlice{static_cast<uint64_t>(-1), b0, sizeof(b0)},
                NvmeReadSlice{static_cast<uint64_t>(-1), b1, sizeof(b1)},
            };
            err.clear();
            const bool ok = stall_reader.read_batch(pfd[0], stalled, 2u, /*evict_page_cache=*/false, err);
            EXTENSA_ASSERT(!ok);
            EXTENSA_ASSERT(!err.empty());
            EXTENSA_ASSERT(!stall_reader.ring_active() && stall_reader.ring_failed());
            EXTENSA_ASSERT(stall_reader.pread_fallbacks() >= 1u);
            uint8_t payload[64];
            std::memset(payload, 0x5A, sizeof(payload));
            const ssize_t wr = ::write(pfd[1], payload, sizeof(payload));
            EXTENSA_ASSERT(wr == static_cast<ssize_t>(sizeof(payload)));
            for (uint8_t byte : b0) EXTENSA_ASSERT(byte == 0xA5u);
            for (uint8_t byte : b1) EXTENSA_ASSERT(byte == 0xA5u);
            ::close(pfd[0]);
            ::close(pfd[1]);
        }
    }

    // 6. Regression: off_t overflow guard rejects out-of-range offset cleanly without negative off_t UB.
    {
        uint8_t b[16]{};
        err.clear();
        const bool ok = reader.read_single_pread(fd, UINT64_MAX - 8ull, b, sizeof(b),
                                                 /*evict_page_cache=*/true, err);
        EXTENSA_ASSERT(!ok && !err.empty());
    }

    reader.close();
    ::close(fd);
}
#endif

void test_nvme_spill_cpu() {
    test_nvme_spill_page_cache_alignment_and_lag_cpu();
    test_nvme_stage_pool_sizing_and_multilayer_cpu();
    test_nvme_spill_phase_b_error_rollback_cpu();
#ifdef __linux__
    test_nvme_spill_linux_iouring_and_fallback_cpu();
#endif
    std::printf("[PASS] nvme_spill_cpu (page-cache alignment & lag, cross-layer pool sizing, 3-phase rollback, Linux io_uring + pread fallback)\n");
}

}  // namespace extensa::tests
