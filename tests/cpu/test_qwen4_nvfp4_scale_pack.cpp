#include "../support/scoped_env.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../support/nvfp4_scale_fixture.hpp"

namespace extensa::tests::nvfp4_scale {

bool test_nvfp4_scale_pack_unpack() {
    std::printf("[nvfp4_scale] 1. SC6 pack/unpack bit-exactness + outlier...\n");
    // Exhaustive sliding 64-value windows across ALL 128 UE4M3 values [0x00..0x7F].
    for (uint32_t base = 0; base <= 64u; ++base) {
        uint8_t src[64], packed[48], unpacked[64];
        for (uint32_t i = 0; i < 64u; ++i) src[i] = static_cast<uint8_t>(base + i);
        const auto sr = ops::sc6_scan_scales(src, 64u);
        if (!sr.fits_sc6 || sr.min_val != base || sr.max_val != base + 63u) {
            std::fprintf(stderr, "FAIL: sc6_scan_scales window base=%u\n", base);
            return false;
        }
        const bool expect_normal = (base >= 0x08u && (base + 63u) <= 0x7Eu);
        if (sr.all_normal != expect_normal) {
            std::fprintf(stderr, "FAIL: sc6_scan_scales all_normal mismatch base=%u\n", base);
            return false;
        }
        ops::sc6_pack_scales(src, 64u, sr.min_val, packed);
        ops::sc6_unpack_scales(packed, 64u, sr.min_val, unpacked);
        if (std::memcmp(src, unpacked, 64u) != 0) {
            std::fprintf(stderr, "FAIL: sc6 unpack mismatch at base=%u\n", base);
            return false;
        }
    }

    // Outlier span == 64 must be rejected by sc6_scan_scales.
    {
        uint8_t out_arr[64];
        std::memset(out_arr, 0x20, sizeof(out_arr));
        out_arr[0] = 0x10u;
        out_arr[33] = 0x50u;  // span = 64 > 63
        const auto sr = ops::sc6_scan_scales(out_arr, sizeof(out_arr));
        if (sr.fits_sc6) {
            std::fprintf(stderr, "FAIL: expected fits_sc6=false for span=64\n");
            return false;
        }
    }

    return true;
}

// Pure host fixtures. Keep the planner's 256 MiB default headroom distinct from
// generate's runtime allocation after loading weights, BLAS and the drafter.
void test_release_memory_plans() {
    using namespace models::qwen4_moe;
    using S = Qwen4A3BShape;
    extensa::tests::ScopedEnv sc6("EXTENSA_SC6_SCALES"), reclaim("EXTENSA_VRAM_RECLAIM"),
               weights("EXTENSA_VRAM_RECLAIM_WEIGHTS"), shared("EXTENSA_SHARED_NVFP4"),
               up("EXTENSA_HC_UP_NVFP4"), max_slots("EXTENSA_MAX_VRAM_SLOTS");
    for (const auto* setting : {&sc6, &reclaim, &weights, &shared, &up, &max_slots}) {
        setting->set(nullptr);
    }

    Qwen4Config cfg{};
    DeviceInfo dev{};
    dev.cc_major = 12;
    dev.sm_count = 26;
    dev.vram_total_bytes = 8151ull << 20;
    dev.vram_free_bytes = 7550ull << 20;
    const auto laptop = compute_memory_plan(cfg, dev, 16384u, true, false);
    EXTENSA_ASSERT(laptop.sc6_scales && laptop.expert_slot_bytes == S::kSc6ExpertSlotBytes);
    EXTENSA_ASSERT(laptop.expert_cache_slots == 3293u);
    EXTENSA_ASSERT(laptop.workspace_vram_bytes == (19ull << 20));
    sc6.set("0");
    const auto legacy = compute_memory_plan(cfg, dev, 16384u, true, false);
    EXTENSA_ASSERT(!legacy.sc6_scales && legacy.expert_slot_bytes == S::kExpertSlotBytes);
    EXTENSA_ASSERT(legacy.expert_cache_slots == 3201u);
    EXTENSA_ASSERT(legacy.pinned_experts_ram_bytes == laptop.pinned_experts_ram_bytes + (480ull << 20));

    sc6.set(nullptr);
    dev.vram_total_bytes = 8ull << 30;
    dev.vram_free_bytes = 7800ull << 20;
    EXTENSA_ASSERT(compute_memory_plan(cfg, dev, 131072u, true, true).expert_cache_slots == 3445u);
    reclaim.set("0");
    EXTENSA_ASSERT(compute_memory_plan(cfg, dev, 131072u, true, true).expert_cache_slots == 3427u);
    reclaim.set(nullptr);

    dev.sm_count = 170;
    dev.vram_total_bytes = 32607ull << 20;
    dev.vram_free_bytes = 31500ull << 20;
    const auto desktop = compute_memory_plan(cfg, dev, 131072u, true, false);
    EXTENSA_ASSERT(!desktop.sc6_scales && desktop.expert_cache_slots == 12160u);
    EXTENSA_ASSERT(compute_memory_plan(cfg, dev, 40960u, true, false).expert_cache_slots == 11544u);

    // Probe the auto policy in legacy-slot units. SC6 packs more experts
    // into the same bytes, so do not equate this capacity with actual slots.
    const uint64_t fixed = desktop.dense_vram_bytes + desktop.gdn_state_vram_bytes +
                           desktop.qsa_kv_vram_bytes + desktop.workspace_vram_bytes + desktop.headroom_vram_bytes;
    static_assert(all_vram_host_release_min_slots(7u) == 11271u);
    static_assert(all_vram_host_release_min_slots(4u) == 11268u);
    EXTENSA_ASSERT(all_vram_prefill_reserve_slots() == 1024u);
    for (bool q4 : {false, true}) {
        const uint32_t minimum = q4 ? 11268u : 11271u;
        for (uint32_t slots : {10239u, 10240u, 11264u, minimum - 1u, minimum}) {
            dev.vram_free_bytes = fixed + slots * S::kExpertSlotBytes;
            const auto plan = compute_memory_plan(cfg, dev, 131072u, true, q4);
            EXTENSA_ASSERT(plan.sc6_scales == (slots < minimum));
            sc6.set("0");
            EXTENSA_ASSERT(compute_memory_plan(cfg, dev, 131072u, true, q4).expert_cache_slots == slots);
            sc6.set(nullptr);
        }
    }
    std::printf("[PASS] release_memory_plans (5060 legacy/SC6 3201/3293, reclaim off/on 3427/3445, "
                "5090 INT8 40K/128K 11544/12160, SC6 saves 480 MiB)\n");
}

bool test_nvfp4_packed_scale_cpu_parity() {
    std::printf("[nvfp4_scale] 2. CPU AVX2 SC6 + outlier bit-exact parity...\n");
    const uint32_t H = 2048u;
    const uint32_t I = 512u;
    const auto u8l = make_synth_layout(H, I, false);
    const auto sc6l = make_synth_layout(H, I, true);

    // 4 experts: [0]=normal SC6, [1]=subnormal-containing SC6, [2]=normal SC6 high base, [3]=outlier cpu_only!
    constexpr uint32_t kNumExp = 4u;
    std::vector<std::vector<uint8_t>> u8_slots(kNumExp, std::vector<uint8_t>(static_cast<size_t>(u8l.slot_bytes)));
    std::vector<std::vector<uint8_t>> sc6_slots(kNumExp, std::vector<uint8_t>(static_cast<size_t>(sc6l.slot_bytes)));
    std::vector<std::unique_ptr<uint8_t[]>> outlier_bufs(kNumExp);

    fill_synth_legacy_slot(u8_slots[0].data(), u8l, 1001u, 0x20u, 0x5Au, false);
    fill_synth_legacy_slot(u8_slots[1].data(), u8l, 1002u, 0x02u, 0x3Eu, false);  // includes subnormals, fits SC6!
    fill_synth_legacy_slot(u8_slots[2].data(), u8l, 1003u, 0x38u, 0x76u, false);
    fill_synth_legacy_slot(u8_slots[3].data(), u8l, 1004u, 0x20u, 0x50u, true);   // span > 63 outlier!

    const bool p0 = convert_legacy_to_packed_slot(u8_slots[0].data(), u8l, sc6_slots[0].data(), sc6l, outlier_bufs[0]);
    const bool p1 = convert_legacy_to_packed_slot(u8_slots[1].data(), u8l, sc6_slots[1].data(), sc6l, outlier_bufs[1]);
    const bool p2 = convert_legacy_to_packed_slot(u8_slots[2].data(), u8l, sc6_slots[2].data(), sc6l, outlier_bufs[2]);
    const bool p3 = convert_legacy_to_packed_slot(u8_slots[3].data(), u8l, sc6_slots[3].data(), sc6l, outlier_bufs[3]);
    if (!p0 || !p1 || !p2 || p3) {
        std::fprintf(stderr, "FAIL: unexpected pack flags (%d,%d,%d,%d)\n", p0, p1, p2, p3);
        return false;
    }

    const uint8_t* u8_ptrs[kNumExp] = {u8_slots[0].data(), u8_slots[1].data(), u8_slots[2].data(), u8_slots[3].data()};
    const uint8_t* sc6_ptrs[kNumExp] = {sc6_slots[0].data(), sc6_slots[1].data(), sc6_slots[2].data(), sc6_slots[3].data()};

    constexpr uint32_t B = 8u;
    std::vector<float> x_batch(static_cast<size_t>(B) * H);
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (float& v : x_batch) v = dist(rng);

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
        return md;
    };

    // Test Stage 58 (V2 decode grouped) across cnt = {1, 2, 3, 4, 5, 6, 7, 8} + Stage 57 (prefill) + Stage 1/2!
    auto pool_storage = std::make_unique<ops::CpuNvfp4Pool>();
    auto& pool = *pool_storage;
    pool.init(8u);

    // Stage 1 & 2 (run_experts)
    {
        const float ws[kNumExp] = {0.31f, 0.24f, 0.27f, 0.18f};
        std::vector<float> out_u8(H, 0.0f), out_sc6(H, 0.0f);
        pool.run_experts(u8_ptrs, ws, kNumExp, x_batch.data(), out_u8.data(), H, I,
                         u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                         u8l.d_data_off, u8l.d_scale_off, u8l.meta_off);
        pool.run_experts(sc6_ptrs, ws, kNumExp, x_batch.data(), out_sc6.data(), H, I,
                         sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                         sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off);
        const float md = max_diff(out_u8, out_sc6);
        if (md != 0.0f) {
            std::fprintf(stderr, "FAIL: CPU Stage 1/2 SC6 diff=%.3e\n", md);
            return false;
        }
    }

    // Stage 58 grouped decode across cnt = 1..8 (covers cnt=1,2,3 specialized, cnt=4, and one-pass for cnt=5,6,7,8!)
    for (uint32_t cnt = 1u; cnt <= 8u; ++cnt) {
        std::vector<uint32_t> u_off(kNumExp), u_cnt(kNumExp, cnt);
        std::vector<uint32_t> pair_tok;
        std::vector<float> pair_w;
        for (uint32_t u = 0; u < kNumExp; ++u) {
            u_off[u] = static_cast<uint32_t>(pair_tok.size());
            for (uint32_t k = 0; k < cnt; ++k) {
                pair_tok.push_back((u + k) % B);
                pair_w.push_back(0.15f + 0.03f * static_cast<float>((u + k) & 3u));
            }
        }
        std::vector<float> out_u8(static_cast<size_t>(B) * H, 0.0f);
        std::vector<float> out_sc6(static_cast<size_t>(B) * H, 0.0f);
        pool.run_grouped_misses(u8_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                pair_tok.data(), pair_w.data(), x_batch.data(), out_u8.data(), B, H, I,
                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off);
        pool.run_grouped_misses(sc6_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                pair_tok.data(), pair_w.data(), x_batch.data(), out_sc6.data(), B, H, I,
                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off);
        const float md = max_diff(out_u8, out_sc6);
        if (md != 0.0f) {
            std::fprintf(stderr, "FAIL: CPU Stage 58 SC6 parity cnt=%u diff=%.3e\n", cnt, md);
            return false;
        }

        // Also test Stage 57 (prefill) at cnt = 1, 3, 7
        if (cnt == 1u || cnt == 3u || cnt == 7u) {
            std::vector<float> pf_u8(static_cast<size_t>(B) * H, 0.0f);
            std::vector<float> pf_sc6(static_cast<size_t>(B) * H, 0.0f);
            const uint32_t total_pairs = static_cast<uint32_t>(pair_tok.size());
            pool.run_prefill_misses(u8_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                    pair_tok.data(), pair_w.data(), total_pairs,
                                    x_batch.data(), pf_u8.data(), B, H, I,
                                    u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                    u8l.d_data_off, u8l.d_scale_off, u8l.meta_off);
            pool.run_prefill_misses(sc6_ptrs, u_off.data(), u_cnt.data(), kNumExp,
                                    pair_tok.data(), pair_w.data(), total_pairs,
                                    x_batch.data(), pf_sc6.data(), B, H, I,
                                    sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                    sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off);
            const float pmd = max_diff(pf_u8, pf_sc6);
            if (pmd != 0.0f) {
                std::fprintf(stderr, "FAIL: CPU Stage 57 SC6 parity cnt=%u diff=%.3e\n", cnt, pmd);
                return false;
            }
        }
    }

    std::printf("  PASS: CPU AVX2 SC6 + outlier (cnt=1..8, Stages 1/2/57/58) max_abs = 0.00e+00!\n");
    return true;
}

bool test_nvfp4_host_huge_pages() {
    std::printf("[nvfp4_scale] 4. THP (MADV_HUGEPAGE) checks...\n");
    std::string err;

    // THP check
    {
        cpu_thp_set_override(1);
        PinnedArena thp_arena;
        if (!thp_arena.reserve_thp_host(8ull << 20, err)) {
            std::fprintf(stderr, "FAIL: reserve_thp_host: %s\n", err.c_str());
            cpu_thp_set_override(-1);
            return false;
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(thp_arena.host_base());
        const bool aligned_2m = (addr & ((2ull << 20) - 1ull)) == 0u;
        const bool madv_ok = thp_arena.apply_cpu_thp(true);
        const bool madv_off = thp_arena.apply_cpu_thp(false);
        std::printf("  THP arena: base=0x%llx 2MiB_aligned=%d madv_huge=%d madv_nohuge=%d\n",
                    static_cast<unsigned long long>(addr), aligned_2m ? 1 : 0, madv_ok ? 1 : 0, madv_off ? 1 : 0);
        cpu_thp_set_override(-1);
        if (!aligned_2m) {
            std::fprintf(stderr, "FAIL: THP arena not 2 MiB aligned\n");
            return false;
        }
    }

    return true;
}

}  // namespace extensa::tests::nvfp4_scale
