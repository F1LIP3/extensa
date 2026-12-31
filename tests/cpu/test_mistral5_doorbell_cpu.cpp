#include "extensa/core/assert.hpp"
#include "extensa/models/mistral5/ops_doorbell.hpp"

#include <cstdint>
#include <cstdio>

namespace {

using namespace extensa::models::mistral5::kernels;

void check_slot_layout_and_cacheline_isolation() {
    static_assert(alignof(DoorbellControl) >= 64u);
    static_assert(alignof(DoorbellRouteHeader) >= 64u);
    static_assert(alignof(DoorbellBellHeader) >= 64u);
    static_assert(sizeof(DoorbellControl) == 64u);
    static_assert(sizeof(DoorbellRouteHeader) == 64u);
    static_assert(sizeof(DoorbellBellHeader) == 64u);

    const auto lay8 = DoorbellSlotLayout::compute(8u, 10u, 768u);
    EXTENSA_ASSERT(lay8.valid());
    EXTENSA_ASSERT(lay8.off_route_hdr == 0u);
    EXTENSA_ASSERT(lay8.off_bell_hdr == 64u);  // Strictly isolated cache line from route_seq
    EXTENSA_ASSERT(lay8.off_ids == 128u);
    EXTENSA_ASSERT((lay8.off_weights % 64u) == 0u);
    EXTENSA_ASSERT((lay8.off_latent_in % 64u) == 0u);
    EXTENSA_ASSERT((lay8.off_y_cpu_out % 64u) == 0u);
    EXTENSA_ASSERT((lay8.slot_stride_bytes % 64u) == 0u);
    EXTENSA_ASSERT(lay8.off_weights >= lay8.off_ids + 8u * 10u * sizeof(int32_t));
    EXTENSA_ASSERT(lay8.off_latent_in >= lay8.off_weights + 8u * 10u * sizeof(float));
    EXTENSA_ASSERT(lay8.off_y_cpu_out >= lay8.off_latent_in + 8u * 768u * sizeof(float));
    EXTENSA_ASSERT(lay8.slot_stride_bytes >= lay8.off_y_cpu_out + 8u * 768u * sizeof(float));

    const auto lay32 = DoorbellSlotLayout::compute(32u, 10u, 768u);
    EXTENSA_ASSERT(lay32.valid());
    EXTENSA_ASSERT(lay32.slot_stride_bytes > lay8.slot_stride_bytes);
    EXTENSA_ASSERT((lay32.slot_stride_bytes % 64u) == 0u);
}

void check_tier_policy_and_dead_ends_guards() {
    constexpr uint64_t k8GiB = 8ull << 30;
    constexpr uint64_t k12GiB = 12ull << 30;
    constexpr uint64_t k16GiB = 16ull << 30;
    constexpr uint64_t k32GiB = 32ull << 30;

    // 8 GB 3-tier default: doorbell OFF by default (DEAD_ENDS #8), pool cap <= 48 MiB, V<=8 (DEAD_ENDS #39).
    {
        const auto p = resolve_doorbell_graph_policy(
            k8GiB, /*three_tier=*/true, /*gpu_route_2tier=*/false, /*serial=*/false,
            /*legacy_moe=*/false, /*lazy_ml=*/false, 512u, -1, -1, 0, 0, -1, 0);
        EXTENSA_ASSERT(!p.doorbell_enabled);
        EXTENSA_ASSERT(!p.decode_graph_enabled);
        EXTENSA_ASSERT(!p.verify_graph_enabled);
        EXTENSA_ASSERT(p.graph_pool_cap_bytes == (48ull << 20));
        EXTENSA_ASSERT(p.verify_graph_max_batch == 8u);
        EXTENSA_ASSERT(p.timeout_us == kDoorbellDefaultTimeoutUs);
        EXTENSA_ASSERT(p.ahead_prefetch_bytes == (kDoorbellDefaultAheadKb << 10));
    }

    // 8 GB 3-tier explicit opt-in (`EXTENSA_M5_DOORBELL_GRAPH=1`): enabled for A/B gating, capped <= 48 MiB.
    {
        const auto p = resolve_doorbell_graph_policy(
            k8GiB, true, false, false, false, false, 512u, 1, -1, 0, 0, -1, 0);
        EXTENSA_ASSERT(p.doorbell_enabled);
        EXTENSA_ASSERT(p.decode_graph_enabled);
        EXTENSA_ASSERT(p.verify_graph_enabled);
        EXTENSA_ASSERT(p.graph_pool_cap_bytes <= (48ull << 20));
        EXTENSA_ASSERT(p.verify_graph_max_batch == 8u);
    }

    // 12 GB 3-tier default: still OFF by default (DEAD_ENDS #8), V<=8.
    {
        const auto p = resolve_doorbell_graph_policy(
            k12GiB, true, false, false, false, false, 512u, -1, -1, 0, 0, -1, 0);
        EXTENSA_ASSERT(!p.doorbell_enabled);
        EXTENSA_ASSERT(p.verify_graph_max_batch == 8u);
    }

    // 16 GB 3-tier default: doorbell ON, bounded pool <= 64 MiB, V=16/32 enabled (DEAD_ENDS #39).
    {
        const auto p = resolve_doorbell_graph_policy(
            k16GiB, true, false, false, false, false, 512u, -1, -1, 0, 0, -1, 0);
        EXTENSA_ASSERT(p.doorbell_enabled);
        EXTENSA_ASSERT(p.decode_graph_enabled);
        EXTENSA_ASSERT(p.verify_graph_enabled);
        EXTENSA_ASSERT(p.graph_pool_cap_bytes == (64ull << 20));
        EXTENSA_ASSERT(p.verify_graph_max_batch == 32u);
    }

    // 16 GB 3-tier explicit off (`EXTENSA_M5_DOORBELL_GRAPH=0`): clean rollback.
    {
        const auto p = resolve_doorbell_graph_policy(
            k16GiB, true, false, false, false, false, 512u, 0, -1, 0, 0, -1, 0);
        EXTENSA_ASSERT(!p.doorbell_enabled);
        EXTENSA_ASSERT(!p.decode_graph_enabled);
    }

    // Safety rejections: LAZY module loading, Legacy MoE mode, serial mode, E > 1024 all reject doorbell.
    {
        const auto p_lazy = resolve_doorbell_graph_policy(
            k16GiB, true, false, false, false, /*lazy_ml=*/true, 512u, 1, -1, 0, 0, -1, 0);
        EXTENSA_ASSERT(!p_lazy.doorbell_enabled);

        const auto p_leg = resolve_doorbell_graph_policy(
            k16GiB, true, false, false, /*legacy_moe=*/true, false, 512u, 1, -1, 0, 0, -1, 0);
        EXTENSA_ASSERT(!p_leg.doorbell_enabled);

        const auto p_ser = resolve_doorbell_graph_policy(
            k16GiB, true, false, /*serial=*/true, false, false, 512u, 1, -1, 0, 0, -1, 0);
        EXTENSA_ASSERT(!p_ser.doorbell_enabled);

        const auto p_big = resolve_doorbell_graph_policy(
            k16GiB, true, false, false, false, false, 2048u, 1, -1, 0, 0, -1, 0);
        EXTENSA_ASSERT(!p_big.doorbell_enabled);
    }

    // 32 GB 2-tier GPU-routed: decode + verify graphs ON, V=16/32 enabled, pool 128 MiB.
    {
        const auto p = resolve_doorbell_graph_policy(
            k32GiB, /*three_tier=*/false, /*gpu_route_2tier=*/true, false, false, false, 512u,
            -1, -1, 0, 0, -1, 0);
        EXTENSA_ASSERT(!p.doorbell_enabled);
        EXTENSA_ASSERT(p.decode_graph_enabled);
        EXTENSA_ASSERT(p.verify_graph_enabled);
        EXTENSA_ASSERT(p.verify_graph_max_batch == 32u);
        EXTENSA_ASSERT(p.graph_pool_cap_bytes == (128ull << 20));
    }

    // Custom env clamping (timeout, ahead=0 disables, verify_max_batch, pool_mib).
    {
        const auto p = resolve_doorbell_graph_policy(
            k16GiB, true, false, false, false, false, 512u, 1, -1, 32, 5000, 0, 16);
        EXTENSA_ASSERT(p.graph_pool_cap_bytes == (32ull << 20));
        EXTENSA_ASSERT(p.timeout_us == 5000ull);
        EXTENSA_ASSERT(p.ahead_prefetch_bytes == 0u);
        EXTENSA_ASSERT(p.verify_graph_max_batch == 16u);
    }
}

void check_verify_buckets_and_lookup_alignment() {
    // <= 12 GB (max_batch = 8): only 2..8 are eligible, 16 and 32 are rejected.
    EXTENSA_ASSERT(!is_verify_graph_bucket_batch(1u, 8u));
    for (uint32_t b = 2u; b <= 8u; ++b) {
        EXTENSA_ASSERT(is_verify_graph_bucket_batch(b, 8u));
    }
    EXTENSA_ASSERT(!is_verify_graph_bucket_batch(9u, 8u));
    EXTENSA_ASSERT(!is_verify_graph_bucket_batch(16u, 8u));
    EXTENSA_ASSERT(!is_verify_graph_bucket_batch(32u, 8u));

    // >= 16 GB (max_batch = 32): 2..8, 16, and 32 are eligible; odd mid-sizes stay eager (no pool bloat).
    for (uint32_t b = 2u; b <= 8u; ++b) {
        EXTENSA_ASSERT(is_verify_graph_bucket_batch(b, 32u));
    }
    for (uint32_t b = 9u; b <= 15u; ++b) {
        EXTENSA_ASSERT(!is_verify_graph_bucket_batch(b, 32u));
    }
    EXTENSA_ASSERT(is_verify_graph_bucket_batch(16u, 32u));
    for (uint32_t b = 17u; b <= 31u; ++b) {
        EXTENSA_ASSERT(!is_verify_graph_bucket_batch(b, 32u));
    }
    EXTENSA_ASSERT(is_verify_graph_bucket_batch(32u, 32u));
    EXTENSA_ASSERT(!is_verify_graph_bucket_batch(33u, 32u));

    // LookupDrafter draft alignment: level_==1 (copied=16 -> V=17) snaps to 15 (V=16) on >=16 GB.
    EXTENSA_ASSERT(align_lookup_draft_for_verify_bucket(8u, 8u) == 7u);
    EXTENSA_ASSERT(align_lookup_draft_for_verify_bucket(16u, 8u) == 16u);
    EXTENSA_ASSERT(align_lookup_draft_for_verify_bucket(16u, 32u) == 15u);
    EXTENSA_ASSERT(align_lookup_draft_for_verify_bucket(31u, 32u) == 31u);
}

void check_bounded_graph_pool_budget() {
    BoundedGraphPoolBudget budget;
    budget.configure(48ull << 20, 64ull << 20);
    EXTENSA_ASSERT(budget.can_capture(512ull << 20));
    EXTENSA_ASSERT(!budget.can_capture(64ull << 20));  // At VRAM floor

    budget.record_capture(512ull << 20, 492ull << 20);  // +20 MiB
    EXTENSA_ASSERT(budget.used_bytes() == (20ull << 20));
    EXTENSA_ASSERT(budget.can_capture(492ull << 20));

    budget.record_capture(492ull << 20, 464ull << 20);  // +28 MiB -> 48 MiB == cap
    EXTENSA_ASSERT(budget.used_bytes() == (48ull << 20));
    EXTENSA_ASSERT(budget.exhausted());
    EXTENSA_ASSERT(!budget.can_capture(464ull << 20));

    budget.reset_usage();
    EXTENSA_ASSERT(budget.used_bytes() == 0ull);
    EXTENSA_ASSERT(!budget.exhausted());
    EXTENSA_ASSERT(budget.can_capture(512ull << 20));
}

}  // namespace

void test_mistral5_doorbell_cpu() {
    check_slot_layout_and_cacheline_isolation();
    check_tier_policy_and_dead_ends_guards();
    check_verify_buckets_and_lookup_alignment();
    check_bounded_graph_pool_budget();
    std::printf("[PASS] test_mistral5_doorbell_cpu\n");
}
