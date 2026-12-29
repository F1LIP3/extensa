#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace extensa::tests {

// -----------------------------------------------------------------------------
// Test 2: Cold Multi-Turn Boundary Compaction (10-turn prompt -> <= 2 chunks!)
// -----------------------------------------------------------------------------
void test_multiturn_boundary_compaction() {
    using namespace extensa::models::qwen4_moe;

    // 10-turn conversation: sys_prefix_hint=120, plus 10 assistant turn boundaries every 400 tokens, prompt_len=4500.
    const uint32_t sys_hint = 120u;
    const uint32_t prompt_len = 4500u;
    std::vector<uint32_t> bounds = {120u, 520u, 920u, 1320u, 1720u, 2120u, 2520u, 2920u, 3320u, 3720u, 4120u};

    // Wave 2 no-oversplit compacts to AT MOST 1 intermediate split (pre-last-user-message = 4120) -> 2 chunks total!
    const auto compacted = compact_prefill_ckpt_bounds(0u, prompt_len, sys_hint, bounds, /*no_oversplit=*/true);
    EXTENSA_ASSERT(compacted.size() == 1u);
    EXTENSA_ASSERT(compacted[0] == 4120u);  // Pre-last-message checkpoint preserved!

    // Warm continuation from turn 8 (start_off = 3320) -> still <= 1 split (4120) -> <= 2 chunks!
    const auto warm = compact_prefill_ckpt_bounds(3320u, prompt_len, sys_hint, bounds, /*no_oversplit=*/true);
    EXTENSA_ASSERT(warm.size() == 1u && warm[0] == 4120u);

    // Single-turn prompt with no turn boundaries -> 0 splits -> 1 contiguous chunk!
    const auto single = compact_prefill_ckpt_bounds(0u, 9357u, 0u, {}, /*no_oversplit=*/true);
    EXTENSA_ASSERT(single.empty());

    // System-only prompt -> 1 split at sys_hint -> 2 chunks!
    const auto sys_only = compact_prefill_ckpt_bounds(0u, 1024u, 200u, {200u}, /*no_oversplit=*/true);
    EXTENSA_ASSERT(sys_only.size() == 1u && sys_only[0] == 200u);

    std::printf("[PASS] compacted prefill boundary at %u\n", compacted[0]);
}

// -----------------------------------------------------------------------------
// Test 5: Stage 57 Prefill CPU-Share Closed-Loop Pacing Controller Convergence
// -----------------------------------------------------------------------------
void test_prefill_pacing_convergence() {
    using namespace extensa::models::qwen4_moe;

    // 5a. Simulate a slow CPU plant where initial split causes CPU = 1.80x GPU -> pacer must back off to ~0.92!
    PrefillS57Pacer pacer;
    EXTENSA_ASSERT(pacer.pace_scale == 1.0f);
    double cpu_load_ratio = 1.80;  // CPU time at pace_scale = 1.0 relative to GPU time = 10.0 ms
    for (int layer = 0; layer < 16; ++layer) {
        const double t_gpu = 10.0;
        const double t_cpu = t_gpu * cpu_load_ratio * static_cast<double>(pacer.pace_scale);
        pacer.observe(t_cpu, t_gpu);
    }
    const double final_ratio_slow = cpu_load_ratio * static_cast<double>(pacer.pace_scale);
    EXTENSA_ASSERT(final_ratio_slow >= 0.85 && final_ratio_slow <= 0.98);

    // 5b. Simulate a fast CPU plant where initial split causes CPU = 0.40x GPU -> pacer must ramp up to ~0.92!
    pacer.reset();
    cpu_load_ratio = 0.40;
    for (int layer = 0; layer < 20; ++layer) {
        const double t_gpu = 10.0;
        const double t_cpu = t_gpu * cpu_load_ratio * static_cast<double>(pacer.pace_scale);
        pacer.observe(t_cpu, t_gpu);
    }
    const double final_ratio_fast = cpu_load_ratio * static_cast<double>(pacer.pace_scale);
    EXTENSA_ASSERT(final_ratio_fast >= 0.85 && final_ratio_fast <= 0.98);

    // 5c. Monotonicity check on plan_prefill_moe_split with s57_cpu_pace
    std::vector<uint32_t> miss_cnts(128u);
    for (uint32_t i = 0; i < 128u; ++i) miss_cnts[i] = 4u + i / 2u;
    const auto sp_low = plan_prefill_moe_split(miss_cnts.data(), 128u, 2048u, 4096u, -1.0f, false, false, 0.40f);
    const auto sp_mid = plan_prefill_moe_split(miss_cnts.data(), 128u, 2048u, 4096u, -1.0f, false, false, 1.00f);
    const auto sp_hi  = plan_prefill_moe_split(miss_cnts.data(), 128u, 2048u, 4096u, -1.0f, false, false, 1.80f);
    const auto sp_default = plan_prefill_moe_split(miss_cnts.data(), 128u, 2048u, 4096u, -1.0f, false, false);
    EXTENSA_ASSERT(sp_default.cpu_experts == sp_mid.cpu_experts);
    EXTENSA_ASSERT(sp_low.cpu_experts <= sp_mid.cpu_experts);
    EXTENSA_ASSERT(sp_mid.cpu_experts <= sp_hi.cpu_experts);
    EXTENSA_ASSERT(sp_low.cpu_experts < sp_hi.cpu_experts);

    std::printf("[w2-test] s57-pacer PASS: slow_cpu->ratio=%.3f fast_cpu->ratio=%.3f split_cpu=%u/%u/%u\n",
                final_ratio_slow, final_ratio_fast, sp_low.cpu_experts, sp_mid.cpu_experts, sp_hi.cpu_experts);
}

// -----------------------------------------------------------------------------
// Test 6 (CPU-only): Wave 3C short-prefill hybrid CPU+GPU MoE threshold (96-255 token agent turns)
// -----------------------------------------------------------------------------
void test_short_prefill_hybrid_threshold() {
    using namespace extensa::models::qwen4_moe;

    // Auto (< 0) and explicit (> 0) CPU shares share one threshold, equal to the default gpu_prefill_min (96),
    // so forward_prefill_gpu enables hybrid overlap whenever the megabatch planner assumed it.
    EXTENSA_ASSERT(kPrefillHybridMinBatch == 96u);
    EXTENSA_ASSERT(prefill_hybrid_min_batch(-1.0f) == 96u);
    EXTENSA_ASSERT(prefill_hybrid_min_batch(0.40f) == 96u);
    static_assert(prefill_hybrid_min_batch(-1.0f) == kPrefillHybridMinBatch, "constexpr threshold");
    EXTENSA_ASSERT(95u < prefill_hybrid_min_batch(-1.0f));

    uint32_t cpu_min = 0xFFFFFFFFu, cpu_max = 0u;
    for (uint32_t batch = 96u; batch <= 255u; ++batch) {
        EXTENSA_ASSERT(batch >= prefill_hybrid_min_batch(-1.0f));
        // Short-turn top-8 routing: ~batch*8 pairs over 256 experts; roughly half miss with low multiplicity.
        const uint32_t n_miss = 64u + (batch - 96u) / 4u;
        std::vector<uint32_t> cnts(n_miss);
        uint32_t total = 0u;
        for (uint32_t i = 0; i < n_miss; ++i) {
            cnts[i] = 1u + (i * batch) / (n_miss * 24u);  // ascending, 1..~11
            total += cnts[i];
        }
        const uint32_t resident_pairs = batch * 8u - total;
        for (const bool fp4_tc : {false, true}) {
            for (const bool pinned : {false, true}) {
                const auto sp = plan_prefill_moe_split(cnts.data(), n_miss, batch, resident_pairs, -1.0f, fp4_tc, pinned);
                EXTENSA_ASSERT(sp.cpu_experts + sp.gpu_experts == n_miss);
                EXTENSA_ASSERT(sp.cpu_pairs + sp.gpu_pairs == total);
                // Auto mode must actually overlap CPU work at short batches (the >= 1024 pinned FP4 TC opt-out
                // must not apply), and must stay within the <= 50% low-multiplicity cap.
                EXTENSA_ASSERT(sp.cpu_experts > 0u);
                EXTENSA_ASSERT(sp.cpu_experts <= (n_miss + 1u) / 2u);
                cpu_min = std::min(cpu_min, sp.cpu_experts);
                cpu_max = std::max(cpu_max, sp.cpu_experts);
            }
        }
        // Disabled share keeps everything on GPU.
        const auto off = plan_prefill_moe_split(cnts.data(), n_miss, batch, resident_pairs, 0.0f, true, true);
        EXTENSA_ASSERT(off.cpu_experts == 0u && off.gpu_experts == n_miss && off.gpu_pairs == total);
    }
    std::printf("[w3c-test] short-prefill hybrid threshold PASS: min_batch=%u cpu_experts[96..255]=%u..%u\n",
                prefill_hybrid_min_batch(-1.0f), cpu_min, cpu_max);
}

}  // namespace extensa::tests
