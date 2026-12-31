// CPU-only tests for Mistral 5 speculative decoding building blocks:
//   - Hot-K quantized MTP experts (Q2_32 & Q3_32), bounded 32K FP8 MTP KV ring, VRAM savings
//   - Batched hybrid verify route planner / deduplicator (GPU + CPU + NVMe)
//   - SSD-miss-aware SpecCostModel (8/16/32 GB crossover + W=1 plain bypass & recovery)
//   - DrafterKind auto-detector (--dflash <dir>: tlwu, TensorFold, Qwen4, sharar DFly2)
//   - Mistral 5 tap-point mapping & DFlash2 VRAM estimates
//   - Lossless Sun Block Verification with min_p + top_p on CPU

#include "extensa/core/win_compat.hpp"
#include "extensa/kit/dflash2_drafter.hpp"
#include "extensa/kit/spec_cost.hpp"
#include "extensa/models/mistral5/mtp.hpp"
#include "extensa/ops/gemv_moe_mxfp4.hpp"
#include "../support/temp_dir.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

namespace m5 = extensa::models::mistral5;
namespace kit = extensa::kit;

int g_failures = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (false)

void write_text_file(const std::filesystem::path& path, const std::string& content) {
    std::ofstream ofs(path, std::ios::binary);
    ofs << content;
}

void test_mtp_hot_k_policy_and_kv_ring() {
    // 1. Bounded 32K FP8 MTP KV ring caps at 20.625 MiB even at 512K-1M ctx.
    const auto kv_16k = m5::MtpFp8KvRingPlan::for_context(16384u);
    CHECK(kv_16k.capacity_tokens == 16384u);
    CHECK(kv_16k.total_bytes == 16384ull * 660ull);

    const auto kv_512k = m5::MtpFp8KvRingPlan::for_context(524288u);
    CHECK(kv_512k.capacity_tokens == 32768u);
    CHECK(kv_512k.total_bytes == 32768ull * 660ull);  // 20.625 MiB exact!
    CHECK(kv_512k.needs_slide(32768u) && !kv_512k.needs_slide(32767u));
    CHECK(kv_512k.slide_keep_count() == 16384u && kv_512k.slide_drop_count() == 16384u);

    // 2. Exact Q2_32 and Q3_32 expert record sizes for Nano (L=768, I=4096).
    const uint64_t q2_rec = m5::MtpHotExpertPolicy::expert_record_bytes(m5::MtpExpertQuantFormat::Q2_32, 768u, 4096u);
    const uint64_t q3_rec = m5::MtpHotExpertPolicy::expert_record_bytes(m5::MtpExpertQuantFormat::Q3_32, 768u, 4096u);
    CHECK(q2_rec == 1769472ull);  // 1.6875 MiB exact!
    CHECK(q3_rec == 2555904ull);  // 2.4375 MiB exact!

    // 3. Tier budgets across 8 / 12 / 16 / 32 GB (32K ctx): enables MTP on 8 & 12 GB and frees 1.32-1.54 GiB!
    const auto p8 = m5::MtpHotExpertPolicy::plan_for(8ull << 30, 32768u, m5::MtpExpertQuantFormat::Q2_32);
    const auto p12 = m5::MtpHotExpertPolicy::plan_for(12ull << 30, 32768u, m5::MtpExpertQuantFormat::Q2_32);
    const auto p16 = m5::MtpHotExpertPolicy::plan_for(16ull << 30, 32768u, m5::MtpExpertQuantFormat::Q2_32);
    const auto p32 = m5::MtpHotExpertPolicy::plan_for(32ull << 30, 32768u, m5::MtpExpertQuantFormat::Q2_32);

    CHECK(p8.hot_k == 64u && p8.default_depth == 1u);
    CHECK(p12.hot_k == 128u && p12.default_depth == 2u);
    CHECK(p16.hot_k == 192u && p16.default_depth == 2u);
    CHECK(p32.hot_k == 192u && p32.default_depth == 3u);

    CHECK(p8.experts_vram_bytes == 64ull * q2_rec);    // 108 MiB
    CHECK(p12.experts_vram_bytes == 128ull * q2_rec);  // 216 MiB
    CHECK(p16.experts_vram_bytes == 192ull * q2_rec);  // 324 MiB
    CHECK(p8.total_mtp_vram_bytes < (195ull << 20));
    CHECK(p16.total_mtp_vram_bytes < (410ull << 20));
    CHECK(p8.freed_bytes_vs_full_mxfp4 > (1500ull << 20) && p8.freed_trunk_slots >= 470u);
    CHECK(p16.freed_bytes_vs_full_mxfp4 > (1300ull << 20) && p16.freed_trunk_slots >= 410u);

    // Legacy full-MXFP4 depth policy stays unchanged on 8 & 12 GB.
    CHECK(m5::Mistral5MtpDrafter::default_depth_for_vram(8ull << 30) == 0u);
    CHECK(m5::Mistral5MtpDrafter::default_depth_for_vram_hot_k(8ull << 30, true) == 1u);
    CHECK(m5::Mistral5MtpDrafter::default_depth_for_vram_hot_k(12ull << 30, true) == 2u);

    // 4. Env overrides EXTENSA_M5_MTP_EXPERT_BITS & EXTENSA_M5_MTP_HOT_K.
    extensa::compat::set_env("EXTENSA_M5_MTP_EXPERT_BITS", "3");
    extensa::compat::set_env("EXTENSA_M5_MTP_HOT_K", "128");
    const auto pq3 = m5::MtpHotExpertPolicy::resolve_from_env(16ull << 30, 32768u);
    CHECK(pq3.format == m5::MtpExpertQuantFormat::Q3_32 && pq3.hot_k == 128u);
    CHECK(pq3.experts_vram_bytes == 128ull * q3_rec);  // 312 MiB
    extensa::compat::unset_env("EXTENSA_M5_MTP_EXPERT_BITS");
    extensa::compat::unset_env("EXTENSA_M5_MTP_HOT_K");

    // 5. kMtpHotExpertOrder is a complete duplicate-free permutation of [0..511].
    std::array<uint8_t, 512> seen{};
    for (uint16_t e : m5::kMtpHotExpertOrder) {
        CHECK(e < 512u);
        if (e < 512u) ++seen[e];
    }
    for (uint32_t e = 0u; e < 512u; ++e) CHECK(seen[e] == 1u);

    // Warm-profile frequencies override static priority while preserving deterministic tie-breaking.
    std::vector<uint64_t> warm(512u, 0ull);
    warm[7] = 500ull;
    warm[19] = 1000ull;
    warm[438] = 500ull;  // ties with 7 -> 438 appears before 7 in kMtpHotExpertOrder
    const auto hot = m5::MtpHotExpertPolicy::select_hot_experts(4u, 512u, warm);
    CHECK(hot.size() == 4u && hot[0] == 19u && hot[1] == 438u && hot[2] == 7u && hot[3] == 224u);
}

void test_mtp_q2_q3_quant_and_eval() {
    constexpr uint32_t kL = 64u;
    constexpr uint32_t kH = 128u;
    std::mt19937 rng(20261230u);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<float> w(kH * kL);
    for (float& v : w) v = nd(rng);
    // Keep one completely zero group to verify exact zero preservation.
    std::fill(w.begin(), w.begin() + 32, 0.0f);

    std::vector<uint8_t> q2_buf(m5::MtpHotExpertPolicy::q2_matrix_bytes(kH, kL));
    std::vector<uint8_t> q3_buf(m5::MtpHotExpertPolicy::q3_matrix_bytes(kH, kL));
    std::vector<float> dec_q2(w.size()), dec_q3(w.size());
    std::string err;

    CHECK(m5::encode_mtp_q2_32(w.data(), kH, kL, q2_buf.data(), err));
    CHECK(m5::decode_mtp_q2_32(q2_buf.data(), kH, kL, dec_q2.data(), err));
    CHECK(m5::encode_mtp_q3_32(w.data(), kH, kL, q3_buf.data(), err));
    CHECK(m5::decode_mtp_q3_32(q3_buf.data(), kH, kL, dec_q3.data(), err));

    for (uint32_t i = 0u; i < 32u; ++i) {
        CHECK(dec_q2[i] == 0.0f && dec_q3[i] == 0.0f);
    }
    double mse_q2 = 0.0, mse_q3 = 0.0, sig = 0.0;
    for (size_t i = 32; i < w.size(); ++i) {
        const double e2 = dec_q2[i] - w[i];
        const double e3 = dec_q3[i] - w[i];
        mse_q2 += e2 * e2;
        mse_q3 += e3 * e3;
        sig += static_cast<double>(w[i]) * w[i];
    }
    const double rel_q2 = std::sqrt(mse_q2 / sig);
    const double rel_q3 = std::sqrt(mse_q3 / sig);
    CHECK(rel_q2 < 0.36);
    CHECK(rel_q3 < 0.20 && rel_q3 < rel_q2);

    // Pack native MXFP4 slot -> Q2 & Q3 records, then evaluate with 1 hot expert + 1 nullptr cold expert!
    const auto layout = extensa::ops::MxFp4ExpertLayout::packed(kL, kH);
    std::vector<uint8_t> mx_slot(layout.slot_bytes, 0u);
    std::uniform_int_distribution<int> nib(0, 15);
    for (uint64_t i = 0; i < layout.w1_scale_off; ++i) {
        mx_slot[i] = static_cast<uint8_t>((nib(rng) << 4) | nib(rng));
    }
    for (uint64_t i = layout.w1_scale_off; i < layout.w2_data_off; ++i) mx_slot[i] = 124u;  // 2^-3
    for (uint64_t i = layout.w2_data_off; i < layout.w2_scale_off; ++i) {
        mx_slot[i] = static_cast<uint8_t>((nib(rng) << 4) | nib(rng));
    }
    for (uint64_t i = layout.w2_scale_off; i < layout.slot_bytes; ++i) mx_slot[i] = 124u;

    std::vector<uint8_t> rec_q2(m5::MtpHotExpertPolicy::expert_record_bytes(m5::MtpExpertQuantFormat::Q2_32, kL, kH));
    std::vector<uint8_t> rec_q3(m5::MtpHotExpertPolicy::expert_record_bytes(m5::MtpExpertQuantFormat::Q3_32, kL, kH));
    CHECK(m5::pack_mxfp4_expert_to_mtp_quant(mx_slot.data(), layout, m5::MtpExpertQuantFormat::Q2_32, rec_q2.data(), err));
    CHECK(m5::pack_mxfp4_expert_to_mtp_quant(mx_slot.data(), layout, m5::MtpExpertQuantFormat::Q3_32, rec_q3.data(), err));

    std::vector<float> x(kL);
    for (float& v : x) v = nd(rng);
    const uint8_t* ptrs_q2[2] = {rec_q2.data(), nullptr};
    const uint8_t* ptrs_q3[2] = {rec_q3.data(), nullptr};
    const float rweights[2] = {0.75f, 0.25f};
    std::vector<float> out_q2(kL), out_q3(kL);
    CHECK(m5::eval_mtp_hot_experts_cpu(ptrs_q2, rweights, 2u, x.data(), out_q2.data(), kL, kH, 7.0f,
                                       m5::MtpExpertQuantFormat::Q2_32, err));
    CHECK(m5::eval_mtp_hot_experts_cpu(ptrs_q3, rweights, 2u, x.data(), out_q3.data(), kL, kH, 7.0f,
                                       m5::MtpExpertQuantFormat::Q3_32, err));
    double norm2 = 0.0, norm3 = 0.0;
    for (uint32_t i = 0u; i < kL; ++i) {
        CHECK(std::isfinite(out_q2[i]) && std::isfinite(out_q3[i]));
        norm2 += out_q2[i] * out_q2[i];
        norm3 += out_q3[i] * out_q3[i];
    }
    CHECK(norm2 > 1e-6 && norm3 > 1e-6);

    // Non-positive or non-finite clamp_scale must fail cleanly (never divide by 0 in tanh).
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    CHECK(!m5::eval_mtp_hot_experts_cpu(ptrs_q2, rweights, 2u, x.data(), out_q2.data(), kL, kH, 0.0f,
                                        m5::MtpExpertQuantFormat::Q2_32, err));
    CHECK(!m5::eval_mtp_hot_experts_cpu(ptrs_q2, rweights, 2u, x.data(), out_q2.data(), kL, kH, -3.0f,
                                        m5::MtpExpertQuantFormat::Q2_32, err));
    CHECK(!m5::eval_mtp_hot_experts_cpu(ptrs_q3, rweights, 2u, x.data(), out_q3.data(), kL, kH, kNan,
                                        m5::MtpExpertQuantFormat::Q3_32, err));
    CHECK(!m5::eval_mtp_hot_experts_cpu(ptrs_q3, rweights, 2u, x.data(), out_q3.data(), kL, kH, kInf,
                                        m5::MtpExpertQuantFormat::Q3_32, err));
}

void test_hybrid_verify_route_planner() {
    constexpr uint32_t kBatch = 16u;
    constexpr uint32_t kTopK = 10u;
    constexpr uint32_t kExperts = 512u;

    uint8_t dummy_vram[64]{};
    std::vector<const uint8_t*> gpu_slots(kExperts, nullptr);
    std::vector<uint8_t> ram_mask(kExperts, 0u);
    for (uint32_t e = 0u; e < kExperts; ++e) {
        if (e < 64u) gpu_slots[e] = &dummy_vram[e];     // 64 hot VRAM experts
        else if (e < 400u) ram_mask[e] = 1u;            // 336 RAM-resident cold experts
        // [400..511] = NVMe cold misses!
    }

    // Create heavy expert sharing across 16 verify rows (e.g. LookupDrafter copy streak).
    std::vector<int32_t> route_ids(kBatch * kTopK);
    std::vector<float> route_w(kBatch * kTopK);
    for (uint32_t b = 0u; b < kBatch; ++b) {
        for (uint32_t k = 0u; k < kTopK; ++k) {
            int32_t eid = 0;
            if (k < 4u) eid = static_cast<int32_t>((b + k * 7u) % 24u);               // GPU hit (shared)
            else if (k < 8u) eid = static_cast<int32_t>(100u + ((b / 2u) + k * 3u) % 40u);  // RAM cold (shared)
            else eid = static_cast<int32_t>(420u + (b % 4u) + (k - 8u) * 5u);         // NVMe cold (shared 4x!)
            route_ids[b * kTopK + k] = eid;
            route_w[b * kTopK + k] = 0.05f * static_cast<float>(k + 1u);
        }
    }

    m5::HybridVerifyRoutePlan plan;
    plan.reserve(32u, kTopK, kExperts);
    std::string err;
    CHECK(m5::plan_hybrid_verify_routes(kBatch, kTopK, kExperts, route_ids.data(), route_w.data(),
                                        gpu_slots.data(), ram_mask.data(), plan, err));
    CHECK(plan.total_pairs == kBatch * kTopK);
    CHECK(plan.gpu_hit_pairs == kBatch * 4u);
    CHECK(plan.cpu_miss_pairs == kBatch * 6u);
    CHECK(plan.dedup_saved_gpu_evals > 0u && plan.dedup_saved_cpu_evals > 0u);
    // NVMe cold experts [420..423] and [425..428] = 8 unique NVMe reads instead of 32!
    CHECK(plan.nvme_unique_experts.size() == 8u);
    CHECK(std::is_sorted(plan.gpu_unique_experts.begin(), plan.gpu_unique_experts.end()));
    CHECK(std::is_sorted(plan.cpu_unique_experts.begin(), plan.cpu_unique_experts.end()));
    CHECK(std::is_sorted(plan.nvme_unique_experts.begin(), plan.nvme_unique_experts.end()));

    // Verify exact round-trip of every single (tok, expert, weight) pair!
    uint32_t gpu_seen = 0u;
    for (size_t u = 0; u < plan.gpu_unique_experts.size(); ++u) {
        const uint32_t e = plan.gpu_unique_experts[u];
        CHECK(plan.gpu_unique_slots[u] == gpu_slots[e]);
        for (uint32_t i = 0u; i < plan.gpu_unique_cnt[u]; ++i) {
            const uint32_t p = plan.gpu_unique_off[u] + i;
            const uint32_t tok = plan.gpu_pair_tok[p];
            const uint32_t pos = plan.gpu_pair_pos[p];
            CHECK(route_ids[tok * kTopK + pos] == static_cast<int32_t>(e));
            CHECK(std::fabs(route_w[tok * kTopK + pos] - plan.gpu_pair_w[p]) < 1e-6f);
            ++gpu_seen;
        }
    }
    CHECK(gpu_seen == plan.gpu_hit_pairs);

    uint32_t cpu_seen = 0u;
    for (size_t u = 0; u < plan.cpu_unique_experts.size(); ++u) {
        const uint32_t e = plan.cpu_unique_experts[u];
        for (uint32_t i = 0u; i < plan.cpu_unique_cnt[u]; ++i) {
            const uint32_t p = plan.cpu_unique_off[u] + i;
            const uint32_t tok = plan.cpu_pair_tok[p];
            bool matched = false;
            for (uint32_t k = 0u; k < kTopK; ++k) {
                if (route_ids[tok * kTopK + k] == static_cast<int32_t>(e) &&
                    std::fabs(route_w[tok * kTopK + k] - plan.cpu_pair_w[p]) < 1e-6f) {
                    matched = true;
                    break;
                }
            }
            CHECK(matched);
            ++cpu_seen;
        }
    }
    CHECK(cpu_seen == plan.cpu_miss_pairs);

    // Out-of-range expert ID fails cleanly without corrupting scratch state for the next valid call.
    route_ids[3] = 9999;
    CHECK(!m5::plan_hybrid_verify_routes(kBatch, kTopK, kExperts, route_ids.data(), route_w.data(),
                                         gpu_slots.data(), ram_mask.data(), plan, err));
    route_ids[3] = 5;
    CHECK(m5::plan_hybrid_verify_routes(kBatch, kTopK, kExperts, route_ids.data(), route_w.data(),
                                        gpu_slots.data(), ram_mask.data(), plan, err));
}

void test_ssd_aware_spec_cost_model() {
    // 1. 8 GB RTX 5060 hybrid overlap: balanced W*=4 crossover!
    kit::SpecCostModel m8;
    m8.configure_hybrid_tier(/*draft_ms=*/1.4f, /*gpu_fixed=*/9.6f, /*gpu_var=*/0.45f,
                             /*cpu_unit=*/3.15f, /*shadow=*/8.2f);
    const float probs_tlwu[7] = {0.82f, 0.74f, 0.68f, 0.58f, 0.50f, 0.44f, 0.38f};
    const uint32_t w8 = m8.choose_verify_window(probs_tlwu, 8u, /*min_V=*/1u);
    CHECK(w8 >= 3u && w8 <= 5u);  // Sweet spot centered at W*=4 on 8 GB!

    // 2. 16 GB RTX 5070 Ti: moderate cache chooses W*=4..6; warm cache (70%+ VRAM hit) widens to W*=5..7!
    kit::SpecCostModel m16;
    m16.configure_hybrid_tier(/*draft_ms=*/0.75f, /*gpu_fixed=*/4.9f, /*gpu_var=*/0.25f,
                              /*cpu_unit=*/1.80f, /*shadow=*/4.0f);
    const float probs_math[7] = {0.88f, 0.84f, 0.80f, 0.75f, 0.70f, 0.62f, 0.55f};
    const uint32_t w16 = m16.choose_verify_window(probs_math, 8u, /*min_V=*/1u);
    CHECK(w16 >= 4u && w16 <= 6u);

    kit::SpecCostModel m16_warm;
    m16_warm.configure_hybrid_tier(/*draft_ms=*/0.75f, /*gpu_fixed=*/4.9f, /*gpu_var=*/0.25f,
                                   /*cpu_unit=*/1.15f, /*shadow=*/4.0f);
    const uint32_t w16_warm = m16_warm.choose_verify_window(probs_math, 8u, /*min_V=*/1u);
    CHECK(w16_warm >= 5u && w16_warm <= 7u);
    CHECK(w16_warm >= w16);

    // 3. 32 GB RTX 5090 (mostly VRAM-resident): chooses wide W*=6..8!
    kit::SpecCostModel m32;
    m32.configure_hybrid_tier(/*draft_ms=*/0.50f, /*gpu_fixed=*/3.2f, /*gpu_var=*/0.18f,
                              /*cpu_unit=*/0.35f, /*shadow=*/2.6f);
    const uint32_t w32 = m32.choose_verify_window(probs_math, 8u, /*min_V=*/1u);
    CHECK(w32 >= 6u && w32 <= 8u);

    // 4. Severe SSD-miss spike contracts smoothly down to W=1 (zero-thrash plain bypass), then recovers!
    for (int i = 0; i < 6; ++i) {
        m8.observe_round(/*W=*/4u, /*n_draft=*/3u, /*matched=*/1u, probs_tlwu,
                         /*draft_ms=*/1.4f, /*verify_ms=*/42.0f, /*cpu_ms=*/8.5f,
                         /*update_acc=*/false, /*nvme_ms=*/28.0f);
    }
    const float probs_low[7] = {0.50f, 0.40f, 0.35f, 0.30f, 0.25f, 0.20f, 0.15f};
    const uint32_t w_spike = m8.choose_verify_window(probs_low, 8u, /*min_V=*/1u);
    CHECK(w_spike == 1u);  // Clean plain-decode bypass!

    // Once RAM warms up, observe_plain_step with nvme=0 decays nvme_miss_unit_ms and restores speculation!
    for (int i = 0; i < 20; ++i) {
        m8.observe_plain_step(/*step_ms=*/9.8f, /*nvme_ms=*/0.0f);
    }
    const uint32_t w_recovered = m8.choose_verify_window(probs_tlwu, 8u, /*min_V=*/1u);
    CHECK(w_recovered >= 3u && w_recovered <= 5u);

    // 5. High-confidence structured code widens to W=7..8, high-entropy T>0 still trims cleanly,
    //    and 100%-accepted truncated rounds thaw stale low upper-slot sigma[3..6]!
    kit::SpecCostModel m_thaw;
    m_thaw.configure_hybrid_tier(0.0f, 6.5f, 0.35f, 9.3f, 4.5f);
    for (uint32_t j = 3u; j < 7u; ++j) m_thaw.sigma[j] = 0.15f;
    const float probs_code[7] = {0.95f, 0.93f, 0.91f, 0.89f, 0.87f, 0.85f, 0.82f};
    const float probs_hi_ent[7] = {0.45f, 0.35f, 0.28f, 0.22f, 0.18f, 0.15f, 0.12f};
    for (int i = 0; i < 10; ++i) {
        m_thaw.observe_round(/*W=*/4u, /*n_draft=*/3u, /*matched=*/3u, probs_code,
                             /*draft_ms=*/1.4f, /*verify_ms=*/22.0f, /*cpu_ms=*/14.0f,
                             /*update_acc=*/true, /*nvme_ms=*/0.0f);
    }
    CHECK(m_thaw.sigma[3] > 0.50f);
    CHECK(m_thaw.choose_verify_window(probs_code, 8u, /*min_V=*/1u) >= 7u);
    CHECK(m_thaw.choose_verify_window(probs_hi_ent, 8u, /*min_V=*/1u, /*stochastic=*/true) <= 3u);
}

void test_spec_cost_model_nan_inf_overflow_safety() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const float kNegInf = -std::numeric_limits<float>::infinity();

    // 1. configure_hybrid_tier rejects NaN / +inf / -inf without corrupting prior valid state.
    kit::SpecCostModel m;
    m.configure_hybrid_tier(1.4f, 9.6f, 0.45f, 3.15f, 8.2f);
    m.configure_hybrid_tier(kNan, 9.6f, 0.45f, 3.15f, 8.2f);
    m.configure_hybrid_tier(1.4f, kInf, 0.45f, 3.15f, 8.2f);
    m.configure_hybrid_tier(1.4f, 9.6f, kNegInf, 3.15f, 8.2f);
    m.configure_hybrid_tier(1.4f, 9.6f, 0.45f, kNan, 8.2f);
    m.configure_hybrid_tier(1.4f, 9.6f, 0.45f, 3.15f, kInf);
    CHECK(m.draft_overhead_ms == 1.4f && m.verify_fixed_ms == 9.6f && m.gpu_var_ms_per_tok == 0.45f);
    CHECK(m.verify_var_unit_ms == 3.15f && m.overlap_shadow_ms == 8.2f);

    // Fresh model rejecting bad configure_hybrid_tier stays completely finite.
    kit::SpecCostModel m_fresh;
    m_fresh.configure_hybrid_tier(kNan, kInf, kNan, kInf, kNan);
    CHECK(std::isfinite(m_fresh.predict_step_ms(1u)) && std::isfinite(m_fresh.predict_step_ms(4u)));

    // 2. calibrated_slot_prob and choose_verify_window never propagate NaN / +inf / -inf.
    const float bad_probs[7] = {kNan, kInf, kNegInf, 0.6f, kNan, kInf, 0.4f};
    for (uint32_t j = 0u; j < 7u; ++j) {
        const float p_before = m.calibrated_slot_prob(j, bad_probs[j]);
        CHECK(std::isfinite(p_before) && p_before >= 0.01f && p_before <= 0.99f);
    }
    const uint32_t w_det = m.choose_verify_window(bad_probs, 8u, /*min_V=*/1u, /*stochastic=*/false);
    const uint32_t w_sto = m.choose_verify_window(bad_probs, 8u, /*min_V=*/3u, /*stochastic=*/true);
    CHECK(w_det >= 1u && w_det <= 8u);
    CHECK(w_sto >= 3u && w_sto <= 8u);

    // 3. observe_round guards NaN / +inf cpu_miss_ms, nvme_miss_ms, verify_ms, draft_ms, and draft_probs.
    const float prev_var = m.verify_var_unit_ms;
    const float prev_fixed = m.verify_fixed_ms;
    m.observe_round(4u, 3u, 2u, bad_probs, 1.4f, 14.0f, kNan, /*update_acceptance=*/true, 0.0f);
    m.observe_round(4u, 3u, 2u, bad_probs, 1.4f, 14.0f, kInf, /*update_acceptance=*/true, kNan);
    m.observe_round(4u, 3u, 2u, bad_probs, kNan, kInf, 2.0f, /*update_acceptance=*/true, kInf);
    CHECK(std::isfinite(m.draft_overhead_ms) && std::isfinite(m.verify_fixed_ms));
    CHECK(std::isfinite(m.verify_var_unit_ms) && std::isfinite(m.nvme_miss_unit_ms));
    CHECK(m.verify_var_unit_ms == prev_var && m.verify_fixed_ms == prev_fixed);
    for (uint32_t j = 0u; j < 3u; ++j) {
        CHECK(std::isfinite(m.sigma[j]) && m.sigma[j] >= 0.0f && m.sigma[j] <= 1.0f);
        CHECK(std::isfinite(m.draft_p_ema[j]) && m.draft_p_ema[j] >= 0.01f && m.draft_p_ema[j] <= 0.99f);
        const float p_after = m.calibrated_slot_prob(j, kNan);
        CHECK(std::isfinite(p_after) && p_after >= 0.01f && p_after <= 0.99f);
    }

    // Same NaN cpu_miss_ms safety in non-overlap mode.
    kit::SpecCostModel m_plain;
    const float plain_var_before = m_plain.verify_var_unit_ms;
    const float plain_fix_before = m_plain.verify_fixed_ms;
    m_plain.observe_round(4u, 3u, 1u, bad_probs, 1.2f, 16.0f, kNan, true, kNan);
    CHECK(std::isfinite(m_plain.verify_var_unit_ms) && m_plain.verify_var_unit_ms == plain_var_before);
    CHECK(std::isfinite(m_plain.verify_fixed_ms) && m_plain.verify_fixed_ms == plain_fix_before);
    m_plain.observe_plain_step(kNan, kInf);
    m_plain.observe_plain_step(kInf, kNan);
    CHECK(std::isfinite(m_plain.plain_step_ms) && std::isfinite(m_plain.nvme_miss_unit_ms));

    // 4. uint32_t overflow protection on large W (W > UINT32_MAX - 7u) in predict_step_ms & observe_round.
    constexpr uint32_t kMaxU32 = std::numeric_limits<uint32_t>::max();
    const uint32_t large_ws[3] = {kMaxU32 - 7u, kMaxU32 - 6u, kMaxU32};
    const float p16_ov = m.predict_step_ms(16u);
    const float p16_pl = m_plain.predict_step_ms(16u);
    for (uint32_t W : large_ws) {
        const float po = m.predict_step_ms(W);
        const float pp = m_plain.predict_step_ms(W);
        CHECK(std::isfinite(po) && po > p16_ov);
        CHECK(std::isfinite(pp) && pp > p16_pl);
    }
    m.observe_round(kMaxU32, 3u, kMaxU32, nullptr, 1.4f, 14.0f, 2.0f, /*update_acceptance=*/true, 0.0f);
    m_plain.observe_round(kMaxU32 - 6u, 3u, kMaxU32, nullptr, 1.2f, 16.0f, 2.0f, /*update_acceptance=*/true, 0.0f);
    CHECK(std::isfinite(m.verify_fixed_ms) && std::isfinite(m.verify_var_unit_ms));
    CHECK(std::isfinite(m_plain.verify_fixed_ms) && std::isfinite(m_plain.verify_var_unit_ms));
    CHECK(std::isfinite(m.predict_step_ms(4u)) && std::isfinite(m_plain.predict_step_ms(4u)));
}

void test_drafter_auto_detect_and_taps() {
    extensa::tests::TempDir td("extensa-drafter-detect");
    std::string err;

    // 1. tlwu/NemoChonk-Nano-95B-A7B-DFlash2
    const auto tlwu_dir = td.path() / "tlwu";
    std::filesystem::create_directories(tlwu_dir);
    write_text_file(tlwu_dir / "config.json", R"({
      "architectures": ["DFlash2DraftModel"],
      "model_type": "qwen3",
      "hidden_size": 3072,
      "intermediate_size": 6144,
      "num_hidden_layers": 5,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 128,
      "rms_norm_eps": 1e-6,
      "rope_theta": 10000.0,
      "vocab_size": 262144,
      "is_causal": true,
      "num_target_layers": 72,
      "sliding_window": 2048,
      "dflash_config": {
        "block_size": 16,
        "mask_token_id": 999,
        "target_layer_ids": [5, 21, 39, 57, 72],
        "tap_mode": "readout",
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 32
      }
    })");
    kit::DrafterDetection det{};
    CHECK(kit::detect_drafter_kind(tlwu_dir.string(), det, err));
    CHECK(det.kind == kit::DrafterKind::Mistral5DFlash2);
    CHECK(det.dflash2.hidden_size == 3072u && det.dflash2.intermediate_size == 6144u);
    CHECK(det.dflash2.block_size == 16u && det.dflash2.active_block_size == 8u);
    CHECK(det.dflash2.selector_top_k == 32u && det.dflash2.rope_theta == 10000.0);
    CHECK(det.dflash2.tap_mode == kit::DFlash2TapMode::Readout);

    std::vector<kit::Mistral5TapPoint> taps;
    CHECK(kit::resolve_mistral5_tap_points(det.dflash2, "", taps, err));
    CHECK(taps.size() == 5u);
    CHECK(taps[0].source == kit::Mistral5TapSource::BlockMixerInput && taps[0].block_idx == 3u);
    CHECK(taps[1].source == kit::Mistral5TapSource::BlockMixerInput && taps[1].block_idx == 12u);
    CHECK(taps[2].source == kit::Mistral5TapSource::BlockMixerInput && taps[2].block_idx == 22u);
    CHECK(taps[3].source == kit::Mistral5TapSource::BlockMixerInput && taps[3].block_idx == 32u);
    CHECK(taps[4].source == kit::Mistral5TapSource::FinalTrunk && taps[4].block_idx == 40u);

    // Verify tlwu NVFP4-all + INT8 KV VRAM estimate (~228 MiB weights + ~5.2 MiB KV = ~233.5 MiB).
    const auto est = kit::estimate_dflash2_vram(det.dflash2, /*nvfp4_all=*/true, /*kv_ring_int8=*/true);
    const double body_kv_mib = static_cast<double>(est.weights_bytes + est.kv_ring_bytes) / (1024.0 * 1024.0);
    CHECK(body_kv_mib > 230.0 && body_kv_mib < 240.0);
    CHECK(est.host_codebook_bytes == 2ull * 262144ull * 256ull * 2ull);  // 256 MiB host codebooks

    // 2. TensorFold compatibility (conv_k=4, is_causal=false, no_rope_layers=[4], full_attention layer 4)
    const auto tf_dir = td.path() / "tensorfold";
    std::filesystem::create_directories(tf_dir);
    write_text_file(tf_dir / "config.json", R"({
      "architectures": ["DFlash2DraftModel"],
      "hidden_size": 3072,
      "intermediate_size": 12288,
      "num_hidden_layers": 5,
      "num_attention_heads": 24,
      "num_key_value_heads": 8,
      "head_dim": 128,
      "vocab_size": 262144,
      "is_causal": false,
      "sliding_window": 4096,
      "no_rope_layers": [4],
      "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
      "dflash_config": {
        "block_size": 16,
        "mask_token_id": 999,
        "target_layer_ids": [0, 10, 19, 29, 39],
        "tap_mode": "block_readout",
        "conv_kernel_size": 4,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 32
      }
    })");
    CHECK(kit::detect_drafter_kind(tf_dir.string(), det, err));
    CHECK(det.kind == kit::DrafterKind::Mistral5DFlash2);
    CHECK(det.dflash2.conv_kernel_size == 4u && !det.dflash2.is_causal && det.dflash2.active_block_size == 16u);
    CHECK(!det.dflash2.has_no_rope(0u) && det.dflash2.has_no_rope(4u));
    CHECK(!det.dflash2.is_full_attn(0u) && det.dflash2.is_full_attn(4u));
    CHECK(kit::resolve_mistral5_tap_points(det.dflash2, "", taps, err));
    CHECK(taps.size() == 5u && taps[0].source == kit::Mistral5TapSource::BlockReadout && taps[4].block_idx == 39u);

    // 3. sharar-project DFly2 (0-KV stub)
    const auto dfly_dir = td.path() / "dfly2";
    std::filesystem::create_directories(dfly_dir);
    write_text_file(dfly_dir / "config.json", R"({
      "architectures": ["DFly2DraftModel"],
      "model_type": "dfly2",
      "hidden_size": 3072,
      "intermediate_size": 9216,
      "num_hidden_layers": 4,
      "num_attention_heads": 16,
      "num_key_value_heads": 1,
      "head_dim": 256,
      "vocab_size": 262144,
      "mask_token_id": 999,
      "target_layer_ids": [21, 26, 31, 35],
      "target_kv_layers": [22, 27, 32, 36],
      "target_index_layer": [22, 27, 32, 36],
      "target_index_topk": 2048,
      "enable_confidence_head": true
    })");
    CHECK(kit::detect_drafter_kind(dfly_dir.string(), det, err));
    CHECK(det.kind == kit::DrafterKind::Mistral5DFly2);
    CHECK(det.dfly2.num_hidden_layers == 4u && det.dfly2.head_dim == 256u && det.dfly2.target_index_topk == 2048u);
    CHECK(det.dfly2.target_kv_layers.size() == 4u && det.dfly2.target_kv_layers[0] == 22u);

    // 4. Qwen4 DFlash2 auto-detect
    const auto q4_dir = td.path() / "qwen4_df2";
    std::filesystem::create_directories(q4_dir);
    write_text_file(q4_dir / "config.json", R"({
      "hidden_size": 2048,
      "intermediate_size": 6144,
      "num_hidden_layers": 5,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 128,
      "vocab_size": 248320,
      "rope_theta": 10000000.0,
      "dflash_config": {
        "block_size": 8,
        "mask_token_id": 248077,
        "target_layer_ids": [4, 12, 20, 28, 36],
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16
      }
    })");
    CHECK(kit::detect_drafter_kind(q4_dir.string(), det, err));
    CHECK(det.kind == kit::DrafterKind::Qwen4DFlash2);
}

void test_block_verify_min_p_cpu() {
    // Verify exact min_p=0.005 truncation rejects tail tokens outside target support!
    constexpr uint32_t kV = 4u;
    constexpr uint32_t kK = 4u;
    // Row 0: logits [10.0, 9.0, 0.0, -5.0] at T=1.0 -> p0 ~ 0.731, p1 ~ 0.269, p2 ~ 3.3e-5 < 0.005*p0 (pruned!)
    const int32_t tk_ids[kV * kK] = {
        10, 11, 12, 13,
        20, 21, 22, 23,
        30, 31, 32, 33,
        40, 41, 42, 43,
    };
    const float tk_vals[kV * kK] = {
        10.0f, 9.0f, 0.0f, -5.0f,
        10.0f, 1.0f, 0.0f, -5.0f,
        10.0f, 1.0f, 0.0f, -5.0f,
        10.0f, 1.0f, 0.0f, -5.0f,
    };

    // Greedy exact match on 2 drafts then mismatch on 3rd.
    const int32_t greedy_draft[3] = {10, 20, 99};
    const auto gres = kit::verify_accept_block_min_p_cpu(
        tk_ids, tk_vals, kV, kK, greedy_draft, nullptr, false, true,
        0.0f, 1.0f, 0.005f, 42ull, 0, 2, -1);
    CHECK(gres.matched_drafts == 2u && gres.accepted == 3u && gres.bonus_tok == 30);

    // Stochastic T=1.0, min_p=0.005: proposing pruned tail token 12 MUST be rejected (p(12) == 0 after min_p!).
    const int32_t bad_draft[3] = {12, 20, 30};
    kit::DraftPosDist dists[3]{};
    for (uint32_t i = 0u; i < 3u; ++i) {
        dists[i].count = 2u;
        dists[i].ids[0] = bad_draft[i];
        dists[i].probs[0] = 0.8f;
        dists[i].ids[1] = tk_ids[i * kK];
        dists[i].probs[1] = 0.2f;
    }
    const auto sres = kit::verify_accept_block_min_p_cpu(
        tk_ids, tk_vals, kV, kK, bad_draft, dists, true, true,
        1.0f, 1.0f, 0.005f, 12345ull, 7, 2, -1);
    CHECK(sres.matched_drafts == 0u && sres.accepted == 1u);
    CHECK(sres.bonus_tok == 10 || sres.bonus_tok == 11);  // Only surviving min_p support!

    // V > 1 with nullptr draft_ids must fail safely without dereferencing draft_ids.
    const auto null_res = kit::verify_accept_block_min_p_cpu(
        tk_ids, tk_vals, kV, kK, nullptr, nullptr, false, true,
        0.0f, 1.0f, 0.005f, 42ull, 0, 2, -1);
    CHECK(null_res.accepted == 0u && null_res.matched_drafts == 0u && null_res.bonus_tok == -1);

    // V == 1 with nullptr draft_ids is valid (0 draft tokens, pure bonus/target sample).
    const auto single_res = kit::verify_accept_block_min_p_cpu(
        tk_ids, tk_vals, 1u, kK, nullptr, nullptr, false, true,
        0.0f, 1.0f, 0.005f, 42ull, 0, 2, -1);
    CHECK(single_res.accepted == 1u && single_res.matched_drafts == 0u && single_res.bonus_tok == 10);
}

}  // namespace

void test_mistral5_spec_decode() {
    g_failures = 0;
    test_mtp_hot_k_policy_and_kv_ring();
    test_mtp_q2_q3_quant_and_eval();
    test_hybrid_verify_route_planner();
    test_ssd_aware_spec_cost_model();
    test_spec_cost_model_nan_inf_overflow_safety();
    test_drafter_auto_detect_and_taps();
    test_block_verify_min_p_cpu();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_mistral5_spec_decode failed: %d check(s)\n", g_failures);
        std::abort();
    }
    std::printf("[PASS] mistral5_spec_decode (Hot-K Q2/Q3 MTP, 32K FP8 KV, hybrid route dedup, SSD SpecCostModel, DrafterKind, BlockVerify min_p)\n");
}
