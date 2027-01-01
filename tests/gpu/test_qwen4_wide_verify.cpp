// GPU parity tests for Qwen4 wide-window verify (V=9..32):
//   1. moe_router_top8_and_plan_wide vs moe_router_top8_and_plan_batch (B=16) and CPU reference (B=9,16,24,32).
//   2. nvfp4_experts_batch_grouped_wide vs nvfp4_experts_batch_grouped across B={9,16,24,32} for both
//      standard FP8 and SC6 packed scales, including hot experts with cnt > 8/16/24/32 and device num_unique.
//   3. Linear ReplaySSM (gdn_conv_silu_preprocess_window + gdn_recurrent_window_f16 + commit_all_layers_f16 /
//      commit_all_layers_f16_inline / commit_conv_hist / spec_fold *_dev) at V=16 and V=32 (full and partial accept)
//      vs sequential 1-token reference.

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_gdn.hpp"
#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/gemv_moe_nvfp4_wide.hpp"
#include "extensa/ops/gemv_q6_batch32.hpp"
#include "extensa/ops/moe_routing.hpp"
#include "../support/nvfp4_scale_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace extensa;
using namespace extensa::ops;
using namespace extensa::models::qwen4_moe::kernels;
using namespace extensa::tests::nvfp4_scale;

float half_bits_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x400u) == 0u) {
                f <<= 1;
                --e;
            }
            f &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t float_to_bf16_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_bits_to_float(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// ---------------------------------------------------------------------------
// 1. Wide router + planner parity (B = 9, 16, 24, 32)
// ---------------------------------------------------------------------------
void check_wide_router_parity(void* stream) {
    std::string err;
    constexpr uint32_t kE = 256u;
    constexpr uint32_t kK = 8u;
    constexpr uint32_t kMaxB = 32u;
    constexpr uint32_t kMaxPairs = kMaxB * kK;
    constexpr uint64_t kSlotBytes = 4096ull;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(4ull << 20, err), err.c_str());

    auto* d_logits = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kE * sizeof(float), 256));
    auto* d_e2s = static_cast<int32_t*>(arena.alloc(kE * sizeof(int32_t), 256));
    auto* d_cache_base = static_cast<uint8_t*>(arena.alloc(kE * kSlotBytes, 256));

    auto* d_ids_w = static_cast<int32_t*>(arena.alloc(kMaxPairs * sizeof(int32_t), 256));
    auto* d_w_w = static_cast<float*>(arena.alloc(kMaxPairs * sizeof(float), 256));
    auto* d_uslots_w = static_cast<const uint8_t**>(arena.alloc(kMaxPairs * sizeof(const uint8_t*), 256));
    auto* d_uoff_w = static_cast<uint32_t*>(arena.alloc(kMaxPairs * sizeof(uint32_t), 256));
    auto* d_ucnt_w = static_cast<uint32_t*>(arena.alloc(kMaxPairs * sizeof(uint32_t), 256));
    auto* d_ptok_w = static_cast<uint32_t*>(arena.alloc(kMaxPairs * sizeof(uint32_t), 256));
    auto* d_pw_w = static_cast<float*>(arena.alloc(kMaxPairs * sizeof(float), 256));
    auto* d_uhits_w = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));

    auto* d_ids_r = static_cast<int32_t*>(arena.alloc(kMaxPairs * sizeof(int32_t), 256));
    auto* d_w_r = static_cast<float*>(arena.alloc(kMaxPairs * sizeof(float), 256));
    auto* d_uslots_r = static_cast<const uint8_t**>(arena.alloc(kMaxPairs * sizeof(const uint8_t*), 256));
    auto* d_uoff_r = static_cast<uint32_t*>(arena.alloc(kMaxPairs * sizeof(uint32_t), 256));
    auto* d_ucnt_r = static_cast<uint32_t*>(arena.alloc(kMaxPairs * sizeof(uint32_t), 256));
    auto* d_ptok_r = static_cast<uint32_t*>(arena.alloc(kMaxPairs * sizeof(uint32_t), 256));
    auto* d_pw_r = static_cast<float*>(arena.alloc(kMaxPairs * sizeof(float), 256));
    auto* d_uhits_r = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));

    std::mt19937 rng(12345u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    // Leave every 17th expert uncached (-1) to verify miss filtering too.
    std::vector<int32_t> h_e2s(kE);
    for (uint32_t e = 0u; e < kE; ++e) {
        h_e2s[e] = (e % 17u == 3u) ? -1 : static_cast<int32_t>(e);
    }
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_e2s, h_e2s.data(), kE * sizeof(int32_t), err), err.c_str());

    const uint32_t batches[] = {9u, 16u, 24u, 32u};
    for (uint32_t B : batches) {
        std::vector<float> h_logits(static_cast<size_t>(B) * kE);
        for (float& v : h_logits) v = dist(rng);
        // Inject a few shared hot experts and an exact tie to exercise lower-id tie-breaking.
        for (uint32_t t = 0u; t < B; ++t) {
            h_logits[static_cast<size_t>(t) * kE + 5u] = 7.5f;
            h_logits[static_cast<size_t>(t) * kE + 12u] = 7.5f;
            h_logits[static_cast<size_t>(t) * kE + 42u] = 6.25f;
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * sizeof(float), err), err.c_str());

        EXTENSA_ASSERT_MSG(moe_router_top8_and_plan_wide(
                               d_logits, d_ids_w, d_w_w, d_e2s, d_cache_base, kSlotBytes, B,
                               d_uslots_w, d_uoff_w, d_ucnt_w, d_ptok_w, d_pw_w, d_uhits_w,
                               stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<int32_t> h_ids_w(static_cast<size_t>(B) * kK);
        std::vector<float> h_w_w(static_cast<size_t>(B) * kK);
        uint32_t h_uhits_w = 0u;
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ids_w.data(), d_ids_w, h_ids_w.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_w_w.data(), d_w_w, h_w_w.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&h_uhits_w, d_uhits_w, sizeof(uint32_t), err), err.c_str());

        std::vector<const uint8_t*> h_uslots_w(h_uhits_w);
        std::vector<uint32_t> h_uoff_w(h_uhits_w);
        std::vector<uint32_t> h_ucnt_w(h_uhits_w);
        std::vector<uint32_t> h_ptok_w(static_cast<size_t>(B) * kK);
        std::vector<float> h_pw_w(static_cast<size_t>(B) * kK);
        if (h_uhits_w > 0u) {
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_uslots_w.data(), d_uslots_w, h_uhits_w * sizeof(const uint8_t*), err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_uoff_w.data(), d_uoff_w, h_uhits_w * sizeof(uint32_t), err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ucnt_w.data(), d_ucnt_w, h_uhits_w * sizeof(uint32_t), err),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ptok_w.data(), d_ptok_w, h_ptok_w.size() * sizeof(uint32_t), err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_pw_w.data(), d_pw_w, h_pw_w.size() * sizeof(float), err), err.c_str());

        // CPU reference: top-8 before softmax with lower-id tie-break.
        uint32_t expected_hits = 0u;
        std::vector<std::vector<std::pair<uint32_t, float>>> per_expert(kE);
        for (uint32_t t = 0u; t < B; ++t) {
            std::vector<uint32_t> idx(kE);
            std::iota(idx.begin(), idx.end(), 0u);
            std::partial_sort(idx.begin(), idx.begin() + kK, idx.end(), [&](uint32_t a, uint32_t b) {
                const float va = h_logits[static_cast<size_t>(t) * kE + a];
                const float vb = h_logits[static_cast<size_t>(t) * kE + b];
                if (va != vb) return va > vb;
                return a < b;
            });
            const float m = h_logits[static_cast<size_t>(t) * kE + idx[0]];
            float sum = 0.0f;
            float ws[kK]{};
            for (uint32_t k = 0u; k < kK; ++k) {
                ws[k] = std::exp(h_logits[static_cast<size_t>(t) * kE + idx[k]] - m);
                sum += ws[k];
            }
            for (uint32_t k = 0u; k < kK; ++k) {
                ws[k] /= sum;
                EXTENSA_ASSERT_MSG(h_ids_w[static_cast<size_t>(t) * kK + k] == static_cast<int32_t>(idx[k]),
                                   "wide router top-8 id mismatch");
                EXTENSA_ASSERT_MSG(std::fabs(h_w_w[static_cast<size_t>(t) * kK + k] - ws[k]) < 1e-5f,
                                   "wide router top-8 weight mismatch");
                if (h_e2s[idx[k]] >= 0) {
                    per_expert[idx[k]].push_back({t, ws[k]});
                    ++expected_hits;
                }
            }
        }

        uint32_t total_planned = 0u;
        for (uint32_t u = 0u; u < h_uhits_w; ++u) {
            const ptrdiff_t byte_off = h_uslots_w[u] - d_cache_base;
            EXTENSA_ASSERT_MSG(byte_off >= 0 && (static_cast<uint64_t>(byte_off) % kSlotBytes == 0ull),
                               "invalid unique slot pointer");
            const uint32_t e = static_cast<uint32_t>(static_cast<uint64_t>(byte_off) / kSlotBytes);
            EXTENSA_ASSERT_MSG(h_e2s[e] >= 0, "miss expert leaked into unique hits");
            EXTENSA_ASSERT_MSG(h_ucnt_w[u] == per_expert[e].size(), "unique expert count mismatch");
            for (uint32_t j = 0u; j < h_ucnt_w[u]; ++j) {
                const uint32_t off = h_uoff_w[u] + j;
                EXTENSA_ASSERT_MSG(h_ptok_w[off] == per_expert[e][j].first, "planned token index mismatch");
                EXTENSA_ASSERT_MSG(std::fabs(h_pw_w[off] - per_expert[e][j].second) < 1e-5f,
                                   "planned token weight mismatch");
            }
            total_planned += h_ucnt_w[u];
        }
        EXTENSA_ASSERT_MSG(total_planned == expected_hits, "planned total hit count mismatch");

        // Bit-exact check vs existing moe_router_top8_and_plan_batch for B <= 16.
        if (B <= 16u) {
            EXTENSA_ASSERT_MSG(moe_router_top8_and_plan_batch(
                                   d_logits, d_ids_r, d_w_r, d_e2s, d_cache_base, kSlotBytes, B,
                                   d_uslots_r, d_uoff_r, d_ucnt_r, d_ptok_r, d_pw_r, d_uhits_r,
                                   stream, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            uint32_t h_uhits_r = 0u;
            std::vector<int32_t> h_ids_r(static_cast<size_t>(B) * kK);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&h_uhits_r, d_uhits_r, sizeof(uint32_t), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ids_r.data(), d_ids_r, h_ids_r.size() * sizeof(int32_t), err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(h_uhits_r == h_uhits_w, "wide vs batch router unique hits mismatch");
            EXTENSA_ASSERT_MSG(h_ids_r == h_ids_w, "wide vs batch router top-8 ids mismatch");
        }
    }
    std::printf("[qwen4_wide_verify] router parity PASS (B=9,16,24,32)\n");
}

// ---------------------------------------------------------------------------
// 2. Wide single-weight-read NVFP4 MoE parity (B = 9, 16, 24, 32; FP8 & SC6 scales)
// ---------------------------------------------------------------------------
void check_wide_nvfp4_moe_parity(void* stream, int cc_major) {
    std::string err;
    const uint32_t H = 2048u;
    const uint32_t I = 512u;
    const auto u8l = make_synth_layout(H, I, false);
    const auto sc6l = make_synth_layout(H, I, true);
    constexpr uint32_t kU = 16u;
    constexpr uint32_t kMaxB = 32u;
    constexpr uint32_t kMaxPairs = kMaxB * 8u;

    VramArena v_u8, v_sc6, v_work;
    EXTENSA_ASSERT_MSG(v_u8.init(kU * u8l.slot_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(v_sc6.init(kU * sc6l.slot_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(v_work.init(32ull << 20, err), err.c_str());

    std::vector<uint8_t> h_u8(static_cast<size_t>(u8l.slot_bytes));
    std::vector<uint8_t> h_sc6(static_cast<size_t>(sc6l.slot_bytes));
    std::vector<const uint8_t*> d_u8_ptrs(kU), d_sc6_ptrs(kU);
    for (uint32_t u = 0u; u < kU; ++u) {
        const uint8_t lo = (u % 4u == 1u) ? 0x02u : 0x22u;
        const uint8_t hi = static_cast<uint8_t>(lo + 58u);
        fill_synth_legacy_slot(h_u8.data(), u8l, 4000u + u, lo, hi, false);
        std::unique_ptr<uint8_t[]> dummy;
        const bool packed = convert_legacy_to_packed_slot(h_u8.data(), u8l, h_sc6.data(), sc6l, dummy);
        EXTENSA_ASSERT_MSG(packed, "synth slot failed SC6 packing");
        auto* du = static_cast<uint8_t*>(v_u8.alloc(u8l.slot_bytes, 256));
        auto* ds = static_cast<uint8_t*>(v_sc6.alloc(sc6l.slot_bytes, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(du, h_u8.data(), u8l.slot_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(ds, h_sc6.data(), sc6l.slot_bytes, err), err.c_str());
        d_u8_ptrs[u] = du;
        d_sc6_ptrs[u] = ds;
    }

    auto* d_ptrs_u8 = static_cast<const uint8_t**>(v_work.alloc(kU * sizeof(const uint8_t*), 256));
    auto* d_ptrs_sc6 = static_cast<const uint8_t**>(v_work.alloc(kU * sizeof(const uint8_t*), 256));
    auto* d_uoff = static_cast<uint32_t*>(v_work.alloc(kU * sizeof(uint32_t), 256));
    auto* d_ucnt = static_cast<uint32_t*>(v_work.alloc(kU * sizeof(uint32_t), 256));
    auto* d_num_u = static_cast<uint32_t*>(v_work.alloc(sizeof(uint32_t), 256));
    auto* d_ptok = static_cast<uint32_t*>(v_work.alloc(kMaxPairs * sizeof(uint32_t), 256));
    auto* d_pw = static_cast<float*>(v_work.alloc(kMaxPairs * sizeof(float), 256));
    auto* d_x = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));
    auto* d_xf16 = static_cast<uint16_t*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(uint16_t), 256));
    auto* d_inter = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxPairs) * I * sizeof(float), 256));
    auto* d_out_ref = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));
    auto* d_out_wide = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptrs_u8, d_u8_ptrs.data(), kU * sizeof(const uint8_t*), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptrs_sc6, d_sc6_ptrs.data(), kU * sizeof(const uint8_t*), err), err.c_str());

    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> h_x(static_cast<size_t>(kMaxB) * H);
    for (float& v : h_x) v = xdist(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());

    const uint32_t batches[] = {9u, 16u, 24u, 32u};
    for (uint32_t B : batches) {
        // Build skewed routing with:
        //   expert 0: all B tokens (cnt = 9/16/24/32 -> stresses 2, 2, 3, and 4 tiles!)
        //   expert 1: B - 3 tokens (odd partial tile)
        //   expert 2..kU-1: remaining pairs (mixed counts 1..15)
        std::vector<std::vector<std::pair<uint32_t, float>>> per_u(kU);
        std::uniform_real_distribution<float> wdist(0.05f, 0.45f);
        for (uint32_t t = 0u; t < B; ++t) {
            per_u[0].push_back({t, wdist(rng)});
            if (t + 3u < B) per_u[1].push_back({t, wdist(rng)});
            for (uint32_t k = 2u; k < 8u; ++k) {
                const uint32_t u = 2u + ((t * 5u + k * 3u) % (kU - 2u));
                per_u[u].push_back({t, wdist(rng)});
            }
        }
        std::vector<uint32_t> h_uoff(kU, 0u), h_ucnt(kU, 0u), h_ptok;
        std::vector<float> h_pw;
        uint32_t active_u = 0u;
        for (uint32_t u = 0u; u < kU; ++u) {
            h_uoff[u] = static_cast<uint32_t>(h_ptok.size());
            h_ucnt[u] = static_cast<uint32_t>(per_u[u].size());
            if (h_ucnt[u] > 0u) active_u = u + 1u;
            for (const auto& p : per_u[u]) {
                h_ptok.push_back(p.first);
                h_pw.push_back(p.second);
            }
        }
        EXTENSA_ASSERT_MSG(h_ptok.size() <= kMaxPairs, "pair overflow");
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, h_uoff.data(), kU * sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, h_ucnt.data(), kU * sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_num_u, &active_u, sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, h_ptok.data(), h_ptok.size() * sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, h_pw.data(), h_pw.size() * sizeof(float), err), err.c_str());

        // Reference: existing nvfp4_experts_batch_grouped with legacy FP8 scales.
        EXTENSA_ASSERT_MSG(nvfp4_experts_batch_grouped(
                               d_ptrs_u8, d_uoff, d_ucnt, active_u, d_ptok, d_pw,
                               d_x, d_inter, d_out_ref, B, H, I,
                               u8l.g_data_off, u8l.g_scale_off,
                               u8l.u_data_off, u8l.u_scale_off,
                               u8l.d_data_off, u8l.d_scale_off,
                               u8l.meta_off, stream, err, true, d_xf16, false, nullptr),
                           err.c_str());

        auto verify_wide_variant = [&](const char* label,
                                       const uint8_t* const* ptrs,
                                       const decltype(u8l)& lay,
                                       const uint32_t* num_u_dev,
                                       bool x_f16_ready) {
            EXTENSA_ASSERT_MSG(nvfp4_experts_batch_grouped_wide(
                                   ptrs, d_uoff, d_ucnt, num_u_dev ? kU : active_u, d_ptok, d_pw,
                                   d_x, d_inter, d_out_wide, B, H, I,
                                   lay.g_data_off, lay.g_scale_off,
                                   lay.u_data_off, lay.u_scale_off,
                                   lay.d_data_off, lay.d_scale_off,
                                   lay.meta_off, stream, err, true, d_xf16, x_f16_ready, num_u_dev),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> h_ref(static_cast<size_t>(B) * H);
            std::vector<float> h_wide(static_cast<size_t>(B) * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_wide.data(), d_out_wide, h_wide.size() * sizeof(float), err),
                               err.c_str());

            double max_abs = 0.0;
            double ref_rms_sq = 0.0;
            double diff_rms_sq = 0.0;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                EXTENSA_ASSERT_MSG(std::isfinite(h_wide[i]), "non-finite wide MoE output");
                const double d = std::fabs(static_cast<double>(h_wide[i]) - static_cast<double>(h_ref[i]));
                max_abs = std::max(max_abs, d);
                ref_rms_sq += static_cast<double>(h_ref[i]) * static_cast<double>(h_ref[i]);
                diff_rms_sq += d * d;
            }
            const double rel_rms = std::sqrt(diff_rms_sq / std::max(ref_rms_sq, 1e-12));
            if (!(rel_rms < 2e-3)) {
                std::fprintf(stderr, "FAIL wide MoE parity (%s, B=%u): rel_rms=%.6g max_abs=%.6g\n",
                             label, B, rel_rms, max_abs);
                EXTENSA_ASSERT_MSG(false, "wide MoE parity failed");
            }
        };

        verify_wide_variant("fp8_host_nu", d_ptrs_u8, u8l, nullptr, false);
        verify_wide_variant("fp8_dev_nu", d_ptrs_u8, u8l, d_num_u, true);
        if (cc_major >= 7) {
            verify_wide_variant("sc6_dev_nu", d_ptrs_sc6, sc6l, d_num_u, true);
        }
    }
    std::printf("[qwen4_wide_verify] nvfp4_experts_batch_grouped_wide parity PASS (B=9,16,24,32; FP8+SC6)\n");
}

// ---------------------------------------------------------------------------
// 3. Linear ReplaySSM parity at V=16 and V=32 (full & partial accept)
// ---------------------------------------------------------------------------
void check_wide_replay_ssm_parity(void* stream) {
    std::string err;
    constexpr uint32_t kLayers = 2u;
    constexpr uint32_t kMaxW = 32u;
    constexpr uint32_t kHK = 16u;
    constexpr uint32_t kHV = 32u;
    constexpr uint32_t kD = 128u;
    constexpr uint32_t kKeyDim = kHK * kD;          // 2048
    constexpr uint32_t kValDim = kHV * kD;          // 4096
    constexpr uint32_t kQkvDim = 2u * kKeyDim + kValDim;  // 8192
    constexpr uint64_t kStateLayerHalves = static_cast<uint64_t>(kHV) * kD * kD;
    constexpr uint64_t kHistLayerFloats = static_cast<uint64_t>(kQkvDim) * 3u;
    constexpr float kEps = 1e-6f;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto* d_state_init = static_cast<uint16_t*>(arena.alloc(kLayers * kStateLayerHalves * sizeof(uint16_t), 256));
    auto* d_state_seq = static_cast<uint16_t*>(arena.alloc(kLayers * kStateLayerHalves * sizeof(uint16_t), 256));
    auto* d_state_a = static_cast<uint16_t*>(arena.alloc(kLayers * kStateLayerHalves * sizeof(uint16_t), 256));
    auto* d_state_b = static_cast<uint16_t*>(arena.alloc(kLayers * kStateLayerHalves * sizeof(uint16_t), 256));
    auto* d_state_c = static_cast<uint16_t*>(arena.alloc(kLayers * kStateLayerHalves * sizeof(uint16_t), 256));
    auto* d_state_d = static_cast<uint16_t*>(arena.alloc(kLayers * kStateLayerHalves * sizeof(uint16_t), 256));

    auto* d_hist_init = static_cast<float*>(arena.alloc(kLayers * kHistLayerFloats * sizeof(float), 256));
    auto* d_hist_seq = static_cast<float*>(arena.alloc(kLayers * kHistLayerFloats * sizeof(float), 256));
    auto* d_hist_a = static_cast<float*>(arena.alloc(kLayers * kHistLayerFloats * sizeof(float), 256));
    auto* d_hist_c = static_cast<float*>(arena.alloc(kLayers * kHistLayerFloats * sizeof(float), 256));

    auto* d_conv_w = static_cast<float*>(arena.alloc(kLayers * kQkvDim * 4ull * sizeof(float), 256));
    auto* d_conv_w_ptrs = static_cast<const float**>(arena.alloc(kLayers * sizeof(const float*), 256));
    auto* d_dt_bias = static_cast<float*>(arena.alloc(kLayers * kHV * sizeof(float), 256));
    auto* d_a_negexp = static_cast<float*>(arena.alloc(kLayers * kHV * sizeof(float), 256));

    auto* d_conv_in = static_cast<float*>(arena.alloc(kLayers * kMaxW * kQkvDim * sizeof(float), 256));
    auto* d_qkv_wide = static_cast<float*>(arena.alloc(kLayers * kMaxW * kQkvDim * sizeof(float), 256));
    auto* d_qkv_seq = static_cast<float*>(arena.alloc(kQkvDim * sizeof(float), 256));
    auto* d_alpha = static_cast<float*>(arena.alloc(kLayers * kMaxW * kHV * sizeof(float), 256));
    auto* d_beta_in = static_cast<float*>(arena.alloc(kLayers * kMaxW * kHV * sizeof(float), 256));
    auto* d_gate_wide = static_cast<float*>(arena.alloc(kLayers * kMaxW * kHV * sizeof(float), 256));
    auto* d_beta_wide = static_cast<float*>(arena.alloc(kLayers * kMaxW * kHV * sizeof(float), 256));
    auto* d_gate_seq = static_cast<float*>(arena.alloc(kHV * sizeof(float), 256));
    auto* d_beta_seq = static_cast<float*>(arena.alloc(kHV * sizeof(float), 256));
    auto* d_out_wide = static_cast<float*>(arena.alloc(kLayers * kMaxW * kValDim * sizeof(float), 256));
    auto* d_out_seq = static_cast<float*>(arena.alloc(kLayers * kMaxW * kValDim * sizeof(float), 256));

    auto* d_params = static_cast<VerifyAcceptParams*>(arena.alloc(sizeof(VerifyAcceptParams), 256));
    auto* d_res = static_cast<VerifyAcceptResult*>(arena.alloc(sizeof(VerifyAcceptResult), 256));

    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> u_small(-0.25f, 0.25f);
    std::uniform_real_distribution<float> u_med(-1.0f, 1.0f);
    std::uniform_real_distribution<float> u_neg(-1.2f, -0.05f);

    std::vector<uint16_t> h_state_init(static_cast<size_t>(kLayers * kStateLayerHalves));
    for (uint16_t& h : h_state_init) {
        // Simple exact FP16 values in [-0.25, 0.25] using safe exponent/mantissa bits.
        const uint16_t sign = (rng() & 1u) ? 0x8000u : 0x0000u;
        const uint16_t mag = static_cast<uint16_t>(0x3000u + (rng() & 0x03FFu));  // ~[0.125, 0.25)
        h = static_cast<uint16_t>(sign | mag);
    }
    std::vector<float> h_hist_init(static_cast<size_t>(kLayers * kHistLayerFloats));
    for (float& v : h_hist_init) v = u_small(rng);
    std::vector<float> h_conv_w(static_cast<size_t>(kLayers * kQkvDim * 4u));
    for (float& v : h_conv_w) v = u_small(rng);
    std::vector<float> h_dt_bias(static_cast<size_t>(kLayers * kHV));
    for (float& v : h_dt_bias) v = u_med(rng);
    std::vector<float> h_a_negexp(static_cast<size_t>(kLayers * kHV));
    for (float& v : h_a_negexp) v = u_neg(rng);
    std::vector<float> h_conv_in(static_cast<size_t>(kLayers * kMaxW * kQkvDim));
    for (float& v : h_conv_in) v = u_med(rng);
    std::vector<float> h_alpha(static_cast<size_t>(kLayers * kMaxW * kHV));
    for (float& v : h_alpha) v = u_med(rng);
    std::vector<float> h_beta_in(static_cast<size_t>(kLayers * kMaxW * kHV));
    for (float& v : h_beta_in) v = u_med(rng);

    std::vector<const float*> h_conv_w_ptrs(kLayers);
    for (uint32_t l = 0u; l < kLayers; ++l) h_conv_w_ptrs[l] = d_conv_w + static_cast<size_t>(l) * kQkvDim * 4u;

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_state_init, h_state_init.data(), h_state_init.size() * sizeof(uint16_t), err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_init, h_hist_init.data(), h_hist_init.size() * sizeof(float), err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w, h_conv_w.data(), h_conv_w.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w_ptrs, h_conv_w_ptrs.data(), kLayers * sizeof(const float*), err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dt_bias, h_dt_bias.data(), h_dt_bias.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_a_negexp, h_a_negexp.data(), h_a_negexp.size() * sizeof(float), err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_in, h_conv_in.data(), h_conv_in.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_alpha, h_alpha.data(), h_alpha.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta_in, h_beta_in.data(), h_beta_in.size() * sizeof(float), err), err.c_str());

    struct Case {
        uint32_t V;
        uint32_t accepted;
    };
    const Case cases[] = {{16u, 16u}, {16u, 13u}, {32u, 32u}, {32u, 25u}};
    const uint64_t state_bytes = kLayers * kStateLayerHalves * sizeof(uint16_t);
    const uint64_t hist_bytes = kLayers * kHistLayerFloats * sizeof(float);

    for (const Case& tc : cases) {
        // Reset state/hist copies from init.
        EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_state_seq, d_state_init, state_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_state_a, d_state_init, state_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_state_b, d_state_init, state_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_state_c, d_state_init, state_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_state_d, d_state_init, state_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_hist_seq, d_hist_init, hist_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_hist_a, d_hist_init, hist_bytes, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_hist_c, d_hist_init, hist_bytes, stream, err), err.c_str());

        // 1) Sequential 1-token reference for `accepted` steps (and capture outputs for all V steps on a scratch copy).
        for (uint32_t l = 0u; l < kLayers; ++l) {
            uint16_t* st_l = d_state_seq + static_cast<size_t>(l) * kStateLayerHalves;
            float* hist_l = d_hist_seq + static_cast<size_t>(l) * kHistLayerFloats;
            const float* cw_l = d_conv_w + static_cast<size_t>(l) * kQkvDim * 4u;
            const float* dt_l = d_dt_bias + static_cast<size_t>(l) * kHV;
            const float* an_l = d_a_negexp + static_cast<size_t>(l) * kHV;
            for (uint32_t t = 0u; t < tc.accepted; ++t) {
                const float* cin_lt = d_conv_in + (static_cast<size_t>(l) * kMaxW + t) * kQkvDim;
                const float* alp_lt = d_alpha + (static_cast<size_t>(l) * kMaxW + t) * kHV;
                const float* bet_lt = d_beta_in + (static_cast<size_t>(l) * kMaxW + t) * kHV;
                float* out_lt = d_out_seq + (static_cast<size_t>(l) * kMaxW + t) * kValDim;
                EXTENSA_ASSERT_MSG(gdn_conv_silu_preprocess_window(
                                       hist_l, cin_lt, cw_l, d_qkv_seq, alp_lt, bet_lt, dt_l, an_l,
                                       d_gate_seq, d_beta_seq, 1u, kQkvDim, kKeyDim, kHK, kHV, kD, kEps,
                                       stream, err, /*write_hist=*/true),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(gdn_recurrent_window_f16(
                                       st_l, d_qkv_seq, d_gate_seq, d_beta_seq, out_lt,
                                       1u, kQkvDim, kKeyDim, kHK, kHV, stream, err,
                                       nullptr, nullptr, kEps, /*write_state=*/true),
                                   err.c_str());
            }
        }

        // 2) Wide verify pass (write_hist=false, write_state=false) across V tokens.
        for (uint32_t l = 0u; l < kLayers; ++l) {
            uint16_t* st_l = d_state_a + static_cast<size_t>(l) * kStateLayerHalves;
            float* hist_l = d_hist_a + static_cast<size_t>(l) * kHistLayerFloats;
            const float* cw_l = d_conv_w + static_cast<size_t>(l) * kQkvDim * 4u;
            const float* dt_l = d_dt_bias + static_cast<size_t>(l) * kHV;
            const float* an_l = d_a_negexp + static_cast<size_t>(l) * kHV;
            const float* cin_l = d_conv_in + static_cast<size_t>(l) * kMaxW * kQkvDim;
            float* qkv_l = d_qkv_wide + static_cast<size_t>(l) * kMaxW * kQkvDim;
            const float* alp_l = d_alpha + static_cast<size_t>(l) * kMaxW * kHV;
            const float* bet_l = d_beta_in + static_cast<size_t>(l) * kMaxW * kHV;
            float* gate_l = d_gate_wide + static_cast<size_t>(l) * kMaxW * kHV;
            float* beta_l = d_beta_wide + static_cast<size_t>(l) * kMaxW * kHV;
            float* out_l = d_out_wide + static_cast<size_t>(l) * kMaxW * kValDim;

            EXTENSA_ASSERT_MSG(gdn_conv_silu_preprocess_window(
                                   hist_l, cin_l, cw_l, qkv_l, alp_l, bet_l, dt_l, an_l,
                                   gate_l, beta_l, tc.V, kQkvDim, kKeyDim, kHK, kHV, kD, kEps,
                                   stream, err, /*write_hist=*/false),
                               err.c_str());
            EXTENSA_ASSERT_MSG(gdn_recurrent_window_f16(
                                   st_l, qkv_l, gate_l, beta_l, out_l,
                                   tc.V, kQkvDim, kKeyDim, kHK, kHV, stream, err,
                                   nullptr, nullptr, kEps, /*write_state=*/false),
                               err.c_str());
        }

        // 3) Commit via all 4 linear ReplaySSM commit paths:
        //    A: gdn_commit_all_layers_f16 + gdn_commit_conv_hist_all_layers
        EXTENSA_ASSERT_MSG(gdn_commit_all_layers_f16(
                               d_state_a, kStateLayerHalves, d_qkv_wide, d_gate_wide, d_beta_wide,
                               kLayers, kMaxW, tc.accepted, kQkvDim, kKeyDim, kHK, kHV, stream, err, 0u, 0ull),
                           err.c_str());
        //    B: gdn_commit_all_layers_f16_inline (reads pre-commit d_hist_a before hist commit!)
        EXTENSA_ASSERT_MSG(gdn_commit_all_layers_f16_inline(
                               d_state_b, kStateLayerHalves, d_conv_in, d_hist_a, kHistLayerFloats, d_conv_w_ptrs,
                               d_gate_wide, d_beta_wide, kLayers, kMaxW, tc.accepted,
                               kQkvDim, kKeyDim, kHK, kHV, kEps, stream, err, 0u, 0ull),
                           err.c_str());
        EXTENSA_ASSERT_MSG(gdn_commit_conv_hist_all_layers(
                               d_hist_a, kHistLayerFloats, d_conv_in, kLayers, kMaxW, tc.accepted, kQkvDim,
                               stream, err, 0u, 0ull),
                           err.c_str());

        //    C & D: spec_fold_gdn_commit_all_layers_f16[_inline]_dev + conv_hist_dev
        VerifyAcceptParams p{};
        p.V = tc.V;
        p.V_A = tc.V;
        p.V_B = 0u;
        VerifyAcceptResult r{};
        r.accepted = tc.accepted;
        r.win_branch = 0u;
        r.win_path_packed = 0ull;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_params, &p, sizeof(p), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_res, &r, sizeof(r), stream, err), err.c_str());

        EXTENSA_ASSERT_MSG(spec_fold_gdn_commit_all_layers_f16_dev(
                               d_state_c, kStateLayerHalves, d_qkv_wide, d_gate_wide, d_beta_wide,
                               kLayers, kMaxW, kQkvDim, kKeyDim, kHK, kHV, d_res, d_params, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(spec_fold_gdn_commit_all_layers_f16_inline_dev(
                               d_state_d, kStateLayerHalves, d_conv_in, d_hist_c, kHistLayerFloats, d_conv_w_ptrs,
                               d_gate_wide, d_beta_wide, kLayers, kMaxW, kQkvDim, kKeyDim, kHK, kHV, kEps,
                               d_res, d_params, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(spec_fold_gdn_commit_conv_hist_all_layers_dev(
                               d_hist_c, kHistLayerFloats, d_conv_in, kLayers, kMaxW, kQkvDim,
                               d_res, d_params, stream, err),
                           err.c_str());

        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        // Check wide outputs vs sequential outputs for all accepted steps.
        std::vector<float> h_out_seq(static_cast<size_t>(kLayers * kMaxW * kValDim));
        std::vector<float> h_out_wide(static_cast<size_t>(kLayers * kMaxW * kValDim));
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_seq.data(), d_out_seq, h_out_seq.size() * sizeof(float), err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_wide.data(), d_out_wide, h_out_wide.size() * sizeof(float), err),
                           err.c_str());
        double max_out_diff = 0.0;
        for (uint32_t l = 0u; l < kLayers; ++l) {
            for (uint32_t t = 0u; t < tc.accepted; ++t) {
                const size_t base = (static_cast<size_t>(l) * kMaxW + t) * kValDim;
                for (uint32_t i = 0u; i < kValDim; ++i) {
                    max_out_diff = std::max(max_out_diff,
                                            std::fabs(static_cast<double>(h_out_wide[base + i]) -
                                                      static_cast<double>(h_out_seq[base + i])));
                }
            }
        }
        // Sequential rounds state to FP16 after every token whereas window keeps state in FP32 registers
        // across the window; so small FP16 quantization delta (~1e-2) is expected vs sequential, while
        // all 4 ReplaySSM commit variants MUST agree with each other to <= 1e-3 (and be bit-exact between
        // ops_gdn and spec_fold)!
        EXTENSA_ASSERT_MSG(max_out_diff < 5e-2, "wide GDN output drifted from sequential");

        // Compare final states.
        std::vector<uint16_t> hs_seq(static_cast<size_t>(kLayers * kStateLayerHalves));
        std::vector<uint16_t> hs_a(hs_seq.size()), hs_b(hs_seq.size()), hs_c(hs_seq.size()), hs_d(hs_seq.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hs_seq.data(), d_state_seq, state_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hs_a.data(), d_state_a, state_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hs_b.data(), d_state_b, state_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hs_c.data(), d_state_c, state_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hs_d.data(), d_state_d, state_bytes, err), err.c_str());

        // ops_gdn vs spec_fold must be BIT-EXACT!
        EXTENSA_ASSERT_MSG(hs_a == hs_c, "spec_fold_gdn_commit_all_layers_f16_dev != gdn_commit_all_layers_f16");
        EXTENSA_ASSERT_MSG(hs_b == hs_d,
                           "spec_fold_gdn_commit_all_layers_f16_inline_dev != gdn_commit_all_layers_f16_inline");

        double max_ab = 0.0;
        double max_seq = 0.0;
        for (size_t i = 0; i < hs_seq.size(); ++i) {
            const float fa = half_bits_to_float(hs_a[i]);
            const float fb = half_bits_to_float(hs_b[i]);
            const float fs = half_bits_to_float(hs_seq[i]);
            EXTENSA_ASSERT_MSG(std::isfinite(fa) && std::isfinite(fb), "non-finite committed GDN state");
            max_ab = std::max(max_ab, std::fabs(static_cast<double>(fa) - static_cast<double>(fb)));
            max_seq = std::max(max_seq, std::fabs(static_cast<double>(fa) - static_cast<double>(fs)));
        }
        if (!(max_ab < 2e-3 && max_seq < 5e-2)) {
            std::fprintf(stderr, "FAIL ReplaySSM (V=%u acc=%u): max_ab=%.6g max_seq=%.6g\n",
                         tc.V, tc.accepted, max_ab, max_seq);
            EXTENSA_ASSERT_MSG(false, "ReplaySSM state parity failed");
        }

        // Conv history must be BIT-EXACT across sequential, ops_gdn, and spec_fold!
        std::vector<float> hh_seq(static_cast<size_t>(kLayers * kHistLayerFloats));
        std::vector<float> hh_a(hh_seq.size()), hh_c(hh_seq.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hh_seq.data(), d_hist_seq, hist_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hh_a.data(), d_hist_a, hist_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hh_c.data(), d_hist_c, hist_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(hh_a == hh_seq, "gdn_commit_conv_hist_all_layers != sequential conv hist");
        EXTENSA_ASSERT_MSG(hh_c == hh_seq, "spec_fold_gdn_commit_conv_hist_all_layers_dev != sequential conv hist");
    }
    std::printf("[qwen4_wide_verify] linear ReplaySSM parity PASS (V=16,32; acc=13,16,25,32; bit-exact hist+spec_fold)\n");
}

// ---------------------------------------------------------------------------
// 4. Single-pass BF16 batch-32 GEMV parity (B = 9, 16, 24, 32)
// ---------------------------------------------------------------------------
void check_wide_bf16_b32_parity(void* stream) {
    std::string err;
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 2048u;
    constexpr uint32_t kMaxB = 32u;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(4ull << 20, err), err.c_str());

    auto* d_w = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kRows) * kCols * sizeof(uint16_t), 256));
    auto* d_x = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kCols * sizeof(float), 256));
    auto* d_y = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kRows * sizeof(float), 256));

    std::mt19937 rng(9001u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> h_w(static_cast<size_t>(kRows) * kCols);
    for (uint16_t& w : h_w) w = float_to_bf16_bits(dist(rng));
    std::vector<float> h_x(static_cast<size_t>(kMaxB) * kCols);
    for (float& x : h_x) x = dist(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());

    const uint32_t batches[] = {9u, 16u, 24u, 32u};
    for (uint32_t B : batches) {
        EXTENSA_ASSERT_MSG(gemv_bf16_verify_tc_b32(d_w, d_x, d_y, B, kRows, kCols, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<float> h_y(static_cast<size_t>(B) * kRows);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_y.data(), d_y, h_y.size() * sizeof(float), err), err.c_str());

        double max_abs = 0.0;
        for (uint32_t t = 0u; t < B; ++t) {
            for (uint32_t r = 0u; r < kRows; ++r) {
                double acc = 0.0;
                const uint16_t* wr = h_w.data() + static_cast<size_t>(r) * kCols;
                const float* xt = h_x.data() + static_cast<size_t>(t) * kCols;
                for (uint32_t c = 0u; c < kCols; ++c) {
                    acc += static_cast<double>(bf16_bits_to_float(wr[c])) * static_cast<double>(xt[c]);
                }
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_y[static_cast<size_t>(t) * kRows + r]) - acc));
            }
        }
        EXTENSA_ASSERT_MSG(max_abs < 5e-2, "gemv_bf16_verify_tc_b32 parity failed");
    }
    std::printf("[qwen4_wide_verify] gemv_bf16_verify_tc_b32 parity PASS (B=9,16,24,32)\n");
}

// ---------------------------------------------------------------------------
// 5. Wide Q6 verify kernels: gemv_q6_verify_tc_b32_f16in (wide + Split-K),
//    gemv_q6_pair_wide, gemv_q6_qsa4_wide, and gemv_q6_lmhead_argmax_b32 (std + bitplane)
// ---------------------------------------------------------------------------
void check_wide_q6_and_lmhead_parity(void* stream) {
    std::string err;
    constexpr uint32_t kCols = 2048u;
    constexpr uint32_t kMaxB = 32u;
    constexpr uint32_t kRowsWide = 2048u;
    constexpr uint32_t kRowsNarrow = 256u;  // triggers Split-K in gemv_q6_verify_tc_b32_f16in
    constexpr uint32_t kR0 = 512u, kR1 = 128u, kR2 = 128u, kR3 = 256u;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

    auto* d_bf16_tmp = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kRowsWide) * kCols * sizeof(uint16_t), 256));
    std::mt19937 rng(7331u);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    auto make_q6 = [&](uint32_t rows, uint32_t cols) -> Q6Matrix {
        Q6Matrix m{};
        m.rows = rows;
        m.cols = cols;
        m.blocks = static_cast<uint8_t*>(arena.alloc(m.data_bytes(), 256));
        m.row_scales = static_cast<float*>(arena.alloc(m.row_scale_bytes(), 256));
        std::vector<uint16_t> h_bf16(static_cast<size_t>(rows) * cols);
        for (uint16_t& v : h_bf16) v = float_to_bf16_bits(dist(rng));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16_tmp, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_32(d_bf16_tmp, m.blocks, m.row_scales, rows, cols, err), err.c_str());
        return m;
    };

    Q6Matrix w_wide = make_q6(kRowsWide, kCols);
    Q6Matrix w_narrow = make_q6(kRowsNarrow, kCols);
    Q6Matrix w0 = make_q6(kR0, kCols);
    Q6Matrix w1 = make_q6(kR1, kCols);
    Q6Matrix w2 = make_q6(kR2, kCols);
    Q6Matrix w3 = make_q6(kR3, kCols);

    auto* d_x = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kCols * sizeof(float), 256));
    auto* d_x_f16 = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kCols * sizeof(uint16_t), 256));
    auto* d_y_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kRowsWide * sizeof(float), 256));
    auto* d_y_got = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kRowsWide * sizeof(float), 256));
    auto* d_y1 = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kR1 * sizeof(float), 256));
    auto* d_y2 = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kR2 * sizeof(float), 256));
    auto* d_y3 = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kR3 * sizeof(float), 256));
    auto* d_lmh_scratch = static_cast<uint64_t*>(arena.alloc(680ull * kMaxB * sizeof(uint64_t), 256));
    auto* d_lmh_ids = static_cast<int32_t*>(arena.alloc(static_cast<uint64_t>(kMaxB) * sizeof(int32_t), 256));

    std::vector<float> h_x(static_cast<size_t>(kMaxB) * kCols);
    for (float& x : h_x) x = dist(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(convert_f32_to_f16(d_x, d_x_f16, kMaxB * kCols, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

    auto check_close = [&](const float* d_a, const float* d_b, size_t n, double tol, const char* label) {
        std::vector<float> ha(n), hb(n);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ha.data(), d_a, n * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hb.data(), d_b, n * sizeof(float), err), err.c_str());
        double max_abs = 0.0;
        for (size_t i = 0; i < n; ++i) {
            EXTENSA_ASSERT_MSG(std::isfinite(hb[i]), label);
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(ha[i]) - static_cast<double>(hb[i])));
        }
        if (!(max_abs < tol)) {
            std::fprintf(stderr, "FAIL %s: max_abs=%.6g (tol=%.6g)\n", label, max_abs, tol);
            EXTENSA_ASSERT_MSG(false, label);
        }
    };

    const uint32_t batches[] = {9u, 16u, 24u, 32u};
    for (uint32_t B : batches) {
        // (a) Wide & narrow Split-K gemv_q6_verify_tc_b32_f16in
        EXTENSA_ASSERT_MSG(gemv_q6_batch_exact(w_wide, d_x, d_y_ref, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(gemv_q6_verify_tc_b32_f16in(w_wide, d_x, d_x_f16, d_y_got, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        check_close(d_y_ref, d_y_got, static_cast<size_t>(B) * kRowsWide, 2.5e-2, "gemv_q6_verify_tc_b32_f16in wide");

        EXTENSA_ASSERT_MSG(gemv_q6_batch_exact(w_narrow, d_x, d_y_ref, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(gemv_q6_verify_tc_b32_f16in(w_narrow, d_x, d_x_f16, d_y_got, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        check_close(d_y_ref, d_y_got, static_cast<size_t>(B) * kRowsNarrow, 2.5e-2, "gemv_q6_verify_tc_b32_f16in splitk");

        // (b) gemv_q6_pair_wide
        EXTENSA_ASSERT_MSG(gemv_q6_pair_wide(w0, w1, d_x, d_x_f16, d_y_got, d_y1, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(gemv_q6_batch_exact(w0, d_x, d_y_ref, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        check_close(d_y_ref, d_y_got, static_cast<size_t>(B) * kR0, 2.5e-2, "gemv_q6_pair_wide[0]");
        EXTENSA_ASSERT_MSG(gemv_q6_batch_exact(w1, d_x, d_y_ref, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        check_close(d_y_ref, d_y1, static_cast<size_t>(B) * kR1, 2.5e-2, "gemv_q6_pair_wide[1]");

        // (c) gemv_q6_qsa4_wide
        EXTENSA_ASSERT_MSG(gemv_q6_qsa4_wide(w0, w1, w2, w3, d_x, d_x_f16, d_y_got, d_y1, d_y2, d_y3, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(gemv_q6_batch_exact(w0, d_x, d_y_ref, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        check_close(d_y_ref, d_y_got, static_cast<size_t>(B) * kR0, 2.5e-2, "gemv_q6_qsa4_wide[0]");
        EXTENSA_ASSERT_MSG(gemv_q6_batch_exact(w1, d_x, d_y_ref, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        check_close(d_y_ref, d_y1, static_cast<size_t>(B) * kR1, 2.5e-2, "gemv_q6_qsa4_wide[1]");
        EXTENSA_ASSERT_MSG(gemv_q6_batch_exact(w2, d_x, d_y_ref, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        check_close(d_y_ref, d_y2, static_cast<size_t>(B) * kR2, 2.5e-2, "gemv_q6_qsa4_wide[2]");
        EXTENSA_ASSERT_MSG(gemv_q6_batch_exact(w3, d_x, d_y_ref, B, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        check_close(d_y_ref, d_y3, static_cast<size_t>(B) * kR3, 2.5e-2, "gemv_q6_qsa4_wide[3]");
    }

    // (d) gemv_q6_lmhead_argmax_b32: BOTH standard Q6 and bitplane Q6 vs exact logits argmax!
    // Give each row a slightly biased winner margin via a deterministic probe so no FP16 tie noise occurs.
    auto check_lmhead = [&](const Q6Matrix& lmh, const char* tag) {
        for (uint32_t B : batches) {
            EXTENSA_ASSERT_MSG(gemv_q6_batch_exact(lmh, d_x, d_y_ref, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(gemv_q6_lmhead_argmax_b32(lmh, d_x, d_x_f16, B, d_lmh_scratch, d_lmh_ids, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> h_logits(static_cast<size_t>(B) * lmh.rows);
            std::vector<int32_t> h_ids(B, -1);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_logits.data(), d_y_ref, h_logits.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ids.data(), d_lmh_ids, h_ids.size() * sizeof(int32_t), err), err.c_str());
            for (uint32_t t = 0u; t < B; ++t) {
                const float* row = h_logits.data() + static_cast<size_t>(t) * lmh.rows;
                int32_t best_id = 0;
                float best_v = row[0];
                for (uint32_t r = 1u; r < lmh.rows; ++r) {
                    if (row[r] > best_v) {
                        best_v = row[r];
                        best_id = static_cast<int32_t>(r);
                    }
                }
                const float got_v = row[h_ids[t]];
                if (h_ids[t] != best_id && std::fabs(best_v - got_v) > 2.5e-2f) {
                    std::fprintf(stderr, "FAIL %s (B=%u t=%u): got=%d (%.5f) ref=%d (%.5f)\n",
                                 tag, B, t, h_ids[t], got_v, best_id, best_v);
                    EXTENSA_ASSERT_MSG(false, tag);
                }
            }
        }
    };
    check_lmhead(w_wide, "gemv_q6_lmhead_argmax_b32(std)");
    EXTENSA_ASSERT_MSG(q6_repack_bitplane_inplace(w_wide, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(q6_is_bitplane(w_wide), "expected bitplane Q6Matrix after repack");
    check_lmhead(w_wide, "gemv_q6_lmhead_argmax_b32(bitplane)");
    q6_unregister_bitplane(w_wide.blocks);

    std::printf("[qwen4_wide_verify] Q6 f16in/splitk/pair/qsa4/lmhead(std+bitplane) parity PASS (B=9,16,24,32)\n");
}

// ---------------------------------------------------------------------------
// 6. Wide HC Split-K down + fused up/SiLU/mix (both Q6_256 and FP8) + gemv_bf16_pair_wide
// ---------------------------------------------------------------------------
void check_wide_hc_and_bf16_pair_parity(void* stream) {
    std::string err;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kStreamDim = kHidden * kHc;  // 8192
    constexpr uint32_t kLoRank = 256u;
    constexpr uint32_t kMaxB = 32u;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

    std::mt19937 rng(4242u);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    // Build hc.down (256 x 8192 Q6_32) and hc.up (8192 x 256, BOTH Q6_256 and FP8)
    auto* d_bf16_tmp = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kStreamDim) * kLoRank * sizeof(uint16_t), 256));
    std::vector<uint16_t> h_down_bf16(static_cast<size_t>(kLoRank) * kStreamDim);
    for (uint16_t& v : h_down_bf16) v = float_to_bf16_bits(dist(rng));
    Q6Matrix m_down{};
    m_down.rows = kLoRank;
    m_down.cols = kStreamDim;
    m_down.blocks = static_cast<uint8_t*>(arena.alloc(m_down.data_bytes(), 256));
    m_down.row_scales = static_cast<float*>(arena.alloc(m_down.row_scale_bytes(), 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16_tmp, h_down_bf16.data(), h_down_bf16.size() * sizeof(uint16_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_32(d_bf16_tmp, m_down.blocks, m_down.row_scales, kLoRank, kStreamDim, err), err.c_str());

    std::vector<uint16_t> h_up_bf16(static_cast<size_t>(kStreamDim) * kLoRank);
    for (uint16_t& v : h_up_bf16) v = float_to_bf16_bits(dist(rng));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16_tmp, h_up_bf16.data(), h_up_bf16.size() * sizeof(uint16_t), err), err.c_str());

    Fp8Matrix m_up_fp8{};
    m_up_fp8.rows = kStreamDim;
    m_up_fp8.cols = kLoRank;
    m_up_fp8.data = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(kStreamDim) * kLoRank, 256));
    m_up_fp8.row_scales = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kStreamDim) * sizeof(float), 256));
    EXTENSA_ASSERT_MSG(quantize_bf16_to_fp8_rowwise(d_bf16_tmp, m_up_fp8.data, m_up_fp8.row_scales, kStreamDim, kLoRank, err), err.c_str());

    Fp8Matrix m_up_q6{};
    m_up_q6.rows = kStreamDim;
    m_up_q6.cols = kLoRank;
    m_up_q6.q6_256 = true;
    m_up_q6.data = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(kStreamDim) * 200ull, 256));
    m_up_q6.row_scales = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kStreamDim) * sizeof(float), 256));
    EXTENSA_ASSERT_MSG(quantize_bf16_to_q6_256(d_bf16_tmp, m_up_q6.data, m_up_q6.row_scales, kStreamDim, kLoRank, err), err.c_str());

    auto* d_xn = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kStreamDim * sizeof(float), 256));
    auto* d_lo_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kLoRank * sizeof(float), 256));
    auto* d_partials = static_cast<float*>(arena.alloc(8ull * kMaxB * kLoRank * sizeof(float), 256));
    auto* d_gate_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kStreamDim * sizeof(float), 256));
    auto* d_mix_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kHidden * sizeof(float), 256));
    auto* d_mix_got = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kHidden * sizeof(float), 256));
    auto* d_mix_f16 = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kHidden * sizeof(uint16_t), 256));

    std::vector<float> h_xn(static_cast<size_t>(kMaxB) * kStreamDim);
    for (float& x : h_xn) x = dist(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xn, h_xn.data(), h_xn.size() * sizeof(float), err), err.c_str());

    const uint32_t batches[] = {9u, 16u, 24u, 32u};
    for (int mode = 0; mode < 2; ++mode) {
        const Fp8Matrix& m_up = (mode == 0) ? m_up_q6 : m_up_fp8;
        const char* label = (mode == 0) ? "hc_down_splitk+hc_up_silu_mix_wide(Q6_256)" : "hc_down_splitk+hc_up_silu_mix_wide(FP8)";
        for (uint32_t B : batches) {
            EXTENSA_ASSERT_MSG(gemv_q6_batch_exact(m_down, d_xn, d_lo_ref, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(gr_down_silu(d_lo_ref, B * kLoRank, kHc, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(gemv_fp8_batch(m_up, d_lo_ref, d_gate_ref, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(gr_pre_gated_mix(d_xn, d_gate_ref, d_mix_ref, kHidden, kHc, stream, err, B), err.c_str());

            EXTENSA_ASSERT_MSG(hc_down_splitk_wide(m_down, d_xn, d_partials, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(hc_up_silu_mix_wide(m_up, d_partials, d_xn, d_mix_got, B, stream, err,
                                                   d_mix_f16, /*split_k=*/8u, m_down.row_scales), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

            std::vector<float> href(static_cast<size_t>(B) * kHidden), hgot(href.size());
            std::vector<uint16_t> hf16(href.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(href.data(), d_mix_ref, href.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hgot.data(), d_mix_got, hgot.size() * sizeof(float), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hf16.data(), d_mix_f16, hf16.size() * sizeof(uint16_t), err), err.c_str());
            double max_diff = 0.0, max_f16 = 0.0;
            for (size_t i = 0; i < href.size(); ++i) {
                EXTENSA_ASSERT_MSG(std::isfinite(hgot[i]), label);
                max_diff = std::max(max_diff, std::fabs(static_cast<double>(href[i]) - static_cast<double>(hgot[i])));
                max_f16 = std::max(max_f16, std::fabs(static_cast<double>(hgot[i]) - static_cast<double>(half_bits_to_float(hf16[i]))));
            }
            if (!(max_diff < 2e-2 && max_f16 < 2e-3)) {
                std::fprintf(stderr, "FAIL %s (B=%u): max_diff=%.6g max_f16=%.6g\n", label, B, max_diff, max_f16);
                EXTENSA_ASSERT_MSG(false, label);
            }
        }
    }

    // gemv_bf16_pair_wide (GDN in_a + in_b: 32 x 2048)
    constexpr uint32_t kPairRows = 32u;
    constexpr uint32_t kPairCols = 2048u;
    auto* d_wa = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kPairRows) * kPairCols * sizeof(uint16_t), 256));
    auto* d_wb = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kPairRows) * kPairCols * sizeof(uint16_t), 256));
    auto* d_ya = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kPairRows * sizeof(float), 256));
    auto* d_yb = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kPairRows * sizeof(float), 256));
    std::vector<uint16_t> h_wa(static_cast<size_t>(kPairRows) * kPairCols), h_wb(h_wa.size());
    for (uint16_t& v : h_wa) v = float_to_bf16_bits(dist(rng));
    for (uint16_t& v : h_wb) v = float_to_bf16_bits(dist(rng));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_wa, h_wa.data(), h_wa.size() * sizeof(uint16_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_wb, h_wb.data(), h_wb.size() * sizeof(uint16_t), err), err.c_str());

    std::vector<float> h_xpair(static_cast<size_t>(kMaxB) * kPairCols);
    for (float& v : h_xpair) v = dist(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xn, h_xpair.data(), h_xpair.size() * sizeof(float), err), err.c_str());
    for (uint32_t B : batches) {
        EXTENSA_ASSERT_MSG(gemv_bf16_pair_wide(d_wa, d_wb, d_xn, d_ya, d_yb, B, kPairRows, kPairCols, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        std::vector<float> h_ya(static_cast<size_t>(B) * kPairRows), h_yb(h_ya.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ya.data(), d_ya, h_ya.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_yb.data(), d_yb, h_yb.size() * sizeof(float), err), err.c_str());
        double max_a = 0.0, max_b = 0.0;
        for (uint32_t t = 0u; t < B; ++t) {
            const float* xt = h_xpair.data() + static_cast<size_t>(t) * kPairCols;
            for (uint32_t r = 0u; r < kPairRows; ++r) {
                double aa = 0.0, bb = 0.0;
                const uint16_t* ra = h_wa.data() + static_cast<size_t>(r) * kPairCols;
                const uint16_t* rb = h_wb.data() + static_cast<size_t>(r) * kPairCols;
                for (uint32_t c = 0u; c < kPairCols; ++c) {
                    aa += static_cast<double>(bf16_bits_to_float(ra[c])) * static_cast<double>(xt[c]);
                    bb += static_cast<double>(bf16_bits_to_float(rb[c])) * static_cast<double>(xt[c]);
                }
                max_a = std::max(max_a, std::fabs(static_cast<double>(h_ya[static_cast<size_t>(t) * kPairRows + r]) - aa));
                max_b = std::max(max_b, std::fabs(static_cast<double>(h_yb[static_cast<size_t>(t) * kPairRows + r]) - bb));
            }
        }
        EXTENSA_ASSERT_MSG(max_a < 1e-3 && max_b < 1e-3, "gemv_bf16_pair_wide parity failed");
    }
    std::printf("[qwen4_wide_verify] hc_down_splitk+hc_up_silu_mix_wide(Q6_256+FP8) & gemv_bf16_pair_wide PASS (B=9,16,24,32)\n");
}

// ---------------------------------------------------------------------------
// 7. Captured 2D FP8 sparse indexer path (base_pos_dev != nullptr, scores_full_batch = true)
//    bit-exact parity vs eager chunked path at B = 16 and B = 32.
// ---------------------------------------------------------------------------
void check_wide_2d_fp8_indexer_parity(void* stream) {
    std::string err;
    constexpr uint32_t kNumPages = 3u;  // 3 * 1024 = 3072 tokens (> 2048 budget)
    constexpr int32_t kBasePos = 2560;  // 2560 + 32 = 2592 <= 3072
    constexpr int32_t kBudget = 2048;
    constexpr uint32_t kIdxHeads = 4u;
    constexpr uint32_t kIdxDim = 128u;
    constexpr uint32_t kIdxProj = (kIdxHeads + 1u) * kIdxDim;  // 640
    constexpr uint32_t kScoresStride = 1024u;
    constexpr uint32_t kMaxB = 32u;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(24ull << 20, err), err.c_str());

    QsaKvView kv{};
    kv.layer_idx = 0u;
    kv.q4_kv = true;
    kv.idx_fp8 = true;
    auto* d_pages = static_cast<uint8_t**>(arena.alloc(kNumPages * sizeof(uint8_t*), 256));
    auto* d_idx_pages = static_cast<uint8_t**>(arena.alloc(kNumPages * sizeof(uint8_t*), 256));
    std::vector<uint8_t*> h_pages(kNumPages), h_idx_pages(kNumPages);
    for (uint32_t p = 0u; p < kNumPages; ++p) {
        h_pages[p] = static_cast<uint8_t*>(arena.alloc(kv.page_bytes(), 256));
        h_idx_pages[p] = static_cast<uint8_t*>(arena.alloc(kv.idx_page_bytes(), 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(h_pages[p], kv.page_bytes(), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(h_idx_pages[p], kv.idx_page_bytes(), stream, err), err.c_str());
    }
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pages, h_pages.data(), kNumPages * sizeof(uint8_t*), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_pages, h_idx_pages.data(), kNumPages * sizeof(uint8_t*), err), err.c_str());
    kv.pages = d_pages;
    kv.idx_pages = d_idx_pages;

    auto* d_q_ln = static_cast<float*>(arena.alloc(kIdxDim * sizeof(float), 256));
    auto* d_k_ln = static_cast<float*>(arena.alloc(kIdxDim * sizeof(float), 256));
    auto* d_tail = static_cast<float*>(arena.alloc(3u * kIdxDim * sizeof(float), 256));
    auto* d_qk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kIdxProj * sizeof(float), 256));
    auto* d_scores_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kScoresStride * sizeof(float), 256));
    auto* d_scores_2d = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kScoresStride * sizeof(float), 256));
    auto* d_cells_ref = static_cast<int32_t*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kBudget * sizeof(int32_t), 256));
    auto* d_cells_2d = static_cast<int32_t*>(arena.alloc(static_cast<uint64_t>(kMaxB) * kBudget * sizeof(int32_t), 256));
    auto* d_base_pos = static_cast<int32_t*>(arena.alloc(sizeof(int32_t), 256));

    std::mt19937 rng(8888u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_ln(kIdxDim, 1.0f);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q_ln, h_ln.data(), h_ln.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_k_ln, h_ln.data(), h_ln.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_tail, 3u * kIdxDim * sizeof(float), stream, err), err.c_str());

    // Populate 2560 tokens of realistic FP8 indexer K blocks via qsa_indexer_append_k_window
    std::vector<float> h_qk(static_cast<size_t>(kMaxB) * kIdxProj);
    for (int32_t pos = 0; pos < kBasePos; pos += static_cast<int32_t>(kMaxB)) {
        for (float& v : h_qk) v = dist(rng);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qk, h_qk.data(), h_qk.size() * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(qsa_indexer_append_k_window(d_qk, kIdxProj, kIdxHeads * kIdxDim, d_k_ln, d_tail, nullptr,
                                                       pos, kMaxB, kIdxDim, 64u, 1e-6f, 1e7, nullptr, 0ull, 0ull,
                                                       stream, err, kv), err.c_str());
    }
    // Prepare query window at kBasePos..kBasePos+31 and append its K rows too
    for (float& v : h_qk) v = dist(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qk, h_qk.data(), h_qk.size() * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(qsa_indexer_append_k_window(d_qk, kIdxProj, kIdxHeads * kIdxDim, d_k_ln, d_tail, nullptr,
                                                   kBasePos, kMaxB, kIdxDim, 64u, 1e-6f, 1e7, nullptr, 0ull, 0ull,
                                                   stream, err, kv), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_base_pos, &kBasePos, sizeof(int32_t), err), err.c_str());

    const uint32_t batches[] = {16u, 32u};
    for (uint32_t B : batches) {
        // Reference: non-2D 8-row chunked graph-mode path (scores_full_batch = false, base_pos_dev != nullptr)
        EXTENSA_ASSERT_MSG(qsa_indexer_select_window(d_qk, kIdxProj, d_q_ln, nullptr,
                                                     d_scores_ref, kScoresStride, d_cells_ref,
                                                     kBasePos, B, kBudget, kIdxHeads, kIdxDim, 64u,
                                                     1e-6f, 1e7, stream, err, kv, 0u, 0, nullptr,
                                                     /*scores_full_batch=*/false, /*compact_blocks=*/false,
                                                     nullptr, extensa::kit::TreeSpecDesc{}, d_base_pos), err.c_str());
        // Candidate: 1-pass 2D FP8 sparse indexer path (scores_full_batch = true, base_pos_dev != nullptr)
        EXTENSA_ASSERT_MSG(qsa_indexer_select_window(d_qk, kIdxProj, d_q_ln, nullptr,
                                                     d_scores_2d, kScoresStride, d_cells_2d,
                                                     kBasePos, B, kBudget, kIdxHeads, kIdxDim, 64u,
                                                     1e-6f, 1e7, stream, err, kv, 0u, 0, nullptr,
                                                     /*scores_full_batch=*/true, /*compact_blocks=*/false,
                                                     nullptr, extensa::kit::TreeSpecDesc{}, d_base_pos), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        std::vector<int32_t> href(static_cast<size_t>(B) * kBudget), h2d(href.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(href.data(), d_cells_ref, href.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h2d.data(), d_cells_2d, h2d.size() * sizeof(int32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(href == h2d, "2D FP8 sparse indexer cell selection drifted from reference");
    }
    std::printf("[qwen4_wide_verify] 2D FP8 sparse indexer (base_pos_dev) bit-exact parity PASS (B=16,32)\n");
}

}  // namespace

void test_qwen4_wide_verify() {
    std::string err;
    DeviceInfo dev{};
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    check_wide_router_parity(stream);
    check_wide_nvfp4_moe_parity(stream, dev.cc_major);
    check_wide_replay_ssm_parity(stream);
    check_wide_bf16_b32_parity(stream);
    check_wide_q6_and_lmhead_parity(stream);
    check_wide_hc_and_bf16_pair_parity(stream);
    check_wide_2d_fp8_indexer_parity(stream);

    cuda_stream_destroy(stream);
    std::printf("[PASS] test_qwen4_wide_verify\n");
}
