#pragma once

// CPU-only unit tests for w100-t1b-q6-b1:
//   1. Sampled lm_head topk_ctas (240 -> 340 exact 2 waves on 170-SM RTX 5090) & scratch invariants
//      (8 GB RTX 5060 stays strictly at 104 CTAs and <= 1 MiB).
//   2. Unified-Q6_32 large-Blackwell B=1 vector/HFMA2 dispatch gating (EXTENSA_Q6_B1_VEC) and
//      gated 5090-only MoE StreamHints dispatch gating (EXTENSA_MOE_L2_HINTS + CUDART_VERSION guard).
//   3. Exhaustive bit-exact verification of LOP3 + FP16x2 (0x6400 / 0x4800) Q6_32 unpack math and
//      numerical equivalence of the 2x4-term HFMA2 and exact FP32 dot16 paths (including outlier safety).

#include "extensa/core/assert.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include "extensa/ops/gemv.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace extensa::tests {

namespace w100_q6_b1_detail {

inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    float v = 0.0f;
    if (exp == 0u) {
        v = std::ldexp(static_cast<float>(man), -24);
    } else if (exp == 31u) {
        v = man ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        v = std::ldexp(1.0f + static_cast<float>(man) / 1024.0f, static_cast<int>(exp) - 15);
    }
    return sign ? -v : v;
}

inline uint16_t f32_to_fp16_bits(float v) {
    return extensa::ops::detail::f32_to_f16_scalar_rn(v);
}

inline float fp16_round(float v) {
    return fp16_bits_to_f32(f32_to_fp16_bits(v));
}

// Simulate PTX lop3.b32 truth tables 0xEA ((a & b) | c) and 0xF8 (a | (b & c)).
inline uint32_t sim_q6_lop3_raw(uint32_t lo_s, uint32_t hi_s, uint32_t magic) {
    const uint32_t t = (lo_s & 0x000F000Fu) | magic;  // lop3 imm 0xEA
    return t | (hi_s & 0x00300030u);                  // lop3 imm 0xF8
}

inline uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

}  // namespace w100_q6_b1_detail

inline void test_w100_q6_b1_and_l2_hints_cpu() {
    using namespace extensa::ops;
    using namespace w100_q6_b1_detail;

    // -------------------------------------------------------------------------
    // 1. Sampled lm_head topk_ctas & scratch invariants (5090 = 340 CTAs; 5060 = 104 CTAs <= 1 MiB)
    // -------------------------------------------------------------------------
    for (uint32_t b = 1u; b <= 8u; ++b) {
        for (uint32_t k = 1u; k <= 64u; ++k) {
            const uint32_t c_small = lmhead_topk_ctas_for_tier(/*large=*/false, b, k);
            const uint32_t c_large = lmhead_topk_ctas_for_tier(/*large=*/true, b, k);
            EXTENSA_ASSERT(c_small == 104u);
            EXTENSA_ASSERT(c_large == 340u);  // exact 2 waves on 170-SM RTX 5090

            const uint64_t b_small = lmhead_topk_scratch_bytes_for_tier(false, 2048u, b, k);
            const uint64_t b_large = lmhead_topk_scratch_bytes_for_tier(true, 2048u, b, k);
            const uint64_t x_bytes = (static_cast<uint64_t>(b) * 2048ull * 2ull + 255ull) & ~255ull;
            EXTENSA_ASSERT(b_small == x_bytes + 104ull * b * k * sizeof(uint64_t));
            EXTENSA_ASSERT(b_large == x_bytes + 340ull * b * k * sizeof(uint64_t));
            EXTENSA_ASSERT(b_small <= (1ull << 20));  // 8 GB RTX 5060 strictly unchanged <= 1 MiB
            EXTENSA_ASSERT(b_large <= (3ull << 19));  // large Blackwell <= 1.5 MiB
        }
    }
    // Exact spot checks for key verify shapes (k=32, k=40, k=64 at V=8).
    EXTENSA_ASSERT(lmhead_topk_scratch_bytes_for_tier(false, 2048u, 8u, 64u) == 458752ull);
    EXTENSA_ASSERT(lmhead_topk_scratch_bytes_for_tier(true, 2048u, 8u, 32u) <= (1ull << 20));
    EXTENSA_ASSERT(lmhead_topk_scratch_bytes_for_tier(true, 2048u, 8u, 40u) <= (1ull << 20));
    EXTENSA_ASSERT(lmhead_topk_scratch_bytes_for_tier(true, 2048u, 8u, 64u) == 1425408ull);

    // -------------------------------------------------------------------------
    // 2. Dispatch & gating invariants: EXTENSA_Q6_B1_VEC & EXTENSA_MOE_L2_HINTS
    // -------------------------------------------------------------------------
    // 2a. Q6_32 B=1 vector kernels: default ON on large Blackwell, strictly OFF on 5060 & sm_61.
    for (int env : {-1, 0, 1}) {
        for (int ov : {-1, 0, 1}) {
            EXTENSA_ASSERT(!q6_b1_vec_dispatch_active(/*large=*/false, /*sm61=*/false, env, ov));
            EXTENSA_ASSERT(!q6_b1_vec_dispatch_active(/*large=*/false, /*sm61=*/true, env, ov));
            EXTENSA_ASSERT(!q6_b1_vec_dispatch_active(/*large=*/true, /*sm61=*/true, env, ov));
        }
    }
    EXTENSA_ASSERT(q6_b1_vec_dispatch_active(true, false, -1, -1));   // default ON on large Blackwell
    EXTENSA_ASSERT(!q6_b1_vec_dispatch_active(true, false, 0, -1));   // EXTENSA_Q6_B1_VEC=0 disables
    EXTENSA_ASSERT(q6_b1_vec_dispatch_active(true, false, 1, -1));    // EXTENSA_Q6_B1_VEC=1 enables
    EXTENSA_ASSERT(!q6_b1_vec_dispatch_active(true, false, 1, 0));    // override=0 wins over env=1
    EXTENSA_ASSERT(q6_b1_vec_dispatch_active(true, false, 0, 1));     // override=1 wins over env=0

    // 2b. MoE StreamHints probe: default OFF everywhere; strictly OFF on 5060 & CUDA < 13.4 builds.
    for (int env : {0, 1}) {
        for (int ov : {-1, 0, 1}) {
            EXTENSA_ASSERT(!moe_l2_hints_dispatch_active(/*large=*/false, /*compiled=*/true, env, ov));
            EXTENSA_ASSERT(!moe_l2_hints_dispatch_active(/*large=*/false, /*compiled=*/false, env, ov));
            EXTENSA_ASSERT(!moe_l2_hints_dispatch_active(/*large=*/true, /*compiled=*/false, env, ov));
        }
    }
    EXTENSA_ASSERT(!moe_l2_hints_dispatch_active(true, true, 0, -1));   // default OFF on large Blackwell
    EXTENSA_ASSERT(moe_l2_hints_dispatch_active(true, true, 1, -1));    // EXTENSA_MOE_L2_HINTS=1 enables
    EXTENSA_ASSERT(!moe_l2_hints_dispatch_active(true, true, 1, 0));    // override=0 wins over env=1
    EXTENSA_ASSERT(moe_l2_hints_dispatch_active(true, true, 0, 1));     // override=1 wins over env=0

    // Compile-time CUDA guard matches CUDART_VERSION >= 13040.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13040
    EXTENSA_ASSERT(moe_l2_hints_compiled_support());
#else
    EXTENSA_ASSERT(!moe_l2_hints_compiled_support());
#endif

    // Runtime override save/restore sanity (does not touch GPU).
    const int saved_q6_ov = q6_b1_vec_get_override();
    const int saved_l2_ov = moe_l2_hints_get_override();
    q6_b1_vec_set_override(0);
    EXTENSA_ASSERT(q6_b1_vec_get_override() == 0);
    q6_b1_vec_set_override(1);
    EXTENSA_ASSERT(q6_b1_vec_get_override() == 1);
    q6_b1_vec_set_override(saved_q6_ov);
    set_moe_l2_hints_override(0);
    EXTENSA_ASSERT(moe_l2_hints_get_override() == 0);
    set_moe_l2_hints_override(1);
    EXTENSA_ASSERT(moe_l2_hints_get_override() == 1);
    set_moe_l2_hints_override(saved_l2_ov);

    // -------------------------------------------------------------------------
    // 3. Exhaustive Q6_32 LOP3 + FP16x2 unpack bit-exactness (all 64 x 64 pairs)
    // -------------------------------------------------------------------------
    for (uint32_t u0 = 0u; u0 < 64u; ++u0) {
        for (uint32_t u1 = 0u; u1 < 64u; ++u1) {
            const uint32_t lo_s = (u0 & 0xFu) | ((u1 & 0xFu) << 16);
            const uint32_t hi_s = (((u0 >> 4) & 3u) << 4) | ((((u1 >> 4) & 3u) << 4) << 16);
            const float exp0 = static_cast<float>(static_cast<int>(u0) - 32);
            const float exp1 = static_cast<float>(static_cast<int>(u1) - 32);

            // 0x64006400u - 1056.0f -> exact integer (q - 32) in [-32, +31]
            const uint32_t raw_int = sim_q6_lop3_raw(lo_s, hi_s, 0x64006400u);
            const float got_i0 = fp16_round(fp16_bits_to_f32(static_cast<uint16_t>(raw_int & 0xFFFFu)) - 1056.0f);
            const float got_i1 = fp16_round(fp16_bits_to_f32(static_cast<uint16_t>(raw_int >> 16)) - 1056.0f);
            EXTENSA_ASSERT(got_i0 == exp0 && got_i1 == exp1);

            // 0x48004800u - 8.25f -> exact scaled (q - 32)/128 in [-0.25, +0.2421875]
            const uint32_t raw_sc = sim_q6_lop3_raw(lo_s, hi_s, 0x48004800u);
            const float got_s0 = fp16_round(fp16_bits_to_f32(static_cast<uint16_t>(raw_sc & 0xFFFFu)) - 8.25f);
            const float got_s1 = fp16_round(fp16_bits_to_f32(static_cast<uint16_t>(raw_sc >> 16)) - 8.25f);
            EXTENSA_ASSERT(got_s0 * 128.0f == exp0 && got_s1 * 128.0f == exp1);
        }
    }

    // -------------------------------------------------------------------------
    // 4. Numerical equivalence: exact FP32 dot16 vs HFMA2 scaled-int dot16 (K = 2048)
    //    + outlier safety checks (q = -32, |x| up to FP16 max, cancellation -> always finite)
    // -------------------------------------------------------------------------
    uint32_t rng = 0x12345678u;
    constexpr uint32_t kRows = 32u;
    constexpr uint32_t kCols = 2048u;
    constexpr uint32_t kGroups = kCols / 16u;

    std::vector<float> x(kCols);
    for (uint32_t k = 0u; k < kCols; ++k) {
        x[k] = (static_cast<float>(lcg_next(rng) >> 8) * (1.0f / 16777216.0f) - 0.5f) * 2.0f;
    }

    double err2_hfma2 = 0.0;
    double ref2 = 0.0;
    float max_exact_diff = 0.0f;
    for (uint32_t r = 0u; r < kRows; ++r) {
        const float r_scale = 0.0025f;
        float acc_ref = 0.0f;
        float acc_h2_f32 = 0.0f;
        float acc_hfma2 = 0.0f;
        for (uint32_t g = 0u; g < kGroups; ++g) {
            // 16 weights packed into (lo.x, lo.y) + hi using exact Q6Block1024Pod layout.
            uint32_t q[16];
            uint32_t lo_x = 0u, lo_y = 0u, hi = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t u_e0 = lcg_next(rng) % 63u + 1u;  // 1..63 -> q in [-31, +31]
                const uint32_t u_o0 = lcg_next(rng) % 63u + 1u;
                q[j * 2u] = u_e0;
                q[j * 2u + 1u] = u_o0;
                lo_x |= ((u_e0 & 0xFu) << (j * 4u)) | ((u_o0 & 0xFu) << (16u + j * 4u));
                hi |= (((u_e0 >> 4) & 3u) << (j * 2u)) | (((u_o0 >> 4) & 3u) << (16u + j * 2u));

                const uint32_t u_e1 = lcg_next(rng) % 63u + 1u;
                const uint32_t u_o1 = lcg_next(rng) % 63u + 1u;
                q[8u + j * 2u] = u_e1;
                q[8u + j * 2u + 1u] = u_o1;
                lo_y |= ((u_e1 & 0xFu) << (j * 4u)) | ((u_o1 & 0xFu) << (16u + j * 4u));
                hi |= (((u_e1 >> 4) & 3u) << (8u + j * 2u)) | (((u_o1 >> 4) & 3u) << (24u + j * 2u));
            }
            const float gs = 0.5f + static_cast<float>(lcg_next(rng) & 15u) * 0.25f;
            const float* xg = x.data() + g * 16u;

            // Shared FP32 dot4 helper (std::fma(..., 0.0f) blocks -O3 -mfma asymmetric contraction across +).
            auto dot4_f32 = [](float w0, float w1, float w2, float w3,
                               float x0, float x1, float x2, float x3) -> float {
                return std::fma(w0, x0, std::fma(w1, x1, std::fma(w2, x2, std::fma(w3, x3, 0.0f))));
            };
            // Scalar reference (exact gemv_q6_warp_kernel order).
            auto qref = [&](uint32_t idx) -> float {
                return static_cast<float>(static_cast<int>(q[idx]) - 32);
            };
            const float d_ref =
                ((dot4_f32(qref(0u), qref(1u), qref(2u), qref(3u), xg[0], xg[1], xg[2], xg[3]) +
                  dot4_f32(qref(4u), qref(5u), qref(6u), qref(7u), xg[4], xg[5], xg[6], xg[7])) +
                 dot4_f32(qref(8u), qref(9u), qref(10u), qref(11u), xg[8], xg[9], xg[10], xg[11])) +
                dot4_f32(qref(12u), qref(13u), qref(14u), qref(15u), xg[12], xg[13], xg[14], xg[15]);
            acc_ref = std::fma(d_ref, gs, acc_ref);

            // Simulated q6_dot16_h2_f32 (0x64006400u LOP3 unpack -> exact FP32 FMA).
            auto unpack_int2 = [](uint32_t lo_s, uint32_t hi_s, float& a, float& b) {
                const uint32_t raw = sim_q6_lop3_raw(lo_s, hi_s, 0x64006400u);
                a = fp16_round(fp16_bits_to_f32(static_cast<uint16_t>(raw & 0xFFFFu)) - 1056.0f);
                b = fp16_round(fp16_bits_to_f32(static_cast<uint16_t>(raw >> 16)) - 1056.0f);
            };
            float p0, p1, p2, p3;
            unpack_int2(lo_x, hi << 4, p0, p1);
            unpack_int2(lo_x >> 4, hi << 2, p2, p3);
            EXTENSA_ASSERT(p0 == qref(0u) && p1 == qref(1u) && p2 == qref(2u) && p3 == qref(3u));
            const float d0 = dot4_f32(p0, p1, p2, p3, xg[0], xg[1], xg[2], xg[3]);
            unpack_int2(lo_x >> 8, hi, p0, p1);
            unpack_int2(lo_x >> 12, hi >> 2, p2, p3);
            EXTENSA_ASSERT(p0 == qref(4u) && p1 == qref(5u) && p2 == qref(6u) && p3 == qref(7u));
            const float d1 = dot4_f32(p0, p1, p2, p3, xg[4], xg[5], xg[6], xg[7]);
            unpack_int2(lo_y, hi >> 4, p0, p1);
            unpack_int2(lo_y >> 4, hi >> 6, p2, p3);
            EXTENSA_ASSERT(p0 == qref(8u) && p1 == qref(9u) && p2 == qref(10u) && p3 == qref(11u));
            const float d2 = dot4_f32(p0, p1, p2, p3, xg[8], xg[9], xg[10], xg[11]);
            unpack_int2(lo_y >> 8, hi >> 8, p0, p1);
            unpack_int2(lo_y >> 12, hi >> 10, p2, p3);
            EXTENSA_ASSERT(p0 == qref(12u) && p1 == qref(13u) && p2 == qref(14u) && p3 == qref(15u));
            const float d3 = dot4_f32(p0, p1, p2, p3, xg[12], xg[13], xg[14], xg[15]);
            acc_h2_f32 = std::fma(((d0 + d1) + d2) + d3, gs, acc_h2_f32);

            // Simulated q6_dot16_hfma2_xf16 (0x48004800u LOP3 unpack -> 2x4-term FP16 HFMA2 -> FP32).
            auto unpack_sc2 = [](uint32_t lo_s, uint32_t hi_s, float& a, float& b) {
                const uint32_t raw = sim_q6_lop3_raw(lo_s, hi_s, 0x48004800u);
                a = fp16_round(fp16_bits_to_f32(static_cast<uint16_t>(raw & 0xFFFFu)) - 8.25f);
                b = fp16_round(fp16_bits_to_f32(static_cast<uint16_t>(raw >> 16)) - 8.25f);
            };
            const uint32_t los[8] = {lo_x, lo_x >> 4, lo_x >> 8, lo_x >> 12,
                                     lo_y, lo_y >> 4, lo_y >> 8, lo_y >> 12};
            const uint32_t his[8] = {hi << 4, hi << 2, hi, hi >> 2,
                                     hi >> 4, hi >> 6, hi >> 8, hi >> 10};
            float a0x = 0.0f, a0y = 0.0f, a1x = 0.0f, a1y = 0.0f;
            for (uint32_t i = 0u; i < 4u; ++i) {
                float w0, w1;
                unpack_sc2(los[i], his[i], w0, w1);
                const float x0 = fp16_round(xg[i * 2u]);
                const float x1 = fp16_round(xg[i * 2u + 1u]);
                a0x = (i == 0u) ? fp16_round(w0 * x0) : fp16_round(std::fma(w0, x0, a0x));
                a0y = (i == 0u) ? fp16_round(w1 * x1) : fp16_round(std::fma(w1, x1, a0y));
            }
            for (uint32_t i = 0u; i < 4u; ++i) {
                float w0, w1;
                unpack_sc2(los[4u + i], his[4u + i], w0, w1);
                const float x0 = fp16_round(xg[8u + i * 2u]);
                const float x1 = fp16_round(xg[8u + i * 2u + 1u]);
                a1x = (i == 0u) ? fp16_round(w0 * x0) : fp16_round(std::fma(w0, x0, a1x));
                a1y = (i == 0u) ? fp16_round(w1 * x1) : fp16_round(std::fma(w1, x1, a1y));
            }
            acc_hfma2 = std::fma((a0x + a0y) + (a1x + a1y), gs, acc_hfma2);
        }
        const float y_ref = acc_ref * r_scale;
        const float y_exact = acc_h2_f32 * r_scale;
        const float y_hfma2 = acc_hfma2 * (128.0f * r_scale);
        // Compare directly before subtracting: under -O3 -mfma, (a*s - b*s) contracts to fma(a, s, -(b*s)) != 0!
        EXTENSA_ASSERT_MSG(acc_ref == acc_h2_f32 && y_ref == y_exact,
                           "q6_dot16_h2_f32 must be 0-ULP bit-exact to scalar FP32!");
        max_exact_diff = std::max(max_exact_diff, (y_ref == y_exact) ? 0.0f : std::fabs(y_ref - y_exact));
        const double dh = static_cast<double>(y_hfma2) - static_cast<double>(y_ref);
        err2_hfma2 += dh * dh;
        ref2 += static_cast<double>(y_ref) * static_cast<double>(y_ref);
    }
    const double rel_rmse_hfma2 = std::sqrt(err2_hfma2 / ref2);
    EXTENSA_ASSERT_MSG(max_exact_diff == 0.0f, "q6_dot16_h2_f32 must be 0-ULP bit-exact to scalar FP32!");
    EXTENSA_ASSERT_MSG(rel_rmse_hfma2 < 1e-3, "q6_dot16_hfma2_xf16 relative RMSE exceeds 1e-3!");

    // Outlier safety checks for one 4-term FP16 HFMA2 lane with (q - 32)/128 weights.
    {
        auto lane4 = [](const float (&w)[4], const float (&xv)[4]) -> float {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const float xi = fp16_round(xv[i]);
                acc = (i == 0) ? fp16_round(w[i] * xi) : fp16_round(std::fma(w[i], xi, acc));
            }
            return acc;
        };
        const float w_min = -32.0f / 128.0f;  // q = 0 -> most negative weight
        const float w_max = 31.0f / 128.0f;
        // (a) q = -32 with the finite FP16 extremes (the old /32 scaling reached -65536 here).
        for (const float xb : {16384.0f, 32768.0f, 65504.0f, -65504.0f}) {
            const float w[4] = {w_min, w_min, w_min, w_min};
            const float xv[4] = {xb, xb, xb, xb};
            const float got = lane4(w, xv);
            EXTENSA_ASSERT_MSG(std::isfinite(got), "HFMA2 lane overflowed on finite FP16 input");
            EXTENSA_ASSERT(std::fabs(got * 128.0f - (-32.0f * 4.0f * xb)) <= std::fabs(4.0f * 32.0f * xb) * 2e-3f);
        }
        // (b) mixed max-magnitude weights at FP16 max.
        {
            const float w[4] = {w_min, w_max, w_min, w_min};
            const float xv[4] = {-65504.0f, 65504.0f, -65504.0f, -65504.0f};
            EXTENSA_ASSERT(std::isfinite(lane4(w, xv)));
        }
        // (c) exact cancellation stays finite and near zero.
        {
            const float w[4] = {w_min, w_min, w_min, w_min};
            const float xv[4] = {65504.0f, -65504.0f, 30000.0f, -30000.0f};
            const float got = lane4(w, xv);
            EXTENSA_ASSERT(std::isfinite(got) && std::fabs(got) <= 16.0f);
        }
    }

    std::printf("[PASS] w100_q6_b1_and_l2_hints_cpu (340-CTA/104-CTA scratch, Q6_B1_VEC & MOE_L2_HINTS gates, "
                "4096/4096 LOP3 pairs exact, h2_f32 diff=%.1e, hfma2 rel_rmse=%.2e)\n",
                max_exact_diff, rel_rmse_hfma2);
}

}  // namespace extensa::tests
