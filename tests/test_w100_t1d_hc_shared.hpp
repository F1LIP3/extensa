#pragma once

#include "extensa/ops/detail/fp16_scalar.hpp"
#include "extensa/ops/detail/large_blackwell_grid.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace extensa::tests {

namespace w100_t1d_detail {

inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float fp16_to_f32_cpu(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h >> 15) & 1u) << 31;
    const uint32_t exp = (static_cast<uint32_t>(h >> 10) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x3FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float e4m3_to_f32_cpu(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0u) return sign * std::ldexp(static_cast<float>(mant) / 8.0f, -6);
    if (exp == 15u && mant == 7u) return 0.0f;
    return sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
}

inline float ue8m0_to_f32_cpu(uint8_t e) {
    if (e == 0u) return 0.0f;
    const uint32_t bits = static_cast<uint32_t>(e) << 23;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_f32_cpu(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_bf16_cpu(float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

inline uint16_t f32_to_f16_clamped_cpu(float v) {
    const float vc = std::fmax(-65504.0f, std::fmin(65504.0f, v));
    return ops::detail::f32_to_f16_scalar_rn(vc);
}

// Mirror of Q6Block1024Pod (800 B = 32 gs + 256 hi_pair + 512 lo).
struct Q6Block1024Cpu {
    uint8_t gs[32];
    uint32_t hi_pair[64];  // 32 uint2s
    uint32_t lo[128];      // 64 uint2s
};

inline float q6_warp_dot4_cpu(uint32_t lo_w, uint32_t hi_w, uint32_t j0, uint32_t hi_base,
                              float x0, float x1, float x2, float x3) {
    const float q0 = static_cast<float>(static_cast<int>(((lo_w >> (j0 * 4u)) & 0xFu) | (((hi_w >> (hi_base + j0 * 2u)) & 3u) << 4)) - 32);
    const float q1 = static_cast<float>(static_cast<int>(((lo_w >> (16u + j0 * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + j0 * 2u)) & 3u) << 4)) - 32);
    const float q2 = static_cast<float>(static_cast<int>(((lo_w >> ((j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
    const float q3 = static_cast<float>(static_cast<int>(((lo_w >> (16u + (j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
    return std::fma(q0, x0, std::fma(q1, x1, std::fma(q2, x2, q3 * x3)));
}

inline void pack_q6_block_cpu(const int8_t q_vals[1024], const uint8_t gs_in[32], Q6Block1024Cpu& blk) {
    std::memset(&blk, 0, sizeof(blk));
    std::memcpy(blk.gs, gs_in, 32);
    for (uint32_t p = 0; p < 8u; ++p) {
        for (uint32_t c = 0; c < 4u; ++c) {
            const uint32_t lane = p * 4u + c;
            uint32_t lo0x = 0, lo0y = 0, lo1x = 0, lo1y = 0;
            uint32_t hix = 0, hiy = 0;
            auto pack_half = [&](uint32_t base, uint32_t& lox, uint32_t& loy, uint32_t& hi) {
                for (uint32_t sub = 0; sub < 2u; ++sub) {
                    uint32_t& lo_w = (sub == 0u) ? lox : loy;
                    const uint32_t hi_base = sub * 8u;
                    for (uint32_t pair = 0; pair < 2u; ++pair) {
                        const uint32_t j0 = pair * 2u;
                        const uint32_t idx = base + sub * 8u + pair * 4u;
                        const uint32_t u0 = static_cast<uint32_t>(static_cast<int>(q_vals[idx + 0u]) + 32);
                        const uint32_t u1 = static_cast<uint32_t>(static_cast<int>(q_vals[idx + 1u]) + 32);
                        const uint32_t u2 = static_cast<uint32_t>(static_cast<int>(q_vals[idx + 2u]) + 32);
                        const uint32_t u3 = static_cast<uint32_t>(static_cast<int>(q_vals[idx + 3u]) + 32);
                        lo_w |= (u0 & 0xFu) << (j0 * 4u);
                        lo_w |= (u1 & 0xFu) << (16u + j0 * 4u);
                        lo_w |= (u2 & 0xFu) << ((j0 + 1u) * 4u);
                        lo_w |= (u3 & 0xFu) << (16u + (j0 + 1u) * 4u);
                        hi |= ((u0 >> 4) & 3u) << (hi_base + j0 * 2u);
                        hi |= ((u1 >> 4) & 3u) << (16u + hi_base + j0 * 2u);
                        hi |= ((u2 >> 4) & 3u) << (hi_base + (j0 + 1u) * 2u);
                        hi |= ((u3 >> 4) & 3u) << (16u + hi_base + (j0 + 1u) * 2u);
                    }
                }
            };
            pack_half(p * 128u + c * 16u, lo0x, lo0y, hix);
            pack_half(p * 128u + c * 16u + 64u, lo1x, lo1y, hiy);
            blk.hi_pair[lane * 2u + 0u] = hix;
            blk.hi_pair[lane * 2u + 1u] = hiy;
            blk.lo[(p * 8u + c) * 2u + 0u] = lo0x;
            blk.lo[(p * 8u + c) * 2u + 1u] = lo0y;
            blk.lo[(p * 8u + 4u + c) * 2u + 0u] = lo1x;
            blk.lo[(p * 8u + 4u + c) * 2u + 1u] = lo1y;
        }
    }
}

}  // namespace w100_t1d_detail

inline void test_w100_t1d_hc_shared_5090_cpu() {
    using namespace extensa::ops::detail;
    using namespace w100_t1d_detail;

    // 1. Grid-geometry and hybrid/5060 invariance checks.
    {
        // RTX 5090 (>=128 SMs) HC B=1: 516 down CTAs (3.04/SM), 512 up CTAs (3.01/SM), 4 KB partial.
        const auto p5090_b1 = plan_hc_read_q6_fp8_grid(true, 1u, true, true, true);
        EXTENSA_ASSERT(p5090_b1.split_k == 8u);
        EXTENSA_ASSERT(p5090_b1.down_q6_ctas == 512u && p5090_b1.down_grid == 516u);
        EXTENSA_ASSERT(p5090_b1.down_uses_b1_warp && !p5090_b1.down_half_tile);
        EXTENSA_ASSERT(p5090_b1.up_grid == 512u && p5090_b1.up_dims_per_cta == 4u && p5090_b1.up_uses_b1_mix);
        EXTENSA_ASSERT(p5090_b1.partial_bytes == 4096u);

        // RTX 5090 HC B=2..8: 260 down CTAs (HalfTile=true), 256 up CTAs (HalfTile=true), partial <= 32 KB.
        for (uint32_t b = 2u; b <= 8u; ++b) {
            const auto p5090_bn = plan_hc_read_q6_fp8_grid(true, b, true, true, true);
            EXTENSA_ASSERT(p5090_bn.split_k == 8u);
            EXTENSA_ASSERT(p5090_bn.down_q6_ctas == 256u && p5090_bn.down_grid == 260u);
            EXTENSA_ASSERT(!p5090_bn.down_uses_b1_warp && p5090_bn.down_half_tile);
            EXTENSA_ASSERT(p5090_bn.up_grid == 256u && p5090_bn.up_dims_per_cta == 8u && p5090_bn.up_half_tile);
            EXTENSA_ASSERT(p5090_bn.partial_bytes <= 32768u);
        }

        // EXTENSA_LB_BATCH_RETILE=0: B=2..8 uses full-tile split8 (128 Q6 + 4*B split-batch inject CTAs,
        // 128 up full tiles) and TC SplitK=2 shared expert (use_wide=false); B=9..16 keeps 128+4 and TwoN.
        // B=1 and the shared-expert B=1 wide grid are unchanged.
        for (uint32_t b = 2u; b <= 16u; ++b) {
            const auto p = plan_hc_read_q6_fp8_grid(true, b, true, true, true, false);
            const uint32_t exp_inj = (b <= 8u) ? (4u * b) : 4u;
            EXTENSA_ASSERT(p.split_k == 8u && p.down_q6_ctas == 128u && p.down_grid == 128u + exp_inj);
            EXTENSA_ASSERT(!p.down_uses_b1_warp && !p.down_half_tile);
            EXTENSA_ASSERT(p.up_grid == 128u && p.up_dims_per_cta == 16u && !p.up_half_tile && !p.up_uses_b1_mix);
            EXTENSA_ASSERT(!plan_shared_mxfp8_grid(true, b, 512u, 2048u, false).use_wide);
        }
        {
            const auto p = plan_hc_read_q6_fp8_grid(true, 1u, true, true, true, false);
            EXTENSA_ASSERT(p.down_grid == 516u && p.up_grid == 512u && p.up_uses_b1_mix);
            const auto pn = plan_hc_read_q6_fp8_grid(true, 1u, true, true, false, false);
            EXTENSA_ASSERT(pn.up_grid == 256u && pn.up_half_tile);  // no PDL v2: same as the default plan
            EXTENSA_ASSERT(plan_shared_mxfp8_grid(true, 1u, 512u, 2048u, false).use_wide);
            for (uint32_t b = 1u; b <= 8u; ++b) {
                const auto q = plan_hc_read_q6_fp8_grid(false, b, true, true, true, false);
                EXTENSA_ASSERT(q.down_grid == 68u && q.up_grid == 64u);  // RTX 5060 ignores the knob
            }
        }

        // RTX 5060 (<128 SMs) HC B=1..8: exact legacy SplitK=4 (68 down CTAs, 64 up CTAs), zero regression.
        for (uint32_t b = 1u; b <= 8u; ++b) {
            const auto p5060 = plan_hc_read_q6_fp8_grid(false, b, true, true, true);
            EXTENSA_ASSERT(p5060.split_k == 4u);
            EXTENSA_ASSERT(p5060.down_q6_ctas == 64u && p5060.down_grid == 68u);
            EXTENSA_ASSERT(!p5060.down_uses_b1_warp && !p5060.down_half_tile);
            EXTENSA_ASSERT(p5060.up_grid == 64u && p5060.up_dims_per_cta == 16u && !p5060.up_uses_b1_mix);
            EXTENSA_ASSERT(p5060.partial_bytes <= 32768u);
        }

        // RTX 5090 shared MXFP8 B=1..8: 513 gate_up CTAs (vs 33), 512 down CTAs (vs 128), 0 extra scratch.
        for (uint32_t b = 1u; b <= 8u; ++b) {
            const auto s5090 = plan_shared_mxfp8_grid(true, b, 512u, 2048u);
            EXTENSA_ASSERT(s5090.use_wide);
            EXTENSA_ASSERT(s5090.gu_blocks == 512u && s5090.gu_grid == 513u && s5090.gu_block_threads == 128u);
            EXTENSA_ASSERT(s5090.dn_blocks == 512u && s5090.extra_scratch_bytes == 0u);
        }
        // RTX 5090 shared MXFP8 B=9..16: falls back to TwoN TC path.
        const auto s5090_b12 = plan_shared_mxfp8_grid(true, 12u, 512u, 2048u);
        EXTENSA_ASSERT(!s5090_b12.use_wide && s5090_b12.gu_grid == 33u && s5090_b12.dn_blocks == 128u);

        // RTX 5060 shared MXFP8 B=1..16: exact legacy 33/128 CTAs, 0 extra scratch.
        for (uint32_t b : {1u, 4u, 8u, 16u}) {
            const auto s5060 = plan_shared_mxfp8_grid(false, b, 512u, 2048u);
            EXTENSA_ASSERT(!s5060.use_wide);
            EXTENSA_ASSERT(s5060.gu_grid == 33u && s5060.gu_block_threads == 256u);
            EXTENSA_ASSERT(s5060.dn_blocks == 128u && s5060.extra_scratch_bytes == 0u);
        }
    }

    // 2. Numerical parity of hc_down_splitk_q6_b1 + hc_up_mix_fp8_b1 (DimsPerCta=4, 8 lanes/dim).
    {
        constexpr uint32_t kRows = 256u;
        constexpr uint32_t kCols = 8192u;
        constexpr uint32_t kNblk = 8u;
        constexpr uint32_t kHidden = 2048u;
        constexpr uint32_t kHc = 4u;
        uint32_t seed = 0x1D5090u;

        std::vector<float> xn(kCols);
        for (float& v : xn) v = (static_cast<int>(xorshift32(seed) % 97u) - 48) / 32.0f;

        // Pack 4 representative rows (covering 1 full CTA = 4 warps) and verify all 8 K-splits bit-exact for dyadic weights.
        constexpr uint32_t kTestRows = 4u;
        std::vector<Q6Block1024Cpu> blks(kTestRows * kNblk);
        std::vector<float> r_scales(kTestRows, 1.0f / 262144.0f);  // 2^-18
        std::vector<uint16_t> partial_b1(kNblk * kRows, 0u);
        std::vector<uint16_t> partial_ref(kNblk * kRows, 0u);

        for (uint32_t r = 0; r < kTestRows; ++r) {
            for (uint32_t sk = 0; sk < kNblk; ++sk) {
                int8_t q[1024];
                uint8_t gs[32];
                for (uint32_t g = 0; g < 32u; ++g) gs[g] = 0x78u;  // E4M3 = 256.0 -> 256 * 2^-18 = 2^-10
                for (uint32_t i = 0; i < 1024u; ++i) q[i] = static_cast<int8_t>(static_cast<int>(xorshift32(seed) % 63u) - 31);
                pack_q6_block_cpu(q, gs, blks[r * kNblk + sk]);

                double ref_sum = 0.0;
                for (uint32_t i = 0; i < 1024u; ++i) {
                    const float w = static_cast<float>(q[i]) * e4m3_to_f32_cpu(gs[i / 32u]) * r_scales[r];
                    ref_sum += static_cast<double>(w) * static_cast<double>(xn[sk * 1024u + i]);
                }
                partial_ref[sk * kRows + r] = f32_to_f16_clamped_cpu(static_cast<float>(ref_sum));

                // Execute exact hc_down_splitk_q6_b1 warp mapping.
                const auto& bp = blks[r * kNblk + sk];
                float warp_acc = 0.0f;
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    const uint32_t p = lane >> 2;
                    const uint32_t c = lane & 3u;
                    const uint32_t hi_x = bp.hi_pair[lane * 2u + 0u];
                    const uint32_t hi_y = bp.hi_pair[lane * 2u + 1u];
                    uint32_t gs_w = 0u;
                    std::memcpy(&gs_w, bp.gs + p * 4u, 4u);
                    const float gs0 = e4m3_to_f32_cpu(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
                    const float gs1 = e4m3_to_f32_cpu(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));
                    const uint32_t lo0_x = bp.lo[(p * 8u + c) * 2u + 0u];
                    const uint32_t lo0_y = bp.lo[(p * 8u + c) * 2u + 1u];
                    const uint32_t lo1_x = bp.lo[(p * 8u + 4u + c) * 2u + 0u];
                    const uint32_t lo1_y = bp.lo[(p * 8u + 4u + c) * 2u + 1u];
                    const uint32_t xf0 = sk * 1024u + p * 128u + c * 16u;
                    const float d0 = q6_warp_dot4_cpu(lo0_x, hi_x, 0u, 0u, xn[xf0 + 0], xn[xf0 + 1], xn[xf0 + 2], xn[xf0 + 3]) +
                                     q6_warp_dot4_cpu(lo0_x, hi_x, 2u, 0u, xn[xf0 + 4], xn[xf0 + 5], xn[xf0 + 6], xn[xf0 + 7]) +
                                     q6_warp_dot4_cpu(lo0_y, hi_x, 0u, 8u, xn[xf0 + 8], xn[xf0 + 9], xn[xf0 + 10], xn[xf0 + 11]) +
                                     q6_warp_dot4_cpu(lo0_y, hi_x, 2u, 8u, xn[xf0 + 12], xn[xf0 + 13], xn[xf0 + 14], xn[xf0 + 15]);
                    const uint32_t xf1 = xf0 + 64u;
                    const float d1 = q6_warp_dot4_cpu(lo1_x, hi_y, 0u, 0u, xn[xf1 + 0], xn[xf1 + 1], xn[xf1 + 2], xn[xf1 + 3]) +
                                     q6_warp_dot4_cpu(lo1_x, hi_y, 2u, 0u, xn[xf1 + 4], xn[xf1 + 5], xn[xf1 + 6], xn[xf1 + 7]) +
                                     q6_warp_dot4_cpu(lo1_y, hi_y, 0u, 8u, xn[xf1 + 8], xn[xf1 + 9], xn[xf1 + 10], xn[xf1 + 11]) +
                                     q6_warp_dot4_cpu(lo1_y, hi_y, 2u, 8u, xn[xf1 + 12], xn[xf1 + 13], xn[xf1 + 14], xn[xf1 + 15]);
                    warp_acc += std::fma(d0, gs0, d1 * gs1);
                }
                partial_b1[sk * kRows + r] = f32_to_f16_clamped_cpu(warp_acc * r_scales[r]);
                EXTENSA_ASSERT(partial_b1[sk * kRows + r] == partial_ref[sk * kRows + r]);
            }
        }

        // Fill remaining rows of partial_b1 for hc_up_mix_fp8_b1 DimsPerCta=4 vs FP64 reference.
        for (uint32_t r = kTestRows; r < kRows; ++r) {
            for (uint32_t sk = 0; sk < kNblk; ++sk) {
                const float v = (static_cast<int>(xorshift32(seed) % 65u) - 32) / 32.0f;
                partial_b1[sk * kRows + r] = f32_to_f16_clamped_cpu(v);
            }
        }
        std::vector<float> s_lo(kRows);
        for (uint32_t k = 0; k < kRows; ++k) {
            float sum = 0.0f;
            for (uint32_t sk = 0; sk < kNblk; ++sk) sum += fp16_to_f32_cpu(partial_b1[sk * kRows + k]);
            const float v = sum * 0.25f;
            s_lo[k] = fp16_to_f32_cpu(f32_to_f16_clamped_cpu(v / (1.0f + std::exp(-v))));
        }

        // Test 1 CTA (4 hidden dims) of hc_up_mix_fp8_b1<8, 4, true> (8 lanes/dim, 2 x uint4/lane, stride 128 B).
        constexpr uint32_t kDimsPerCta = 4u;
        constexpr uint32_t kLanesPerDim = 32u / kDimsPerCta;  // 8
        constexpr uint32_t kVecsPerLane = (kRows / 16u) / kLanesPerDim;  // 2
        constexpr uint32_t kStrideBytes = kLanesPerDim * 16u;  // 128
        std::vector<uint8_t> up_w(kHc * kDimsPerCta * kRows);
        for (uint8_t& b : up_w) {
            const uint32_t r = xorshift32(seed);
            const uint8_t sign = (r & 1u) ? 0x80u : 0x00u;
            const uint8_t exp = static_cast<uint8_t>(4u + ((r >> 1) % 6u));
            const uint8_t mant = static_cast<uint8_t>((r >> 4) & 7u);
            b = static_cast<uint8_t>(sign | (exp << 3) | mant);
        }
        std::vector<float> up_sc(kHc * kDimsPerCta, 1.0f / 32.0f);

        float max_up_err = 0.0f;
        for (uint32_t dl = 0; dl < kDimsPerCta; ++dl) {
            double mix_ref = 0.0;
            float mix_k = 0.0f;
            for (uint32_t w = 0; w < kHc; ++w) {
                const uint8_t* wr = up_w.data() + (w * kDimsPerCta + dl) * kRows;
                const float sc = up_sc[w * kDimsPerCta + dl];
                double dot_ref = 0.0;
                for (uint32_t k = 0; k < kRows; ++k) {
                    dot_ref += static_cast<double>(e4m3_to_f32_cpu(wr[k])) * static_cast<double>(s_lo[k]);
                }
                mix_ref += static_cast<double>(xn[w * kHidden + dl]) / (1.0 + std::exp(-dot_ref * sc));

                float lane_sum = 0.0f;
                for (uint32_t c = 0; c < kLanesPerDim; ++c) {
                    float acc = 0.0f;
                    for (uint32_t i = 0; i < kVecsPerLane; ++i) {
                        const uint32_t k_off = c * 16u + i * kStrideBytes;
                        for (uint32_t j = 0; j < 16u; ++j) {
                            acc = std::fma(e4m3_to_f32_cpu(wr[k_off + j]), s_lo[k_off + j], acc);
                        }
                    }
                    lane_sum += acc;
                }
                mix_k += xn[w * kHidden + dl] * (1.0f / (1.0f + std::exp(-(lane_sum * sc))));
            }
            max_up_err = std::fmax(max_up_err, std::fabs(static_cast<float>(0.25 * mix_ref) - 0.25f * mix_k));
        }
        EXTENSA_ASSERT(max_up_err < 1e-5f);
    }

    // 3. Numerical parity of shared_gate_up_swiglu_gate_mxfp8_wide + gemv_mxfp8_f16in_wide_batch (B=1, 2, 5, 8).
    {
        uint32_t seed = 0x54A2EDu;
        auto run_case = [&](uint32_t inter_size, uint32_t hidden_size, uint32_t batch) {
            const uint32_t n_kblk_gu = hidden_size >> 5;
            const uint32_t n_kblk_dn = inter_size >> 5;
            auto rand_fp8 = [&]() -> uint8_t {
                const uint32_t r = xorshift32(seed);
                return static_cast<uint8_t>(((r & 1u) ? 0x80u : 0x00u) | ((4u + ((r >> 1) % 5u)) << 3) | ((r >> 4) & 7u));
            };
            auto rand_ue8m0 = [&]() -> uint8_t {
                return static_cast<uint8_t>(122u + (xorshift32(seed) % 7u));  // 2^-5 .. 2^1
            };

            std::vector<uint8_t> gw(inter_size * hidden_size), uw(inter_size * hidden_size), dw(hidden_size * inter_size);
            std::vector<uint8_t> gs(inter_size * n_kblk_gu), us(inter_size * n_kblk_gu), ds(hidden_size * n_kblk_dn);
            std::vector<uint16_t> eg(hidden_size);
            for (auto& v : gw) v = rand_fp8();
            for (auto& v : uw) v = rand_fp8();
            for (auto& v : dw) v = rand_fp8();
            for (auto& v : gs) v = rand_ue8m0();
            for (auto& v : us) v = rand_ue8m0();
            for (auto& v : ds) v = rand_ue8m0();
            for (auto& v : eg) v = f32_to_bf16_cpu((static_cast<int>(xorshift32(seed) % 65u) - 32) / 64.0f);

            std::vector<float> x_f32(batch * hidden_size);
            std::vector<uint16_t> x_f16(batch * hidden_size);
            for (size_t i = 0; i < x_f32.size(); ++i) {
                x_f32[i] = (static_cast<int>(xorshift32(seed) % 97u) - 48) / 64.0f;
                x_f16[i] = f32_to_f16_clamped_cpu(x_f32[i]);
            }

            // Wide-kernel gate_up + SwiGLU simulation (2 warps gate, 2 warps up, 8-block warp-steps).
            std::vector<uint16_t> inter_wide(batch * inter_size);
            for (uint32_t row = 0; row < inter_size; ++row) {
                float s_red[4][8]{};
                for (uint32_t warp = 0; warp < 4u; ++warp) {
                    const bool is_up = (warp >= 2u);
                    const uint32_t sw = warp & 1u;
                    const uint8_t* w_r = (is_up ? uw.data() : gw.data()) + static_cast<size_t>(row) * hidden_size;
                    const uint8_t* s_r = (is_up ? us.data() : gs.data()) + static_cast<size_t>(row) * n_kblk_gu;
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint32_t blk_in_step = lane >> 2;
                        const uint32_t c = lane & 3u;
                        float acc[8]{};
                        for (uint32_t blk_base = sw * 8u; blk_base < n_kblk_gu; blk_base += 16u) {
                            const uint32_t blk = blk_base + blk_in_step;
                            if (blk < n_kblk_gu) {
                                const float sc = ue8m0_to_f32_cpu(s_r[blk]);
                                const uint32_t k_off = (blk << 5) + c * 8u;
                                for (uint32_t b = 0; b < batch; ++b) {
                                    float t = 0.0f;
                                    for (uint32_t j = 0; j < 8u; ++j) {
                                        t = std::fma(e4m3_to_f32_cpu(w_r[k_off + j]),
                                                     fp16_to_f32_cpu(x_f16[b * hidden_size + k_off + j]), t);
                                    }
                                    acc[b] = std::fma(t, sc, acc[b]);
                                }
                            }
                        }
                        for (uint32_t b = 0; b < batch; ++b) s_red[warp][b] += acc[b];
                    }
                }
                for (uint32_t b = 0; b < batch; ++b) {
                    const float gv = s_red[0][b] + s_red[1][b];
                    const float uv = s_red[2][b] + s_red[3][b];
                    inter_wide[b * inter_size + row] = f32_to_f16_clamped_cpu((gv / (1.0f + std::exp(-gv))) * uv);
                }
            }

            // Wide-kernel down_proj simulation (1 warp/row, 8-block warp-steps).
            std::vector<float> out_wide(batch * hidden_size, 0.0f);
            for (uint32_t row = 0; row < hidden_size; ++row) {
                const uint8_t* w_r = dw.data() + static_cast<size_t>(row) * inter_size;
                const uint8_t* s_r = ds.data() + static_cast<size_t>(row) * n_kblk_dn;
                float sum[8]{};
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    const uint32_t blk_in_step = lane >> 2;
                    const uint32_t c = lane & 3u;
                    float acc[8]{};
                    for (uint32_t blk_base = 0u; blk_base < n_kblk_dn; blk_base += 8u) {
                        const uint32_t blk = blk_base + blk_in_step;
                        if (blk < n_kblk_dn) {
                            const float sc = ue8m0_to_f32_cpu(s_r[blk]);
                            const uint32_t k_off = (blk << 5) + c * 8u;
                            for (uint32_t b = 0; b < batch; ++b) {
                                float t = 0.0f;
                                for (uint32_t j = 0; j < 8u; ++j) {
                                    t = std::fma(e4m3_to_f32_cpu(w_r[k_off + j]),
                                                 fp16_to_f32_cpu(inter_wide[b * inter_size + k_off + j]), t);
                                }
                                acc[b] = std::fma(t, sc, acc[b]);
                            }
                        }
                    }
                    for (uint32_t b = 0; b < batch; ++b) sum[b] += acc[b];
                }
                for (uint32_t b = 0; b < batch; ++b) out_wide[b * hidden_size + row] = sum[b];
            }

            // Direct FP64 reference.
            float max_out_err = 0.0f;
            for (uint32_t b = 0; b < batch; ++b) {
                std::vector<float> inter_ref(inter_size);
                for (uint32_t r = 0; r < inter_size; ++r) {
                    double gv = 0.0, uv = 0.0;
                    for (uint32_t k = 0; k < hidden_size; ++k) {
                        const double xv = fp16_to_f32_cpu(x_f16[b * hidden_size + k]);
                        gv += static_cast<double>(e4m3_to_f32_cpu(gw[r * hidden_size + k])) * ue8m0_to_f32_cpu(gs[r * n_kblk_gu + k / 32u]) * xv;
                        uv += static_cast<double>(e4m3_to_f32_cpu(uw[r * hidden_size + k])) * ue8m0_to_f32_cpu(us[r * n_kblk_gu + k / 32u]) * xv;
                    }
                    inter_ref[r] = fp16_to_f32_cpu(f32_to_f16_clamped_cpu(static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv)));
                }
                for (uint32_t r = 0; r < hidden_size; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < inter_size; ++k) {
                        acc += static_cast<double>(e4m3_to_f32_cpu(dw[r * inter_size + k])) *
                               ue8m0_to_f32_cpu(ds[r * n_kblk_dn + k / 32u]) * static_cast<double>(inter_ref[k]);
                    }
                    max_out_err = std::fmax(max_out_err, std::fabs(out_wide[b * hidden_size + r] - static_cast<float>(acc)));
                }
            }
            EXTENSA_ASSERT(max_out_err < 1e-3f);
        };
        // Non-multiple-of-16 kblk edge case (n_kblk=8) + Qwen4-like proportions.
        run_case(64u, 256u, 1u);
        run_case(64u, 256u, 5u);
        run_case(64u, 512u, 8u);
    }

    std::printf("[PASS] w100_t1d_hc_shared_5090_cpu (5090 516/512/513/512 CTAs, 5060 hybrid invariant, Q6/FP8/MXFP8 numerical parity)\n");
}

}  // namespace extensa::tests
