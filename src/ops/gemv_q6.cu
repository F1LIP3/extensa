// Module: Dense, GDN, QSA, and Hyper-Connection Q6_32 GEMV kernels and launchers.
// Siblings: gemv_q6_lmhead.cu (bitplane registry + lm_head); shared header: gemv_q6_internal.cuh.
// Entry points: gemv_q6, gemv_q6_batch (B=1 large-Blackwell PDL-v2 row/warp kernels), gemv_q6_{gdn,qsa}_inputs_fused,
//   gemv_q6_gather_batch, hc_read_fused_q6_fp8_batch (B=1 hc.up mix kernel),
//   hc_read_fused_q6_fp8_batch_with_residual (F1 fused residual+RMSNorm prologue),
//   gemv_q6_gdn_out_norm_gate_b1 (F3 fused GDN-out norm+gate+Q6 GEMV), gemv_q6_ple_key_val_fused (F6-PLE1),
//   q6_fuse_inputs_{enabled,set_override}, pdl_v2_{enabled,set_override}, pdl_early_trigger_enabled (P1).
// Targets: sm_75+ FP16/FP8-TC decode & batch<=8 (PDL v2 on sm_120a; sm_61 falls back to gemv_sm61.cu).

#include "gemv_q6_internal.cuh"
#include "extensa/ops/detail/large_blackwell_grid.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/l2.cuh"

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
#include <cooperative_groups.h>
#endif

#include <algorithm>
#include <atomic>
#include <type_traits>
#include <vector>

namespace extensa::ops {
using namespace detail;
using q6_internal::q6_h2_unpack;
using q6_internal::mma_q6_chunk16;

namespace {

// HalfTile helper: the same 4 x m16n8k16 FP16 MMAs as mma_q6_chunk16, but MMA rows 8..15 are
// constant zero (no r1 loads, no r1 unpack). Each output row is an independent dot product,
// so rows 0..7 are bit-identical to the 16-row path.
__device__ __forceinline__ void mma_q6_chunk8(float (&d)[4], uint2 lo0, uint32_t hi0, __half2 sc0,
                                              uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d, q6_h2_unpack(lo0.x, hi0 << 4, sc0), 0u,
                     q6_h2_unpack(lo0.x >> 4, hi0 << 2, sc0), 0u, xv0.x, xv0.y);
    mma_m16n8k16_f16(d, q6_h2_unpack(lo0.x >> 8, hi0, sc0), 0u,
                     q6_h2_unpack(lo0.x >> 12, hi0 >> 2, sc0), 0u, xv0.z, xv0.w);
    mma_m16n8k16_f16(d, q6_h2_unpack(lo0.y, hi0 >> 4, sc0), 0u,
                     q6_h2_unpack(lo0.y >> 4, hi0 >> 6, sc0), 0u, xv1.x, xv1.y);
    mma_m16n8k16_f16(d, q6_h2_unpack(lo0.y >> 8, hi0 >> 8, sc0), 0u,
                     q6_h2_unpack(lo0.y >> 12, hi0 >> 10, sc0), 0u, xv1.z, xv1.w);
}

// Second-row (r1) weight load: compile-time zero for HalfTile tiles (no load issued).
template <bool HalfTile, bool StreamHints>
__device__ __forceinline__ uint2 ld_w_u2_r1(const uint2* ptr, uint64_t pol) {
    if constexpr (HalfTile) {
        (void) ptr;
        (void) pol;
        return make_uint2(0u, 0u);
    } else {
        return ld_w_u2<StreamHints>(ptr, pol);
    }
}

template <bool HalfTile>
__device__ __forceinline__ void mma_q6_tile(float (&d)[4], uint2 lo0, uint32_t hi0, __half2 sc0,
                                            uint2 lo1, uint32_t hi1, __half2 sc1, uint4 xv0, uint4 xv1) {
    if constexpr (HalfTile) {
        (void) lo1;
        (void) hi1;
        (void) sc1;
        mma_q6_chunk8(d, lo0, hi0, sc0, xv0, xv1);
    } else {
        mma_q6_chunk16(d, lo0, hi0, sc0, lo1, hi1, sc1, xv0, xv1);
    }
}

// -----------------------------------------------------------------------------
// Large-Blackwell B=1 Unified-Q6_32 Vector / HFMA2 Unpack Primitives (zero I2F!)
// -----------------------------------------------------------------------------
// Unpack two 6-bit weights at (lo16, hi16) into exact FP16x2 via 2x LOP3 + 1x HADD2:
//   magic = 0x64006400u, bias = 1056.0f -> exact integer (q - 32) in [-32, +31]
//   magic = 0x48004800u, bias =   8.25f -> exact scaled (q - 32)/128 in [-0.25, +0.2421875]
//   (|w| <= 1/4, so a 4-term FP16 HFMA2 lane sum is bounded by max|x| <= 65504 and can never overflow)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
__device__ __forceinline__ __half2 q6_h2_int_unpack(uint32_t lo_s, uint32_t hi_s, __half2 h_bias, uint32_t magic) {
    const uint32_t m_lo = 0x000F000Fu;
    const uint32_t m_hi = 0x00300030u;
    uint32_t t, raw;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(lo_s), "r"(m_lo), "r"(magic));
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(raw) : "r"(t), "r"(hi_s), "r"(m_hi));
    return __hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias);
}
#endif

// Exact 16-weight Q6 dot product against 4x float4 activations with ZERO I2F instructions:
// On sm_70+ (including sm_120a), unpacks pairs via 2x LOP3 + HADD2 -> HADD2.F32 -> FFMA (0-ULP bit-exact to FP32!).
__device__ __forceinline__ float q6_dot16_h2_f32(uint2 lo, uint32_t hi, float4 x0, float4 x1, float4 x2, float4 x3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    auto uq2 = [&](uint32_t lo_s, uint32_t hi_s) -> float2 {
        return __half22float2(q6_h2_int_unpack(lo_s, hi_s, h_bias, 0x64006400u));
    };
    const float2 q01 = uq2(lo.x,       hi << 4);
    const float2 q23 = uq2(lo.x >> 4,  hi << 2);
    const float d0 = fmaf(q01.x, x0.x, fmaf(q01.y, x0.y, fmaf(q23.x, x0.z, q23.y * x0.w)));
    const float2 q45 = uq2(lo.x >> 8,  hi);
    const float2 q67 = uq2(lo.x >> 12, hi >> 2);
    const float d1 = fmaf(q45.x, x1.x, fmaf(q45.y, x1.y, fmaf(q67.x, x1.z, q67.y * x1.w)));
    const float2 q89 = uq2(lo.y,       hi >> 4);
    const float2 qab = uq2(lo.y >> 4,  hi >> 6);
    const float d2 = fmaf(q89.x, x2.x, fmaf(q89.y, x2.y, fmaf(qab.x, x2.z, qab.y * x2.w)));
    const float2 qcd = uq2(lo.y >> 8,  hi >> 8);
    const float2 qef = uq2(lo.y >> 12, hi >> 10);
    const float d3 = fmaf(qcd.x, x3.x, fmaf(qcd.y, x3.y, fmaf(qef.x, x3.z, qef.y * x3.w)));
    return ((d0 + d1) + d2) + d3;
#else
    auto dot4_s = [](uint32_t lo_w, uint32_t hi_w, uint32_t j0, uint32_t hi_base, float4 xv) -> float {
        const float q0 = static_cast<float>(static_cast<int>(((lo_w >> (j0 * 4u)) & 0xFu) | (((hi_w >> (hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q1 = static_cast<float>(static_cast<int>(((lo_w >> (16u + j0 * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q2 = static_cast<float>(static_cast<int>(((lo_w >> ((j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        const float q3 = static_cast<float>(static_cast<int>(((lo_w >> (16u + (j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
    };
    return ((dot4_s(lo.x, hi, 0u, 0u, x0) + dot4_s(lo.x, hi, 2u, 0u, x1)) +
            dot4_s(lo.y, hi, 0u, 8u, x2)) + dot4_s(lo.y, hi, 2u, 8u, x3);
#endif
}

// HFMA2 16-weight Q6 dot product against pre-converted FP16x8 activations (xv0, xv1).
// Returns sum_{i=0..15} ((q_i - 32) / 128.0f) * x_i using 2 independent 4-term HFMA2 chains (zero I2F, zero F2F).
// Each FP16 lane sums 4 products with |w| <= 0.25, so it stays finite for every finite FP16 activation.
// Caller folds the exact factor 128.0f once into the per-row scale: acc * (128.0f * r_scales[row]).
__device__ __forceinline__ float q6_dot16_hfma2_xf16(uint2 lo, uint32_t hi, uint4 xv0, uint4 xv1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const __half2 h_bias = __floats2half2_rn(8.25f, 8.25f);
    auto uq = [&](uint32_t lo_s, uint32_t hi_s) -> __half2 {
        return q6_h2_int_unpack(lo_s, hi_s, h_bias, 0x48004800u);
    };
    auto h2 = [](uint32_t u) -> __half2 { return *reinterpret_cast<const __half2*>(&u); };
    __half2 a0 = __hmul2(uq(lo.x,       hi << 4),  h2(xv0.x));
    a0 = __hfma2(uq(lo.x >> 4,  hi << 2),  h2(xv0.y), a0);
    a0 = __hfma2(uq(lo.x >> 8,  hi),       h2(xv0.z), a0);
    a0 = __hfma2(uq(lo.x >> 12, hi >> 2),  h2(xv0.w), a0);
    __half2 a1 = __hmul2(uq(lo.y,       hi >> 4),  h2(xv1.x));
    a1 = __hfma2(uq(lo.y >> 4,  hi >> 6),  h2(xv1.y), a1);
    a1 = __hfma2(uq(lo.y >> 8,  hi >> 8),  h2(xv1.z), a1);
    a1 = __hfma2(uq(lo.y >> 12, hi >> 10), h2(xv1.w), a1);
    const float2 f0 = __half22float2(a0);
    const float2 f1 = __half22float2(a1);
    return (f0.x + f0.y) + (f1.x + f1.y);
#else
    const float4 x0 = make_float4(h16_lane_to_f32(xv0.x, 0), h16_lane_to_f32(xv0.x, 1),
                                  h16_lane_to_f32(xv0.y, 0), h16_lane_to_f32(xv0.y, 1));
    const float4 x1 = make_float4(h16_lane_to_f32(xv0.z, 0), h16_lane_to_f32(xv0.z, 1),
                                  h16_lane_to_f32(xv0.w, 0), h16_lane_to_f32(xv0.w, 1));
    const float4 x2 = make_float4(h16_lane_to_f32(xv1.x, 0), h16_lane_to_f32(xv1.x, 1),
                                  h16_lane_to_f32(xv1.y, 0), h16_lane_to_f32(xv1.y, 1));
    const float4 x3 = make_float4(h16_lane_to_f32(xv1.z, 0), h16_lane_to_f32(xv1.z, 1),
                                  h16_lane_to_f32(xv1.w, 0), h16_lane_to_f32(xv1.w, 1));
    return q6_dot16_h2_f32(lo, hi, x0, x1, x2, x3) * (1.0f / 128.0f);
#endif
}

__device__ __forceinline__ float q6_dot16_hfma2_f32(uint2 lo, uint32_t hi, float4 v0, float4 v1, float4 v2, float4 v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    auto cl = [](float v) -> float { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
    const __half2 h0 = __floats2half2_rn(cl(v0.x), cl(v0.y));
    const __half2 h1 = __floats2half2_rn(cl(v0.z), cl(v0.w));
    const __half2 h2 = __floats2half2_rn(cl(v1.x), cl(v1.y));
    const __half2 h3 = __floats2half2_rn(cl(v1.z), cl(v1.w));
    const __half2 h4 = __floats2half2_rn(cl(v2.x), cl(v2.y));
    const __half2 h5 = __floats2half2_rn(cl(v2.z), cl(v2.w));
    const __half2 h6 = __floats2half2_rn(cl(v3.x), cl(v3.y));
    const __half2 h7 = __floats2half2_rn(cl(v3.z), cl(v3.w));
    const uint4 xv0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                                 *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    const uint4 xv1 = make_uint4(*reinterpret_cast<const uint32_t*>(&h4), *reinterpret_cast<const uint32_t*>(&h5),
                                 *reinterpret_cast<const uint32_t*>(&h6), *reinterpret_cast<const uint32_t*>(&h7));
    return q6_dot16_hfma2_xf16(lo, hi, xv0, xv1);
#else
    return q6_dot16_h2_f32(lo, hi, v0, v1, v2, v3) * (1.0f / 128.0f);
#endif
}

// -----------------------------------------------------------------------------
// Q6_32 Sector-Aligned Q6Block1024 (800 B = exact 25 x 32-B GDDR7 sectors!) TC GEMV
// (Q6Block1024Pod is defined in gemv_common.cuh)
// -----------------------------------------------------------------------------

// Single-token Q6Block1024 GEMV: 4 warps/block = 4 rows/block, 100% sector-coalesced!
__global__ void gemv_q6_warp_kernel(const uint8_t* __restrict__ blocks,
                                    const float* __restrict__ r_scales,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nblk = cols >> 10;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    auto dot4 = [](uint32_t lo_w, uint32_t hi_w, uint32_t j0, uint32_t hi_base, float4 xv) -> float {
        const float q0 = static_cast<float>(static_cast<int>(((lo_w >> (j0 * 4u)) & 0xFu) | (((hi_w >> (hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q1 = static_cast<float>(static_cast<int>(((lo_w >> (16u + j0 * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q2 = static_cast<float>(static_cast<int>(((lo_w >> ((j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        const float q3 = static_cast<float>(static_cast<int>(((lo_w >> (16u + (j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
    };

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp = row_blks + blk;
        const uint32_t p = lane >> 2;  // 0..7
        const uint32_t c = lane & 3u;  // 0..3
        const uint2 hi01 = bp->hi_pair[lane];
        const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp->gs)[p];
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));

        const uint2 lo0 = bp->lo[p * 8u + c];
        const uint32_t xb0 = (blk * 64u + p * 8u + c) * 4u;
        float d0 = dot4(lo0.x, hi01.x, 0u, 0u, x4[xb0 + 0u]) + dot4(lo0.x, hi01.x, 2u, 0u, x4[xb0 + 1u]) +
                   dot4(lo0.y, hi01.x, 0u, 8u, x4[xb0 + 2u]) + dot4(lo0.y, hi01.x, 2u, 8u, x4[xb0 + 3u]);
        acc = fmaf(d0, gs0, acc);

        const uint2 lo1 = bp->lo[p * 8u + 4u + c];
        const uint32_t xb1 = xb0 + 16u;
        float d1 = dot4(lo1.x, hi01.y, 0u, 0u, x4[xb1 + 0u]) + dot4(lo1.x, hi01.y, 2u, 0u, x4[xb1 + 1u]) +
                   dot4(lo1.y, hi01.y, 0u, 8u, x4[xb1 + 2u]) + dot4(lo1.y, hi01.y, 2u, 8u, x4[xb1 + 3u]);
        acc = fmaf(d1, gs1, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * r_scales[row];
}

// Batched Q6Block1024 Blackwell FP16 TC GEMV (large rows: 64 rows/block, ZERO smem, ZERO __syncthreads(), ZERO sector amplification!).
__global__ void __launch_bounds__(128)
gemv_q6_tc_batch8_large_kernel(const uint8_t* __restrict__ blocks,
                               const float* __restrict__ r_scales,
                               const float* __restrict__ x,
                               float* __restrict__ y,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        // 4 lanes c=0..3 load 4 x 8B = 32B (EXACT 1 GDDR7 sector!) for all 32 group scales!
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = 0; p < 8u; ++p) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            // Issue ALL 3 sector loads (hi_pair + lo_even + lo_odd) up front to hide GDDR7 latency!
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            // Even K=64 sub-tile: direct L1 float4 -> clamped half2 -> TC MMA (ZERO smem, ZERO barrier!)
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            // Odd K=64 sub-tile
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    if (r0_ok) {
        const float sc0 = r_scales[r0];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r0] = d[0] * sc0;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r0] = d[1] * sc0;
    }
    if (r1_ok) {
        const float sc1 = r_scales[r1];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r1] = d[2] * sc1;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r1] = d[3] * sc1;
    }
}

// Batched Q6Block1024 Blackwell FP16 TC GEMV (Split-K 4-warp: 16 rows/block, ZERO sector amplification & ZERO __syncthreads() in K-loop!).
// Supports optional pre-converted FP16 `x_f16` (UseXF16), L1::no_allocate.L2::evict_first weight streaming (StreamHints),
// and PDL v2 weight-preload-before-wait + coherent activation loads + early epilogue trigger (PdlV2).
// Shared peeled-preload Q6_32 TC tile body (16 rows/CTA, batch <= 8):
// Peeling blk=0, p=warp before the loop keeps PDL weight-preload registers out of the main loop
// so ptxas stays <= 64-72 regs/thread (6-8 CTAs/SM) with 0 stack spills!
template <bool UseXF16, bool StreamHints, bool PdlV2, bool HalfTile = false, bool Router = false>
__device__ __forceinline__ void gemv_q6_tc_batch8_tile_body(const uint8_t* __restrict__ blocks,
                                                            const float* __restrict__ r_scales,
                                                            const float* __restrict__ x,
                                                            const uint16_t* __restrict__ x_f16,
                                                            float* __restrict__ y,
                                                            uint32_t row0,
                                                            uint32_t batch,
                                                            uint32_t rows,
                                                            uint32_t cols,
                                                            uint64_t pol) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = !HalfTile && (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    // Router: two Q6Block1024s per row, eight independent K=128 chunks per block.
    static_assert(!Router || !HalfTile);
    const uint32_t nblk = Router ? 2u : cols >> 10;
    const uint32_t first_blk = Router ? warp >> 3 : 0u;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks) + static_cast<size_t>(r0_s) * nblk + first_blk;
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks) + static_cast<size_t>(r1_s) * nblk + first_blk;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto load_x16 = [&](size_t x_off, uint4& xv0, uint4& xv1) {
        x_off += first_blk * 1024u;
        if constexpr (UseXF16) {
            if constexpr (PdlV2) {
                xv0 = ld_coherent_u4(x_f16 + x_off);
                xv1 = ld_coherent_u4(x_f16 + x_off + 8u);
            } else {
                const uint4* xp = reinterpret_cast<const uint4*>(x_f16 + x_off);
                xv0 = xp[0];
                xv1 = xp[1];
            }
        } else {
            if constexpr (PdlV2) {
                load_x_f16_16_clamped_coherent(x + x_off, xv0, xv1);
            } else {
                load_x_f16_16_clamped(x + x_off, xv0, xv1);
            }
        }
    };

    uint32_t blk_start = 0u;
    if constexpr (PdlV2 || Router) {
        if (nblk > 0u) {
            const uint32_t p0 = Router ? warp & 7u : warp;
            // Issue first K=64 constant-weight loads BEFORE griddepcontrol.wait to hide GDDR7 latency!
            const uint2 gs0_0 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(blk_r0->gs) + c, pol);
            const uint2 gs1_0 = ld_w_u2_r1<HalfTile, StreamHints>(reinterpret_cast<const uint2*>(blk_r1->gs) + c, pol);
            const uint2 hi0_0 = ld_w_u2<StreamHints>(blk_r0->hi_pair + p0 * 4u + c, pol);
            const uint2 hi1_0 = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->hi_pair + p0 * 4u + c, pol);
            const uint2 lo0_a0 = ld_w_u2<StreamHints>(blk_r0->lo + p0 * 8u + c, pol);
            const uint2 lo1_a0 = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->lo + p0 * 8u + c, pol);

            ::extensa::pdl_wait();

            // Immediately consume preloaded K=0..63 sub-tile (frees 12 regs before the main loop!).
            const uint32_t src_lane0 = (g << 2) | (p0 >> 1);
            const uint32_t gs0_p0 = __shfl_sync(0xffffffffu, (warp & 1u) ? gs0_0.y : gs0_0.x, src_lane0);
            uint32_t gs1_p0 = 0u;
            if constexpr (!HalfTile) gs1_p0 = __shfl_sync(0xffffffffu, (warp & 1u) ? gs1_0.y : gs1_0.x, src_lane0);
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x16(static_cast<size_t>(g) * cols + p0 * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p0 >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p0 >> sh) & 0xFFu))));
                mma_q6_tile<HalfTile>(d, lo0_a0, hi0_0.x, sc0, lo1_a0, hi1_0.x, sc1, xv0, xv1);
            }
            {
                const uint2 lo0_b0 = ld_w_u2<StreamHints>(blk_r0->lo + p0 * 8u + 4u + c, pol);
                const uint2 lo1_b0 = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->lo + p0 * 8u + 4u + c, pol);
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x16(static_cast<size_t>(g) * cols + p0 * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p0 >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p0 >> sh) & 0xFFu))));
                mma_q6_tile<HalfTile>(d, lo0_b0, hi0_0.y, sc0, lo1_b0, hi1_0.y, sc1, xv0, xv1);
            }
            // Second pair of blk 0: p = warp + 4
            if constexpr (!Router) {
                const uint32_t p = warp + 4u;
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_0.y : gs0_0.x, src_lane);
                uint32_t gs1_p = 0u;
                if constexpr (!HalfTile) gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_0.y : gs1_0.x, src_lane);
                const uint2 hi0_ab = ld_w_u2<StreamHints>(blk_r0->hi_pair + p * 4u + c, pol);
                const uint2 hi1_ab = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->hi_pair + p * 4u + c, pol);
                {
                    const uint2 lo0_a = ld_w_u2<StreamHints>(blk_r0->lo + p * 8u + c, pol);
                    const uint2 lo1_a = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->lo + p * 8u + c, pol);
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x16(static_cast<size_t>(g) * cols + p * 128u + c * 16u, xv0, xv1);
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_tile<HalfTile>(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
                }
                {
                    const uint2 lo0_b = ld_w_u2<StreamHints>(blk_r0->lo + p * 8u + 4u + c, pol);
                    const uint2 lo1_b = ld_w_u2_r1<HalfTile, StreamHints>(blk_r1->lo + p * 8u + 4u + c, pol);
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x16(static_cast<size_t>(g) * cols + p * 128u + 64u + c * 16u, xv0, xv1);
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_tile<HalfTile>(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
                }
            }
            blk_start = Router ? nblk : 1u;
        } else {
            ::extensa::pdl_wait();
        }
    } else {
        ::extensa::pdl_wait();
    }

    // HalfTile: half the per-step loads, so unroll 2 K-blocks per trip and let ptxas fully unroll
    // the 2 chunk steps (warp < 4) for 4 steps of weight loads in flight per warp.
    // kBlkUnroll = 1 keeps the 16-row loop exactly as before.
    constexpr uint32_t kBlkUnroll = HalfTile ? 2u : 1u;
    for (uint32_t blk_base = blk_start; blk_base < nblk; blk_base += kBlkUnroll) {
#pragma unroll
        for (uint32_t ui = 0; ui < kBlkUnroll; ++ui) {
            const uint32_t blk = blk_base + ui;
            if (kBlkUnroll > 1u && blk >= nblk) break;
            const Q6Block1024Pod* bp0 = blk_r0 + blk;
            const Q6Block1024Pod* bp1 = blk_r1 + blk;
            const uint2 gs0_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
            const uint2 gs1_lane = ld_w_u2_r1<HalfTile, StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

#pragma unroll
            for (uint32_t pi = 0u; pi < 2u; ++pi) {
                const uint32_t p = warp + 4u * pi;
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                uint32_t gs1_p = 0u;
                if constexpr (!HalfTile) gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi0_ab = ld_w_u2<StreamHints>(bp0->hi_pair + p * 4u + c, pol);
                const uint2 hi1_ab = ld_w_u2_r1<HalfTile, StreamHints>(bp1->hi_pair + p * 4u + c, pol);
                {
                    const uint2 lo0_a = ld_w_u2<StreamHints>(bp0->lo + p * 8u + c, pol);
                    const uint2 lo1_a = ld_w_u2_r1<HalfTile, StreamHints>(bp1->lo + p * 8u + c, pol);
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x16(static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_tile<HalfTile>(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
                }
                {
                    const uint2 lo0_b = ld_w_u2<StreamHints>(bp0->lo + p * 8u + 4u + c, pol);
                    const uint2 lo1_b = ld_w_u2_r1<HalfTile, StreamHints>(bp1->lo + p * 8u + 4u + c, pol);
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) load_x16(static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_tile<HalfTile>(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
                }
            }
        }
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_trigger();
    }

    __shared__ float s_red[Router ? 16 : 4][HalfTile ? 8 : 16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    if constexpr (!HalfTile) {
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
    }
    __syncthreads();

    if constexpr (Router) {
        // One thread per output, reducing the same 16 warp partials in fixed order.
        const uint32_t b = tid >> 4;
        const uint32_t r = tid & 15u;
        if (b < batch) {
            float sums[4];
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                sums[i] = (s_red[4*i][r][b] + s_red[4*i+1][r][b]) +
                          (s_red[4*i+2][r][b] + s_red[4*i+3][r][b]);
            }
            y[b * rows + row0 + r] = ((sums[0] + sums[1]) + (sums[2] + sums[3])) * r_scales[row0 + r];
        }
    } else if (warp == 0u) {
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if constexpr (!HalfTile) {
            if (r1_ok) {
                const float sc1 = r_scales[r1];
                if (col0 < batch)
                    y[static_cast<size_t>(col0) * rows + r1] =
                        (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                if (col1 < batch)
                    y[static_cast<size_t>(col1) * rows + r1] =
                        (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
            }
        }
    }
    if constexpr (!PdlV2) {
        ::extensa::pdl_trigger();
    }
}

// G-ENG-A3: Large-Blackwell B=1 SplitK=4 HFMA2 Vector Q6_32 GEMV for [2048, 4096] attention/GDN out_proj:
// Grid: (rows / 16) * 4 = 512 CTAs (3.01 CTAs/SM on 170 SMs), Block: 128 (4 warps x 4 rows/warp).
// Each warp owns 4 contiguous rows of one Q6Block1024Pod (100% weight preload BEFORE pdl_wait() with
// L2::evict_first), loads x ONCE into FP16x8 registers and reuses it across all 4 rows via HFMA2
// (q6_dot16_hfma2_xf16, zero I2F, zero MMA 7/8 column waste, ZERO retirement atomics!).
// Emits coalesced UNSCALED FP32 partials [4, 1, rows] (32 KiB) into partial_out (idle d_b_hc_gate_),
// reduced sum-before-row-scale by gr_post_residual_rmsnorm_splitk4 (0 extra launches/VRAM).
template <bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 6)
gemv_q6_splitk4_b1_vec_kernel(const uint8_t* __restrict__ blocks,
                              const float* __restrict__ x,
                              float* __restrict__ partial_out,
                              uint32_t rows) {
    constexpr uint32_t kNblk = 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t p = lane >> 2;  // 0..7
    const uint32_t c = lane & 3u;  // 0..3
    const uint64_t pol = stream_evict_policy<StreamHints>();

    const uint32_t row_tiles = rows >> 4;
    const uint32_t row0 = (blockIdx.x % row_tiles) * 16u;
    const uint32_t sk = blockIdx.x / row_tiles;  // 0..3 == Q6Block1024Pod index

    // 100% weight preload BEFORE pdl_wait() (4 rows/warp x 1 Q6Block1024Pod = 28 regs/lane).
    uint2 hi_w[4], lo0_w[4], lo1_w[4];
    uint32_t gs_w[4];
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t r = row0 + warp * 4u + k;
        const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(blocks) + static_cast<size_t>(r) * kNblk + sk;
        hi_w[k] = ld_w_u2<StreamHints>(bp->hi_pair + lane, pol);
        gs_w[k] = ld_w_u32<StreamHints>(reinterpret_cast<const uint32_t*>(bp->gs) + p, pol);
        lo0_w[k] = ld_w_u2<StreamHints>(bp->lo + p * 8u + c, pol);
        lo1_w[k] = ld_w_u2<StreamHints>(bp->lo + p * 8u + 4u + c, pol);
    }

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* x_coh = PdlV2 ? pdl_coherent(x) : x;
    const uint32_t k0 = sk * 1024u + p * 128u + c * 16u;
    uint4 xv0a, xv0b, xv1a, xv1b;
    if constexpr (PdlV2) {
        load_x_f16_16_clamped_coherent(x_coh + k0, xv0a, xv0b);
        load_x_f16_16_clamped_coherent(x_coh + k0 + 64u, xv1a, xv1b);
    } else {
        load_x_f16_16_clamped(x_coh + k0, xv0a, xv0b);
        load_x_f16_16_clamped(x_coh + k0 + 64u, xv1a, xv1b);
    }

    __shared__ float s_out[16];
    const uint32_t sh0 = (c >> 1) * 8u;
    const uint32_t sh1 = (2u + (c >> 1)) * 8u;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w[k] >> sh0) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w[k] >> sh1) & 0xFFu));
        const float d0 = q6_dot16_hfma2_xf16(lo0_w[k], hi_w[k].x, xv0a, xv0b);
        const float d1 = q6_dot16_hfma2_xf16(lo1_w[k], hi_w[k].y, xv1a, xv1b);
        const float acc = warp_sum(fmaf(d0, gs0, d1 * gs1)) * 128.0f;
        if (lane == 0u) s_out[warp * 4u + k] = acc;
    }

    if constexpr (PdlV2) ::extensa::pdl_trigger();
    __syncthreads();
    if (tid < 16u) {
        partial_out[static_cast<size_t>(sk) * rows + row0 + tid] = s_out[tid];
    }
}

// Large-Blackwell B=2..8 SplitK=4 Full-Tile (16 rows/CTA) Q6_32 GEMV for [2048, 4096] attention/GDN out_proj:
// Grid: (rows / 16) * 4 = 512 CTAs (3.01 CTAs/SM on 170 SMs), Block: 128 (4 warps/CTA).
// Each CTA owns 1 Q6Block1024Pod (cols = 1024) and preloads BOTH p=warp and p=warp+4 (100% of weights!)
// BEFORE pdl_wait() with L2::evict_first. Emits coalesced UNSCALED FP32 partials [4, batch, rows] into partial_out
// (reduced in-place by gr_post_residual_rmsnorm_splitk4 with zero extra kernel launches or VRAM).
template <bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 6)
gemv_q6_splitk4_tc_batch8_kernel(const uint8_t* __restrict__ blocks,
                                 const float* __restrict__ r_scales,
                                 const float* __restrict__ x,
                                 float* __restrict__ partial_out,
                                 uint32_t batch,
                                 uint32_t rows) {
    constexpr uint32_t kCols = 4096u;
    constexpr uint32_t kNblk = 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    const uint32_t row_tiles = rows >> 4;
    const uint32_t row0 = (blockIdx.x % row_tiles) * 16u;
    const uint32_t sk = blockIdx.x / row_tiles;  // 0..3 == Q6Block1024Pod index
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;

    const auto* bp0 = reinterpret_cast<const Q6Block1024Pod*>(blocks) + static_cast<size_t>(r0) * kNblk + sk;
    const auto* bp1 = reinterpret_cast<const Q6Block1024Pod*>(blocks) + static_cast<size_t>(r1) * kNblk + sk;

    // Preload ALL weights of this CTA's single Q6Block1024Pod (both p=warp and p=warp+4) BEFORE pdl_wait()!
    const uint2 gs0_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
    const uint2 gs1_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

    const uint32_t p0 = warp;
    const uint2 hi0_0 = ld_w_u2<StreamHints>(bp0->hi_pair + p0 * 4u + c, pol);
    const uint2 hi1_0 = ld_w_u2<StreamHints>(bp1->hi_pair + p0 * 4u + c, pol);
    const uint2 lo0_a0 = ld_w_u2<StreamHints>(bp0->lo + p0 * 8u + c, pol);
    const uint2 lo1_a0 = ld_w_u2<StreamHints>(bp1->lo + p0 * 8u + c, pol);
    const uint2 lo0_b0 = ld_w_u2<StreamHints>(bp0->lo + p0 * 8u + 4u + c, pol);
    const uint2 lo1_b0 = ld_w_u2<StreamHints>(bp1->lo + p0 * 8u + 4u + c, pol);

    const uint32_t p1 = warp + 4u;
    const uint2 hi0_1 = ld_w_u2<StreamHints>(bp0->hi_pair + p1 * 4u + c, pol);
    const uint2 hi1_1 = ld_w_u2<StreamHints>(bp1->hi_pair + p1 * 4u + c, pol);
    const uint2 lo0_a1 = ld_w_u2<StreamHints>(bp0->lo + p1 * 8u + c, pol);
    const uint2 lo1_a1 = ld_w_u2<StreamHints>(bp1->lo + p1 * 8u + c, pol);
    const uint2 lo0_b1 = ld_w_u2<StreamHints>(bp0->lo + p1 * 8u + 4u + c, pol);
    const uint2 lo1_b1 = ld_w_u2<StreamHints>(bp1->lo + p1 * 8u + 4u + c, pol);

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* x_coh = PdlV2 ? pdl_coherent(x) : x;
    const uint32_t k_blk_base = sk * 1024u;

    auto load_x16 = [&](size_t x_off, uint4& xv0, uint4& xv1) {
        if constexpr (PdlV2) {
            load_x_f16_16_clamped_coherent(x_coh + x_off, xv0, xv1);
        } else {
            load_x_f16_16_clamped(x_coh + x_off, xv0, xv1);
        }
    };

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const uint32_t src_lane = (g << 2) | (p0 >> 1);
        const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p0 & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
        const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p0 & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
        {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) load_x16(static_cast<size_t>(g) * kCols + k_blk_base + p0 * 128u + c * 16u, xv0, xv1);
            const uint32_t sh = (c >> 1) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_tile<false>(d, lo0_a0, hi0_0.x, sc0, lo1_a0, hi1_0.x, sc1, xv0, xv1);
        }
        {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) load_x16(static_cast<size_t>(g) * kCols + k_blk_base + p0 * 128u + 64u + c * 16u, xv0, xv1);
            const uint32_t sh = (2u + (c >> 1)) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_tile<false>(d, lo0_b0, hi0_0.y, sc0, lo1_b0, hi1_0.y, sc1, xv0, xv1);
        }
    }
    {
        const uint32_t src_lane = (g << 2) | (p1 >> 1);
        const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p1 & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
        const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p1 & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
        {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) load_x16(static_cast<size_t>(g) * kCols + k_blk_base + p1 * 128u + c * 16u, xv0, xv1);
            const uint32_t sh = (c >> 1) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_tile<false>(d, lo0_a1, hi0_1.x, sc0, lo1_a1, hi1_1.x, sc1, xv0, xv1);
        }
        {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) load_x16(static_cast<size_t>(g) * kCols + k_blk_base + p1 * 128u + 64u + c * 16u, xv0, xv1);
            const uint32_t sh = (2u + (c >> 1)) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_tile<false>(d, lo0_b1, hi0_1.y, sc0, lo1_b1, hi1_1.y, sc1, xv0, xv1);
        }
    }

    if constexpr (PdlV2) ::extensa::pdl_trigger();

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    // Coalesced 4-warp epilogue: 128 threads = 8 batch x 16 contiguous rows (64-byte coalesced stores!).
    const uint32_t b = tid >> 4;
    const uint32_t r = tid & 15u;
    if (b < batch) {
        // Unscaled: the reducer sums the 4 splits first and applies r_scales once (Astra Wave 2A P1 --
        // scaling each 1024-col partial can overflow to +/-Inf on finite inputs whose sum cancels).
        const float v = s_red[0][r][b] + s_red[1][r][b] + s_red[2][r][b] + s_red[3][r][b];
        partial_out[(static_cast<size_t>(sk) * batch + b) * rows + row0 + r] = v;
    }
}

// Track E5.2 (large Blackwell B=2..8): 512-CTA SplitK=4 Q6_32 gdn_out [2048, 4096] with FUSED per-head
// RMSNorm(attn) * gamma * sigmoid(z) prologue. Each CTA owns 1 Q6Block1024Pod == 8 complete 128-dim GDN heads,
// preloads 100% of its Q6 weights + gamma BEFORE pdl_wait(), norms+gates its 8 heads straight into 16 KiB
// s_xf16[8][1024] (union with s_red -> 16 KiB total SMEM), and runs the identical 4 mma_q6_tile<false> calls.
template <bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, 6)
gemv_q6_splitk4_gdn_norm_gate_tc_batch8_kernel(const uint8_t* __restrict__ blocks,
                                               const float* __restrict__ attn,
                                               const float* __restrict__ z,
                                               const float* __restrict__ gamma,
                                               float* __restrict__ partial_out,
                                               uint32_t batch,
                                               uint32_t rows,
                                               float eps) {
    constexpr uint32_t kCols = 4096u;
    constexpr uint32_t kNblk = 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    const uint32_t row_tiles = rows >> 4;
    const uint32_t row0 = (blockIdx.x % row_tiles) * 16u;
    const uint32_t sk = blockIdx.x / row_tiles;  // 0..3 == Q6Block1024Pod index (8 heads of 128 dims)
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;

    const auto* bp0 = reinterpret_cast<const Q6Block1024Pod*>(blocks) + static_cast<size_t>(r0) * kNblk + sk;
    const auto* bp1 = reinterpret_cast<const Q6Block1024Pod*>(blocks) + static_cast<size_t>(r1) * kNblk + sk;

    // Preload 100% of Q6 weights + gamma (immutable) BEFORE pdl_wait()!
    const float4 g4 = reinterpret_cast<const float4*>(gamma)[lane];
    const uint2 gs0_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
    const uint2 gs1_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

    const uint32_t p0 = warp;
    const uint2 hi0_0 = ld_w_u2<StreamHints>(bp0->hi_pair + p0 * 4u + c, pol);
    const uint2 hi1_0 = ld_w_u2<StreamHints>(bp1->hi_pair + p0 * 4u + c, pol);
    const uint2 lo0_a0 = ld_w_u2<StreamHints>(bp0->lo + p0 * 8u + c, pol);
    const uint2 lo1_a0 = ld_w_u2<StreamHints>(bp1->lo + p0 * 8u + c, pol);
    const uint2 lo0_b0 = ld_w_u2<StreamHints>(bp0->lo + p0 * 8u + 4u + c, pol);
    const uint2 lo1_b0 = ld_w_u2<StreamHints>(bp1->lo + p0 * 8u + 4u + c, pol);

    const uint32_t p1 = warp + 4u;
    const uint2 hi0_1 = ld_w_u2<StreamHints>(bp0->hi_pair + p1 * 4u + c, pol);
    const uint2 hi1_1 = ld_w_u2<StreamHints>(bp1->hi_pair + p1 * 4u + c, pol);
    const uint2 lo0_a1 = ld_w_u2<StreamHints>(bp0->lo + p1 * 8u + c, pol);
    const uint2 lo1_a1 = ld_w_u2<StreamHints>(bp1->lo + p1 * 8u + c, pol);
    const uint2 lo0_b1 = ld_w_u2<StreamHints>(bp0->lo + p1 * 8u + 4u + c, pol);
    const uint2 lo1_b1 = ld_w_u2<StreamHints>(bp1->lo + p1 * 8u + 4u + c, pol);

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* attn_coh = PdlV2 ? pdl_coherent(attn) : attn;
    const float* z_coh = PdlV2 ? pdl_coherent(z) : z;
    const uint32_t k_blk_base = sk * 1024u;

    union GdnSk4Smem {
        alignas(16) uint16_t s_xf16[8][1024];  // 16,384 B
        alignas(16) float s_red[4][16][8];     //  2,048 B
    };
    __shared__ GdnSk4Smem sm;

    // Fused per-head RMSNorm * gamma * sigmoid(z) -> clamped FP16 directly into s_xf16[b][0..1023].
    const uint32_t total_heads = batch * 8u;
    for (uint32_t h_idx = warp; h_idx < total_heads; h_idx += 4u) {
        const uint32_t b = h_idx >> 3;
        const uint32_t h_loc = h_idx & 7u;
        const size_t off = static_cast<size_t>(b) * kCols + k_blk_base + h_loc * 128u + lane * 4u;
        const float4 a = PdlV2 ? ld_coherent_f4(attn_coh + off) : *reinterpret_cast<const float4*>(attn_coh + off);
        const float4 zv = PdlV2 ? ld_coherent_f4(z_coh + off) : *reinterpret_cast<const float4*>(z_coh + off);
        float sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, a.w * a.w)));
        sq = warp_sum(sq);
        const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
        const float y0 = (a.x * inv_rms) * (g4.x * (1.0f / (1.0f + expf(-zv.x))));
        const float y1 = (a.y * inv_rms) * (g4.y * (1.0f / (1.0f + expf(-zv.y))));
        const float y2 = (a.z * inv_rms) * (g4.z * (1.0f / (1.0f + expf(-zv.z))));
        const float y3 = (a.w * inv_rms) * (g4.w * (1.0f / (1.0f + expf(-zv.w))));
        const __half2 h01 = __floats2half2_rn(fminf(fmaxf(y0, -65504.0f), 65504.0f),
                                              fminf(fmaxf(y1, -65504.0f), 65504.0f));
        const __half2 h23 = __floats2half2_rn(fminf(fmaxf(y2, -65504.0f), 65504.0f),
                                              fminf(fmaxf(y3, -65504.0f), 65504.0f));
        *reinterpret_cast<uint2*>(&sm.s_xf16[b][h_loc * 128u + lane * 4u]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
    __syncthreads();

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const uint32_t src_lane = (g << 2) | (p0 >> 1);
        const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p0 & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
        const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p0 & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
        {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) {
                const uint4* sp = reinterpret_cast<const uint4*>(&sm.s_xf16[g][p0 * 128u + c * 16u]);
                xv0 = sp[0];
                xv1 = sp[1];
            }
            const uint32_t sh = (c >> 1) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_tile<false>(d, lo0_a0, hi0_0.x, sc0, lo1_a0, hi1_0.x, sc1, xv0, xv1);
        }
        {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) {
                const uint4* sp = reinterpret_cast<const uint4*>(&sm.s_xf16[g][p0 * 128u + 64u + c * 16u]);
                xv0 = sp[0];
                xv1 = sp[1];
            }
            const uint32_t sh = (2u + (c >> 1)) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_tile<false>(d, lo0_b0, hi0_0.y, sc0, lo1_b0, hi1_0.y, sc1, xv0, xv1);
        }
    }
    {
        const uint32_t src_lane = (g << 2) | (p1 >> 1);
        const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p1 & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
        const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p1 & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
        {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) {
                const uint4* sp = reinterpret_cast<const uint4*>(&sm.s_xf16[g][p1 * 128u + c * 16u]);
                xv0 = sp[0];
                xv1 = sp[1];
            }
            const uint32_t sh = (c >> 1) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_tile<false>(d, lo0_a1, hi0_1.x, sc0, lo1_a1, hi1_1.x, sc1, xv0, xv1);
        }
        {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) {
                const uint4* sp = reinterpret_cast<const uint4*>(&sm.s_xf16[g][p1 * 128u + 64u + c * 16u]);
                xv0 = sp[0];
                xv1 = sp[1];
            }
            const uint32_t sh = (2u + (c >> 1)) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_tile<false>(d, lo0_b1, hi0_1.y, sc0, lo1_b1, hi1_1.y, sc1, xv0, xv1);
        }
    }

    if constexpr (PdlV2) ::extensa::pdl_trigger();
    __syncthreads();  // sm.s_xf16 dead -> reuse as sm.s_red

    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    sm.s_red[warp][g][col0] = d[0];
    sm.s_red[warp][g][col1] = d[1];
    sm.s_red[warp][g + 8u][col0] = d[2];
    sm.s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (tid < batch * 16u) {
        const uint32_t b = tid >> 4;
        const uint32_t r = tid & 15u;
        const float sum = sm.s_red[0][r][b] + sm.s_red[1][r][b] + sm.s_red[2][r][b] + sm.s_red[3][r][b];
        partial_out[(static_cast<size_t>(sk) * batch + b) * rows + row0 + r] = sum;
    }
}

// StreamHints (large-Blackwell only) carries a 64-bit L2 evict policy: 5 CTAs/SM (102 regs) keeps it spill-free;
// on 170 SMs every B<=8 grid still fits in one wave. StreamHints=false (all smaller GPUs) keeps 6 CTAs/SM.
template <bool UseXF16, bool StreamHints, bool PdlV2, bool HalfTile = false, bool Router = false>
__global__ void __launch_bounds__(Router ? 512 : 128, Router ? 1 : (StreamHints ? 5 : 6))
gemv_q6_tc_batch8_small_kernel(const uint8_t* __restrict__ blocks,
                               const float* __restrict__ r_scales,
                               const float* __restrict__ x,
                               const uint16_t* __restrict__ x_f16,
                               float* __restrict__ y,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    gemv_q6_tc_batch8_tile_body<UseXF16, StreamHints, PdlV2, HalfTile, Router>(
        blocks, r_scales, x, x_f16, y, blockIdx.x * (HalfTile ? 8u : 16u), batch, rows, cols, pol);
}

// =============================================================================
// Fused Multi-Projection GDN & QSA Decode Input GEMVs (-90 launches/round!)
// =============================================================================
// GDN: fuses gdn_qkv (Q6) + gdn_z (Q6) + gdn_in_a/b (BF16 tail CTAs, 4 rows/CTA = 1 warp/row, 0 barriers!)
template <bool UseXF16, bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, StreamHints ? 5 : 6)
gemv_q6_gdn_inputs_fused_kernel(const uint8_t* __restrict__ qkv_blocks,
                                const float* __restrict__ qkv_scales,
                                uint32_t qkv_rows,
                                uint32_t qkv_ctas,
                                const uint8_t* __restrict__ z_blocks,
                                const float* __restrict__ z_scales,
                                uint32_t z_rows,
                                uint32_t z_ctas,
                                const uint16_t* __restrict__ w_in_a,
                                const uint16_t* __restrict__ w_in_b,
                                uint32_t ab_rows,
                                uint32_t a_ctas,
                                const float* __restrict__ x,
                                const uint16_t* __restrict__ x_f16,
                                float* __restrict__ y_qkv,
                                float* __restrict__ y_z,
                                float* __restrict__ y_a,
                                float* __restrict__ y_b,
                                uint32_t batch,
                                uint32_t cols) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    const uint32_t q6_total_ctas = qkv_ctas + z_ctas;

    // Tail CTAs compute BF16 gdn_in_a and gdn_in_b (4 rows/CTA, 1 warp/row, ZERO barriers!).
    if (blockIdx.x >= q6_total_ctas) {
        const uint32_t tid = threadIdx.x;
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t ab_cta = blockIdx.x - q6_total_ctas;
        const bool is_b = (ab_cta >= a_ctas);
        const uint32_t local_cta = is_b ? (ab_cta - a_ctas) : ab_cta;
        const uint32_t row = local_cta * 4u + warp;
        const uint16_t* w_bf16 = is_b ? w_in_b : w_in_a;
        float* y_out = is_b ? y_b : y_a;
        const uint32_t nvec = cols >> 3;
        const uint32_t x_stride4 = cols >> 2;
        const bool row_ok = (row < ab_rows);
        const uint32_t row_s = row_ok ? row : (ab_rows - 1u);
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row_s) * cols);

        uint4 pre_wb = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (PdlV2) {
            if (row_ok && lane < nvec) {
                pre_wb = ld_w_u4<StreamHints>(w_vec + lane, pol);
            }
        }
        ::extensa::pdl_wait();
        if (!row_ok) {
            ::extensa::pdl_trigger();
            return;
        }
        const float4* x_base4 = reinterpret_cast<const float4*>(x);

        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t v = lane; v < nvec; v += 32u) {
            const uint4 wb = (PdlV2 && v == lane) ? pre_wb : ld_w_u4<StreamHints>(w_vec + v, pol);
            const float2 a0 = bf16x2_to_f32x2(wb.x);
            const float2 a1 = bf16x2_to_f32x2(wb.y);
            const float2 a2 = bf16x2_to_f32x2(wb.z);
            const float2 a3 = bf16x2_to_f32x2(wb.w);
            const uint32_t xoff = v * 2u;
#pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (b < batch) {
                    const float* xp = reinterpret_cast<const float*>(x_base4 + static_cast<size_t>(b) * x_stride4 + xoff);
                    const float4 x0 = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
                    const float4 x1 = PdlV2 ? ld_coherent_f4(xp + 4u) : *reinterpret_cast<const float4*>(xp + 4u);
                    float s = acc[b];
                    s = fmaf(a0.x, x0.x, s);
                    s = fmaf(a0.y, x0.y, s);
                    s = fmaf(a1.x, x0.z, s);
                    s = fmaf(a1.y, x0.w, s);
                    s = fmaf(a2.x, x1.x, s);
                    s = fmaf(a2.y, x1.y, s);
                    s = fmaf(a3.x, x1.z, s);
                    s = fmaf(a3.y, x1.w, s);
                    acc[b] = s;
                }
            }
        }
        ::extensa::pdl_trigger();
#pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            if (b < batch) {
                const float tot = warp_sum(acc[b]);
                if (lane == 0u) y_out[static_cast<size_t>(b) * ab_rows + row] = tot;
            }
        }
        return;
    }

    const bool is_z = (blockIdx.x >= qkv_ctas);
    gemv_q6_tc_batch8_tile_body<UseXF16, StreamHints, PdlV2>(
        is_z ? z_blocks : qkv_blocks,
        is_z ? z_scales : qkv_scales,
        x, x_f16,
        is_z ? y_z : y_qkv,
        (is_z ? (blockIdx.x - qkv_ctas) : blockIdx.x) * 16u,
        batch,
        is_z ? z_rows : qkv_rows,
        cols, pol);
}

// QSA: fuses qsa_q + qsa_k + qsa_v + idx_qk (all Q6_32) into 1 launch (-30 launches/round, eliminates 32/40-CTA tail waves!).
template <bool UseXF16, bool StreamHints, bool PdlV2>
__global__ void __launch_bounds__(128, StreamHints ? 5 : 6)
gemv_q6_qsa_inputs_fused_kernel(const uint8_t* __restrict__ q_blocks,
                                const float* __restrict__ q_scales,
                                uint32_t q_rows,
                                uint32_t c_q,
                                const uint8_t* __restrict__ k_blocks,
                                const float* __restrict__ k_scales,
                                uint32_t k_rows,
                                uint32_t c_qk,
                                const uint8_t* __restrict__ v_blocks,
                                const float* __restrict__ v_scales,
                                uint32_t v_rows,
                                uint32_t c_qkv,
                                const uint8_t* __restrict__ idx_blocks,
                                const float* __restrict__ idx_scales,
                                uint32_t idx_rows,
                                const float* __restrict__ x,
                                const uint16_t* __restrict__ x_f16,
                                float* __restrict__ y_q,
                                float* __restrict__ y_k,
                                float* __restrict__ y_v,
                                float* __restrict__ y_idx,
                                uint32_t batch,
                                uint32_t cols) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    const uint8_t* blocks;
    const float* r_scales;
    float* y;
    uint32_t rows;
    uint32_t row0;
    if (blockIdx.x < c_q) {
        blocks = q_blocks; r_scales = q_scales; y = y_q; rows = q_rows; row0 = blockIdx.x * 16u;
    } else if (blockIdx.x < c_qk) {
        blocks = k_blocks; r_scales = k_scales; y = y_k; rows = k_rows; row0 = (blockIdx.x - c_q) * 16u;
    } else if (blockIdx.x < c_qkv) {
        blocks = v_blocks; r_scales = v_scales; y = y_v; rows = v_rows; row0 = (blockIdx.x - c_qk) * 16u;
    } else {
        blocks = idx_blocks; r_scales = idx_scales; y = y_idx; rows = idx_rows; row0 = (blockIdx.x - c_qkv) * 16u;
    }
    gemv_q6_tc_batch8_tile_body<UseXF16, StreamHints, PdlV2>(
        blocks, r_scales, x, x_f16, y, row0, batch, rows, cols, pol);
}

// =============================================================================
// Large-Blackwell Dedicated B=1 Vector HFMA2 Kernels for GDN & QSA Inputs
// (4 rows/CTA, 1 warp/row, ZERO shared memory, ZERO barriers, ZERO idle MMA cols!)
// =============================================================================
template <bool UseXF16, bool PdlV2>
__device__ __forceinline__ void q6_b1_vec_row_body(const uint8_t* __restrict__ blocks,
                                                   const float* __restrict__ r_scales,
                                                   const float* __restrict__ x,
                                                   const uint16_t* __restrict__ x_f16,
                                                   float* __restrict__ y,
                                                   uint32_t row,
                                                   uint32_t rows,
                                                   uint32_t cols) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t p = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t nblk = cols >> 10;
    const bool row_ok = (row < rows);
    const uint32_t row_s = row_ok ? row : (rows - 1u);
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row_s) * nblk * 800ull);

    uint2 hi_cur = make_uint2(0u, 0u);
    uint32_t gs_cur = 0u;
    uint2 lo0_cur = make_uint2(0u, 0u);
    uint2 lo1_cur = make_uint2(0u, 0u);
    if (row_ok) {
        hi_cur = row_blks[0].hi_pair[lane];
        gs_cur = reinterpret_cast<const uint32_t*>(row_blks[0].gs)[p];
        lo0_cur = row_blks[0].lo[p * 8u + c];
        lo1_cur = row_blks[0].lo[p * 8u + 4u + c];
    }
    if constexpr (PdlV2) ::extensa::pdl_wait();
    if (!row_ok) {
        return;
    }

    const uint16_t* xf16_coh = PdlV2 ? pdl_coherent(x_f16) : x_f16;
    const float* x_coh = PdlV2 ? pdl_coherent(x) : x;

    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        uint2 hi_nxt = hi_cur;
        uint32_t gs_nxt = gs_cur;
        uint2 lo0_nxt = lo0_cur;
        uint2 lo1_nxt = lo1_cur;
        if (blk + 1u < nblk) {
            const Q6Block1024Pod* bp_n = row_blks + (blk + 1u);
            hi_nxt = bp_n->hi_pair[lane];
            gs_nxt = reinterpret_cast<const uint32_t*>(bp_n->gs)[p];
            lo0_nxt = bp_n->lo[p * 8u + c];
            lo1_nxt = bp_n->lo[p * 8u + 4u + c];
        }

        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_cur >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_cur >> ((2u + (c >> 1)) * 8u)) & 0xFFu));
        const uint32_t k0 = blk * 1024u + p * 128u + c * 16u;
        const uint32_t k1 = k0 + 64u;
        float d0, d1;
        if constexpr (UseXF16) {
            const uint4 e0 = PdlV2 ? ld_coherent_u4(xf16_coh + k0)      : *reinterpret_cast<const uint4*>(xf16_coh + k0);
            const uint4 e1 = PdlV2 ? ld_coherent_u4(xf16_coh + k0 + 8u) : *reinterpret_cast<const uint4*>(xf16_coh + k0 + 8u);
            d0 = q6_dot16_hfma2_xf16(lo0_cur, hi_cur.x, e0, e1);
            const uint4 o0 = PdlV2 ? ld_coherent_u4(xf16_coh + k1)      : *reinterpret_cast<const uint4*>(xf16_coh + k1);
            const uint4 o1 = PdlV2 ? ld_coherent_u4(xf16_coh + k1 + 8u) : *reinterpret_cast<const uint4*>(xf16_coh + k1 + 8u);
            d1 = q6_dot16_hfma2_xf16(lo1_cur, hi_cur.y, o0, o1);
        } else {
            const auto ldx = [&](uint32_t off) {
                return PdlV2 ? ld_coherent_f4(x_coh + off) : *reinterpret_cast<const float4*>(x_coh + off);
            };
            d0 = q6_dot16_hfma2_f32(lo0_cur, hi_cur.x, ldx(k0), ldx(k0 + 4u), ldx(k0 + 8u), ldx(k0 + 12u));
            d1 = q6_dot16_hfma2_f32(lo1_cur, hi_cur.y, ldx(k1), ldx(k1 + 4u), ldx(k1 + 8u), ldx(k1 + 12u));
        }
        acc = fmaf(d0, gs0, acc);
        acc = fmaf(d1, gs1, acc);

        hi_cur = hi_nxt;
        gs_cur = gs_nxt;
        lo0_cur = lo0_nxt;
        lo1_cur = lo1_nxt;
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * (128.0f * r_scales[row]);
}

template <bool UseXF16, bool PdlV2>
__global__ void __launch_bounds__(128, 8)
gemv_q6_gdn_inputs_fused_b1_kernel(const uint8_t* __restrict__ qkv_blocks,
                                   const float* __restrict__ qkv_scales,
                                   uint32_t qkv_rows,
                                   uint32_t qkv_ctas,
                                   const uint8_t* __restrict__ z_blocks,
                                   const float* __restrict__ z_scales,
                                   uint32_t z_rows,
                                   uint32_t z_ctas,
                                   const uint16_t* __restrict__ w_in_a,
                                   const uint16_t* __restrict__ w_in_b,
                                   uint32_t ab_rows,
                                   uint32_t a_ctas,
                                   const float* __restrict__ x,
                                   const uint16_t* __restrict__ x_f16,
                                   float* __restrict__ y_qkv,
                                   float* __restrict__ y_z,
                                   float* __restrict__ y_a,
                                   float* __restrict__ y_b,
                                   uint32_t cols) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t q6_total_ctas = qkv_ctas + z_ctas;
    if (blockIdx.x >= q6_total_ctas) {
        const uint32_t ab_cta = blockIdx.x - q6_total_ctas;
        const bool is_b = (ab_cta >= a_ctas);
        const uint32_t local_cta = is_b ? (ab_cta - a_ctas) : ab_cta;
        const uint32_t row = local_cta * 4u + warp;
        const uint16_t* w_bf16 = is_b ? w_in_b : w_in_a;
        float* y_out = is_b ? y_b : y_a;
        const uint32_t nvec = cols >> 3;
        const bool row_ok = (row < ab_rows);
        const uint32_t row_s = row_ok ? row : (ab_rows - 1u);
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row_s) * cols);

        uint4 pre_wb = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (PdlV2) {
            if (row_ok && lane < nvec) pre_wb = w_vec[lane];
            ::extensa::pdl_wait();
        }
        if (!row_ok) {
            return;
        }
        const float* x_coh = PdlV2 ? pdl_coherent(x) : x;
        float acc = 0.0f;
        for (uint32_t v = lane; v < nvec; v += 32u) {
            const uint4 wb = (PdlV2 && v == lane) ? pre_wb : w_vec[v];
            const float2 a0 = bf16x2_to_f32x2(wb.x);
            const float2 a1 = bf16x2_to_f32x2(wb.y);
            const float2 a2 = bf16x2_to_f32x2(wb.z);
            const float2 a3 = bf16x2_to_f32x2(wb.w);
            const float* xp = x_coh + static_cast<size_t>(v) * 8u;
            const float4 x0 = PdlV2 ? ld_coherent_f4(xp)      : *reinterpret_cast<const float4*>(xp);
            const float4 x1 = PdlV2 ? ld_coherent_f4(xp + 4u) : *reinterpret_cast<const float4*>(xp + 4u);
            acc = fmaf(a0.x, x0.x, acc);
            acc = fmaf(a0.y, x0.y, acc);
            acc = fmaf(a1.x, x0.z, acc);
            acc = fmaf(a1.y, x0.w, acc);
            acc = fmaf(a2.x, x1.x, acc);
            acc = fmaf(a2.y, x1.y, acc);
            acc = fmaf(a3.x, x1.z, acc);
            acc = fmaf(a3.y, x1.w, acc);
        }
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        const float tot = warp_sum(acc);
        if (lane == 0u) y_out[row] = tot;
        return;
    }

    const bool is_z = (blockIdx.x >= qkv_ctas);
    const uint32_t row = (is_z ? (blockIdx.x - qkv_ctas) : blockIdx.x) * 4u + warp;
    q6_b1_vec_row_body<UseXF16, PdlV2>(
        is_z ? z_blocks : qkv_blocks,
        is_z ? z_scales : qkv_scales,
        x, x_f16,
        is_z ? y_z : y_qkv,
        row,
        is_z ? z_rows : qkv_rows,
        cols);
}

template <bool UseXF16, bool PdlV2>
__global__ void __launch_bounds__(128, 8)
gemv_q6_qsa_inputs_fused_b1_kernel(const uint8_t* __restrict__ q_blocks,
                                   const float* __restrict__ q_scales,
                                   uint32_t q_rows,
                                   uint32_t c_q,
                                   const uint8_t* __restrict__ k_blocks,
                                   const float* __restrict__ k_scales,
                                   uint32_t k_rows,
                                   uint32_t c_qk,
                                   const uint8_t* __restrict__ v_blocks,
                                   const float* __restrict__ v_scales,
                                   uint32_t v_rows,
                                   uint32_t c_qkv,
                                   const uint8_t* __restrict__ idx_blocks,
                                   const float* __restrict__ idx_scales,
                                   uint32_t idx_rows,
                                   const float* __restrict__ x,
                                   const uint16_t* __restrict__ x_f16,
                                   float* __restrict__ y_q,
                                   float* __restrict__ y_k,
                                   float* __restrict__ y_v,
                                   float* __restrict__ y_idx,
                                   uint32_t cols) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint8_t* blocks;
    const float* r_scales;
    float* y;
    uint32_t rows;
    uint32_t row;
    if (blockIdx.x < c_q) {
        blocks = q_blocks; r_scales = q_scales; y = y_q; rows = q_rows; row = blockIdx.x * 4u + warp;
    } else if (blockIdx.x < c_qk) {
        blocks = k_blocks; r_scales = k_scales; y = y_k; rows = k_rows; row = (blockIdx.x - c_q) * 4u + warp;
    } else if (blockIdx.x < c_qkv) {
        blocks = v_blocks; r_scales = v_scales; y = y_v; rows = v_rows; row = (blockIdx.x - c_qk) * 4u + warp;
    } else {
        blocks = idx_blocks; r_scales = idx_scales; y = y_idx; rows = idx_rows; row = (blockIdx.x - c_qkv) * 4u + warp;
    }
    q6_b1_vec_row_body<UseXF16, PdlV2>(blocks, r_scales, x, x_f16, y, row, rows, cols);
}

// CUDA-Graph-safe indirect-row Q6Block1024 Blackwell FP16 TC GEMV (16 gathered rows/block, 4-warp Split-K).
// Reads *n_rows_dev at runtime so the grid is fixed to ceil(max_rows / 16) and unused tail blocks exit immediately.
__global__ void __launch_bounds__(128)
gemv_q6_tc_batch8_gather_kernel(const uint8_t* __restrict__ blocks,
                                const float* __restrict__ r_scales,
                                const int32_t* __restrict__ row_ids,
                                const uint32_t* __restrict__ n_rows_dev,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                uint32_t batch,
                                uint32_t max_rows,
                                uint32_t total_rows,
                                uint32_t cols) {
    ::extensa::pdl_wait();
    const uint32_t n_rows = min(max_rows, *n_rows_dev);
    const uint32_t row0 = blockIdx.x * 16u;
    if (row0 >= n_rows) {
        ::extensa::pdl_trigger();
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < n_rows);
    const bool r1_ok = (r1 < n_rows);
    const int32_t id0 = r0_ok ? row_ids[r0] : 0;
    const int32_t id1 = r1_ok ? row_ids[r1] : 0;
    const uint32_t r0_s = (id0 >= 0 && static_cast<uint32_t>(id0) < total_rows) ? static_cast<uint32_t>(id0) : 0u;
    const uint32_t r1_s = (id1 >= 0 && static_cast<uint32_t>(id1) < total_rows) ? static_cast<uint32_t>(id1) : 0u;

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        if (r0_ok) {
            const float sc0 = r_scales[r0_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
    ::extensa::pdl_trigger();
}

// =============================================================================
// Fused Q6_32 hc.down: four FP32 or eight FP16 slices share the same scratch budget.
// =============================================================================
static_assert(8u * 8u * 256u * sizeof(__half) == 32u * 1024u);

// F1 residual prologue helpers: rn[i] = fma(bo_i, wg, R_i) over 16 consecutive columns,
// where bo is block_out (ResMode 1) or routed + sigmoid(sg) * shared (ResMode 2).
// Sequential (non-unrolled) loads keep ptxas register pressure inside the <= 64 budget.
template <int ResMode, bool PdlV2>
__device__ __forceinline__ void hc_res_rn16(const float* __restrict__ R_ptr,
                                            const float* __restrict__ bo_ptr,
                                            const float* __restrict__ routed_ptr,
                                            const float* __restrict__ shared_ptr,
                                            float sg,
                                            float wg,
                                            float (&rn)[16]) {
    for (uint32_t i = 0; i < 4u; ++i) {
        const float4 rv = PdlV2 ? ld_coherent_f4(R_ptr + i * 4u)
                                : *reinterpret_cast<const float4*>(R_ptr + i * 4u);
        float4 bv;
        if constexpr (ResMode == 1) {
            bv = PdlV2 ? ld_coherent_f4(bo_ptr + i * 4u)
                       : *reinterpret_cast<const float4*>(bo_ptr + i * 4u);
        } else {
            const float4 r4 = PdlV2 ? ld_coherent_f4(routed_ptr + i * 4u)
                                    : *reinterpret_cast<const float4*>(routed_ptr + i * 4u);
            const float4 s4 = PdlV2 ? ld_coherent_f4(shared_ptr + i * 4u)
                                    : *reinterpret_cast<const float4*>(shared_ptr + i * 4u);
            bv = make_float4(r4.x + sg * s4.x, r4.y + sg * s4.y, r4.z + sg * s4.z, r4.w + sg * s4.w);
        }
        rn[i * 4 + 0] = fmaf(bv.x, wg, rv.x);
        rn[i * 4 + 1] = fmaf(bv.y, wg, rv.y);
        rn[i * 4 + 2] = fmaf(bv.z, wg, rv.z);
        rn[i * 4 + 3] = fmaf(bv.w, wg, rv.w);
    }
}

// F1: in-place xn[i] = rn[i] * inv_rms (* gamma[i] when gamma != nullptr), FP32.
__device__ __forceinline__ void hc_res_xn16(float (&rn)[16],
                                            float inv_rms,
                                            const float* __restrict__ gamma_ptr) {
    for (uint32_t i = 0; i < 16u; ++i) {
        float v = rn[i] * inv_rms;
        if (gamma_ptr != nullptr) v *= gamma_ptr[i];
        rn[i] = v;
    }
}

template <bool StreamHints, bool PdlV2, uint32_t SplitK = 4u, bool HalfTile = false, int ResMode = 0, bool InjectSplitB = false>
__global__ void __launch_bounds__(128)
hc_down_splitk_q6_tc_kernel(const uint8_t* __restrict__ blocks,
                            const float* __restrict__ r_scales,
                            const float* __restrict__ xn,
                            float* __restrict__ partial,
                            uint32_t batch,
                            const uint16_t* __restrict__ block_inject_bf16,
                            float* __restrict__ inject_out,
                            const float* __restrict__ R_in_dev,
                            float* __restrict__ R_out_dev,
                            const float* __restrict__ block_out_dev,
                            const float* __restrict__ inject_in_dev,
                            const float* __restrict__ gamma_dev,
                            float eps,
                            float* __restrict__ xn_out_dev,
                            const float* __restrict__ routed_dev,
                            const float* __restrict__ shared_dev,
                            const float* __restrict__ moe_gate_dev) {
    static_assert(ResMode == 0 || (!HalfTile && SplitK == 8u),
                  "ResMode != 0 requires the SplitK=8 full-tile path");
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;  // 8192 / 1024
    constexpr uint32_t kBlksPerSlice = kNblk / SplitK;
    constexpr uint32_t kTileRows = HalfTile ? 8u : 16u;
    constexpr uint32_t kRowTiles = kRows / kTileRows;
    constexpr uint32_t kQ6Ctas = kRowTiles * SplitK;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // F1 SMEM xn cache: batch == 1 uses the static 2 KB array; batch > 1 uses dynamic
    // SMEM (batch * 2 KB) handed out by the launcher. Only touched when ResMode != 0.
    __shared__ __half s_xn[1024];
    // B>1 stores uint4 into the dynamic xn cache: 16-byte alignment is required (the
    // declared __half type alone only guarantees 2 bytes).
    extern __shared__ __align__(16) __half s_xn_dyn[];
    __half* const smem_xn = (batch == 1u) ? s_xn : s_xn_dyn;
    // block_inject cross-warp reduction (tail CTAs); the Q6 residual prologue reuses
    // rows 0/1 as its double-buffered 4-float sum-of-squares reducer (mutually
    // exclusive CTAs, so zero extra SMEM).
    __shared__ float s_inj[8][4];

    // Fused tail blocks compute block_inject [4, 8192] BF16 dot xn [B, 8192].
    // InjectSplitB=true (large Blackwell B=2..8): 4*batch CTAs (1 CTA per (b, r), <= 160 total CTAs in 1 wave!),
    // vectorized uint4 BF16 loads (8 iters, step-0 preloaded before pdl_wait()) reading only 32 KB xn/CTA instead of 256 KB!
    if (blockIdx.x >= kQ6Ctas) {
        if constexpr (InjectSplitB) {
            static_assert(ResMode == 0, "InjectSplitB requires ResMode == 0");
            const uint32_t inj_idx = blockIdx.x - kQ6Ctas;
            const uint32_t b = inj_idx >> 2;
            const uint32_t r = inj_idx & 3u;
            const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
            const uint4 pre_wb = ld_w_u4<StreamHints>(wr + tid * 8u, pol);
            if constexpr (PdlV2) ::extensa::pdl_wait();
            const float* xn_b = (PdlV2 ? pdl_coherent(xn) : xn) + static_cast<size_t>(b) * kCols;
            float acc = 0.0f;
            for (uint32_t k = tid * 8u; k < kCols; k += 128u * 8u) {
                const uint4 wb = (k == tid * 8u) ? pre_wb : ld_w_u4<StreamHints>(wr + k, pol);
                const float2 w01 = bf16x2_to_f32x2(wb.x);
                const float2 w23 = bf16x2_to_f32x2(wb.y);
                const float2 w45 = bf16x2_to_f32x2(wb.z);
                const float2 w67 = bf16x2_to_f32x2(wb.w);
                const float4 xv0 = PdlV2 ? ld_coherent_f4(xn_b + k) : *reinterpret_cast<const float4*>(xn_b + k);
                const float4 xv1 = PdlV2 ? ld_coherent_f4(xn_b + k + 4u) : *reinterpret_cast<const float4*>(xn_b + k + 4u);
                acc = fmaf(w01.x, xv0.x, fmaf(w01.y, xv0.y, fmaf(w23.x, xv0.z, fmaf(w23.y, xv0.w, acc))));
                acc = fmaf(w45.x, xv1.x, fmaf(w45.y, xv1.y, fmaf(w67.x, xv1.z, fmaf(w67.y, xv1.w, acc))));
            }
            const float ws = warp_sum(acc);
            if (lane == 0u) s_inj[0][warp] = ws;
            __syncthreads();
            if (tid == 0u) {
                inject_out[static_cast<size_t>(b) * 4u + r] = (s_inj[0][0] + s_inj[0][1]) + (s_inj[0][2] + s_inj[0][3]);
            }
            if constexpr (PdlV2) ::extensa::pdl_trigger();
            return;
        }
        const uint32_t r = blockIdx.x - kQ6Ctas;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        uint2 pre_wb = make_uint2(0u, 0u);
        uint4 pre_wb0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pre_wb1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (PdlV2) {
            if constexpr (ResMode != 0) {
                // F1: preload the BF16 inject weights this thread consumes at chunk 0 in the
                // warp-specific d0 layout (wr + warp*2048 + lane*64) BEFORE pdl_wait().
                const uint4* wr4 = reinterpret_cast<const uint4*>(wr + warp * 2048u + lane * 64u);
                pre_wb0 = ld_w_u4<StreamHints>(wr4, pol);
                pre_wb1 = ld_w_u4<StreamHints>(wr4 + 1u, pol);
            } else {
                pre_wb = ld_w_u2<StreamHints>(wr + tid * 4u, pol);
            }
            ::extensa::pdl_wait();
        }
        if constexpr (ResMode != 0) {
            // F1: inject is gated by the NEW residual xn_new. Warp w owns stream w
            // ("directly" = warp-local inv_rms, zero barriers, zero atomics). Two
            // streaming passes over R_in/block_out (pass 1: sum-of-squares, pass 2:
            // xn_new chunk dot with the BF16 inject row) keep per-thread registers flat.
            for (uint32_t b = 0; b < batch; ++b) {
                const uint32_t w = warp;
                const float* Rb = R_in_dev + (static_cast<size_t>(b) * 4u + w) * 2048u;
                const float* bob = block_out_dev + static_cast<size_t>(b) * 2048u;
                const float* rtp = routed_dev + static_cast<size_t>(b) * 2048u;
                const float* shp = shared_dev + static_cast<size_t>(b) * 2048u;
                // inject/moe_gate are predecessor outputs: coherent loads under PdlV2.
                const float sg = (ResMode == 2)
                                     ? (1.0f / (1.0f + expf(-(PdlV2 ? ld_coherent_f32(pdl_coherent(moe_gate_dev + b))
                                                                     : moe_gate_dev[b]))))
                                     : 0.0f;
                const float inj = PdlV2 ? ld_coherent_f32(pdl_coherent(inject_in_dev + static_cast<size_t>(b) * 4u + w))
                                        : inject_in_dev[static_cast<size_t>(b) * 4u + w];
                const float wg = 2.0f / (1.0f + expf(-inj * 0.25f));
                float sum_sq = 0.0f;
                for (uint32_t chunk = 0; chunk < 4u; ++chunk) {
                    const uint32_t d0 = lane * 64u + chunk * 16u;
                    float rn[16];
                    hc_res_rn16<ResMode, PdlV2>(Rb + d0, bob + d0, rtp + d0, shp + d0, sg, wg, rn);
                    for (uint32_t i = 0; i < 16u; ++i) sum_sq = fmaf(rn[i], rn[i], sum_sq);
                }
                sum_sq = warp_sum(sum_sq);
                const float inv_rms = rsqrtf(sum_sq * (1.0f / 2048.0f) + eps);
                float acc = 0.0f;
                for (uint32_t chunk = 0; chunk < 4u; ++chunk) {
                    const uint32_t d0 = lane * 64u + chunk * 16u;
                    float rn[16];
                    hc_res_rn16<ResMode, PdlV2>(Rb + d0, bob + d0, rtp + d0, shp + d0, sg, wg, rn);
                    hc_res_xn16(rn, inv_rms, (gamma_dev != nullptr) ? gamma_dev + w * 2048u + d0 : nullptr);
                    const uint4* wb = reinterpret_cast<const uint4*>(wr + w * 2048u + d0);
                    uint4 w0, w1;
                    if (PdlV2 && chunk == 0u) {
                        // Consume the pre-wait BF16 preload; the inject row is b-independent,
                        // so every batch pass reuses it at chunk 0 (warp-specific d0 layout).
                        w0 = pre_wb0;
                        w1 = pre_wb1;
                    } else {
                        w0 = wb[0];
                        w1 = wb[1];
                    }
                    const float2 w01 = bf16x2_to_f32x2(w0.x);
                    const float2 w02 = bf16x2_to_f32x2(w0.y);
                    const float2 w03 = bf16x2_to_f32x2(w0.z);
                    const float2 w04 = bf16x2_to_f32x2(w0.w);
                    const float2 w11 = bf16x2_to_f32x2(w1.x);
                    const float2 w12 = bf16x2_to_f32x2(w1.y);
                    const float2 w13 = bf16x2_to_f32x2(w1.z);
                    const float2 w14 = bf16x2_to_f32x2(w1.w);
                    acc = fmaf(rn[0], w01.x, acc);
                    acc = fmaf(rn[1], w01.y, acc);
                    acc = fmaf(rn[2], w02.x, acc);
                    acc = fmaf(rn[3], w02.y, acc);
                    acc = fmaf(rn[4], w03.x, acc);
                    acc = fmaf(rn[5], w03.y, acc);
                    acc = fmaf(rn[6], w04.x, acc);
                    acc = fmaf(rn[7], w04.y, acc);
                    acc = fmaf(rn[8], w11.x, acc);
                    acc = fmaf(rn[9], w11.y, acc);
                    acc = fmaf(rn[10], w12.x, acc);
                    acc = fmaf(rn[11], w12.y, acc);
                    acc = fmaf(rn[12], w13.x, acc);
                    acc = fmaf(rn[13], w13.y, acc);
                    acc = fmaf(rn[14], w14.x, acc);
                    acc = fmaf(rn[15], w14.y, acc);
                }
                acc = warp_sum(acc);
                if (lane == 0u) s_inj[b][w] = acc;
            }
            __syncthreads();
            if (tid < batch) {
                inject_out[static_cast<size_t>(tid) * 4u + r] =
                    s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
            }
            if constexpr (PdlV2) ::extensa::pdl_trigger();
            return;
        }
        const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = (PdlV2 && k == tid * 4u) ? pre_wb : ld_w_u2<StreamHints>(wr + k, pol);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float* xp = xn_coh + static_cast<size_t>(b) * kCols + k;
                    const float4 xv = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        if constexpr (PdlV2) ::extensa::pdl_trigger();
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0) s_inj[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = (blockIdx.x % kRowTiles) * kTileRows;
    const uint32_t sk = blockIdx.x / kRowTiles;
    const uint32_t r0 = row0 + g;

    if constexpr (HalfTile) {
        // One row per lane group: a warp's whole K slice (kSteps x 3 uint2 + group scales = 32 regs)
        // is issued before pdl_wait(), so each warp pays a single GDDR7 round trip.
        constexpr uint32_t kSteps = kBlksPerSlice * 2u;
        const auto* blk_r = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0) * kNblk * 800ull);
        const uint32_t blk0 = sk * kBlksPerSlice;
        uint2 hi[kSteps], loa[kSteps], lob[kSteps], gsl[kBlksPerSlice];
#pragma unroll
        for (uint32_t bi = 0; bi < kBlksPerSlice; ++bi) {
            gsl[bi] = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(blk_r[blk0 + bi].gs) + c, pol);
        }
#pragma unroll
        for (uint32_t step = 0; step < kSteps; ++step) {
            const uint32_t p = warp + 4u * (step & 1u);
            const Q6Block1024Pod* bp = blk_r + blk0 + (step >> 1);
            hi[step] = ld_w_u2<StreamHints>(bp->hi_pair + p * 4u + c, pol);
            loa[step] = ld_w_u2<StreamHints>(bp->lo + p * 8u + c, pol);
            lob[step] = ld_w_u2<StreamHints>(bp->lo + p * 8u + 4u + c, pol);
        }
        if constexpr (PdlV2) ::extensa::pdl_wait();
        const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t step = 0; step < kSteps; ++step) {
            const uint32_t blk = blk0 + (step >> 1);
            const uint32_t p = warp + 4u * (step & 1u);
            const uint2 gs_lane = gsl[step >> 1];
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs_lane.y : gs_lane.x, src_lane);
#pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint32_t k0 = blk * 1024u + p * 128u + half * 64u;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) {
                    if constexpr (PdlV2) {
                        load_x_f16_16_clamped_coherent(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                    } else {
                        load_x_f16_16_clamped(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                    }
                }
                const uint32_t sh = (2u * half + (c >> 1)) * 8u;
                const __half2 sc = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs_p >> sh) & 0xFFu))));
                mma_q6_chunk8(d, half ? lob[step] : loa[step], half ? hi[step].y : hi[step].x, sc, xv0, xv1);
            }
        }

        if constexpr (PdlV2) ::extensa::pdl_trigger();

        __shared__ float s_red_h[4][8][8];
        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        s_red_h[warp][g][col0] = d[0];
        s_red_h[warp][g][col1] = d[1];
        __syncthreads();
        if (warp == 0) {
            const float sc0 = r_scales[r0];
            const size_t sk_base = static_cast<size_t>(sk) * batch * kRows;
            const auto store = [&](uint32_t b) {
                const size_t idx = sk_base + static_cast<size_t>(b) * kRows + r0;
                const float v = (s_red_h[0][g][b] + s_red_h[1][g][b] + s_red_h[2][g][b] + s_red_h[3][g][b]) * sc0;
                if constexpr (SplitK == 8u) reinterpret_cast<uint16_t*>(partial)[idx] = f32_to_f16_clamped(v);
                else partial[idx] = v;
            };
            if (col0 < batch) store(col0);
            if (col1 < batch) store(col1);
        }
        return;
    }

    const uint32_t r1 = row0 + g + 8u;

    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0) * kNblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1) * kNblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t blk0 = sk * kBlksPerSlice;

    // 2-stage register double buffer over the per-warp K steps: step = (bi, pi) walks
    // Q6Block1024 blk0+bi, 128-col chunk p = warp + 4*pi. Step s+1's weight loads are
    // issued before step s's MMAs so GDDR7 latency overlaps tensor-core work. Weights
    // are static, so step 0 (and its group scales) is issued before pdl_wait().
    constexpr uint32_t kSteps = kBlksPerSlice * 2u;
    struct HcDownStage { uint2 hi0, hi1, lo0a, lo1a, lo0b, lo1b; };
    const auto load_stage = [&](uint32_t step, HcDownStage& st) {
        const uint32_t p = warp + 4u * (step & 1u);
        const Q6Block1024Pod* bp0 = blk_r0 + blk0 + (step >> 1);
        const Q6Block1024Pod* bp1 = blk_r1 + blk0 + (step >> 1);
        st.hi0 = ld_w_u2<StreamHints>(bp0->hi_pair + p * 4u + c, pol);
        st.hi1 = ld_w_u2<StreamHints>(bp1->hi_pair + p * 4u + c, pol);
        st.lo0a = ld_w_u2<StreamHints>(bp0->lo + p * 8u + c, pol);
        st.lo1a = ld_w_u2<StreamHints>(bp1->lo + p * 8u + c, pol);
        st.lo0b = ld_w_u2<StreamHints>(bp0->lo + p * 8u + 4u + c, pol);
        st.lo1b = ld_w_u2<StreamHints>(bp1->lo + p * 8u + 4u + c, pol);
    };
    const auto load_gs = [&](uint32_t bi, uint2& g0, uint2& g1) {
        g0 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(blk_r0[blk0 + bi].gs) + c, pol);
        g1 = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(blk_r1[blk0 + bi].gs) + c, pol);
    };

    HcDownStage cur;
    HcDownStage pre1;
    uint2 gs0_lane, gs1_lane;
    // SplitK=8 (kSteps==2, ResMode==0, StreamHints): preload BOTH step 0 and step 1 (100% of this CTA's
    // 12.8 KB Q6Block1024Pod weights!) BEFORE pdl_wait() so all 1.64 MB fly in a single GDDR7 burst.
    constexpr bool kPreloadBoth = (SplitK == 8u && ResMode == 0 && StreamHints);
    load_stage(0u, cur);
    if constexpr (kPreloadBoth) {
        load_stage(1u, pre1);
    }
    load_gs(0u, gs0_lane, gs1_lane);
    if constexpr (PdlV2) ::extensa::pdl_wait();

    if constexpr (ResMode != 0) {
        // ---- F1: fused residual + per-stream RMSNorm prologue (zero atomics, zero races) ----
        // Each Q6 CTA owns 1024 cols = half of stream c = sk >> 1. All 4 warps cooperatively
        // stream the FULL 2048-col residual so every CTA derives inv_rms[b] itself; only the
        // designated writers (row_tile == 0, sk even) publish R_new / xn to global memory,
        // so hc_up reads xn_dev coherently after its own pdl_wait().
        const uint32_t c_res = sk >> 1;
        const uint32_t half = sk & 1u;
        const bool writer_cta = (row0 == 0u) && ((sk & 1u) == 0u);
        for (uint32_t b = 0; b < batch; ++b) {
            const uint32_t d0 = tid * 16u;
            const float* Rb = R_in_dev + (static_cast<size_t>(b) * 4u + c_res) * 2048u;
            const float* bob = block_out_dev + static_cast<size_t>(b) * 2048u;
            const float* rtp = routed_dev + static_cast<size_t>(b) * 2048u;
            const float* shp = shared_dev + static_cast<size_t>(b) * 2048u;
            // inject/moe_gate are predecessor outputs: coherent loads under PdlV2.
            const float sg = (ResMode == 2)
                                 ? (1.0f / (1.0f + expf(-(PdlV2 ? ld_coherent_f32(pdl_coherent(moe_gate_dev + b))
                                                                 : moe_gate_dev[b]))))
                                 : 0.0f;
            const float inj = PdlV2 ? ld_coherent_f32(pdl_coherent(inject_in_dev + static_cast<size_t>(b) * 4u + c_res))
                                    : inject_in_dev[static_cast<size_t>(b) * 4u + c_res];
            const float wg = 2.0f / (1.0f + expf(-inj * 0.25f));
            float rn[16];
            hc_res_rn16<ResMode, PdlV2>(Rb + d0, bob + d0, rtp + d0, shp + d0, sg, wg, rn);
            float sum_sq = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) sum_sq = fmaf(rn[i], rn[i], sum_sq);
            const float ss = warp_sum(sum_sq);
            if (lane == 0u) s_inj[b & 1u][warp] = ss;
            __syncthreads();
            const float total = s_inj[b & 1u][0] + s_inj[b & 1u][1] + s_inj[b & 1u][2] + s_inj[b & 1u][3];
            const float inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);
            if (writer_cta) {
                // Publish R_new before the in-place xn conversion below.
                float* Ro = R_out_dev + (static_cast<size_t>(b) * 4u + c_res) * 2048u;
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    reinterpret_cast<float4*>(Ro + d0)[i] =
                        make_float4(rn[i * 4], rn[i * 4 + 1], rn[i * 4 + 2], rn[i * 4 + 3]);
                }
            }
            hc_res_xn16(rn, inv_rms, (gamma_dev != nullptr) ? gamma_dev + c_res * 2048u + d0 : nullptr);
            if ((tid >> 6) == half) {
                // Own the CTA's 1024-col half: cache FP16 xn in SMEM for the MMA loop.
                const uint32_t loc = (tid & 63u) * 16u;
                __half hx[16];
#pragma unroll
                for (uint32_t i = 0; i < 16u; ++i) {
                    hx[i] = __float2half_rn(fminf(fmaxf(rn[i], -65504.0f), 65504.0f));
                }
                *reinterpret_cast<uint4*>(&smem_xn[b * 1024u + loc]) = *reinterpret_cast<const uint4*>(&hx[0]);
                *reinterpret_cast<uint4*>(&smem_xn[b * 1024u + loc + 8u]) = *reinterpret_cast<const uint4*>(&hx[8]);
            }
            if (writer_cta) {
                float* Xo = xn_out_dev + static_cast<size_t>(b) * 8192u + c_res * 2048u;
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    reinterpret_cast<float4*>(Xo + d0)[i] =
                        make_float4(rn[i * 4], rn[i * 4 + 1], rn[i * 4 + 2], rn[i * 4 + 3]);
                }
            }
        }
        __syncthreads();  // SMEM xn visible to the whole CTA before the MMA loop
    }

    const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

#pragma unroll
    for (uint32_t step = 0; step < kSteps; ++step) {
        const uint32_t blk = blk0 + (step >> 1);
        const uint32_t p = warp + 4u * (step & 1u);

        // Stage 2: issue the next step's weight loads before consuming the current ones.
        HcDownStage nxt = kPreloadBoth ? pre1 : cur;
        uint2 gs0_nxt = gs0_lane, gs1_nxt = gs1_lane;
        if constexpr (!kPreloadBoth) {
            if (step + 1u < kSteps) {
                load_stage(step + 1u, nxt);
                if (((step + 1u) & 1u) == 0u) load_gs((step + 1u) >> 1, gs0_nxt, gs1_nxt);
            }
        }

        const uint32_t src_lane = (g << 2) | (p >> 1);
        const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
        const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);

        // Even K=64 sub-tile: zero-smem direct L1 float4 -> clamped half2 -> TC MMA
        {
            const uint32_t k0 = blk * 1024u + p * 128u;
            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (g < batch) {
                if constexpr (ResMode != 0) {
                    const uint4* sx4 = reinterpret_cast<const uint4*>(
                        smem_xn + static_cast<size_t>(g) * 1024u + (k0 - blk0 * 1024u) + c * 16u);
                    xv0 = sx4[0];
                    xv1 = sx4[1];
                } else if constexpr (PdlV2) {
                    load_x_f16_16_clamped_coherent(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                } else {
                    load_x_f16_16_clamped(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                }
            }
            const uint32_t sh = (c >> 1) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_chunk16(d, cur.lo0a, cur.hi0.x, sc0, cur.lo1a, cur.hi1.x, sc1, xv0, xv1);
        }
        // Odd K=64 sub-tile
        {
            const uint32_t k0 = blk * 1024u + p * 128u + 64u;
            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (g < batch) {
                if constexpr (ResMode != 0) {
                    const uint4* sx4 = reinterpret_cast<const uint4*>(
                        smem_xn + static_cast<size_t>(g) * 1024u + (k0 - blk0 * 1024u) + c * 16u);
                    xv0 = sx4[0];
                    xv1 = sx4[1];
                } else if constexpr (PdlV2) {
                    load_x_f16_16_clamped_coherent(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                } else {
                    load_x_f16_16_clamped(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                }
            }
            const uint32_t sh = (2u + (c >> 1)) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_chunk16(d, cur.lo0b, cur.hi0.y, sc0, cur.lo1b, cur.hi1.y, sc1, xv0, xv1);
        }

        cur = nxt;
        gs0_lane = gs0_nxt;
        gs1_lane = gs1_nxt;
    }

    if constexpr (PdlV2) ::extensa::pdl_trigger();

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    // Coalesced 4-warp epilogue: 128 threads = 8 batch x 16 contiguous rows (32B/64B sector coalesced!).
    const uint32_t eb = tid >> 4;
    const uint32_t er = tid & 15u;
    if (eb < batch) {
        const size_t idx = static_cast<size_t>(sk) * batch * kRows + static_cast<size_t>(eb) * kRows + row0 + er;
        const float v = (s_red[0][er][eb] + s_red[1][er][eb] + s_red[2][er][eb] + s_red[3][er][eb]) * r_scales[row0 + er];
        if constexpr (SplitK == 8u) reinterpret_cast<uint16_t*>(partial)[idx] = f32_to_f16_clamped(v);
        else partial[idx] = v;
    }
}

// =============================================================================
// F3: Forward-fused GDN output RMSNorm * sigmoid(z) + gdn_out Q6 GEMV (B == 1).
// cols = 4096 = 4 x Q6Block1024 aligns exactly with 8 GDN value heads (8 x 128)
// per K-block: each CTA (4 rows, 1 warp/row) normalizes its 4 blocks into a 4 KB
// SMEM staging buffer (2 heads/warp, segmented 16-lane inv_rms) and runs the exact
// gemv_q6_warp dot product from SMEM. NEVER cross-CTA atomics (Dead End #22).
// =============================================================================

// Exact gemv_q6_warp 4-nibble dot fragment (retained for reference; B=1 kernels now use q6_dot16_h2_f32).
[[maybe_unused]] __device__ __forceinline__ float q6_warp_dot4(uint32_t lo_w, uint32_t hi_w, uint32_t j0,
                                                               uint32_t hi_base, float4 xv) {
    const float q0 = static_cast<float>(static_cast<int>(((lo_w >> (j0 * 4u)) & 0xFu) | (((hi_w >> (hi_base + j0 * 2u)) & 3u) << 4)) - 32);
    const float q1 = static_cast<float>(static_cast<int>(((lo_w >> (16u + j0 * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + j0 * 2u)) & 3u) << 4)) - 32);
    const float q2 = static_cast<float>(static_cast<int>(((lo_w >> ((j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
    const float q3 = static_cast<float>(static_cast<int>(((lo_w >> (16u + (j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
    return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
}

// Large-Blackwell B=1 SplitK=8 hc.down Q6_32 + fused block_inject:
// 4 rows/CTA (1 warp/row, 1 Q6Block1024Pod/warp) -> 64 row-tiles x 8 K-splits = 512 CTAs (+4 inject = 516 CTAs,
// 3.04 CTAs/SM on 170 SMs vs 132 CTAs in the 16-row MMA kernel). Zero SMEM and zero __syncthreads() on Q6 CTAs;
// all Q6 weights preloaded with evict_first before pdl_wait() so xn (32 KB) and partial (4 KB) stay L2-hot.
// Emits the exact same partial[8, 1, 256] FP16 layout consumed by hc_up_mix_fp8_b1_kernel<8>.
template <bool StreamHints, bool PdlV2, uint32_t SplitK = 8u>
__global__ void __launch_bounds__(128)
hc_down_splitk_q6_b1_kernel(const uint8_t* __restrict__ blocks,
                            const float* __restrict__ r_scales,
                            const float* __restrict__ xn,
                            float* __restrict__ partial,
                            const uint16_t* __restrict__ block_inject_bf16,
                            float* __restrict__ inject_out) {
    static_assert(SplitK == 8u, "hc_down_splitk_q6_b1_kernel requires SplitK=8");
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;
    constexpr uint32_t kRowsPerCta = 4u;
    constexpr uint32_t kRowTiles = kRows / kRowsPerCta;  // 64
    constexpr uint32_t kQ6Ctas = kRowTiles * SplitK;     // 512

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    if (blockIdx.x >= kQ6Ctas) {
        const uint32_t r = blockIdx.x - kQ6Ctas;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        const uint4 pre_wb = ld_w_u4<StreamHints>(wr + tid * 8u, pol);
        if constexpr (PdlV2) ::extensa::pdl_wait();
        const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;
        float acc = 0.0f;
        for (uint32_t k = tid * 8u; k < kCols; k += 128u * 8u) {
            const uint4 wb = (k == tid * 8u) ? pre_wb : ld_w_u4<StreamHints>(wr + k, pol);
            const float2 w01 = bf16x2_to_f32x2(wb.x);
            const float2 w23 = bf16x2_to_f32x2(wb.y);
            const float2 w45 = bf16x2_to_f32x2(wb.z);
            const float2 w67 = bf16x2_to_f32x2(wb.w);
            const float4 xv0 = PdlV2 ? ld_coherent_f4(xn_coh + k) : *reinterpret_cast<const float4*>(xn_coh + k);
            const float4 xv1 = PdlV2 ? ld_coherent_f4(xn_coh + k + 4u) : *reinterpret_cast<const float4*>(xn_coh + k + 4u);
            acc = fmaf(w01.x, xv0.x, fmaf(w01.y, xv0.y, fmaf(w23.x, xv0.z, fmaf(w23.y, xv0.w, acc))));
            acc = fmaf(w45.x, xv1.x, fmaf(w45.y, xv1.y, fmaf(w67.x, xv1.z, fmaf(w67.y, xv1.w, acc))));
        }
        __shared__ float s_inj_b1[4];
        const float ws = warp_sum(acc);
        if (lane == 0u) s_inj_b1[warp] = ws;
        __syncthreads();
        if (tid == 0u) {
            inject_out[r] = (s_inj_b1[0] + s_inj_b1[1]) + (s_inj_b1[2] + s_inj_b1[3]);
        }
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        return;
    }

    const uint32_t row = (blockIdx.x % kRowTiles) * kRowsPerCta + warp;
    const uint32_t sk = blockIdx.x / kRowTiles;
    const uint32_t p = lane >> 2;  // 0..7
    const uint32_t c = lane & 3u;  // 0..3
    const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + (static_cast<size_t>(row) * kNblk + sk) * 800ull);

    // Preload the entire Q6Block1024Pod (800 B/warp) and row scale before pdl_wait().
    const uint2 hi01 = ld_w_u2<StreamHints>(bp->hi_pair + lane, pol);
    const uint32_t gs_w = ld_w_u32<StreamHints>(reinterpret_cast<const uint32_t*>(bp->gs) + p, pol);
    const uint2 lo0 = ld_w_u2<StreamHints>(bp->lo + p * 8u + c, pol);
    const uint2 lo1 = ld_w_u2<StreamHints>(bp->lo + p * 8u + 4u + c, pol);
    const float r_sc = r_scales[row];

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;
    auto ld_f4 = [&](uint32_t off) -> float4 {
        return PdlV2 ? ld_coherent_f4(xn_coh + off) : *reinterpret_cast<const float4*>(xn_coh + off);
    };

    const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
    const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));

    const uint32_t xf0 = sk * 1024u + p * 128u + c * 16u;
    const float d0 = q6_dot16_h2_f32(lo0, hi01.x,
                                     ld_f4(xf0 + 0u), ld_f4(xf0 + 4u),
                                     ld_f4(xf0 + 8u), ld_f4(xf0 + 12u));

    const uint32_t xf1 = xf0 + 64u;
    const float d1 = q6_dot16_h2_f32(lo1, hi01.y,
                                     ld_f4(xf1 + 0u), ld_f4(xf1 + 4u),
                                     ld_f4(xf1 + 8u), ld_f4(xf1 + 12u));

    float acc = warp_sum(fmaf(d0, gs0, d1 * gs1));
    if (lane == 0u) {
        reinterpret_cast<uint16_t*>(partial)[static_cast<size_t>(sk) * kRows + row] = f32_to_f16_clamped(acc * r_sc);
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// F3: normalize one 1024-col K-block (8 heads, 2 per warp) into s_x. a_ptr/z_ptr are
// already offset to this block; zv0/zv1 carry the preloaded or freshly loaded z.
__device__ __forceinline__ void gdn_b1_norm_blk(const float* __restrict__ a_ptr,
                                                const float4 zv0,
                                                const float4 zv1,
                                                const float4 ga,
                                                const float4 gb,
                                                float4* __restrict__ s_x4,
                                                uint32_t warp,
                                                uint32_t lane,
                                                float eps) {
    const float4 a0 = ld_coherent_f4(a_ptr);
    const float4 a1 = ld_coherent_f4(a_ptr + 4u);
    float ss = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w +
               a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
    // Segmented 16-lane reduction: lanes 0..15 -> head 2*warp, lanes 16..31 -> head 2*warp+1.
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float4 o0, o1;
    o0.x = a0.x * inv_rms * ga.x * (1.0f / (1.0f + expf(-zv0.x)));
    o0.y = a0.y * inv_rms * ga.y * (1.0f / (1.0f + expf(-zv0.y)));
    o0.z = a0.z * inv_rms * ga.z * (1.0f / (1.0f + expf(-zv0.z)));
    o0.w = a0.w * inv_rms * ga.w * (1.0f / (1.0f + expf(-zv0.w)));
    o1.x = a1.x * inv_rms * gb.x * (1.0f / (1.0f + expf(-zv1.x)));
    o1.y = a1.y * inv_rms * gb.y * (1.0f / (1.0f + expf(-zv1.y)));
    o1.z = a1.z * inv_rms * gb.z * (1.0f / (1.0f + expf(-zv1.z)));
    o1.w = a1.w * inv_rms * gb.w * (1.0f / (1.0f + expf(-zv1.w)));
    s_x4[warp * 64u + lane * 2u] = o0;
    s_x4[warp * 64u + lane * 2u + 1u] = o1;
}

// F3: exact Q6 dot product for one K-block reading activations from s_x (0-ULP bit-exact vector h2 path).
__device__ __forceinline__ float gdn_b1_dot_blk(uint2 hi01,
                                                uint32_t gs_w,
                                                uint2 lo0,
                                                uint2 lo1,
                                                const float4* __restrict__ s_x4,
                                                uint32_t p,
                                                uint32_t c,
                                                float acc) {
    const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
    const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));
    const uint32_t sx0 = p * 32u + c * 4u;
    const float d0 = q6_dot16_h2_f32(lo0, hi01.x, s_x4[sx0 + 0u], s_x4[sx0 + 1u], s_x4[sx0 + 2u], s_x4[sx0 + 3u]);
    acc = fmaf(d0, gs0, acc);
    const float d1 = q6_dot16_h2_f32(lo1, hi01.y, s_x4[sx0 + 16u], s_x4[sx0 + 17u], s_x4[sx0 + 18u], s_x4[sx0 + 19u]);
    return fmaf(d1, gs1, acc);
}

// Shared B=1 4-stream HC post-residual + next-layer per-stream RMSNorm epilogue for 4-rows/CTA Q6 GEMVs
// (gdn_out and qsa_o: 512 CTAs x 128 threads across 170 SMs; eliminates 40x 4-CTA gr_post_residual_rmsnorm).
// Self-resetting retirement barrier (retire_ctr == 0 on entry and exit; CUDA-graph-replay safe).
template <bool PdlV2>
__device__ __forceinline__ void q6_b1_post_residual_rmsnorm_epilogue(float bo_val,
                                                                     float* __restrict__ R,
                                                                     const float* __restrict__ inject,
                                                                     const float* __restrict__ next_gamma,
                                                                     float* __restrict__ xn_out,
                                                                     float* __restrict__ tile_ss,
                                                                     uint32_t* __restrict__ retire_ctr,
                                                                     uint32_t rows,
                                                                     float eps,
                                                                     bool early_trigger) {
    constexpr uint32_t kHc = 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ float s_bo[4];
    __shared__ float s_inj_w[kHc];
    __shared__ float s_inv_rms[kHc];
    __shared__ uint32_t s_is_last;

    if (lane == 0u) s_bo[warp] = bo_val;
    if (tid < kHc) {
        const float raw_inj = PdlV2 ? ld_coherent_f32(inject + tid) : inject[tid];
        s_inj_w[tid] = 2.0f / (1.0f + expf(-(raw_inj * 0.25f)));
    }
    __syncthreads();

    if (warp == 0u) {
        float sq = 0.0f;
        if (lane < 16u) {
            const uint32_t c = lane >> 2;
            const uint32_t r = lane & 3u;
            const uint32_t row_r = blockIdx.x * 4u + r;
            if (row_r < rows) {
                const size_t r_idx = static_cast<size_t>(c) * rows + row_r;
                const float rv = fmaf(s_bo[r], s_inj_w[c], R[r_idx]);
                R[r_idx] = rv;
                sq = rv * rv;
            }
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        if (lane < 16u && (lane & 3u) == 0u) {
            tile_ss[static_cast<size_t>(lane >> 2) * gridDim.x + blockIdx.x] = sq;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(retire_ctr, 1u);
        const uint32_t is_last = (old == gridDim.x - 1u) ? 1u : 0u;
        s_is_last = is_last;
        if (is_last != 0u) {
            __threadfence();
            atomicExch(retire_ctr, 0u);
        }
    }
    __syncthreads();
    if (s_is_last == 0u) return;

    if constexpr (PdlV2) {
        if (early_trigger) ::extensa::pdl_trigger();
    }

    const uint32_t num_tiles = gridDim.x;
    const float inv_rows = 1.0f / static_cast<float>(rows);
    {
        float sum = 0.0f;
        const float* ss_row = tile_ss + static_cast<size_t>(warp) * num_tiles;
        for (uint32_t ti = lane; ti < num_tiles; ti += 32u) {
            sum += __ldcg(ss_row + ti);
        }
        sum = warp_sum(sum);
        if (lane == 0u) s_inv_rms[warp] = rsqrtf(sum * inv_rows + eps);
    }
    __syncthreads();

    const uint32_t n_f4 = rows >> 2;
    const auto* r_f4 = reinterpret_cast<const float4*>(R);
    auto* xn_f4 = reinterpret_cast<float4*>(xn_out);
    for (uint32_t c = 0u; c < kHc; ++c) {
        const auto* g_f4 = reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(c) * rows);
        const float sc = s_inv_rms[c];
        const size_t base4 = static_cast<size_t>(c) * n_f4;
        for (uint32_t d4 = tid; d4 < n_f4; d4 += 128u) {
            const float4 g4 = g_f4[d4];
            const float4 rv = __ldcg(r_f4 + base4 + d4);
            xn_f4[base4 + d4] =
                make_float4(rv.x * sc * g4.x, rv.y * sc * g4.y, rv.z * sc * g4.z, rv.w * sc * g4.w);
        }
    }

    if constexpr (PdlV2) {
        if (!early_trigger) ::extensa::pdl_trigger();
    }
}

__global__ void __launch_bounds__(128, 6)
gemv_q6_gdn_out_norm_gate_b1_kernel(const uint8_t* __restrict__ blocks,
                                    const float* __restrict__ r_scales,
                                    const float* __restrict__ attn,
                                    const float* __restrict__ z,
                                    const float* __restrict__ gamma,
                                    float* __restrict__ y,
                                    uint32_t rows,
                                    uint32_t cols,
                                    float eps) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t nblk = cols >> 10;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);

    const uint32_t p = lane >> 2;
    const uint32_t c = lane & 3u;
    const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
    const float4 ga = gamma4[(tid & 15u) * 2u];
    const float4 gb = gamma4[(tid & 15u) * 2u + 1u];
    const float4* z4 = reinterpret_cast<const float4*>(z);
    const float4 z0a = z4[tid * 2u];
    const float4 z0b = z4[tid * 2u + 1u];
    uint2 hi_cur = row_blks[0].hi_pair[lane];
    uint32_t gs_cur = reinterpret_cast<const uint32_t*>(row_blks[0].gs)[p];
    uint2 lo0_cur = row_blks[0].lo[p * 8u + c];
    uint2 lo1_cur = row_blks[0].lo[p * 8u + 4u + c];

    ::extensa::pdl_wait();
    const float* attn_coh = pdl_coherent(attn);
    const float* z_coh = pdl_coherent(z);

    alignas(16) __shared__ float s_x[1024];
    float4* s_x4 = reinterpret_cast<float4*>(s_x);

    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const uint32_t base = blk * 1024u + warp * 256u + lane * 8u;
        const float4 zv0 = (blk == 0u) ? z0a : ld_coherent_f4(z_coh + base);
        const float4 zv1 = (blk == 0u) ? z0b : ld_coherent_f4(z_coh + base + 4u);
        gdn_b1_norm_blk(attn_coh + base, zv0, zv1, ga, gb, s_x4, warp, lane, eps);
        __syncthreads();
        uint2 hi_nxt = hi_cur;
        uint32_t gs_nxt = gs_cur;
        uint2 lo0_nxt = lo0_cur;
        uint2 lo1_nxt = lo1_cur;
        if (blk + 1u < nblk) {
            const Q6Block1024Pod* bp_n = row_blks + (blk + 1u);
            hi_nxt = bp_n->hi_pair[lane];
            gs_nxt = reinterpret_cast<const uint32_t*>(bp_n->gs)[p];
            lo0_nxt = bp_n->lo[p * 8u + c];
            lo1_nxt = bp_n->lo[p * 8u + 4u + c];
        }
        acc = gdn_b1_dot_blk(hi_cur, gs_cur, lo0_cur, lo1_cur, s_x4, p, c, acc);
        hi_cur = hi_nxt;
        gs_cur = gs_nxt;
        lo0_cur = lo0_nxt;
        lo1_cur = lo1_nxt;
        if (blk + 1u < nblk) __syncthreads();
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * r_scales[row];
    ::extensa::pdl_trigger();
}

template <bool PdlV2>
__global__ void __launch_bounds__(128, 6)
gemv_q6_gdn_out_norm_gate_res_b1_kernel(const uint8_t* __restrict__ blocks,
                                        const float* __restrict__ r_scales,
                                        const float* __restrict__ attn,
                                        const float* __restrict__ z,
                                        const float* __restrict__ gdn_gamma,
                                        float* __restrict__ R,
                                        const float* __restrict__ inject,
                                        const float* __restrict__ next_gamma,
                                        float* __restrict__ xn_out,
                                        float* __restrict__ tile_ss,
                                        uint32_t* __restrict__ retire_ctr,
                                        uint32_t rows,
                                        uint32_t cols,
                                        float eps,
                                        bool early_trigger) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t nblk = cols >> 10;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);

    const uint32_t p = lane >> 2;
    const uint32_t c = lane & 3u;
    const float4* gamma4 = reinterpret_cast<const float4*>(gdn_gamma);
    const float4 ga = gamma4[(tid & 15u) * 2u];
    const float4 gb = gamma4[(tid & 15u) * 2u + 1u];
    const float4* z4 = reinterpret_cast<const float4*>(z);
    const float4 z0a = z4[tid * 2u];
    const float4 z0b = z4[tid * 2u + 1u];
    uint2 hi_cur = row_blks[0].hi_pair[lane];
    uint32_t gs_cur = reinterpret_cast<const uint32_t*>(row_blks[0].gs)[p];
    uint2 lo0_cur = row_blks[0].lo[p * 8u + c];
    uint2 lo1_cur = row_blks[0].lo[p * 8u + 4u + c];

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* attn_coh = PdlV2 ? pdl_coherent(attn) : attn;
    const float* z_coh = PdlV2 ? pdl_coherent(z) : z;

    alignas(16) __shared__ float s_x[1024];
    float4* s_x4 = reinterpret_cast<float4*>(s_x);

    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const uint32_t base = blk * 1024u + warp * 256u + lane * 8u;
        const float4 zv0 = (blk == 0u) ? z0a : (PdlV2 ? ld_coherent_f4(z_coh + base) : *reinterpret_cast<const float4*>(z_coh + base));
        const float4 zv1 = (blk == 0u) ? z0b : (PdlV2 ? ld_coherent_f4(z_coh + base + 4u) : *reinterpret_cast<const float4*>(z_coh + base + 4u));
        gdn_b1_norm_blk(attn_coh + base, zv0, zv1, ga, gb, s_x4, warp, lane, eps);
        __syncthreads();
        uint2 hi_nxt = hi_cur;
        uint32_t gs_nxt = gs_cur;
        uint2 lo0_nxt = lo0_cur;
        uint2 lo1_nxt = lo1_cur;
        if (blk + 1u < nblk) {
            const Q6Block1024Pod* bp_n = row_blks + (blk + 1u);
            hi_nxt = bp_n->hi_pair[lane];
            gs_nxt = reinterpret_cast<const uint32_t*>(bp_n->gs)[p];
            lo0_nxt = bp_n->lo[p * 8u + c];
            lo1_nxt = bp_n->lo[p * 8u + 4u + c];
        }
        acc = gdn_b1_dot_blk(hi_cur, gs_cur, lo0_cur, lo1_cur, s_x4, p, c, acc);
        hi_cur = hi_nxt;
        gs_cur = gs_nxt;
        lo0_cur = lo0_nxt;
        lo1_cur = lo1_nxt;
        if (blk + 1u < nblk) __syncthreads();
    }
    acc = warp_sum(acc);
    const float bo_val = (lane == 0u) ? (acc * r_scales[row]) : 0.0f;
    q6_b1_post_residual_rmsnorm_epilogue<PdlV2>(
        bo_val, R, inject, next_gamma, xn_out, tile_ss, retire_ctr, rows, eps, early_trigger);
}

template <bool PdlV2>
__global__ void __launch_bounds__(128, 6)
gemv_q6_post_residual_rmsnorm_b1_kernel(const uint8_t* __restrict__ blocks,
                                        const float* __restrict__ r_scales,
                                        const float* __restrict__ x,
                                        float* __restrict__ R,
                                        const float* __restrict__ inject,
                                        const float* __restrict__ next_gamma,
                                        float* __restrict__ xn_out,
                                        float* __restrict__ tile_ss,
                                        uint32_t* __restrict__ retire_ctr,
                                        uint32_t rows,
                                        uint32_t cols,
                                        float eps,
                                        bool early_trigger) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t nblk = cols >> 10;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);

    const uint32_t p = lane >> 2;
    const uint32_t c = lane & 3u;
    uint2 hi_cur = row_blks[0].hi_pair[lane];
    uint32_t gs_cur = reinterpret_cast<const uint32_t*>(row_blks[0].gs)[p];
    uint2 lo0_cur = row_blks[0].lo[p * 8u + c];
    uint2 lo1_cur = row_blks[0].lo[p * 8u + 4u + c];
    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* x_coh = PdlV2 ? pdl_coherent(x) : x;
    const auto ldx = [&](uint32_t off) {
        return PdlV2 ? ld_coherent_f4(x_coh + off) : *reinterpret_cast<const float4*>(x_coh + off);
    };

    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        uint2 hi_nxt = hi_cur;
        uint32_t gs_nxt = gs_cur;
        uint2 lo0_nxt = lo0_cur;
        uint2 lo1_nxt = lo1_cur;
        if (blk + 1u < nblk) {
            const Q6Block1024Pod* bp_n = row_blks + (blk + 1u);
            hi_nxt = bp_n->hi_pair[lane];
            gs_nxt = reinterpret_cast<const uint32_t*>(bp_n->gs)[p];
            lo0_nxt = bp_n->lo[p * 8u + c];
            lo1_nxt = bp_n->lo[p * 8u + 4u + c];
        }
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_cur >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_cur >> ((2u + (c >> 1)) * 8u)) & 0xFFu));
        const uint32_t k0 = blk * 1024u + p * 128u + c * 16u;
        const float d0 = q6_dot16_h2_f32(lo0_cur, hi_cur.x, ldx(k0), ldx(k0 + 4u), ldx(k0 + 8u), ldx(k0 + 12u));
        acc = fmaf(d0, gs0, acc);
        const uint32_t k1 = k0 + 64u;
        const float d1 = q6_dot16_h2_f32(lo1_cur, hi_cur.y, ldx(k1), ldx(k1 + 4u), ldx(k1 + 8u), ldx(k1 + 12u));
        acc = fmaf(d1, gs1, acc);
        hi_cur = hi_nxt;
        gs_cur = gs_nxt;
        lo0_cur = lo0_nxt;
        lo1_cur = lo1_nxt;
    }
    acc = warp_sum(acc);
    const float bo_val = (lane == 0u) ? (acc * r_scales[row]) : 0.0f;
    q6_b1_post_residual_rmsnorm_epilogue<PdlV2>(
        bo_val, R, inject, next_gamma, xn_out, tile_ss, retire_ctr, rows, eps, early_trigger);
}

// PDL-v2 variant of gemv_q6_warp_kernel: preloads the blk=0 constant weights before
// griddepcontrol.wait and triggers after the y[row] store (10x qsa_o at B == 1).
__global__ void gemv_q6_warp_pdl_kernel(const uint8_t* __restrict__ blocks,
                                        const float* __restrict__ r_scales,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        uint32_t rows,
                                        uint32_t cols) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const bool row_ok = (row < rows);
    const uint32_t lane = threadIdx.x;
    const uint32_t nblk = cols >> 10;
    const uint32_t row_s = row_ok ? row : (rows - 1u);
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row_s) * nblk * 800ull);

    const uint32_t p = lane >> 2;  // 0..7
    const uint32_t c = lane & 3u;  // 0..3
    uint2 hi01 = make_uint2(0u, 0u);
    uint32_t gs_w = 0u;
    uint2 lo0 = make_uint2(0u, 0u);
    uint2 lo1 = make_uint2(0u, 0u);
    if (row_ok) {
        hi01 = row_blks[0].hi_pair[lane];
        gs_w = reinterpret_cast<const uint32_t*>(row_blks[0].gs)[p];
        lo0 = row_blks[0].lo[p * 8u + c];
        lo1 = row_blks[0].lo[p * 8u + 4u + c];
    }
    ::extensa::pdl_wait();
    if (!row_ok) return;
    // x is written by the immediately preceding grid: pdl_coherent + ld_coherent_f4 keep
    // the loads coherent and stop ptxas hoisting them above griddepcontrol.wait (file
    // convention; the legacy gemv_q6_warp_kernel has no wait and keeps plain loads).
    const float4* x4 = reinterpret_cast<const float4*>(pdl_coherent(x));
    const auto ldx = [&](uint32_t i) { return ld_coherent_f4(reinterpret_cast<const float*>(x4 + i)); };

    auto dot4 = [](uint32_t lo_w, uint32_t hi_w, uint32_t j0, uint32_t hi_base, float4 xv) -> float {
        const float q0 = static_cast<float>(static_cast<int>(((lo_w >> (j0 * 4u)) & 0xFu) | (((hi_w >> (hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q1 = static_cast<float>(static_cast<int>(((lo_w >> (16u + j0 * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q2 = static_cast<float>(static_cast<int>(((lo_w >> ((j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        const float q3 = static_cast<float>(static_cast<int>(((lo_w >> (16u + (j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
    };

    float acc = 0.0f;
    {
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));
        const uint32_t xb0 = (0u * 64u + p * 8u + c) * 4u;
        float d0 = dot4(lo0.x, hi01.x, 0u, 0u, ldx(xb0 + 0u)) + dot4(lo0.x, hi01.x, 2u, 0u, ldx(xb0 + 1u)) +
                   dot4(lo0.y, hi01.x, 0u, 8u, ldx(xb0 + 2u)) + dot4(lo0.y, hi01.x, 2u, 8u, ldx(xb0 + 3u));
        acc = fmaf(d0, gs0, acc);
        const uint32_t xb1 = xb0 + 16u;
        float d1 = dot4(lo1.x, hi01.y, 0u, 0u, ldx(xb1 + 0u)) + dot4(lo1.x, hi01.y, 2u, 0u, ldx(xb1 + 1u)) +
                   dot4(lo1.y, hi01.y, 0u, 8u, ldx(xb1 + 2u)) + dot4(lo1.y, hi01.y, 2u, 8u, ldx(xb1 + 3u));
        acc = fmaf(d1, gs1, acc);
    }
    for (uint32_t blk = 1; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp = row_blks + blk;
        const uint2 hi_cur = bp->hi_pair[lane];
        const uint32_t gs_cur = reinterpret_cast<const uint32_t*>(bp->gs)[p];
        const uint2 lo0_cur = bp->lo[p * 8u + c];
        const uint2 lo1_cur = bp->lo[p * 8u + 4u + c];
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_cur >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_cur >> ((2u + (c >> 1)) * 8u)) & 0xFFu));
        const uint32_t xb0 = (blk * 64u + p * 8u + c) * 4u;
        float d0 = dot4(lo0_cur.x, hi_cur.x, 0u, 0u, ldx(xb0 + 0u)) + dot4(lo0_cur.x, hi_cur.x, 2u, 0u, ldx(xb0 + 1u)) +
                   dot4(lo0_cur.y, hi_cur.x, 0u, 8u, ldx(xb0 + 2u)) + dot4(lo0_cur.y, hi_cur.x, 2u, 8u, ldx(xb0 + 3u));
        acc = fmaf(d0, gs0, acc);
        const uint32_t xb1 = xb0 + 16u;
        float d1 = dot4(lo1_cur.x, hi_cur.y, 0u, 0u, ldx(xb1 + 0u)) + dot4(lo1_cur.x, hi_cur.y, 2u, 0u, ldx(xb1 + 1u)) +
                   dot4(lo1_cur.y, hi_cur.y, 0u, 8u, ldx(xb1 + 2u)) + dot4(lo1_cur.y, hi_cur.y, 2u, 8u, ldx(xb1 + 3u));
        acc = fmaf(d1, gs1, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * r_scales[row];
    ::extensa::pdl_trigger();
}

// Upgraded large-Blackwell B=1 warp kernel: eliminates all scalar I2F via 2x LOP3 + HADD2 -> HADD2.F32 -> FFMA,
// adds __launch_bounds__(128, 6) and 2-stage blk weight prefetch. 0-ULP bit-exact to gemv_q6_warp_kernel.
template <bool PdlV2>
__global__ void __launch_bounds__(128, 6)
gemv_q6_warp_pdl_vec_kernel(const uint8_t* __restrict__ blocks,
                            const float* __restrict__ r_scales,
                            const float* __restrict__ x,
                            float* __restrict__ y,
                            uint32_t rows,
                            uint32_t cols) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const bool row_ok = (row < rows);
    const uint32_t lane = threadIdx.x;
    const uint32_t nblk = cols >> 10;
    const uint32_t row_s = row_ok ? row : (rows - 1u);
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row_s) * nblk * 800ull);

    const uint32_t p = lane >> 2;
    const uint32_t c = lane & 3u;
    uint2 hi_cur = make_uint2(0u, 0u);
    uint32_t gs_cur = 0u;
    uint2 lo0_cur = make_uint2(0u, 0u);
    uint2 lo1_cur = make_uint2(0u, 0u);
    if (row_ok) {
        hi_cur = row_blks[0].hi_pair[lane];
        gs_cur = reinterpret_cast<const uint32_t*>(row_blks[0].gs)[p];
        lo0_cur = row_blks[0].lo[p * 8u + c];
        lo1_cur = row_blks[0].lo[p * 8u + 4u + c];
    }
    if constexpr (PdlV2) ::extensa::pdl_wait();
    if (!row_ok) return;
    const float* x_coh = PdlV2 ? pdl_coherent(x) : x;
    const auto ldx = [&](uint32_t off) {
        return PdlV2 ? ld_coherent_f4(x_coh + off) : *reinterpret_cast<const float4*>(x_coh + off);
    };

    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        uint2 hi_nxt = hi_cur;
        uint32_t gs_nxt = gs_cur;
        uint2 lo0_nxt = lo0_cur;
        uint2 lo1_nxt = lo1_cur;
        if (blk + 1u < nblk) {
            const Q6Block1024Pod* bp_n = row_blks + (blk + 1u);
            hi_nxt = bp_n->hi_pair[lane];
            gs_nxt = reinterpret_cast<const uint32_t*>(bp_n->gs)[p];
            lo0_nxt = bp_n->lo[p * 8u + c];
            lo1_nxt = bp_n->lo[p * 8u + 4u + c];
        }
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_cur >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_cur >> ((2u + (c >> 1)) * 8u)) & 0xFFu));
        const uint32_t k0 = blk * 1024u + p * 128u + c * 16u;
        const float d0 = q6_dot16_h2_f32(lo0_cur, hi_cur.x, ldx(k0), ldx(k0 + 4u), ldx(k0 + 8u), ldx(k0 + 12u));
        acc = fmaf(d0, gs0, acc);
        const uint32_t k1 = k0 + 64u;
        const float d1 = q6_dot16_h2_f32(lo1_cur, hi_cur.y, ldx(k1), ldx(k1 + 4u), ldx(k1 + 8u), ldx(k1 + 12u));
        acc = fmaf(d1, gs1, acc);
        hi_cur = hi_nxt;
        gs_cur = gs_nxt;
        lo0_cur = lo0_nxt;
        lo1_cur = lo1_nxt;
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * r_scales[row];
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// =============================================================================
// F6-PLE1: heterogeneous PDL-v2 Q6 GEMV fusing ple_dequant_fp8 (2 KB raw FP8
// PLE embedding dequantized in-SMEM to FP32 with the exact ple_dequant_fp8
// math) + ple_key_proj [8192, 2048] + ple_val_proj [2048, 2048] (3 -> 1 launch).
// =============================================================================
__global__ void __launch_bounds__(128)
gemv_q6_ple_key_val_fused_kernel(const uint8_t* __restrict__ key_blocks,
                                 const float* __restrict__ key_scales,
                                 uint32_t key_rows,
                                 const uint8_t* __restrict__ val_blocks,
                                 const float* __restrict__ val_scales,
                                 uint32_t val_rows,
                                 const uint8_t* __restrict__ ple_fp8,
                                 float weight_scale,
                                 float* __restrict__ key_out,
                                 float* __restrict__ val_out,
                                 uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nblk = cols >> 10;
    const uint32_t key_ctas = key_rows >> 2;
    const bool is_key = (blockIdx.x < key_ctas);
    const uint32_t row = is_key ? (blockIdx.x * 4u + warp)
                                : ((blockIdx.x - key_ctas) * 4u + warp);
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        (is_key ? key_blocks : val_blocks) + static_cast<size_t>(row) * nblk * 800ull);

    // Preload this warp's row blk=0 weights before griddepcontrol.wait.
    const uint32_t p = lane >> 2;
    const uint32_t c = lane & 3u;
    uint2 hi01 = row_blks[0].hi_pair[lane];
    uint32_t gs_w = reinterpret_cast<const uint32_t*>(row_blks[0].gs)[p];
    uint2 lo0 = row_blks[0].lo[p * 8u + c];
    uint2 lo1 = row_blks[0].lo[p * 8u + 4u + c];

    ::extensa::pdl_wait();
    // Wave 5B review 9c: ple_fp8 can be produced by a predecessor kernel on the same stream
    // (the unfused path runs ple_dequant_fp8 before the projections), so the raw FP8 row is
    // read through the PDL-coherent pointer; a plain load would risk a stale L2 view.
    const uint8_t* ple_coh = pdl_coherent(ple_fp8);

    // In-SMEM dequant: 2 KB raw FP8 -> FP32 [2048] (exact ple_dequant_fp8 math).
    alignas(16) __shared__ float s_emb[2048];
    {
        const uint4 rv = *reinterpret_cast<const uint4*>(ple_coh + tid * 16u);
        const uint8_t* rb = reinterpret_cast<const uint8_t*>(&rv);
        float4* se4 = reinterpret_cast<float4*>(s_emb + tid * 16u);
        se4[0] = make_float4(fp8_e4m3_to_f32(rb[0]) * weight_scale, fp8_e4m3_to_f32(rb[1]) * weight_scale,
                             fp8_e4m3_to_f32(rb[2]) * weight_scale, fp8_e4m3_to_f32(rb[3]) * weight_scale);
        se4[1] = make_float4(fp8_e4m3_to_f32(rb[4]) * weight_scale, fp8_e4m3_to_f32(rb[5]) * weight_scale,
                             fp8_e4m3_to_f32(rb[6]) * weight_scale, fp8_e4m3_to_f32(rb[7]) * weight_scale);
        se4[2] = make_float4(fp8_e4m3_to_f32(rb[8]) * weight_scale, fp8_e4m3_to_f32(rb[9]) * weight_scale,
                             fp8_e4m3_to_f32(rb[10]) * weight_scale, fp8_e4m3_to_f32(rb[11]) * weight_scale);
        se4[3] = make_float4(fp8_e4m3_to_f32(rb[12]) * weight_scale, fp8_e4m3_to_f32(rb[13]) * weight_scale,
                             fp8_e4m3_to_f32(rb[14]) * weight_scale, fp8_e4m3_to_f32(rb[15]) * weight_scale);
    }
    __syncthreads();

    const float4* x4 = reinterpret_cast<const float4*>(s_emb);

    float acc = 0.0f;
    {
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));
        const uint32_t xb0 = (0u * 64u + p * 8u + c) * 4u;
        const float d0 = q6_dot16_h2_f32(lo0, hi01.x, x4[xb0 + 0u], x4[xb0 + 1u], x4[xb0 + 2u], x4[xb0 + 3u]);
        acc = fmaf(d0, gs0, acc);
        const uint32_t xb1 = xb0 + 16u;
        const float d1 = q6_dot16_h2_f32(lo1, hi01.y, x4[xb1 + 0u], x4[xb1 + 1u], x4[xb1 + 2u], x4[xb1 + 3u]);
        acc = fmaf(d1, gs1, acc);
    }
    for (uint32_t blk = 1; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp = row_blks + blk;
        const uint2 hi_cur = bp->hi_pair[lane];
        const uint32_t gs_cur = reinterpret_cast<const uint32_t*>(bp->gs)[p];
        const uint2 lo0_cur = bp->lo[p * 8u + c];
        const uint2 lo1_cur = bp->lo[p * 8u + 4u + c];
        const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_cur >> ((c >> 1) * 8u)) & 0xFFu));
        const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_cur >> ((2u + (c >> 1)) * 8u)) & 0xFFu));
        const uint32_t xb0 = (blk * 64u + p * 8u + c) * 4u;
        const float d0 = q6_dot16_h2_f32(lo0_cur, hi_cur.x, x4[xb0 + 0u], x4[xb0 + 1u], x4[xb0 + 2u], x4[xb0 + 3u]);
        acc = fmaf(d0, gs0, acc);
        const uint32_t xb1 = xb0 + 16u;
        const float d1 = q6_dot16_h2_f32(lo1_cur, hi_cur.y, x4[xb1 + 0u], x4[xb1 + 1u], x4[xb1 + 2u], x4[xb1 + 3u]);
        acc = fmaf(d1, gs1, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        if (is_key) key_out[row] = acc * key_scales[row];
        else val_out[row] = acc * val_scales[row];
    }
    ::extensa::pdl_trigger();
}

// 4-SHFL branchless 4x4 word transpose across 4 contiguous lanes (c = 0..3):
// Turns one coalesced 16B uint4 load of 64 consecutive FP8 weights across lanes c=0..3
// into two exact m16n8k32 A-operand halves: (o0, o1) for k=0..31 and (o2, o3) for k=32..63!
[[maybe_unused]] __device__ __forceinline__ void transpose_4x4_u32_c4(uint4 w, uint32_t c,
                                                     uint32_t& o0, uint32_t& o1,
                                                     uint32_t& o2, uint32_t& o3) {
    constexpr uint32_t mask = 0xffffffffu;
    const uint32_t s0 = __shfl_xor_sync(mask, (c & 1u) ? w.x : w.y, 1);
    const uint32_t s1 = __shfl_xor_sync(mask, (c & 1u) ? w.z : w.w, 1);
    const uint32_t p0 = (c & 1u) ? s0 : w.x;
    const uint32_t p1 = (c & 1u) ? w.y : s0;
    const uint32_t p2 = (c & 1u) ? s1 : w.z;
    const uint32_t p3 = (c & 1u) ? w.w : s1;
    const uint32_t q0 = __shfl_xor_sync(mask, (c & 2u) ? p0 : p2, 2);
    const uint32_t q1 = __shfl_xor_sync(mask, (c & 2u) ? p1 : p3, 2);
    o0 = (c & 2u) ? q0 : p0;
    o1 = (c & 2u) ? q1 : p1;
    o2 = (c & 2u) ? p2 : q0;
    o3 = (c & 2u) ? p3 : q1;
}


// One or two full 16-dim tiles (or one 8-dim HalfTile) per CTA: hc.up + silu(x/4) + pre_gated_mix.
// OneTile=true, HalfTile=true (large Blackwell B=2..8): one 8-dim tile per CTA (256 CTAs over 170 SMs,
// half the weight register footprint, evict_first streaming hints on weights).
template <bool StreamHints, bool PdlV2, bool OneTile, uint32_t SplitK = 4u, bool HalfTile = false>
__global__ void __launch_bounds__(128)
hc_up_silu_mix_fp8_tc_kernel(const uint8_t* __restrict__ up_data,
                                 const float* __restrict__ up_scales,
                                 const float* __restrict__ partial,
                                 const float* __restrict__ xn,
                                 float* __restrict__ mixed,
                                 uint16_t* __restrict__ mixed_f16,
                                 uint32_t batch,
                                 uint32_t early_trigger) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 = HC stream c
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // 2-stage register double buffer over tiles: a tile's weight rows per lane group are issued
    // one stage ahead. Weights are static, so the first tile is issued before pdl_wait() and
    // the Split-K reduce, and tile t+1 before tile t's MMAs. A compile-time trip count
    // eliminates the second register stage on OneTile grids.
    constexpr uint32_t kTiles = OneTile ? 1u : 2u;
    constexpr uint32_t kTileRows = HalfTile ? 8u : 16u;
    const uint32_t t_beg = blockIdx.x * kTiles;
    const uint32_t t_end = t_beg + kTiles;
    struct HcUpStage { uint4 w0[4], w1[4]; };
    const auto load_tile = [&](uint32_t tile_idx, HcUpStage& st) {
        const uint32_t r0 = warp * kHidden + tile_idx * kTileRows + g;
        const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo + c * 16u;
        const uint8_t* w_r1 = w_r0 + 8u * kLo;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            st.w0[i] = ld_w_u4<StreamHints>(w_r0 + i * 64u, pol);
            if constexpr (HalfTile) {
                st.w1[i] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                st.w1[i] = ld_w_u4<StreamHints>(w_r1 + i * 64u, pol);
            }
        }
    };
    HcUpStage cur;
    load_tile(t_beg, cur);

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* partial_coh = PdlV2 ? pdl_coherent(partial) : partial;
    const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

    // Reduce four channels per lane in FP32 before rounding SiLU to half.
    alignas(16) __shared__ uint16_t s_lo[8][264];
    auto silu_clamped = [](float sum) -> float {
        const float v = sum * 0.25f;
        const float y = v / (1.0f + __expf(-v));
        return fminf(fmaxf(y, -65504.0f), 65504.0f);
    };
#pragma unroll
    for (uint32_t idx = tid; idx < 8u * (kLo >> 2); idx += 128u) {
        const uint32_t b = idx >> 6;
        const uint32_t k4 = (idx & 63u) << 2;
        if (b < batch) {
            const auto load = [&](uint32_t sk) {
                const uint32_t off = (sk * batch + b) * kLo + k4;
                if constexpr (SplitK == 8u) {
                    const auto* p = reinterpret_cast<const uint64_t*>(partial_coh) + off / 4u;
                    const uint64_t bits = PdlV2 ? ld_coherent_u64(p) : *p;
                    const auto* h = reinterpret_cast<const __half*>(&bits);
                    return make_float4(__half2float(h[0]), __half2float(h[1]), __half2float(h[2]), __half2float(h[3]));
                } else {
                    return PdlV2 ? ld_coherent_f4(partial_coh + off) : *reinterpret_cast<const float4*>(partial_coh + off);
                }
            };
            const auto add = [](float4 a, float4 v) {
                return make_float4(a.x + v.x, a.y + v.y, a.z + v.z, a.w + v.w);
            };
            float4 sum;
            if constexpr (SplitK == 8u) {
                sum = add(add(add(load(0), load(1)), add(load(2), load(3))),
                          add(add(load(4), load(5)), add(load(6), load(7))));
            } else {
                sum = add(add(add(load(0), load(1)), load(2)), load(3));
            }
            const __half2 h01 = __floats2half2_rn(silu_clamped(sum.x), silu_clamped(sum.y));
            const __half2 h23 = __floats2half2_rn(silu_clamped(sum.z), silu_clamped(sum.w));
            *reinterpret_cast<uint2*>(&s_lo[b][k4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        } else {
            *reinterpret_cast<uint2*>(&s_lo[b][k4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    __shared__ float s_mix[4][kTileRows][9];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };

    // 2. Process one or two consecutive 16-row tiles per CTA.
    for (uint32_t tile_idx = t_beg; tile_idx < t_end; ++tile_idx) {
        const uint32_t d_tile = tile_idx * kTileRows;
        const uint32_t d0 = d_tile + g;
        const uint32_t d1 = d_tile + g + 8u;
        const uint32_t r0 = warp * kHidden + d0;
        const uint32_t r1 = warp * kHidden + d1;

        // Stage 2: issue the next tile's weight loads before consuming the current tile.
        HcUpStage nxt = cur;
        if (tile_idx + 1u < t_end) load_tile(tile_idx + 1u, nxt);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k0 = 0; k0 < kLo; k0 += 64u) {
            const uint4 w0 = cur.w0[k0 >> 6];
            const uint4 w1 = cur.w1[k0 >> 6];
            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo[g][k0 + c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
                HalfTile ? 0u : fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
                xv1.z, xv1.w);
        }

        if constexpr (HalfTile) {
            (void) d1;
            (void) r1;
            const float sc0 = up_scales[r0];
            if (col0 < batch) {
                const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
                const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
                s_mix[warp][g][col0] = x0 * sig(d[0] * sc0);
            }
            if (col1 < batch) {
                const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
                const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
                s_mix[warp][g][col1] = x0 * sig(d[1] * sc0);
            }
            __syncthreads();
            if constexpr (PdlV2) {
                if (early_trigger != 0u && tile_idx + 1u == t_end) ::extensa::pdl_trigger();
            }
            if (warp == 0) {
                if (col0 < batch) {
                    const float m0 = 0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
                    mixed[static_cast<size_t>(col0) * kHidden + d0] = m0;
                    if (mixed_f16 != nullptr) mixed_f16[static_cast<size_t>(col0) * kHidden + d0] = f32_to_f16_clamped(m0);
                }
                if (col1 < batch) {
                    const float m0 = 0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
                    mixed[static_cast<size_t>(col1) * kHidden + d0] = m0;
                    if (mixed_f16 != nullptr) mixed_f16[static_cast<size_t>(col1) * kHidden + d0] = f32_to_f16_clamped(m0);
                }
            }
        } else {
            const float sc0 = up_scales[r0];
            const float sc1 = up_scales[r1];
            if (col0 < batch) {
                const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
                const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
                const float x1 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d1]) : xn_coh[xbase + d1];
                s_mix[warp][g][col0] = x0 * sig(d[0] * sc0);
                s_mix[warp][g + 8u][col0] = x1 * sig(d[2] * sc1);
            }
            if (col1 < batch) {
                const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
                const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
                const float x1 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d1]) : xn_coh[xbase + d1];
                s_mix[warp][g][col1] = x0 * sig(d[1] * sc0);
                s_mix[warp][g + 8u][col1] = x1 * sig(d[3] * sc1);
            }
            __syncthreads();

            // P1: early trigger before the final global store epilogue (EXTENSA_PDL_EARLY_TRIGGER,
            // default on). The dependent grid's pdl_wait() still blocks until this grid fully
            // completes, so the epilogue stores stay race-free; only launch latency is hidden.
            if constexpr (PdlV2) {
                if (early_trigger != 0u && tile_idx + 1u == t_end) ::extensa::pdl_trigger();
            }

            // Coalesced 4-warp epilogue: 128 threads = 8 batch x 16 contiguous dims (64B FP32 / 32B FP16 sector stores!).
            const uint32_t eb = tid >> 4;
            const uint32_t er = tid & 15u;
            if (eb < batch) {
                const float m = 0.25f * (s_mix[0][er][eb] + s_mix[1][er][eb] + s_mix[2][er][eb] + s_mix[3][er][eb]);
                const size_t dst = static_cast<size_t>(eb) * kHidden + d_tile + er;
                mixed[dst] = m;
                if (mixed_f16 != nullptr) mixed_f16[dst] = f32_to_f16_clamped(m);
            }
        }
        if (tile_idx + 1u < t_end) __syncthreads();
        cur = nxt;
    }
    if constexpr (PdlV2) {
        if (early_trigger == 0u) ::extensa::pdl_trigger();
    }
}


// Large-Blackwell B=1 hc.up + silu(x/4) + pre_gated_mix (replaces the 128-CTA m16n8k16 tile kernel, which
// wastes 7 of 8 MMA N columns at batch 1). DimsPerCta=4 launches 512 CTAs (3.01 CTAs/SM on 170 SMs, eliminating
// the 256-CTA 2x wave imbalance), 8 lanes/dim (2 x uint4 weights per lane -> half the weight registers) with
// StreamHints=true (evict_first) so partial (4 KB) and xn (32 KB) stay L2-hot.
// Same math as hc_up_silu_mix_fp8_tc_kernel at batch 1: Split-K partial reduce in the same order, SiLU rounded to
// FP16, exact FP8 x FP16 products accumulated in FP32, identical sigmoid / 0.25-mix epilogue and FP16 emission.
template <uint32_t SplitK, uint32_t DimsPerCta = 4u, bool StreamHints = true>
__global__ void __launch_bounds__(128)
hc_up_mix_fp8_b1_kernel(const uint8_t* __restrict__ up_data,
                        const float* __restrict__ up_scales,
                        const float* __restrict__ partial,
                        const float* __restrict__ xn,
                        float* __restrict__ mixed,
                        uint16_t* __restrict__ mixed_f16) {
    static_assert(SplitK == 4u || SplitK == 8u);
    static_assert(DimsPerCta == 4u || DimsPerCta == 8u);
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kDimsPerCta = DimsPerCta;
    constexpr uint32_t kLanesPerDim = 32u / kDimsPerCta;
    constexpr uint32_t kVecsPerLane = (kLo / 16u) / kLanesPerDim;
    constexpr uint32_t kStrideBytes = kLanesPerDim * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;  // HC stream
    const uint32_t lane = tid & 31u;
    const uint32_t dl = lane / kLanesPerDim;
    const uint32_t c = lane & (kLanesPerDim - 1u);
    const uint32_t d = blockIdx.x * kDimsPerCta + dl;
    const uint32_t r = warp * kHidden + d;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // Constant weights + row scale before pdl_wait(): kVecsPerLane x 16 B per lane (evict_first).
    const uint8_t* wr = up_data + static_cast<size_t>(r) * kLo + c * 16u;
    uint4 wv[kVecsPerLane];
#pragma unroll
    for (uint32_t i = 0; i < kVecsPerLane; ++i) wv[i] = ld_w_u4<StreamHints>(wr + i * kStrideBytes, pol);
    const float sc = up_scales[r];

    ::extensa::pdl_wait();
    const float* partial_coh = pdl_coherent(partial);
    const float* xn_coh = pdl_coherent(xn);

    __shared__ __align__(16) __half2 s_lo_h2[kLo >> 1];
    __shared__ float s_max_w[2];
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    if (tid < (kLo >> 2)) {
        const uint32_t k4 = tid << 2;
        const auto load = [&](uint32_t sk) {
            const uint32_t off = sk * kLo + k4;
            if constexpr (SplitK == 8u) {
                const uint64_t bits = ld_coherent_u64(reinterpret_cast<const uint64_t*>(partial_coh) + off / 4u);
                const auto* h = reinterpret_cast<const __half*>(&bits);
                return make_float4(__half2float(h[0]), __half2float(h[1]), __half2float(h[2]), __half2float(h[3]));
            } else {
                return ld_coherent_f4(partial_coh + off);
            }
        };
        const auto add = [](float4 a, float4 v) { return make_float4(a.x + v.x, a.y + v.y, a.z + v.z, a.w + v.w); };
        float4 sum;
        if constexpr (SplitK == 8u) {
            sum = add(add(add(load(0), load(1)), add(load(2), load(3))),
                      add(add(load(4), load(5)), add(load(6), load(7))));
        } else {
            sum = add(add(add(load(0), load(1)), load(2)), load(3));
        }
        auto silu_clamped = [](float s) -> float {
            const float v = s * 0.25f;
            const float y = v / (1.0f + __expf(-v));
            return fminf(fmaxf(y, -65504.0f), 65504.0f);
        };
        y0 = silu_clamped(sum.x);
        y1 = silu_clamped(sum.y);
        y2 = silu_clamped(sum.z);
        y3 = silu_clamped(sum.w);
        float m = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0u) s_max_w[warp] = m;
    }
    __syncthreads();
    // Bound |x_h| <= 32.0 so 4-term FP16 HFMA2 with |w_fp8| <= 448 (4 * 448 * 32 = 57344 < 65504) never overflows.
    const float max_abs = fmaxf(s_max_w[0], s_max_w[1]);
    const float lo_scale = (max_abs > 32.0f) ? (max_abs * (1.0f / 32.0f)) : 1.0f;
    if (tid < (kLo >> 2)) {
        const uint32_t h_idx = tid << 1;
        const float inv_s = (lo_scale > 1.0f) ? (1.0f / lo_scale) : 1.0f;
        s_lo_h2[h_idx + 0u] = __floats2half2_rn(y0 * inv_s, y1 * inv_s);
        s_lo_h2[h_idx + 1u] = __floats2half2_rn(y2 * inv_s, y3 * inv_s);
    }
    __syncthreads();

    float acc = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    auto h2_from_u32 = [](uint32_t u) -> __half2 { return *reinterpret_cast<const __half2*>(&u); };
    auto fp8_lo_h2 = [&](uint32_t w) -> __half2 {
        return h2_from_u32(fp8x2_to_f16x2_u32(static_cast<uint16_t>(w & 0xFFFFu)));
    };
    auto fp8_hi_h2 = [&](uint32_t w) -> __half2 {
        return h2_from_u32(fp8x2_to_f16x2_u32(static_cast<uint16_t>(w >> 16)));
    };
#pragma unroll
    for (uint32_t i = 0; i < kVecsPerLane; ++i) {
        const uint32_t h_off = (c * 16u + i * kStrideBytes) >> 1;
        const uint4 sx0 = *reinterpret_cast<const uint4*>(s_lo_h2 + h_off);
        const uint4 sx1 = *reinterpret_cast<const uint4*>(s_lo_h2 + h_off + 4u);
        __half2 a0 = __hmul2(fp8_lo_h2(wv[i].x), h2_from_u32(sx0.x));
        a0 = __hfma2(fp8_hi_h2(wv[i].x), h2_from_u32(sx0.y), a0);
        a0 = __hfma2(fp8_lo_h2(wv[i].y), h2_from_u32(sx0.z), a0);
        a0 = __hfma2(fp8_hi_h2(wv[i].y), h2_from_u32(sx0.w), a0);
        __half2 a1 = __hmul2(fp8_lo_h2(wv[i].z), h2_from_u32(sx1.x));
        a1 = __hfma2(fp8_hi_h2(wv[i].z), h2_from_u32(sx1.y), a1);
        a1 = __hfma2(fp8_lo_h2(wv[i].w), h2_from_u32(sx1.z), a1);
        a1 = __hfma2(fp8_hi_h2(wv[i].w), h2_from_u32(sx1.w), a1);
        const float2 f0 = __half22float2(a0);
        const float2 f1 = __half22float2(a1);
        acc += (f0.x + f0.y) + (f1.x + f1.y);
    }
#else
#pragma unroll
    for (uint32_t i = 0; i < kVecsPerLane; ++i) {
        const uint32_t words[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
        const __half2* sxh = s_lo_h2 + ((c * 16u + i * kStrideBytes) >> 1);
#pragma unroll
        for (uint32_t wi = 0; wi < 4u; ++wi) {
            const uint32_t h01 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(words[wi] & 0xFFFFu));
            const uint32_t h23 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(words[wi] >> 16));
            const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
            const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
            const float2 x01 = __half22float2(sxh[wi * 2u + 0u]);
            const float2 x23 = __half22float2(sxh[wi * 2u + 1u]);
            acc = fmaf(w01.x, x01.x, acc);
            acc = fmaf(w01.y, x01.y, acc);
            acc = fmaf(w23.x, x23.x, acc);
            acc = fmaf(w23.y, x23.y, acc);
        }
    }
#endif
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if constexpr (kLanesPerDim == 8u) acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    ::extensa::pdl_trigger();

    __shared__ float s_mix[4][kDimsPerCta];
    if (c == 0u) {
        const float x0 = ld_coherent_f32(&xn_coh[static_cast<size_t>(warp) * kHidden + d]);
        s_mix[warp][dl] = x0 * (1.0f / (1.0f + __expf(-(acc * (sc * lo_scale)))));
    }
    __syncthreads();
    if (tid < kDimsPerCta) {
        const uint32_t dd = blockIdx.x * kDimsPerCta + tid;
        const float m = 0.25f * (s_mix[0][tid] + s_mix[1][tid] + s_mix[2][tid] + s_mix[3][tid]);
        mixed[dd] = m;
        if (mixed_f16 != nullptr) mixed_f16[dd] = f32_to_f16_clamped(m);
    }
}

std::atomic<int> g_q6_fuse_inputs_override{-1};
std::atomic<int> g_pdl_v2_override{-1};
std::atomic<int> g_q6_b1_vec_override{-1};
std::atomic<int> g_b1_fusions_override{-1};
std::atomic<int> g_pdl_early_trigger_override{-1};
std::atomic<int> g_small_bw_hc_opt_override{-1};

// =============================================================================
// Wave 2D Phase 2: Small-Blackwell (< 128 SMs, PDL v2) Wave-Balanced HC Read
//   1. hc_down_splitk_q6_sb_kernel: 128 Q6 CTAs (SplitK=8, 4.92 waves on 26 SMs,
//      <= 64 regs = 8 CTAs/SM, evict_first, 4-warp coalesced FP16 partial store)
//      + 4*batch split-batch uint4 block_inject CTAs (eliminates wave-tail stall).
//   2. hc_reduce_silu_sb_kernel: B-CTA (1..8 CTAs, ~24 regs) in-place SplitK=8
//      FP16 -> FP16 SiLU(sum/4) reduction into partial[0..B*256) (0 extra VRAM,
//      eliminates 128x-256x redundant SplitK loads & expf() in hc.up).
//   3. hc_up_silu_mix_fp8_sb_kernel: 256 CTAs (8-row HalfTile, 9.85 waves on
//      26 SMs, ~46 regs = 12 CTAs/SM, 100% pre-wait evict_first W_up preload,
//      2 uint4 loads/thread of L2-hot pre-reduced s_lo, coalesced stores).
// =============================================================================
template <bool StreamHints>
__global__ void __launch_bounds__(128, 8)
hc_down_splitk_q6_sb_kernel(const uint8_t* __restrict__ blocks,
                            const float* __restrict__ r_scales,
                            const float* __restrict__ xn,
                            float* __restrict__ partial,
                            uint32_t batch,
                            const uint16_t* __restrict__ block_inject_bf16,
                            float* __restrict__ inject_out,
                            uint32_t n_inj_ctas) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Split-batch block_inject CTAs [0 .. 4*batch - 1]: 1 (row, token) per CTA with uint4 vectorized
    // loads so all tokens share the 64 KB BF16 inject matrix in L2 with zero wave-tail stragglers.
    if (blockIdx.x < n_inj_ctas) {
        const uint32_t r = blockIdx.x & 3u;
        const uint32_t b = blockIdx.x >> 2;
        const uint4* wr4 = reinterpret_cast<const uint4*>(block_inject_bf16 + static_cast<size_t>(r) * kCols);
        const uint4 pre0 = wr4[tid];
        const uint4 pre1 = wr4[tid + 128u];
        ::extensa::pdl_wait();
        const float* xnb = pdl_coherent(xn) + static_cast<size_t>(b) * kCols;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t v = i * 128u + tid;
            const uint4 wb = (i == 0u) ? pre0 : ((i == 1u) ? pre1 : wr4[v]);
            const float2 w01 = bf16x2_to_f32x2(wb.x);
            const float2 w23 = bf16x2_to_f32x2(wb.y);
            const float2 w45 = bf16x2_to_f32x2(wb.z);
            const float2 w67 = bf16x2_to_f32x2(wb.w);
            const uint32_t k = v * 8u;
            const float4 x0 = ld_coherent_f4(xnb + k);
            const float4 x1 = ld_coherent_f4(xnb + k + 4u);
            acc = fmaf(w01.x, x0.x, fmaf(w01.y, x0.y, fmaf(w23.x, x0.z, fmaf(w23.y, x0.w, acc))));
            acc = fmaf(w45.x, x1.x, fmaf(w45.y, x1.y, fmaf(w67.x, x1.z, fmaf(w67.y, x1.w, acc))));
        }
        ::extensa::pdl_trigger();
        __shared__ float s_inj_sb[4];
        const float ws = warp_sum(acc);
        if (lane == 0u) s_inj_sb[warp] = ws;
        __syncthreads();
        if (tid == 0u) {
            inject_out[static_cast<size_t>(b) * 4u + r] =
                (s_inj_sb[0] + s_inj_sb[1]) + (s_inj_sb[2] + s_inj_sb[3]);
        }
        return;
    }

    const uint32_t q6_cta = blockIdx.x - n_inj_ctas;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = (q6_cta & 15u) * 16u;
    const uint32_t sk = q6_cta >> 4;  // 0..7
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    const auto* bp0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + (static_cast<size_t>(r0) * kNblk + sk) * 800ull);
    const auto* bp1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + (static_cast<size_t>(r1) * kNblk + sk) * 800ull);

    // Preload step 0 + group scales before pdl_wait() to stay <= 64 regs (8 CTAs/SM),
    // then issue step 1 immediately after pdl_wait() to overlap with step 0 MMA.
    const uint2 gs0_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
    const uint2 gs1_lane = ld_w_u2<StreamHints>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);
    const uint32_t p0 = warp;
    const uint2 hi0_0 = ld_w_u2<StreamHints>(bp0->hi_pair + p0 * 4u + c, pol);
    const uint2 hi1_0 = ld_w_u2<StreamHints>(bp1->hi_pair + p0 * 4u + c, pol);
    const uint2 lo0a_0 = ld_w_u2<StreamHints>(bp0->lo + p0 * 8u + c, pol);
    const uint2 lo1a_0 = ld_w_u2<StreamHints>(bp1->lo + p0 * 8u + c, pol);
    const uint2 lo0b_0 = ld_w_u2<StreamHints>(bp0->lo + p0 * 8u + 4u + c, pol);
    const uint2 lo1b_0 = ld_w_u2<StreamHints>(bp1->lo + p0 * 8u + 4u + c, pol);

    ::extensa::pdl_wait();
    const float* xn_coh = pdl_coherent(xn);

    const uint32_t p1 = warp + 4u;
    const uint2 hi0_1 = ld_w_u2<StreamHints>(bp0->hi_pair + p1 * 4u + c, pol);
    const uint2 hi1_1 = ld_w_u2<StreamHints>(bp1->hi_pair + p1 * 4u + c, pol);
    const uint2 lo0a_1 = ld_w_u2<StreamHints>(bp0->lo + p1 * 8u + c, pol);
    const uint2 lo1a_1 = ld_w_u2<StreamHints>(bp1->lo + p1 * 8u + c, pol);
    const uint2 lo0b_1 = ld_w_u2<StreamHints>(bp0->lo + p1 * 8u + 4u + c, pol);
    const uint2 lo1b_1 = ld_w_u2<StreamHints>(bp1->lo + p1 * 8u + 4u + c, pol);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto run_step = [&](uint32_t p, uint2 hi0, uint2 hi1, uint2 lo0a, uint2 lo1a, uint2 lo0b, uint2 lo1b) {
        const uint32_t src_lane = (g << 2) | (p >> 1);
        const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
        const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
        {
            const uint32_t k0 = sk * 1024u + p * 128u;
            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (g < batch) load_x_f16_16_clamped_coherent(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
            const uint32_t sh = (c >> 1) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_chunk16(d, lo0a, hi0.x, sc0, lo1a, hi1.x, sc1, xv0, xv1);
        }
        {
            const uint32_t k0 = sk * 1024u + p * 128u + 64u;
            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (g < batch) load_x_f16_16_clamped_coherent(xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
            const uint32_t sh = (2u + (c >> 1)) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            mma_q6_chunk16(d, lo0b, hi0.y, sc0, lo1b, hi1.y, sc1, xv0, xv1);
        }
    };
    run_step(p0, hi0_0, hi1_0, lo0a_0, lo1a_0, lo0b_0, lo1b_0);
    run_step(p1, hi0_1, hi1_1, lo0a_1, lo1a_1, lo0b_1, lo1b_1);

    ::extensa::pdl_trigger();

    __shared__ float s_red[4][16][9];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    // 4-warp coalesced FP16 partial store: lanes 0..15 write 16 contiguous rows for b=warp,
    // lanes 16..31 write 16 contiguous rows for b=warp+4 (32B coalesced sector stores, 0 bank conflicts).
    const uint32_t r = lane & 15u;
    const uint32_t b = warp + ((lane >> 4) << 2);
    if (b < batch) {
        const float sc = r_scales[row0 + r];
        const float v = ((s_red[0][r][b] + s_red[1][r][b]) + (s_red[2][r][b] + s_red[3][r][b])) * sc;
        reinterpret_cast<uint16_t*>(partial)[(static_cast<size_t>(sk) * batch + b) * kRows + row0 + r] =
            f32_to_f16_clamped(v);
    }
}

// In-place SplitK=8 FP16 partial reduce + SiLU(sum * 0.25) -> partial[0 .. batch*256) FP16.
// Each thread owns an exclusive (b, k2..k2+1) pair and reads all 8 splits before writing sk=0:
// zero inter-thread/inter-CTA races, 0 extra VRAM, PDL-overlapped with hc.up weight preloads.
__global__ void __launch_bounds__(128, 8)
hc_reduce_silu_sb_kernel(float* __restrict__ partial, uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    ::extensa::pdl_wait();
    const uint32_t b = blockIdx.x;
    const uint16_t* p_in = reinterpret_cast<const uint16_t*>(pdl_coherent(partial));
    const uint32_t k2 = threadIdx.x * 2u;
    float s0 = 0.0f;
    float s1 = 0.0f;
#pragma unroll
    for (uint32_t sk = 0u; sk < 8u; ++sk) {
        const uint32_t off = (sk * batch + b) * kLo + k2;
        const uint32_t bits = ld_coherent_u32(reinterpret_cast<const uint32_t*>(p_in + off));
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&bits));
        s0 += v.x;
        s1 += v.y;
    }
    auto silu_clamped = [](float s) -> float {
        const float v = s * 0.25f;
        const float y = v / (1.0f + __expf(-v));
        return fminf(fmaxf(y, -65504.0f), 65504.0f);
    };
    const __half2 out_h2 = __floats2half2_rn(silu_clamped(s0), silu_clamped(s1));
    ::extensa::pdl_trigger();
    *reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(partial) + static_cast<size_t>(b) * kLo + k2) =
        *reinterpret_cast<const uint32_t*>(&out_h2);
}

template <bool StreamHints>
__global__ void __launch_bounds__(128, 8)
hc_up_silu_mix_fp8_sb_kernel(const uint8_t* __restrict__ up_data,
                             const float* __restrict__ up_scales,
                             const float* __restrict__ partial,
                             const float* __restrict__ xn,
                             float* __restrict__ mixed,
                             uint16_t* __restrict__ mixed_f16,
                             uint32_t batch,
                             uint32_t early_trigger) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // 256 CTAs x 8 hidden dims (9.85 waves on 26 SMs, ~46 regs = 12 CTAs/SM).
    const uint32_t d_tile = blockIdx.x * 8u;
    const uint32_t d0 = d_tile + g;
    const uint32_t r0 = warp * kHidden + d0;

    // 100% pre-wait FP8 weight preload for this CTA's 8-row HalfTile with evict_first.
    const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo + c * 16u;
    uint4 w0[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        w0[i] = ld_w_u4<StreamHints>(w_r0 + i * 64u, pol);
    }

    ::extensa::pdl_wait();
    const uint16_t* lo_coh = reinterpret_cast<const uint16_t*>(pdl_coherent(partial));
    const float* xn_coh = pdl_coherent(xn);

    // Load pre-reduced [batch, 256] FP16 s_lo via uint4 (2 loads/thread, L2-hot, zero expf).
    alignas(16) __shared__ uint16_t s_lo[8][264];
#pragma unroll
    for (uint32_t idx = tid; idx < 256u; idx += 128u) {
        const uint32_t b = idx >> 5;
        const uint32_t k8 = (idx & 31u) << 3;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (b < batch) {
            v = ld_coherent_u4(reinterpret_cast<const uint4*>(lo_coh + static_cast<size_t>(b) * kLo + k8));
        }
        *reinterpret_cast<uint4*>(&s_lo[b][k8]) = v;
    }
    __syncthreads();

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo[g][i * 64u + c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].x & 0xFFFFu)), 0u,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].x >> 16)), 0u, xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].y & 0xFFFFu)), 0u,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].y >> 16)), 0u, xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].z & 0xFFFFu)), 0u,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].z >> 16)), 0u, xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].w & 0xFFFFu)), 0u,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].w >> 16)), 0u, xv1.z, xv1.w);
    }

    __shared__ float s_mix[4][8][9];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const float sc0 = up_scales[r0];
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    if (col0 < batch) {
        const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
        s_mix[warp][g][col0] = ld_coherent_f32(&xn_coh[xbase + d0]) * sig(d[0] * sc0);
    }
    if (col1 < batch) {
        const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
        s_mix[warp][g][col1] = ld_coherent_f32(&xn_coh[xbase + d0]) * sig(d[1] * sc0);
    }
    __syncthreads();
    if (early_trigger != 0u) ::extensa::pdl_trigger();

    // 4-warp coalesced epilogue: 8 contiguous dims per token (32B FP32 / 16B FP16 sector stores).
    const uint32_t r = lane & 7u;
    const uint32_t b = (warp << 1) + ((lane >> 3) & 1u);
    if ((lane & 16u) == 0u && b < batch) {
        const float m = 0.25f * ((s_mix[0][r][b] + s_mix[1][r][b]) + (s_mix[2][r][b] + s_mix[3][r][b]));
        const size_t out_idx = static_cast<size_t>(b) * kHidden + d_tile + r;
        mixed[out_idx] = m;
        if (mixed_f16 != nullptr) mixed_f16[out_idx] = f32_to_f16_clamped(m);
    }
    if (early_trigger == 0u) ::extensa::pdl_trigger();
}

// Device attributes are immutable. Publish only the derived hint, shared by
// model loading and decode threads. No property queries during graph capture.
std::atomic<uint64_t> g_large_blackwell_devices{0};
std::atomic<int> g_large_blackwell_test_override{-1};

}  // namespace

void set_large_blackwell_override_for_test(int mode) {
    g_large_blackwell_test_override.store(mode, std::memory_order_relaxed);
}

int get_large_blackwell_override_for_test() {
    return g_large_blackwell_test_override.load(std::memory_order_relaxed);
}

namespace { bool bw120_cluster4_supported(); bool bw120_cluster8_supported(); }

void cache_decode_grid_hint() {
    int dev = 0, sm_count = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    if (detail::current_device_cc() >= 120 &&
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sm_count >= 128) {
        // A single visible GPU needs no cudaGetDevice calls during decode.
        int count = 0;
        const bool single = cudaGetDeviceCount(&count) == cudaSuccess && count == 1;
        g_large_blackwell_devices.fetch_or(single ? UINT64_MAX : (1ull << dev), std::memory_order_relaxed);
        // Prime sm_90+ cluster launch capability outside CUDA Graph capture (avoid lazy probe inside capture).
        (void) bw120_cluster4_supported();
        (void) bw120_cluster8_supported();
    }
}

bool large_blackwell_decode() {
    const int ov = g_large_blackwell_test_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const uint64_t devices = g_large_blackwell_devices.load(std::memory_order_relaxed);
    if (devices == 0) return false;
    if (devices == UINT64_MAX) return true;
    int dev = 0;
    return cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && (devices & (1ull << dev)) != 0;
}

bool gemv_q6(const Q6Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemv_bf16(w.bf16_ref, x_dev, y_dev, w.rows, w.cols, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemv_nvfp4(w.as_nvfp4(), x_dev, y_dev, stream, err);
    }
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6 requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 4u);
    const dim3 grid((w.rows + 3u) / 4u);
    if (!q6_internal::try_launch_bp_warp(w, x_dev, y_dev, grid, block, cs)) {
        if (q6_b1_vec_enabled()) {
            if (pdl_v2_enabled()) {
                if (!::extensa::pdl_launch("gemv_q6_warp_pdl_vec", err, gemv_q6_warp_pdl_vec_kernel<true>,
                                           grid, block, 0, cs,
                                           w.blocks, w.row_scales, x_dev, y_dev, w.rows, w.cols)) {
                    return false;
                }
            } else {
                gemv_q6_warp_pdl_vec_kernel<false><<<grid, block, 0, cs>>>(
                    w.blocks, w.row_scales, x_dev, y_dev, w.rows, w.cols);
            }
        } else if (pdl_v2_enabled() && large_blackwell_decode()) {
            // Legacy PDL-v2 warp variant (kept for EXTENSA_Q6_B1_VEC=0 A/B comparison on large Blackwell).
            if (!::extensa::pdl_launch("gemv_q6_warp_pdl", err, gemv_q6_warp_pdl_kernel, grid, block, 0, cs,
                                       w.blocks, w.row_scales, x_dev, y_dev, w.rows, w.cols)) {
                return false;
            }
        } else {
            gemv_q6_warp_kernel<<<grid, block, 0, cs>>>(
                w.blocks, w.row_scales, x_dev, y_dev, w.rows, w.cols);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_batch(const Q6Matrix& w,
                   const float* x_dev,
                   float* y_dev,
                   uint32_t batch,
                   void* stream,
                   std::string& err,
                   const uint16_t* x_f16_dev) {
    if (batch == 0) return true;
    if (w.bf16_ref != nullptr) {
        return gemv_bf16_batch(w.bf16_ref, x_dev, y_dev, batch, w.rows, w.cols, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemv_nvfp4_batch(w.as_nvfp4(), x_dev, y_dev, batch, stream, err);
    }
    if (batch == 1) return gemv_q6(w, x_dev, y_dev, stream, err);
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6_batch requires cols % 1024 == 0";
        return false;
    }
    if (detail::sm61_device()) {
        return detail::gemv_q6_batch_sm61(w, x_dev, y_dev, batch, stream, err);
    }
    const bool is_bp = q6_is_bitplane(w);
    const bool use_pdl_v2 = pdl_v2_enabled();
    const bool half_tile_rows = !is_bp && w.rows >= 1024u && w.rows <= 2048u && large_blackwell_decode();
    const bool router = !is_bp && w.rows == 256u && w.cols == 2048u && large_blackwell_decode();
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        const uint16_t* xf16_b = (x_f16_dev != nullptr) ? (x_f16_dev + static_cast<size_t>(off) * w.cols) : nullptr;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_q6(w, xb, yb, stream, err)) return false;
        } else if (is_bp) {
            bool launched = false;
            if (!q6_internal::try_launch_bp_batch8(w, xb, yb, b, cs, err, launched)) {
                return false;
            }
        } else if (w.cols >= 1024u) {
            // gdn_out / qsa_o ([2048, 4096]): 16-row tiles give 128 CTAs, leaving 42 of 170 SMs idle.
            // On large Blackwell use 8-row tiles (256 CTAs); per-row arithmetic is unchanged.
            const bool half_tile = half_tile_rows && w.cols >= 4096u;
            const uint32_t grid = half_tile ? (w.rows + 7u) / 8u : (w.rows + 15u) / 16u;
            const bool use_hints = large_blackwell_decode();
            auto launch_small = [&](auto xf16_tag, auto hints_tag, auto pdl_tag) -> bool {
                constexpr bool XF16 = decltype(xf16_tag)::value;
                constexpr bool HINTS = decltype(hints_tag)::value;
                constexpr bool PDL = decltype(pdl_tag)::value;
                const auto kernel = router ? gemv_q6_tc_batch8_small_kernel<XF16, HINTS, PDL, false, true>
                                  : half_tile ? gemv_q6_tc_batch8_small_kernel<XF16, HINTS, PDL, true>
                                              : gemv_q6_tc_batch8_small_kernel<XF16, HINTS, PDL, false>;
                if constexpr (PDL) {
                    return ::extensa::pdl_launch("gemv_q6_batch", err, kernel,
                                                 dim3(grid), dim3(router ? 512u : 128u), 0, cs,
                                                 w.blocks, w.row_scales, xb, xf16_b, yb, b, w.rows, w.cols);
                }
                kernel<<<grid, router ? 512u : 128u, 0, cs>>>(
                    w.blocks, w.row_scales, xb, xf16_b, yb, b, w.rows, w.cols);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("gemv_q6_batch launch: ") + cudaGetErrorString(e);
                    return false;
                }
                return true;
            };
            const bool xf = (xf16_b != nullptr);
            auto dispatch_small = [&](auto hints_tag) -> bool {
                if (xf) {
                    return use_pdl_v2 ? launch_small(std::true_type{}, hints_tag, std::true_type{})
                                      : launch_small(std::true_type{}, hints_tag, std::false_type{});
                }
                return use_pdl_v2 ? launch_small(std::false_type{}, hints_tag, std::true_type{})
                                  : launch_small(std::false_type{}, hints_tag, std::false_type{});
            };
            const bool ok = use_hints ? dispatch_small(std::true_type{}) : dispatch_small(std::false_type{});
            if (!ok) return false;
        } else {
            const uint32_t grid = (w.rows + 63u) / 64u;
            gemv_q6_tc_batch8_large_kernel<<<grid, 128u, 0, cs>>>(
                w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("gemv_q6_batch launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
        off += b;
    }
    return true;
}

bool gemv_q6_gdn_inputs_fused(const Q6Matrix& w_qkv,
                              const Q6Matrix& w_z,
                              const uint16_t* w_in_a_bf16,
                              const uint16_t* w_in_b_bf16,
                              uint32_t ab_rows,
                              const float* x_dev,
                              float* y_qkv_dev,
                              float* y_z_dev,
                              float* y_a_dev,
                              float* y_b_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev) {
    if (batch == 0u) return true;
    const uint32_t cols = w_qkv.cols;
    if (w_z.cols != cols || (cols & 1023u) != 0u || ab_rows == 0u) {
        err = "gemv_q6_gdn_inputs_fused: invalid dimensions";
        return false;
    }
    const bool can_fuse = q6_fuse_inputs_enabled() && !detail::sm61_device() &&
                          w_qkv.bf16_ref == nullptr && w_z.bf16_ref == nullptr &&
                          !w_qkv.is_nvfp4() && !w_z.is_nvfp4() &&
                          !q6_is_bitplane(w_qkv) && !q6_is_bitplane(w_z) &&
                          w_in_a_bf16 != nullptr && w_in_b_bf16 != nullptr;
    if (!can_fuse) {
        if (!gemv_q6_batch(w_qkv, x_dev, y_qkv_dev, batch, stream, err, x_f16_dev)) return false;
        if (!gemv_q6_batch(w_z, x_dev, y_z_dev, batch, stream, err, x_f16_dev)) return false;
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            if (!gemv_bf16_pair_batch(w_in_a_bf16, w_in_b_bf16,
                                      x_dev + static_cast<size_t>(off) * cols,
                                      y_a_dev + static_cast<size_t>(off) * ab_rows,
                                      y_b_dev + static_cast<size_t>(off) * ab_rows,
                                      b, ab_rows, cols, stream, err)) {
                return false;
            }
        }
        return true;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_pdl_v2 = pdl_v2_enabled();
    if (batch == 1u && q6_b1_vec_enabled()) {
        const uint32_t qkv_ctas = (w_qkv.rows + 3u) / 4u;
        const uint32_t z_ctas = (w_z.rows + 3u) / 4u;
        const uint32_t a_ctas = (ab_rows + 3u) / 4u;
        const uint32_t total_grid = qkv_ctas + z_ctas + 2u * a_ctas;
        auto launch_b1 = [&](auto xf_tag, auto pdl_tag) -> bool {
            constexpr bool XF = decltype(xf_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            if constexpr (PDL) {
                return ::extensa::pdl_launch("gemv_q6_gdn_inputs_fused_b1", err,
                                             gemv_q6_gdn_inputs_fused_b1_kernel<XF, true>,
                                             dim3(total_grid), dim3(128u), 0, cs,
                                             w_qkv.blocks, w_qkv.row_scales, w_qkv.rows, qkv_ctas,
                                             w_z.blocks, w_z.row_scales, w_z.rows, z_ctas,
                                             w_in_a_bf16, w_in_b_bf16, ab_rows, a_ctas,
                                             x_dev, x_f16_dev, y_qkv_dev, y_z_dev, y_a_dev, y_b_dev, cols);
            } else {
                gemv_q6_gdn_inputs_fused_b1_kernel<XF, false><<<total_grid, 128u, 0, cs>>>(
                    w_qkv.blocks, w_qkv.row_scales, w_qkv.rows, qkv_ctas,
                    w_z.blocks, w_z.row_scales, w_z.rows, z_ctas,
                    w_in_a_bf16, w_in_b_bf16, ab_rows, a_ctas,
                    x_dev, x_f16_dev, y_qkv_dev, y_z_dev, y_a_dev, y_b_dev, cols);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("gemv_q6_gdn_inputs_fused_b1 launch: ") + cudaGetErrorString(e);
                    return false;
                }
                return true;
            }
        };
        if (x_f16_dev != nullptr) {
            return use_pdl_v2 ? launch_b1(std::true_type{}, std::true_type{})
                              : launch_b1(std::true_type{}, std::false_type{});
        }
        return use_pdl_v2 ? launch_b1(std::false_type{}, std::true_type{})
                          : launch_b1(std::false_type{}, std::false_type{});
    }
    const uint32_t qkv_ctas = (w_qkv.rows + 15u) / 16u;
    const uint32_t z_ctas = (w_z.rows + 15u) / 16u;
    const uint32_t a_ctas = (ab_rows + 3u) / 4u;
    const uint32_t total_grid = qkv_ctas + z_ctas + 2u * a_ctas;
    const bool use_hints = large_blackwell_decode();

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * cols;
        const uint16_t* xf16_b = (x_f16_dev != nullptr) ? (x_f16_dev + static_cast<size_t>(off) * cols) : nullptr;
        float* yqkv_b = y_qkv_dev + static_cast<size_t>(off) * w_qkv.rows;
        float* yz_b = y_z_dev + static_cast<size_t>(off) * w_z.rows;
        float* ya_b = y_a_dev + static_cast<size_t>(off) * ab_rows;
        float* yb_b = y_b_dev + static_cast<size_t>(off) * ab_rows;
        auto launch = [&](auto xf_tag, auto hints_tag, auto pdl_tag) -> bool {
            constexpr bool XF = decltype(xf_tag)::value;
            constexpr bool HINTS = decltype(hints_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            if constexpr (PDL) {
                return ::extensa::pdl_launch("gemv_q6_gdn_inputs_fused", err,
                                             gemv_q6_gdn_inputs_fused_kernel<XF, HINTS, true>,
                                             dim3(total_grid), dim3(128u), 0, cs,
                                             w_qkv.blocks, w_qkv.row_scales, w_qkv.rows, qkv_ctas,
                                             w_z.blocks, w_z.row_scales, w_z.rows, z_ctas,
                                             w_in_a_bf16, w_in_b_bf16, ab_rows, a_ctas,
                                             xb, xf16_b, yqkv_b, yz_b, ya_b, yb_b, b, cols);
            }
            gemv_q6_gdn_inputs_fused_kernel<XF, HINTS, false><<<total_grid, 128u, 0, cs>>>(
                w_qkv.blocks, w_qkv.row_scales, w_qkv.rows, qkv_ctas,
                w_z.blocks, w_z.row_scales, w_z.rows, z_ctas,
                w_in_a_bf16, w_in_b_bf16, ab_rows, a_ctas,
                xb, xf16_b, yqkv_b, yz_b, ya_b, yb_b, b, cols);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("gemv_q6_gdn_inputs_fused launch: ") + cudaGetErrorString(e);
                return false;
            }
            return true;
        };
        const bool xf = (xf16_b != nullptr);
        auto dispatch = [&](auto hints_tag) -> bool {
            if (xf) {
                return use_pdl_v2 ? launch(std::true_type{}, hints_tag, std::true_type{})
                                  : launch(std::true_type{}, hints_tag, std::false_type{});
            }
            return use_pdl_v2 ? launch(std::false_type{}, hints_tag, std::true_type{})
                              : launch(std::false_type{}, hints_tag, std::false_type{});
        };
        if (!(use_hints ? dispatch(std::true_type{}) : dispatch(std::false_type{}))) return false;
    }
    return true;
}

bool gemv_q6_qsa_inputs_fused(const Q6Matrix& w_q,
                              const Q6Matrix& w_k,
                              const Q6Matrix& w_v,
                              const Q6Matrix& w_idx,
                              const float* x_dev,
                              float* y_q_dev,
                              float* y_k_dev,
                              float* y_v_dev,
                              float* y_idx_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev) {
    if (batch == 0u) return true;
    const uint32_t cols = w_q.cols;
    if (w_k.cols != cols || w_v.cols != cols || w_idx.cols != cols || (cols & 1023u) != 0u) {
        err = "gemv_q6_qsa_inputs_fused: invalid dimensions";
        return false;
    }
    const bool can_fuse = q6_fuse_inputs_enabled() && !detail::sm61_device() &&
                          w_q.bf16_ref == nullptr && w_k.bf16_ref == nullptr &&
                          w_v.bf16_ref == nullptr && w_idx.bf16_ref == nullptr &&
                          !w_q.is_nvfp4() && !w_k.is_nvfp4() && !w_v.is_nvfp4() && !w_idx.is_nvfp4() &&
                          !q6_is_bitplane(w_q) && !q6_is_bitplane(w_k) && !q6_is_bitplane(w_v) && !q6_is_bitplane(w_idx);
    if (!can_fuse) {
        if (!gemv_q6_batch(w_q, x_dev, y_q_dev, batch, stream, err, x_f16_dev)) return false;
        if (!gemv_q6_batch(w_k, x_dev, y_k_dev, batch, stream, err, x_f16_dev)) return false;
        if (!gemv_q6_batch(w_v, x_dev, y_v_dev, batch, stream, err, x_f16_dev)) return false;
        return gemv_q6_batch(w_idx, x_dev, y_idx_dev, batch, stream, err, x_f16_dev);
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_pdl_v2 = pdl_v2_enabled();
    if (batch == 1u && q6_b1_vec_enabled()) {
        const uint32_t c_q = (w_q.rows + 3u) / 4u;
        const uint32_t c_qk = c_q + (w_k.rows + 3u) / 4u;
        const uint32_t c_qkv = c_qk + (w_v.rows + 3u) / 4u;
        const uint32_t total_grid = c_qkv + (w_idx.rows + 3u) / 4u;
        auto launch_b1 = [&](auto xf_tag, auto pdl_tag) -> bool {
            constexpr bool XF = decltype(xf_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            if constexpr (PDL) {
                return ::extensa::pdl_launch("gemv_q6_qsa_inputs_fused_b1", err,
                                             gemv_q6_qsa_inputs_fused_b1_kernel<XF, true>,
                                             dim3(total_grid), dim3(128u), 0, cs,
                                             w_q.blocks, w_q.row_scales, w_q.rows, c_q,
                                             w_k.blocks, w_k.row_scales, w_k.rows, c_qk,
                                             w_v.blocks, w_v.row_scales, w_v.rows, c_qkv,
                                             w_idx.blocks, w_idx.row_scales, w_idx.rows,
                                             x_dev, x_f16_dev, y_q_dev, y_k_dev, y_v_dev, y_idx_dev, cols);
            } else {
                gemv_q6_qsa_inputs_fused_b1_kernel<XF, false><<<total_grid, 128u, 0, cs>>>(
                    w_q.blocks, w_q.row_scales, w_q.rows, c_q,
                    w_k.blocks, w_k.row_scales, w_k.rows, c_qk,
                    w_v.blocks, w_v.row_scales, w_v.rows, c_qkv,
                    w_idx.blocks, w_idx.row_scales, w_idx.rows,
                    x_dev, x_f16_dev, y_q_dev, y_k_dev, y_v_dev, y_idx_dev, cols);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("gemv_q6_qsa_inputs_fused_b1 launch: ") + cudaGetErrorString(e);
                    return false;
                }
                return true;
            }
        };
        if (x_f16_dev != nullptr) {
            return use_pdl_v2 ? launch_b1(std::true_type{}, std::true_type{})
                              : launch_b1(std::true_type{}, std::false_type{});
        }
        return use_pdl_v2 ? launch_b1(std::false_type{}, std::true_type{})
                          : launch_b1(std::false_type{}, std::false_type{});
    }
    const uint32_t c_q = (w_q.rows + 15u) / 16u;
    const uint32_t c_qk = c_q + (w_k.rows + 15u) / 16u;
    const uint32_t c_qkv = c_qk + (w_v.rows + 15u) / 16u;
    const uint32_t total_grid = c_qkv + (w_idx.rows + 15u) / 16u;
    const bool use_hints = large_blackwell_decode();

    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * cols;
        const uint16_t* xf16_b = (x_f16_dev != nullptr) ? (x_f16_dev + static_cast<size_t>(off) * cols) : nullptr;
        float* yq_b = y_q_dev + static_cast<size_t>(off) * w_q.rows;
        float* yk_b = y_k_dev + static_cast<size_t>(off) * w_k.rows;
        float* yv_b = y_v_dev + static_cast<size_t>(off) * w_v.rows;
        float* yidx_b = y_idx_dev + static_cast<size_t>(off) * w_idx.rows;
        auto launch = [&](auto xf_tag, auto hints_tag, auto pdl_tag) -> bool {
            constexpr bool XF = decltype(xf_tag)::value;
            constexpr bool HINTS = decltype(hints_tag)::value;
            constexpr bool PDL = decltype(pdl_tag)::value;
            if constexpr (PDL) {
                return ::extensa::pdl_launch("gemv_q6_qsa_inputs_fused", err,
                                             gemv_q6_qsa_inputs_fused_kernel<XF, HINTS, true>,
                                             dim3(total_grid), dim3(128u), 0, cs,
                                             w_q.blocks, w_q.row_scales, w_q.rows, c_q,
                                             w_k.blocks, w_k.row_scales, w_k.rows, c_qk,
                                             w_v.blocks, w_v.row_scales, w_v.rows, c_qkv,
                                             w_idx.blocks, w_idx.row_scales, w_idx.rows,
                                             xb, xf16_b, yq_b, yk_b, yv_b, yidx_b, b, cols);
            }
            gemv_q6_qsa_inputs_fused_kernel<XF, HINTS, false><<<total_grid, 128u, 0, cs>>>(
                w_q.blocks, w_q.row_scales, w_q.rows, c_q,
                w_k.blocks, w_k.row_scales, w_k.rows, c_qk,
                w_v.blocks, w_v.row_scales, w_v.rows, c_qkv,
                w_idx.blocks, w_idx.row_scales, w_idx.rows,
                xb, xf16_b, yq_b, yk_b, yv_b, yidx_b, b, cols);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("gemv_q6_qsa_inputs_fused launch: ") + cudaGetErrorString(e);
                return false;
            }
            return true;
        };
        const bool xf = (xf16_b != nullptr);
        auto dispatch = [&](auto hints_tag) -> bool {
            if (xf) {
                return use_pdl_v2 ? launch(std::true_type{}, hints_tag, std::true_type{})
                                  : launch(std::true_type{}, hints_tag, std::false_type{});
            }
            return use_pdl_v2 ? launch(std::false_type{}, hints_tag, std::true_type{})
                              : launch(std::false_type{}, hints_tag, std::false_type{});
        };
        if (!(use_hints ? dispatch(std::true_type{}) : dispatch(std::false_type{}))) return false;
    }
    return true;
}

bool gemv_q6_gather_batch(const Q6Matrix& w,
                          const int32_t* row_ids_dev,
                          const uint32_t* n_rows_dev,
                          uint32_t max_rows,
                          const float* x_dev,
                          float* y_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err) {
    if (batch == 0 || max_rows == 0) return true;
    if (w.bf16_ref != nullptr || w.blocks == nullptr || w.row_scales == nullptr) {
        err = "gemv_q6_gather_batch requires packed Q6_32 weights (not BF16 reference)";
        return false;
    }
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6_gather_batch requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device()) {
        return detail::gemv_q6_gather_batch_sm61(w, row_ids_dev, n_rows_dev, max_rows, x_dev, y_dev, batch, cs, err);
    }
    const bool is_bp = q6_is_bitplane(w);
    const uint32_t grid = (max_rows + 15u) / 16u;
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * max_rows;
        if (is_bp) {
            bool launched = false;
            if (!q6_internal::try_launch_bp_gather(w, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, cs, err, launched)) {
                return false;
            }
        } else if (!::extensa::pdl_launch("gemv_q6_gather_batch", err, gemv_q6_tc_batch8_gather_kernel,
                                          dim3(grid), dim3(128u), 0, cs,
                                          w.blocks, w.row_scales, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, w.rows, w.cols)) {
            return false;
        }
        off += b;
    }
    return true;
}

bool gemv_q6_splitk4_batch(const Q6Matrix& w,
                           const float* x_dev,
                           float* partial_out_dev,
                           uint32_t batch,
                           void* stream,
                           std::string& err) {
    if (batch == 0u) return true;
    if (batch > 8u || w.cols != 4096u || w.rows == 0u || (w.rows & 15u) != 0u) {
        err = "gemv_q6_splitk4_batch requires 1 <= batch <= 8, rows % 16 == 0, cols == 4096";
        return false;
    }
    if (w.bf16_ref != nullptr || w.is_nvfp4() || q6_is_bitplane(w) ||
        w.blocks == nullptr || w.row_scales == nullptr || detail::sm61_device()) {
        err = "gemv_q6_splitk4_batch requires packed Q6_32 weights on sm_75+";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t grid = (w.rows >> 4) * 4u;
    if (batch == 1u && q6_b1_vec_enabled()) {
        if (pdl_v2_enabled()) {
            return ::extensa::pdl_launch("gemv_q6_splitk4_b1_vec", err,
                                         gemv_q6_splitk4_b1_vec_kernel<true, true>,
                                         dim3(grid), dim3(128u), 0, cs,
                                         w.blocks, x_dev, partial_out_dev, w.rows);
        }
        gemv_q6_splitk4_b1_vec_kernel<true, false><<<grid, 128u, 0, cs>>>(
            w.blocks, x_dev, partial_out_dev, w.rows);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("gemv_q6_splitk4_b1_vec launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
    if (pdl_v2_enabled()) {
        return ::extensa::pdl_launch("gemv_q6_splitk4_batch", err,
                                     gemv_q6_splitk4_tc_batch8_kernel<true, true>,
                                     dim3(grid), dim3(128u), 0, cs,
                                     w.blocks, w.row_scales, x_dev, partial_out_dev, batch, w.rows);
    }
    gemv_q6_splitk4_tc_batch8_kernel<true, false><<<grid, 128u, 0, cs>>>(
        w.blocks, w.row_scales, x_dev, partial_out_dev, batch, w.rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_splitk4_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_splitk4_gdn_norm_gate_batch(const Q6Matrix& w,
                                         const float* attn_dev,
                                         const float* z_dev,
                                         const float* gamma_dev,
                                         float* partial_out_dev,
                                         uint32_t batch,
                                         float eps,
                                         void* stream,
                                         std::string& err) {
    if (batch == 0u) return true;
    if (batch > 8u || w.cols != 4096u || w.rows == 0u || (w.rows & 15u) != 0u) {
        err = "gemv_q6_splitk4_gdn_norm_gate_batch requires 1 <= batch <= 8, rows % 16 == 0, cols == 4096";
        return false;
    }
    if (w.bf16_ref != nullptr || w.is_nvfp4() || q6_is_bitplane(w) ||
        w.blocks == nullptr || w.row_scales == nullptr || detail::sm61_device()) {
        err = "gemv_q6_splitk4_gdn_norm_gate_batch requires packed Q6_32 weights on sm_75+";
        return false;
    }
    if (!attn_dev || !z_dev || !gamma_dev || !partial_out_dev || attn_dev == z_dev) {
        err = "gemv_q6_splitk4_gdn_norm_gate_batch: invalid/aliased pointer argument";
        return false;
    }
    const uintptr_t align16 = (reinterpret_cast<uintptr_t>(attn_dev) | reinterpret_cast<uintptr_t>(z_dev) |
                               reinterpret_cast<uintptr_t>(gamma_dev) | reinterpret_cast<uintptr_t>(partial_out_dev)) & 15u;
    if (align16 != 0u) {
        err = "gemv_q6_splitk4_gdn_norm_gate_batch requires 16-byte aligned pointers";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t grid = (w.rows >> 4) * 4u;
    const bool use_pdl_v2 = pdl_v2_enabled();
    const bool use_hints = large_blackwell_decode();
    auto launch = [&](auto hints_tag, auto pdl_tag) -> bool {
        constexpr bool H = decltype(hints_tag)::value;
        constexpr bool P = decltype(pdl_tag)::value;
        const auto kernel = gemv_q6_splitk4_gdn_norm_gate_tc_batch8_kernel<H, P>;
        if constexpr (P) {
            return ::extensa::pdl_launch("gemv_q6_splitk4_gdn_norm_gate_batch", err, kernel,
                                         dim3(grid), dim3(128u), 0, cs,
                                         w.blocks, attn_dev, z_dev, gamma_dev, partial_out_dev, batch, w.rows, eps);
        }
        kernel<<<grid, 128u, 0, cs>>>(w.blocks, attn_dev, z_dev, gamma_dev, partial_out_dev, batch, w.rows, eps);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("gemv_q6_splitk4_gdn_norm_gate_batch launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    };
    if (use_hints) {
        return use_pdl_v2 ? launch(std::true_type{}, std::true_type{}) : launch(std::true_type{}, std::false_type{});
    }
    return use_pdl_v2 ? launch(std::false_type{}, std::true_type{}) : launch(std::false_type{}, std::false_type{});
}

bool q6_fuse_inputs_enabled() {
    const int ov = g_q6_fuse_inputs_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return true;
}

void q6_fuse_inputs_set_override(int mode) {
    g_q6_fuse_inputs_override.store(mode, std::memory_order_relaxed);
}

bool pdl_v2_enabled() {
    if (!::extensa::pdl_enabled()) return false;
    const int ov = g_pdl_v2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return current_device_cc() >= 120;
}

void pdl_v2_set_override(int mode) {
    g_pdl_v2_override.store(mode, std::memory_order_relaxed);
}

// Wave 5B review 9d: read the current runtime override (-1 = auto/env) so tests can save and
// restore it instead of blindly resetting to -1.
int pdl_v2_get_override() {
    return g_pdl_v2_override.load(std::memory_order_relaxed);
}

// P1: early pdl_trigger() in hc_up_silu_mix_fp8_tc_kernel (EXTENSA_PDL_EARLY_TRIGGER,
// default on). The dependent grid's pdl_wait() still blocks until this grid fully
// completes, so moving the trigger ahead of the store epilogue only hides launch latency.
// Wave 5B: this is the ONE shared definition of the EXTENSA_PDL_EARLY_TRIGGER helper
// (declared in extensa/ops/gemv.hpp); ops_hc_ple.cu, dflash2_ops.cu and
// gemv_moe_nvfp4_decode.cu call it instead of re-parsing the env locally.
bool pdl_early_trigger_enabled() {
    const int ov = g_pdl_early_trigger_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* env_v = std::getenv("EXTENSA_PDL_EARLY_TRIGGER");
        return !(env_v && env_v[0] != '\0' && std::atoi(env_v) == 0);
    }();
    return env_on;
}

void pdl_early_trigger_set_override(int mode) {
    g_pdl_early_trigger_override.store(mode, std::memory_order_relaxed);
}

bool lb_batch_retile_enabled() {
    // EXTENSA_LB_BATCH_RETILE (default off): B=2..8 HalfTile hc.down/hc.up and wide shared-MXFP8 grids on large Blackwell.
    static const bool on = [] {
        const char* v = std::getenv("EXTENSA_LB_BATCH_RETILE");
        // Off by default: on the RTX 5090 the B=2..8 retile slows DFlash2 verify rounds by ~0.2 ms.
        return v && v[0] != '\0' ? std::atoi(v) != 0 : false;
    }();
    return on;
}

bool q6_b1_vec_enabled() {
    static const int env_val = [] {
        const char* env_v = std::getenv("EXTENSA_Q6_B1_VEC");
        return (env_v && env_v[0] != '\0') ? std::atoi(env_v) : -1;
    }();
    return q6_b1_vec_dispatch_active(large_blackwell_decode(), detail::sm61_device(), env_val,
                                     g_q6_b1_vec_override.load(std::memory_order_relaxed));
}

void q6_b1_vec_set_override(int mode) {
    g_q6_b1_vec_override.store(mode, std::memory_order_relaxed);
}

int q6_b1_vec_get_override() {
    return g_q6_b1_vec_override.load(std::memory_order_relaxed);
}

bool b1_fusions_enabled() {
    const int ov = g_b1_fusions_override.load(std::memory_order_relaxed);
    if (ov >= 0) return !detail::sm61_device() && (ov != 0);
    static const int env_val = [] {
        const char* env_v = std::getenv("EXTENSA_B1_FUSIONS");
        return (env_v && env_v[0] != '\0') ? std::atoi(env_v) : -1;
    }();
    return b1_fusions_dispatch_active(large_blackwell_decode(), detail::sm61_device(), env_val, -1);
}

void set_b1_fusions_override(int mode) {
    g_b1_fusions_override.store(mode, std::memory_order_relaxed);
}

int get_b1_fusions_override() {
    return g_b1_fusions_override.load(std::memory_order_relaxed);
}

bool b1_gdn_recurrent_enabled() {
    const int fusions_ov = g_b1_fusions_override.load(std::memory_order_relaxed);
    if (fusions_ov >= 0) return fusions_ov != 0;
    static const int env_val = [] {
        const char* v = std::getenv("EXTENSA_B1_GDN_RECURRENT");
        return (v && v[0] != '\0') ? std::atoi(v) : -1;
    }();
    if (!large_blackwell_decode()) return false;
    return env_val != 0;
}

bool b1_lmhead_vec_enabled() {
    if (detail::sm61_device()) return false;
    const int fusions_ov = g_b1_fusions_override.load(std::memory_order_relaxed);
    if (fusions_ov >= 0) return fusions_ov != 0;
    static const int env_val = [] {
        const char* v = std::getenv("EXTENSA_B1_LMHEAD_VEC");
        return (v && v[0] != '\0') ? std::atoi(v) : -1;
    }();
    if (!large_blackwell_decode()) return false;
    return env_val != 0;
}

bool small_bw_hc_opt_enabled() {
    const int ov = g_small_bw_hc_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("EXTENSA_SMALL_BW_HC_OPT");
        return !(v && v[0] != '\0' && std::atoi(v) == 0);
    }();
    return env_on;
}

void small_bw_hc_opt_set_override(int mode) {
    g_small_bw_hc_opt_override.store(mode, std::memory_order_relaxed);
}

int small_bw_hc_opt_get_override() {
    return g_small_bw_hc_opt_override.load(std::memory_order_relaxed);
}



// =============================================================================
// Track B1+B2: Blackwell sm_120a Large-GPU (>= 128 SMs) HC & Router+Shared Kernels
//   - B1a: 4-CTA DSM cluster fused RMSNorm + Q6_32 hc.down + silu(v/4) + block_inject
//          (64 clusters x 4 CTAs = 256 CTAs x 256t; 100% pre-wait immutable loads)
//   - B1b: 1024-CTA, 2-warp (64t), 8-val/lane A16 FP8 hc.up + 4-row parallel mix
//          (zero SMEM, zero __syncthreads(), 6.02 CTAs/SM on 170-SM RTX 5090)
//   - B2a: 256-CTA, 2-warp (64t) PDL BF16 router GEMV (exact BF16 top-8 logits)
//   - B2b: 513-CTA, 2-warp (64t), 16-val/lane uint4 MXFP8 [1024, 2048] SwiGLU + gate
//          AND 512-CTA, 2-warp (64t), 2 rows/warp, 16-val/lane uint4 [2048, 512] Down
//          (+ optional fused SharedScale sigmoid(gate_scalar[b]), zero SMEM/barriers)
// Strictly gated to large Blackwell (>= 128 SMs) with opt-out EXTENSA_BW120_HC_SHARED=0.
// Portable fallback for sm_61..sm_89 and Windows MSVC; zero 8 GB RTX 5060 impact.
// =============================================================================
namespace {

__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(CUDART_VERSION) && CUDART_VERSION >= 11400
    uint4 v;
    asm volatile("ld.global.cg.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint2 ld_cg_u2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(CUDART_VERSION) && CUDART_VERSION >= 11400
    uint2 v;
    asm volatile("ld.global.cg.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint2*>(p);
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint32_t ld_cg_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(CUDART_VERSION) && CUDART_VERSION >= 11400
    uint32_t v;
    asm volatile("ld.global.cg.L2::256B.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint32_t*>(p);
#endif
}

[[maybe_unused]] __device__ __forceinline__ float4 ld_cg_f4(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(CUDART_VERSION) && CUDART_VERSION >= 11400
    float4 v;
    asm volatile("ld.global.cg.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(CUDART_VERSION) && CUDART_VERSION >= 11400
    float v;
    asm volatile("ld.global.cg.L2::256B.f32 %0, [%1];"
                 : "=f"(v)
                 : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint8_t ld_cg_u8(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(CUDART_VERSION) && CUDART_VERSION >= 11400
    uint32_t v;
    asm volatile("ld.global.cg.L2::256B.u8 %0, [%1];"
                 : "=r"(v)
                 : "l"(p));
    return static_cast<uint8_t>(v);
#else
    return *p;
#endif
}

// Overflow-safe fast sigmoid & SiLU under --use_fast_math:
// -fabsf(x) <= 0 guarantees __expf(-fabsf(x)) in [0, 1], so 1 + e is in [1, 2] and never overflows to +Inf/NaN.
__device__ __forceinline__ float bw120_sigmoid_safe(float x) {
    const float e = __expf(-fabsf(x));
    const float r = __fdividef(1.0f, 1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float bw120_silu_safe(float x) {
    return x * bw120_sigmoid_safe(x);
}

// 2-row warp butterfly reduction: lane 0 holds sum(v0), lane 16 holds sum(v1).
__device__ __forceinline__ float warp_sum2_bw120(float v0, float v1, uint32_t lane) {
    const float cur  = (lane & 16u) ? v1 : v0;
    const float peer = __shfl_xor_sync(0xffffffffu, (lane & 16u) ? v0 : v1, 16);
    float s = cur + peer;
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
}

// 4-row warp butterfly reduction: lane 0 holds sum(v0), lane 8 sum(v1), lane 16 sum(v2), lane 24 sum(v3).
__device__ __forceinline__ float warp_sum4_bw120(float v0, float v1, float v2, float v3, uint32_t lane) {
    const float a      = (lane & 16u) ? v2 : v0;
    const float b      = (lane & 16u) ? v3 : v1;
    const float a_peer = __shfl_xor_sync(0xffffffffu, (lane & 16u) ? v0 : v2, 16);
    const float b_peer = __shfl_xor_sync(0xffffffffu, (lane & 16u) ? v1 : v3, 16);
    const float p0     = a + a_peer;
    const float p1     = b + b_peer;
    const float cur    = (lane & 8u) ? p1 : p0;
    const float peer   = __shfl_xor_sync(0xffffffffu, (lane & 8u) ? p0 : p1, 8);
    float s = cur + peer;
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
}

// B1a (B=1): 4-CTA DSM cluster fused RMSNorm (when NormMode=true) + Q6_32 hc.down [256, 8192] + silu(v/4)
// + optional BF16 block_inject [4, 8192].
// Grid: 64 clusters x 4 CTAs/cluster = 256 CTAs x 256 threads (8 warps/CTA).
// Cluster `group` owns 4 down rows (`group*4 .. +3`); CTA rank `s` owns HC stream `s` (2048 cols = 2 Q6 blocks).
// Warp `w` (0..7) owns row `j = w >> 1` and Q6 block `2*s + (w & 1)`: 1 Q6Block1024Pod/warp, 100% preloaded before pdl_wait().
// Emits full-FP32 lo_out [1, 256] (already silu(v * 0.25f)) directly into partial_dev (1 KB).
template <bool NormMode, bool HasInject, bool PdlV2>
__global__ void __launch_bounds__(256)
hc_norm_down_cluster4_q6_b1_kernel(const uint8_t* __restrict__ blocks,
                                   const float* __restrict__ r_scales,
                                   const float* __restrict__ R_or_xn,
                                   const float* __restrict__ hc_norm,
                                   float eps,
                                   float* __restrict__ xn_out,
                                   float* __restrict__ lo_out,
                                   const uint16_t* __restrict__ block_inject_bf16,
                                   float* __restrict__ inject_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;
    constexpr uint32_t kRowsAll = HasInject ? 5u : 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t group = blockIdx.x >> 2;  // 0..63
    const uint32_t s = blockIdx.x & 3u;      // cluster rank = HC stream 0..3
    const uint32_t row_base = group * 4u;
    const bool has_inject_cta = HasInject && (group < 4u);

    __shared__ __align__(16) float s_xn[kHidden];
    __shared__ float s_ss[8];
    __shared__ float s_part[4][2];
    __shared__ float s_inj_w[8];
    __shared__ float s_cta[4][kRowsAll];

    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    // Preload 100% of immutable weights BEFORE pdl_wait().
    const uint32_t j_w = warp >> 1;   // 0..3
    const uint32_t half = warp & 1u;  // 0..1
    const uint32_t blk = s * 2u + half;
    const uint32_t p = lane >> 2;     // 0..7
    const uint32_t c = lane & 3u;     // 0..3
    const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + (static_cast<size_t>(row_base + j_w) * kNblk + blk) * 800ull);
    const uint2 hi01 = ld_cg_u2(bp->hi_pair + lane);
    const uint32_t gs_w = ld_cg_u32(reinterpret_cast<const uint32_t*>(bp->gs) + p);
    const uint2 lo0 = ld_cg_u2(bp->lo + p * 8u + c);
    const uint2 lo1 = ld_cg_u2(bp->lo + p * 8u + 4u + c);

    const float r_sc_ep = (s == 0u && tid < 4u) ? ld_cg_f32(r_scales + row_base + tid) : 0.0f;

    float4 h0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 h1 = h0;
    if constexpr (NormMode) {
        const float* hp = hc_norm + static_cast<size_t>(s) * kHidden + tid * 8u;
        h0 = ld_cg_f4(hp);
        h1 = ld_cg_f4(hp + 4u);
    }

    uint4 iw = make_uint4(0u, 0u, 0u, 0u);
    if (has_inject_cta) {
        iw = ld_cg_u4(block_inject_bf16 + static_cast<size_t>(group) * kCols + static_cast<size_t>(s) * kHidden + tid * 8u);
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        ::extensa::pdl_trigger();
    }

    const float* const in_coh = PdlV2 ? pdl_coherent(R_or_xn) : R_or_xn;
    const float gs0 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((c >> 1) * 8u)) & 0xFFu));
    const float gs1 = ue4m3_to_f32(static_cast<uint8_t>((gs_w >> ((2u + (c >> 1)) * 8u)) & 0xFFu));

    const size_t stream_off = static_cast<size_t>(s) * kHidden + tid * 8u;
    const float4 in0 = PdlV2 ? ld_coherent_f4(in_coh + stream_off) : *reinterpret_cast<const float4*>(in_coh + stream_off);
    const float4 in1 = PdlV2 ? ld_coherent_f4(in_coh + stream_off + 4u) : *reinterpret_cast<const float4*>(in_coh + stream_off + 4u);

    float4 v0, v1;
    if constexpr (NormMode) {
        float ss = in0.x * in0.x + in0.y * in0.y + in0.z * in0.z + in0.w * in0.w +
                   in1.x * in1.x + in1.y * in1.y + in1.z * in1.z + in1.w * in1.w;
        ss = warp_sum(ss);
        if (lane == 0u) s_ss[warp] = ss;
        __syncthreads();
        const float tot = (s_ss[0] + s_ss[1]) + (s_ss[2] + s_ss[3]) + (s_ss[4] + s_ss[5]) + (s_ss[6] + s_ss[7]);
        const float inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(kHidden)) + eps);
        v0 = make_float4(in0.x * inv_rms * h0.x, in0.y * inv_rms * h0.y,
                         in0.z * inv_rms * h0.z, in0.w * inv_rms * h0.w);
        v1 = make_float4(in1.x * inv_rms * h1.x, in1.y * inv_rms * h1.y,
                         in1.z * inv_rms * h1.z, in1.w * inv_rms * h1.w);
        const uint32_t xn_writer = HasInject ? 4u : 0u;
        if (xn_out != nullptr && group == xn_writer) {
            *reinterpret_cast<float4*>(xn_out + stream_off) = v0;
            *reinterpret_cast<float4*>(xn_out + stream_off + 4u) = v1;
        }
    } else {
        v0 = in0;
        v1 = in1;
    }

    float4* const s_xn4 = reinterpret_cast<float4*>(s_xn);
    s_xn4[tid * 2u] = v0;
    s_xn4[tid * 2u + 1u] = v1;

    if (has_inject_cta) {
        const float2 w01 = bf16x2_to_f32x2(iw.x);
        const float2 w23 = bf16x2_to_f32x2(iw.y);
        const float2 w45 = bf16x2_to_f32x2(iw.z);
        const float2 w67 = bf16x2_to_f32x2(iw.w);
        float inj_acc = fmaf(w01.x, v0.x, fmaf(w01.y, v0.y, fmaf(w23.x, v0.z, w23.y * v0.w)));
        inj_acc = fmaf(w45.x, v1.x, fmaf(w45.y, v1.y, fmaf(w67.x, v1.z, fmaf(w67.y, v1.w, inj_acc))));
        inj_acc = warp_sum(inj_acc);
        if (lane == 0u) s_inj_w[warp] = inj_acc;
    }
    __syncthreads();

    const uint32_t xf0_4 = (half * 1024u + p * 128u + c * 16u) >> 2;
    const uint32_t xf1_4 = xf0_4 + 16u;
    const float d0 = q6_dot16_h2_f32(lo0, hi01.x, s_xn4[xf0_4 + 0u], s_xn4[xf0_4 + 1u], s_xn4[xf0_4 + 2u], s_xn4[xf0_4 + 3u]);
    const float d1 = q6_dot16_h2_f32(lo1, hi01.y, s_xn4[xf1_4 + 0u], s_xn4[xf1_4 + 1u], s_xn4[xf1_4 + 2u], s_xn4[xf1_4 + 3u]);
    const float acc = warp_sum(fmaf(d0, gs0, d1 * gs1));
    if (lane == 0u) s_part[j_w][half] = acc;
    __syncthreads();

    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
    const uint32_t rows_here = has_inject_cta ? 5u : 4u;
    if (tid < rows_here) {
        float v = 0.0f;
        if (tid < 4u) {
            v = s_part[tid][0] + s_part[tid][1];
        } else {
            v = ((s_inj_w[0] + s_inj_w[1]) + (s_inj_w[2] + s_inj_w[3])) +
                ((s_inj_w[4] + s_inj_w[5]) + (s_inj_w[6] + s_inj_w[7]));
        }
        *cl.map_shared_rank(&s_cta[s][tid], 0) = v;
    }
    cl.sync();
    if (s != 0u) return;

    if (tid < 4u) {
        const float v = ((s_cta[0][tid] + s_cta[1][tid]) + (s_cta[2][tid] + s_cta[3][tid])) * r_sc_ep;
        lo_out[row_base + tid] = bw120_silu_safe(v * 0.25f);
    }
    if (has_inject_cta && tid == 0u) {
        inject_out[group] = (s_cta[0][4] + s_cta[1][4]) + (s_cta[2][4] + s_cta[3][4]);
    }
#else
    (void) blocks; (void) r_scales; (void) R_or_xn; (void) hc_norm; (void) eps;
    (void) xn_out; (void) lo_out; (void) block_inject_bf16; (void) inject_out;
#endif
}

// B1a (B=2..8) optional PDL-chained per-stream RMSNorm prologue (4*B CTAs x 256t; 1 call/40L in verify_mode).
template <bool PdlV2>
__global__ void __launch_bounds__(256)
hc_rmsnorm_bw120_kernel(const float* __restrict__ R_in,
                        const float* __restrict__ hc_norm,
                        float eps,
                        float* __restrict__ xn_out) {
    constexpr uint32_t kHidden = 2048u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t s = blockIdx.x & 3u;
    const uint32_t t = blockIdx.x >> 2;

    const float* hp = hc_norm + static_cast<size_t>(s) * kHidden + tid * 8u;
    const float4 h0 = ld_cg_f4(hp);
    const float4 h1 = ld_cg_f4(hp + 4u);

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* const r_coh = PdlV2 ? pdl_coherent(R_in) : R_in;
    const size_t off = (static_cast<size_t>(t) * 4u + s) * kHidden + tid * 8u;
    const float4 in0 = PdlV2 ? ld_coherent_f4(r_coh + off) : *reinterpret_cast<const float4*>(r_coh + off);
    const float4 in1 = PdlV2 ? ld_coherent_f4(r_coh + off + 4u) : *reinterpret_cast<const float4*>(r_coh + off + 4u);

    __shared__ float s_ss[8];
    float ss = in0.x * in0.x + in0.y * in0.y + in0.z * in0.z + in0.w * in0.w +
               in1.x * in1.x + in1.y * in1.y + in1.z * in1.z + in1.w * in1.w;
    ss = warp_sum(ss);
    if (lane == 0u) s_ss[warp] = ss;
    __syncthreads();
    const float tot = (s_ss[0] + s_ss[1]) + (s_ss[2] + s_ss[3]) + (s_ss[4] + s_ss[5]) + (s_ss[6] + s_ss[7]);
    const float inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(kHidden)) + eps);

    *reinterpret_cast<float4*>(xn_out + off) = make_float4(
        in0.x * inv_rms * h0.x, in0.y * inv_rms * h0.y, in0.z * inv_rms * h0.z, in0.w * inv_rms * h0.w);
    *reinterpret_cast<float4*>(xn_out + off + 4u) = make_float4(
        in1.x * inv_rms * h1.x, in1.y * inv_rms * h1.y, in1.z * inv_rms * h1.z, in1.w * inv_rms * h1.w);
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// B1a (B=2..8): 8-CTA DSM cluster Tensor-Core (m16n8k16) Q6_32 hc.down [256, 8192] + silu(v/4)
// + fused BF16 block_inject [4, 8192] in clusters 0..3 (zero tail CTAs!).
// Grid: 16 clusters x 8 CTAs/cluster = 128 CTAs x 128 threads (4 warps/CTA, 1 wave on 170 SMs).
// Cluster `group` (0..15) owns 16 rows; CTA rank `sk` (0..7) owns 1 Q6Block1024Pod (1024 cols).
// Unpacks Q6 ONCE per weight for all B<=8 tokens via Tensor Core MMA, zero per-token barriers,
// zero global SplitK partial stores, emits full-FP32 lo_out [B, 256] directly into L2.
// E5 uses 32 clusters of eight rows. Split rows instead of splitting each
// dot product so the MMA and DSM addition order before SiLU stays identical.
template <bool HasInject, bool PdlV2, bool HalfTile = false>
__global__ void __launch_bounds__(128)
hc_down_cluster8_q6_tc_kernel(const uint8_t* __restrict__ blocks,
                              const float* __restrict__ r_scales,
                              const float* __restrict__ xn,
                              float* __restrict__ lo_out,
                              uint32_t batch,
                              const uint16_t* __restrict__ block_inject_bf16,
                              float* __restrict__ inject_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    constexpr uint32_t tile = HalfTile ? 8u : 16u;
    const uint32_t group = blockIdx.x >> 3;
    const uint32_t sk = blockIdx.x & 7u;     // cluster rank = Q6 block 0..7
    const uint32_t row0 = group * tile;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + (HalfTile ? 0u : 8u);
    const bool has_inject_cta = HasInject && (group < 4u);

    __shared__ float s_red[4][tile][8];
    __shared__ float s_inj_w[8][4];
    __shared__ float s_cta[8][tile][8];
    __shared__ float s_cta_inj[8][8];

    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    const auto* bp0 = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + (static_cast<size_t>(r0) * kNblk + sk) * 800ull);
    const auto* bp1 = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + (static_cast<size_t>(r1) * kNblk + sk) * 800ull);

    // Preload step 0 (50% of this CTA's Q6 weights + group scales) + row scales + inject BEFORE pdl_wait().
    // Step 1 is software-pipelined during step 0 so register count stays compact (STACK:0, high occupancy).
    const uint32_t p0 = warp;
    const uint2 hi0_0 = ld_cg_u2(bp0->hi_pair + p0 * 4u + c);
    const uint2 hi1_0 = HalfTile ? make_uint2(0u, 0u) : ld_cg_u2(bp1->hi_pair + p0 * 4u + c);
    const uint2 lo0a_0 = ld_cg_u2(bp0->lo + p0 * 8u + c);
    const uint2 lo1a_0 = HalfTile ? make_uint2(0u, 0u) : ld_cg_u2(bp1->lo + p0 * 8u + c);
    const uint2 lo0b_0 = ld_cg_u2(bp0->lo + p0 * 8u + 4u + c);
    const uint2 lo1b_0 = HalfTile ? make_uint2(0u, 0u) : ld_cg_u2(bp1->lo + p0 * 8u + 4u + c);
    const uint32_t gs0_0 = ld_cg_u32(reinterpret_cast<const uint32_t*>(bp0->gs) + p0);
    const uint32_t gs1_0 = HalfTile ? 0u : ld_cg_u32(reinterpret_cast<const uint32_t*>(bp1->gs) + p0);

    const uint32_t er = tid % tile;
    const uint32_t eb = tid / tile;
    const float r_sc_ep = (sk == 0u) ? ld_cg_f32(r_scales + row0 + er) : 0.0f;

    uint4 iw = make_uint4(0u, 0u, 0u, 0u);
    if (has_inject_cta) {
        iw = ld_cg_u4(block_inject_bf16 + static_cast<size_t>(group) * kCols + sk * 1024u + tid * 8u);
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        ::extensa::pdl_trigger();
    }
    const float* const xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

    // Issue step 1 weight loads before consuming step 0's MMAs.
    const uint32_t p1 = warp + 4u;
    const uint2 hi0_1 = ld_cg_u2(bp0->hi_pair + p1 * 4u + c);
    const uint2 hi1_1 = HalfTile ? make_uint2(0u, 0u) : ld_cg_u2(bp1->hi_pair + p1 * 4u + c);
    const uint2 lo0a_1 = ld_cg_u2(bp0->lo + p1 * 8u + c);
    const uint2 lo1a_1 = HalfTile ? make_uint2(0u, 0u) : ld_cg_u2(bp1->lo + p1 * 8u + c);
    const uint2 lo0b_1 = ld_cg_u2(bp0->lo + p1 * 8u + 4u + c);
    const uint2 lo1b_1 = HalfTile ? make_uint2(0u, 0u) : ld_cg_u2(bp1->lo + p1 * 8u + 4u + c);
    const uint32_t gs0_1 = ld_cg_u32(reinterpret_cast<const uint32_t*>(bp0->gs) + p1);
    const uint32_t gs1_1 = HalfTile ? 0u : ld_cg_u32(reinterpret_cast<const uint32_t*>(bp1->gs) + p1);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t sh_e = (c >> 1) * 8u;
    const uint32_t sh_o = (2u + (c >> 1)) * 8u;

    auto run_step = [&](uint32_t p_idx,
                        uint2 hi0, uint2 hi1,
                        uint2 lo0a, uint2 lo1a,
                        uint2 lo0b, uint2 lo1b,
                        uint32_t gs0_p, uint32_t gs1_p) {
        {
            const uint32_t k0 = sk * 1024u + p_idx * 128u;
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) {
                const float* xp = xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u;
                if constexpr (PdlV2) load_x_f16_16_clamped_coherent(xp, xv0, xv1);
                else load_x_f16_16_clamped(xp, xv0, xv1);
            }
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh_e) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh_e) & 0xFFu))));
            mma_q6_tile<HalfTile>(d, lo0a, hi0.x, sc0, lo1a, hi1.x, sc1, xv0, xv1);
        }
        {
            const uint32_t k0 = sk * 1024u + p_idx * 128u + 64u;
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) {
                const float* xp = xn_coh + static_cast<size_t>(g) * kCols + k0 + c * 16u;
                if constexpr (PdlV2) load_x_f16_16_clamped_coherent(xp, xv0, xv1);
                else load_x_f16_16_clamped(xp, xv0, xv1);
            }
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh_o) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh_o) & 0xFFu))));
            mma_q6_tile<HalfTile>(d, lo0b, hi0.y, sc0, lo1b, hi1.y, sc1, xv0, xv1);
        }
    };

    run_step(p0, hi0_0, hi1_0, lo0a_0, lo1a_0, lo0b_0, lo1b_0, gs0_0, gs1_0);
    run_step(p1, hi0_1, hi1_1, lo0a_1, lo1a_1, lo0b_1, lo1b_1, gs0_1, gs1_1);

    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    if constexpr (!HalfTile) {
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
    }

    if (has_inject_cta) {
        const float2 w01 = bf16x2_to_f32x2(iw.x);
        const float2 w23 = bf16x2_to_f32x2(iw.y);
        const float2 w45 = bf16x2_to_f32x2(iw.z);
        const float2 w67 = bf16x2_to_f32x2(iw.w);
        const uint32_t x_col = sk * 1024u + tid * 8u;
        for (uint32_t t = 0u; t < batch; ++t) {
            const float* xp = xn_coh + static_cast<size_t>(t) * kCols + x_col;
            const float4 x0 = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
            const float4 x1 = PdlV2 ? ld_coherent_f4(xp + 4u) : *reinterpret_cast<const float4*>(xp + 4u);
            float ia = fmaf(w01.x, x0.x, fmaf(w01.y, x0.y, fmaf(w23.x, x0.z, w23.y * x0.w)));
            ia = fmaf(w45.x, x1.x, fmaf(w45.y, x1.y, fmaf(w67.x, x1.z, fmaf(w67.y, x1.w, ia))));
            ia = warp_sum(ia);
            if (lane == 0u) s_inj_w[t][warp] = ia;
        }
    }
    __syncthreads();

    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
    if (eb < batch) {
        const float v = (s_red[0][er][eb] + s_red[1][er][eb]) + (s_red[2][er][eb] + s_red[3][er][eb]);
        *cl.map_shared_rank(&s_cta[sk][er][eb], 0) = v;
    }
    if (has_inject_cta && tid < batch) {
        const float iv = (s_inj_w[tid][0] + s_inj_w[tid][1]) + (s_inj_w[tid][2] + s_inj_w[tid][3]);
        *cl.map_shared_rank(&s_cta_inj[sk][tid], 0) = iv;
    }
    cl.sync();
    if (sk != 0u) return;

    if (eb < batch) {
        const float sum = ((s_cta[0][er][eb] + s_cta[1][er][eb]) + (s_cta[2][er][eb] + s_cta[3][er][eb])) +
                          ((s_cta[4][er][eb] + s_cta[5][er][eb]) + (s_cta[6][er][eb] + s_cta[7][er][eb]));
        const float q = (sum * r_sc_ep) * 0.25f;
        lo_out[static_cast<size_t>(eb) * kRows + row0 + er] = bw120_silu_safe(q);
    }
    if (has_inject_cta && tid < batch) {
        const float isum = ((s_cta_inj[0][tid] + s_cta_inj[1][tid]) + (s_cta_inj[2][tid] + s_cta_inj[3][tid])) +
                           ((s_cta_inj[4][tid] + s_cta_inj[5][tid]) + (s_cta_inj[6][tid] + s_cta_inj[7][tid]));
        inject_out[static_cast<size_t>(tid) * kHc + group] = isum;
    }
#else
    (void) blocks; (void) r_scales; (void) xn; (void) lo_out; (void) batch;
    (void) block_inject_bf16; (void) inject_out;
#endif
}

// B1b (B=1): 1024-CTA, 2-warp (64t), 8-val/lane A16 FP8 hc.up [8192, 256] + 4-row parallel GrMix.
// Zero SMEM, zero __syncthreads(), 100% pre-wait weight & scale preload, exact FP32 lo_in input.
template <bool PdlV2>
__global__ void __launch_bounds__(64)
hc_up_mix_fp8_bw120_b1_kernel(const uint8_t* __restrict__ up_data,
                              const float* __restrict__ up_scales,
                              const float* __restrict__ lo_in,
                              const float* __restrict__ xn,
                              float* __restrict__ mixed,
                              uint16_t* __restrict__ mixed_f16) {
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kLo = 256u;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d = blockIdx.x * 2u + warp;

    uint2 wq[4];
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t row = s * kHidden + d;
        wq[s] = ld_cg_u2(up_data + static_cast<size_t>(row) * kLo + lane * 8u);
    }
    const float sc = ((lane & 7u) == 0u) ? ld_cg_f32(up_scales + (lane >> 3) * kHidden + d) : 0.0f;

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* const lo_coh = PdlV2 ? pdl_coherent(lo_in) : lo_in;
    const float* const xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

    const float4 x0 = PdlV2 ? ld_coherent_f4(lo_coh + lane * 8u) : *reinterpret_cast<const float4*>(lo_coh + lane * 8u);
    const float4 x1 = PdlV2 ? ld_coherent_f4(lo_coh + lane * 8u + 4u) : *reinterpret_cast<const float4*>(lo_coh + lane * 8u + 4u);

    float raw[4];
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const float2 w01 = fp8x2_to_f32x2(static_cast<uint16_t>(wq[s].x & 0xFFFFu));
        const float2 w23 = fp8x2_to_f32x2(static_cast<uint16_t>(wq[s].x >> 16));
        const float2 w45 = fp8x2_to_f32x2(static_cast<uint16_t>(wq[s].y & 0xFFFFu));
        const float2 w67 = fp8x2_to_f32x2(static_cast<uint16_t>(wq[s].y >> 16));
        const float a0 = fmaf(w01.x, x0.x, fmaf(w01.y, x0.y, fmaf(w23.x, x0.z, w23.y * x0.w)));
        const float a1 = fmaf(w45.x, x1.x, fmaf(w45.y, x1.y, fmaf(w67.x, x1.z, w67.y * x1.w)));
        raw[s] = a0 + a1;
    }
    const float sum4 = warp_sum4_bw120(raw[0], raw[1], raw[2], raw[3], lane);
    float prod = 0.0f;
    if ((lane & 7u) == 0u) {
        const uint32_t s = lane >> 3;
        const size_t x_idx = static_cast<size_t>(s) * kHidden + d;
        const float xv = PdlV2 ? ld_coherent_f32(xn_coh + x_idx) : xn_coh[x_idx];
        prod = xv * bw120_sigmoid_safe(sum4 * sc);
    }
    const float p1 = __shfl_down_sync(0xffffffffu, prod, 8);
    const float p2 = __shfl_down_sync(0xffffffffu, prod, 16);
    const float p3 = __shfl_down_sync(0xffffffffu, prod, 24);
    if (lane == 0u) {
        const float m = 0.25f * ((prod + p1) + (p2 + p3));
        mixed[d] = m;
        if (mixed_f16 != nullptr) mixed_f16[d] = f32_to_f16_clamped(m);
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// B1b (B=2..8): 128-CTA, 4-warp (128t) Tensor-Core (m16n8k16) FP8 hc.up [8192, 256] + GrMix.
// Consumes pre-reduced FP32 lo_in [B, 256] (already silu(v/4) from hc_down_cluster8_q6_tc_kernel):
// 8x fewer partial reads and ZERO redundant silu/expf calls vs legacy SplitK=8 TC; 16x less L2 traffic
// and 1 wave vs 6 waves vs 1024-CTA SIMT at B=8. 100% of weights & scales preloaded with clean ld_cg.
template <bool PdlV2>
__global__ void __launch_bounds__(128)
hc_up_mix_fp8_tc_bw120_kernel(const uint8_t* __restrict__ up_data,
                              const float* __restrict__ up_scales,
                              const float* __restrict__ lo_in,
                              const float* __restrict__ xn,
                              float* __restrict__ mixed,
                              uint16_t* __restrict__ mixed_f16,
                              uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;  // 0..3 = HC stream
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t d_tile = blockIdx.x * 16u;
    const uint32_t d0 = d_tile + g;
    const uint32_t d1 = d_tile + g + 8u;
    const uint32_t r0 = warp * kHidden + d0;
    const uint32_t r1 = warp * kHidden + d1;

    // Preload 100% of immutable FP8 weights (8 x uint4 = 128 B/lane = 16 KB/CTA) + scales BEFORE pdl_wait().
    const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo + c * 16u;
    const uint8_t* w_r1 = w_r0 + 8u * kLo;
    uint4 w0[4], w1[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        w0[i] = ld_cg_u4(w_r0 + i * 64u);
        w1[i] = ld_cg_u4(w_r1 + i * 64u);
    }
    const float sc0 = ld_cg_f32(up_scales + r0);
    const float sc1 = ld_cg_f32(up_scales + r1);

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* const lo_coh = PdlV2 ? pdl_coherent(lo_in) : lo_in;
    const float* const xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

    alignas(16) __shared__ uint16_t s_lo[8][264];
#pragma unroll
    for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
        const uint32_t b = idx >> 6;
        const uint32_t k4 = (idx & 63u) << 2;
        if (b < batch) {
            const float* lp = lo_coh + static_cast<size_t>(b) * kLo + k4;
            const float4 lv = PdlV2 ? ld_coherent_f4(lp) : *reinterpret_cast<const float4*>(lp);
            const __half2 h01 = __floats2half2_rn(fminf(fmaxf(lv.x, -65504.0f), 65504.0f),
                                                  fminf(fmaxf(lv.y, -65504.0f), 65504.0f));
            const __half2 h23 = __floats2half2_rn(fminf(fmaxf(lv.z, -65504.0f), 65504.0f),
                                                  fminf(fmaxf(lv.w, -65504.0f), 65504.0f));
            *reinterpret_cast<uint2*>(&s_lo[b][k4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        } else {
            *reinterpret_cast<uint2*>(&s_lo[b][k4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo[g][i * 64u + c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].w >> 16)),
            xv1.z, xv1.w);
    }

    __shared__ float s_mix[4][16][9];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    if (col0 < batch) {
        const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
        const float x0 = PdlV2 ? ld_coherent_f32(xn_coh + xbase + d0) : xn_coh[xbase + d0];
        const float x1 = PdlV2 ? ld_coherent_f32(xn_coh + xbase + d1) : xn_coh[xbase + d1];
        s_mix[warp][g][col0] = x0 * bw120_sigmoid_safe(d[0] * sc0);
        s_mix[warp][g + 8u][col0] = x1 * bw120_sigmoid_safe(d[2] * sc1);
    }
    if (col1 < batch) {
        const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
        const float x0 = PdlV2 ? ld_coherent_f32(xn_coh + xbase + d0) : xn_coh[xbase + d0];
        const float x1 = PdlV2 ? ld_coherent_f32(xn_coh + xbase + d1) : xn_coh[xbase + d1];
        s_mix[warp][g][col1] = x0 * bw120_sigmoid_safe(d[1] * sc0);
        s_mix[warp][g + 8u][col1] = x1 * bw120_sigmoid_safe(d[3] * sc1);
    }
    __syncthreads();
    if constexpr (PdlV2) ::extensa::pdl_trigger();

    const uint32_t eb = tid >> 4;
    const uint32_t er = tid & 15u;
    if (eb < batch) {
        const float m = 0.25f * ((s_mix[0][er][eb] + s_mix[1][er][eb]) + (s_mix[2][er][eb] + s_mix[3][er][eb]));
        const size_t dst = static_cast<size_t>(eb) * kHidden + d_tile + er;
        mixed[dst] = m;
        if (mixed_f16 != nullptr) mixed_f16[dst] = f32_to_f16_clamped(m);
    }
}

// Track E5.1 (B=2..8): 256-CTA, 2-warp (64t) Tensor-Core (m16n8k16) FP8 hc.up [8192, 256] + GrMix.
// Each warp packs two streams into the two halves of the MMA tile.
template <bool PdlV2>
__global__ void __launch_bounds__(64)
hc_up_mix_fp8_tc_256_bw120_kernel(const uint8_t* __restrict__ up_data,
                                  const float* __restrict__ up_scales,
                                  const float* __restrict__ lo_in,
                                  const float* __restrict__ xn,
                                  float* __restrict__ mixed,
                                  uint16_t* __restrict__ mixed_f16,
                                  uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;  // 0 -> streams (0,1), 1 -> streams (2,3)
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;    // 0..7 -> hidden offset within d_tile
    const uint32_t c = lane & 3u;
    const uint32_t d_tile = blockIdx.x * 8u;
    const uint32_t d = d_tile + g;
    const uint32_t s0 = warp * 2u;
    const uint32_t s1 = s0 + 1u;
    const uint32_t r0 = s0 * kHidden + d;
    const uint32_t r1 = s1 * kHidden + d;

    // Preload 100% of immutable FP8 weights (8 KB/CTA) + scales BEFORE pdl_wait().
    const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo + c * 16u;
    const uint8_t* w_r1 = up_data + static_cast<size_t>(r1) * kLo + c * 16u;
    uint4 w0[4], w1[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        w0[i] = ld_cg_u4(w_r0 + i * 64u);
        w1[i] = ld_cg_u4(w_r1 + i * 64u);
    }
    const float sc0 = ld_cg_f32(up_scales + r0);
    const float sc1 = ld_cg_f32(up_scales + r1);

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        ::extensa::pdl_trigger();
    }
    const float* const lo_coh = PdlV2 ? pdl_coherent(lo_in) : lo_in;
    const float* const xn_coh = PdlV2 ? pdl_coherent(xn) : xn;
    alignas(16) __shared__ uint16_t s_lo[8][264];
#pragma unroll
    for (uint32_t idx = tid; idx < 8u * 64u; idx += 64u) {
        const uint32_t b = idx >> 6;
        const uint32_t k4 = (idx & 63u) << 2;
        if (b < batch) {
            const float* lp = lo_coh + static_cast<size_t>(b) * kLo + k4;
            const float4 lv = PdlV2 ? ld_coherent_f4(lp) : *reinterpret_cast<const float4*>(lp);
            const __half2 h01 = __floats2half2_rn(fminf(fmaxf(lv.x, -65504.0f), 65504.0f),
                                                  fminf(fmaxf(lv.y, -65504.0f), 65504.0f));
            const __half2 h23 = __floats2half2_rn(fminf(fmaxf(lv.z, -65504.0f), 65504.0f),
                                                  fminf(fmaxf(lv.w, -65504.0f), 65504.0f));
            *reinterpret_cast<uint2*>(&s_lo[b][k4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        } else {
            *reinterpret_cast<uint2*>(&s_lo[b][k4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float d_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo[g][i * 64u + c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];
        mma_m16n8k16_f16(d_acc,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d_acc,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d_acc,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d_acc,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0[i].w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1[i].w >> 16)),
            xv1.z, xv1.w);
    }

    __shared__ float s_mix[4][8][9];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    if (col0 < batch) {
        const size_t b0 = static_cast<size_t>(col0) * kHc * kHidden;
        const float x0 = PdlV2 ? ld_coherent_f32(xn_coh + b0 + r0) : xn_coh[b0 + r0];
        const float x1 = PdlV2 ? ld_coherent_f32(xn_coh + b0 + r1) : xn_coh[b0 + r1];
        s_mix[s0][g][col0] = x0 * bw120_sigmoid_safe(d_acc[0] * sc0);
        s_mix[s1][g][col0] = x1 * bw120_sigmoid_safe(d_acc[2] * sc1);
    }
    if (col1 < batch) {
        const size_t b1 = static_cast<size_t>(col1) * kHc * kHidden;
        const float x0 = PdlV2 ? ld_coherent_f32(xn_coh + b1 + r0) : xn_coh[b1 + r0];
        const float x1 = PdlV2 ? ld_coherent_f32(xn_coh + b1 + r1) : xn_coh[b1 + r1];
        s_mix[s0][g][col1] = x0 * bw120_sigmoid_safe(d_acc[1] * sc0);
        s_mix[s1][g][col1] = x1 * bw120_sigmoid_safe(d_acc[3] * sc1);
    }
    __syncthreads();

    const uint32_t eb = tid >> 3;  // 0..7
    const uint32_t er = tid & 7u;  // 0..7
    if (eb < batch) {
        const float m = 0.25f * ((s_mix[0][er][eb] + s_mix[1][er][eb]) + (s_mix[2][er][eb] + s_mix[3][er][eb]));
        const size_t dst = static_cast<size_t>(eb) * kHidden + d_tile + er;
        mixed[dst] = m;
        if (mixed_f16 != nullptr) mixed_f16[dst] = f32_to_f16_clamped(m);
    }
}

// B2a (B=1..4): 256-CTA, 4-warp (128t) PDL BF16 router GEMV [256, 2048] -> logits [B, 256] FP32.
// 50% of BF16 weights (chunk v = tid) preloaded before pdl_wait(); EXACT forward FMA chain
// and warp/block reduction tree matching legacy gemv_bf16_batch_block_kernel<B> bit-for-bit!
template <int B, bool PdlV2>
__global__ void __launch_bounds__(128)
router_gemv_bf16_bw120_kernel(const uint16_t* __restrict__ w_bf16,
                              const float* __restrict__ x,
                              float* __restrict__ logits) {
    static_assert(B >= 1 && B <= 8, "router_gemv_bf16_bw120_kernel requires 1 <= B <= 8");
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 2048u;

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * kCols);
    const uint4 w0 = ld_cg_u4(w_vec + tid);

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* const x_coh = PdlV2 ? pdl_coherent(x) : x;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    auto accum_chunk = [&](const uint4& wb, uint32_t v) {
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        const uint32_t k_off = v * 8u;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xp = x_coh + static_cast<size_t>(t) * kCols + k_off;
            const float4 x0 = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
            const float4 x1 = PdlV2 ? ld_coherent_f4(xp + 4u) : *reinterpret_cast<const float4*>(xp + 4u);
            float sv = acc[t];
            sv = fmaf(a0.x, x0.x, sv);
            sv = fmaf(a0.y, x0.y, sv);
            sv = fmaf(a1.x, x0.z, sv);
            sv = fmaf(a1.y, x0.w, sv);
            sv = fmaf(a2.x, x1.x, sv);
            sv = fmaf(a2.y, x1.y, sv);
            sv = fmaf(a3.x, x1.z, sv);
            sv = fmaf(a3.y, x1.w, sv);
            acc[t] = sv;
        }
    };

    accum_chunk(w0, tid);
    const uint4 w1 = ld_cg_u4(w_vec + tid + 128u);
    accum_chunk(w1, tid + 128u);
    if constexpr (PdlV2) ::extensa::pdl_trigger();

    __shared__ float smem[B][4];
#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float ws = warp_sum(acc[t]);
        if (lane == 0u) smem[t][warp] = ws;
    }
    __syncthreads();
    if (tid < 32u) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            float total = (tid < 4u) ? smem[t][tid] : 0.0f;
            total = warp_sum(total);
            if (tid == 0u) logits[static_cast<size_t>(t) * kRows + row] = total;
        }
    }
}

// B2a (B=5..8): 128-CTA, 4-warp (128t), 2 rows/CTA PDL BF16 router GEMV [256, 2048] -> logits [B, 256] FP32.
// Fits in 1 wave on 170 SMs with 2x x-activation reuse; EXACT forward FMA chain and reduction tree
// matching legacy gemv_bf16_batch_block_kernel<B> bit-for-bit (0-ULP parity on near-ties)!
template <int B, bool PdlV2>
__global__ void __launch_bounds__(128)
router_gemv_bf16_2r_bw120_kernel(const uint16_t* __restrict__ w_bf16,
                                 const float* __restrict__ x,
                                 float* __restrict__ logits) {
    static_assert(B >= 5 && B <= 8, "router_gemv_bf16_2r_bw120_kernel requires 5 <= B <= 8");
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 2048u;

    const uint32_t row0 = blockIdx.x * 2u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint4* w_vec0 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row0) * kCols);
    const uint4* w_vec1 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row0 + 1u) * kCols);
    const uint4 wa0 = ld_cg_u4(w_vec0 + tid);
    const uint4 wb0 = ld_cg_u4(w_vec1 + tid);

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* const x_coh = PdlV2 ? pdl_coherent(x) : x;

    float acc0[B], acc1[B];
#pragma unroll
    for (int t = 0; t < B; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    auto accum_pair = [&](const uint4& wa, const uint4& wb, uint32_t v) {
        const float2 a0 = bf16x2_to_f32x2(wa.x);
        const float2 a1 = bf16x2_to_f32x2(wa.y);
        const float2 a2 = bf16x2_to_f32x2(wa.z);
        const float2 a3 = bf16x2_to_f32x2(wa.w);
        const float2 b0 = bf16x2_to_f32x2(wb.x);
        const float2 b1 = bf16x2_to_f32x2(wb.y);
        const float2 b2 = bf16x2_to_f32x2(wb.z);
        const float2 b3 = bf16x2_to_f32x2(wb.w);
        const uint32_t k_off = v * 8u;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xp = x_coh + static_cast<size_t>(t) * kCols + k_off;
            const float4 x0 = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
            const float4 x1 = PdlV2 ? ld_coherent_f4(xp + 4u) : *reinterpret_cast<const float4*>(xp + 4u);
            float s0 = acc0[t];
            s0 = fmaf(a0.x, x0.x, s0); s0 = fmaf(a0.y, x0.y, s0);
            s0 = fmaf(a1.x, x0.z, s0); s0 = fmaf(a1.y, x0.w, s0);
            s0 = fmaf(a2.x, x1.x, s0); s0 = fmaf(a2.y, x1.y, s0);
            s0 = fmaf(a3.x, x1.z, s0); s0 = fmaf(a3.y, x1.w, s0);
            acc0[t] = s0;
            float s1 = acc1[t];
            s1 = fmaf(b0.x, x0.x, s1); s1 = fmaf(b0.y, x0.y, s1);
            s1 = fmaf(b1.x, x0.z, s1); s1 = fmaf(b1.y, x0.w, s1);
            s1 = fmaf(b2.x, x1.x, s1); s1 = fmaf(b2.y, x1.y, s1);
            s1 = fmaf(b3.x, x1.z, s1); s1 = fmaf(b3.y, x1.w, s1);
            acc1[t] = s1;
        }
    };

    accum_pair(wa0, wb0, tid);
    const uint4 wa1 = ld_cg_u4(w_vec0 + tid + 128u);
    const uint4 wb1 = ld_cg_u4(w_vec1 + tid + 128u);
    accum_pair(wa1, wb1, tid + 128u);
    if constexpr (PdlV2) ::extensa::pdl_trigger();

    __shared__ float smem[2][B][4];
#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float ws0 = warp_sum(acc0[t]);
        const float ws1 = warp_sum(acc1[t]);
        if (lane == 0u) {
            smem[0][t][warp] = ws0;
            smem[1][t][warp] = ws1;
        }
    }
    __syncthreads();
    if (tid < 32u) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            float t0 = (tid < 4u) ? smem[0][t][tid] : 0.0f;
            float t1 = (tid < 4u) ? smem[1][t][tid] : 0.0f;
            t0 = warp_sum(t0);
            t1 = warp_sum(t1);
            if (tid == 0u) {
                logits[static_cast<size_t>(t) * kRows + row0] = t0;
                logits[static_cast<size_t>(t) * kRows + row0 + 1u] = t1;
            }
        }
    }
}

// B2b-1 (B=1): 513-CTA, 2-warp (64t), 16-val/lane uint4 fused [1024, 2048] MXFP8 SwiGLU + shared_expert_gate.
// CTAs 0..511: 1 SwiGLU row/CTA (2 K-split warps x 2 phases of 512 = 2048; Phase 0 = 50% preloaded before pdl_wait()).
// CTA 512: shared_expert_gate [1, 2048] BF16 dot x_f32 -> gate_scalar [1].
template <bool PdlV2>
__global__ void __launch_bounds__(64)
shared_gate_up_swiglu_bw120_b1_kernel(const uint8_t* __restrict__ gate_w,
                                      const uint8_t* __restrict__ gate_sc,
                                      const uint8_t* __restrict__ up_w,
                                      const uint8_t* __restrict__ up_sc,
                                      const uint16_t* __restrict__ exp_gate_bf16,
                                      const float* __restrict__ x_f32,
                                      uint16_t* __restrict__ inter_f16,
                                      float* __restrict__ gate_scalar) {
    constexpr uint32_t kInter = 512u;
    constexpr uint32_t kNKblk = 64u;  // 2048 / 32

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_g[2];
    __shared__ float s_u[2];

    if (blockIdx.x == kInter) {
        const uint16_t* wr = exp_gate_bf16 + warp * 1024u + lane * 8u;
        const uint4 w0 = ld_cg_u4(wr);
        const uint4 w1 = ld_cg_u4(wr + 256u);
        if constexpr (PdlV2) ::extensa::pdl_wait();
        const float* const x_coh = PdlV2 ? pdl_coherent(x_f32) : x_f32;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t ph = 0u; ph < 4u; ++ph) {
            const uint4 wb = (ph == 0u) ? w0 : (ph == 1u) ? w1 : ld_cg_u4(wr + ph * 256u);
            const float2 a0 = bf16x2_to_f32x2(wb.x);
            const float2 a1 = bf16x2_to_f32x2(wb.y);
            const float2 a2 = bf16x2_to_f32x2(wb.z);
            const float2 a3 = bf16x2_to_f32x2(wb.w);
            const uint32_t k_off = warp * 1024u + ph * 256u + lane * 8u;
            const float4 x0 = PdlV2 ? ld_coherent_f4(x_coh + k_off) : *reinterpret_cast<const float4*>(x_coh + k_off);
            const float4 x1 = PdlV2 ? ld_coherent_f4(x_coh + k_off + 4u) : *reinterpret_cast<const float4*>(x_coh + k_off + 4u);
            acc = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, fmaf(a1.x, x0.z, fmaf(a1.y, x0.w, acc))));
            acc = fmaf(a2.x, x1.x, fmaf(a2.y, x1.y, fmaf(a3.x, x1.z, fmaf(a3.y, x1.w, acc))));
        }
        const float ws = warp_sum(acc);
        if (lane == 0u) s_g[warp] = ws;
        __syncthreads();
        if (tid == 0u) gate_scalar[0] = s_g[0] + s_g[1];
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        return;
    }

    const uint32_t row = blockIdx.x;
    const uint8_t* gw_r = gate_w + static_cast<size_t>(row) * 2048u;
    const uint8_t* gs_r = gate_sc + static_cast<size_t>(row) * kNKblk;
    const uint8_t* uw_r = up_w + static_cast<size_t>(row) * 2048u;
    const uint8_t* us_r = up_sc + static_cast<size_t>(row) * kNKblk;

    const uint32_t k0_base = warp * 1024u + lane * 16u;
    const uint32_t blk0 = (warp * 32u) + (lane >> 1);
    const uint4 wg0 = ld_cg_u4(gw_r + k0_base);
    const uint4 wu0 = ld_cg_u4(uw_r + k0_base);
    const uint8_t sg0 = ld_cg_u8(gs_r + blk0);
    const uint8_t su0 = ld_cg_u8(us_r + blk0);

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        ::extensa::pdl_trigger();
    }
    const float* const x_coh = PdlV2 ? pdl_coherent(x_f32) : x_f32;

    float acc_g = 0.0f, acc_u = 0.0f;
    auto accum_half8 = [&](uint32_t wg_lo, uint32_t wg_hi, uint32_t wu_lo, uint32_t wu_hi,
                           float sc_g, float sc_u, uint32_t k_off) {
        const float2 g01 = fp8x2_to_f32x2(static_cast<uint16_t>(wg_lo & 0xFFFFu));
        const float2 g23 = fp8x2_to_f32x2(static_cast<uint16_t>(wg_lo >> 16));
        const float2 g45 = fp8x2_to_f32x2(static_cast<uint16_t>(wg_hi & 0xFFFFu));
        const float2 g67 = fp8x2_to_f32x2(static_cast<uint16_t>(wg_hi >> 16));
        const float2 u01 = fp8x2_to_f32x2(static_cast<uint16_t>(wu_lo & 0xFFFFu));
        const float2 u23 = fp8x2_to_f32x2(static_cast<uint16_t>(wu_lo >> 16));
        const float2 u45 = fp8x2_to_f32x2(static_cast<uint16_t>(wu_hi & 0xFFFFu));
        const float2 u67 = fp8x2_to_f32x2(static_cast<uint16_t>(wu_hi >> 16));
        const float4 x0 = PdlV2 ? ld_coherent_f4(x_coh + k_off) : *reinterpret_cast<const float4*>(x_coh + k_off);
        const float4 x1 = PdlV2 ? ld_coherent_f4(x_coh + k_off + 4u) : *reinterpret_cast<const float4*>(x_coh + k_off + 4u);
        const float dg = fmaf(g01.x, x0.x, fmaf(g01.y, x0.y, fmaf(g23.x, x0.z, fmaf(g23.y, x0.w,
                         fmaf(g45.x, x1.x, fmaf(g45.y, x1.y, fmaf(g67.x, x1.z, g67.y * x1.w)))))));
        const float du = fmaf(u01.x, x0.x, fmaf(u01.y, x0.y, fmaf(u23.x, x0.z, fmaf(u23.y, x0.w,
                         fmaf(u45.x, x1.x, fmaf(u45.y, x1.y, fmaf(u67.x, x1.z, u67.y * x1.w)))))));
        acc_g = fmaf(dg, sc_g, acc_g);
        acc_u = fmaf(du, sc_u, acc_u);
    };

    {
        const float sc_g = ue8m0_to_f32(sg0);
        const float sc_u = ue8m0_to_f32(su0);
        accum_half8(wg0.x, wg0.y, wu0.x, wu0.y, sc_g, sc_u, k0_base);
        accum_half8(wg0.z, wg0.w, wu0.z, wu0.w, sc_g, sc_u, k0_base + 8u);
    }
    {
        const uint32_t k1_base = k0_base + 512u;
        const uint32_t blk1 = blk0 + 16u;
        const uint4 wg1 = ld_cg_u4(gw_r + k1_base);
        const uint4 wu1 = ld_cg_u4(uw_r + k1_base);
        const float sc_g = ue8m0_to_f32(ld_cg_u8(gs_r + blk1));
        const float sc_u = ue8m0_to_f32(ld_cg_u8(us_r + blk1));
        accum_half8(wg1.x, wg1.y, wu1.x, wu1.y, sc_g, sc_u, k1_base);
        accum_half8(wg1.z, wg1.w, wu1.z, wu1.w, sc_g, sc_u, k1_base + 8u);
    }

    const float sum2 = warp_sum2_bw120(acc_g, acc_u, lane);
    if (lane == 0u) s_g[warp] = sum2;
    if (lane == 16u) s_u[warp] = sum2;
    __syncthreads();
    if (tid == 0u) {
        const float g = s_g[0] + s_g[1];
        const float u = s_u[0] + s_u[1];
        inter_f16[row] = f32_to_f16_clamped(bw120_silu_safe(g) * u);
    }
}

// B2b-2 (B=1): 512-CTA, 2-warp (64t), 2 rows/warp, 16-val/lane uint4 MXFP8 [2048, 512] Down (+ optional SharedScale).
template <bool ApplyScale, bool PdlV2>
__global__ void __launch_bounds__(64)
shared_down_scale_bw120_b1_kernel(const uint8_t* __restrict__ down_w,
                                  const uint8_t* __restrict__ down_sc,
                                  const uint16_t* __restrict__ inter_f16,
                                  const float* __restrict__ gate_scalar,
                                  float* __restrict__ out) {
    constexpr uint32_t kCols = 512u;
    constexpr uint32_t kNKblk = 16u;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = blockIdx.x * 4u + warp * 2u;
    const uint32_t row1 = row0 + 1u;
    const uint32_t k_off = lane * 16u;
    const uint32_t blk = lane >> 1;

    const uint4 w0 = ld_cg_u4(down_w + static_cast<size_t>(row0) * kCols + k_off);
    const uint4 w1 = ld_cg_u4(down_w + static_cast<size_t>(row1) * kCols + k_off);
    const uint8_t s0 = ld_cg_u8(down_sc + static_cast<size_t>(row0) * kNKblk + blk);
    const uint8_t s1 = ld_cg_u8(down_sc + static_cast<size_t>(row1) * kNKblk + blk);

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const uint16_t* const x16_coh = PdlV2 ? pdl_coherent(inter_f16) : inter_f16;
    const float* const gs_coh = (ApplyScale && PdlV2) ? pdl_coherent(gate_scalar) : gate_scalar;

    const float sc0 = ue8m0_to_f32(s0);
    const float sc1 = ue8m0_to_f32(s1);
    float acc0 = 0.0f, acc1 = 0.0f;

    auto accum_half8 = [&](uint32_t w0_lo, uint32_t w0_hi, uint32_t w1_lo, uint32_t w1_hi, uint32_t ko) {
        const float2 a01 = fp8x2_to_f32x2(static_cast<uint16_t>(w0_lo & 0xFFFFu));
        const float2 a23 = fp8x2_to_f32x2(static_cast<uint16_t>(w0_lo >> 16));
        const float2 a45 = fp8x2_to_f32x2(static_cast<uint16_t>(w0_hi & 0xFFFFu));
        const float2 a67 = fp8x2_to_f32x2(static_cast<uint16_t>(w0_hi >> 16));
        const float2 b01 = fp8x2_to_f32x2(static_cast<uint16_t>(w1_lo & 0xFFFFu));
        const float2 b23 = fp8x2_to_f32x2(static_cast<uint16_t>(w1_lo >> 16));
        const float2 b45 = fp8x2_to_f32x2(static_cast<uint16_t>(w1_hi & 0xFFFFu));
        const float2 b67 = fp8x2_to_f32x2(static_cast<uint16_t>(w1_hi >> 16));
        const uint4 xv = PdlV2 ? ld_coherent_u4(x16_coh + ko) : *reinterpret_cast<const uint4*>(x16_coh + ko);
        const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 x45 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 x67 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
        const float d0 = fmaf(a01.x, x01.x, fmaf(a01.y, x01.y, fmaf(a23.x, x23.x, fmaf(a23.y, x23.y,
                         fmaf(a45.x, x45.x, fmaf(a45.y, x45.y, fmaf(a67.x, x67.x, a67.y * x67.y)))))));
        const float d1 = fmaf(b01.x, x01.x, fmaf(b01.y, x01.y, fmaf(b23.x, x23.x, fmaf(b23.y, x23.y,
                         fmaf(b45.x, x45.x, fmaf(b45.y, x45.y, fmaf(b67.x, x67.x, b67.y * x67.y)))))));
        acc0 = fmaf(d0, sc0, acc0);
        acc1 = fmaf(d1, sc1, acc1);
    };

    accum_half8(w0.x, w0.y, w1.x, w1.y, k_off);
    accum_half8(w0.z, w0.w, w1.z, w1.w, k_off + 8u);

    const float sum2 = warp_sum2_bw120(acc0, acc1, lane);
    if (lane == 0u || lane == 16u) {
        float val = sum2;
        if constexpr (ApplyScale) {
            const float gs = PdlV2 ? ld_coherent_f32(gs_coh) : gs_coh[0];
            val *= bw120_sigmoid_safe(gs);
        }
        out[(lane == 0u) ? row0 : row1] = val;
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// Helper for B2b (B=2..8) when x_f16_dev is provided but !x_f16_ready: tiny PDL-chained F32 -> F16 converter.
template <bool PdlV2>
__global__ void __launch_bounds__(256)
bw120_f32_to_f16_vec_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, uint32_t total) {
    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* const src_coh = PdlV2 ? pdl_coherent(src) : src;
    const uint32_t idx4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (idx4 + 3u < total) {
        const float4 v = PdlV2 ? ld_coherent_f4(src_coh + idx4) : *reinterpret_cast<const float4*>(src_coh + idx4);
        const __half2 h01 = __floats2half2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f),
                                              fminf(fmaxf(v.y, -65504.0f), 65504.0f));
        const __half2 h23 = __floats2half2_rn(fminf(fmaxf(v.z, -65504.0f), 65504.0f),
                                              fminf(fmaxf(v.w, -65504.0f), 65504.0f));
        *reinterpret_cast<uint2*>(dst + idx4) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// B2b-1 (B=2..8): 4-CTA DSM cluster Tensor-Core (m16n8k16) fused MXFP8 [512, 2048] Gate+Up+SwiGLU
// + fused BF16 shared_expert_gate [1, 2048] in Cluster 0 (ZERO global partials, ZERO 3rd reduce launch!).
// Grid: 32 clusters x 4 CTAs/cluster = 128 CTAs x 128 threads (1 wave on 170 SMs; no SM starvation of aux stream!).
// Cluster `tile` (0..31) owns 16 SwiGLU rows; CTA rank `q` (0..3): q=0,1 Gate K-halves, q=2,3 Up K-halves.
template <bool XFromF32, bool PdlV2>
__global__ void __launch_bounds__(128)
shared_gate_up_swiglu_cluster4_tc_kernel(const uint8_t* __restrict__ gate_w,
                                         const uint8_t* __restrict__ gate_sc,
                                         const uint8_t* __restrict__ up_w,
                                         const uint8_t* __restrict__ up_sc,
                                         const uint16_t* __restrict__ exp_gate_bf16,
                                         const float* __restrict__ x_f32,
                                         const uint16_t* __restrict__ x_f16,
                                         uint16_t* __restrict__ inter_f16,
                                         float* __restrict__ gate_scalar,
                                         uint32_t batch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    constexpr uint32_t kInter = 512u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kNKblk = 64u;
    constexpr uint32_t kHalfKblk = 32u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t tile = blockIdx.x >> 2;  // 0..31
    const uint32_t q = blockIdx.x & 3u;     // 0=g_lo, 1=g_hi, 2=u_lo, 3=u_hi
    const bool is_up = (q >= 2u);
    const uint32_t sk = q & 1u;
    const uint32_t row0 = tile * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const uint32_t blk_beg = sk * kHalfKblk;
    const uint32_t blk_end = blk_beg + kHalfKblk;
    const bool has_sg = (tile == 0u);

    __shared__ float s_red[4][16][8];
    __shared__ float s_sg[8][4];
    __shared__ float s_cta[4][16][8];
    __shared__ float s_cta_sg[4][8];

    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    const uint8_t* w_base = is_up ? up_w : gate_w;
    const uint8_t* s_base = is_up ? up_sc : gate_sc;
    const uint8_t* w_r0 = w_base + static_cast<size_t>(r0) * kHidden;
    const uint8_t* w_r1 = w_base + static_cast<size_t>(r1) * kHidden;
    const uint8_t* s_r0 = s_base + static_cast<size_t>(r0) * kNKblk;
    const uint8_t* s_r1 = s_base + static_cast<size_t>(r1) * kNKblk;

    // Preload step 0 MXFP8 weights & scales + Cluster-0 shared_expert_gate BF16 BEFORE pdl_wait().
    const uint32_t blk0 = blk_beg + warp;
    uint2 w0_cur = ld_cg_u2(w_r0 + (blk0 << 5) + c * 8u);
    uint2 w1_cur = ld_cg_u2(w_r1 + (blk0 << 5) + c * 8u);
    uint8_t s0_cur = ld_cg_u8(s_r0 + blk0);
    uint8_t s1_cur = ld_cg_u8(s_r1 + blk0);
    uint2 sg_wb = has_sg ? ld_cg_u2(exp_gate_bf16 + q * 512u + tid * 4u) : make_uint2(0u, 0u);

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        ::extensa::pdl_trigger();
    }
    const float* const x32_coh = PdlV2 ? pdl_coherent(x_f32) : x_f32;
    const uint16_t* const x16_coh = (!XFromF32 && PdlV2) ? pdl_coherent(x_f16) : x_f16;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = blk0; blk < blk_end; blk += 4u) {
        uint2 w0_nxt = w0_cur, w1_nxt = w1_cur;
        uint8_t s0_nxt = s0_cur, s1_nxt = s1_cur;
        const uint32_t next_blk = blk + 4u;
        if (next_blk < blk_end) {
            const uint32_t kn = next_blk << 5;
            w0_nxt = ld_cg_u2(w_r0 + kn + c * 8u);
            w1_nxt = ld_cg_u2(w_r1 + kn + c * 8u);
            s0_nxt = ld_cg_u8(s_r0 + next_blk);
            s1_nxt = ld_cg_u8(s_r1 + next_blk);
        }

        const uint32_t a0_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0_cur.x & 0xFFFFu));
        const uint32_t a1_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1_cur.x & 0xFFFFu));
        const uint32_t a2_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0_cur.x >> 16));
        const uint32_t a3_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1_cur.x >> 16));

        const uint32_t a0_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0_cur.y & 0xFFFFu));
        const uint32_t a1_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1_cur.y & 0xFFFFu));
        const uint32_t a2_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0_cur.y >> 16));
        const uint32_t a3_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1_cur.y >> 16));

        const float sc0 = ue8m0_to_f32(s0_cur);
        const float sc1 = ue8m0_to_f32(s1_cur);

        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (g < batch) {
            if constexpr (XFromF32) {
                const float* xp = x32_coh + static_cast<size_t>(g) * kHidden + (blk << 5) + c * 8u;
                const float4 f0 = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
                const float4 f1 = PdlV2 ? ld_coherent_f4(xp + 4u) : *reinterpret_cast<const float4*>(xp + 4u);
                const __half2 h01 = __floats2half2_rn(fminf(fmaxf(f0.x, -65504.0f), 65504.0f),
                                                      fminf(fmaxf(f0.y, -65504.0f), 65504.0f));
                const __half2 h23 = __floats2half2_rn(fminf(fmaxf(f0.z, -65504.0f), 65504.0f),
                                                      fminf(fmaxf(f0.w, -65504.0f), 65504.0f));
                const __half2 h45 = __floats2half2_rn(fminf(fmaxf(f1.x, -65504.0f), 65504.0f),
                                                      fminf(fmaxf(f1.y, -65504.0f), 65504.0f));
                const __half2 h67 = __floats2half2_rn(fminf(fmaxf(f1.z, -65504.0f), 65504.0f),
                                                      fminf(fmaxf(f1.w, -65504.0f), 65504.0f));
                xv = make_uint4(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23),
                                *reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
            } else {
                const uint16_t* xp = x16_coh + static_cast<size_t>(g) * kHidden + (blk << 5) + c * 8u;
                xv = PdlV2 ? ld_coherent_u4(xp) : *reinterpret_cast<const uint4*>(xp);
            }
        }
        float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_m16n8k16_f16(t, a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
        mma_m16n8k16_f16(t, a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
        d[0] = fmaf(t[0], sc0, d[0]);
        d[1] = fmaf(t[1], sc0, d[1]);
        d[2] = fmaf(t[2], sc1, d[2]);
        d[3] = fmaf(t[3], sc1, d[3]);

        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
        s0_cur = s0_nxt;
        s1_cur = s1_nxt;
    }

    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];

    if (has_sg) {
        const float2 w01 = bf16x2_to_f32x2(sg_wb.x);
        const float2 w23 = bf16x2_to_f32x2(sg_wb.y);
        const uint32_t k_sg = q * 512u + tid * 4u;
        for (uint32_t b = 0u; b < batch; ++b) {
            const float* xp = x32_coh + static_cast<size_t>(b) * kHidden + k_sg;
            const float4 xv = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
            float sa = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, w23.y * xv.w)));
            sa = warp_sum(sa);
            if (lane == 0u) s_sg[b][warp] = sa;
        }
    }
    __syncthreads();

    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
    const uint32_t eb = tid >> 4;
    const uint32_t er = tid & 15u;
    if (eb < batch) {
        const float v = (s_red[0][er][eb] + s_red[1][er][eb]) + (s_red[2][er][eb] + s_red[3][er][eb]);
        *cl.map_shared_rank(&s_cta[q][er][eb], 0) = v;
    }
    if (has_sg && tid < batch) {
        const float sv = (s_sg[tid][0] + s_sg[tid][1]) + (s_sg[tid][2] + s_sg[tid][3]);
        *cl.map_shared_rank(&s_cta_sg[q][tid], 0) = sv;
    }
    cl.sync();
    if (q != 0u) return;

    if (eb < batch) {
        const float gv = s_cta[0][er][eb] + s_cta[1][er][eb];
        const float uv = s_cta[2][er][eb] + s_cta[3][er][eb];
        inter_f16[static_cast<size_t>(eb) * kInter + row0 + er] = f32_to_f16_clamped(bw120_silu_safe(gv) * uv);
    }
    if (has_sg && tid < batch) {
        gate_scalar[tid] = (s_cta_sg[0][tid] + s_cta_sg[1][tid]) + (s_cta_sg[2][tid] + s_cta_sg[3][tid]);
    }
#else
    (void) gate_w; (void) gate_sc; (void) up_w; (void) up_sc; (void) exp_gate_bf16;
    (void) x_f32; (void) x_f16; (void) inter_f16; (void) gate_scalar; (void) batch;
#endif
}

// B2b-2 (B=2..8): 128-CTA, 4-warp (128t) Tensor-Core (m16n8k16) MXFP8 [2048, 512] Down (+ optional SharedScale).
// 100% of down weights & UE8M0 scales preloaded with clean ld_cg BEFORE pdl_wait() (no evict_first).
template <bool ApplyScale, bool PdlV2>
__global__ void __launch_bounds__(128)
shared_down_scale_tc_bw120_kernel(const uint8_t* __restrict__ down_w,
                                  const uint8_t* __restrict__ down_sc,
                                  const uint16_t* __restrict__ inter_f16,
                                  const float* __restrict__ gate_scalar,
                                  float* __restrict__ out,
                                  uint32_t batch) {
    constexpr uint32_t kRows = 2048u;
    constexpr uint32_t kCols = 512u;
    constexpr uint32_t kNKblk = 16u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;

    const uint8_t* w_r0 = down_w + static_cast<size_t>(r0) * kCols;
    const uint8_t* w_r1 = down_w + static_cast<size_t>(r1) * kCols;
    const uint8_t* s_r0 = down_sc + static_cast<size_t>(r0) * kNKblk;
    const uint8_t* s_r1 = down_sc + static_cast<size_t>(r1) * kNKblk;

    // Preload 100% of K=512 down weights & UE8M0 scales BEFORE pdl_wait().
    uint2 w0_pre[4], w1_pre[4];
    uint8_t s0_pre[4], s1_pre[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t blk = warp + i * 4u;
        const uint32_t k0 = blk << 5;
        w0_pre[i] = ld_cg_u2(w_r0 + k0 + c * 8u);
        w1_pre[i] = ld_cg_u2(w_r1 + k0 + c * 8u);
        s0_pre[i] = ld_cg_u8(s_r0 + blk);
        s1_pre[i] = ld_cg_u8(s_r1 + blk);
    }

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const uint16_t* const x16_coh = PdlV2 ? pdl_coherent(inter_f16) : inter_f16;
    const float* const gs_coh = (ApplyScale && PdlV2) ? pdl_coherent(gate_scalar) : gate_scalar;
    const uint16_t* const x_g = (g < batch) ? (x16_coh + static_cast<size_t>(g) * kCols) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t blk = warp + i * 4u;
        const uint2 w0 = w0_pre[i];
        const uint2 w1 = w1_pre[i];
        const uint32_t a0_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu));
        const uint32_t a1_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu));
        const uint32_t a2_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16));
        const uint32_t a3_0 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16));
        const uint32_t a0_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu));
        const uint32_t a1_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu));
        const uint32_t a2_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16));
        const uint32_t a3_1 = fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16));
        const float sc0 = ue8m0_to_f32(s0_pre[i]);
        const float sc1 = ue8m0_to_f32(s1_pre[i]);
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (x_g != nullptr) {
            const uint16_t* xp = x_g + (blk << 5) + c * 8u;
            xv = PdlV2 ? ld_coherent_u4(xp) : *reinterpret_cast<const uint4*>(xp);
        }
        float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_m16n8k16_f16(t, a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
        mma_m16n8k16_f16(t, a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
        d[0] = fmaf(t[0], sc0, d[0]);
        d[1] = fmaf(t[1], sc0, d[1]);
        d[2] = fmaf(t[2], sc1, d[2]);
        d[3] = fmaf(t[3], sc1, d[3]);
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();
    if constexpr (PdlV2) ::extensa::pdl_trigger();

    const uint32_t eb = tid >> 4;
    const uint32_t er = tid & 15u;
    if (eb < batch) {
        float val = (s_red[0][er][eb] + s_red[1][er][eb]) + (s_red[2][er][eb] + s_red[3][er][eb]);
        if constexpr (ApplyScale) {
            const float gs = PdlV2 ? ld_coherent_f32(gs_coh + eb) : gs_coh[eb];
            val *= bw120_sigmoid_safe(gs);
        }
        out[static_cast<size_t>(eb) * kRows + row0 + er] = val;
    }
}

std::atomic<int> g_bw120_hc_shared_override{-1};

bool bw120_cluster4_supported() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    constexpr int kMaxCachedDevs = 16;
    static std::atomic<int> cached[kMaxCachedDevs]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < kMaxCachedDevs) {
        const int v = cached[dev].load(std::memory_order_acquire);
        if (v != 0) return v > 0;
    }
    int major = 0, cl_ok = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&cl_ok, cudaDevAttrClusterLaunch, dev);
    cudaFuncAttributes fa{};
    const void* fn = reinterpret_cast<const void*>(hc_norm_down_cluster4_q6_b1_kernel<false, false, true>);
    int result = -1;
    if (cudaFuncGetAttributes(&fa, fn) == cudaSuccess) {
        result = (major >= 9 && cl_ok != 0 && fa.binaryVersion >= 90) ? 1 : -1;
    } else {
        (void) cudaGetLastError();
    }
    if (dev < kMaxCachedDevs) {
        cached[dev].store(result, std::memory_order_release);
    }
    return result > 0;
#else
    return false;
#endif
}

bool bw120_cluster8_supported() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    constexpr int kMaxCachedDevs = 16;
    static std::atomic<int> cached[kMaxCachedDevs]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < kMaxCachedDevs) {
        const int v = cached[dev].load(std::memory_order_acquire);
        if (v != 0) return v > 0;
    }
    int result = -1;
    if (bw120_cluster4_supported()) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(128u);
        cfg.blockDim = dim3(128u);
        cfg.dynamicSmemBytes = 0;
        int max_cl = 0;
        if (cudaOccupancyMaxPotentialClusterSize(&max_cl, hc_down_cluster8_q6_tc_kernel<true, true>, &cfg) == cudaSuccess) {
            result = (max_cl >= 8) ? 1 : -1;
        } else {
            (void) cudaGetLastError();
        }
    }
    if (dev < kMaxCachedDevs) {
        cached[dev].store(result, std::memory_order_release);
    }
    return result > 0;
#else
    return false;
#endif
}

template <bool NormMode, bool HasInject, bool PdlV2>
bool launch_hc_bw120_b1(const Q6Matrix& down,
                        const Fp8Matrix& up,
                        const float* R_or_xn_dev,
                        const float* hc_norm_dev,
                        float eps,
                        float* xn_out_dev,
                        float* lo_scratch_dev,
                        float* mixed_dev,
                        const uint16_t* block_inject_bf16,
                        float* inject_out_dev,
                        uint16_t* mixed_f16_dev,
                        cudaStream_t cs,
                        std::string& err) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(256u);  // 64 clusters x 4 CTAs
    cfg.blockDim = dim3(256u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = cs;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {4, 1, 1};
    int num_attrs = 1;
    if constexpr (PdlV2) {
        if (::extensa::pdl_enabled()) {
            attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attrs[1].val.programmaticStreamSerializationAllowed = 1;
            num_attrs = 2;
        }
    }
    cfg.attrs = attrs;
    cfg.numAttrs = num_attrs;
    const cudaError_t e1 = cudaLaunchKernelEx(
        &cfg, hc_norm_down_cluster4_q6_b1_kernel<NormMode, HasInject, PdlV2>,
        down.blocks, down.row_scales, R_or_xn_dev, hc_norm_dev, eps,
        xn_out_dev, lo_scratch_dev, block_inject_bf16, inject_out_dev);
    if (e1 != cudaSuccess) {
        err = std::string("hc_norm_down_cluster4_q6_b1 launch: ") + cudaGetErrorString(e1);
        return false;
    }
    const float* xn_for_up = NormMode ? xn_out_dev : R_or_xn_dev;
    if constexpr (PdlV2) {
        return ::extensa::pdl_launch("hc_up_mix_fp8_bw120_b1", err,
                                     hc_up_mix_fp8_bw120_b1_kernel<true>,
                                     dim3(1024u), dim3(64u), 0, cs,
                                     up.data, up.row_scales,
                                     static_cast<const float*>(lo_scratch_dev),
                                     xn_for_up, mixed_dev, mixed_f16_dev);
    }
    hc_up_mix_fp8_bw120_b1_kernel<false><<<dim3(1024u), dim3(64u), 0, cs>>>(
        up.data, up.row_scales, static_cast<const float*>(lo_scratch_dev), xn_for_up, mixed_dev, mixed_f16_dev);
    const cudaError_t e2 = cudaGetLastError();
    if (e2 != cudaSuccess) {
        err = std::string("hc_up_mix_fp8_bw120_b1 launch: ") + cudaGetErrorString(e2);
        return false;
    }
    return true;
#else
    (void) down; (void) up; (void) R_or_xn_dev; (void) hc_norm_dev; (void) eps;
    (void) xn_out_dev; (void) lo_scratch_dev; (void) mixed_dev;
    (void) block_inject_bf16; (void) inject_out_dev; (void) mixed_f16_dev; (void) cs;
    err = "hc_norm_down_cluster4_q6_b1 requires CUDA 12+";
    return false;
#endif
}

template <bool NormMode, bool HasInject, bool PdlV2>
bool launch_hc_bw120_batch_tc(const Q6Matrix& down,
                              const Fp8Matrix& up,
                              const float* R_or_xn_dev,
                              const float* hc_norm_dev,
                              float eps,
                              float* xn_out_dev,
                              float* lo_scratch_dev,
                              float* mixed_dev,
                              uint32_t batch,
                              const uint16_t* block_inject_bf16,
                              float* inject_out_dev,
                              uint16_t* mixed_f16_dev,
                              cudaStream_t cs,
                              std::string& err) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if constexpr (NormMode) {
        if constexpr (PdlV2) {
            if (!::extensa::pdl_launch("hc_rmsnorm_bw120", err, hc_rmsnorm_bw120_kernel<true>,
                                       dim3(4u * batch), dim3(256u), 0, cs,
                                       R_or_xn_dev, hc_norm_dev, eps, xn_out_dev)) {
                return false;
            }
        } else {
            hc_rmsnorm_bw120_kernel<false><<<dim3(4u * batch), dim3(256u), 0, cs>>>(
                R_or_xn_dev, hc_norm_dev, eps, xn_out_dev);
            const cudaError_t en = cudaGetLastError();
            if (en != cudaSuccess) {
                err = std::string("hc_rmsnorm_bw120 launch: ") + cudaGetErrorString(en);
                return false;
            }
        }
    }
    const float* xn_in = NormMode ? xn_out_dev : R_or_xn_dev;
    const bool e5 = bw120_e5_t8_enabled();
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(e5 ? 256u : 128u);
    cfg.blockDim = dim3(128u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = cs;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {8, 1, 1};
    int num_attrs = 1;
    if constexpr (PdlV2) {
        if (::extensa::pdl_enabled()) {
            attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attrs[1].val.programmaticStreamSerializationAllowed = 1;
            num_attrs = 2;
        }
    }
    cfg.attrs = attrs;
    cfg.numAttrs = num_attrs;
    const cudaError_t e1 = cudaLaunchKernelEx(
        &cfg, e5 ? hc_down_cluster8_q6_tc_kernel<HasInject, PdlV2, true>
                 : hc_down_cluster8_q6_tc_kernel<HasInject, PdlV2, false>,
        down.blocks, down.row_scales, xn_in, lo_scratch_dev, batch,
        block_inject_bf16, inject_out_dev);
    if (e1 != cudaSuccess) {
        err = std::string("hc_down_cluster8_q6_tc launch: ") + cudaGetErrorString(e1);
        return false;
    }
    if (e5) {
        if constexpr (PdlV2) {
            return ::extensa::pdl_launch("hc_up_mix_fp8_tc_256_bw120", err,
                                         hc_up_mix_fp8_tc_256_bw120_kernel<true>,
                                         dim3(256u), dim3(64u), 0, cs,
                                         up.data, up.row_scales,
                                         static_cast<const float*>(lo_scratch_dev),
                                         xn_in, mixed_dev, mixed_f16_dev, batch);
        }
        hc_up_mix_fp8_tc_256_bw120_kernel<false><<<dim3(256u), dim3(64u), 0, cs>>>(
            up.data, up.row_scales, static_cast<const float*>(lo_scratch_dev),
            xn_in, mixed_dev, mixed_f16_dev, batch);
        const cudaError_t e2 = cudaGetLastError();
        if (e2 != cudaSuccess) {
            err = std::string("hc_up_mix_fp8_tc_256_bw120 launch: ") + cudaGetErrorString(e2);
            return false;
        }
        return true;
    }
    if constexpr (PdlV2) {
        return ::extensa::pdl_launch("hc_up_mix_fp8_tc_bw120", err,
                                     hc_up_mix_fp8_tc_bw120_kernel<true>,
                                     dim3(128u), dim3(128u), 0, cs,
                                     up.data, up.row_scales,
                                     static_cast<const float*>(lo_scratch_dev),
                                     xn_in, mixed_dev, mixed_f16_dev, batch);
    }
    hc_up_mix_fp8_tc_bw120_kernel<false><<<dim3(128u), dim3(128u), 0, cs>>>(
        up.data, up.row_scales, static_cast<const float*>(lo_scratch_dev),
        xn_in, mixed_dev, mixed_f16_dev, batch);
    const cudaError_t e2 = cudaGetLastError();
    if (e2 != cudaSuccess) {
        err = std::string("hc_up_mix_fp8_tc_bw120 launch: ") + cudaGetErrorString(e2);
        return false;
    }
    return true;
#else
    (void) down; (void) up; (void) R_or_xn_dev; (void) hc_norm_dev; (void) eps;
    (void) xn_out_dev; (void) lo_scratch_dev; (void) mixed_dev; (void) batch;
    (void) block_inject_bf16; (void) inject_out_dev; (void) mixed_f16_dev; (void) cs;
    err = "hc_down_cluster8_q6_tc requires CUDA 12+";
    return false;
#endif
}

template <bool NormMode, bool HasInject, bool PdlV2>
bool dispatch_hc_bw120(const Q6Matrix& down,
                       const Fp8Matrix& up,
                       const float* R_or_xn_dev,
                       const float* hc_norm_dev,
                       float eps,
                       float* xn_out_dev,
                       float* lo_scratch_dev,
                       float* mixed_dev,
                       uint32_t batch,
                       const uint16_t* block_inject_bf16,
                       float* inject_out_dev,
                       uint16_t* mixed_f16_dev,
                       cudaStream_t cs,
                       std::string& err) {
    if (batch == 1u) {
        return launch_hc_bw120_b1<NormMode, HasInject, PdlV2>(
            down, up, R_or_xn_dev, hc_norm_dev, eps, xn_out_dev, lo_scratch_dev, mixed_dev,
            block_inject_bf16, inject_out_dev, mixed_f16_dev, cs, err);
    }
    return launch_hc_bw120_batch_tc<NormMode, HasInject, PdlV2>(
        down, up, R_or_xn_dev, hc_norm_dev, eps, xn_out_dev, lo_scratch_dev, mixed_dev, batch,
        block_inject_bf16, inject_out_dev, mixed_f16_dev, cs, err);
}

}  // namespace

bool bw120_hc_shared_dispatch_active(bool large_blackwell, bool is_sm61, int env_val, int override_val) {
    if (!large_blackwell || is_sm61) return false;
    if (override_val >= 0) return override_val != 0;
    return env_val != 0;
}

bool bw120_hc_shared_enabled() {
    static const int env_val = [] {
        const char* v = std::getenv("EXTENSA_BW120_HC_SHARED");
        return (v && v[0] != 0) ? std::atoi(v) : -1;
    }();
    return bw120_hc_shared_dispatch_active(
        large_blackwell_decode(), detail::sm61_device(), env_val,
        g_bw120_hc_shared_override.load(std::memory_order_relaxed));
}

void bw120_hc_shared_set_override(int mode) {
    g_bw120_hc_shared_override.store(mode, std::memory_order_relaxed);
}

bool bw120_hc_cluster4_ready() {
    return bw120_hc_shared_enabled() && bw120_cluster4_supported();
}

bool bw120_hc_cluster_ready(uint32_t batch) {
    if (!bw120_hc_shared_enabled()) return false;
    return (batch <= 1u) ? bw120_cluster4_supported() : bw120_cluster8_supported();
}

int bw120_hc_shared_get_override() {
    return g_bw120_hc_shared_override.load(std::memory_order_relaxed);
}

namespace {
thread_local bool e5_verify = false;
}

bool bw120_e5_t8_dispatch_active(bool large_blackwell, int cc, bool all_vram_verify,
                                  int env_val, int override_val) {
    if (!large_blackwell || cc != 120 || !all_vram_verify) return false;
    return (override_val >= 0 ? override_val : env_val) != 0;
}

E5VerifyScope::E5VerifyScope(bool all_vram_verify, int test_override) : previous_(e5_verify) {
    static const int env_val = [] {
        const char* v = std::getenv("EXTENSA_BW120_E5_T8");
        if (v == nullptr || v[0] == '\0') return -1;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
            ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F'))) {
            return 0;
        }
        return 1;
    }();
    const bool large = all_vram_verify && large_blackwell_decode();
    e5_verify = bw120_e5_t8_dispatch_active(large, large ? detail::current_device_cc() : 0,
                                            all_vram_verify, env_val, test_override);
}

E5VerifyScope::~E5VerifyScope() { e5_verify = previous_; }

bool bw120_e5_t8_enabled() { return e5_verify; }

bool hc_norm_read_bw120_q6_fp8_batch(const Q6Matrix& down,
                                     const Fp8Matrix& up,
                                     const float* R_dev,
                                     const float* hc_norm_dev,
                                     float eps,
                                     float* xn_out_dev,
                                     float* partial_dev,
                                     float* mixed_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err,
                                     const uint16_t* block_inject_bf16,
                                     float* inject_out_dev,
                                     uint16_t* mixed_f16_dev) {
    if (batch == 0u || batch > 8u || down.rows != 256u || down.cols != 8192u ||
        up.rows != 8192u || up.cols != 256u) {
        err = "hc_norm_read_bw120_q6_fp8_batch: invalid dimensions or batch";
        return false;
    }
    if (R_dev == nullptr || hc_norm_dev == nullptr || xn_out_dev == nullptr ||
        partial_dev == nullptr || mixed_dev == nullptr) {
        err = "hc_norm_read_bw120_q6_fp8_batch: null pointer";
        return false;
    }
    if (down.bf16_ref != nullptr || up.bf16_ref != nullptr ||
        down.is_nvfp4() || up.is_nvfp4() || up.is_q6_256() ||
        down.blocks == nullptr || down.row_scales == nullptr ||
        up.data == nullptr || up.row_scales == nullptr) {
        err = "hc_norm_read_bw120_q6_fp8_batch requires packed Q6_32 down + FP8 up";
        return false;
    }
    if (!bw120_cluster4_supported() || (batch > 1u && !bw120_cluster8_supported())) {
        err = "hc_norm_read_bw120_q6_fp8_batch requires sm_90+ cluster launch support";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool has_inject = (block_inject_bf16 != nullptr && inject_out_dev != nullptr);
    const bool use_pdl = pdl_v2_enabled();
    if (use_pdl) {
        return has_inject
            ? dispatch_hc_bw120<true, true, true>(
                  down, up, R_dev, hc_norm_dev, eps, xn_out_dev, partial_dev, mixed_dev, batch,
                  block_inject_bf16, inject_out_dev, mixed_f16_dev, cs, err)
            : dispatch_hc_bw120<true, false, true>(
                  down, up, R_dev, hc_norm_dev, eps, xn_out_dev, partial_dev, mixed_dev, batch,
                  nullptr, nullptr, mixed_f16_dev, cs, err);
    }
    return has_inject
        ? dispatch_hc_bw120<true, true, false>(
              down, up, R_dev, hc_norm_dev, eps, xn_out_dev, partial_dev, mixed_dev, batch,
              block_inject_bf16, inject_out_dev, mixed_f16_dev, cs, err)
        : dispatch_hc_bw120<true, false, false>(
              down, up, R_dev, hc_norm_dev, eps, xn_out_dev, partial_dev, mixed_dev, batch,
              nullptr, nullptr, mixed_f16_dev, cs, err);
}

bool router_gemv_bf16_bw120_batch(const uint16_t* router_gate_bf16_dev,
                                  const float* x_dev,
                                  float* logits_out_dev,
                                  uint32_t batch,
                                  void* stream,
                                  std::string& err) {
    if (batch == 0u || batch > 8u) {
        err = "router_gemv_bf16_bw120_batch requires 1 <= batch <= 8";
        return false;
    }
    if (router_gate_bf16_dev == nullptr || x_dev == nullptr || logits_out_dev == nullptr) {
        err = "router_gemv_bf16_bw120_batch: null pointer";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_pdl = pdl_v2_enabled();
    auto run_1r = [&](auto b_tag) -> bool {
        constexpr int B = decltype(b_tag)::value;
        if (use_pdl) {
            return ::extensa::pdl_launch("router_gemv_bf16_bw120", err,
                                         router_gemv_bf16_bw120_kernel<B, true>,
                                         dim3(256u), dim3(128u), 0, cs,
                                         router_gate_bf16_dev, x_dev, logits_out_dev);
        }
        router_gemv_bf16_bw120_kernel<B, false><<<dim3(256u), dim3(128u), 0, cs>>>(
            router_gate_bf16_dev, x_dev, logits_out_dev);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("router_gemv_bf16_bw120 launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    };
    auto run_2r = [&](auto b_tag) -> bool {
        constexpr int B = decltype(b_tag)::value;
        if (use_pdl) {
            return ::extensa::pdl_launch("router_gemv_bf16_2r_bw120", err,
                                         router_gemv_bf16_2r_bw120_kernel<B, true>,
                                         dim3(128u), dim3(128u), 0, cs,
                                         router_gate_bf16_dev, x_dev, logits_out_dev);
        }
        router_gemv_bf16_2r_bw120_kernel<B, false><<<dim3(128u), dim3(128u), 0, cs>>>(
            router_gate_bf16_dev, x_dev, logits_out_dev);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("router_gemv_bf16_2r_bw120 launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    };
    const bool use_256_cta = bw120_e4_kernels_enabled();
    switch (batch) {
        case 1u: return run_1r(std::integral_constant<int, 1>{});
        case 2u: return run_1r(std::integral_constant<int, 2>{});
        case 3u: return run_1r(std::integral_constant<int, 3>{});
        case 4u: return run_1r(std::integral_constant<int, 4>{});
        case 5u: return use_256_cta ? run_1r(std::integral_constant<int, 5>{}) : run_2r(std::integral_constant<int, 5>{});
        case 6u: return use_256_cta ? run_1r(std::integral_constant<int, 6>{}) : run_2r(std::integral_constant<int, 6>{});
        case 7u: return use_256_cta ? run_1r(std::integral_constant<int, 7>{}) : run_2r(std::integral_constant<int, 7>{});
        default: return use_256_cta ? run_1r(std::integral_constant<int, 8>{}) : run_2r(std::integral_constant<int, 8>{});
    }
}

bool shared_expert_fused_mxfp8_bw120_batch(const MxFp8Matrix& gate_w,
                                           const MxFp8Matrix& up_w,
                                           const MxFp8Matrix& down_w,
                                           const uint16_t* expert_gate_bf16,
                                           const float* x_dev,
                                           uint16_t* inter_f16_dev,
                                           float* out_dev,
                                           float* gate_scalar_dev,
                                           uint32_t batch,
                                           bool apply_shared_scale,
                                           void* stream,
                                           std::string& err,
                                           uint16_t* x_f16_dev,
                                           bool x_f16_ready) {
    if (batch == 0u || batch > 8u) {
        err = "shared_expert_fused_mxfp8_bw120_batch requires 1 <= batch <= 8";
        return false;
    }
    if (gate_w.rows != 512u || gate_w.cols != 2048u ||
        up_w.rows != 512u || up_w.cols != 2048u ||
        down_w.rows != 2048u || down_w.cols != 512u) {
        err = "shared_expert_fused_mxfp8_bw120_batch requires [512, 2048] / [2048, 512]";
        return false;
    }
    if (gate_w.bf16_ref != nullptr || up_w.bf16_ref != nullptr || down_w.bf16_ref != nullptr ||
        gate_w.is_nvfp4() || up_w.is_nvfp4() || down_w.is_nvfp4() ||
        gate_w.data == nullptr || gate_w.scales == nullptr ||
        up_w.data == nullptr || up_w.scales == nullptr ||
        down_w.data == nullptr || down_w.scales == nullptr ||
        expert_gate_bf16 == nullptr || x_dev == nullptr ||
        inter_f16_dev == nullptr || out_dev == nullptr || gate_scalar_dev == nullptr) {
        err = "shared_expert_fused_mxfp8_bw120_batch requires packed MXFP8 weights and valid pointers";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_pdl = pdl_v2_enabled();
    if (batch == 1u) {
        if (use_pdl) {
            if (!::extensa::pdl_launch("shared_gate_up_swiglu_bw120_b1", err,
                                       shared_gate_up_swiglu_bw120_b1_kernel<true>,
                                       dim3(513u), dim3(64u), 0, cs,
                                       gate_w.data, gate_w.scales, up_w.data, up_w.scales,
                                       expert_gate_bf16, x_dev, inter_f16_dev, gate_scalar_dev)) {
                return false;
            }
            if (apply_shared_scale) {
                return ::extensa::pdl_launch("shared_down_scale_bw120_b1", err,
                                             shared_down_scale_bw120_b1_kernel<true, true>,
                                             dim3(512u), dim3(64u), 0, cs,
                                             down_w.data, down_w.scales,
                                             static_cast<const uint16_t*>(inter_f16_dev),
                                             static_cast<const float*>(gate_scalar_dev), out_dev);
            }
            return ::extensa::pdl_launch("shared_down_bw120_b1", err,
                                         shared_down_scale_bw120_b1_kernel<false, true>,
                                         dim3(512u), dim3(64u), 0, cs,
                                         down_w.data, down_w.scales,
                                         static_cast<const uint16_t*>(inter_f16_dev),
                                         static_cast<const float*>(nullptr), out_dev);
        }
        shared_gate_up_swiglu_bw120_b1_kernel<false><<<dim3(513u), dim3(64u), 0, cs>>>(
            gate_w.data, gate_w.scales, up_w.data, up_w.scales,
            expert_gate_bf16, x_dev, inter_f16_dev, gate_scalar_dev);
        if (apply_shared_scale) {
            shared_down_scale_bw120_b1_kernel<true, false><<<dim3(512u), dim3(64u), 0, cs>>>(
                down_w.data, down_w.scales, static_cast<const uint16_t*>(inter_f16_dev),
                static_cast<const float*>(gate_scalar_dev), out_dev);
        } else {
            shared_down_scale_bw120_b1_kernel<false, false><<<dim3(512u), dim3(64u), 0, cs>>>(
                down_w.data, down_w.scales, static_cast<const uint16_t*>(inter_f16_dev),
                static_cast<const float*>(nullptr), out_dev);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("shared_expert_fused_mxfp8_bw120_b1 launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    // B = 2..8: 4-CTA DSM cluster Tensor-Core gate+up+SwiGLU (128 CTAs, 0 partials, 0 reduce launch)
    // + 128-CTA Tensor-Core down (+ optional SharedScale).
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (!bw120_cluster4_supported()) {
        err = "shared_expert_fused_mxfp8_bw120_batch (B>1) requires sm_90+ cluster launch support";
        return false;
    }
    const bool use_x16 = (x_f16_dev != nullptr);
    if (use_x16 && !x_f16_ready) {
        const uint32_t total_x = batch * 2048u;
        const dim3 grid_cv((total_x + 1023u) / 1024u);
        if (use_pdl) {
            if (!::extensa::pdl_launch("bw120_f32_to_f16_vec", err, bw120_f32_to_f16_vec_kernel<true>,
                                       grid_cv, dim3(256u), 0, cs, x_dev, x_f16_dev, total_x)) {
                return false;
            }
        } else {
            bw120_f32_to_f16_vec_kernel<false><<<grid_cv, dim3(256u), 0, cs>>>(x_dev, x_f16_dev, total_x);
            const cudaError_t ec = cudaGetLastError();
            if (ec != cudaSuccess) {
                err = std::string("bw120_f32_to_f16_vec launch: ") + cudaGetErrorString(ec);
                return false;
            }
        }
    }
    auto run_batch_tc = [&](auto x_from_f32_tag, auto pdl_tag) -> bool {
        constexpr bool XFromF32 = decltype(x_from_f32_tag)::value;
        constexpr bool PDL = decltype(pdl_tag)::value;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(128u);  // 32 clusters x 4 CTAs
        cfg.blockDim = dim3(128u);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = cs;
        cudaLaunchAttribute attrs[2]{};
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim = {4, 1, 1};
        int num_attrs = 1;
        if constexpr (PDL) {
            if (::extensa::pdl_enabled()) {
                attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attrs[1].val.programmaticStreamSerializationAllowed = 1;
                num_attrs = 2;
            }
        }
        cfg.attrs = attrs;
        cfg.numAttrs = num_attrs;
        const cudaError_t e1 = cudaLaunchKernelEx(
            &cfg, shared_gate_up_swiglu_cluster4_tc_kernel<XFromF32, PDL>,
            gate_w.data, gate_w.scales, up_w.data, up_w.scales, expert_gate_bf16,
            x_dev, static_cast<const uint16_t*>(x_f16_dev), inter_f16_dev, gate_scalar_dev, batch);
        if (e1 != cudaSuccess) {
            err = std::string("shared_gate_up_swiglu_cluster4_tc launch: ") + cudaGetErrorString(e1);
            return false;
        }
        if constexpr (PDL) {
            if (apply_shared_scale) {
                return ::extensa::pdl_launch("shared_down_scale_tc_bw120", err,
                                             shared_down_scale_tc_bw120_kernel<true, true>,
                                             dim3(128u), dim3(128u), 0, cs,
                                             down_w.data, down_w.scales,
                                             static_cast<const uint16_t*>(inter_f16_dev),
                                             static_cast<const float*>(gate_scalar_dev), out_dev, batch);
            }
            return ::extensa::pdl_launch("shared_down_tc_bw120", err,
                                         shared_down_scale_tc_bw120_kernel<false, true>,
                                         dim3(128u), dim3(128u), 0, cs,
                                         down_w.data, down_w.scales,
                                         static_cast<const uint16_t*>(inter_f16_dev),
                                         static_cast<const float*>(nullptr), out_dev, batch);
        }
        if (apply_shared_scale) {
            shared_down_scale_tc_bw120_kernel<true, false><<<dim3(128u), dim3(128u), 0, cs>>>(
                down_w.data, down_w.scales, static_cast<const uint16_t*>(inter_f16_dev),
                static_cast<const float*>(gate_scalar_dev), out_dev, batch);
        } else {
            shared_down_scale_tc_bw120_kernel<false, false><<<dim3(128u), dim3(128u), 0, cs>>>(
                down_w.data, down_w.scales, static_cast<const uint16_t*>(inter_f16_dev),
                static_cast<const float*>(nullptr), out_dev, batch);
        }
        const cudaError_t e2 = cudaGetLastError();
        if (e2 != cudaSuccess) {
            err = std::string("shared_down_scale_tc_bw120 launch: ") + cudaGetErrorString(e2);
            return false;
        }
        return true;
    };
    if (use_x16) {
        return use_pdl ? run_batch_tc(std::false_type{}, std::true_type{})
                       : run_batch_tc(std::false_type{}, std::false_type{});
    }
    return use_pdl ? run_batch_tc(std::true_type{}, std::true_type{})
                   : run_batch_tc(std::true_type{}, std::false_type{});
#else
    (void) x_f16_dev; (void) x_f16_ready;
    err = "shared_expert_fused_mxfp8_bw120_batch (B>1) requires CUDA 12+";
    return false;
#endif
}

bool hc_read_fused_q6_fp8_batch(const Q6Matrix& down,
                                const Fp8Matrix& up,
                                const float* xn_dev,
                                float* partial_dev,
                                float* mixed_dev,
                                uint32_t batch,
                                void* stream,
                                std::string& err,
                                const uint16_t* block_inject_bf16,
                                float* inject_out_dev,
                                uint16_t* mixed_f16_dev) {
    if (batch == 0 || batch > 8u || down.rows != 256u || down.cols != 8192u || up.rows != 8192u || up.cols != 256u) {
        err = "hc_read_fused_q6_fp8_batch: invalid dimensions or batch";
        return false;
    }
    if (down.bf16_ref != nullptr || up.bf16_ref != nullptr ||
        (!down.is_nvfp4() && (down.blocks == nullptr || down.row_scales == nullptr)) ||
        (!up.is_nvfp4() && !up.is_q6_256() && (up.data == nullptr || up.row_scales == nullptr))) {
        err = "hc_read_fused_q6_fp8_batch requires packed weights (not BF16 reference)";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device() && !down.is_nvfp4() && !up.is_nvfp4() && !up.is_q6_256()) {
        if (!detail::hc_read_fused_q6_fp8_batch_sm61(
                down, up, xn_dev, partial_dev, mixed_dev, batch, cs, err, block_inject_bf16, inject_out_dev)) {
            return false;
        }
        if (mixed_f16_dev != nullptr) {
            launch_f32_to_f16_vec(mixed_dev, mixed_f16_dev, batch * 2048u, cs);
        }
        return true;
    }
    const bool use_pdl_v2 = pdl_v2_enabled();
    const bool large_bw = large_blackwell_decode();
    const bool packed_q6_fp8 = !down.is_nvfp4() && !up.is_nvfp4() && !up.is_q6_256();
    const bool has_inject = (block_inject_bf16 != nullptr && inject_out_dev != nullptr);
    const bool bw120_cl_ok = (batch == 1u) ? bw120_cluster4_supported() : bw120_cluster8_supported();
    if (large_bw && packed_q6_fp8 && bw120_hc_shared_enabled() && bw120_cl_ok) {
        if (use_pdl_v2) {
            return has_inject
                ? dispatch_hc_bw120<false, true, true>(
                      down, up, xn_dev, nullptr, 0.0f, nullptr, partial_dev, mixed_dev, batch,
                      block_inject_bf16, inject_out_dev, mixed_f16_dev, cs, err)
                : dispatch_hc_bw120<false, false, true>(
                      down, up, xn_dev, nullptr, 0.0f, nullptr, partial_dev, mixed_dev, batch,
                      nullptr, nullptr, mixed_f16_dev, cs, err);
        }
        return has_inject
            ? dispatch_hc_bw120<false, true, false>(
                  down, up, xn_dev, nullptr, 0.0f, nullptr, partial_dev, mixed_dev, batch,
                  block_inject_bf16, inject_out_dev, mixed_f16_dev, cs, err)
            : dispatch_hc_bw120<false, false, false>(
                  down, up, xn_dev, nullptr, 0.0f, nullptr, partial_dev, mixed_dev, batch,
                  nullptr, nullptr, mixed_f16_dev, cs, err);
    }
    if (small_bw_hc_opt_active(use_pdl_v2, large_bw, packed_q6_fp8)) {
        const uint32_t n_inj_ctas = has_inject ? (4u * batch) : 0u;
        const uint32_t grid_down = 128u + n_inj_ctas;
        if (!::extensa::pdl_launch("hc_down_splitk_q6_sb", err, hc_down_splitk_q6_sb_kernel<true>,
                                   dim3(grid_down), dim3(128u), 0, cs,
                                   down.blocks, down.row_scales, xn_dev, partial_dev, batch,
                                   block_inject_bf16, inject_out_dev, n_inj_ctas)) {
            return false;
        }
        if (!::extensa::pdl_launch("hc_reduce_silu_sb", err, hc_reduce_silu_sb_kernel,
                                   dim3(batch), dim3(128u), 0, cs, partial_dev, batch)) {
            return false;
        }
        const uint32_t early_trig = pdl_early_trigger_enabled() ? 1u : 0u;
        return ::extensa::pdl_launch("hc_up_silu_mix_fp8_sb", err, hc_up_silu_mix_fp8_sb_kernel<true>,
                                     dim3(256u), dim3(128u), 0, cs,
                                     up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev,
                                     batch, early_trig);
    }
    const bool split8 = large_bw && packed_q6_fp8;
    const auto plan = detail::plan_hc_read_q6_fp8_grid(large_bw, batch, packed_q6_fp8, has_inject, use_pdl_v2,
                                                       lb_batch_retile_enabled());
    if (down.is_nvfp4()) {
        if (!detail::launch_hc_down_splitk_nvfp4(
                down.as_nvfp4(), xn_dev, partial_dev, batch, cs, err, block_inject_bf16, inject_out_dev, use_pdl_v2)) {
            return false;
        }
    } else if (plan.down_uses_b1_warp) {
        // Large Blackwell B=1: 512 Q6 CTAs (4 rows/CTA x 8 K-splits) + 4 inject = 516 CTAs (3.04 CTAs/SM on 170 SMs),
        // zero SMEM / zero __syncthreads() on Q6 CTAs, evict_first streaming hints on weights.
        if (use_pdl_v2) {
            if (!::extensa::pdl_launch("hc_down_splitk_q6_b1", err, hc_down_splitk_q6_b1_kernel<true, true, 8u>,
                                       dim3(plan.down_grid), dim3(128u), 0, cs,
                                       down.blocks, down.row_scales, xn_dev, partial_dev,
                                       block_inject_bf16, inject_out_dev)) {
                return false;
            }
        } else {
            hc_down_splitk_q6_b1_kernel<true, false, 8u><<<plan.down_grid, 128u, 0, cs>>>(
                down.blocks, down.row_scales, xn_dev, partial_dev, block_inject_bf16, inject_out_dev);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("hc_down_splitk_q6_b1 launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
    } else {
        // Large Blackwell B=2..8 default: SplitK=8 full-tile (128 Q6 CTAs) + evict_first + 100% pre-wait
        // weight preload + split-batch block_inject (4*B CTAs -> <= 160 CTAs in 1 wave on 170 SMs).
        // EXTENSA_LB_BATCH_RETILE=1: HalfTile=true (256 + 4 = 260 CTAs).
        // Hybrid / small Blackwell (e.g. RTX 5060): SplitK=4, HalfTile=false (64 + 4 = 68 CTAs).
        if (use_pdl_v2) {
            const auto kernel = plan.down_half_tile       ? hc_down_splitk_q6_tc_kernel<true, true, 8u, true, 0, false>
                              : plan.down_inject_split_b  ? hc_down_splitk_q6_tc_kernel<true, true, 8u, false, 0, true>
                              : split8                    ? hc_down_splitk_q6_tc_kernel<true, true, 8u, false, 0, false>
                                                          : hc_down_splitk_q6_tc_kernel<false, true, 4u, false, 0, false>;
            if (!::extensa::pdl_launch("hc_down_splitk_q6", err, kernel,
                                       dim3(plan.down_grid), dim3(128u), 0, cs,
                                       down.blocks, down.row_scales, xn_dev, partial_dev, batch,
                                       block_inject_bf16, inject_out_dev,
                                       nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f,
                                       nullptr, nullptr, nullptr, nullptr)) {
                return false;
            }
        } else {
            const auto kernel = plan.down_half_tile       ? hc_down_splitk_q6_tc_kernel<true, false, 8u, true, 0, false>
                              : plan.down_inject_split_b  ? hc_down_splitk_q6_tc_kernel<true, false, 8u, false, 0, true>
                              : split8                    ? hc_down_splitk_q6_tc_kernel<true, false, 8u, false, 0, false>
                                                          : hc_down_splitk_q6_tc_kernel<false, false, 4u, false, 0, false>;
            kernel<<<plan.down_grid, 128u, 0, cs>>>(
                down.blocks, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, nullptr, nullptr, nullptr);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("hc_down_splitk_q6 launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
    }
    if (up.is_nvfp4()) {
        return detail::launch_hc_up_silu_mix_4sk_nvfp4(
            up.as_nvfp4(), partial_dev, xn_dev, mixed_dev, batch, cs, err, mixed_f16_dev, use_pdl_v2);
    }
    if (up.is_q6_256()) {
        if (!detail::launch_hc_up_silu_mix_4sk_q6_256(up, partial_dev, xn_dev, mixed_dev, batch, cs, err)) return false;
        if (mixed_f16_dev != nullptr) launch_f32_to_f16_vec(mixed_dev, mixed_f16_dev, batch * 2048u, cs);
        return true;
    }
    // Large Blackwell B=1: 512 CTAs x 4 hidden dims (3.01 CTAs/SM on 170 SMs), FP32 FMA dot + evict_first.
    if (plan.up_uses_b1_mix) {
        const auto kernel = split8 ? hc_up_mix_fp8_b1_kernel<8u, 4u, true> : hc_up_mix_fp8_b1_kernel<4u, 4u, true>;
        return ::extensa::pdl_launch("hc_up_mix_fp8_b1", err, kernel, dim3(plan.up_grid), dim3(128u), 0, cs,
                                     up.data, up.row_scales, static_cast<const float*>(partial_dev),
                                     static_cast<const float*>(xn_dev), mixed_dev, mixed_f16_dev);
    }
    // Large Blackwell B=2..8 (split8): one 8-dim HalfTile per CTA (256 CTAs over 170 SMs) + evict_first, or with
    // EXTENSA_LB_BATCH_RETILE=0 one 16-dim SplitK=8 tile per CTA (128 CTAs, the pre-retile shape).
    // Large Blackwell non-split8: one 16-dim tile per CTA (128 CTAs). Small/hybrid GPUs: 2 x 16-dim tiles (64 CTAs).
    const uint32_t early_trig = pdl_early_trigger_enabled() ? 1u : 0u;
    if (use_pdl_v2) {
        const auto kernel = plan.up_half_tile ? hc_up_silu_mix_fp8_tc_kernel<true, true, true, 8u, true>
                          : split8            ? hc_up_silu_mix_fp8_tc_kernel<true, true, true, 8u, false>
                          : large_bw          ? hc_up_silu_mix_fp8_tc_kernel<false, true, true, 4u, false>
                                              : hc_up_silu_mix_fp8_tc_kernel<false, true, false, 4u, false>;
        return ::extensa::pdl_launch("hc_up_silu_mix_fp8", err, kernel, dim3(plan.up_grid), dim3(128u), 0, cs,
                                     up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev, batch,
                                     early_trig);
    }
    const auto kernel = plan.up_half_tile ? hc_up_silu_mix_fp8_tc_kernel<true, false, true, 8u, true>
                      : split8            ? hc_up_silu_mix_fp8_tc_kernel<true, false, true, 8u, false>
                      : large_bw          ? hc_up_silu_mix_fp8_tc_kernel<false, false, true, 4u, false>
                                          : hc_up_silu_mix_fp8_tc_kernel<false, false, false, 4u, false>;
    kernel<<<plan.up_grid, 128u, 0, cs>>>(
        up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev, batch, early_trig);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_silu_mix_fp8 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// F1: hc.down Split-K Q6 GEMV fused with the residual + per-stream RMSNorm prologue
// (gr_post_residual_rmsnorm) and the block_inject gate over the NEW residual.
// ResMode 1 = PostAttn (block_out), ResMode 2 = MoeCombine (routed + sigmoid(sg)*shared,
// has_cpu_mask == 0 guaranteed by the caller). R_in_dev is read-only and R_out_dev is
// write-only: never alias them, because the designated writer CTAs publish R_new while
// other CTAs are still streaming R_in (zero atomics, zero races).
bool hc_read_fused_q6_fp8_batch_with_residual(const Q6Matrix& down,
                                              const Fp8Matrix& up,
                                              const float* R_in_dev,
                                              float* R_out_dev,
                                              const float* block_out_dev,
                                              const float* inject_in_dev,
                                              const float* gamma_dev,
                                              float eps,
                                              float* xn_dev,
                                              float* partial_dev,
                                              float* mixed_dev,
                                              uint32_t batch,
                                              void* stream,
                                              std::string& err,
                                              const uint16_t* block_inject_bf16,
                                              float* inject_out_dev,
                                              uint16_t* mixed_f16_dev,
                                              int res_mode,
                                              const float* routed_dev,
                                              const float* shared_dev,
                                              const float* moe_gate_dev) {
    if (batch == 0 || batch > 8u || down.rows != 256u || down.cols != 8192u || up.rows != 8192u || up.cols != 256u) {
        err = "hc_read_fused_q6_fp8_batch_with_residual: invalid dimensions or batch";
        return false;
    }
    if (res_mode != 1 && res_mode != 2) {
        err = "hc_read_fused_q6_fp8_batch_with_residual: res_mode must be 1 or 2";
        return false;
    }
    // Wave 5B review 9a: the ResMode 1/2 residual prologue gates block_out with the per-stream
    // inject scalar (wg = 2*sigmoid(inject_in/4)) and the tail inject CTAs (when block_inject
    // weights are present) read inject_in_dev unconditionally, so reject a null inject_in here
    // instead of faulting in the kernel. block_inject without inject_in is rejected as well.
    if (inject_in_dev == nullptr) {
        err = "hc_read_fused_q6_fp8_batch_with_residual: ResMode 1/2 requires inject_in_dev";
        return false;
    }
    // Designated writer CTAs publish R_new / inject_out while other CTAs still stream the
    // read-only inputs: aliased in/out pointers would race across CTAs.
    if (R_in_dev == R_out_dev || (inject_in_dev != nullptr && inject_in_dev == inject_out_dev)) {
        err = "hc_read_fused_q6_fp8_batch_with_residual: R_in/R_out and inject_in/inject_out must not alias";
        return false;
    }
    if (down.bf16_ref != nullptr || up.bf16_ref != nullptr || down.is_nvfp4() || up.is_nvfp4() ||
        up.is_q6_256() || down.blocks == nullptr || down.row_scales == nullptr ||
        up.data == nullptr || up.row_scales == nullptr) {
        err = "hc_read_fused_q6_fp8_batch_with_residual requires packed Q6 down + FP8 up weights";
        return false;
    }
    if (detail::sm61_device()) {
        err = "hc_read_fused_q6_fp8_batch_with_residual: not supported on sm_61";
        return false;
    }
    if (res_mode == 1 && block_out_dev == nullptr) {
        err = "hc_read_fused_q6_fp8_batch_with_residual: ResMode 1 requires block_out_dev";
        return false;
    }
    if (res_mode == 2 && (routed_dev == nullptr || shared_dev == nullptr || moe_gate_dev == nullptr)) {
        err = "hc_read_fused_q6_fp8_batch_with_residual: ResMode 2 requires routed/shared/moe_gate pointers";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t grid_down = 128u + ((block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 4u : 0u);
    // F1 xn cache: batch == 1 uses the kernel's static 2 KB s_xn array (dyn = 0), so the
    // B1 launch sits exactly inside the 5,248 B budget: 4,224 B user static (s_xn 2,048 +
    // full-tile s_red 2,048 + s_inj 128, per ptxas) + the 1,024 B per-CTA system reserve
    // (cuobjdump SHARED 5,248). batch > 1 instead pays batch * 2 KB of dynamic SMEM on
    // top of that (B8 = 16 KB dynamic), handed out by this launcher.
    const size_t dyn_smem = (batch > 1u) ? static_cast<size_t>(batch) * 2048u : 0u;
    const bool use_pdl_v2 = pdl_v2_enabled();
    const uint32_t early_trig = pdl_early_trigger_enabled() ? 1u : 0u;

    // hc.down + fused residual prologue (SplitK=8: 16 row-tiles x 8 K-splits + 4 inject CTAs).
    if (use_pdl_v2) {
        const auto kernel = (res_mode == 1) ? hc_down_splitk_q6_tc_kernel<false, true, 8u, false, 1>
                                            : hc_down_splitk_q6_tc_kernel<false, true, 8u, false, 2>;
        if (!::extensa::pdl_launch("hc_down_splitk_q6_res", err, kernel,
                                   dim3(grid_down), dim3(128u), dyn_smem, cs,
                                   down.blocks, down.row_scales, nullptr, partial_dev, batch,
                                   block_inject_bf16, inject_out_dev,
                                   R_in_dev, R_out_dev, block_out_dev, inject_in_dev, gamma_dev, eps,
                                   xn_dev, routed_dev, shared_dev, moe_gate_dev)) {
            return false;
        }
    } else {
        const auto kernel = (res_mode == 1) ? hc_down_splitk_q6_tc_kernel<false, false, 8u, false, 1>
                                            : hc_down_splitk_q6_tc_kernel<false, false, 8u, false, 2>;
        kernel<<<grid_down, 128u, dyn_smem, cs>>>(
            down.blocks, down.row_scales, nullptr, partial_dev, batch, block_inject_bf16, inject_out_dev,
            R_in_dev, R_out_dev, block_out_dev, inject_in_dev, gamma_dev, eps,
            xn_dev, routed_dev, shared_dev, moe_gate_dev);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("hc_down_splitk_q6_res launch: ") + cudaGetErrorString(e);
            return false;
        }
    }

    // hc.up + silu(x/4) + pre_gated_mix over the freshly written xn_dev. hc.down above
    // always produces 8 K-slice partials, so hc.up must reduce exactly 8: always the
    // OneTile SplitK=8 variant on the 128-CTA grid. The SplitK=4/grid-64 variant would
    // reduce the 8 slices as if there were 4 (garbage mixed on non-large Blackwell).
    const bool large_bw = large_blackwell_decode();
    if (batch == 1u && large_bw && use_pdl_v2) {
        return ::extensa::pdl_launch("hc_up_mix_fp8_b1", err, hc_up_mix_fp8_b1_kernel<8u, 4u, true>, dim3(512u), dim3(128u), 0, cs,
                                     up.data, up.row_scales, static_cast<const float*>(partial_dev),
                                     static_cast<const float*>(xn_dev), mixed_dev, mixed_f16_dev);
    }
    if (small_bw_hc_opt_active(use_pdl_v2, large_bw, true)) {
        if (!::extensa::pdl_launch("hc_reduce_silu_sb", err, hc_reduce_silu_sb_kernel,
                                   dim3(batch), dim3(128u), 0, cs, partial_dev, batch)) {
            return false;
        }
        return ::extensa::pdl_launch("hc_up_silu_mix_fp8_sb", err, hc_up_silu_mix_fp8_sb_kernel<true>,
                                     dim3(256u), dim3(128u), 0, cs,
                                     up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev,
                                     batch, early_trig);
    }
    const uint32_t grid_up = 128u;
    if (use_pdl_v2) {
        const auto kernel = hc_up_silu_mix_fp8_tc_kernel<false, true, true, 8u>;
        return ::extensa::pdl_launch("hc_up_silu_mix_fp8", err, kernel, dim3(grid_up), dim3(128u), 0, cs,
                                     up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev, batch,
                                     early_trig);
    }
    const auto kernel = hc_up_silu_mix_fp8_tc_kernel<false, false, true, 8u>;
    kernel<<<grid_up, 128u, 0, cs>>>(
        up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev, batch, early_trig);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_silu_mix_fp8 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// F3: forward-fused GDN output RMSNorm * sigmoid(z) + gdn_out Q6 GEMV for B == 1
// (1 launch instead of gdn_out_norm_gate_v2 + gemv_q6).
bool gemv_q6_gdn_out_norm_gate_b1(const Q6Matrix& w,
                                  const float* attn_dev,
                                  const float* z_dev,
                                  const float* gamma_dev,
                                  float* y_dev,
                                  float eps,
                                  void* stream,
                                  std::string& err) {
    if (w.rows == 0 || (w.rows & 3u) != 0 || (w.cols & 1023u) != 0 || w.cols < 1024u) {
        err = "gemv_q6_gdn_out_norm_gate_b1: invalid dimensions";
        return false;
    }
    if (w.bf16_ref != nullptr || w.is_nvfp4() || q6_is_bitplane(w) ||
        w.blocks == nullptr || w.row_scales == nullptr) {
        err = "gemv_q6_gdn_out_norm_gate_b1 requires packed Q6_32 weights";
        return false;
    }
    // The kernel preloads z[blk=0] BEFORE pdl_wait(): race-free only when the recurrent
    // predecessor does not write z, which attn_dev != z_dev guarantees (the predecessor
    // writes the attn buffer only). Mirrors gdn_out_norm_gate_v2's preload_z =
    // (raw_dst != z_dev) condition.
    if (attn_dev == nullptr || z_dev == nullptr || gamma_dev == nullptr || y_dev == nullptr) {
        err = "gemv_q6_gdn_out_norm_gate_b1: null pointer argument";
        return false;
    }
    if (attn_dev == z_dev) {
        err = "gemv_q6_gdn_out_norm_gate_b1: attn_dev and z_dev must not alias (pre-wait z preload would race)";
        return false;
    }
    // Wave 5B review 9b: mirror the reference launcher's (launch_gdn_out_norm_gate) guards --
    // head_dim == 128 (8 heads x 128 per K-block, guaranteed by cols % 1024 == 0 above) and
    // 16 B alignment for the float4 preload of attn/z/gamma and the float4 store of y.
    // Misaligned callers must fall back to the legacy gdn_out_norm_gate_v2 + gemv_q6 path.
    const uintptr_t align16 = (reinterpret_cast<uintptr_t>(attn_dev) | reinterpret_cast<uintptr_t>(z_dev) |
                               reinterpret_cast<uintptr_t>(gamma_dev) | reinterpret_cast<uintptr_t>(y_dev)) & 15u;
    if (align16 != 0u) {
        err = "gemv_q6_gdn_out_norm_gate_b1: attn/z/gamma/y must be 16 B aligned";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid((w.rows + 3u) / 4u);
    if (pdl_v2_enabled()) {
        return ::extensa::pdl_launch("gemv_q6_gdn_out_norm_gate_b1", err,
                                     gemv_q6_gdn_out_norm_gate_b1_kernel, grid, dim3(128u), 0, cs,
                                     w.blocks, w.row_scales, attn_dev, z_dev, gamma_dev, y_dev,
                                     w.rows, w.cols, eps);
    }
    gemv_q6_gdn_out_norm_gate_b1_kernel<<<grid, 128u, 0, cs>>>(
        w.blocks, w.row_scales, attn_dev, z_dev, gamma_dev, y_dev, w.rows, w.cols, eps);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_gdn_out_norm_gate_b1 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_gdn_out_norm_gate_res_b1(const Q6Matrix& w,
                                      const float* attn_dev,
                                      const float* z_dev,
                                      const float* gdn_gamma_dev,
                                      float* R_dev,
                                      const float* inject_dev,
                                      const float* next_gamma_dev,
                                      float* xn_out_dev,
                                      float* tile_ss_scratch_dev,
                                      uint32_t* retire_ctr_dev,
                                      float eps,
                                      void* stream,
                                      std::string& err) {
    if (w.rows == 0u || (w.rows & 3u) != 0u || (w.cols & 1023u) != 0u || w.cols < 1024u) {
        err = "gemv_q6_gdn_out_norm_gate_res_b1: invalid dimensions";
        return false;
    }
    if (w.bf16_ref != nullptr || w.is_nvfp4() || q6_is_bitplane(w) ||
        w.blocks == nullptr || w.row_scales == nullptr) {
        err = "gemv_q6_gdn_out_norm_gate_res_b1 requires packed Q6_32 weights";
        return false;
    }
    // Astra Wave 2B P1: attn/z/gdn_gamma are dereferenced unconditionally by the kernel; reject null
    // (attn == z == nullptr previously passed the alias and alignment checks).
    if (attn_dev == nullptr || z_dev == nullptr || gdn_gamma_dev == nullptr ||
        attn_dev == z_dev || R_dev == nullptr || inject_dev == nullptr ||
        next_gamma_dev == nullptr || xn_out_dev == nullptr ||
        tile_ss_scratch_dev == nullptr || retire_ctr_dev == nullptr) {
        err = "gemv_q6_gdn_out_norm_gate_res_b1: invalid pointers or aliased attn/z";
        return false;
    }
    const uintptr_t align16 = (reinterpret_cast<uintptr_t>(attn_dev) | reinterpret_cast<uintptr_t>(z_dev) |
                               reinterpret_cast<uintptr_t>(gdn_gamma_dev) | reinterpret_cast<uintptr_t>(R_dev) |
                               reinterpret_cast<uintptr_t>(next_gamma_dev) | reinterpret_cast<uintptr_t>(xn_out_dev)) & 15u;
    if (align16 != 0u) {
        err = "gemv_q6_gdn_out_norm_gate_res_b1: pointers must be 16 B aligned";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid(w.rows >> 2);
    const bool early_trig = pdl_early_trigger_enabled();
    if (pdl_v2_enabled()) {
        return ::extensa::pdl_launch("gemv_q6_gdn_out_norm_gate_res_b1", err,
                                     gemv_q6_gdn_out_norm_gate_res_b1_kernel<true>, grid, dim3(128u), 0, cs,
                                     w.blocks, w.row_scales, attn_dev, z_dev, gdn_gamma_dev,
                                     R_dev, inject_dev, next_gamma_dev, xn_out_dev,
                                     tile_ss_scratch_dev, retire_ctr_dev, w.rows, w.cols, eps, early_trig);
    }
    gemv_q6_gdn_out_norm_gate_res_b1_kernel<false><<<grid, 128u, 0, cs>>>(
        w.blocks, w.row_scales, attn_dev, z_dev, gdn_gamma_dev,
        R_dev, inject_dev, next_gamma_dev, xn_out_dev,
        tile_ss_scratch_dev, retire_ctr_dev, w.rows, w.cols, eps, early_trig);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_gdn_out_norm_gate_res_b1 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_post_residual_rmsnorm_b1(const Q6Matrix& w,
                                      const float* x_dev,
                                      float* R_dev,
                                      const float* inject_dev,
                                      const float* next_gamma_dev,
                                      float* xn_out_dev,
                                      float* tile_ss_scratch_dev,
                                      uint32_t* retire_ctr_dev,
                                      float eps,
                                      void* stream,
                                      std::string& err) {
    if (w.rows == 0u || (w.rows & 3u) != 0u || (w.cols & 1023u) != 0u || w.cols < 1024u) {
        err = "gemv_q6_post_residual_rmsnorm_b1: invalid dimensions";
        return false;
    }
    if (w.bf16_ref != nullptr || w.is_nvfp4() || q6_is_bitplane(w) ||
        w.blocks == nullptr || w.row_scales == nullptr) {
        err = "gemv_q6_post_residual_rmsnorm_b1 requires packed Q6_32 weights";
        return false;
    }
    if (x_dev == nullptr || R_dev == nullptr || inject_dev == nullptr ||
        next_gamma_dev == nullptr || xn_out_dev == nullptr ||
        tile_ss_scratch_dev == nullptr || retire_ctr_dev == nullptr) {
        err = "gemv_q6_post_residual_rmsnorm_b1: null pointer argument";
        return false;
    }
    const uintptr_t align16 = (reinterpret_cast<uintptr_t>(x_dev) | reinterpret_cast<uintptr_t>(R_dev) |
                               reinterpret_cast<uintptr_t>(next_gamma_dev) | reinterpret_cast<uintptr_t>(xn_out_dev)) & 15u;
    if (align16 != 0u) {
        err = "gemv_q6_post_residual_rmsnorm_b1: pointers must be 16 B aligned";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid(w.rows >> 2);
    const bool early_trig = pdl_early_trigger_enabled();
    if (pdl_v2_enabled()) {
        return ::extensa::pdl_launch("gemv_q6_post_residual_rmsnorm_b1", err,
                                     gemv_q6_post_residual_rmsnorm_b1_kernel<true>, grid, dim3(128u), 0, cs,
                                     w.blocks, w.row_scales, x_dev,
                                     R_dev, inject_dev, next_gamma_dev, xn_out_dev,
                                     tile_ss_scratch_dev, retire_ctr_dev, w.rows, w.cols, eps, early_trig);
    }
    gemv_q6_post_residual_rmsnorm_b1_kernel<false><<<grid, 128u, 0, cs>>>(
        w.blocks, w.row_scales, x_dev,
        R_dev, inject_dev, next_gamma_dev, xn_out_dev,
        tile_ss_scratch_dev, retire_ctr_dev, w.rows, w.cols, eps, early_trig);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_post_residual_rmsnorm_b1 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// F6-PLE1: fused ple_dequant_fp8 (2 KB raw FP8 PLE embedding dequantized in-SMEM to
// FP32) + ple_key_proj [8192, 2048] + ple_val_proj [2048, 2048] Q6 GEMVs in a single
// heterogeneous PDL-v2 launch (3 -> 1).
bool gemv_q6_ple_key_val_fused(const Q6Matrix& key_w,
                               const Q6Matrix& val_w,
                               const uint8_t* ple_fp8_dev,
                               float weight_scale,
                               float* key_out_dev,
                               float* val_out_dev,
                               void* stream,
                               std::string& err) {
    if (key_w.rows == 0 || (key_w.rows & 3u) != 0 || val_w.rows == 0 || (val_w.rows & 3u) != 0 ||
        key_w.cols != 2048u || val_w.cols != 2048u) {
        err = "gemv_q6_ple_key_val_fused: requires cols == 2048 and rows % 4 == 0";
        return false;
    }
    if (key_w.bf16_ref != nullptr || val_w.bf16_ref != nullptr ||
        key_w.is_nvfp4() || val_w.is_nvfp4() ||
        q6_is_bitplane(key_w) || q6_is_bitplane(val_w) ||
        key_w.blocks == nullptr || val_w.blocks == nullptr ||
        key_w.row_scales == nullptr || val_w.row_scales == nullptr) {
        err = "gemv_q6_ple_key_val_fused requires packed Q6_32 weights";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid((key_w.rows + val_w.rows) >> 2);
    if (pdl_v2_enabled()) {
        return ::extensa::pdl_launch("gemv_q6_ple_key_val_fused", err, gemv_q6_ple_key_val_fused_kernel,
                                     grid, dim3(128u), 0, cs,
                                     key_w.blocks, key_w.row_scales, key_w.rows,
                                     val_w.blocks, val_w.row_scales, val_w.rows,
                                     ple_fp8_dev, weight_scale, key_out_dev, val_out_dev, key_w.cols);
    }
    gemv_q6_ple_key_val_fused_kernel<<<grid, 128u, 0, cs>>>(
        key_w.blocks, key_w.row_scales, key_w.rows,
        val_w.blocks, val_w.row_scales, val_w.rows,
        ple_fp8_dev, weight_scale, key_out_dev, val_out_dev, key_w.cols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_ple_key_val_fused launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool convert_f32_to_f16(const float* src_dev,
                        uint16_t* dst_dev,
                        uint32_t n,
                        void* stream,
                        std::string& err) {
    if (n == 0u) return true;
    if (src_dev == nullptr || dst_dev == nullptr) {
        err = "convert_f32_to_f16: null pointer";
        return false;
    }
    detail::launch_f32_to_f16_vec(src_dev, dst_dev, n, static_cast<cudaStream_t>(stream));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("convert_f32_to_f16 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace extensa::ops
