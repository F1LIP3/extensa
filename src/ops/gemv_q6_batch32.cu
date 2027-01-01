// Module: Single-pass B=2..32 Tensor-Core verify GEMM for Q6_32 and BF16 dense projections.
// Header: include/extensa/ops/gemv_q6_batch32.hpp
// Siblings: gemv_q6.cu (B=1 & B<=8 exact/TC GEMV), gemv_fp8_bf16.cu (BF16 GEMV).
// Targets: sm_80+ (Ampere/Ada/Hopper/Blackwell) native m16n8k16 Tensor Cores + Split-K for narrow rows;
//   portable compile & runtime fallback to gemv_q6_batch_exact / gemv_bf16_batch_exact on < sm_80.
//
// Design summary:
//   - Q6_32 (gemv_q6_verify_tc_b32_kernel<N_TILES, SplitK>):
//     * 4-warp K-cooperative 16-row CTA (matching gemv_q6_tc_batch8_small_kernel): ZERO SMEM staging
//       and ZERO __syncthreads() in the K-loop, ZERO __shfl_sync on packed weights.
//     * Unpacks each 64-weight Q6 sub-tile ONCE in registers and contracts directly against N_TILES
//       (1..4, covering B=2..32) L2-resident activation tiles via mma.m16n8k16.f16.
//     * Split-K across 1024-element blocks (or 512-element half-blocks for nblk==2) on narrow-row
//       matrices (rows <= 1152: hc.down, router, qsa_k/v, idx_qk) saturates 170-SM GPUs.
//   - BF16 (gemv_bf16_verify_tc_b32_kernel<N_TILES, WARPS_M, SplitK>):
//     * Single-BF16 activation tile: BM = WARPS_M * 16 x BN = N_TILES * 8 tokens x BK = 64 BF16 elements.
//     * Split-K across 64-element K-tiles for narrow-row matrices (block_inject 4x8192, gdn_in_a/b 32x2048).

#include "extensa/core/pdl.cuh"
#include "extensa/ops/gemv_moe_nvfp4_wide.hpp"
#include "extensa/ops/gemv_q6_batch32.hpp"
#include "extensa/ops/l2.cuh"
#include "gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace extensa::ops {

namespace q6_b32_detail {

using detail::Q6Block1024Pod;

struct Q6ScreenBlock1024PodB32 {
    uint2 hi4[64];
    uint8_t gs[32];
};
static_assert(sizeof(Q6ScreenBlock1024PodB32) == 544);

struct Q6Lo2Block1024PodB32 {
    uint2 lo2_pair[32];
};
static_assert(sizeof(Q6Lo2Block1024PodB32) == 256);

template <int N_MATS>
struct Q6MultiDesc {
    const uint8_t* blocks[N_MATS];
    const float* r_scales[N_MATS];
    float* y[N_MATS];
    uint32_t rows[N_MATS];
    uint32_t tile_prefix[N_MATS + 1];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void mma_m16n8k16_f16_sm80(float (&d)[4],
                                                      uint32_t a0, uint32_t a1,
                                                      uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_sm80(float (&d)[4],
                                                       uint32_t a0, uint32_t a1,
                                                       uint32_t a2, uint32_t a3,
                                                       uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Exact branchless Q6 pair unpack + group-scale multiply in FP16x2 (0 I2F ops, matches gemv_q6.cu).
__device__ __forceinline__ uint32_t q6_h2_unpack_sc(uint32_t lo_s, uint32_t hi_s, __half2 sc) {
    const uint32_t raw = ((lo_s & 0x000F000Fu) | (hi_s & 0x00300030u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

__device__ __forceinline__ uint32_t q6_bp_h2_unpack_sc(uint32_t hi4_s, uint32_t lo2_s, __half2 sc) {
    const uint32_t raw = (((hi4_s & 0x000F000Fu) << 2) | (lo2_s & 0x00030003u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

__device__ __forceinline__ void mma_q6_chunk16_b32(float (&d)[4],
                                                   uint2 lo0, uint32_t hi0, __half2 sc0,
                                                   uint2 lo1, uint32_t hi1, __half2 sc1,
                                                   uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16_sm80(d, q6_h2_unpack_sc(lo0.x, hi0 << 4, sc0), q6_h2_unpack_sc(lo1.x, hi1 << 4, sc1),
                          q6_h2_unpack_sc(lo0.x >> 4, hi0 << 2, sc0), q6_h2_unpack_sc(lo1.x >> 4, hi1 << 2, sc1),
                          xv0.x, xv0.y);
    mma_m16n8k16_f16_sm80(d, q6_h2_unpack_sc(lo0.x >> 8, hi0, sc0), q6_h2_unpack_sc(lo1.x >> 8, hi1, sc1),
                          q6_h2_unpack_sc(lo0.x >> 12, hi0 >> 2, sc0), q6_h2_unpack_sc(lo1.x >> 12, hi1 >> 2, sc1),
                          xv0.z, xv0.w);
    mma_m16n8k16_f16_sm80(d, q6_h2_unpack_sc(lo0.y, hi0 >> 4, sc0), q6_h2_unpack_sc(lo1.y, hi1 >> 4, sc1),
                          q6_h2_unpack_sc(lo0.y >> 4, hi0 >> 6, sc0), q6_h2_unpack_sc(lo1.y >> 4, hi1 >> 6, sc1),
                          xv1.x, xv1.y);
    mma_m16n8k16_f16_sm80(d, q6_h2_unpack_sc(lo0.y >> 8, hi0 >> 8, sc0), q6_h2_unpack_sc(lo1.y >> 8, hi1 >> 8, sc1),
                          q6_h2_unpack_sc(lo0.y >> 12, hi0 >> 10, sc0), q6_h2_unpack_sc(lo1.y >> 12, hi1 >> 10, sc1),
                          xv1.z, xv1.w);
}

// Cooperative 128-thread SMEM staging of 64 FP16 columns x (N_TILES*8) tokens (4..8 KiB total).
// Uses XOR swizzle `col_u4 = ku ^ (t & 7)` for 0% bank conflicts on both STS.128 and LDS.128/64.
template <int N_TILES, bool UseXF16>
__device__ __forceinline__ void load_x_f16_stage64(const float* x_coh,
                                                   const uint16_t* x_f16,
                                                   uint32_t cols,
                                                   uint32_t batch,
                                                   uint32_t k_base,
                                                   uint4 (&s_x_stage)[N_TILES * 8][8],
                                                   uint32_t tid) {
    constexpr uint32_t kBN = static_cast<uint32_t>(N_TILES * 8);
    constexpr uint32_t kTotalU4 = kBN * 8u;
#pragma unroll
    for (uint32_t idx = tid; idx < kTotalU4; idx += 128u) {
        const uint32_t t = idx >> 3;
        const uint32_t ku = idx & 7u;
        const uint32_t col_u4 = ku ^ (t & 7u);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (t < batch) {
            const size_t x_off = static_cast<size_t>(t) * cols + k_base + (ku << 3);
            if constexpr (UseXF16) {
                v = detail::ld_coherent_u4(x_f16 + x_off);
            } else {
                const float4 f0 = detail::ld_coherent_f4(x_coh + x_off);
                const float4 f1 = detail::ld_coherent_f4(x_coh + x_off + 4u);
                auto clamp_h2 = [](float a, float b) -> uint32_t {
                    const __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f),
                                                        fminf(fmaxf(b, -65504.0f), 65504.0f));
                    return *reinterpret_cast<const uint32_t*>(&h);
                };
                v = make_uint4(clamp_h2(f0.x, f0.y), clamp_h2(f0.z, f0.w),
                               clamp_h2(f1.x, f1.y), clamp_h2(f1.z, f1.w));
            }
        }
        s_x_stage[t][col_u4] = v;
    }
}

// Single-unpack wide Q6 subtile contraction against SMEM-staged FP16 activations (64 rows/CTA):
// Unpacks each Q6 weight pair ONCE and reads B operands from bank-conflict-free SMEM via LDS.64!
template <int N_TILES, bool IsBitplane>
__device__ __forceinline__ void apply_q6_subtile_smem(
    float (&d0)[4], float (&d1)[4], float (&d2)[4], float (&d3)[4],
    uint2 a0_raw, uint32_t b0_raw, __half2 sc0,
    uint2 a1_raw, uint32_t b1_raw, __half2 sc1,
    const uint4 (&s_x)[N_TILES * 8][8],
    uint32_t g, uint32_t u0, uint32_t u1) {
    auto unpack = [](uint32_t a, uint32_t b, __half2 sc) -> uint32_t {
        if constexpr (IsBitplane) return q6_bp_h2_unpack_sc(a, b, sc);
        else return q6_h2_unpack_sc(a, b, sc);
    };
    auto step_lo = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t u) {
        {
            const uint2 xv = *reinterpret_cast<const uint2*>(&s_x[g][u]);
            mma_m16n8k16_f16_sm80(d0, w0, w1, w2, w3, xv.x, xv.y);
        }
        if constexpr (N_TILES >= 2) {
            const uint2 xv = *reinterpret_cast<const uint2*>(&s_x[8u + g][u]);
            mma_m16n8k16_f16_sm80(d1, w0, w1, w2, w3, xv.x, xv.y);
        }
        if constexpr (N_TILES >= 3) {
            const uint2 xv = *reinterpret_cast<const uint2*>(&s_x[16u + g][u]);
            mma_m16n8k16_f16_sm80(d2, w0, w1, w2, w3, xv.x, xv.y);
        }
        if constexpr (N_TILES >= 4) {
            const uint2 xv = *reinterpret_cast<const uint2*>(&s_x[24u + g][u]);
            mma_m16n8k16_f16_sm80(d3, w0, w1, w2, w3, xv.x, xv.y);
        }
    };
    auto step_hi = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t u) {
        {
            const uint2 xv = *(reinterpret_cast<const uint2*>(&s_x[g][u]) + 1);
            mma_m16n8k16_f16_sm80(d0, w0, w1, w2, w3, xv.x, xv.y);
        }
        if constexpr (N_TILES >= 2) {
            const uint2 xv = *(reinterpret_cast<const uint2*>(&s_x[8u + g][u]) + 1);
            mma_m16n8k16_f16_sm80(d1, w0, w1, w2, w3, xv.x, xv.y);
        }
        if constexpr (N_TILES >= 3) {
            const uint2 xv = *(reinterpret_cast<const uint2*>(&s_x[16u + g][u]) + 1);
            mma_m16n8k16_f16_sm80(d2, w0, w1, w2, w3, xv.x, xv.y);
        }
        if constexpr (N_TILES >= 4) {
            const uint2 xv = *(reinterpret_cast<const uint2*>(&s_x[24u + g][u]) + 1);
            mma_m16n8k16_f16_sm80(d3, w0, w1, w2, w3, xv.x, xv.y);
        }
    };

    step_lo(unpack(a0_raw.x, IsBitplane ? b0_raw : (b0_raw << 4), sc0),
            unpack(a1_raw.x, IsBitplane ? b1_raw : (b1_raw << 4), sc1),
            unpack(a0_raw.x >> 4, IsBitplane ? (b0_raw >> 2) : (b0_raw << 2), sc0),
            unpack(a1_raw.x >> 4, IsBitplane ? (b1_raw >> 2) : (b1_raw << 2), sc1), u0);
    step_hi(unpack(a0_raw.x >> 8, IsBitplane ? (b0_raw >> 4) : b0_raw, sc0),
            unpack(a1_raw.x >> 8, IsBitplane ? (b1_raw >> 4) : b1_raw, sc1),
            unpack(a0_raw.x >> 12, IsBitplane ? (b0_raw >> 6) : (b0_raw >> 2), sc0),
            unpack(a1_raw.x >> 12, IsBitplane ? (b1_raw >> 6) : (b1_raw >> 2), sc1), u0);
    step_lo(unpack(a0_raw.y, IsBitplane ? (b0_raw >> 8) : (b0_raw >> 4), sc0),
            unpack(a1_raw.y, IsBitplane ? (b1_raw >> 8) : (b1_raw >> 4), sc1),
            unpack(a0_raw.y >> 4, IsBitplane ? (b0_raw >> 10) : (b0_raw >> 6), sc0),
            unpack(a1_raw.y >> 4, IsBitplane ? (b1_raw >> 10) : (b1_raw >> 6), sc1), u1);
    step_hi(unpack(a0_raw.y >> 8, IsBitplane ? (b0_raw >> 12) : (b0_raw >> 8), sc0),
            unpack(a1_raw.y >> 8, IsBitplane ? (b1_raw >> 12) : (b1_raw >> 8), sc1),
            unpack(a0_raw.y >> 12, IsBitplane ? (b0_raw >> 14) : (b0_raw >> 10), sc0),
            unpack(a1_raw.y >> 12, IsBitplane ? (b1_raw >> 14) : (b1_raw >> 10), sc1), u1);
}

// =============================================================================
// BF16 SMEM Staging Helper (Single-BF16, 128-bit coalesced STS.128 / LDS.128)
// =============================================================================

__device__ __forceinline__ uint32_t bf16_smem_swiz_u4(uint32_t b) {
    return ((b & 1u) << 2) | ((b >> 1) & 3u);
}

template <int N_TILES, int THREADS>
__device__ __forceinline__ void load_x_bf16_stage(const float* __restrict__ x,
                                                  uint32_t cols,
                                                  uint32_t batch,
                                                  uint32_t k_base,
                                                  uint4 (&s_x_stage)[N_TILES * 8][8],
                                                  uint32_t tid) {
    constexpr uint32_t kBN = static_cast<uint32_t>(N_TILES * 8);
    constexpr uint32_t kTotalU4 = kBN * 8u;
#pragma unroll 1
    for (uint32_t idx = tid; idx < kTotalU4; idx += static_cast<uint32_t>(THREADS)) {
        const uint32_t t = idx >> 3;
        const uint32_t ku = idx & 7u;
        const uint32_t col_u4 = ku ^ bf16_smem_swiz_u4(t);
        const uint32_t col_elem = k_base + (ku << 3);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (t < batch && col_elem < cols) {
            const float* xp = x + static_cast<size_t>(t) * cols + col_elem;
            const float4 f0 = *reinterpret_cast<const float4*>(xp);
            const float4 f1 = *reinterpret_cast<const float4*>(xp + 4u);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
            v = make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                           *reinterpret_cast<const uint32_t*>(&b1),
                           *reinterpret_cast<const uint32_t*>(&b2),
                           *reinterpret_cast<const uint32_t*>(&b3));
        }
        s_x_stage[t][col_u4] = v;
    }
}

#endif  // __CUDA_ARCH__ >= 800

// =============================================================================
// Zero-Memset 8-Way Split-K Q6 hc.down (dim3(rows/16, nblk), 128 threads/CTA)
// Writes unscaled partial planes [blk][t][r] into partials_dev for hc_up_silu_mix_wide.
// =============================================================================

template <int N_TILES>
__global__ void __launch_bounds__(128, (N_TILES >= 4) ? 4 : 6)
hc_down_splitk_wide_kernel(const uint8_t* __restrict__ blocks,
                           const float* __restrict__ xn,
                           float* __restrict__ partials,
                           uint32_t batch,
                           uint32_t rows,
                           uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const uint32_t blk = blockIdx.y;
    const auto* bp0 = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + (static_cast<size_t>(r0_s) * nblk + blk) * 800ull);
    const auto* bp1 = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + (static_cast<size_t>(r1_s) * nblk + blk) * 800ull);

    const uint2 gs0_lane = *(reinterpret_cast<const uint2*>(bp0->gs) + c);
    const uint2 gs1_lane = *(reinterpret_cast<const uint2*>(bp1->gs) + c);

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    ::extensa::pdl_wait();
    const float* x_coh = detail::pdl_coherent(xn);

    auto apply_subtile = [&](uint2 lo0, uint32_t hi0, __half2 sc0,
                             uint2 lo1, uint32_t hi1, __half2 sc1,
                             uint32_t k_off) {
        {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) detail::load_x_f16_16_clamped_coherent(x_coh + static_cast<size_t>(g) * cols + k_off, xv0, xv1);
            mma_q6_chunk16_b32(d0, lo0, hi0, sc0, lo1, hi1, sc1, xv0, xv1);
        }
        if constexpr (N_TILES >= 2) {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t t = 8u + g;
            if (t < batch) detail::load_x_f16_16_clamped_coherent(x_coh + static_cast<size_t>(t) * cols + k_off, xv0, xv1);
            mma_q6_chunk16_b32(d1, lo0, hi0, sc0, lo1, hi1, sc1, xv0, xv1);
        }
        if constexpr (N_TILES >= 3) {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t t = 16u + g;
            if (t < batch) detail::load_x_f16_16_clamped_coherent(x_coh + static_cast<size_t>(t) * cols + k_off, xv0, xv1);
            mma_q6_chunk16_b32(d2, lo0, hi0, sc0, lo1, hi1, sc1, xv0, xv1);
        }
        if constexpr (N_TILES >= 4) {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t t = 24u + g;
            if (t < batch) detail::load_x_f16_16_clamped_coherent(x_coh + static_cast<size_t>(t) * cols + k_off, xv0, xv1);
            mma_q6_chunk16_b32(d3, lo0, hi0, sc0, lo1, hi1, sc1, xv0, xv1);
        }
    };

#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t p = warp + (half << 2);
        const uint32_t src_lane = (g << 2) | (p >> 1);
        const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
        const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
        const uint2 hi0_ab = *(bp0->hi_pair + p * 4u + c);
        const uint2 hi1_ab = *(bp1->hi_pair + p * 4u + c);
        const uint32_t k_base = blk * 1024u + p * 128u + c * 16u;
        {
            const uint32_t sh_a = (c >> 1) * 8u;
            const __half2 sc0_a = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh_a) & 0xFFu))));
            const __half2 sc1_a = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh_a) & 0xFFu))));
            const uint2 lo0_a = *(bp0->lo + p * 8u + c);
            const uint2 lo1_a = *(bp1->lo + p * 8u + c);
            apply_subtile(lo0_a, hi0_ab.x, sc0_a, lo1_a, hi1_ab.x, sc1_a, k_base);
        }
        {
            const uint32_t sh_b = (2u + (c >> 1)) * 8u;
            const __half2 sc0_b = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh_b) & 0xFFu))));
            const __half2 sc1_b = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh_b) & 0xFFu))));
            const uint2 lo0_b = *(bp0->lo + p * 8u + 4u + c);
            const uint2 lo1_b = *(bp1->lo + p * 8u + 4u + c);
            apply_subtile(lo0_b, hi0_ab.y, sc0_b, lo1_b, hi1_ab.y, sc1_b, k_base + 64u);
        }
    }

    constexpr int kBN = N_TILES * 8;
    __shared__ float s_red[4][16][kBN];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = col0 + 1u;
    auto store_red = [&](const float (&acc)[4], uint32_t t_base) {
        s_red[warp][g][t_base + col0] = acc[0];
        s_red[warp][g][t_base + col1] = acc[1];
        s_red[warp][g + 8u][t_base + col0] = acc[2];
        s_red[warp][g + 8u][t_base + col1] = acc[3];
    };
    store_red(d0, 0u);
    if constexpr (N_TILES >= 2) store_red(d1, 8u);
    if constexpr (N_TILES >= 3) store_red(d2, 16u);
    if constexpr (N_TILES >= 4) store_red(d3, 24u);
    __syncthreads();

    if (warp < static_cast<uint32_t>(N_TILES)) {
        const uint32_t t0 = warp * 8u + col0;
        const uint32_t t1 = t0 + 1u;
        float* plane = partials + static_cast<size_t>(blk) * batch * rows;
        if (t0 < batch) {
            if (r0_ok) plane[static_cast<size_t>(t0) * rows + r0] = s_red[0][g][t0] + s_red[1][g][t0] + s_red[2][g][t0] + s_red[3][g][t0];
            if (r1_ok) plane[static_cast<size_t>(t0) * rows + r1] = s_red[0][g + 8u][t0] + s_red[1][g + 8u][t0] + s_red[2][g + 8u][t0] + s_red[3][g + 8u][t0];
        }
        if (t1 < batch) {
            if (r0_ok) plane[static_cast<size_t>(t1) * rows + r0] = s_red[0][g][t1] + s_red[1][g][t1] + s_red[2][g][t1] + s_red[3][g][t1];
            if (r1_ok) plane[static_cast<size_t>(t1) * rows + r1] = s_red[0][g + 8u][t1] + s_red[1][g + 8u][t1] + s_red[2][g + 8u][t1] + s_red[3][g + 8u][t1];
        }
    }
    ::extensa::pdl_trigger();
#else
    (void) blocks; (void) xn; (void) partials; (void) batch; (void) rows; (void) cols;
#endif
}

// =============================================================================
// Fused Multi-Matrix Single-Launch 64-Row/CTA Q6_32 Wide Verify Kernel (B <= 32)
// 4 warps along M (64 rows/CTA) share double-buffered SMEM s_x[2][kBN][8] uint4:
// 4x less L2 activation traffic + single-unpack Q6 + ZERO epilogue s_red barrier!
// =============================================================================

template <int N_MATS, int N_TILES, bool UseXF16>
__global__ void __launch_bounds__(128, (N_TILES >= 2) ? 4 : 6)
gemv_q6_multi_wide_kernel(Q6MultiDesc<N_MATS> desc,
                          const float* __restrict__ x,
                          const uint16_t* __restrict__ x_f16,
                          uint32_t batch,
                          uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int m = N_MATS - 1;
#pragma unroll
    for (int i = 0; i < N_MATS - 1; ++i) {
        if (blockIdx.x < desc.tile_prefix[i + 1]) {
            m = i;
            break;
        }
    }
    const uint32_t local_tile = blockIdx.x - desc.tile_prefix[m];
    const uint8_t* blocks = desc.blocks[m];
    const float* r_scales = desc.r_scales[m];
    float* y = desc.y[m];
    const uint32_t rows = desc.rows[m];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;  // 0..3 along M (each warp owns 16 full output rows!)
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t u0 = (2u * c) ^ g;
    const uint32_t u1 = (2u * c + 1u) ^ g;

    const uint32_t row0 = (local_tile * 4u + warp) * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    constexpr int kBN = N_TILES * 8;
    __shared__ __align__(16) uint4 s_x[2][kBN][8];

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    ::extensa::pdl_wait();
    const float* x_coh = UseXF16 ? nullptr : detail::pdl_coherent(x);

    load_x_f16_stage64<N_TILES, UseXF16>(x_coh, x_f16, cols, batch, 0u, s_x[0], tid);
    __syncthreads();

#pragma unroll 1
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = *(reinterpret_cast<const uint2*>(bp0->gs) + c);
        const uint2 gs1_lane = *(reinterpret_cast<const uint2*>(bp1->gs) + c);
#pragma unroll 1
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t k_a = blk * 1024u + p * 128u;
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi0_ab = *(bp0->hi_pair + p * 4u + c);
            const uint2 hi1_ab = *(bp1->hi_pair + p * 4u + c);

            // Stage subtile B into s_x[1] while contracting subtile A against s_x[0]
            load_x_f16_stage64<N_TILES, UseXF16>(x_coh, x_f16, cols, batch, k_a + 64u, s_x[1], tid);
            {
                const uint32_t sh_a = (c >> 1) * 8u;
                const __half2 sc0_a = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh_a) & 0xFFu))));
                const __half2 sc1_a = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh_a) & 0xFFu))));
                const uint2 lo0_a = *(bp0->lo + p * 8u + c);
                const uint2 lo1_a = *(bp1->lo + p * 8u + c);
                apply_q6_subtile_smem<N_TILES, false>(d0, d1, d2, d3, lo0_a, hi0_ab.x, sc0_a, lo1_a, hi1_ab.x, sc1_a, s_x[0], g, u0, u1);
            }
            __syncthreads();

            const uint32_t k_next = k_a + 128u;
            if (k_next < cols) {
                load_x_f16_stage64<N_TILES, UseXF16>(x_coh, x_f16, cols, batch, k_next, s_x[0], tid);
            }
            {
                const uint32_t sh_b = (2u + (c >> 1)) * 8u;
                const __half2 sc0_b = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh_b) & 0xFFu))));
                const __half2 sc1_b = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh_b) & 0xFFu))));
                const uint2 lo0_b = *(bp0->lo + p * 8u + 4u + c);
                const uint2 lo1_b = *(bp1->lo + p * 8u + 4u + c);
                apply_q6_subtile_smem<N_TILES, false>(d0, d1, d2, d3, lo0_b, hi0_ab.y, sc0_b, lo1_b, hi1_ab.y, sc1_b, s_x[1], g, u0, u1);
            }
            if (k_next < cols) __syncthreads();
        }
    }

    const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
    const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = col0 + 1u;
    auto emit_tile = [&](const float (&acc)[4], uint32_t t_base) {
        const uint32_t t0 = t_base + col0;
        const uint32_t t1 = t_base + col1;
        if (t0 < batch) {
            if (r0_ok) y[static_cast<size_t>(t0) * rows + r0] = acc[0] * sc0;
            if (r1_ok) y[static_cast<size_t>(t0) * rows + r1] = acc[2] * sc1;
        }
        if (t1 < batch) {
            if (r0_ok) y[static_cast<size_t>(t1) * rows + r0] = acc[1] * sc0;
            if (r1_ok) y[static_cast<size_t>(t1) * rows + r1] = acc[3] * sc1;
        }
    };
    emit_tile(d0, 0u);
    if constexpr (N_TILES >= 2) emit_tile(d1, 8u);
    if constexpr (N_TILES >= 3) emit_tile(d2, 16u);
    if constexpr (N_TILES >= 4) emit_tile(d3, 24u);
    ::extensa::pdl_trigger();
#else
    (void) desc; (void) x; (void) x_f16; (void) batch; (void) cols;
#endif
}

// =============================================================================
// Single-Pass Persistent 64-Row/CTA Q6_32 / Bitplane lm_head + Exact Argmax (B <= 32)
// 4 warps along M share double-buffered SMEM s_x[2][kBN][8] uint4 -> 4x LESS L2 X traffic!
// Reads 243 MB lm_head ONCE with Evict::first (~0.18 ms vs 0.86 ms for 4x B=8).
// =============================================================================

template <int N_TILES, bool IsBitplane, bool UseXF16>
__global__ void __launch_bounds__(128, (N_TILES >= 4) ? 2 : 4)
gemv_q6_lmhead_argmax_b32_kernel(const uint8_t* __restrict__ blocks,
                                 const float* __restrict__ r_scales,
                                 const float* __restrict__ x,
                                 const uint16_t* __restrict__ x_f16,
                                 uint64_t* __restrict__ cta_best,
                                 uint32_t batch,
                                 uint32_t rows,
                                 uint32_t total_rows,
                                 uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;  // 0..3 along M (64 rows/CTA!)
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = col0 + 1u;
    const uint32_t u0 = (2u * c) ^ g;
    const uint32_t u1 = (2u * c + 1u) ^ g;

    const uint32_t nblk = cols >> 10;
    const uint32_t max_tiles = (rows + 63u) / 64u;
    const auto* p0_base = reinterpret_cast<const Q6ScreenBlock1024PodB32*>(blocks);
    const auto* p1_base = reinterpret_cast<const Q6Lo2Block1024PodB32*>(
        blocks + static_cast<size_t>(total_rows) * nblk * sizeof(Q6ScreenBlock1024PodB32));

    constexpr int kBN = N_TILES * 8;
    __shared__ __align__(16) uint4 s_x[2][kBN][8];
    __shared__ uint64_t s_best[4][kBN];

    if (tid < static_cast<uint32_t>(4 * kBN)) {
        s_best[tid / kBN][tid % kBN] = 0ull;
    }

    const uint64_t pol = l2::policy<l2::Evict::first>();
    ::extensa::pdl_wait();
    const float* x_coh = UseXF16 ? nullptr : detail::pdl_coherent(x);

#pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < max_tiles; tile += gridDim.x) {
        const uint32_t row0 = (tile * 4u + warp) * 16u;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        load_x_f16_stage64<N_TILES, UseXF16>(x_coh, x_f16, cols, batch, 0u, s_x[0], tid);
        __syncthreads();

#pragma unroll 1
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            if constexpr (IsBitplane) {
                const Q6ScreenBlock1024PodB32* s0 = p0_base + static_cast<size_t>(r0_s) * nblk + blk;
                const Q6ScreenBlock1024PodB32* s1 = p0_base + static_cast<size_t>(r1_s) * nblk + blk;
                const Q6Lo2Block1024PodB32* l0 = p1_base + static_cast<size_t>(r0_s) * nblk + blk;
                const Q6Lo2Block1024PodB32* l1 = p1_base + static_cast<size_t>(r1_s) * nblk + blk;
                const uint2 gs0_lane = l2::ld_stream_u2<l2::Evict::first>(reinterpret_cast<const uint2*>(s0->gs) + c, pol);
                const uint2 gs1_lane = l2::ld_stream_u2<l2::Evict::first>(reinterpret_cast<const uint2*>(s1->gs) + c, pol);
#pragma unroll 1
                for (uint32_t p = 0u; p < 8u; ++p) {
                    const uint32_t k_a = blk * 1024u + p * 128u;
                    const uint32_t src_lane = (g << 2) | (p >> 1);
                    const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                    const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                    const uint2 lo2_0 = l2::ld_stream_u2<l2::Evict::first>(l0->lo2_pair + p * 4u + c, pol);
                    const uint2 lo2_1 = l2::ld_stream_u2<l2::Evict::first>(l1->lo2_pair + p * 4u + c, pol);

                    load_x_f16_stage64<N_TILES, UseXF16>(x_coh, x_f16, cols, batch, k_a + 64u, s_x[1], tid);
                    {
                        const uint32_t sh_a = (c >> 1) * 8u;
                        const __half2 sc0_a = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh_a) & 0xFFu))));
                        const __half2 sc1_a = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh_a) & 0xFFu))));
                        const uint2 hi4_0a = l2::ld_stream_u2<l2::Evict::first>(s0->hi4 + p * 8u + c, pol);
                        const uint2 hi4_1a = l2::ld_stream_u2<l2::Evict::first>(s1->hi4 + p * 8u + c, pol);
                        apply_q6_subtile_smem<N_TILES, true>(d0, d1, d2, d3, hi4_0a, lo2_0.x, sc0_a, hi4_1a, lo2_1.x, sc1_a, s_x[0], g, u0, u1);
                    }
                    __syncthreads();

                    const uint32_t k_next = k_a + 128u;
                    if (k_next < cols) {
                        load_x_f16_stage64<N_TILES, UseXF16>(x_coh, x_f16, cols, batch, k_next, s_x[0], tid);
                    }
                    {
                        const uint32_t sh_b = (2u + (c >> 1)) * 8u;
                        const __half2 sc0_b = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh_b) & 0xFFu))));
                        const __half2 sc1_b = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh_b) & 0xFFu))));
                        const uint2 hi4_0b = l2::ld_stream_u2<l2::Evict::first>(s0->hi4 + p * 8u + 4u + c, pol);
                        const uint2 hi4_1b = l2::ld_stream_u2<l2::Evict::first>(s1->hi4 + p * 8u + 4u + c, pol);
                        apply_q6_subtile_smem<N_TILES, true>(d0, d1, d2, d3, hi4_0b, lo2_0.y, sc0_b, hi4_1b, lo2_1.y, sc1_b, s_x[1], g, u0, u1);
                    }
                    if (k_next < cols) __syncthreads();
                }
            } else {
                const auto* bp0 = reinterpret_cast<const Q6Block1024Pod*>(
                    blocks + (static_cast<size_t>(r0_s) * nblk + blk) * 800ull);
                const auto* bp1 = reinterpret_cast<const Q6Block1024Pod*>(
                    blocks + (static_cast<size_t>(r1_s) * nblk + blk) * 800ull);
                const uint2 gs0_lane = l2::ld_stream_u2<l2::Evict::first>(reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
                const uint2 gs1_lane = l2::ld_stream_u2<l2::Evict::first>(reinterpret_cast<const uint2*>(bp1->gs) + c, pol);
#pragma unroll 1
                for (uint32_t p = 0u; p < 8u; ++p) {
                    const uint32_t k_a = blk * 1024u + p * 128u;
                    const uint32_t src_lane = (g << 2) | (p >> 1);
                    const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                    const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                    const uint2 hi0_ab = l2::ld_stream_u2<l2::Evict::first>(bp0->hi_pair + p * 4u + c, pol);
                    const uint2 hi1_ab = l2::ld_stream_u2<l2::Evict::first>(bp1->hi_pair + p * 4u + c, pol);

                    load_x_f16_stage64<N_TILES, UseXF16>(x_coh, x_f16, cols, batch, k_a + 64u, s_x[1], tid);
                    {
                        const uint32_t sh_a = (c >> 1) * 8u;
                        const __half2 sc0_a = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh_a) & 0xFFu))));
                        const __half2 sc1_a = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh_a) & 0xFFu))));
                        const uint2 lo0_a = l2::ld_stream_u2<l2::Evict::first>(bp0->lo + p * 8u + c, pol);
                        const uint2 lo1_a = l2::ld_stream_u2<l2::Evict::first>(bp1->lo + p * 8u + c, pol);
                        apply_q6_subtile_smem<N_TILES, false>(d0, d1, d2, d3, lo0_a, hi0_ab.x, sc0_a, lo1_a, hi1_ab.x, sc1_a, s_x[0], g, u0, u1);
                    }
                    __syncthreads();

                    const uint32_t k_next = k_a + 128u;
                    if (k_next < cols) {
                        load_x_f16_stage64<N_TILES, UseXF16>(x_coh, x_f16, cols, batch, k_next, s_x[0], tid);
                    }
                    {
                        const uint32_t sh_b = (2u + (c >> 1)) * 8u;
                        const __half2 sc0_b = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh_b) & 0xFFu))));
                        const __half2 sc1_b = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh_b) & 0xFFu))));
                        const uint2 lo0_b = l2::ld_stream_u2<l2::Evict::first>(bp0->lo + p * 8u + 4u + c, pol);
                        const uint2 lo1_b = l2::ld_stream_u2<l2::Evict::first>(bp1->lo + p * 8u + 4u + c, pol);
                        apply_q6_subtile_smem<N_TILES, false>(d0, d1, d2, d3, lo0_b, hi0_ab.y, sc0_b, lo1_b, hi1_ab.y, sc1_b, s_x[1], g, u0, u1);
                    }
                    if (k_next < cols) __syncthreads();
                }
            }
        }

        const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
        const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
        auto update_tile = [&](const float (&acc)[4], uint32_t t_base) {
            const uint32_t t0 = t_base + col0;
            const uint32_t t1 = t_base + col1;
            uint64_t k0 = 0ull;
            uint64_t k1 = 0ull;
            if (t0 < batch) {
                if (r0_ok) k0 = detail::q6_lmhead_order_key(acc[0] * sc0, r0);
                if (r1_ok) {
                    const uint64_t kk = detail::q6_lmhead_order_key(acc[2] * sc1, r1);
                    if (kk > k0) k0 = kk;
                }
            }
            if (t1 < batch) {
                if (r0_ok) k1 = detail::q6_lmhead_order_key(acc[1] * sc0, r0);
                if (r1_ok) {
                    const uint64_t kk = detail::q6_lmhead_order_key(acc[3] * sc1, r1);
                    if (kk > k1) k1 = kk;
                }
            }
#pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                const uint64_t o0 = __shfl_xor_sync(0xffffffffu, k0, off, 32);
                const uint64_t o1 = __shfl_xor_sync(0xffffffffu, k1, off, 32);
                if (o0 > k0) k0 = o0;
                if (o1 > k1) k1 = o1;
            }
            if (g == 0u) {
                if (t0 < batch && k0 > s_best[warp][t0]) s_best[warp][t0] = k0;
                if (t1 < batch && k1 > s_best[warp][t1]) s_best[warp][t1] = k1;
            }
        };
        update_tile(d0, 0u);
        if constexpr (N_TILES >= 2) update_tile(d1, 8u);
        if constexpr (N_TILES >= 3) update_tile(d2, 16u);
        if constexpr (N_TILES >= 4) update_tile(d3, 24u);
        __syncthreads();
    }

    if (tid < batch) {
        uint64_t b = s_best[0][tid];
        if (s_best[1][tid] > b) b = s_best[1][tid];
        if (s_best[2][tid] > b) b = s_best[2][tid];
        if (s_best[3][tid] > b) b = s_best[3][tid];
        cta_best[static_cast<size_t>(blockIdx.x) * batch + tid] = b;
    }
    ::extensa::pdl_trigger();
#else
    (void) blocks; (void) r_scales; (void) x; (void) x_f16; (void) cta_best;
    (void) batch; (void) rows; (void) total_rows; (void) cols;
#endif
}

__global__ void __launch_bounds__(256)
gemv_q6_lmhead_argmax_reduce_b32_kernel(const uint64_t* __restrict__ cta_best,
                                        int32_t* __restrict__ out_ids,
                                        uint32_t num_ctas,
                                        uint32_t batch) {
    ::extensa::pdl_wait();
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    uint64_t best = 0ull;
    for (uint32_t i = tid; i < num_ctas; i += 256u) {
        const uint64_t k = cta_best[static_cast<size_t>(i) * batch + b];
        if (k > best) best = k;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, best, off, 32);
        if (o > best) best = o;
    }
    __shared__ uint64_t s_w[8];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = best;
    __syncthreads();
    if (tid < 32u) {
        uint64_t wb = (tid < 8u) ? s_w[tid] : 0ull;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, wb, off, 32);
            if (o > wb) wb = o;
        }
        if (tid == 0u) out_ids[b] = detail::q6_lmhead_key_to_id(wb);
    }
    ::extensa::pdl_trigger();
}

// =============================================================================
// Fused Zero-Memset BF16 Pair GEMV (e.g. GDN in_a + in_b: 64 CTAs x 256 threads)
// =============================================================================
__global__ void __launch_bounds__(256)
gemv_bf16_pair_wide_kernel(const uint16_t* __restrict__ w_a,
                           const uint16_t* __restrict__ w_b,
                           const float* __restrict__ x,
                           float* __restrict__ y_a,
                           float* __restrict__ y_b,
                           uint32_t batch,
                           uint32_t rows,
                           uint32_t cols) {
    const bool is_b = (blockIdx.x >= rows);
    const uint32_t row = is_b ? (blockIdx.x - rows) : blockIdx.x;
    const uint16_t* w = is_b ? w_b : w_a;
    float* y = is_b ? y_b : y_a;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nvec = cols >> 3;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);

    uint4 w_pre = make_uint4(0u, 0u, 0u, 0u);
    if (tid < nvec) w_pre = w_vec[tid];

    ::extensa::pdl_wait();
    const float* x_coh = detail::pdl_coherent(x);

    __shared__ float s_red[8][32];

    if (nvec <= 256u) {
        const float2 a0 = (tid < nvec) ? detail::bf16x2_to_f32x2(w_pre.x) : make_float2(0.0f, 0.0f);
        const float2 a1 = (tid < nvec) ? detail::bf16x2_to_f32x2(w_pre.y) : make_float2(0.0f, 0.0f);
        const float2 a2 = (tid < nvec) ? detail::bf16x2_to_f32x2(w_pre.z) : make_float2(0.0f, 0.0f);
        const float2 a3 = (tid < nvec) ? detail::bf16x2_to_f32x2(w_pre.w) : make_float2(0.0f, 0.0f);
        for (uint32_t b = 0u; b < batch; ++b) {
            float acc = 0.0f;
            if (tid < nvec) {
                const float* xb = x_coh + static_cast<size_t>(b) * cols + static_cast<size_t>(tid) * 8u;
                const float4 x0 = detail::ld_coherent_f4(xb);
                const float4 x1 = detail::ld_coherent_f4(xb + 4u);
                acc = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, fmaf(a1.x, x0.z, fmaf(a1.y, x0.w,
                      fmaf(a2.x, x1.x, fmaf(a2.y, x1.y, fmaf(a3.x, x1.z, a3.y * x1.w)))))));
            }
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0u) s_red[warp][b] = acc;
        }
    } else {
        for (uint32_t b = 0u; b < batch; ++b) {
            float acc = 0.0f;
            const float* xb_row = x_coh + static_cast<size_t>(b) * cols;
            for (uint32_t v = tid; v < nvec; v += 256u) {
                const uint4 wb = (v == tid) ? w_pre : w_vec[v];
                const float2 a0 = detail::bf16x2_to_f32x2(wb.x);
                const float2 a1 = detail::bf16x2_to_f32x2(wb.y);
                const float2 a2 = detail::bf16x2_to_f32x2(wb.z);
                const float2 a3 = detail::bf16x2_to_f32x2(wb.w);
                const float4 x0 = detail::ld_coherent_f4(xb_row + static_cast<size_t>(v) * 8u);
                const float4 x1 = detail::ld_coherent_f4(xb_row + static_cast<size_t>(v) * 8u + 4u);
                acc = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, fmaf(a1.x, x0.z, fmaf(a1.y, x0.w,
                      fmaf(a2.x, x1.x, fmaf(a2.y, x1.y, fmaf(a3.x, x1.z, fmaf(a3.y, x1.w, acc))))))));
            }
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0u) s_red[warp][b] = acc;
        }
    }
    __syncthreads();
    if (warp == 0u && lane < batch) {
        const float tot = ((s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane])) +
                          ((s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane]));
        y[static_cast<size_t>(lane) * rows + row] = tot;
    }
    ::extensa::pdl_trigger();
}

// =============================================================================
// Barrier-Free 4-Warp K-Cooperative Single-Pass Q6_32 Verify Kernel (B <= 32)
// =============================================================================

template <int N_TILES, bool SplitK, bool UseXF16 = false>
__global__ void __launch_bounds__(128, (N_TILES >= 2) ? 4 : 6)
gemv_q6_verify_tc_b32_kernel(const uint8_t* __restrict__ blocks,
                             const float* __restrict__ r_scales,
                             const float* __restrict__ x,
                             const uint16_t* __restrict__ x_f16,
                             float* __restrict__ y,
                             uint32_t batch,
                             uint32_t rows,
                             uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;  // 0..3 cooperating along K
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    // Half-block K slices (512 elements = 4 p-chunks = 1 p-chunk per warp) allow Split-K up to 2*nblk!
    const uint32_t n_halves = nblk << 1;
    const uint32_t h_start = SplitK ? ((blockIdx.y * n_halves) / gridDim.y) : 0u;
    const uint32_t h_end = SplitK ? (((blockIdx.y + 1u) * n_halves) / gridDim.y) : n_halves;
    if (h_start >= h_end) return;

    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Preload first block's scales/weights before pdl_wait() to hide GDDR7 latency!
    const uint32_t first_blk = h_start >> 1;
    uint2 gs0_lane = *(reinterpret_cast<const uint2*>((blk_r0 + first_blk)->gs) + c);
    uint2 gs1_lane = *(reinterpret_cast<const uint2*>((blk_r1 + first_blk)->gs) + c);
    uint32_t cached_blk = first_blk;

    ::extensa::pdl_wait();
    const float* x_coh = UseXF16 ? nullptr : detail::pdl_coherent(x);

    auto load_x16 = [&](size_t x_off, uint4& xv0, uint4& xv1) {
        if constexpr (UseXF16) {
            xv0 = detail::ld_coherent_u4(x_f16 + x_off);
            xv1 = detail::ld_coherent_u4(x_f16 + x_off + 8u);
        } else {
            detail::load_x_f16_16_clamped_coherent(x_coh + x_off, xv0, xv1);
        }
    };

    auto apply_subtile = [&](uint2 lo0, uint32_t hi0, __half2 sc0,
                             uint2 lo1, uint32_t hi1, __half2 sc1,
                             uint32_t k_off) {
        {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < batch) load_x16(static_cast<size_t>(g) * cols + k_off, xv0, xv1);
            mma_q6_chunk16_b32(d0, lo0, hi0, sc0, lo1, hi1, sc1, xv0, xv1);
        }
        if constexpr (N_TILES >= 2) {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t t = 8u + g;
            if (t < batch) load_x16(static_cast<size_t>(t) * cols + k_off, xv0, xv1);
            mma_q6_chunk16_b32(d1, lo0, hi0, sc0, lo1, hi1, sc1, xv0, xv1);
        }
        if constexpr (N_TILES >= 3) {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t t = 16u + g;
            if (t < batch) load_x16(static_cast<size_t>(t) * cols + k_off, xv0, xv1);
            mma_q6_chunk16_b32(d2, lo0, hi0, sc0, lo1, hi1, sc1, xv0, xv1);
        }
        if constexpr (N_TILES >= 4) {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t t = 24u + g;
            if (t < batch) load_x16(static_cast<size_t>(t) * cols + k_off, xv0, xv1);
            mma_q6_chunk16_b32(d3, lo0, hi0, sc0, lo1, hi1, sc1, xv0, xv1);
        }
    };

#pragma unroll 1
    for (uint32_t h = h_start; h < h_end; ++h) {
        const uint32_t blk = h >> 1;
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        if (blk != cached_blk) {
            gs0_lane = *(reinterpret_cast<const uint2*>(bp0->gs) + c);
            gs1_lane = *(reinterpret_cast<const uint2*>(bp1->gs) + c);
            cached_blk = blk;
        }
        const uint32_t p = warp + ((h & 1u) << 2);
        const uint32_t src_lane = (g << 2) | (p >> 1);
        const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
        const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
        const uint2 hi0_ab = *(bp0->hi_pair + p * 4u + c);
        const uint2 hi1_ab = *(bp1->hi_pair + p * 4u + c);
        const uint32_t k_base = blk * 1024u + p * 128u + c * 16u;
        {
            const uint32_t sh = (c >> 1) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            const uint2 lo0_a = *(bp0->lo + p * 8u + c);
            const uint2 lo1_a = *(bp1->lo + p * 8u + c);
            apply_subtile(lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, k_base);
        }
        {
            const uint32_t sh = (2u + (c >> 1)) * 8u;
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
            const uint2 lo0_b = *(bp0->lo + p * 8u + 4u + c);
            const uint2 lo1_b = *(bp1->lo + p * 8u + 4u + c);
            apply_subtile(lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, k_base + 64u);
        }
    }

    // Single warp-reduction barrier at epilogue: s_red[4][16][N_TILES*8] (2..8 KiB total!).
    constexpr int kBN = N_TILES * 8;
    __shared__ float s_red[4][16][kBN];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = col0 + 1u;

    auto store_red = [&](const float (&acc)[4], uint32_t t_base) {
        s_red[warp][g][t_base + col0] = acc[0];
        s_red[warp][g][t_base + col1] = acc[1];
        s_red[warp][g + 8u][t_base + col0] = acc[2];
        s_red[warp][g + 8u][t_base + col1] = acc[3];
    };
    store_red(d0, 0u);
    if constexpr (N_TILES >= 2) store_red(d1, 8u);
    if constexpr (N_TILES >= 3) store_red(d2, 16u);
    if constexpr (N_TILES >= 4) store_red(d3, 24u);
    __syncthreads();

    // All 4 warps write their assigned token tile (warp == nt) in parallel!
    if (warp < static_cast<uint32_t>(N_TILES)) {
        const uint32_t t_base = warp * 8u;
        const uint32_t t0 = t_base + col0;
        const uint32_t t1 = t_base + col1;
        const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
        const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
        if (t0 < batch) {
            if (r0_ok) {
                const float v = (s_red[0][g][t0] + s_red[1][g][t0] + s_red[2][g][t0] + s_red[3][g][t0]) * sc0;
                if constexpr (SplitK) atomicAdd(y + static_cast<size_t>(t0) * rows + r0, v);
                else y[static_cast<size_t>(t0) * rows + r0] = v;
            }
            if (r1_ok) {
                const float v = (s_red[0][g + 8u][t0] + s_red[1][g + 8u][t0] + s_red[2][g + 8u][t0] + s_red[3][g + 8u][t0]) * sc1;
                if constexpr (SplitK) atomicAdd(y + static_cast<size_t>(t0) * rows + r1, v);
                else y[static_cast<size_t>(t0) * rows + r1] = v;
            }
        }
        if (t1 < batch) {
            if (r0_ok) {
                const float v = (s_red[0][g][t1] + s_red[1][g][t1] + s_red[2][g][t1] + s_red[3][g][t1]) * sc0;
                if constexpr (SplitK) atomicAdd(y + static_cast<size_t>(t1) * rows + r0, v);
                else y[static_cast<size_t>(t1) * rows + r0] = v;
            }
            if (r1_ok) {
                const float v = (s_red[0][g + 8u][t1] + s_red[1][g + 8u][t1] + s_red[2][g + 8u][t1] + s_red[3][g + 8u][t1]) * sc1;
                if constexpr (SplitK) atomicAdd(y + static_cast<size_t>(t1) * rows + r1, v);
                else y[static_cast<size_t>(t1) * rows + r1] = v;
            }
        }
    }
    ::extensa::pdl_trigger();
#else
    (void) blocks;
    (void) r_scales;
    (void) x;
    (void) x_f16;
    (void) y;
    (void) batch;
    (void) rows;
    (void) cols;
#endif
}

// =============================================================================
// Single-Pass BF16 Verify Tensor-Core Kernel (B <= 32, 1x Weight Read + Split-K!)
// =============================================================================

template <int N_TILES, int WARPS_M, bool SplitK>
__global__ void __launch_bounds__(WARPS_M * 32)
gemv_bf16_verify_tc_b32_kernel(const uint16_t* __restrict__ w_bf16,
                               const float* __restrict__ x,
                               float* __restrict__ y,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kThreads = WARPS_M * 32;
    constexpr int kBN = N_TILES * 8;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * static_cast<uint32_t>(WARPS_M) + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_tiles = (cols + 63u) >> 6;
    const uint32_t t_start = SplitK ? ((blockIdx.y * num_tiles) / gridDim.y) : 0u;
    const uint32_t t_end = SplitK ? (((blockIdx.y + 1u) * num_tiles) / gridDim.y) : num_tiles;
    if (t_start >= t_end) return;

    const uint4* w_row0 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r0_s) * cols);
    const uint4* w_row1 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r1_s) * cols);
    const uint64_t pol = l2::policy<l2::Evict::first>();

    __shared__ __align__(16) uint4 s_x[2][kBN][8];

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t swiz_g = bf16_smem_swiz_u4(g);
    const uint32_t col_h0 = c ^ swiz_g;
    const uint32_t col_h1 = (4u + c) ^ swiz_g;

    ::extensa::pdl_wait();
    load_x_bf16_stage<N_TILES, kThreads>(x, cols, batch, t_start << 6, s_x[0], tid);
    __syncthreads();

#pragma unroll 1
    for (uint32_t t = t_start; t < t_end; ++t) {
        const uint32_t cur = (t - t_start) & 1u;
        const uint32_t nxt = cur ^ 1u;
        const uint32_t k_base = t << 6;
        const uint32_t ku_base = t << 3;
        const bool full_tile = (k_base + 64u <= cols);

        uint4 w0_a, w1_a, w0_b, w1_b;
        if (full_tile) {
            w0_a = l2::ld_stream<l2::Evict::first>(w_row0 + ku_base + c, pol);
            w1_a = l2::ld_stream<l2::Evict::first>(w_row1 + ku_base + c, pol);
            w0_b = l2::ld_stream<l2::Evict::first>(w_row0 + ku_base + 4u + c, pol);
            w1_b = l2::ld_stream<l2::Evict::first>(w_row1 + ku_base + 4u + c, pol);
        } else {
            const uint32_t k_a = k_base + (c << 3);
            const uint32_t k_b = k_a + 32u;
            w0_a = (k_a < cols) ? l2::ld_stream<l2::Evict::first>(w_row0 + ku_base + c, pol) : make_uint4(0u, 0u, 0u, 0u);
            w1_a = (k_a < cols) ? l2::ld_stream<l2::Evict::first>(w_row1 + ku_base + c, pol) : make_uint4(0u, 0u, 0u, 0u);
            w0_b = (k_b < cols) ? l2::ld_stream<l2::Evict::first>(w_row0 + ku_base + 4u + c, pol) : make_uint4(0u, 0u, 0u, 0u);
            w1_b = (k_b < cols) ? l2::ld_stream<l2::Evict::first>(w_row1 + ku_base + 4u + c, pol) : make_uint4(0u, 0u, 0u, 0u);
        }

        if (t + 1u < t_end) {
            load_x_bf16_stage<N_TILES, kThreads>(x, cols, batch, k_base + 64u, s_x[nxt], tid);
        }

        auto run_tile = [&](float (&acc)[4], uint32_t row_b) {
            const uint4 xv_a = s_x[cur][row_b][col_h0];
            mma_m16n8k16_bf16_sm80(acc, w0_a.x, w1_a.x, w0_a.y, w1_a.y, xv_a.x, xv_a.y);
            mma_m16n8k16_bf16_sm80(acc, w0_a.z, w1_a.z, w0_a.w, w1_a.w, xv_a.z, xv_a.w);
            const uint4 xv_b = s_x[cur][row_b][col_h1];
            mma_m16n8k16_bf16_sm80(acc, w0_b.x, w1_b.x, w0_b.y, w1_b.y, xv_b.x, xv_b.y);
            mma_m16n8k16_bf16_sm80(acc, w0_b.z, w1_b.z, w0_b.w, w1_b.w, xv_b.z, xv_b.w);
        };
        run_tile(d0, g);
        if constexpr (N_TILES >= 2) run_tile(d1, 8u + g);
        if constexpr (N_TILES >= 3) run_tile(d2, 16u + g);
        if constexpr (N_TILES >= 4) run_tile(d3, 24u + g);

        if (t + 1u < t_end) {
            __syncthreads();
        }
    }

    auto emit_tile = [&](const float (&acc)[4], uint32_t t_base) {
        const uint32_t t0 = t_base + 2u * c;
        const uint32_t t1 = t0 + 1u;
        if (t0 < batch) {
            if constexpr (SplitK) {
                if (r0_ok) atomicAdd(y + static_cast<size_t>(t0) * rows + r0, acc[0]);
                if (r1_ok) atomicAdd(y + static_cast<size_t>(t0) * rows + r1, acc[2]);
            } else {
                if (r0_ok) y[static_cast<size_t>(t0) * rows + r0] = acc[0];
                if (r1_ok) y[static_cast<size_t>(t0) * rows + r1] = acc[2];
            }
        }
        if (t1 < batch) {
            if constexpr (SplitK) {
                if (r0_ok) atomicAdd(y + static_cast<size_t>(t1) * rows + r0, acc[1]);
                if (r1_ok) atomicAdd(y + static_cast<size_t>(t1) * rows + r1, acc[3]);
            } else {
                if (r0_ok) y[static_cast<size_t>(t1) * rows + r0] = acc[1];
                if (r1_ok) y[static_cast<size_t>(t1) * rows + r1] = acc[3];
            }
        }
    };

    emit_tile(d0, 0u);
    if constexpr (N_TILES >= 2) emit_tile(d1, 8u);
    if constexpr (N_TILES >= 3) emit_tile(d2, 16u);
    if constexpr (N_TILES >= 4) emit_tile(d3, 24u);
    ::extensa::pdl_trigger();
#else
    (void) w_bf16;
    (void) x;
    (void) y;
    (void) batch;
    (void) rows;
    (void) cols;
#endif
}

template <int N_TILES, bool UseXF16 = false>
bool launch_q6_verify_b32(const Q6Matrix& w,
                          const float* x_dev,
                          const uint16_t* x_f16_dev,
                          float* y_dev,
                          uint32_t batch,
                          cudaStream_t cs,
                          std::string& err) {
    const uint32_t nblk = w.cols >> 10;
    const uint32_t n_halves = nblk << 1;
    const uint32_t gx = (w.rows + 15u) / 16u;
    uint32_t split_k = 1u;
    if (w.rows <= 1152u && n_halves >= 2u && gx < 64u) {
        split_k = (64u + gx - 1u) / gx;
        if (split_k > n_halves) split_k = n_halves;
        if (split_k > 8u) split_k = 8u;
    }
    if (split_k > 1u) {
        const cudaError_t ze = cudaMemsetAsync(y_dev, 0, static_cast<size_t>(batch) * w.rows * sizeof(float), cs);
        if (ze != cudaSuccess) {
            err = std::string("gemv_q6_verify_tc_b32 splitk memset: ") + cudaGetErrorString(ze);
            return false;
        }
        return ::extensa::pdl_launch("gemv_q6_verify_tc_b32_sk", err,
                                     gemv_q6_verify_tc_b32_kernel<N_TILES, true, UseXF16>,
                                     dim3(gx, split_k), dim3(128u), 0, cs,
                                     w.blocks, w.row_scales, x_dev, x_f16_dev, y_dev, batch, w.rows, w.cols);
    }
    return ::extensa::pdl_launch("gemv_q6_verify_tc_b32", err,
                                 gemv_q6_verify_tc_b32_kernel<N_TILES, false, UseXF16>,
                                 dim3(gx), dim3(128u), 0, cs,
                                 w.blocks, w.row_scales, x_dev, x_f16_dev, y_dev, batch, w.rows, w.cols);
}

template <int N_TILES>
bool launch_bf16_verify_b32(const uint16_t* w_bf16_dev,
                            const float* x_dev,
                            float* y_dev,
                            uint32_t batch,
                            uint32_t rows,
                            uint32_t cols,
                            cudaStream_t cs,
                            std::string& err) {
    const uint32_t num_tiles = (cols + 63u) >> 6;
    if (rows <= 512u) {
        constexpr int kWarpsM = 1;
        const uint32_t gx = (rows + 15u) / 16u;
        uint32_t split_k = 1u;
        if (num_tiles >= 4u && gx < 64u) {
            split_k = (64u + gx - 1u) / gx;
            if (split_k > num_tiles / 2u) split_k = num_tiles / 2u;
            if (split_k > 32u) split_k = 32u;
        }
        if (split_k > 1u) {
            const cudaError_t ze = cudaMemsetAsync(y_dev, 0, static_cast<size_t>(batch) * rows * sizeof(float), cs);
            if (ze != cudaSuccess) {
                err = std::string("gemv_bf16_verify_tc_b32 splitk memset: ") + cudaGetErrorString(ze);
                return false;
            }
            return ::extensa::pdl_launch("gemv_bf16_verify_tc_b32", err,
                                         gemv_bf16_verify_tc_b32_kernel<N_TILES, kWarpsM, true>,
                                         dim3(gx, split_k), dim3(kWarpsM * 32u), 0, cs,
                                         w_bf16_dev, x_dev, y_dev, batch, rows, cols);
        }
        return ::extensa::pdl_launch("gemv_bf16_verify_tc_b32", err,
                                     gemv_bf16_verify_tc_b32_kernel<N_TILES, kWarpsM, false>,
                                     dim3(gx), dim3(kWarpsM * 32u), 0, cs,
                                     w_bf16_dev, x_dev, y_dev, batch, rows, cols);
    }
    if (rows <= 6144u && large_blackwell_decode()) {
        constexpr int kWarpsM = 2;
        const uint32_t gx = (rows + 31u) / 32u;
        return ::extensa::pdl_launch("gemv_bf16_verify_tc_b32", err,
                                     gemv_bf16_verify_tc_b32_kernel<N_TILES, kWarpsM, false>,
                                     dim3(gx), dim3(kWarpsM * 32u), 0, cs,
                                     w_bf16_dev, x_dev, y_dev, batch, rows, cols);
    }
    constexpr int kWarpsM = 4;
    const uint32_t gx = (rows + 63u) / 64u;
    return ::extensa::pdl_launch("gemv_bf16_verify_tc_b32", err,
                                 gemv_bf16_verify_tc_b32_kernel<N_TILES, kWarpsM, false>,
                                 dim3(gx), dim3(kWarpsM * 32u), 0, cs,
                                 w_bf16_dev, x_dev, y_dev, batch, rows, cols);
}

}  // namespace q6_b32_detail

bool gemv_bf16_verify_tc_b32(const uint16_t* w_bf16_dev,
                             const float* x_dev,
                             float* y_dev,
                             uint32_t batch,
                             uint32_t rows,
                             uint32_t cols,
                             void* stream,
                             std::string& err) {
    if (batch == 0u || rows == 0u || cols == 0u) return true;
    if (w_bf16_dev == nullptr || x_dev == nullptr || y_dev == nullptr) {
        err = "gemv_bf16_verify_tc_b32: null device pointer";
        return false;
    }
    if ((cols & 7u) != 0u) {
        err = "gemv_bf16_verify_tc_b32 requires cols % 8 == 0";
        return false;
    }
    if (batch == 1u) {
        return gemv_bf16(w_bf16_dev, x_dev, y_dev, rows, cols, stream, err);
    }
    if ((cols & 15u) != 0u || detail::current_device_cc() < 80) {
        return gemv_bf16_batch_exact(w_bf16_dev, x_dev, y_dev, batch, rows, cols, stream, err);
    }

    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0u;
    while (off < batch) {
        const uint32_t chunk = (batch - off > 32u) ? 32u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * cols;
        float* yb = y_dev + static_cast<size_t>(off) * rows;
        if (chunk == 1u) {
            if (!gemv_bf16(w_bf16_dev, xb, yb, rows, cols, stream, err)) return false;
        } else {
            bool ok = false;
            if (chunk <= 8u) {
                ok = q6_b32_detail::launch_bf16_verify_b32<1>(w_bf16_dev, xb, yb, chunk, rows, cols, cs, err);
            } else if (chunk <= 16u) {
                ok = q6_b32_detail::launch_bf16_verify_b32<2>(w_bf16_dev, xb, yb, chunk, rows, cols, cs, err);
            } else if (chunk <= 24u) {
                ok = q6_b32_detail::launch_bf16_verify_b32<3>(w_bf16_dev, xb, yb, chunk, rows, cols, cs, err);
            } else {
                ok = q6_b32_detail::launch_bf16_verify_b32<4>(w_bf16_dev, xb, yb, chunk, rows, cols, cs, err);
            }
            if (!ok) return false;
        }
        off += chunk;
    }
    return true;
}

bool gemv_q6_verify_tc_b32_f16in(const Q6Matrix& w,
                                 const float* x_dev,
                                 const uint16_t* x_f16_dev,
                                 float* y_dev,
                                 uint32_t batch,
                                 void* stream,
                                 std::string& err) {
    if (batch == 0u || w.rows == 0u || w.cols == 0u) return true;
    if (w.bf16_ref != nullptr) {
        return gemv_bf16_verify_tc_b32(w.bf16_ref, x_dev, y_dev, batch, w.rows, w.cols, stream, err);
    }
    if (w.is_nvfp4()) {
        return gemv_q6_batch_exact(w, x_dev, y_dev, batch, stream, err);
    }
    if (batch == 1u) {
        return gemv_q6(w, x_dev, y_dev, stream, err);
    }
    if (w.blocks == nullptr || w.row_scales == nullptr || (x_dev == nullptr && x_f16_dev == nullptr) || y_dev == nullptr) {
        err = "gemv_q6_verify_tc_b32: null device pointer";
        return false;
    }
    if ((w.cols & 1023u) != 0u) {
        err = "gemv_q6_verify_tc_b32 requires cols % 1024 == 0";
        return false;
    }
    if (q6_is_bitplane(w) || detail::current_device_cc() < 80) {
        return gemv_q6_batch_exact(w, x_dev, y_dev, batch, stream, err);
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_f16 = (x_f16_dev != nullptr);
    uint32_t off = 0u;
    while (off < batch) {
        const uint32_t chunk = (batch - off > 32u) ? 32u : (batch - off);
        const float* xb = x_dev ? (x_dev + static_cast<size_t>(off) * w.cols) : nullptr;
        const uint16_t* xhb = x_f16_dev ? (x_f16_dev + static_cast<size_t>(off) * w.cols) : nullptr;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (chunk == 1u && xb != nullptr) {
            if (!gemv_q6(w, xb, yb, stream, err)) return false;
        } else {
            bool ok = false;
            if (use_f16) {
                if (chunk <= 8u) ok = q6_b32_detail::launch_q6_verify_b32<1, true>(w, xb, xhb, yb, chunk, cs, err);
                else if (chunk <= 16u) ok = q6_b32_detail::launch_q6_verify_b32<2, true>(w, xb, xhb, yb, chunk, cs, err);
                else if (chunk <= 24u) ok = q6_b32_detail::launch_q6_verify_b32<3, true>(w, xb, xhb, yb, chunk, cs, err);
                else ok = q6_b32_detail::launch_q6_verify_b32<4, true>(w, xb, xhb, yb, chunk, cs, err);
            } else {
                if (chunk <= 8u) ok = q6_b32_detail::launch_q6_verify_b32<1, false>(w, xb, nullptr, yb, chunk, cs, err);
                else if (chunk <= 16u) ok = q6_b32_detail::launch_q6_verify_b32<2, false>(w, xb, nullptr, yb, chunk, cs, err);
                else if (chunk <= 24u) ok = q6_b32_detail::launch_q6_verify_b32<3, false>(w, xb, nullptr, yb, chunk, cs, err);
                else ok = q6_b32_detail::launch_q6_verify_b32<4, false>(w, xb, nullptr, yb, chunk, cs, err);
            }
            if (!ok) return false;
        }
        off += chunk;
    }
    return true;
}

bool gemv_q6_verify_tc_b32(const Q6Matrix& w,
                           const float* x_dev,
                           float* y_dev,
                           uint32_t batch,
                           void* stream,
                           std::string& err) {
    return gemv_q6_verify_tc_b32_f16in(w, x_dev, nullptr, y_dev, batch, stream, err);
}

bool gemv_bf16_pair_wide(const uint16_t* w_a_bf16_dev,
                         const uint16_t* w_b_bf16_dev,
                         const float* x_dev,
                         float* y_a_dev,
                         float* y_b_dev,
                         uint32_t batch,
                         uint32_t rows,
                         uint32_t cols,
                         void* stream,
                         std::string& err) {
    if (batch == 0u || rows == 0u || cols == 0u) return true;
    if (batch > 32u || (cols & 7u) != 0u) {
        if (!gemv_bf16_verify_tc_b32(w_a_bf16_dev, x_dev, y_a_dev, batch, rows, cols, stream, err)) return false;
        return gemv_bf16_verify_tc_b32(w_b_bf16_dev, x_dev, y_b_dev, batch, rows, cols, stream, err);
    }
    return ::extensa::pdl_launch("gemv_bf16_pair_wide", err, q6_b32_detail::gemv_bf16_pair_wide_kernel,
                                 dim3(2u * rows), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 w_a_bf16_dev, w_b_bf16_dev, x_dev, y_a_dev, y_b_dev, batch, rows, cols);
}

bool hc_down_splitk_wide(const Q6Matrix& down,
                         const float* xn_dev,
                         float* partials_dev,
                         uint32_t batch,
                         void* stream,
                         std::string& err) {
    if (batch == 0u) return true;
    if (down.blocks == nullptr || xn_dev == nullptr || partials_dev == nullptr || batch > 32u ||
        (down.cols & 1023u) != 0u || down.cols == 0u || detail::current_device_cc() < 80) {
        err = "hc_down_splitk_wide: unsupported args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid((down.rows + 15u) / 16u, down.cols >> 10);
    if (batch <= 8u) {
        return ::extensa::pdl_launch("hc_down_splitk_wide", err, q6_b32_detail::hc_down_splitk_wide_kernel<1>,
                                     grid, dim3(128u), 0, cs, down.blocks, xn_dev, partials_dev, batch, down.rows, down.cols);
    }
    if (batch <= 16u) {
        return ::extensa::pdl_launch("hc_down_splitk_wide", err, q6_b32_detail::hc_down_splitk_wide_kernel<2>,
                                     grid, dim3(128u), 0, cs, down.blocks, xn_dev, partials_dev, batch, down.rows, down.cols);
    }
    if (batch <= 24u) {
        return ::extensa::pdl_launch("hc_down_splitk_wide", err, q6_b32_detail::hc_down_splitk_wide_kernel<3>,
                                     grid, dim3(128u), 0, cs, down.blocks, xn_dev, partials_dev, batch, down.rows, down.cols);
    }
    return ::extensa::pdl_launch("hc_down_splitk_wide", err, q6_b32_detail::hc_down_splitk_wide_kernel<4>,
                                 grid, dim3(128u), 0, cs, down.blocks, xn_dev, partials_dev, batch, down.rows, down.cols);
}

namespace q6_b32_detail {

template <int N_MATS>
bool launch_q6_multi_wide(const Q6Matrix* const (&mats)[N_MATS],
                          float* const (&ys)[N_MATS],
                          const float* x_dev,
                          const uint16_t* x_f16_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err) {
    if (batch == 0u) return true;
    const uint32_t cols = mats[0]->cols;
    bool ok_multi = (batch <= 32u && (cols & 1023u) == 0u && cols > 0u && detail::current_device_cc() >= 80);
    for (int i = 0; i < N_MATS && ok_multi; ++i) {
        const Q6Matrix& m = *mats[i];
        if (m.cols != cols || m.rows == 0u || m.bf16_ref != nullptr || m.is_nvfp4() ||
            q6_is_bitplane(m) || m.blocks == nullptr || m.row_scales == nullptr || ys[i] == nullptr) {
            ok_multi = false;
        }
    }
    if (!ok_multi) {
        for (int i = 0; i < N_MATS; ++i) {
            if (!gemv_q6_verify_tc_b32_f16in(*mats[i], x_dev, x_f16_dev, ys[i], batch, stream, err)) return false;
        }
        return true;
    }
    Q6MultiDesc<N_MATS> desc{};
    desc.tile_prefix[0] = 0u;
    for (int i = 0; i < N_MATS; ++i) {
        desc.blocks[i] = mats[i]->blocks;
        desc.r_scales[i] = mats[i]->row_scales;
        desc.y[i] = ys[i];
        desc.rows[i] = mats[i]->rows;
        desc.tile_prefix[i + 1] = desc.tile_prefix[i] + ((mats[i]->rows + 63u) / 64u);
    }
    const dim3 grid(desc.tile_prefix[N_MATS]);
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_f16 = (x_f16_dev != nullptr);
    if (use_f16) {
        if (batch <= 8u) return ::extensa::pdl_launch("gemv_q6_multi_wide", err, gemv_q6_multi_wide_kernel<N_MATS, 1, true>, grid, dim3(128u), 0, cs, desc, x_dev, x_f16_dev, batch, cols);
        if (batch <= 16u) return ::extensa::pdl_launch("gemv_q6_multi_wide", err, gemv_q6_multi_wide_kernel<N_MATS, 2, true>, grid, dim3(128u), 0, cs, desc, x_dev, x_f16_dev, batch, cols);
        if (batch <= 24u) return ::extensa::pdl_launch("gemv_q6_multi_wide", err, gemv_q6_multi_wide_kernel<N_MATS, 3, true>, grid, dim3(128u), 0, cs, desc, x_dev, x_f16_dev, batch, cols);
        return ::extensa::pdl_launch("gemv_q6_multi_wide", err, gemv_q6_multi_wide_kernel<N_MATS, 4, true>, grid, dim3(128u), 0, cs, desc, x_dev, x_f16_dev, batch, cols);
    }
    if (batch <= 8u) return ::extensa::pdl_launch("gemv_q6_multi_wide", err, gemv_q6_multi_wide_kernel<N_MATS, 1, false>, grid, dim3(128u), 0, cs, desc, x_dev, nullptr, batch, cols);
    if (batch <= 16u) return ::extensa::pdl_launch("gemv_q6_multi_wide", err, gemv_q6_multi_wide_kernel<N_MATS, 2, false>, grid, dim3(128u), 0, cs, desc, x_dev, nullptr, batch, cols);
    if (batch <= 24u) return ::extensa::pdl_launch("gemv_q6_multi_wide", err, gemv_q6_multi_wide_kernel<N_MATS, 3, false>, grid, dim3(128u), 0, cs, desc, x_dev, nullptr, batch, cols);
    return ::extensa::pdl_launch("gemv_q6_multi_wide", err, gemv_q6_multi_wide_kernel<N_MATS, 4, false>, grid, dim3(128u), 0, cs, desc, x_dev, nullptr, batch, cols);
}

}  // namespace q6_b32_detail

bool gemv_q6_pair_wide(const Q6Matrix& w0,
                       const Q6Matrix& w1,
                       const float* x_dev,
                       const uint16_t* x_f16_dev,
                       float* y0_dev,
                       float* y1_dev,
                       uint32_t batch,
                       void* stream,
                       std::string& err) {
    const Q6Matrix* mats[2] = {&w0, &w1};
    float* ys[2] = {y0_dev, y1_dev};
    return q6_b32_detail::launch_q6_multi_wide<2>(mats, ys, x_dev, x_f16_dev, batch, stream, err);
}

bool gemv_q6_qsa4_wide(const Q6Matrix& w0,
                       const Q6Matrix& w1,
                       const Q6Matrix& w2,
                       const Q6Matrix& w3,
                       const float* x_dev,
                       const uint16_t* x_f16_dev,
                       float* y0_dev,
                       float* y1_dev,
                       float* y2_dev,
                       float* y3_dev,
                       uint32_t batch,
                       void* stream,
                       std::string& err) {
    const Q6Matrix* mats[4] = {&w0, &w1, &w2, &w3};
    float* ys[4] = {y0_dev, y1_dev, y2_dev, y3_dev};
    return q6_b32_detail::launch_q6_multi_wide<4>(mats, ys, x_dev, x_f16_dev, batch, stream, err);
}

bool gemv_q6_lmhead_argmax_b32(const Q6Matrix& w,
                               const float* x_dev,
                               const uint16_t* x_f16_dev,
                               uint32_t batch,
                               void* scratch_dev,
                               int32_t* out_ids_dev,
                               void* stream,
                               std::string& err) {
    if (batch == 0u || w.rows == 0u) return true;
    if (w.blocks == nullptr || w.row_scales == nullptr || (x_dev == nullptr && x_f16_dev == nullptr) ||
        scratch_dev == nullptr || out_ids_dev == nullptr || (w.cols & 1023u) != 0u) {
        err = "gemv_q6_lmhead_argmax_b32: invalid args";
        return false;
    }
    if (w.bf16_ref != nullptr || w.is_nvfp4() || detail::current_device_cc() < 80 || batch > 32u) {
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            if (!gemv_q6_lmhead_argmax_batch(w, x_dev + static_cast<size_t>(off) * w.cols, b,
                                             scratch_dev, out_ids_dev + off, stream, err)) {
                return false;
            }
        }
        return true;
    }
    const bool is_bp = q6_is_bitplane(w);
    const uint32_t total_rows = is_bp ? w.bitplane_total_rows : w.rows;
    const uint32_t max_tiles = (w.rows + 63u) / 64u;
    const uint32_t max_ctas = large_blackwell_decode() ? 680u : 256u;
    const uint32_t num_ctas = (max_tiles < max_ctas) ? max_tiles : max_ctas;
    auto* cta_best = static_cast<uint64_t*>(scratch_dev);
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_f16 = (x_f16_dev != nullptr);

    auto launch_main = [&]<int NT, bool BP, bool F16>() -> bool {
        return ::extensa::pdl_launch("gemv_q6_lmhead_argmax_b32", err,
                                     q6_b32_detail::gemv_q6_lmhead_argmax_b32_kernel<NT, BP, F16>,
                                     dim3(num_ctas), dim3(128u), 0, cs,
                                     w.blocks, w.row_scales, x_dev, x_f16_dev, cta_best,
                                     batch, w.rows, total_rows, w.cols);
    };
    auto dispatch_nt = [&]<bool BP, bool F16>() -> bool {
        if (batch <= 8u) return launch_main.template operator()<1, BP, F16>();
        if (batch <= 16u) return launch_main.template operator()<2, BP, F16>();
        if (batch <= 24u) return launch_main.template operator()<3, BP, F16>();
        return launch_main.template operator()<4, BP, F16>();
    };
    bool ok = false;
    if (is_bp) {
        ok = use_f16 ? dispatch_nt.template operator()<true, true>() : dispatch_nt.template operator()<true, false>();
    } else {
        ok = use_f16 ? dispatch_nt.template operator()<false, true>() : dispatch_nt.template operator()<false, false>();
    }
    if (!ok) return false;
    return ::extensa::pdl_launch("gemv_q6_lmhead_argmax_reduce_b32", err,
                                 q6_b32_detail::gemv_q6_lmhead_argmax_reduce_b32_kernel,
                                 dim3(batch), dim3(256u), 0, cs, cta_best, out_ids_dev, num_ctas, batch);
}

}  // namespace extensa::ops
