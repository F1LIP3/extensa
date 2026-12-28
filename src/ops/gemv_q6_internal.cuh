// Module: Shared internal header for split Q6_32 GEMV translation units.
// Siblings: gemv_q6.cu (dense/GDN/QSA/HC), gemv_q6_lmhead.cu (bitplane registry + lm_head).
// Shared helpers: q6_internal::{q6_h2_unpack, mma_q6_chunk16, Q6XBlkQ8Smem, quantize_x_blk_q8_1,
//   q6_unpack_u6x16_to_dp4a, q6_dp4a_chunk16_accum}.
// Cross-TU decls: q6_internal::try_launch_bp_{warp,batch8,gather} (single registry lives in gemv_q6_lmhead.cu).
// Targets: sm_75+ TC paths (sm_61 routed via gemv_sm61.cu).

#pragma once

#include "gemv_common.cuh"

#include <string>

namespace extensa::ops::q6_internal {

// Parallel 3-instruction half2 Q6 unpack: unpacks (even, odd) 6-bit weights simultaneously!
// (Reverted q6_h2_unpack_fma: extra nb0/nb1 registers regressed hc/gdn/qsa by +2.4-4.8% on sm_120a.)
__device__ __forceinline__ uint32_t q6_h2_unpack(uint32_t lo_s, uint32_t hi_s, __half2 sc) {
    const uint32_t raw = ((lo_s & 0x000F000Fu) | (hi_s & 0x00300030u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

// Helper: execute 4 x m16n8k16 FP16 MMA instructions for 16 Q6 weights from (lo0, hi0, sc0) & (lo1, hi1, sc1)!
__device__ __forceinline__ void mma_q6_chunk16(float (&d)[4],
                                               uint2 lo0, uint32_t hi0, __half2 sc0,
                                               uint2 lo1, uint32_t hi1, __half2 sc1,
                                               uint4 xv0, uint4 xv1) {
    detail::mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.x,       hi0 << 4, sc0),
        q6_h2_unpack(lo1.x,       hi1 << 4, sc1),
        q6_h2_unpack(lo0.x >> 4,  hi0 << 2, sc0),
        q6_h2_unpack(lo1.x >> 4,  hi1 << 2, sc1),
        xv0.x, xv0.y);
    detail::mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.x >> 8,  hi0,      sc0),
        q6_h2_unpack(lo1.x >> 8,  hi1,      sc1),
        q6_h2_unpack(lo0.x >> 12, hi0 >> 2, sc0),
        q6_h2_unpack(lo1.x >> 12, hi1 >> 2, sc1),
        xv0.z, xv0.w);
    detail::mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.y,       hi0 >> 4, sc0),
        q6_h2_unpack(lo1.y,       hi1 >> 4, sc1),
        q6_h2_unpack(lo0.y >> 4,  hi0 >> 6, sc0),
        q6_h2_unpack(lo1.y >> 4,  hi1 >> 6, sc1),
        xv1.x, xv1.y);
    detail::mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.y >> 8,  hi0 >> 8,  sc0),
        q6_h2_unpack(lo1.y >> 8,  hi1 >> 8,  sc1),
        q6_h2_unpack(lo0.y >> 12, hi0 >> 10, sc0),
        q6_h2_unpack(lo1.y >> 12, hi1 >> 10, sc1),
        xv1.z, xv1.w);
}

// =============================================================================
// q8_1 (per-32 symmetric INT8 activation + FP32 scale) + Q6_32 __dp4a primitives
// =============================================================================
// Per-1024-col block SMEM staging for Q6Block1024Pod __dp4a GEMV (1,536 B / blk):
// Swizzled by [half * 32 + lane] (where chunk k = p*8 + half*4 + c, lane = p*4 + c)
// so both quantize writes and dp4a reads are 100% SMEM bank-conflict-free!
struct alignas(16) Q6XBlkQ8Smem {
    uint4 q8[64];    // 1024 B: 4 packed int8x4 dp4a words per 16-elem chunk
    uint2 meta[64];  //  512 B: .x = uint32(sum16 << 5) u6-32 bias fold, .y = f32_bits(x_sc32)
};
static_assert(sizeof(Q6XBlkQ8Smem) == 1536u);

__device__ __forceinline__ uint32_t q6_dp4a_chunk_smem_idx(uint32_t k) {
    return ((k & 4u) << 3) | ((k >> 1) & 28u) | (k & 3u);
}

// Quantize one 1024-element block of x into Q6XBlkQ8Smem across all 4 warps (128 threads).
// Each warp quantizes 8 contiguous 32-element groups into signed int8 in [-127, 127], packs
// bytes into Q6Block1024Pod dp4a word order via 2 warp shuffles, and folds 32*sum(q[0..15])
// for exact signed (u6 - 32) dot products with zero weight-bias arithmetic in the inner loop.
__device__ __forceinline__ void quantize_x_blk_q8_1(const float* __restrict__ x_blk_coh,
                                                    Q6XBlkQ8Smem& dst,
                                                    uint32_t warp,
                                                    uint32_t lane) {
    uint32_t* q8_u32 = reinterpret_cast<uint32_t*>(dst.q8);
    const uint32_t w_in_chunk = ((lane >> 1) & 1u) | ((lane >> 2) & 2u);
    const uint32_t half16 = lane >> 4;
#pragma unroll 1
    for (uint32_t gi = 0u; gi < 8u; ++gi) {
        const uint32_t g = warp * 8u + gi;
        const float v = detail::ld_coherent_f32(x_blk_coh + g * 32u + lane);
        const float am = detail::warp_reduce_max_abs_f32(v);
        const bool nz = (am > 1e-30f);  // avoids 0*inf NaN on subnormal/zero blocks
        const float inv = nz ? (127.0f / am) : 0.0f;
        const float xsc = nz ? (am * (1.0f / 127.0f)) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = max(-127, min(127, q));

        // Pack 4 int8 bytes in Q6Block1024Pod dp4a order: [e0,e4,e1,e5], [e2,e6,e3,e7], ...
        const uint32_t q_b = static_cast<uint32_t>(static_cast<uint8_t>(q));
        const uint32_t q_p4 = __shfl_xor_sync(0xffffffffu, q_b, 4);
        const uint32_t pair = q_b | (q_p4 << 8);
        const uint32_t pair_p1 = __shfl_xor_sync(0xffffffffu, pair, 1);
        const uint32_t packed4 = pair | (pair_p1 << 16);

        // Segmented 16-lane sum for exact (u6 - 32) bias fold (lanes 0..15 & 16..31 independent).
        int s16 = q;
        s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
        s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
        s16 += __shfl_xor_sync(0xffffffffu, s16, 4);
        s16 += __shfl_xor_sync(0xffffffffu, s16, 8);

        const uint32_t sidx = q6_dp4a_chunk_smem_idx(g * 2u + half16);
        if ((lane & 5u) == 0u) {
            q8_u32[sidx * 4u + w_in_chunk] = packed4;
        }
        if ((lane & 15u) == 0u) {
            dst.meta[sidx] = make_uint2(static_cast<uint32_t>(s16) << 5, __float_as_uint(xsc));
        }
    }
}

// Unpack 16 Q6Block1024Pod weights (u6 in [0..63]) into 4 packed int8x4 dp4a words.
// Since u6 in [0..63] has bit 7 == 0, every byte is a valid non-negative signed int8;
// zero int->float conversions, zero shifts on hi[13:12,29:28] for w02y.
__device__ __forceinline__ void q6_unpack_u6x16_to_dp4a(uint2 lo,
                                                        uint32_t hi,
                                                        int& w02x,
                                                        int& w13x,
                                                        int& w02y,
                                                        int& w13y) {
    w02x = static_cast<int>((lo.x & 0x0F0F0F0Fu) | ((hi << 4) & 0x00300030u) | ((hi << 8) & 0x30003000u));
    w13x = static_cast<int>(((lo.x >> 4) & 0x0F0F0F0Fu) | ((hi << 2) & 0x00300030u) | ((hi << 6) & 0x30003000u));
    w02y = static_cast<int>((lo.y & 0x0F0F0F0Fu) | ((hi >> 4) & 0x00300030u) | (hi & 0x30003000u));
    w13y = static_cast<int>(((lo.y >> 4) & 0x0F0F0F0Fu) | ((hi >> 6) & 0x00300030u) | ((hi >> 2) & 0x30003000u));
}

// Accumulate one 16-weight chunk via 4x __dp4a + exact (u6 - 32) bias fold + 1 FP32 FMA.
__device__ __forceinline__ float q6_dp4a_chunk16_accum(int w02x,
                                                       int w13x,
                                                       int w02y,
                                                       int w13y,
                                                       uint4 xw,
                                                       uint2 xmeta,
                                                       float gs,
                                                       float acc) {
    int32_t d = __dp4a(w02x, static_cast<int>(xw.x), 0);
    d = __dp4a(w13x, static_cast<int>(xw.y), d);
    d = __dp4a(w02y, static_cast<int>(xw.z), d);
    d = __dp4a(w13y, static_cast<int>(xw.w), d);
    const int32_t idot = d - static_cast<int32_t>(xmeta.x);
    return fmaf(static_cast<float>(idot), gs * __uint_as_float(xmeta.y), acc);
}

// Accumulate one 16-weight half-chunk directly from pre-quantized linear Q8_1 (uint4 = 16
// contiguous signed int8 bytes) in L2, pairing adjacent even/odd lanes into a 32-element group:
//   - 4x __byte_perm (PRMT) permutes linear [e0..e15] into Q6Block1024Pod dp4a order
//   - 4x __dp4a computes unsigned u6 * int8 dot product (8x __dp4a per 32-element group)
//   - 1x __shfl_xor_sync(..., 1) combines the two 16-element halves in exact int32
//   - Subtracts exact 32 * sum_{0..31} q[i] (precomputed when HasSum, or inline __dp4a fallback)
//   - Only even lanes perform I2F + FMUL + FFMA (half the FP32 ops & half the scale loads; odd lanes keep acc=0)
template <bool HasSum>
__device__ __forceinline__ float q6_dp4a_prequant_chunk16_accum(int w02x,
                                                                int w13x,
                                                                int w02y,
                                                                int w13y,
                                                                uint4 x_lin,
                                                                float gs_even,
                                                                float x_sc_even,
                                                                int32_t x_sum32_even,
                                                                uint32_t lane,
                                                                float acc) {
    const int x02x = static_cast<int>(__byte_perm(x_lin.x, x_lin.y, 0x5140u));
    const int x13x = static_cast<int>(__byte_perm(x_lin.x, x_lin.y, 0x7362u));
    const int x02y = static_cast<int>(__byte_perm(x_lin.z, x_lin.w, 0x5140u));
    const int x13y = static_cast<int>(__byte_perm(x_lin.z, x_lin.w, 0x7362u));

    int32_t d = __dp4a(w02x, x02x, 0);
    d = __dp4a(w13x, x13x, d);
    d = __dp4a(w02y, x02y, d);
    d = __dp4a(w13y, x13y, d);

    const int32_t d32 = d + __shfl_xor_sync(0xffffffffu, d, 1);

    int32_t bias32;
    if constexpr (HasSum) {
        bias32 = x_sum32_even;
    } else {
        int32_t s16 = __dp4a(0x01010101, static_cast<int>(x_lin.x), 0);
        s16 = __dp4a(0x01010101, static_cast<int>(x_lin.y), s16);
        s16 = __dp4a(0x01010101, static_cast<int>(x_lin.z), s16);
        s16 = __dp4a(0x01010101, static_cast<int>(x_lin.w), s16);
        const int32_t s32 = s16 + __shfl_xor_sync(0xffffffffu, s16, 1);
        bias32 = s32 << 5;
    }

    if ((lane & 1u) == 0u) {
        const int32_t idot = d32 - bias32;
        acc = fmaf(static_cast<float>(idot), gs_even * x_sc_even, acc);
    }
    return acc;
}

bool try_launch_bp_warp(const Q6Matrix& w,
                        const float* x_dev,
                        float* y_dev,
                        dim3 grid,
                        dim3 block,
                        cudaStream_t cs);

bool try_launch_bp_batch8(const Q6Matrix& w,
                          const float* xb,
                          float* yb,
                          uint32_t b,
                          cudaStream_t cs,
                          std::string& err,
                          bool& launched);

bool try_launch_bp_batch_exact(const Q6Matrix& w,
                               const float* x_dev,
                               float* y_dev,
                               uint32_t batch,
                               cudaStream_t cs,
                               std::string& err,
                               bool& launched);

bool try_launch_bp_gather(const Q6Matrix& w,
                          const int32_t* row_ids_dev,
                          const uint32_t* n_rows_dev,
                          const float* xb,
                          float* yb,
                          uint32_t b,
                          uint32_t max_rows,
                          cudaStream_t cs,
                          std::string& err,
                          bool& launched);

}  // namespace extensa::ops::q6_internal
