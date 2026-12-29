// Module: Single-pass B=2..32 Tensor-Core verify GEMM for Q6_32 and BF16 dense projections.
// Header: include/extensa/ops/gemv_q6_batch32.hpp
// Siblings: gemv_q6.cu (B=1 & B<=8 exact/TC GEMV), gemv_fp8_bf16.cu (BF16 GEMV).
// Targets: sm_80+ (Ampere/Ada/Hopper/Blackwell) native m16n8k16 Tensor Cores;
//   portable compile & runtime fallback to gemv_q6_batch_exact / gemv_bf16_batch_exact on < sm_80.
//
// Design summary:
//   - Q6_32 (gemv_q6_verify_tc_b32_kernel<N_TILES, WARPS_M>):
//     * Tile BM = WARPS_M * 16 output rows (16/32/64) x BN = N_TILES * 8 paired columns
//       (= N_TILES * 4 tokens, each split into 2xFP16 (hi, lo * 1024) for ~21-bit IEEE precision,
//       matching pure-FP32 SIMT decode parity!) x BK = 64 K-elements (2 exact 32-element Q6 groups
//       per SMEM stage, double-buffered).
//     * SMEM: s_x[2][BN][32] uint32_t = 2..16 KiB (<= 16 KiB at B=32!), XOR-swizzled for 0% bank conflicts.
//     * Weight loads: 100% coalesced 32-byte GDDR7 sectors via l2::ld_stream_u2<Evict::first>
//       (gs: 1 sector/1024w, hi_pair: 8 sectors/1024w, lo: 16 sectors/1024w = exact 800 B/blk read ONCE!).
//     * Within each 64-weight sub-tile, 16-weight chunks are broadcast across the 4 c-lanes of row g
//       so every mma.m16n8k16 operates purely within ONE 32-element Q6 group; exact FP32 group scale
//       `gs` is applied outside MMA (`d[nt] = fmaf(t, gs, d[nt])`) with zero precision loss.
//   - BF16 (gemv_bf16_verify_tc_b32_kernel<N_TILES, WARPS_M>):
//     * Tile BM = WARPS_M * 16 output rows x BN = N_TILES * 8 paired columns (= N_TILES * 4 tokens,
//       each split into 2xBF16 (hi, lo * 256) for ~16-bit precision) x BK = 64 BF16 elements.
//     * SMEM: s_x[2][BN][8] uint4 = 2..16 KiB (<= 16 KiB at B=32!), XOR-swizzled for 0% bank conflicts
//       on both STS.128 and LDS.128.
//     * Weight loads: coalesced 128-bit LDG.E.128 via l2::ld_stream<Evict::first> read ONCE across B<=32,
//       fed directly to mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (zero weight conversion).

#include "extensa/ops/gemv_q6_batch32.hpp"
#include "extensa/ops/l2.cuh"
#include "gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace extensa::ops {

namespace {

using detail::Q6Block1024Pod;

// =============================================================================
// sm_80+ MMA & Q6 Unpack Device Primitives
// =============================================================================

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

// Branchless exact Q6 u6 in [0..63] -> signed FP16 pair (u6 - 32) in [-32..+31]:
// 0x6400 = +1024.0h, so (0x6400 | u6) is exact (1024 + u6) in IEEE-754 binary16;
// subtracting 1056.0h yields exact signed integer (u6 - 32) with zero I2F ops.
__device__ __forceinline__ uint32_t q6_h2_unpack_raw(uint32_t lo_s, uint32_t hi_s) {
    const uint32_t raw = ((lo_s & 0x000F000Fu) | (hi_s & 0x00300030u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

// Given a 16-weight chunk (lo0, hi0) for row r0 and (lo1, hi1) for row r1 broadcast to all
// 4 lanes c in 0..3, unpack the 4 MMA A-fragment registers (a0, a1, a2, a3) for lane c:
//   a0: (r0, 2c, 2c+1),   a1: (r1, 2c, 2c+1)
//   a2: (r0, 8+2c, 9+2c), a3: (r1, 8+2c, 9+2c)
__device__ __forceinline__ void q6_unpack_chunk16_a(uint2 lo0, uint32_t hi0,
                                                    uint2 lo1, uint32_t hi1,
                                                    uint32_t c,
                                                    uint32_t& a0, uint32_t& a1,
                                                    uint32_t& a2, uint32_t& a3) {
    const uint32_t sh_lo = c << 2;  // 0, 4, 8, 12
    const uint32_t sh_hi = c << 1;  // 0, 2, 4, 6
    const uint32_t hi0_lo = (hi0 << 4) >> sh_hi;
    const uint32_t hi1_lo = (hi1 << 4) >> sh_hi;
    const uint32_t hi0_hi = hi0 >> (4u + sh_hi);
    const uint32_t hi1_hi = hi1 >> (4u + sh_hi);
    a0 = q6_h2_unpack_raw(lo0.x >> sh_lo, hi0_lo);
    a1 = q6_h2_unpack_raw(lo1.x >> sh_lo, hi1_lo);
    a2 = q6_h2_unpack_raw(lo0.y >> sh_lo, hi0_hi);
    a3 = q6_h2_unpack_raw(lo1.y >> sh_lo, hi1_hi);
}

// Cooperatively load X[0..kTok-1][k_base .. k_base+63] as paired 2xFP16 (hi, lo * 1024) into
// XOR-swizzled SMEM:
//   row 2*t + 0: hi = f16(x)
//   row 2*t + 1: lo = f16((x - f32(hi)) * 1024)
// Preserves ~21-bit IEEE precision (matching FP32 SIMT decode parity) while fitting hi & lo into
// adjacent columns (2*c, 2*c+1) of the SAME mma.m16n8k16 instruction (0 extra global reads).
// Swizzle guarantees 0% bank conflicts on both uint2 cooperative stores and MMA uint32 loads.
template <int N_TILES, int THREADS>
__device__ __forceinline__ void load_x_q6_stage(const float* __restrict__ x,
                                                uint32_t cols,
                                                uint32_t batch,
                                                uint32_t k_base,
                                                uint32_t (&s_x_stage)[N_TILES * 8][32],
                                                uint32_t tid) {
    constexpr uint32_t kTok = static_cast<uint32_t>(N_TILES * 4);
    constexpr uint32_t kTotalV4 = kTok * 16u;  // 16 float4s = 64 floats per token row
#pragma unroll 1
    for (uint32_t idx = tid; idx < kTotalV4; idx += static_cast<uint32_t>(THREADS)) {
        const uint32_t t = idx >> 4;
        const uint32_t k4 = idx & 15u;
        const uint32_t b_hi = t << 1;
        const uint32_t b_lo = b_hi | 1u;
        const uint32_t col_swiz_hi = (k4 << 1) ^ ((b_hi & 7u) << 2);
        const uint32_t col_swiz_lo = (k4 << 1) ^ ((b_lo & 7u) << 2);
        uint2 packed_hi = make_uint2(0u, 0u);
        uint2 packed_lo = make_uint2(0u, 0u);
        if (t < batch) {
            const float4 fv = *reinterpret_cast<const float4*>(
                x + static_cast<size_t>(t) * cols + k_base + (k4 << 2));
            auto cl = [](float f) -> float { return fminf(fmaxf(f, -65504.0f), 65504.0f); };
            const float x0 = cl(fv.x);
            const float x1 = cl(fv.y);
            const float x2 = cl(fv.z);
            const float x3 = cl(fv.w);
            const __half2 h0 = __floats2half2_rn(x0, x1);
            const __half2 h1 = __floats2half2_rn(x2, x3);
            const float2 hf0 = __half22float2(h0);
            const float2 hf1 = __half22float2(h1);
            const __half2 l0 = __floats2half2_rn(cl((x0 - hf0.x) * 1024.0f), cl((x1 - hf0.y) * 1024.0f));
            const __half2 l1 = __floats2half2_rn(cl((x2 - hf1.x) * 1024.0f), cl((x3 - hf1.y) * 1024.0f));
            packed_hi = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                   *reinterpret_cast<const uint32_t*>(&h1));
            packed_lo = make_uint2(*reinterpret_cast<const uint32_t*>(&l0),
                                   *reinterpret_cast<const uint32_t*>(&l1));
        }
        *reinterpret_cast<uint2*>(&s_x_stage[b_hi][col_swiz_hi]) = packed_hi;
        *reinterpret_cast<uint2*>(&s_x_stage[b_lo][col_swiz_lo]) = packed_lo;
    }
}

// Contract ONE 32-element Q6 group (2 x 16-weight chunks) against all N_TILES x 8 batch tokens,
// applying per-32 group scales gs0 (row r0) and gs1 (row r1) in exact FP32 outside MMA.
template <int N_TILES>
__device__ __forceinline__ void q6_group32_mma(float (&d)[N_TILES][4],
                                               uint2 lo0_src, uint32_t hi0_src,
                                               uint2 lo1_src, uint32_t hi1_src,
                                               uint32_t g, uint32_t c,
                                               uint32_t grp_in_64,
                                               float gs0, float gs1,
                                               const uint32_t (&s_x_stage)[N_TILES * 8][32]) {
    const uint32_t lane_c0 = (g << 2) | (grp_in_64 << 1);
    const uint32_t lane_c1 = lane_c0 | 1u;

    const uint2 lo0_0 = make_uint2(__shfl_sync(0xffffffffu, lo0_src.x, lane_c0),
                                   __shfl_sync(0xffffffffu, lo0_src.y, lane_c0));
    const uint32_t hi0_0 = __shfl_sync(0xffffffffu, hi0_src, lane_c0);
    const uint2 lo1_0 = make_uint2(__shfl_sync(0xffffffffu, lo1_src.x, lane_c0),
                                   __shfl_sync(0xffffffffu, lo1_src.y, lane_c0));
    const uint32_t hi1_0 = __shfl_sync(0xffffffffu, hi1_src, lane_c0);

    uint32_t a0_0, a1_0, a2_0, a3_0;
    q6_unpack_chunk16_a(lo0_0, hi0_0, lo1_0, hi1_0, c, a0_0, a1_0, a2_0, a3_0);

    const uint2 lo0_1 = make_uint2(__shfl_sync(0xffffffffu, lo0_src.x, lane_c1),
                                   __shfl_sync(0xffffffffu, lo0_src.y, lane_c1));
    const uint32_t hi0_1 = __shfl_sync(0xffffffffu, hi0_src, lane_c1);
    const uint2 lo1_1 = make_uint2(__shfl_sync(0xffffffffu, lo1_src.x, lane_c1),
                                   __shfl_sync(0xffffffffu, lo1_src.y, lane_c1));
    const uint32_t hi1_1 = __shfl_sync(0xffffffffu, hi1_src, lane_c1);

    uint32_t a0_1, a1_1, a2_1, a3_1;
    q6_unpack_chunk16_a(lo0_1, hi0_1, lo1_1, hi1_1, c, a0_1, a1_1, a2_1, a3_1);

    const uint32_t swiz = g << 2;
    const uint32_t k_u32_base = grp_in_64 << 4;  // 0 for K=0..31, 16 for K=32..63

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const uint32_t row_b = static_cast<uint32_t>(nt) * 8u + g;
        float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const uint32_t b0_0 = s_x_stage[row_b][(k_u32_base + 0u + c) ^ swiz];
            const uint32_t b1_0 = s_x_stage[row_b][(k_u32_base + 4u + c) ^ swiz];
            mma_m16n8k16_f16_sm80(t, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
        }
        {
            const uint32_t b0_1 = s_x_stage[row_b][(k_u32_base + 8u + c) ^ swiz];
            const uint32_t b1_1 = s_x_stage[row_b][(k_u32_base + 12u + c) ^ swiz];
            mma_m16n8k16_f16_sm80(t, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
        }
        d[nt][0] = fmaf(t[0], gs0, d[nt][0]);
        d[nt][1] = fmaf(t[1], gs0, d[nt][1]);
        d[nt][2] = fmaf(t[2], gs1, d[nt][2]);
        d[nt][3] = fmaf(t[3], gs1, d[nt][3]);
    }
}

// =============================================================================
// BF16 SMEM Staging Helper (128-bit coalesced STS.128 / LDS.128, 0% bank conflicts)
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
    constexpr uint32_t kTok = static_cast<uint32_t>(N_TILES * 4);
    constexpr uint32_t kTotalU4 = kTok * 8u;  // 8 uint4s = 64 floats per token row
#pragma unroll 1
    for (uint32_t idx = tid; idx < kTotalU4; idx += static_cast<uint32_t>(THREADS)) {
        const uint32_t t = idx >> 3;
        const uint32_t ku = idx & 7u;
        const uint32_t b_hi = t << 1;
        const uint32_t b_lo = b_hi | 1u;
        const uint32_t col_u4_hi = ku ^ bf16_smem_swiz_u4(b_hi);
        const uint32_t col_u4_lo = ku ^ bf16_smem_swiz_u4(b_lo);
        const uint32_t col_elem = k_base + (ku << 3);
        uint4 v_hi = make_uint4(0u, 0u, 0u, 0u);
        uint4 v_lo = make_uint4(0u, 0u, 0u, 0u);
        if (t < batch && col_elem < cols) {
            const float* xp = x + static_cast<size_t>(t) * cols + col_elem;
            const float4 f0 = *reinterpret_cast<const float4*>(xp);
            const float4 f1 = *reinterpret_cast<const float4*>(xp + 4u);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
            const float2 bf0 = __bfloat1622float2(b0);
            const float2 bf1 = __bfloat1622float2(b1);
            const float2 bf2 = __bfloat1622float2(b2);
            const float2 bf3 = __bfloat1622float2(b3);
            const __nv_bfloat162 l0 = __floats2bfloat162_rn((f0.x - bf0.x) * 256.0f, (f0.y - bf0.y) * 256.0f);
            const __nv_bfloat162 l1 = __floats2bfloat162_rn((f0.z - bf1.x) * 256.0f, (f0.w - bf1.y) * 256.0f);
            const __nv_bfloat162 l2 = __floats2bfloat162_rn((f1.x - bf2.x) * 256.0f, (f1.y - bf2.y) * 256.0f);
            const __nv_bfloat162 l3 = __floats2bfloat162_rn((f1.z - bf3.x) * 256.0f, (f1.w - bf3.y) * 256.0f);
            v_hi = make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                              *reinterpret_cast<const uint32_t*>(&b1),
                              *reinterpret_cast<const uint32_t*>(&b2),
                              *reinterpret_cast<const uint32_t*>(&b3));
            v_lo = make_uint4(*reinterpret_cast<const uint32_t*>(&l0),
                              *reinterpret_cast<const uint32_t*>(&l1),
                              *reinterpret_cast<const uint32_t*>(&l2),
                              *reinterpret_cast<const uint32_t*>(&l3));
        }
        s_x_stage[b_hi][col_u4_hi] = v_hi;
        s_x_stage[b_lo][col_u4_lo] = v_lo;
    }
}

#endif  // __CUDA_ARCH__ >= 800

// =============================================================================
// Single-Pass Q6_32 Verify Tensor-Core Kernel (B <= 32, 1x Weight Read!)
// =============================================================================

template <int N_TILES, int WARPS_M>
__global__ void __launch_bounds__(WARPS_M * 32,
                                  (WARPS_M == 4) ? ((N_TILES >= 8) ? 3 : 4) : ((WARPS_M == 2) ? 6 : 8))
gemv_q6_verify_tc_b32_kernel(const uint8_t* __restrict__ blocks,
                             const float* __restrict__ r_scales,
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
    const uint32_t r0_s = (row_base + g < rows) ? (row_base + g) : (rows - 1u);
    const uint32_t r1_s = (row_base + g + 8u < rows) ? (row_base + g + 8u) : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    const uint64_t pol = l2::policy<l2::Evict::first>();

    // Double-buffered FP16 X tile: 2 stages x BN x 64 FP16 = 2..8 KiB total SMEM (0% bank conflicts).
    __shared__ __align__(16) uint32_t s_x[2][kBN][32];

    float d[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d[nt][0] = 0.0f;
        d[nt][1] = 0.0f;
        d[nt][2] = 0.0f;
        d[nt][3] = 0.0f;
    }

    // Prologue: load first K=0..63 sub-tile into stage 0.
    load_x_q6_stage<N_TILES, kThreads>(x, cols, batch, 0u, s_x[0], tid);
    __syncthreads();

#pragma unroll 1
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;

        // 4 lanes c=0..3 load 4 x 8B = 32B (exact 1 GDDR7 sector) for all 32 group scales.
        const uint2 gs0_lane = l2::ld_stream_u2<l2::Evict::first>(
            reinterpret_cast<const uint2*>(bp0->gs) + c, pol);
        const uint2 gs1_lane = l2::ld_stream_u2<l2::Evict::first>(
            reinterpret_cast<const uint2*>(bp1->gs) + c, pol);

#pragma unroll 1
        for (uint32_t p = 0u; p < 8u; ++p) {
            // Load hi_pair ONCE per p (covers both even and odd K=64 sub-tiles = 128 weights).
            const uint2 hi0_ab = l2::ld_stream_u2<l2::Evict::first>(bp0->hi_pair + p * 4u + c, pol);
            const uint2 hi1_ab = l2::ld_stream_u2<l2::Evict::first>(bp1->hi_pair + p * 4u + c, pol);

#pragma unroll 1
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t k_sub = blk * 1024u + p * 128u + (half << 6);
                const uint32_t k_next = k_sub + 64u;
                const uint32_t nxt = half ^ 1u;
                if (k_next < cols) {
                    load_x_q6_stage<N_TILES, kThreads>(x, cols, batch, k_next, s_x[nxt], tid);
                }

                const uint2 lo0 = l2::ld_stream_u2<l2::Evict::first>(
                    bp0->lo + p * 8u + (half << 2) + c, pol);
                const uint2 lo1 = l2::ld_stream_u2<l2::Evict::first>(
                    bp1->lo + p * 8u + (half << 2) + c, pol);
                const uint32_t hi0 = (half == 0u) ? hi0_ab.x : hi0_ab.y;
                const uint32_t hi1 = (half == 0u) ? hi1_ab.x : hi1_ab.y;
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint32_t gs0_h = (half == 0u) ? gs0_p : (gs0_p >> 16);
                const uint32_t gs1_h = (half == 0u) ? gs1_p : (gs1_p >> 16);

#pragma unroll 1
                for (uint32_t grp = 0u; grp < 2u; ++grp) {
                    const uint32_t sh = grp << 3;
                    q6_group32_mma<N_TILES>(
                        d, lo0, hi0, lo1, hi1, g, c, grp,
                        ue4m3_to_f32(static_cast<uint8_t>((gs0_h >> sh) & 0xFFu)),
                        ue4m3_to_f32(static_cast<uint8_t>((gs1_h >> sh) & 0xFFu)),
                        s_x[half]);
                }

                if (k_next < cols) {
                    __syncthreads();
                }
            }
        }
    }

    // Epilogue: recombine paired (hi, lo * 1024) accumulators, apply per-row FP32 scale, and store y[tok * rows + r].
    constexpr float kInv1024 = 1.0f / 1024.0f;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const float rsc0 = r0_ok ? r_scales[r0] : 0.0f;
    const float rsc1 = r1_ok ? r_scales[r1] : 0.0f;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const uint32_t tok = static_cast<uint32_t>(nt) * 4u + c;
        if (tok < batch) {
            if (r0_ok) y[static_cast<size_t>(tok) * rows + r0] = fmaf(d[nt][1], kInv1024, d[nt][0]) * rsc0;
            if (r1_ok) y[static_cast<size_t>(tok) * rows + r1] = fmaf(d[nt][3], kInv1024, d[nt][2]) * rsc1;
        }
    }
#else
    (void) blocks;
    (void) r_scales;
    (void) x;
    (void) y;
    (void) batch;
    (void) rows;
    (void) cols;
#endif
}

// =============================================================================
// Single-Pass BF16 Verify Tensor-Core Kernel (B <= 32, 1x Weight Read!)
// =============================================================================

template <int N_TILES, int WARPS_M>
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

    const uint4* w_row0 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r0_s) * cols);
    const uint4* w_row1 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r1_s) * cols);
    const uint64_t pol = l2::policy<l2::Evict::first>();

    // Double-buffered BF16 X tile: 2 stages x BN x 8 uint4 (64 BF16) = 2..8 KiB total SMEM.
    __shared__ __align__(16) uint4 s_x[2][kBN][8];

    float d[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d[nt][0] = 0.0f;
        d[nt][1] = 0.0f;
        d[nt][2] = 0.0f;
        d[nt][3] = 0.0f;
    }

    const uint32_t num_tiles = (cols + 63u) >> 6;
    const uint32_t swiz_g = bf16_smem_swiz_u4(g);
    const uint32_t col_h0 = c ^ swiz_g;
    const uint32_t col_h1 = (4u + c) ^ swiz_g;

    load_x_bf16_stage<N_TILES, kThreads>(x, cols, batch, 0u, s_x[0], tid);
    __syncthreads();

#pragma unroll 1
    for (uint32_t t = 0u; t < num_tiles; ++t) {
        const uint32_t cur = t & 1u;
        const uint32_t nxt = cur ^ 1u;
        const uint32_t k_base = t << 6;
        const uint32_t ku_base = t << 3;
        const bool full_tile = (k_base + 64u <= cols);

        // Issue both 32-weight (64-byte coalesced) halves for rows r0 & r1 before overlapping X preload.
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

        if (t + 1u < num_tiles) {
            load_x_bf16_stage<N_TILES, kThreads>(x, cols, batch, k_base + 64u, s_x[nxt], tid);
        }

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint32_t row_b = static_cast<uint32_t>(nt) * 8u + g;
            const uint4 xv_a = s_x[cur][row_b][col_h0];
            mma_m16n8k16_bf16_sm80(d[nt], w0_a.x, w1_a.x, w0_a.y, w1_a.y, xv_a.x, xv_a.y);
            mma_m16n8k16_bf16_sm80(d[nt], w0_a.z, w1_a.z, w0_a.w, w1_a.w, xv_a.z, xv_a.w);
            const uint4 xv_b = s_x[cur][row_b][col_h1];
            mma_m16n8k16_bf16_sm80(d[nt], w0_b.x, w1_b.x, w0_b.y, w1_b.y, xv_b.x, xv_b.y);
            mma_m16n8k16_bf16_sm80(d[nt], w0_b.z, w1_b.z, w0_b.w, w1_b.w, xv_b.z, xv_b.w);
        }

        if (t + 1u < num_tiles) {
            __syncthreads();
        }
    }

    constexpr float kInv256 = 1.0f / 256.0f;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const uint32_t tok = static_cast<uint32_t>(nt) * 4u + c;
        if (tok < batch) {
            if (r0_ok) y[static_cast<size_t>(tok) * rows + r0] = fmaf(d[nt][1], kInv256, d[nt][0]);
            if (r1_ok) y[static_cast<size_t>(tok) * rows + r1] = fmaf(d[nt][3], kInv256, d[nt][2]);
        }
    }
#else
    (void) w_bf16;
    (void) x;
    (void) y;
    (void) batch;
    (void) rows;
    (void) cols;
#endif
}

template <int N_TILES>
bool launch_q6_verify_b32(const Q6Matrix& w,
                          const float* x_dev,
                          float* y_dev,
                          uint32_t batch,
                          cudaStream_t cs,
                          std::string& err) {
    if (w.rows < 1024u) {
        constexpr int kWarpsM = 1;
        const uint32_t grid = (w.rows + 15u) / 16u;
        gemv_q6_verify_tc_b32_kernel<N_TILES, kWarpsM><<<grid, kWarpsM * 32u, 0, cs>>>(
            w.blocks, w.row_scales, x_dev, y_dev, batch, w.rows, w.cols);
    } else if (w.rows < 6144u && large_blackwell_decode()) {
        constexpr int kWarpsM = 2;
        const uint32_t grid = (w.rows + 31u) / 32u;
        gemv_q6_verify_tc_b32_kernel<N_TILES, kWarpsM><<<grid, kWarpsM * 32u, 0, cs>>>(
            w.blocks, w.row_scales, x_dev, y_dev, batch, w.rows, w.cols);
    } else {
        constexpr int kWarpsM = 4;
        const uint32_t grid = (w.rows + 63u) / 64u;
        gemv_q6_verify_tc_b32_kernel<N_TILES, kWarpsM><<<grid, kWarpsM * 32u, 0, cs>>>(
            w.blocks, w.row_scales, x_dev, y_dev, batch, w.rows, w.cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_verify_tc_b32 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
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
    if (rows < 1024u) {
        constexpr int kWarpsM = 1;
        const uint32_t grid = (rows + 15u) / 16u;
        gemv_bf16_verify_tc_b32_kernel<N_TILES, kWarpsM><<<grid, kWarpsM * 32u, 0, cs>>>(
            w_bf16_dev, x_dev, y_dev, batch, rows, cols);
    } else if (rows < 6144u && large_blackwell_decode()) {
        constexpr int kWarpsM = 2;
        const uint32_t grid = (rows + 31u) / 32u;
        gemv_bf16_verify_tc_b32_kernel<N_TILES, kWarpsM><<<grid, kWarpsM * 32u, 0, cs>>>(
            w_bf16_dev, x_dev, y_dev, batch, rows, cols);
    } else {
        constexpr int kWarpsM = 4;
        const uint32_t grid = (rows + 63u) / 64u;
        gemv_bf16_verify_tc_b32_kernel<N_TILES, kWarpsM><<<grid, kWarpsM * 32u, 0, cs>>>(
            w_bf16_dev, x_dev, y_dev, batch, rows, cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_bf16_verify_tc_b32 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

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
    // Portable fallback on pre-Ampere (< sm_80) or odd-16 K dimensions.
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
            // Each N_TILE holds 4 tokens as paired (hi, lo) columns:
            //   chunk <= 4 -> 1 tile, <= 8 -> 2 tiles, <= 16 -> 4 tiles, <= 24 -> 6 tiles, <= 32 -> 8 tiles.
            bool ok = false;
            if (chunk <= 4u) {
                ok = launch_bf16_verify_b32<1>(w_bf16_dev, xb, yb, chunk, rows, cols, cs, err);
            } else if (chunk <= 8u) {
                ok = launch_bf16_verify_b32<2>(w_bf16_dev, xb, yb, chunk, rows, cols, cs, err);
            } else if (chunk <= 16u) {
                ok = launch_bf16_verify_b32<4>(w_bf16_dev, xb, yb, chunk, rows, cols, cs, err);
            } else if (chunk <= 24u) {
                ok = launch_bf16_verify_b32<6>(w_bf16_dev, xb, yb, chunk, rows, cols, cs, err);
            } else {
                ok = launch_bf16_verify_b32<8>(w_bf16_dev, xb, yb, chunk, rows, cols, cs, err);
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
    if (w.blocks == nullptr || w.row_scales == nullptr || x_dev == nullptr || y_dev == nullptr) {
        err = "gemv_q6_verify_tc_b32: null device pointer";
        return false;
    }
    if ((w.cols & 1023u) != 0u) {
        err = "gemv_q6_verify_tc_b32 requires cols % 1024 == 0";
        return false;
    }
    // Bit-plane repacked matrices (lm_head) and pre-Ampere (< sm_80) fall back cleanly.
    if (q6_is_bitplane(w) || detail::current_device_cc() < 80) {
        return gemv_q6_batch_exact(w, x_dev, y_dev, batch, stream, err);
    }

    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0u;
    while (off < batch) {
        const uint32_t chunk = (batch - off > 32u) ? 32u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (chunk == 1u) {
            if (!gemv_q6(w, xb, yb, stream, err)) return false;
        } else {
            // Each N_TILE holds 4 tokens as paired 2xFP16 (hi, lo*1024) columns:
            //   chunk <= 4 -> 1 tile, <= 8 -> 2 tiles, <= 16 -> 4 tiles, <= 24 -> 6 tiles, <= 32 -> 8 tiles.
            bool ok = false;
            if (chunk <= 4u) {
                ok = launch_q6_verify_b32<1>(w, xb, yb, chunk, cs, err);
            } else if (chunk <= 8u) {
                ok = launch_q6_verify_b32<2>(w, xb, yb, chunk, cs, err);
            } else if (chunk <= 16u) {
                ok = launch_q6_verify_b32<4>(w, xb, yb, chunk, cs, err);
            } else if (chunk <= 24u) {
                ok = launch_q6_verify_b32<6>(w, xb, yb, chunk, cs, err);
            } else {
                ok = launch_q6_verify_b32<8>(w, xb, yb, chunk, cs, err);
            }
            if (!ok) return false;
        }
        off += chunk;
    }
    return true;
}

}  // namespace extensa::ops
