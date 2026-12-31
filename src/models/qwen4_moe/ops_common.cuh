#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/pdl.cuh"
#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/philox.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>


namespace extensa::models::qwen4_moe::kernels {
namespace detail {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    return v;
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    __half h = __float2half(f);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float f16_to_f32(uint16_t b) {
    return __half2float(*reinterpret_cast<const __half*>(&b));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return ::extensa::ops::fp8_e4m3_to_f32_fast(static_cast<uint32_t>(b));
#else
    return __half2float(::extensa::ops::fp8_e4m3_to_halfraw(b));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    // Software warp-level fallback for pre-sm_80 targets (identical PTX m16n8k16 fragment layout).
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t c0 = 2u * t;
    const uint32_t c1 = c0 + 1u;
#pragma unroll
    for (uint32_t k_half = 0u; k_half < 2u; ++k_half) {
        const uint32_t a_lo = (k_half == 0u) ? a0 : a2;
        const uint32_t a_hi = (k_half == 0u) ? a1 : a3;
        const uint32_t b_cur = (k_half == 0u) ? b0 : b1;
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t av0 = __shfl_sync(0xffffffffu, a_lo, static_cast<int>((g << 2) | s));
            const uint32_t av1 = __shfl_sync(0xffffffffu, a_hi, static_cast<int>((g << 2) | s));
            const uint32_t bv0 = __shfl_sync(0xffffffffu, b_cur, static_cast<int>((c0 << 2) | s));
            const uint32_t bv1 = __shfl_sync(0xffffffffu, b_cur, static_cast<int>((c1 << 2) | s));
            const float a0x = bf16_to_f32(static_cast<uint16_t>(av0 & 0xFFFFu));
            const float a0y = bf16_to_f32(static_cast<uint16_t>(av0 >> 16));
            const float a1x = bf16_to_f32(static_cast<uint16_t>(av1 & 0xFFFFu));
            const float a1y = bf16_to_f32(static_cast<uint16_t>(av1 >> 16));
            const float b0x = bf16_to_f32(static_cast<uint16_t>(bv0 & 0xFFFFu));
            const float b0y = bf16_to_f32(static_cast<uint16_t>(bv0 >> 16));
            const float b1x = bf16_to_f32(static_cast<uint16_t>(bv1 & 0xFFFFu));
            const float b1y = bf16_to_f32(static_cast<uint16_t>(bv1 >> 16));
            d0 = fmaf(a0x, b0x, fmaf(a0y, b0y, d0));
            d1 = fmaf(a0x, b1x, fmaf(a0y, b1y, d1));
            d2 = fmaf(a1x, b0x, fmaf(a1y, b0y, d2));
            d3 = fmaf(a1x, b1x, fmaf(a1y, b1y, d3));
        }
    }
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1)
    );
#else
    // Software warp-level fallback for pre-sm_80 targets (identical PTX m16n8k16 fragment layout).
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t c0 = 2u * t;
    const uint32_t c1 = c0 + 1u;
#pragma unroll
    for (uint32_t k_half = 0u; k_half < 2u; ++k_half) {
        const uint32_t a_lo = (k_half == 0u) ? a0 : a2;
        const uint32_t a_hi = (k_half == 0u) ? a1 : a3;
        const uint32_t b_cur = (k_half == 0u) ? b0 : b1;
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t av0 = __shfl_sync(0xffffffffu, a_lo, static_cast<int>((g << 2) | s));
            const uint32_t av1 = __shfl_sync(0xffffffffu, a_hi, static_cast<int>((g << 2) | s));
            const uint32_t bv0 = __shfl_sync(0xffffffffu, b_cur, static_cast<int>((c0 << 2) | s));
            const uint32_t bv1 = __shfl_sync(0xffffffffu, b_cur, static_cast<int>((c1 << 2) | s));
            const float2 a0f = __half22float2(*reinterpret_cast<const __half2*>(&av0));
            const float2 a1f = __half22float2(*reinterpret_cast<const __half2*>(&av1));
            const float2 b0f = __half22float2(*reinterpret_cast<const __half2*>(&bv0));
            const float2 b1f = __half22float2(*reinterpret_cast<const __half2*>(&bv1));
            d0 = fmaf(a0f.x, b0f.x, fmaf(a0f.y, b0f.y, d0));
            d1 = fmaf(a0f.x, b1f.x, fmaf(a0f.y, b1f.y, d1));
            d2 = fmaf(a1f.x, b0f.x, fmaf(a1f.y, b0f.y, d2));
            d3 = fmaf(a1f.x, b1f.x, fmaf(a1f.y, b1f.y, d3));
        }
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template <bool UseQmmaSf = true>
__device__ __forceinline__ void mma_m16n8k32_fp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if __CUDA_ARCH__ >= 1200
    if constexpr (UseQmmaSf) {
        // Consumer Blackwell (sm_120a): block-scaled MXFP8 MMA with constant UE8M0 unit scales (0x7f = 1.0)
        // emits full-rate QMMA.SF (2.0x FP8 Tensor Core throughput vs half-rate plain QMMA) with identical math.
        constexpr uint32_t kUnitScaleUe8m0 = 0x7f7f7f7fu;
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
            "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(kUnitScaleUe8m0), "r"(kUnitScaleUe8m0)
        );
        return;
    }
#endif
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
[[maybe_unused]] __device__ __forceinline__ uint32_t fp8x2_to_f16x2_u32(uint16_t pair) {
    const __half2_raw r = ::extensa::ops::fp8x2_e4m3_to_halfraw2(pair);
    return *reinterpret_cast<const uint32_t*>(&r);
}
#endif

__device__ __forceinline__ uint16_t f32x2_to_fp8x2_u16(float a, float b) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t pack_f32x2_f16x2_u32(float a, float b) {
    const __half2 h2 = __halves2half2(__float2half(a), __float2half(b));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// Exact 100%-lossless 4-bit sign-magnitude (bit3=sign, bits0..2=|q| in 0..7) -> FP8-E4M3!
// 6 hardware instructions (__byte_perm + sign-bit scatter) for 4 elements; zero memory traffic.
__device__ __forceinline__ uint32_t int4x4_to_fp8x4(uint32_t nibs16) {
    const uint32_t mag = __byte_perm(0x44403800u, 0x4E4C4A48u, nibs16 & 0x7777u);
    const uint32_t sgn = ((nibs16 & 0x0008u) << 4) | ((nibs16 & 0x0080u) << 8)
                       | ((nibs16 & 0x0800u) << 12) | ((nibs16 & 0x8000u) << 16);
    return mag | sgn;
}

__device__ __forceinline__ float decode_i4_nib(uint32_t pk, uint32_t shift) {
    const uint32_t nib = (pk >> shift) & 0xFu;
    const int mag = static_cast<int>(nib & 7u);
    return static_cast<float>((nib & 8u) ? -mag : mag);
}

// Unsigned E5M3 (top 8 bits of non-negative IEEE-754 FP16, codes 0..247 -> 0 or [7.63e-6 .. 61440]).
__device__ __forceinline__ uint16_t ue5m3_to_f16_bits(uint8_t u) {
    return static_cast<uint16_t>(u) << 7;
}

__device__ __forceinline__ float ue5m3_to_f32(uint8_t u) {
    return f16_to_f32(ue5m3_to_f16_bits(u));
}

__device__ __forceinline__ int f32_to_ue5m3_code(float s) {
    const __half h = __float2half(fminf(fmaxf(s, 0.0f), 61440.0f));
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(&h);
    const int u = static_cast<int>((bits + 64u) >> 7);
    return max(1, min(247, u));
}

// Exact E2M1 nibble ({0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}) -> float32 (3 integer ops, 0 LUT).
__device__ __forceinline__ float decode_e2m1_nib(uint32_t pk, uint32_t shift) {
    const uint32_t nib = (pk >> shift) & 0xFu;
    const uint32_t m2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float mag = static_cast<float>(m2) * 0.5f;
    return (nib & 8u) ? -mag : mag;
}

// Convert a packed pair of group-16 UE5M3 scales (lo | hi<<8) to the FP16 bit pattern of max(lo, hi).
__device__ __forceinline__ uint16_t ue5m3_pair_max_f16(uint16_t pair) {
    const uint8_t u0 = static_cast<uint8_t>(pair & 0xFFu);
    const uint8_t u1 = static_cast<uint8_t>(pair >> 8);
    return ue5m3_to_f16_bits(u0 > u1 ? u0 : u1);
}

__device__ __forceinline__ uint4 ue5m3_uint4_to_f16max(uint4 sc) {
    auto cvt2 = [](uint32_t w) -> uint32_t {
        return static_cast<uint32_t>(ue5m3_pair_max_f16(static_cast<uint16_t>(w & 0xFFFFu))) |
               (static_cast<uint32_t>(ue5m3_pair_max_f16(static_cast<uint16_t>(w >> 16))) << 16);
    };
    return make_uint4(cvt2(sc.x), cvt2(sc.y), cvt2(sc.z), cvt2(sc.w));
}

// Branchless scale ratio ue5m3(u_self) / max(ue5m3(u_lo), ue5m3(u_hi)) broadcast to FP16x2.
// Zero warp divergence even when lo/hi lanes in the same warp have unequal scales.
__device__ __forceinline__ __half2 ue5m3_pair_ratio_h2(uint16_t sc_pair, bool is_hi_half) {
    const uint32_t u0 = sc_pair & 0xFFu;
    const uint32_t u1 = sc_pair >> 8;
    const uint32_t u_self = is_hi_half ? u1 : u0;
    const uint32_t u_max = (u0 > u1) ? u0 : u1;
    const uint32_t u_den = (u_max != 0u) ? u_max : 120u;  // 120 << 7 = 0x3C00 (1.0h)
    const float f_self = ue5m3_to_f32(static_cast<uint8_t>(u_self));
    const float f_den = ue5m3_to_f32(static_cast<uint8_t>(u_den));
    const float r = (u_max == 0u) ? 0.0f : ((u_self == u_max) ? 1.0f : __fdividef(f_self, f_den));
    return __float2half2_rn(r);
}

// Convert a packed uint32_t of 8 E2M1 nibbles (all in one 16-dim half of a 32-dim group) into
// 8 FP8-E4M3 bytes (uint2) normalized against max(u_lo, u_hi) for a single outer K=32 FP16 scale.
// Uses native sm_120a cvt.rn.f16x2.e2m1x2 + __hmul2 + cvt.rn.satfinite.e4m3x2.f16x2 (0 divergence!).
__device__ __forceinline__ uint2 nvfp4x8_pair_to_fp8x8(uint32_t pk, uint16_t sc_pair, bool is_hi_half) {
    const __half2 r_h2 = ue5m3_pair_ratio_h2(sc_pair, is_hi_half);
    uint32_t h[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(pk));
#else
    const __half2_raw h0 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(pk & 0xFFu));
    const __half2_raw h1 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((pk >> 8) & 0xFFu));
    const __half2_raw h2 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((pk >> 16) & 0xFFu));
    const __half2_raw h3 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(pk >> 24));
    h[0] = *reinterpret_cast<const uint32_t*>(&h0);
    h[1] = *reinterpret_cast<const uint32_t*>(&h1);
    h[2] = *reinterpret_cast<const uint32_t*>(&h2);
    h[3] = *reinterpret_cast<const uint32_t*>(&h3);
#endif
    const __half2 s0 = __hmul2(*reinterpret_cast<const __half2*>(&h[0]), r_h2);
    const __half2 s1 = __hmul2(*reinterpret_cast<const __half2*>(&h[1]), r_h2);
    const __half2 s2 = __hmul2(*reinterpret_cast<const __half2*>(&h[2]), r_h2);
    const __half2 s3 = __hmul2(*reinterpret_cast<const __half2*>(&h[3]), r_h2);
    const uint32_t p0 = static_cast<uint32_t>(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&s0), __NV_SATFINITE, __NV_E4M3));
    const uint32_t p1 = static_cast<uint32_t>(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&s1), __NV_SATFINITE, __NV_E4M3));
    const uint32_t p2 = static_cast<uint32_t>(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&s2), __NV_SATFINITE, __NV_E4M3));
    const uint32_t p3 = static_cast<uint32_t>(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&s3), __NV_SATFINITE, __NV_E4M3));
    return make_uint2(p0 | (p1 << 16), p2 | (p3 << 16));
}

// Broadcast the g32=(lane>>2) UE5M3 scale pair for token `tok_lane` (0..3) from lane `tok_lane`'s uint4.
__device__ __forceinline__ uint16_t shfl_sc_pair_for_lane(uint4 sc_reg, uint32_t tok_lane, uint32_t lane) {
    const uint32_t wx = __shfl_sync(0xffffffffu, sc_reg.x, static_cast<int>(tok_lane));
    const uint32_t wy = __shfl_sync(0xffffffffu, sc_reg.y, static_cast<int>(tok_lane));
    const uint32_t wz = __shfl_sync(0xffffffffu, sc_reg.z, static_cast<int>(tok_lane));
    const uint32_t ww = __shfl_sync(0xffffffffu, sc_reg.w, static_cast<int>(tok_lane));
    const uint32_t g32 = lane >> 2;
    const uint32_t src_w = (g32 < 2u) ? wx : ((g32 < 4u) ? wy : ((g32 < 6u) ? wz : ww));
    return (g32 & 1u) ? static_cast<uint16_t>(src_w >> 16) : static_cast<uint16_t>(src_w & 0xFFFFu);
}

inline bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// SPEC-09 A': Exact FP64-computed IEEE-754 float32 RoPE inv_freq for Qwen4 QSA (theta=1e7, n_rot=64).
// Eliminates per-thread powf() AND matches HuggingFace float64->float32 RoPE frequency precision at 128K!
__constant__ float kQsaRopeInvFreq64[32] = {
    1.000000000e+00f, 6.042963862e-01f, 3.651741147e-01f, 2.206734121e-01f,
    1.333521456e-01f, 8.058422059e-02f, 4.869675264e-02f, 2.942727134e-02f,
    1.778279431e-02f, 1.074607857e-02f, 6.493816152e-03f, 3.924189601e-03f,
    2.371373819e-03f, 1.433012541e-03f, 8.659643354e-04f, 5.232990952e-04f,
    3.162277571e-04f, 1.910952997e-04f, 1.154782003e-04f, 6.978306192e-05f,
    4.216964953e-05f, 2.548296834e-05f, 1.539926598e-05f, 9.305720596e-06f,
    5.623413472e-06f, 3.398208264e-06f, 2.053525122e-06f, 1.240937763e-06f,
    7.498941841e-07f, 4.531583500e-07f, 2.738419767e-07f, 1.654817083e-07f,
};

__device__ __forceinline__ float qsa_rope_inv_freq(uint32_t pair, float theta_scale) {
    if (theta_scale < 0.0f && pair < 32u) return kQsaRopeInvFreq64[pair];
    return powf(theta_scale, static_cast<float>(pair));
}

inline float qsa_rope_theta_scale_arg(double rope_theta, uint32_t n_rot) {
    if (n_rot == 64u && std::fabs(rope_theta - 1e7) < 1e-3) return -1.0f;
    return static_cast<float>(std::pow(rope_theta, -2.0 / static_cast<double>(n_rot)));
}


}  // namespace detail
}  // namespace extensa::models::qwen4_moe::kernels
