#pragma once

// Deterministic 128-point Randomized Walsh-Hadamard Transform (RHT-128):
//   y = (1 / sqrt(128)) * H_128 * diag(s) * x
// where s[c] in {-1, +1} is derived from SplitMix64(c + kRht128Seed).
// Because Q = (1 / sqrt(128)) * H_128 * diag(s) is strictly orthogonal (Q^T Q = I_128),
//   (Q w) . (Q x) = w . x
// holds exactly (up to FP32 rounding) when both weights and activations apply the same forward transform.
//
// GPU warp primitive `rht128_warp_f4`:
//   One 32-lane warp holding 4 contiguous floats per lane (float4) spans EXACTLY 128 contiguous elements.
//   Executes all 7 butterfly stages in registers (2 intra-thread + 5 __shfl_xor_sync) with 0 SMEM and 0 barriers!

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define EXTENSA_HD __host__ __device__ __forceinline__
#else
#define EXTENSA_HD inline
#endif

namespace extensa::ops {

inline constexpr uint32_t kRht128Block = 128u;
inline constexpr uint64_t kRht128Seed = 0x5248543132385F31ull;  // "RHT128_1"
inline constexpr float kRht128InvSqrt = 0.08838834764831844f;   // 1 / sqrt(128)

EXTENSA_HD float rht128_sign(uint32_t col) {
    uint64_t z = static_cast<uint64_t>(col) + kRht128Seed;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return (z & 1ull) ? -1.0f : 1.0f;
}

// Host reference forward RHT-128 over `cols` floats (requires cols % 128 == 0).
inline void rht128_rotate_host(const float* src, float* dst, uint32_t cols) {
    for (uint32_t base = 0u; base < cols; base += 128u) {
        float buf[128];
        for (uint32_t i = 0u; i < 128u; ++i) {
            buf[i] = src[base + i] * rht128_sign(base + i);
        }
        for (uint32_t step = 1u; step < 128u; step <<= 1) {
            for (uint32_t i = 0u; i < 128u; i += (step << 1)) {
                for (uint32_t j = 0u; j < step; ++j) {
                    const float a = buf[i + j];
                    const float b = buf[i + j + step];
                    buf[i + j] = a + b;
                    buf[i + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0u; i < 128u; ++i) {
            dst[base + i] = buf[i] * kRht128InvSqrt;
        }
    }
}

#if defined(__CUDACC__)
// Warp-local 128-point RHT on 32 lanes x float4 (4 contiguous elements per lane = 128 elements).
// `chunk_col_base` must be a multiple of 128; `lane` must be threadIdx.x & 31.
// Zero shared memory, zero barriers, zero register spills; portable across sm_61..sm_120a.
__device__ __forceinline__ float4 rht128_warp_f4(float4 v, uint32_t chunk_col_base, uint32_t lane) {
    const uint32_t c0 = chunk_col_base + (lane << 2);
    v.x *= rht128_sign(c0 + 0u);
    v.y *= rht128_sign(c0 + 1u);
    v.z *= rht128_sign(c0 + 2u);
    v.w *= rht128_sign(c0 + 3u);

    // Stage 0 (stride 1) and Stage 1 (stride 2): intra-thread 4-point Walsh-Hadamard.
    const float t0 = v.x + v.y;
    const float t1 = v.x - v.y;
    const float t2 = v.z + v.w;
    const float t3 = v.z - v.w;

    float u0 = t0 + t2;
    float u1 = t1 + t3;
    float u2 = t0 - t2;
    float u3 = t1 - t3;

    // Stages 2..6 (strides 4, 8, 16, 32, 64 -> lane XOR offsets 1, 2, 4, 8, 16).
#pragma unroll
    for (uint32_t off = 1u; off <= 16u; off <<= 1) {
        const bool hi = (lane & off) != 0u;
        const float p0 = __shfl_xor_sync(0xffffffffu, u0, static_cast<int>(off), 32);
        const float p1 = __shfl_xor_sync(0xffffffffu, u1, static_cast<int>(off), 32);
        const float p2 = __shfl_xor_sync(0xffffffffu, u2, static_cast<int>(off), 32);
        const float p3 = __shfl_xor_sync(0xffffffffu, u3, static_cast<int>(off), 32);
        u0 = hi ? (p0 - u0) : (u0 + p0);
        u1 = hi ? (p1 - u1) : (u1 + p1);
        u2 = hi ? (p2 - u2) : (u2 + p2);
        u3 = hi ? (p3 - u3) : (u3 + p3);
    }

    return make_float4(u0 * kRht128InvSqrt,
                       u1 * kRht128InvSqrt,
                       u2 * kRht128InvSqrt,
                       u3 * kRht128InvSqrt);
}
#endif

}  // namespace extensa::ops

#undef EXTENSA_HD
