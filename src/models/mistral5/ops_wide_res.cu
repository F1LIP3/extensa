// Module: Mistral 5 3-Stream Wide Residual & shortcut_moe_pos1 fused CUDA kernels.
// Header: include/extensa/models/mistral5/ops_wide_res.hpp
// Exact math:
//   - Init: H[b, s, d] = emb[b, d] (BF16 storage, num_streams=3).
//   - Read (RAW streams FIRST, THEN RMSNorm — NOT Qwen4's norm-first HC):
//       x_read = sum_{s} sigmoid(read_logit[s]) * fp32(H[s])
//       y      = x_read * rsqrt(mean(x_read^2) + eps) * gamma
//   - Write (strict FP32 math before rounding once to BF16):
//       rho_s = 1.0f - max_forget * sigmoid(-retention_logit[s])
//       w_s   = 2.0f * sigmoid(write_logits[s])
//       H'[s] = bf16(rho_s * fp32(H[s]) + w_s * (delta_a + delta_b))
//   - Fused wide_write_dual_read_rmsnorm: single pass over H updating H and emitting both
//     next mixer read+RMSNorm and shortcut_moe_reader+shortcut_moe_pre_norm (+ optional per-32 MXFP8 quant).
//
// Performance design (RTX 5090 sm_120a / Ada sm_89):
//   - 768 threads/CTA (24 warps), 4 contiguous elements/thread (float4 = 16B FP32, uint2 = 8B BF16):
//     * For Mistral 5 Nano dim=3072: 768 * 4 = 3072 EXACT -> 1 single iteration, 0 loops, 0 bounds checks!
//     * 100% coalesced full-cache-line transactions (256B/warp BF16 = 2 lines, 512B/warp FP32 = 4 lines).
//     * Dedicated branch-free hot kernel for 3-stream FP32-out decode/verify/prefill (~292 SASS instrs vs 21K!).
//     * Warp-0 parallel 12-lane sigmoid prologue + __syncthreads() BEFORE pdl_wait(); coherent ld.global AFTER pdl_wait().
//     * Single reduction __syncthreads() (all warps reduce 24 warp-sums via 1 LDS + 5 shfl_xor, no 2nd barrier).
//     * Full ::extensa::pdl_launch() across every kernel for Hopper/Blackwell PDL overlap.
//     * Bit-identical H' and RMSNorm reduction order across hot, general vec4, and unfused write+read paths.
// Targets: sm_61, sm_75, sm_86, sm_89, sm_120a.

#include "extensa/models/mistral5/ops_wide_res.hpp"
#include "extensa/core/pdl.cuh"
#include "extensa/ops/rht128.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace extensa::models::mistral5::kernels {
namespace {

constexpr uint32_t kMaxWideStreams = 8u;
constexpr uint32_t kVecBlockThreads = 768u;
constexpr uint32_t kVecNumWarps = kVecBlockThreads >> 5;  // 24 warps
constexpr uint32_t kVecElemsPerChunk = kVecBlockThreads * 4u;  // 3072 exact (Nano=1 chunk, Flash 5632=2 chunks)
constexpr uint32_t kMaxVecChunks = 2u;  // covers dim<=6144 in registers with 0 stack spills

// ---------------------------------------------------------------------------
// PDL coherence helpers (prevent ptxas from hoisting predecessor loads above
// griddepcontrol.wait or using stale non-coherent ld.global.nc on sm_90+).
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ const T* pdl_coherent(const T* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("" : "+l"(ptr) :: "memory");
#endif
    return ptr;
}

template <typename T>
__device__ __forceinline__ T* pdl_coherent_mut(T* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("" : "+l"(ptr) :: "memory");
#endif
    return ptr;
}

__device__ __forceinline__ float4 ld_coherent_f4(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

__device__ __forceinline__ uint4 ld_coherent_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint2 ld_coherent_u2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint2*>(p);
#endif
}

__device__ __forceinline__ void st_global_u2(void* p, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("st.global.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
#else
    *reinterpret_cast<uint2*>(p) = v;
#endif
}

__device__ __forceinline__ float ld_coherent_f32(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint16_t ld_coherent_u16(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint16_t v;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

// ---------------------------------------------------------------------------
// Scalar / packed math & conversion helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    const __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pair));
#else
    return make_float2(__uint_as_float((pair & 0xFFFFu) << 16),
                       __uint_as_float(pair & 0xFFFF0000u));
#endif
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    return static_cast<uint32_t>(f32_to_bf16(a)) | (static_cast<uint32_t>(f32_to_bf16(b)) << 16);
#endif
}

__device__ __forceinline__ float4 bf16x4_to_f32x4(uint2 raw) {
    const float2 lo = bf16x2_to_f32x2(raw.x);
    const float2 hi = bf16x2_to_f32x2(raw.y);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 f32x4_to_bf16x4(float4 v) {
    return make_uint2(f32x2_to_bf16x2(v.x, v.y), f32x2_to_bf16x2(v.z, v.w));
}

__device__ __forceinline__ float4 load_vec4_coherent(const void* ptr, uint64_t idx4, bool is_bf16) {
    if (is_bf16) {
        return bf16x4_to_f32x4(ld_coherent_u2(static_cast<const uint16_t*>(ptr) + idx4));
    }
    return ld_coherent_f4(static_cast<const float*>(ptr) + idx4);
}

__device__ __forceinline__ float4 load_vec4_ro(const void* ptr, uint64_t idx4, bool is_bf16) {
    if (is_bf16) {
        return bf16x4_to_f32x4(__ldg(reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(ptr) + idx4)));
    }
    return __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(ptr) + idx4));
}

__device__ __forceinline__ float load_elem_coherent(const void* ptr, uint64_t idx, bool is_bf16) {
    if (is_bf16) {
        return bf16_to_f32(ld_coherent_u16(static_cast<const uint16_t*>(ptr) + idx));
    }
    return ld_coherent_f32(static_cast<const float*>(ptr) + idx);
}

__device__ __forceinline__ float load_elem_ro(const void* ptr, uint64_t idx, bool is_bf16) {
    if (is_bf16) {
        return bf16_to_f32(__ldg(static_cast<const uint16_t*>(ptr) + idx));
    }
    return __ldg(static_cast<const float*>(ptr) + idx);
}

__device__ __forceinline__ float sum_sq4(float4 v) {
    return fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x)));
}

// ---------------------------------------------------------------------------
// Dynamic per-32 MXFP8 (E4M3 + UE8M0) activation quantization helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ void store_mxfp8_scale(uint8_t e8m0,
                                                  uint64_t scale_row_idx,
                                                  uint32_t group_idx,
                                                  uint32_t dim,
                                                  const WideResFp8QuantOut& out) {
    if (out.scales_out == nullptr) return;
    uint64_t sc_off;
    if (out.swizzle_scales) {
        const uint64_t r = scale_row_idx;
        const uint64_t g = group_idx;
        const uint64_t kg_pad = ((static_cast<uint64_t>(dim) / 32ull) + 3ull) & ~3ull;
        sc_off = (g & 3ull) + (g >> 2) * 512ull + (r & 31ull) * 16ull +
                 ((r & 127ull) >> 5) * 4ull + (r >> 7) * 128ull * kg_pad;
    } else {
        sc_off = scale_row_idx * (static_cast<uint64_t>(dim) / 32ull) + group_idx;
    }
    out.scales_out[sc_off] = e8m0;
}

// 8-lane sub-warp per-32 MXFP8 quant for 4 contiguous elements/thread (coalesced uint32 store!).
// Requires (dim % 32 == 0) so `active = (d4 < dim)` is uniform across each 8-lane sub-warp.
__device__ __forceinline__ void quantize_subwarp8_vec4_mxfp8(float4 val,
                                                             bool active,
                                                             uint64_t scale_row_idx,
                                                             uint32_t group_idx,
                                                             uint32_t dim,
                                                             uint32_t d4,
                                                             uint64_t row_elem_base,
                                                             const WideResFp8QuantOut& out) {
    float amax = active ? fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)),
                                fmaxf(fabsf(val.z), fabsf(val.w)))
                        : 0.0f;
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));

    const uint32_t bits = __float_as_uint(__fdiv_rn(amax, 448.0f));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t e8m0 = exp + (((mant != 0u) && ((exp != 0u) || (mant > 0x400000u))) ? 1u : 0u);
    if (e8m0 > 254u) e8m0 = 254u;
    const float inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);

    if (active) {
        const float q0 = fminf(fmaxf(val.x * inv_scale, -448.0f), 448.0f);
        const float q1 = fminf(fmaxf(val.y * inv_scale, -448.0f), 448.0f);
        const float q2 = fminf(fmaxf(val.z * inv_scale, -448.0f), 448.0f);
        const float q3 = fminf(fmaxf(val.w * inv_scale, -448.0f), 448.0f);
        const uint32_t b0 = static_cast<uint32_t>(
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(q0, __NV_SATFINITE, __NV_E4M3)));
        const uint32_t b1 = static_cast<uint32_t>(
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(q1, __NV_SATFINITE, __NV_E4M3)));
        const uint32_t b2 = static_cast<uint32_t>(
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(q2, __NV_SATFINITE, __NV_E4M3)));
        const uint32_t b3 = static_cast<uint32_t>(
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(q3, __NV_SATFINITE, __NV_E4M3)));
        *reinterpret_cast<uint32_t*>(out.fp8_out + row_elem_base + d4) =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if ((d4 & 31u) == 0u && active) {
        store_mxfp8_scale(static_cast<uint8_t>(e8m0), scale_row_idx, group_idx, dim, out);
    }
}

// 32-lane warp per-32 MXFP8 quant for scalar fallback path.
__device__ __forceinline__ void quantize_warp32_mxfp8(float val,
                                                      bool active,
                                                      uint64_t scale_row_idx,
                                                      uint32_t group_idx,
                                                      uint32_t dim,
                                                      uint32_t d,
                                                      uint64_t row_elem_base,
                                                      const WideResFp8QuantOut& out) {
    const float amax = warp_max(active ? fabsf(val) : 0.0f);
    const uint32_t bits = __float_as_uint(__fdiv_rn(amax, 448.0f));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t e8m0 = exp + (((mant != 0u) && ((exp != 0u) || (mant > 0x400000u))) ? 1u : 0u);
    if (e8m0 > 254u) e8m0 = 254u;
    const float inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
    if (active) {
        const float qv = fminf(fmaxf(val * inv_scale, -448.0f), 448.0f);
        out.fp8_out[row_elem_base + d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
    }
    if ((d & 31u) == 0u && (group_idx * 32u) < dim) {
        store_mxfp8_scale(static_cast<uint8_t>(e8m0), scale_row_idx, group_idx, dim, out);
    }
}

// ---------------------------------------------------------------------------
// Dynamic per-32 symmetric INT8 (Q8_1) activation quantization helpers
// Bit-identical to quantize_f32_to_q8_1 in src/ops/gemv_q6.cu:
//   - 8 threads x 4 elements = 32 elements = 1 exact Q8_1 block!
//   - 3-step __shfl_xor_sync(..., 4/2/1, 8) sub-warp amax + optional exact 32*sum(q)
//   - Zero SMEM, zero __syncthreads(), coalesced uint32 (int8x4) store!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void quantize_subwarp8_vec4_q8_1(float4 val,
                                                            bool active,
                                                            uint64_t batch_idx,
                                                            uint32_t group_idx,
                                                            uint32_t dim,
                                                            uint32_t d4,
                                                            uint64_t row_elem_base,
                                                            int8_t* __restrict__ q_out,
                                                            float* __restrict__ sc_out,
                                                            int32_t* __restrict__ sum_out) {
    float amax = active ? fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)),
                                fmaxf(fabsf(val.z), fabsf(val.w)))
                        : 0.0f;
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));

    const bool nz = (amax > 1e-30f);
    const float inv = nz ? (127.0f / amax) : 0.0f;
    const float xsc = nz ? (amax * (1.0f / 127.0f)) : 0.0f;

    const int q0 = active ? max(-127, min(127, __float2int_rn(val.x * inv))) : 0;
    const int q1 = active ? max(-127, min(127, __float2int_rn(val.y * inv))) : 0;
    const int q2 = active ? max(-127, min(127, __float2int_rn(val.z * inv))) : 0;
    const int q3 = active ? max(-127, min(127, __float2int_rn(val.w * inv))) : 0;

    if (active) {
        const uint32_t pk = static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        *reinterpret_cast<uint32_t*>(q_out + row_elem_base + d4) = pk;
    }

    int s32 = 0;
    if (sum_out != nullptr) {
        s32 = (q0 + q1) + (q2 + q3);
        s32 += __shfl_xor_sync(0xffffffffu, s32, 4, 8);
        s32 += __shfl_xor_sync(0xffffffffu, s32, 2, 8);
        s32 += __shfl_xor_sync(0xffffffffu, s32, 1, 8);
    }

    if ((d4 & 31u) == 0u && active) {
        const uint64_t g_off = batch_idx * static_cast<uint64_t>(dim >> 5) + group_idx;
        sc_out[g_off] = xsc;
        if (sum_out != nullptr) {
            sum_out[g_off] = s32 << 5;
        }
    }
}

__device__ __forceinline__ void quantize_warp32_q8_1(float val,
                                                     bool active,
                                                     uint64_t batch_idx,
                                                     uint32_t group_idx,
                                                     uint32_t dim,
                                                     uint32_t d,
                                                     uint64_t row_elem_base,
                                                     int8_t* __restrict__ q_out,
                                                     float* __restrict__ sc_out,
                                                     int32_t* __restrict__ sum_out) {
    const float amax = warp_max(active ? fabsf(val) : 0.0f);
    const bool nz = (amax > 1e-30f);
    const float inv = nz ? (127.0f / amax) : 0.0f;
    const float xsc = nz ? (amax * (1.0f / 127.0f)) : 0.0f;
    const int q = active ? max(-127, min(127, __float2int_rn(val * inv))) : 0;
    if (active) {
        q_out[row_elem_base + d] = static_cast<int8_t>(q);
    }
    int s32 = q;
    if (sum_out != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s32 += __shfl_xor_sync(0xffffffffu, s32, off, 32);
        }
    }
    if ((d & 31u) == 0u && (group_idx * 32u) < dim) {
        const uint64_t g_off = batch_idx * static_cast<uint64_t>(dim >> 5) + group_idx;
        sc_out[g_off] = xsc;
        if (sum_out != nullptr) {
            sum_out[g_off] = s32 << 5;
        }
    }
}

// ===========================================================================
// 1. wide_res_init_kernel: replicate BF16 embeddings -> BF16 H[batch, R, dim]
// ===========================================================================
__global__ void __launch_bounds__(256)
wide_res_init_kernel(const uint16_t* __restrict__ emb_bf16,
                     uint16_t* __restrict__ H_bf16,
                     uint32_t dim,
                     uint32_t num_streams,
                     bool vec8) {
    const uint64_t b = blockIdx.y;
    ::extensa::pdl_wait();
    const uint16_t* emb_coh = pdl_coherent(emb_bf16);
    if (vec8) {
        const uint32_t d8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
        if (d8 < dim) {
            const uint4 v = ld_coherent_u4(emb_coh + b * dim + d8);
            const uint64_t h_base = b * num_streams * dim + d8;
            if (num_streams == 3u) {
                *reinterpret_cast<uint4*>(H_bf16 + h_base) = v;
                *reinterpret_cast<uint4*>(H_bf16 + h_base + dim) = v;
                *reinterpret_cast<uint4*>(H_bf16 + h_base + 2ull * dim) = v;
            } else {
                for (uint32_t s = 0u; s < num_streams; ++s) {
                    *reinterpret_cast<uint4*>(H_bf16 + h_base + static_cast<uint64_t>(s) * dim) = v;
                }
            }
        }
    } else {
        const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
        if (d < dim) {
            const uint16_t v = ld_coherent_u16(emb_coh + b * dim + d);
            const uint64_t h_base = b * num_streams * dim + d;
            for (uint32_t s = 0u; s < num_streams; ++s) {
                H_bf16[h_base + static_cast<uint64_t>(s) * dim] = v;
            }
        }
    }
    ::extensa::pdl_trigger();
}

// ===========================================================================
// 2. wide_res_write kernels (vectorized float4/uint2 + scalar fallback)
// ===========================================================================
template <bool HasDeltaB, bool DeltaBf16>
__global__ void __launch_bounds__(256)
wide_res_write_vec4_kernel(uint16_t* __restrict__ H_bf16,
                           const void* __restrict__ delta_a,
                           const void* __restrict__ delta_b,
                           const float* __restrict__ write_logits,
                           const float* __restrict__ retention_logits,
                           float* __restrict__ H_f32_out,
                           uint32_t dim,
                           uint32_t num_streams,
                           float max_forget) {
    __shared__ float s_rho[kMaxWideStreams];
    __shared__ float s_w[kMaxWideStreams];
    if (num_streams == 3u) {
        if (threadIdx.x < 6u) {
            const uint32_t lane = threadIdx.x;
            const bool is_w = (lane >= 3u);
            const uint32_t s = is_w ? (lane - 3u) : lane;
            const float z = is_w ? __ldg(write_logits + s) : -__ldg(retention_logits + s);
            const float sig = sigmoid_f32(z);
            if (is_w) {
                s_w[s] = 2.0f * sig;
            } else {
                s_rho[s] = 1.0f - max_forget * sig;
            }
        }
    } else if (threadIdx.x < num_streams) {
        const uint32_t s = threadIdx.x;
        s_rho[s] = 1.0f - max_forget * sigmoid_f32(-__ldg(retention_logits + s));
        s_w[s] = 2.0f * sigmoid_f32(__ldg(write_logits + s));
    }
    __syncthreads();
    ::extensa::pdl_wait();

    const float rho0 = (num_streams == 3u) ? s_rho[0] : 0.0f;
    const float rho1 = (num_streams == 3u) ? s_rho[1] : 0.0f;
    const float rho2 = (num_streams == 3u) ? s_rho[2] : 0.0f;
    const float w0 = (num_streams == 3u) ? s_w[0] : 0.0f;
    const float w1 = (num_streams == 3u) ? s_w[1] : 0.0f;
    const float w2 = (num_streams == 3u) ? s_w[2] : 0.0f;

    const uint64_t b = blockIdx.y;
    const uint32_t d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (d4 < dim) {
        uint16_t* H_coh = pdl_coherent_mut(H_bf16);
        const void* da_coh = pdl_coherent(delta_a);
        const uint64_t db_idx = b * dim + d4;
        float4 dv = load_vec4_coherent(da_coh, db_idx, DeltaBf16);
        if constexpr (HasDeltaB) {
            const void* db_coh = pdl_coherent(delta_b);
            const float4 bv = load_vec4_coherent(db_coh, db_idx, DeltaBf16);
            dv.x += bv.x;
            dv.y += bv.y;
            dv.z += bv.z;
            dv.w += bv.w;
        }
        const uint64_t h_base = b * num_streams * dim + d4;

        auto update_stream = [&](uint64_t off, float rho_s, float w_s) {
            const float4 h_old = bf16x4_to_f32x4(ld_coherent_u2(H_coh + off));
            const float4 h_new = make_float4(fmaf(w_s, dv.x, rho_s * h_old.x),
                                             fmaf(w_s, dv.y, rho_s * h_old.y),
                                             fmaf(w_s, dv.z, rho_s * h_old.z),
                                             fmaf(w_s, dv.w, rho_s * h_old.w));
            st_global_u2(H_coh + off, f32x4_to_bf16x4(h_new));
            if (H_f32_out != nullptr) {
                *reinterpret_cast<float4*>(H_f32_out + off) = h_new;
            }
        };

        if (num_streams == 3u) {
            update_stream(h_base, rho0, w0);
            update_stream(h_base + dim, rho1, w1);
            update_stream(h_base + 2ull * dim, rho2, w2);
        } else {
            for (uint32_t s = 0u; s < num_streams; ++s) {
                update_stream(h_base + static_cast<uint64_t>(s) * dim, s_rho[s], s_w[s]);
            }
        }
    }
    ::extensa::pdl_trigger();
}

template <bool HasDeltaB, bool DeltaBf16>
__global__ void __launch_bounds__(256)
wide_res_write_scalar_kernel(uint16_t* __restrict__ H_bf16,
                             const void* __restrict__ delta_a,
                             const void* __restrict__ delta_b,
                             const float* __restrict__ write_logits,
                             const float* __restrict__ retention_logits,
                             float* __restrict__ H_f32_out,
                             uint32_t dim,
                             uint32_t num_streams,
                             float max_forget) {
    __shared__ float s_rho[kMaxWideStreams];
    __shared__ float s_w[kMaxWideStreams];
    if (threadIdx.x < num_streams) {
        const uint32_t s = threadIdx.x;
        s_rho[s] = 1.0f - max_forget * sigmoid_f32(-__ldg(retention_logits + s));
        s_w[s] = 2.0f * sigmoid_f32(__ldg(write_logits + s));
    }
    __syncthreads();
    ::extensa::pdl_wait();

    const uint64_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) {
        uint16_t* H_coh = pdl_coherent_mut(H_bf16);
        const void* da_coh = pdl_coherent(delta_a);
        const uint64_t db_idx = b * dim + d;
        float delta = load_elem_coherent(da_coh, db_idx, DeltaBf16);
        if constexpr (HasDeltaB) {
            const void* db_coh = pdl_coherent(delta_b);
            delta += load_elem_coherent(db_coh, db_idx, DeltaBf16);
        }
        const uint64_t h_base = b * num_streams * dim + d;
        for (uint32_t s = 0u; s < num_streams; ++s) {
            const uint64_t off = h_base + static_cast<uint64_t>(s) * dim;
            const float h_old = bf16_to_f32(ld_coherent_u16(H_coh + off));
            const float h_new = fmaf(s_w[s], delta, s_rho[s] * h_old);
            H_coh[off] = f32_to_bf16(h_new);
            if (H_f32_out != nullptr) H_f32_out[off] = h_new;
        }
    }
    ::extensa::pdl_trigger();
}

// ===========================================================================
// 3. Tier 1 Ultra-Hot Fused Kernel: 3-stream FP32-out (+ optional Q8_1) Nano (dim == 3072 EXACT)
//    768 threads (24 warps) x 4 elems = 3072 -> 1 iteration, 0 loops, 0 branches!
//    Warp-0 12-lane sigmoid prologue before pdl_wait(), single reduction __syncthreads(), ~292 SASS instrs.
//    When EmitQ8 == true: 8 threads = 32 elements = 1 exact Q8_1 block (3 shfl_xor + uint32 store, 0 SMEM).
// ===========================================================================
template <bool DoWrite, bool DoRead2, bool EmitQ8, bool EmitRht>
__global__ void __launch_bounds__(kVecBlockThreads, 1)
wide_res_fused_hot3_3072_kernel(WideWriteDualReadParams p, float inv_dim) {
    constexpr uint32_t kDim = 3072u;
    const uint64_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d4 = tid * 4u;

    // Static weight prologue in Warp 0 BEFORE __syncthreads() + pdl_wait():
    // All 12 (or 6/3) sigmoids run in parallel across <=12 lanes of Warp 0 (1 MUFU.EX2 + 1 MUFU.RCP!),
    // completely overlapped with the predecessor kernel and avoiding 24-warp SFU contention!
    __shared__ float s_p[12];  // [0..2]=r1, [3..5]=r2, [6..8]=rho, [9..11]=w
    constexpr uint32_t kNumParams = DoWrite ? 12u : (DoRead2 ? 6u : 3u);
    if (tid < kNumParams) {
        const uint32_t grp = tid / 3u;
        const uint32_t s = tid - grp * 3u;
        float z = 0.0f;
        if (grp == 0u) {
            z = __ldg(p.read1_logits + s);
        } else if (grp == 1u) {
            if constexpr (DoRead2) z = __ldg(p.read2_logits + s);
        } else if (grp == 2u) {
            if constexpr (DoWrite) z = -__ldg(p.retention_logits + s);
        } else {
            if constexpr (DoWrite) z = __ldg(p.write_logits + s);
        }
        const float sig = sigmoid_f32(z);
        float out_v = sig;
        if (grp == 2u) {
            out_v = 1.0f - p.max_forget * sig;
        } else if (grp == 3u) {
            out_v = 2.0f * sig;
        }
        s_p[tid] = out_v;
    }
    __syncthreads();
    ::extensa::pdl_wait();

    const float r1_0 = s_p[0], r1_1 = s_p[1], r1_2 = s_p[2];
    const float r2_0 = DoRead2 ? s_p[3] : 0.0f;
    const float r2_1 = DoRead2 ? s_p[4] : 0.0f;
    const float r2_2 = DoRead2 ? s_p[5] : 0.0f;
    const float rho0 = DoWrite ? s_p[6] : 0.0f;
    const float rho1 = DoWrite ? s_p[7] : 0.0f;
    const float rho2 = DoWrite ? s_p[8] : 0.0f;
    const float w0 = DoWrite ? s_p[9] : 0.0f;
    const float w1 = DoWrite ? s_p[10] : 0.0f;
    const float w2 = DoWrite ? s_p[11] : 0.0f;

    const float4 g1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p.gamma1) + d4));
    float4 g2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (DoRead2) {
        g2 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(p.gamma2) + d4));
    }

    const uint64_t h_tok_base = b * (3ull * kDim);
    const uint64_t d_tok_base = b * kDim;
    uint16_t* H_coh = pdl_coherent_mut(p.H_bf16);

    float4 dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (DoWrite) {
        const float* da_coh = pdl_coherent(static_cast<const float*>(p.delta_a));
        dv = ld_coherent_f4(da_coh + d_tok_base + d4);
    }

    // Issue all 3 stream loads back-to-back for full L2 MLP before dependent math.
    uint16_t* h0p = H_coh + h_tok_base + d4;
    uint16_t* h1p = H_coh + h_tok_base + kDim + d4;
    uint16_t* h2p = H_coh + h_tok_base + (2ull * kDim) + d4;
    const uint2 raw0 = ld_coherent_u2(h0p);
    const uint2 raw1 = ld_coherent_u2(h1p);
    const uint2 raw2 = ld_coherent_u2(h2p);

    auto proc_stream = [&](uint2 raw, uint16_t* dst, float rho_s, float w_s) -> float4 {
        float2 lo = bf16x2_to_f32x2(raw.x);
        float2 hi = bf16x2_to_f32x2(raw.y);
        if constexpr (DoWrite) {
            const uint32_t pk_lo = f32x2_to_bf16x2(fmaf(w_s, dv.x, rho_s * lo.x),
                                                   fmaf(w_s, dv.y, rho_s * lo.y));
            const uint32_t pk_hi = f32x2_to_bf16x2(fmaf(w_s, dv.z, rho_s * hi.x),
                                                   fmaf(w_s, dv.w, rho_s * hi.y));
            st_global_u2(dst, make_uint2(pk_lo, pk_hi));
            lo = bf16x2_to_f32x2(pk_lo);
            hi = bf16x2_to_f32x2(pk_hi);
        }
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    };

    const float4 h0 = proc_stream(raw0, h0p, rho0, w0);
    const float4 h1 = proc_stream(raw1, h1p, rho1, w1);
    const float4 h2 = proc_stream(raw2, h2p, rho2, w2);

    const float4 x1 = make_float4(fmaf(r1_2, h2.x, fmaf(r1_1, h1.x, r1_0 * h0.x)),
                                  fmaf(r1_2, h2.y, fmaf(r1_1, h1.y, r1_0 * h0.y)),
                                  fmaf(r1_2, h2.z, fmaf(r1_1, h1.z, r1_0 * h0.z)),
                                  fmaf(r1_2, h2.w, fmaf(r1_1, h1.w, r1_0 * h0.w)));
    float4 x2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (DoRead2) {
        x2 = make_float4(fmaf(r2_2, h2.x, fmaf(r2_1, h1.x, r2_0 * h0.x)),
                         fmaf(r2_2, h2.y, fmaf(r2_1, h1.y, r2_0 * h0.y)),
                         fmaf(r2_2, h2.z, fmaf(r2_1, h1.z, r2_0 * h0.z)),
                         fmaf(r2_2, h2.w, fmaf(r2_1, h1.w, r2_0 * h0.w)));
    }

    __shared__ float s_ss1[kVecNumWarps];
    __shared__ float s_ss2[DoRead2 ? kVecNumWarps : 1u];

    float ss1 = warp_sum(sum_sq4(x1));
    if (lane == 0u) s_ss1[wid] = ss1;
    if constexpr (DoRead2) {
        float ss2 = warp_sum(sum_sq4(x2));
        if (lane == 0u) s_ss2[wid] = ss2;
    }
    __syncthreads();

    const float tot1 = warp_sum((lane < kVecNumWarps) ? s_ss1[lane] : 0.0f);
    const float inv_rms1 = rsqrtf(fmaf(tot1, inv_dim, p.eps1));
    const float4 y1 = make_float4(x1.x * inv_rms1 * g1.x,
                                  x1.y * inv_rms1 * g1.y,
                                  x1.z * inv_rms1 * g1.z,
                                  x1.w * inv_rms1 * g1.w);
    if constexpr (EmitQ8 || EmitRht) {
        if (p.out1_f32 != nullptr) {
            *reinterpret_cast<float4*>(p.out1_f32 + d_tok_base + d4) = y1;
        }
        if constexpr (EmitQ8) {
            if (p.out1_q8 != nullptr) {
                quantize_subwarp8_vec4_q8_1(y1, true, b, d4 >> 5, kDim, d4, d_tok_base,
                                            p.out1_q8, p.out1_q8_sc, p.out1_q8_sum);
            }
        }
        if constexpr (EmitRht) {
            if (p.out1_rht128_f32 != nullptr) {
                const float4 r1 = ::extensa::ops::rht128_warp_f4(y1, wid << 7, lane);
                *reinterpret_cast<float4*>(p.out1_rht128_f32 + d_tok_base + d4) = r1;
            }
        }
    } else {
        *reinterpret_cast<float4*>(p.out1_f32 + d_tok_base + d4) = y1;
    }

    if constexpr (DoRead2) {
        const float tot2 = warp_sum((lane < kVecNumWarps) ? s_ss2[lane] : 0.0f);
        const float inv_rms2 = rsqrtf(fmaf(tot2, inv_dim, p.eps2));
        const float4 y2 = make_float4(x2.x * inv_rms2 * g2.x,
                                      x2.y * inv_rms2 * g2.y,
                                      x2.z * inv_rms2 * g2.z,
                                      x2.w * inv_rms2 * g2.w);
        if constexpr (EmitQ8 || EmitRht) {
            if (p.out2_f32 != nullptr) {
                *reinterpret_cast<float4*>(p.out2_f32 + d_tok_base + d4) = y2;
            }
            if constexpr (EmitQ8) {
                if (p.out2_q8 != nullptr) {
                    quantize_subwarp8_vec4_q8_1(y2, true, b, d4 >> 5, kDim, d4, d_tok_base,
                                                p.out2_q8, p.out2_q8_sc, p.out2_q8_sum);
                }
            }
            if constexpr (EmitRht) {
                if (p.out2_rht128_f32 != nullptr) {
                    const float4 r2 = ::extensa::ops::rht128_warp_f4(y2, wid << 7, lane);
                    *reinterpret_cast<float4*>(p.out2_rht128_f32 + d_tok_base + d4) = r2;
                }
            }
        } else {
            *reinterpret_cast<float4*>(p.out2_f32 + d_tok_base + d4) = y2;
        }
    }

    ::extensa::pdl_trigger();
}

// ===========================================================================
// 4. Tier 2 Vectorized General Fused Kernel: (dim % 4 == 0), aligned pointers
//    Supports arbitrary num_streams (1..8, specialized 3-stream inner path),
//    BF16/FP32 delta + optional delta_b, BF16/FP32 gamma, any subset of
//    (out_bf16, out_f32, per-32 MXFP8), and dim <= 6144 in regs (2-pass > 6144).
//    Uses exact same 768T geometry & reduction order as Tier 1 (0.0 diff!).
// ===========================================================================
template <bool DoWrite, bool DoRead2>
__global__ void __launch_bounds__(kVecBlockThreads, 1)
wide_res_fused_vec4_kernel(WideWriteDualReadParams p, float inv_dim) {
    const uint64_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = p.dim;
    const uint32_t num_streams = p.num_streams;

    __shared__ float s_rho[kMaxWideStreams];
    __shared__ float s_w[kMaxWideStreams];
    __shared__ float s_r1[kMaxWideStreams];
    __shared__ float s_r2[kMaxWideStreams];
    __shared__ float s_ss1[kVecNumWarps];
    __shared__ float s_ss2[DoRead2 ? kVecNumWarps : 1u];

    if (tid < num_streams) {
        if constexpr (DoWrite) {
            s_rho[tid] = 1.0f - p.max_forget * sigmoid_f32(-__ldg(p.retention_logits + tid));
            s_w[tid] = 2.0f * sigmoid_f32(__ldg(p.write_logits + tid));
        }
        s_r1[tid] = sigmoid_f32(__ldg(p.read1_logits + tid));
        if constexpr (DoRead2) {
            s_r2[tid] = sigmoid_f32(__ldg(p.read2_logits + tid));
        }
    }
    __syncthreads();
    ::extensa::pdl_wait();

    const float rho0 = (DoWrite && num_streams == 3u) ? s_rho[0] : 0.0f;
    const float rho1 = (DoWrite && num_streams == 3u) ? s_rho[1] : 0.0f;
    const float rho2 = (DoWrite && num_streams == 3u) ? s_rho[2] : 0.0f;
    const float w0 = (DoWrite && num_streams == 3u) ? s_w[0] : 0.0f;
    const float w1 = (DoWrite && num_streams == 3u) ? s_w[1] : 0.0f;
    const float w2 = (DoWrite && num_streams == 3u) ? s_w[2] : 0.0f;
    const float r1_0 = (num_streams == 3u) ? s_r1[0] : 0.0f;
    const float r1_1 = (num_streams == 3u) ? s_r1[1] : 0.0f;
    const float r1_2 = (num_streams == 3u) ? s_r1[2] : 0.0f;
    const float r2_0 = (DoRead2 && num_streams == 3u) ? s_r2[0] : 0.0f;
    const float r2_1 = (DoRead2 && num_streams == 3u) ? s_r2[1] : 0.0f;
    const float r2_2 = (DoRead2 && num_streams == 3u) ? s_r2[2] : 0.0f;

    const uint64_t h_tok_base = b * num_streams * dim;
    const uint64_t d_tok_base = b * dim;
    const uint32_t n_chunks = (dim + kVecElemsPerChunk - 1u) / kVecElemsPerChunk;
    uint16_t* H_coh = pdl_coherent_mut(p.H_bf16);
    const void* da_coh = DoWrite ? pdl_coherent(p.delta_a) : nullptr;
    const void* db_coh = (DoWrite && p.delta_b != nullptr) ? pdl_coherent(p.delta_b) : nullptr;
    const bool has_db = (db_coh != nullptr);
    const bool delta_bf16 = p.delta_is_bf16;
    const bool gamma_bf16 = p.gamma_is_bf16;
    const bool q1 = (p.out1_fp8.fp8_out != nullptr);
    const bool q2 = DoRead2 && (p.out2_fp8.fp8_out != nullptr);
    const bool q8_1 = (p.out1_q8 != nullptr);
    const bool q8_2 = DoRead2 && (p.out2_q8 != nullptr);
    const bool rht_1 = (p.out1_rht128_f32 != nullptr);
    const bool rht_2 = DoRead2 && (p.out2_rht128_f32 != nullptr);

    auto write_and_read_elem4 = [&](uint32_t d4, float4& x1, float4& x2) {
        float4 dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (DoWrite) {
            dv = load_vec4_coherent(da_coh, d_tok_base + d4, delta_bf16);
            if (has_db) {
                const float4 bv = load_vec4_coherent(db_coh, d_tok_base + d4, delta_bf16);
                dv.x += bv.x;
                dv.y += bv.y;
                dv.z += bv.z;
                dv.w += bv.w;
            }
        }
        if (num_streams == 3u) {
            uint16_t* h0p = H_coh + h_tok_base + d4;
            uint16_t* h1p = H_coh + h_tok_base + dim + d4;
            uint16_t* h2p = H_coh + h_tok_base + 2ull * dim + d4;
            const uint2 raw0 = ld_coherent_u2(h0p);
            const uint2 raw1 = ld_coherent_u2(h1p);
            const uint2 raw2 = ld_coherent_u2(h2p);

            auto proc = [&](uint2 raw, uint16_t* dst, float rho_s, float w_s) -> float4 {
                float2 lo = bf16x2_to_f32x2(raw.x);
                float2 hi = bf16x2_to_f32x2(raw.y);
                if constexpr (DoWrite) {
                    const uint32_t pk_lo = f32x2_to_bf16x2(fmaf(w_s, dv.x, rho_s * lo.x),
                                                           fmaf(w_s, dv.y, rho_s * lo.y));
                    const uint32_t pk_hi = f32x2_to_bf16x2(fmaf(w_s, dv.z, rho_s * hi.x),
                                                           fmaf(w_s, dv.w, rho_s * hi.y));
                    st_global_u2(dst, make_uint2(pk_lo, pk_hi));
                    lo = bf16x2_to_f32x2(pk_lo);
                    hi = bf16x2_to_f32x2(pk_hi);
                }
                return make_float4(lo.x, lo.y, hi.x, hi.y);
            };

            const float4 h0 = proc(raw0, h0p, rho0, w0);
            const float4 h1 = proc(raw1, h1p, rho1, w1);
            const float4 h2 = proc(raw2, h2p, rho2, w2);

            x1 = make_float4(fmaf(r1_2, h2.x, fmaf(r1_1, h1.x, r1_0 * h0.x)),
                             fmaf(r1_2, h2.y, fmaf(r1_1, h1.y, r1_0 * h0.y)),
                             fmaf(r1_2, h2.z, fmaf(r1_1, h1.z, r1_0 * h0.z)),
                             fmaf(r1_2, h2.w, fmaf(r1_1, h1.w, r1_0 * h0.w)));
            if constexpr (DoRead2) {
                x2 = make_float4(fmaf(r2_2, h2.x, fmaf(r2_1, h1.x, r2_0 * h0.x)),
                                 fmaf(r2_2, h2.y, fmaf(r2_1, h1.y, r2_0 * h0.y)),
                                 fmaf(r2_2, h2.z, fmaf(r2_1, h1.z, r2_0 * h0.z)),
                                 fmaf(r2_2, h2.w, fmaf(r2_1, h1.w, r2_0 * h0.w)));
            }
        } else {
            x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            x2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < num_streams; ++s) {
                uint16_t* hp = H_coh + h_tok_base + static_cast<uint64_t>(s) * dim + d4;
                const uint2 raw = ld_coherent_u2(hp);
                float2 lo = bf16x2_to_f32x2(raw.x);
                float2 hi = bf16x2_to_f32x2(raw.y);
                if constexpr (DoWrite) {
                    const float rho_s = s_rho[s];
                    const float w_s = s_w[s];
                    const uint32_t pk_lo = f32x2_to_bf16x2(fmaf(w_s, dv.x, rho_s * lo.x),
                                                           fmaf(w_s, dv.y, rho_s * lo.y));
                    const uint32_t pk_hi = f32x2_to_bf16x2(fmaf(w_s, dv.z, rho_s * hi.x),
                                                           fmaf(w_s, dv.w, rho_s * hi.y));
                    st_global_u2(hp, make_uint2(pk_lo, pk_hi));
                    lo = bf16x2_to_f32x2(pk_lo);
                    hi = bf16x2_to_f32x2(pk_hi);
                }
                const float rs1 = s_r1[s];
                x1.x = fmaf(rs1, lo.x, x1.x);
                x1.y = fmaf(rs1, lo.y, x1.y);
                x1.z = fmaf(rs1, hi.x, x1.z);
                x1.w = fmaf(rs1, hi.y, x1.w);
                if constexpr (DoRead2) {
                    const float rs2 = s_r2[s];
                    x2.x = fmaf(rs2, lo.x, x2.x);
                    x2.y = fmaf(rs2, lo.y, x2.y);
                    x2.z = fmaf(rs2, hi.x, x2.z);
                    x2.w = fmaf(rs2, hi.y, x2.w);
                }
            }
        }
    };

    auto emit_outputs = [&](uint32_t d4, bool active, float4 x1, float4 x2, float inv_rms1, float inv_rms2) {
        float4 y1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            const float4 g1 = load_vec4_ro(p.gamma1, d4, gamma_bf16);
            y1 = make_float4(x1.x * inv_rms1 * g1.x,
                             x1.y * inv_rms1 * g1.y,
                             x1.z * inv_rms1 * g1.z,
                             x1.w * inv_rms1 * g1.w);
            if (p.out1_bf16 != nullptr) {
                *reinterpret_cast<uint2*>(p.out1_bf16 + d_tok_base + d4) = f32x4_to_bf16x4(y1);
            }
            if (p.out1_f32 != nullptr) {
                *reinterpret_cast<float4*>(p.out1_f32 + d_tok_base + d4) = y1;
            }
        }
        if (q1) {
            quantize_subwarp8_vec4_mxfp8(y1, active, b + p.out1_fp8.row_offset,
                                         d4 >> 5, dim, d4, d_tok_base, p.out1_fp8);
        }
        if (q8_1) {
            quantize_subwarp8_vec4_q8_1(y1, active, b, d4 >> 5, dim, d4, d_tok_base,
                                        p.out1_q8, p.out1_q8_sc, p.out1_q8_sum);
        }
        if (rht_1 && active) {
            // dim % 128 == 0 is enforced by launcher, so active is warp-uniform across each 128-elem chunk.
            const float4 r1 = ::extensa::ops::rht128_warp_f4(y1, d4 & ~127u, lane);
            *reinterpret_cast<float4*>(p.out1_rht128_f32 + d_tok_base + d4) = r1;
        }
        if constexpr (DoRead2) {
            float4 y2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                const float4 g2 = load_vec4_ro(p.gamma2, d4, gamma_bf16);
                y2 = make_float4(x2.x * inv_rms2 * g2.x,
                                 x2.y * inv_rms2 * g2.y,
                                 x2.z * inv_rms2 * g2.z,
                                 x2.w * inv_rms2 * g2.w);
                if (p.out2_bf16 != nullptr) {
                    *reinterpret_cast<uint2*>(p.out2_bf16 + d_tok_base + d4) = f32x4_to_bf16x4(y2);
                }
                if (p.out2_f32 != nullptr) {
                    *reinterpret_cast<float4*>(p.out2_f32 + d_tok_base + d4) = y2;
                }
            }
            if (q2) {
                quantize_subwarp8_vec4_mxfp8(y2, active, b + p.out2_fp8.row_offset,
                                             d4 >> 5, dim, d4, d_tok_base, p.out2_fp8);
            }
            if (q8_2) {
                quantize_subwarp8_vec4_q8_1(y2, active, b, d4 >> 5, dim, d4, d_tok_base,
                                            p.out2_q8, p.out2_q8_sc, p.out2_q8_sum);
            }
            if (rht_2 && active) {
                const float4 r2 = ::extensa::ops::rht128_warp_f4(y2, d4 & ~127u, lane);
                *reinterpret_cast<float4*>(p.out2_rht128_f32 + d_tok_base + d4) = r2;
            }
        }
    };

    if (n_chunks <= kMaxVecChunks) {
        float4 reg_x1[kMaxVecChunks];
        float4 reg_x2[DoRead2 ? kMaxVecChunks : 1u];
        float ss1 = 0.0f;
        float ss2 = 0.0f;

#pragma unroll
        for (uint32_t c = 0u; c < kMaxVecChunks; ++c) {
            float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 x2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (c < n_chunks) {
                const uint32_t d4 = (c * kVecBlockThreads + tid) * 4u;
                if (d4 < dim) {
                    write_and_read_elem4(d4, x1, x2);
                }
            }
            reg_x1[c] = x1;
            ss1 += sum_sq4(x1);
            if constexpr (DoRead2) {
                reg_x2[c] = x2;
                ss2 += sum_sq4(x2);
            }
        }

        ss1 = warp_sum(ss1);
        if (lane == 0u) s_ss1[wid] = ss1;
        if constexpr (DoRead2) {
            ss2 = warp_sum(ss2);
            if (lane == 0u) s_ss2[wid] = ss2;
        }
        __syncthreads();

        const float tot1 = warp_sum((lane < kVecNumWarps) ? s_ss1[lane] : 0.0f);
        const float inv_rms1 = rsqrtf(fmaf(tot1, inv_dim, p.eps1));
        float inv_rms2 = 0.0f;
        if constexpr (DoRead2) {
            const float tot2 = warp_sum((lane < kVecNumWarps) ? s_ss2[lane] : 0.0f);
            inv_rms2 = rsqrtf(fmaf(tot2, inv_dim, p.eps2));
        }

#pragma unroll
        for (uint32_t c = 0u; c < kMaxVecChunks; ++c) {
            if (c < n_chunks) {
                const uint32_t d4 = (c * kVecBlockThreads + tid) * 4u;
                emit_outputs(d4, d4 < dim, reg_x1[c], reg_x2[DoRead2 ? c : 0u], inv_rms1, inv_rms2);
            }
        }
    } else {
        // 2-pass fallback for dim > 6144.
        float ss1 = 0.0f;
        float ss2 = 0.0f;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t d4 = (c * kVecBlockThreads + tid) * 4u;
            if (d4 < dim) {
                float4 x1, x2;
                write_and_read_elem4(d4, x1, x2);
                ss1 += sum_sq4(x1);
                if constexpr (DoRead2) ss2 += sum_sq4(x2);
            }
        }

        ss1 = warp_sum(ss1);
        if (lane == 0u) s_ss1[wid] = ss1;
        if constexpr (DoRead2) {
            ss2 = warp_sum(ss2);
            if (lane == 0u) s_ss2[wid] = ss2;
        }
        __syncthreads();

        const float tot1 = warp_sum((lane < kVecNumWarps) ? s_ss1[lane] : 0.0f);
        const float inv_rms1 = rsqrtf(fmaf(tot1, inv_dim, p.eps1));
        float inv_rms2 = 0.0f;
        if constexpr (DoRead2) {
            const float tot2 = warp_sum((lane < kVecNumWarps) ? s_ss2[lane] : 0.0f);
            inv_rms2 = rsqrtf(fmaf(tot2, inv_dim, p.eps2));
        }

        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t d4 = (c * kVecBlockThreads + tid) * 4u;
            const bool active = (d4 < dim);
            float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 x2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                if (num_streams == 3u) {
                    const float4 h0 = bf16x4_to_f32x4(ld_coherent_u2(H_coh + h_tok_base + d4));
                    const float4 h1 = bf16x4_to_f32x4(ld_coherent_u2(H_coh + h_tok_base + dim + d4));
                    const float4 h2 = bf16x4_to_f32x4(ld_coherent_u2(H_coh + h_tok_base + 2ull * dim + d4));
                    x1 = make_float4(fmaf(r1_2, h2.x, fmaf(r1_1, h1.x, r1_0 * h0.x)),
                                     fmaf(r1_2, h2.y, fmaf(r1_1, h1.y, r1_0 * h0.y)),
                                     fmaf(r1_2, h2.z, fmaf(r1_1, h1.z, r1_0 * h0.z)),
                                     fmaf(r1_2, h2.w, fmaf(r1_1, h1.w, r1_0 * h0.w)));
                    if constexpr (DoRead2) {
                        x2 = make_float4(fmaf(r2_2, h2.x, fmaf(r2_1, h1.x, r2_0 * h0.x)),
                                         fmaf(r2_2, h2.y, fmaf(r2_1, h1.y, r2_0 * h0.y)),
                                         fmaf(r2_2, h2.z, fmaf(r2_1, h1.z, r2_0 * h0.z)),
                                         fmaf(r2_2, h2.w, fmaf(r2_1, h1.w, r2_0 * h0.w)));
                    }
                } else {
                    for (uint32_t s = 0u; s < num_streams; ++s) {
                        const float4 h = bf16x4_to_f32x4(
                            ld_coherent_u2(H_coh + h_tok_base + static_cast<uint64_t>(s) * dim + d4));
                        const float rs1 = s_r1[s];
                        x1.x = fmaf(rs1, h.x, x1.x);
                        x1.y = fmaf(rs1, h.y, x1.y);
                        x1.z = fmaf(rs1, h.z, x1.z);
                        x1.w = fmaf(rs1, h.w, x1.w);
                        if constexpr (DoRead2) {
                            const float rs2 = s_r2[s];
                            x2.x = fmaf(rs2, h.x, x2.x);
                            x2.y = fmaf(rs2, h.y, x2.y);
                            x2.z = fmaf(rs2, h.z, x2.z);
                            x2.w = fmaf(rs2, h.w, x2.w);
                        }
                    }
                }
            }
            emit_outputs(d4, active, x1, x2, inv_rms1, inv_rms2);
        }
    }

    ::extensa::pdl_trigger();
}

// ===========================================================================
// 5. Tier 3 Scalar Fallback Kernel (for dim % 4 != 0 or unaligned pointers)
// ===========================================================================
template <bool DoWrite, bool DoRead2>
__global__ void __launch_bounds__(256, 2)
wide_res_fused_scalar_kernel(WideWriteDualReadParams p, float inv_dim) {
    constexpr uint32_t kNumWarps = 8u;
    const uint64_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = p.dim;
    const uint32_t num_streams = p.num_streams;

    __shared__ float s_rho[kMaxWideStreams];
    __shared__ float s_w[kMaxWideStreams];
    __shared__ float s_r1[kMaxWideStreams];
    __shared__ float s_r2[kMaxWideStreams];
    __shared__ float s_ss1[kNumWarps];
    __shared__ float s_ss2[DoRead2 ? kNumWarps : 1u];

    if (tid < num_streams) {
        if constexpr (DoWrite) {
            s_rho[tid] = 1.0f - p.max_forget * sigmoid_f32(-__ldg(p.retention_logits + tid));
            s_w[tid] = 2.0f * sigmoid_f32(__ldg(p.write_logits + tid));
        }
        s_r1[tid] = sigmoid_f32(__ldg(p.read1_logits + tid));
        if constexpr (DoRead2) {
            s_r2[tid] = sigmoid_f32(__ldg(p.read2_logits + tid));
        }
    }
    __syncthreads();
    ::extensa::pdl_wait();

    const uint64_t h_tok_base = b * num_streams * dim;
    const uint64_t d_tok_base = b * dim;
    const uint32_t n_chunks = (dim + 255u) / 256u;
    uint16_t* H_coh = pdl_coherent_mut(p.H_bf16);
    const void* da_coh = DoWrite ? pdl_coherent(p.delta_a) : nullptr;
    const void* db_coh = (DoWrite && p.delta_b != nullptr) ? pdl_coherent(p.delta_b) : nullptr;

    float ss1 = 0.0f;
    float ss2 = 0.0f;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t g = c * kNumWarps + wid;
        const uint32_t d = g * 32u + lane;
        if (d < dim) {
            float delta = 0.0f;
            if constexpr (DoWrite) {
                delta = load_elem_coherent(da_coh, d_tok_base + d, p.delta_is_bf16);
                if (db_coh != nullptr) {
                    delta += load_elem_coherent(db_coh, d_tok_base + d, p.delta_is_bf16);
                }
            }
            float x1 = 0.0f;
            float x2 = 0.0f;
            for (uint32_t s = 0u; s < num_streams; ++s) {
                const uint64_t off = h_tok_base + static_cast<uint64_t>(s) * dim + d;
                float h = bf16_to_f32(ld_coherent_u16(H_coh + off));
                if constexpr (DoWrite) {
                    const uint16_t hb = f32_to_bf16(fmaf(s_w[s], delta, s_rho[s] * h));
                    H_coh[off] = hb;
                    h = bf16_to_f32(hb);
                }
                x1 = fmaf(s_r1[s], h, x1);
                if constexpr (DoRead2) x2 = fmaf(s_r2[s], h, x2);
            }
            ss1 = fmaf(x1, x1, ss1);
            if constexpr (DoRead2) ss2 = fmaf(x2, x2, ss2);
        }
    }

    ss1 = warp_sum(ss1);
    if (lane == 0u) s_ss1[wid] = ss1;
    if constexpr (DoRead2) {
        ss2 = warp_sum(ss2);
        if (lane == 0u) s_ss2[wid] = ss2;
    }
    __syncthreads();

    const float tot1 = warp_sum((lane < kNumWarps) ? s_ss1[lane] : 0.0f);
    const float inv_rms1 = rsqrtf(fmaf(tot1, inv_dim, p.eps1));
    float inv_rms2 = 0.0f;
    if constexpr (DoRead2) {
        const float tot2 = warp_sum((lane < kNumWarps) ? s_ss2[lane] : 0.0f);
        inv_rms2 = rsqrtf(fmaf(tot2, inv_dim, p.eps2));
    }

    const bool q1 = (p.out1_fp8.fp8_out != nullptr);
    const bool q2 = DoRead2 && (p.out2_fp8.fp8_out != nullptr);
    const bool q8_1 = (p.out1_q8 != nullptr);
    const bool q8_2 = DoRead2 && (p.out2_q8 != nullptr);
    const bool rht_1 = (p.out1_rht128_f32 != nullptr);
    const bool rht_2 = DoRead2 && (p.out2_rht128_f32 != nullptr);
    __shared__ float s_rht[256];
    auto emit_rht128_scalar = [&](float y_val, uint32_t d, bool active, float* dst) {
        const uint32_t local = tid & 127u;
        const uint32_t half128 = tid & 128u;
        s_rht[tid] = active ? (y_val * ::extensa::ops::rht128_sign(d)) : 0.0f;
        __syncthreads();
        if (active) {
            float v = s_rht[tid];
            for (uint32_t step = 1u; step < 128u; step <<= 1) {
                const float peer = s_rht[half128 + (local ^ step)];
                v = (local & step) ? (peer - v) : (v + peer);
                __syncthreads();
                s_rht[tid] = v;
                __syncthreads();
            }
            dst[d_tok_base + d] = v * ::extensa::ops::kRht128InvSqrt;
        } else {
            for (uint32_t step = 1u; step < 128u; step <<= 1) {
                __syncthreads();
                __syncthreads();
            }
        }
    };
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t g = c * kNumWarps + wid;
        const uint32_t d = g * 32u + lane;
        const bool active = (d < dim);
        float x1 = 0.0f;
        float x2 = 0.0f;
        if (active) {
            for (uint32_t s = 0u; s < num_streams; ++s) {
                const float h = bf16_to_f32(ld_coherent_u16(H_coh + h_tok_base + static_cast<uint64_t>(s) * dim + d));
                x1 = fmaf(s_r1[s], h, x1);
                if constexpr (DoRead2) x2 = fmaf(s_r2[s], h, x2);
            }
        }
        float y1 = 0.0f;
        if (active) {
            y1 = x1 * inv_rms1 * load_elem_ro(p.gamma1, d, p.gamma_is_bf16);
            if (p.out1_bf16 != nullptr) p.out1_bf16[d_tok_base + d] = f32_to_bf16(y1);
            if (p.out1_f32 != nullptr) p.out1_f32[d_tok_base + d] = y1;
        }
        if (q1) {
            quantize_warp32_mxfp8(y1, active, b + p.out1_fp8.row_offset, g, dim, d, d_tok_base, p.out1_fp8);
        }
        if (q8_1) {
            quantize_warp32_q8_1(y1, active, b, g, dim, d, d_tok_base,
                                 p.out1_q8, p.out1_q8_sc, p.out1_q8_sum);
        }
        if (rht_1) {
            emit_rht128_scalar(y1, d, active, p.out1_rht128_f32);
        }
        if constexpr (DoRead2) {
            float y2 = 0.0f;
            if (active) {
                y2 = x2 * inv_rms2 * load_elem_ro(p.gamma2, d, p.gamma_is_bf16);
                if (p.out2_bf16 != nullptr) p.out2_bf16[d_tok_base + d] = f32_to_bf16(y2);
                if (p.out2_f32 != nullptr) p.out2_f32[d_tok_base + d] = y2;
            }
            if (q2) {
                quantize_warp32_mxfp8(y2, active, b + p.out2_fp8.row_offset, g, dim, d, d_tok_base, p.out2_fp8);
            }
            if (q8_2) {
                quantize_warp32_q8_1(y2, active, b, g, dim, d, d_tok_base,
                                     p.out2_q8, p.out2_q8_sc, p.out2_q8_sum);
            }
            if (rht_2) {
                emit_rht128_scalar(y2, d, active, p.out2_rht128_f32);
            }
        }
    }
    ::extensa::pdl_trigger();
}

// Alignment checks for vectorized 4-element access (float4=16B, uint2=8B, uint32=4B).
inline bool is_aligned(const void* ptr, uintptr_t align_mask) {
    return (ptr == nullptr) || ((reinterpret_cast<uintptr_t>(ptr) & align_mask) == 0u);
}

inline bool can_use_vec4_fused(const WideWriteDualReadParams& p, bool do_write, bool do_read2) {
    if ((p.dim & 3u) != 0u) return false;
    if (!is_aligned(p.H_bf16, 7u)) return false;
    if (do_write) {
        const uintptr_t dm = p.delta_is_bf16 ? 7u : 15u;
        if (!is_aligned(p.delta_a, dm) || !is_aligned(p.delta_b, dm)) return false;
    }
    const uintptr_t gm = p.gamma_is_bf16 ? 7u : 15u;
    if (!is_aligned(p.gamma1, gm)) return false;
    if (!is_aligned(p.out1_bf16, 7u) || !is_aligned(p.out1_f32, 15u) || !is_aligned(p.out1_fp8.fp8_out, 3u) ||
        !is_aligned(p.out1_q8, 3u) || !is_aligned(p.out1_q8_sc, 3u) || !is_aligned(p.out1_q8_sum, 3u) ||
        !is_aligned(p.out1_rht128_f32, 15u)) {
        return false;
    }
    if (do_read2) {
        if (!is_aligned(p.gamma2, gm)) return false;
        if (!is_aligned(p.out2_bf16, 7u) || !is_aligned(p.out2_f32, 15u) || !is_aligned(p.out2_fp8.fp8_out, 3u) ||
            !is_aligned(p.out2_q8, 3u) || !is_aligned(p.out2_q8_sc, 3u) || !is_aligned(p.out2_q8_sum, 3u) ||
            !is_aligned(p.out2_rht128_f32, 15u)) {
            return false;
        }
    }
    return true;
}

template <bool DoWrite, bool DoRead2>
bool launch_wide_fused(const WideWriteDualReadParams& p, cudaStream_t s, std::string& err) {
    const float inv_dim = 1.0f / static_cast<float>(p.dim);
    if (can_use_vec4_fused(p, DoWrite, DoRead2)) {
        const bool emit_q8 = (p.out1_q8 != nullptr) || (DoRead2 && p.out2_q8 != nullptr);
        const bool emit_rht = (p.out1_rht128_f32 != nullptr) || (DoRead2 && p.out2_rht128_f32 != nullptr);
        const bool has_out1 = (p.out1_f32 != nullptr) || (p.out1_q8 != nullptr) || (p.out1_rht128_f32 != nullptr);
        const bool has_out2 = !DoRead2 || (p.out2_f32 != nullptr) || (p.out2_q8 != nullptr) || (p.out2_rht128_f32 != nullptr);
        const bool is_hot_3072 =
            (p.dim == 3072u) &&
            (p.num_streams == 3u) &&
            (!DoWrite || (!p.delta_is_bf16 && p.delta_b == nullptr)) &&
            !p.gamma_is_bf16 &&
            (has_out1 && p.out1_bf16 == nullptr && p.out1_fp8.fp8_out == nullptr) &&
            (has_out2 && (!DoRead2 || (p.out2_bf16 == nullptr && p.out2_fp8.fp8_out == nullptr)));
        if (is_hot_3072) {
            if (emit_q8 && emit_rht) {
                return ::extensa::pdl_launch("wide_res_fused_hot3_3072_q8_rht", err,
                                             wide_res_fused_hot3_3072_kernel<DoWrite, DoRead2, true, true>,
                                             dim3(p.batch), dim3(kVecBlockThreads), 0, s, p, inv_dim);
            }
            if (emit_rht) {
                return ::extensa::pdl_launch("wide_res_fused_hot3_3072_rht", err,
                                             wide_res_fused_hot3_3072_kernel<DoWrite, DoRead2, false, true>,
                                             dim3(p.batch), dim3(kVecBlockThreads), 0, s, p, inv_dim);
            }
            if (emit_q8) {
                return ::extensa::pdl_launch("wide_res_fused_hot3_3072_q8", err,
                                             wide_res_fused_hot3_3072_kernel<DoWrite, DoRead2, true, false>,
                                             dim3(p.batch), dim3(kVecBlockThreads), 0, s, p, inv_dim);
            }
            return ::extensa::pdl_launch("wide_res_fused_hot3_3072", err,
                                         wide_res_fused_hot3_3072_kernel<DoWrite, DoRead2, false, false>,
                                         dim3(p.batch), dim3(kVecBlockThreads), 0, s, p, inv_dim);
        }
        return ::extensa::pdl_launch("wide_res_fused_vec4", err,
                                     wide_res_fused_vec4_kernel<DoWrite, DoRead2>,
                                     dim3(p.batch), dim3(kVecBlockThreads), 0, s, p, inv_dim);
    }
    return ::extensa::pdl_launch("wide_res_fused_scalar", err,
                                 wide_res_fused_scalar_kernel<DoWrite, DoRead2>,
                                 dim3(p.batch), dim3(256u), 0, s, p, inv_dim);
}

}  // namespace

bool wide_res_init(const uint16_t* emb_bf16_dev,
                   uint16_t* H_bf16_dev,
                   uint32_t dim,
                   uint32_t batch,
                   void* stream,
                   std::string& err,
                   uint32_t num_streams) {
    if (batch == 0u || dim == 0u) return true;
    if (emb_bf16_dev == nullptr || H_bf16_dev == nullptr || num_streams == 0u || num_streams > kMaxWideStreams) {
        err = "wide_res_init: invalid argument";
        return false;
    }
    const bool vec8 = ((dim & 7u) == 0u) && is_aligned(emb_bf16_dev, 15u) && is_aligned(H_bf16_dev, 15u);
    const uint32_t work = vec8 ? (dim >> 3) : dim;
    const uint32_t block = vec8 ? 128u : 256u;  // dim=3072 -> work=384 -> 3 CTAs across 3 SMs on B=1
    const dim3 grid((work + block - 1u) / block, batch);
    return ::extensa::pdl_launch("wide_res_init", err, wide_res_init_kernel,
                                 grid, dim3(block), 0, static_cast<cudaStream_t>(stream),
                                 emb_bf16_dev, H_bf16_dev, dim, num_streams, vec8);
}

bool wide_res_read_rmsnorm(const uint16_t* H_bf16_dev,
                           const float* read_logits_dev,
                           const float* gamma_f32_dev,
                           uint16_t* out_bf16_dev,
                           float* out_f32_dev,
                           uint32_t dim,
                           uint32_t batch,
                           float eps,
                           void* stream,
                           std::string& err,
                           uint32_t num_streams,
                           WideResFp8QuantOut fp8_out,
                           int8_t* out_q8_dev,
                           float* out_q8_sc_dev,
                           int32_t* out_q8_sum_dev) {
    WideWriteDualReadParams p{};
    p.H_bf16 = const_cast<uint16_t*>(H_bf16_dev);
    p.read1_logits = read_logits_dev;
    p.gamma1 = gamma_f32_dev;
    p.eps1 = eps;
    p.out1_bf16 = out_bf16_dev;
    p.out1_f32 = out_f32_dev;
    p.out1_fp8 = fp8_out;
    p.out1_q8 = out_q8_dev;
    p.out1_q8_sc = out_q8_sc_dev;
    p.out1_q8_sum = out_q8_sum_dev;
    p.gamma_is_bf16 = false;
    p.dim = dim;
    p.batch = batch;
    p.num_streams = num_streams;
    return wide_write_dual_read_rmsnorm(p, stream, err);
}

bool wide_res_read_rmsnorm_bf16_gamma(const uint16_t* H_bf16_dev,
                                      const float* read_logits_dev,
                                      const uint16_t* gamma_bf16_dev,
                                      uint16_t* out_bf16_dev,
                                      float* out_f32_dev,
                                      uint32_t dim,
                                      uint32_t batch,
                                      float eps,
                                      void* stream,
                                      std::string& err,
                                      uint32_t num_streams,
                                      WideResFp8QuantOut fp8_out,
                                      int8_t* out_q8_dev,
                                      float* out_q8_sc_dev,
                                      int32_t* out_q8_sum_dev) {
    WideWriteDualReadParams p{};
    p.H_bf16 = const_cast<uint16_t*>(H_bf16_dev);
    p.read1_logits = read_logits_dev;
    p.gamma1 = gamma_bf16_dev;
    p.eps1 = eps;
    p.out1_bf16 = out_bf16_dev;
    p.out1_f32 = out_f32_dev;
    p.out1_fp8 = fp8_out;
    p.out1_q8 = out_q8_dev;
    p.out1_q8_sc = out_q8_sc_dev;
    p.out1_q8_sum = out_q8_sum_dev;
    p.gamma_is_bf16 = true;
    p.dim = dim;
    p.batch = batch;
    p.num_streams = num_streams;
    return wide_write_dual_read_rmsnorm(p, stream, err);
}

bool wide_res_write(uint16_t* H_bf16_dev,
                    const void* delta_a_dev,
                    const void* delta_b_dev,
                    bool delta_is_bf16,
                    const float* write_logits_dev,
                    const float* retention_logits_dev,
                    uint32_t dim,
                    uint32_t batch,
                    float max_forget,
                    void* stream,
                    std::string& err,
                    uint32_t num_streams,
                    float* H_f32_out_dev) {
    if (batch == 0u || dim == 0u) return true;
    if (H_bf16_dev == nullptr || delta_a_dev == nullptr || write_logits_dev == nullptr ||
        retention_logits_dev == nullptr || num_streams == 0u || num_streams > kMaxWideStreams) {
        err = "wide_res_write: invalid argument";
        return false;
    }
    auto s = static_cast<cudaStream_t>(stream);
    const bool has_b = (delta_b_dev != nullptr);
    const uintptr_t dm = delta_is_bf16 ? 7u : 15u;
    const bool vec4 = ((dim & 3u) == 0u) &&
                      is_aligned(H_bf16_dev, 7u) &&
                      is_aligned(delta_a_dev, dm) &&
                      is_aligned(delta_b_dev, dm) &&
                      is_aligned(H_f32_out_dev, 15u);
    if (vec4) {
        const uint32_t work4 = dim >> 2;
        const dim3 grid((work4 + 255u) / 256u, batch);  // dim=3072 -> 3 CTAs across 3 SMs on B=1
        if (delta_is_bf16) {
            return has_b ? ::extensa::pdl_launch("wide_res_write_vec4", err,
                                                 wide_res_write_vec4_kernel<true, true>,
                                                 grid, dim3(256u), 0, s,
                                                 H_bf16_dev, delta_a_dev, delta_b_dev,
                                                 write_logits_dev, retention_logits_dev,
                                                 H_f32_out_dev, dim, num_streams, max_forget)
                         : ::extensa::pdl_launch("wide_res_write_vec4", err,
                                                 wide_res_write_vec4_kernel<false, true>,
                                                 grid, dim3(256u), 0, s,
                                                 H_bf16_dev, delta_a_dev, delta_b_dev,
                                                 write_logits_dev, retention_logits_dev,
                                                 H_f32_out_dev, dim, num_streams, max_forget);
        }
        return has_b ? ::extensa::pdl_launch("wide_res_write_vec4", err,
                                             wide_res_write_vec4_kernel<true, false>,
                                             grid, dim3(256u), 0, s,
                                             H_bf16_dev, delta_a_dev, delta_b_dev,
                                             write_logits_dev, retention_logits_dev,
                                             H_f32_out_dev, dim, num_streams, max_forget)
                     : ::extensa::pdl_launch("wide_res_write_vec4", err,
                                             wide_res_write_vec4_kernel<false, false>,
                                             grid, dim3(256u), 0, s,
                                             H_bf16_dev, delta_a_dev, delta_b_dev,
                                             write_logits_dev, retention_logits_dev,
                                             H_f32_out_dev, dim, num_streams, max_forget);
    }

    const dim3 grid((dim + 255u) / 256u, batch);
    if (delta_is_bf16) {
        return has_b ? ::extensa::pdl_launch("wide_res_write_scalar", err,
                                             wide_res_write_scalar_kernel<true, true>,
                                             grid, dim3(256u), 0, s,
                                             H_bf16_dev, delta_a_dev, delta_b_dev,
                                             write_logits_dev, retention_logits_dev,
                                             H_f32_out_dev, dim, num_streams, max_forget)
                     : ::extensa::pdl_launch("wide_res_write_scalar", err,
                                             wide_res_write_scalar_kernel<false, true>,
                                             grid, dim3(256u), 0, s,
                                             H_bf16_dev, delta_a_dev, delta_b_dev,
                                             write_logits_dev, retention_logits_dev,
                                             H_f32_out_dev, dim, num_streams, max_forget);
    }
    return has_b ? ::extensa::pdl_launch("wide_res_write_scalar", err,
                                         wide_res_write_scalar_kernel<true, false>,
                                         grid, dim3(256u), 0, s,
                                         H_bf16_dev, delta_a_dev, delta_b_dev,
                                         write_logits_dev, retention_logits_dev,
                                         H_f32_out_dev, dim, num_streams, max_forget)
                 : ::extensa::pdl_launch("wide_res_write_scalar", err,
                                         wide_res_write_scalar_kernel<false, false>,
                                         grid, dim3(256u), 0, s,
                                         H_bf16_dev, delta_a_dev, delta_b_dev,
                                         write_logits_dev, retention_logits_dev,
                                         H_f32_out_dev, dim, num_streams, max_forget);
}

bool wide_write_dual_read_rmsnorm(const WideWriteDualReadParams& p,
                                  void* stream,
                                  std::string& err) {
    if (p.batch == 0u || p.dim == 0u) return true;
    if (p.H_bf16 == nullptr || p.read1_logits == nullptr || p.gamma1 == nullptr ||
        p.num_streams == 0u || p.num_streams > kMaxWideStreams) {
        err = "wide_write_dual_read_rmsnorm: invalid H/read1/num_streams";
        return false;
    }
    if (p.delta_a != nullptr && (p.write_logits == nullptr || p.retention_logits == nullptr)) {
        err = "wide_write_dual_read_rmsnorm: write_logits and retention_logits required when delta_a != nullptr";
        return false;
    }
    if (p.read2_logits != nullptr && p.gamma2 == nullptr) {
        err = "wide_write_dual_read_rmsnorm: gamma2 required when read2_logits != nullptr";
        return false;
    }
    if ((p.out1_fp8.fp8_out != nullptr || p.out2_fp8.fp8_out != nullptr) && ((p.dim & 31u) != 0u)) {
        err = "wide_write_dual_read_rmsnorm: dim must be a multiple of 32 for per-32 MXFP8 quant";
        return false;
    }
    if (p.out1_q8 != nullptr && p.out1_q8_sc == nullptr) {
        err = "wide_write_dual_read_rmsnorm: out1_q8_sc required when out1_q8 != nullptr";
        return false;
    }
    if (p.read2_logits != nullptr && p.out2_q8 != nullptr && p.out2_q8_sc == nullptr) {
        err = "wide_write_dual_read_rmsnorm: out2_q8_sc required when out2_q8 != nullptr";
        return false;
    }
    if ((p.out1_q8 != nullptr || (p.read2_logits != nullptr && p.out2_q8 != nullptr)) && ((p.dim & 31u) != 0u)) {
        err = "wide_write_dual_read_rmsnorm: dim must be a multiple of 32 for per-32 Q8_1 quant";
        return false;
    }
    if ((p.out1_rht128_f32 != nullptr || (p.read2_logits != nullptr && p.out2_rht128_f32 != nullptr)) &&
        ((p.dim & 127u) != 0u)) {
        err = "wide_write_dual_read_rmsnorm: dim must be a multiple of 128 for RHT-128 rotation";
        return false;
    }
    auto s = static_cast<cudaStream_t>(stream);
    const bool do_write = (p.delta_a != nullptr);
    const bool do_read2 = (p.read2_logits != nullptr);
    if (do_write) {
        return do_read2 ? launch_wide_fused<true, true>(p, s, err)
                        : launch_wide_fused<true, false>(p, s, err);
    }
    return do_read2 ? launch_wide_fused<false, true>(p, s, err)
                    : launch_wide_fused<false, false>(p, s, err);
}

}  // namespace extensa::models::mistral5::kernels
