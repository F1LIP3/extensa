// Module: OCP MXFP4 (E2M1 + block-32 UE8M0) non-gated 2-matrix MoE kernels with Clamped ReLU^2.
// Supports both:
//   1. PortableW4A16: on-the-fly register E2M1 + UE8M0 dequant, FP32 accumulation (sm_61..sm_120a, 0 KLD drift).
//   2. BlackwellW4A8: native sm_120a kind::mxf8f6f4.block_scale.scale_vec::1X (e2m1 x e4m3, real UE8M0 scales)
//      for single-token decode and grouped batched prefill (guarded by #if __CUDA_ARCH__ >= 1200).
// Never transposes w2 to column-major; never uses NVFP4 SC6, UE4M3 scales, or weight_scale_2.

#include "extensa/ops/gemv_moe_mxfp4.hpp"
#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/l2.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>

namespace extensa::ops {

namespace {

inline int query_device_cc() {
    constexpr int kCachedDevices = 16;
    static std::atomic<int> cache[kCachedDevices]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;
    if (dev < kCachedDevices) {
        const int cc = cache[dev].load(std::memory_order_relaxed);
        if (cc != 0) return cc;
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        return 0;
    }
    const int cc = major * 10 + minor;
    if (dev < kCachedDevices) cache[dev].store(cc, std::memory_order_relaxed);
    return cc;
}

inline uint64_t align256(uint64_t n) {
    return (n + 255ull) & ~255ull;
}

__device__ __forceinline__ float mxfp4_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float mxfp4_warp_max_abs(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t u = __float_as_uint(v) & 0x7FFFFFFFu;
    if (u > 0x7F800000u) u = 0u;
    uint32_t m;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(u));
    return __uint_as_float(m);
#else
    float a = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off, 32));
    }
    return a;
#endif
}

// UE8M0 scale byte -> FP32 via exact exponent bit-shift: 2^(e - 127).
// Caller guarantees valid checkpoint scales have e <= 254 (0xFF = NaN in OCP MX).
__device__ __forceinline__ float mxfp4_ue8m0_to_f32(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Clamped ReLU^2 in strict FP32: y = max(0, c * tanh(x / c))^2, range [0, c^2] ([0, 256] for c=16).
__device__ __forceinline__ float mxfp4_clamped_relu2_f32(float x, float clamp_scale, float inv_clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
    const float t = tanhf(x * inv_clamp_scale);
    const float y = fminf(fmaxf(0.0f, clamp_scale * t), clamp_scale);
    return y * y;
}

// Architecture-portable E2M1 byte (low nibble = even k, high nibble = odd k) -> float2.
__device__ __forceinline__ float2 mxfp4_byte_to_f32x2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    const uint32_t u = static_cast<uint32_t>(byte);
    const uint32_t lo = u & 0xFu;
    const uint32_t hi = (u >> 4) & 0xFu;
    const uint32_t e0 = (lo >> 1) & 3u, m0 = lo & 1u;
    const uint32_t e1 = (hi >> 1) & 3u, m1 = hi & 1u;
    const uint32_t exp0 = e0 ? (126u + e0) : (m0 ? 126u : 0u);
    const uint32_t exp1 = e1 ? (126u + e1) : (m1 ? 126u : 0u);
    const uint32_t bits0 = ((lo & 8u) << 28) | (exp0 << 23) | (e0 ? (m0 << 22) : 0u);
    const uint32_t bits1 = ((hi & 8u) << 28) | (exp1 << 23) | (e1 ? (m1 << 22) : 0u);
    return make_float2(__uint_as_float(bits0), __uint_as_float(bits1));
#else
    const __half2 h2 = __half2(fp4x2_e2m1_to_halfraw2(byte));
    return __half22float2(h2);
#endif
}

// Dot product of one MXFP4 group of 32 weights (16 packed bytes = uint4 + 1 UE8M0 scale byte)
// with 32 FP32 activations (8 x float4).
__device__ __forceinline__ float mxfp4_group32_dot_f32(uint4 q, uint8_t scale_ue8m0, const float4* x4) {
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = words[i];
        const float4 a0 = x4[i * 2 + 0];
        const float4 a1 = x4[i * 2 + 1];
        const float2 p0 = mxfp4_byte_to_f32x2(static_cast<uint8_t>(w & 0xFFu));
        const float2 p1 = mxfp4_byte_to_f32x2(static_cast<uint8_t>((w >> 8) & 0xFFu));
        const float2 p2 = mxfp4_byte_to_f32x2(static_cast<uint8_t>((w >> 16) & 0xFFu));
        const float2 p3 = mxfp4_byte_to_f32x2(static_cast<uint8_t>(w >> 24));
        s = fmaf(p0.x, a0.x, s);
        s = fmaf(p0.y, a0.y, s);
        s = fmaf(p1.x, a0.z, s);
        s = fmaf(p1.y, a0.w, s);
        s = fmaf(p2.x, a1.x, s);
        s = fmaf(p2.y, a1.y, s);
        s = fmaf(p3.x, a1.z, s);
        s = fmaf(p3.y, a1.w, s);
    }
    return s * mxfp4_ue8m0_to_f32(scale_ue8m0);
}

// Unpack one 32-bit MXFP4 word (4 bytes = 8 weights) into 4 exact __half2 values.
// Streaming 1 word at a time keeps register pressure low (0 spills on sm_89 and sm_120a!).
__device__ __forceinline__ void mxfp4_unpack_word8_to_h2(uint32_t w, __half2 (&w_h2)[4]) {
    w_h2[0] = __half2(fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w & 0xFFu)));
    w_h2[1] = __half2(fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 8) & 0xFFu)));
    w_h2[2] = __half2(fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 16) & 0xFFu)));
    w_h2[3] = __half2(fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w >> 24)));
}

__device__ __forceinline__ float mxfp4_dot_word8_h2_f32(const __half2 (&w_h2)[4], const float4* x4) {
    const float4 x0 = __ldg(x4 + 0);
    const float4 x1 = __ldg(x4 + 1);
    const float2 p0 = __half22float2(w_h2[0]);
    const float2 p1 = __half22float2(w_h2[1]);
    const float2 p2 = __half22float2(w_h2[2]);
    const float2 p3 = __half22float2(w_h2[3]);
    float s = p0.x * x0.x;
    s = fmaf(p0.y, x0.y, s);
    s = fmaf(p1.x, x0.z, s);
    s = fmaf(p1.y, x0.w, s);
    s = fmaf(p2.x, x1.x, s);
    s = fmaf(p2.y, x1.y, s);
    s = fmaf(p3.x, x1.z, s);
    s = fmaf(p3.y, x1.w, s);
    return s;
}

// =============================================================================
// Block-32 OCP MXFP8 Activation Quantization (E4M3 data + UE8M0 scale, e <= 254)
// =============================================================================

__device__ __forceinline__ uint8_t f32_to_e4m3_sat(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
    const __nv_fp8_e4m3 q(fmaxf(-448.0f, fminf(448.0f, v)));
    return q.__x;
#endif
}

// Grid: (n_rows, ceil((cols / 32) / 4)), Block: 128 (4 warps, 1 warp = 1 block of 32 K elements).
__global__ void __launch_bounds__(128)
quantize_act_f32_to_mxfp8_kernel(const float* __restrict__ src,
                                 uint8_t* __restrict__ dst_fp8,
                                 uint8_t* __restrict__ dst_ue8m0,
                                 uint32_t n_rows,
                                 uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const uint32_t num_groups = cols >> 5;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = blockIdx.y * 4u + warp;
    if (grp >= num_groups) return;

    const size_t elem_idx = static_cast<size_t>(row) * cols + static_cast<size_t>(grp) * 32u + lane;
    const float v = src[elem_idx];
    const float amax = mxfp4_warp_max_abs(v);

    uint8_t e_byte = 127u;
    uint8_t q_byte = 0u;
    if (amax > 0.0f) {
        const float raw_s = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(raw_s);
        const uint32_t exp = (bits >> 23) & 0xFFu;
        const uint32_t mant = bits & 0x7FFFFFu;
        uint32_t e = exp + (((mant != 0u) && ((exp != 0u) || (mant > 0x400000u))) ? 1u : 0u);
        if (e == 0u) e = 1u;
        if (e > 254u) e = 254u;
        e_byte = static_cast<uint8_t>(e);
        float scaled;
        if (e == 254u) {
            // Avoid subnormal flush-to-zero on 2^-127 by halving first and multiplying by 2^-126.
            scaled = (v * 0.5f) * __uint_as_float(1u << 23);
        } else {
            const float inv_scale = __uint_as_float((254u - e) << 23);  // exact 2^(127 - e)
            scaled = v * inv_scale;
        }
        q_byte = f32_to_e4m3_sat(scaled);
    }

    dst_fp8[elem_idx] = q_byte;
    if (lane == 0u) {
        dst_ue8m0[static_cast<size_t>(row) * num_groups + grp] = e_byte;
    }
}

// =============================================================================
// Path A: Portable On-the-Fly Register W4A16 Decode & Grouped Prefill (sm_61..sm_120a)
// =============================================================================

// Single-token W1 + Clamped ReLU^2: Grid (ceil(I / 8), topk), Block (32, 8) = 256 threads.
__global__ void __launch_bounds__(256)
mxfp4_w1_act_decode_portable_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                    const float* __restrict__ x,
                                    float* __restrict__ inter,
                                    uint32_t latent_dim,
                                    uint32_t expert_hidden_dim,
                                    uint64_t w1_data_off,
                                    uint64_t w1_scale_off,
                                    float clamp_scale,
                                    float inv_clamp_scale) {
    extern __shared__ float s_x[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const float4* x_g4 = reinterpret_cast<const float4*>(x);
    float4* x_s4 = reinterpret_cast<float4*>(s_x);
    const uint32_t n_f4 = latent_dim >> 2;
    for (uint32_t i = tid; i < n_f4; i += 256u) {
        x_s4[i] = x_g4[i];
    }
    __syncthreads();

    const uint32_t k_idx = blockIdx.y;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= expert_hidden_dim) return;

    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = latent_dim >> 5;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = slot_ptrs[k_idx];
    const uint4* w_row = reinterpret_cast<const uint4*>(
        slot + w1_data_off + static_cast<size_t>(row) * (latent_dim >> 1));
    const uint8_t* s_row = slot + w1_scale_off + static_cast<size_t>(row) * num_groups;

    float acc = 0.0f;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        const uint4 q = l2::ld_stream<l2::Evict::first>(w_row + g, pol);
        const uint8_t sc = __ldg(s_row + g);
        acc += mxfp4_group32_dot_f32(q, sc, x_s4 + g * 8u);
    }
    acc = mxfp4_warp_sum(acc);
    if (lane == 0u) {
        inter[static_cast<size_t>(k_idx) * expert_hidden_dim + row] =
            mxfp4_clamped_relu2_f32(acc, clamp_scale, inv_clamp_scale);
    }
}

// Single-token W2 partial per expert: Grid (ceil(L / 8), topk), Block (32, 8) = 256 threads.
// Writes partial[k, row] = W2_k[row, :] @ inter[k, :] (zero atomicAdd, high SM occupancy across all GPUs!).
__global__ void __launch_bounds__(256)
mxfp4_w2_partial_decode_portable_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                        const float* __restrict__ inter,
                                        float* __restrict__ partial,
                                        uint32_t latent_dim,
                                        uint32_t expert_hidden_dim,
                                        uint64_t w2_data_off,
                                        uint64_t w2_scale_off) {
    constexpr uint32_t kTileFloats = 4096u;  // 16 KB SMEM -> 1 pass for Nano (4096), 2 passes for Flash (7168)
    __shared__ float4 s_inter4[kTileFloats >> 2];

    const uint32_t k_idx = blockIdx.y;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t lane = threadIdx.x;

    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint64_t pol = l2::policy<l2::Evict::first>();
    const uint8_t* slot = slot_ptrs[k_idx];
    const uint32_t row_s = (row < latent_dim) ? row : (latent_dim - 1u);
    const uint4* w_row = reinterpret_cast<const uint4*>(
        slot + w2_data_off + static_cast<size_t>(row_s) * (expert_hidden_dim >> 1));
    const uint8_t* s_row = slot + w2_scale_off + static_cast<size_t>(row_s) * num_groups;
    const float4* inter_k4 = reinterpret_cast<const float4*>(
        inter + static_cast<size_t>(k_idx) * expert_hidden_dim);

    float acc = 0.0f;
    for (uint32_t k0 = 0u; k0 < expert_hidden_dim; k0 += kTileFloats) {
        const uint32_t tile_n = (expert_hidden_dim - k0 < kTileFloats) ? (expert_hidden_dim - k0) : kTileFloats;
        const uint32_t tile_f4 = tile_n >> 2;
        for (uint32_t i = tid; i < tile_f4; i += 256u) {
            s_inter4[i] = inter_k4[(k0 >> 2) + i];
        }
        __syncthreads();

        if (row < latent_dim) {
            const uint32_t g0 = k0 >> 5;
            const uint32_t ng = tile_n >> 5;
            for (uint32_t lg = lane; lg < ng; lg += 32u) {
                const uint32_t g = g0 + lg;
                const uint4 q = l2::ld_stream<l2::Evict::first>(w_row + g, pol);
                const uint8_t sc = __ldg(s_row + g);
                acc += mxfp4_group32_dot_f32(q, sc, s_inter4 + lg * 8u);
            }
        }
        if (k0 + kTileFloats < expert_hidden_dim) __syncthreads();
    }

    if (row < latent_dim) {
        acc = mxfp4_warp_sum(acc);
        if (lane == 0u) {
            partial[static_cast<size_t>(k_idx) * latent_dim + row] = acc;
        }
    }
}

// Deterministic weighted reduction of partial[topk, latent_dim] -> out[latent_dim].
template <bool ZeroOut>
__global__ void __launch_bounds__(256)
mxfp4_reduce_topk_partials_kernel(const float* __restrict__ partial,
                                  const float* __restrict__ weights,
                                  float* __restrict__ out,
                                  uint32_t topk,
                                  uint32_t latent_dim) {
    const uint32_t row = blockIdx.x * 256u + threadIdx.x;
    if (row >= latent_dim) return;
    float sum = ZeroOut ? 0.0f : out[row];
    for (uint32_t k = 0u; k < topk; ++k) {
        sum = fmaf(partial[static_cast<size_t>(k) * latent_dim + row], weights[k], sum);
    }
    out[row] = sum;
}

// Grouped batched portable W4A16 W1 + Clamped ReLU^2:
// Grid (ceil(I / 8), num_unique), Block (32, 8) = 256 threads.
// Reuses every unpacked weight group across up to T_TILE = 8 tokens routed to the same expert.
__global__ void __launch_bounds__(256)
mxfp4_grouped_w1_act_portable_kernel(const uint8_t* const* __restrict__ unique_slots,
                                     const uint32_t* __restrict__ unique_off,
                                     const uint32_t* __restrict__ unique_cnt,
                                     const uint32_t* __restrict__ pair_tok,
                                     const float* __restrict__ x,
                                     float* __restrict__ inter,
                                     uint32_t latent_dim,
                                     uint32_t expert_hidden_dim,
                                     uint64_t w1_data_off,
                                     uint64_t w1_scale_off,
                                     float clamp_scale,
                                     float inv_clamp_scale,
                                     const uint32_t* __restrict__ num_unique_dev) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = latent_dim >> 5;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = unique_slots[u_idx];
    const uint32_t row_s = (row < expert_hidden_dim) ? row : (expert_hidden_dim - 1u);
    const uint4* w_row = reinterpret_cast<const uint4*>(
        slot + w1_data_off + static_cast<size_t>(row_s) * (latent_dim >> 1));
    const uint8_t* s_row = slot + w1_scale_off + static_cast<size_t>(row_s) * num_groups;

    __shared__ uint32_t s_tok[8];
    for (uint32_t t0 = 0u; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        if (row < expert_hidden_dim) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t g = lane; g < num_groups; g += 32u) {
                const uint4 q = l2::ld_stream<l2::Evict::first>(w_row + g, pol);
                const float sc = mxfp4_ue8m0_to_f32(__ldg(s_row + g));
                const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    __half2 w_h2[4];
                    mxfp4_unpack_word8_to_h2(words[wi], w_h2);
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                        if (ti >= tc) break;
                        const float4* x4 = reinterpret_cast<const float4*>(
                            x + static_cast<size_t>(s_tok[ti]) * latent_dim) + g * 8u + wi * 2u;
                        acc[ti] = fmaf(mxfp4_dot_word8_h2_f32(w_h2, x4), sc, acc[ti]);
                    }
                }
            }
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                if (ti >= tc) break;
                const float v = mxfp4_warp_sum(acc[ti]);
                if (lane == 0u) {
                    inter[static_cast<size_t>(off + t0 + ti) * expert_hidden_dim + row] =
                        mxfp4_clamped_relu2_f32(v, clamp_scale, inv_clamp_scale);
                }
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Grouped batched portable W4A16 W2 + weighted accumulate into out[tok, row]:
// Grid (ceil(L / 8), num_unique), Block (32, 8) = 256 threads.
__global__ void __launch_bounds__(256)
mxfp4_grouped_w2_accum_portable_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ unique_off,
                                       const uint32_t* __restrict__ unique_cnt,
                                       const uint32_t* __restrict__ pair_tok,
                                       const float* __restrict__ pair_w,
                                       const float* __restrict__ inter,
                                       float* __restrict__ out,
                                       uint32_t latent_dim,
                                       uint32_t expert_hidden_dim,
                                       uint64_t w2_data_off,
                                       uint64_t w2_scale_off,
                                       const uint32_t* __restrict__ num_unique_dev) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = unique_slots[u_idx];
    const uint32_t row_s = (row < latent_dim) ? row : (latent_dim - 1u);
    const uint4* w_row = reinterpret_cast<const uint4*>(
        slot + w2_data_off + static_cast<size_t>(row_s) * (expert_hidden_dim >> 1));
    const uint8_t* s_row = slot + w2_scale_off + static_cast<size_t>(row_s) * num_groups;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];
    for (uint32_t t0 = 0u; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid];
        }
        __syncthreads();

        if (row < latent_dim) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t g = lane; g < num_groups; g += 32u) {
                const uint4 q = l2::ld_stream<l2::Evict::first>(w_row + g, pol);
                const float sc = mxfp4_ue8m0_to_f32(__ldg(s_row + g));
                const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    __half2 w_h2[4];
                    mxfp4_unpack_word8_to_h2(words[wi], w_h2);
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                        if (ti >= tc) break;
                        const float4* h4 = reinterpret_cast<const float4*>(
                            inter + static_cast<size_t>(off + t0 + ti) * expert_hidden_dim) + g * 8u + wi * 2u;
                        acc[ti] = fmaf(mxfp4_dot_word8_h2_f32(w_h2, h4), sc, acc[ti]);
                    }
                }
            }
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                if (ti >= tc) break;
                const float v = mxfp4_warp_sum(acc[ti]);
                if (lane == 0u) {
                    atomicAdd(out + static_cast<size_t>(s_tok[ti]) * latent_dim + row, v * s_w[ti]);
                }
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// =============================================================================
// Path B: Native Blackwell sm_120a kind::mxf8f6f4 W4A8 (Real Per-32 UE8M0 Scales!)
// =============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

// Unpack 4 E2M1 nibbles in bits [15:0] into bits [5:2] of 4 bytes in a 32-bit register
// (exact container layout required by mma.sync.aligned.kind::mxf8f6f4 .e2m1).
__device__ __forceinline__ uint32_t mxfp4_unpack_4_to_u8x4(uint32_t packed_lo16) {
    return __byte_perm(packed_lo16 << 2, packed_lo16 >> 2, 0x5140u) & 0x3c3c3c3cu;
}

template <int BidA, int BidB>
__device__ __forceinline__ void mma_m16n8k32_w4a8_ue8m0(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%12, 0}, %11, {%13, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb), "n"(BidA), "n"(BidB));
}

// Extract the 4-weight lo16 (k in 0..15) and hi16 (k in 16..31) for sub-group `kk` (0..3)
// from warp-distributed 16-byte loads q0/q1 (where lane (g, kk) holds group kk of rows g & g+8).
__device__ __forceinline__ void extract_w4a8_a_frags(
    uint4 q0, uint4 q1, int g, int t, int kk,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const int src = (g << 2) | kk;
    const uint32_t x0 = __shfl_sync(0xffffffffu, q0.x, src);
    const uint32_t y0 = __shfl_sync(0xffffffffu, q0.y, src);
    const uint32_t z0 = __shfl_sync(0xffffffffu, q0.z, src);
    const uint32_t w0 = __shfl_sync(0xffffffffu, q0.w, src);
    const uint32_t x1 = __shfl_sync(0xffffffffu, q1.x, src);
    const uint32_t y1 = __shfl_sync(0xffffffffu, q1.y, src);
    const uint32_t z1 = __shfl_sync(0xffffffffu, q1.z, src);
    const uint32_t w1 = __shfl_sync(0xffffffffu, q1.w, src);
    const uint32_t sh = (t & 1) ? 16u : 0u;
    const uint32_t lo0 = ((t & 2) ? y0 : x0) >> sh;
    const uint32_t hi0 = ((t & 2) ? w0 : z0) >> sh;
    const uint32_t lo1 = ((t & 2) ? y1 : x1) >> sh;
    const uint32_t hi1 = ((t & 2) ? w1 : z1) >> sh;
    a0 = mxfp4_unpack_4_to_u8x4(lo0);
    a1 = mxfp4_unpack_4_to_u8x4(lo1);
    a2 = mxfp4_unpack_4_to_u8x4(hi0);
    a3 = mxfp4_unpack_4_to_u8x4(hi1);
}

#endif  // __CUDA_ARCH__ >= 1200

// Single-token (B=1) W4A8 W1 + Clamped ReLU^2:
// Grid: (ceil(expert_hidden_dim / 16), topk), Block: 128 (4 warps splitting K in 128-element chunks).
__global__ void __launch_bounds__(128, 6)
mxfp4_w1_act_decode_w4a8_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                const uint8_t* __restrict__ x_fp8,
                                const uint8_t* __restrict__ x_ue8m0,
                                float* __restrict__ inter_f32,
                                uint32_t latent_dim,
                                uint32_t expert_hidden_dim,
                                uint64_t w1_data_off,
                                uint64_t w1_scale_off,
                                float clamp_scale,
                                float inv_clamp_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t k_idx = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int g = static_cast<int>(lane >> 2);
    const int t = static_cast<int>(lane & 3u);

    const uint32_t row_base = blockIdx.x * 16u;
    const uint32_t r0 = row_base + static_cast<uint32_t>(g);
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_s = (r0 < expert_hidden_dim) ? r0 : (expert_hidden_dim - 1u);
    const uint32_t r1_s = (r1 < expert_hidden_dim) ? r1 : (expert_hidden_dim - 1u);

    const uint32_t num_groups = latent_dim >> 5;
    const uint32_t n_kchunks = latent_dim >> 7;  // K / 128
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = slot_ptrs[k_idx];
    const uint4* w_r0 = reinterpret_cast<const uint4*>(
        slot + w1_data_off + static_cast<size_t>(r0_s) * (latent_dim >> 1));
    const uint4* w_r1 = reinterpret_cast<const uint4*>(
        slot + w1_data_off + static_cast<size_t>(r1_s) * (latent_dim >> 1));
    const uint32_t* s_r0 = reinterpret_cast<const uint32_t*>(
        slot + w1_scale_off + static_cast<size_t>(r0_s) * num_groups);
    const uint32_t* s_r1 = reinterpret_cast<const uint32_t*>(
        slot + w1_scale_off + static_cast<size_t>(r1_s) * num_groups);
    const uint32_t* xs_u32 = reinterpret_cast<const uint32_t*>(x_ue8m0);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
        const uint4 q0 = l2::ld_stream<l2::Evict::first>(w_r0 + kc * 4u + static_cast<uint32_t>(t), pol);
        const uint4 q1 = l2::ld_stream<l2::Evict::first>(w_r1 + kc * 4u + static_cast<uint32_t>(t), pol);
        const uint32_t sfa = (t == 0) ? __ldg(s_r0 + kc) : ((t == 1) ? __ldg(s_r1 + kc) : 0x7f7f7f7fu);
        const uint32_t sfb = (g == 0 && t == 0) ? __ldg(xs_u32 + kc) : 0x7f7f7f7fu;
        const uint8_t* xk = x_fp8 + static_cast<size_t>(kc) * 128u;

        uint32_t a0, a1, a2, a3, b0, b1;
        extract_w4a8_a_frags(q0, q1, g, t, 0, a0, a1, a2, a3);
        b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xk + 0u + t * 4u)) : 0u;
        b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xk + 16u + t * 4u)) : 0u;
        mma_m16n8k32_w4a8_ue8m0<0, 0>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

        extract_w4a8_a_frags(q0, q1, g, t, 1, a0, a1, a2, a3);
        b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xk + 32u + t * 4u)) : 0u;
        b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xk + 48u + t * 4u)) : 0u;
        mma_m16n8k32_w4a8_ue8m0<1, 1>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

        extract_w4a8_a_frags(q0, q1, g, t, 2, a0, a1, a2, a3);
        b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xk + 64u + t * 4u)) : 0u;
        b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xk + 80u + t * 4u)) : 0u;
        mma_m16n8k32_w4a8_ue8m0<2, 2>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

        extract_w4a8_a_frags(q0, q1, g, t, 3, a0, a1, a2, a3);
        b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xk + 96u + t * 4u)) : 0u;
        b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xk + 112u + t * 4u)) : 0u;
        mma_m16n8k32_w4a8_ue8m0<3, 3>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);
    }

    __shared__ float s_red[4][16];
    if (t == 0) {
        s_red[warp][g] = d[0];
        s_red[warp][g + 8] = d[2];
    }
    __syncthreads();

    if (tid < 16u) {
        const uint32_t row = row_base + tid;
        if (row < expert_hidden_dim) {
            const float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
            inter_f32[static_cast<size_t>(k_idx) * expert_hidden_dim + row] =
                mxfp4_clamped_relu2_f32(sum, clamp_scale, inv_clamp_scale);
        }
    }
#else
    (void) slot_ptrs; (void) x_fp8; (void) x_ue8m0; (void) inter_f32;
    (void) latent_dim; (void) expert_hidden_dim;
    (void) w1_data_off; (void) w1_scale_off; (void) clamp_scale; (void) inv_clamp_scale;
    __trap();
#endif
}

// Single-token (B=1) W4A8 W2 partial per expert:
// Grid: (ceil(latent_dim / 16), topk), Block: 128 (4 warps splitting K in 128-element chunks).
__global__ void __launch_bounds__(128, 6)
mxfp4_w2_partial_decode_w4a8_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                    const uint8_t* __restrict__ inter_fp8,
                                    const uint8_t* __restrict__ inter_ue8m0,
                                    float* __restrict__ partial,
                                    uint32_t latent_dim,
                                    uint32_t expert_hidden_dim,
                                    uint64_t w2_data_off,
                                    uint64_t w2_scale_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t k_idx = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int g = static_cast<int>(lane >> 2);
    const int t = static_cast<int>(lane & 3u);

    const uint32_t row_base = blockIdx.x * 16u;
    const uint32_t r0 = row_base + static_cast<uint32_t>(g);
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_s = (r0 < latent_dim) ? r0 : (latent_dim - 1u);
    const uint32_t r1_s = (r1 < latent_dim) ? r1 : (latent_dim - 1u);

    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint32_t n_kchunks = expert_hidden_dim >> 7;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = slot_ptrs[k_idx];
    const uint4* w_r0 = reinterpret_cast<const uint4*>(
        slot + w2_data_off + static_cast<size_t>(r0_s) * (expert_hidden_dim >> 1));
    const uint4* w_r1 = reinterpret_cast<const uint4*>(
        slot + w2_data_off + static_cast<size_t>(r1_s) * (expert_hidden_dim >> 1));
    const uint32_t* s_r0 = reinterpret_cast<const uint32_t*>(
        slot + w2_scale_off + static_cast<size_t>(r0_s) * num_groups);
    const uint32_t* s_r1 = reinterpret_cast<const uint32_t*>(
        slot + w2_scale_off + static_cast<size_t>(r1_s) * num_groups);
    const uint8_t* h_fp8 = inter_fp8 + static_cast<size_t>(k_idx) * expert_hidden_dim;
    const uint32_t* hs_u32 = reinterpret_cast<const uint32_t*>(
        inter_ue8m0 + static_cast<size_t>(k_idx) * num_groups);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
        const uint4 q0 = l2::ld_stream<l2::Evict::first>(w_r0 + kc * 4u + static_cast<uint32_t>(t), pol);
        const uint4 q1 = l2::ld_stream<l2::Evict::first>(w_r1 + kc * 4u + static_cast<uint32_t>(t), pol);
        const uint32_t sfa = (t == 0) ? __ldg(s_r0 + kc) : ((t == 1) ? __ldg(s_r1 + kc) : 0x7f7f7f7fu);
        const uint32_t sfb = (g == 0 && t == 0) ? __ldg(hs_u32 + kc) : 0x7f7f7f7fu;
        const uint8_t* hk = h_fp8 + static_cast<size_t>(kc) * 128u;

        uint32_t a0, a1, a2, a3, b0, b1;
        extract_w4a8_a_frags(q0, q1, g, t, 0, a0, a1, a2, a3);
        b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(hk + 0u + t * 4u)) : 0u;
        b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(hk + 16u + t * 4u)) : 0u;
        mma_m16n8k32_w4a8_ue8m0<0, 0>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

        extract_w4a8_a_frags(q0, q1, g, t, 1, a0, a1, a2, a3);
        b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(hk + 32u + t * 4u)) : 0u;
        b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(hk + 48u + t * 4u)) : 0u;
        mma_m16n8k32_w4a8_ue8m0<1, 1>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

        extract_w4a8_a_frags(q0, q1, g, t, 2, a0, a1, a2, a3);
        b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(hk + 64u + t * 4u)) : 0u;
        b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(hk + 80u + t * 4u)) : 0u;
        mma_m16n8k32_w4a8_ue8m0<2, 2>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

        extract_w4a8_a_frags(q0, q1, g, t, 3, a0, a1, a2, a3);
        b0 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(hk + 96u + t * 4u)) : 0u;
        b1 = (g == 0) ? __ldg(reinterpret_cast<const uint32_t*>(hk + 112u + t * 4u)) : 0u;
        mma_m16n8k32_w4a8_ue8m0<3, 3>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);
    }

    __shared__ float s_red[4][16];
    if (t == 0) {
        s_red[warp][g] = d[0];
        s_red[warp][g + 8] = d[2];
    }
    __syncthreads();

    if (tid < 16u) {
        const uint32_t row = row_base + tid;
        if (row < latent_dim) {
            partial[static_cast<size_t>(k_idx) * latent_dim + row] =
                s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        }
    }
#else
    (void) slot_ptrs; (void) inter_fp8; (void) inter_ue8m0; (void) partial;
    (void) latent_dim; (void) expert_hidden_dim; (void) w2_data_off; (void) w2_scale_off;
    __trap();
#endif
}

// Grouped batched W4A8 W1 + Clamped ReLU^2 (Split-K 4-warp, N<=8 per slice, ideal for batch <= 8 & small cnt):
// Grid: (ceil(expert_hidden_dim / 16), num_unique), Block: 128.
__global__ void __launch_bounds__(128, 6)
mxfp4_grouped_w1_act_w4a8_n8_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ unique_off,
                                    const uint32_t* __restrict__ unique_cnt,
                                    const uint32_t* __restrict__ pair_tok,
                                    const uint8_t* __restrict__ x_fp8,
                                    const uint8_t* __restrict__ x_ue8m0,
                                    float* __restrict__ inter_f32,
                                    uint32_t latent_dim,
                                    uint32_t expert_hidden_dim,
                                    uint64_t w1_data_off,
                                    uint64_t w1_scale_off,
                                    float clamp_scale,
                                    float inv_clamp_scale,
                                    const uint32_t* __restrict__ num_unique_dev) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int g = static_cast<int>(lane >> 2);
    const int t = static_cast<int>(lane & 3u);

    const uint32_t row_base = blockIdx.x * 16u;
    const uint32_t r0 = row_base + static_cast<uint32_t>(g);
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_s = (r0 < expert_hidden_dim) ? r0 : (expert_hidden_dim - 1u);
    const uint32_t r1_s = (r1 < expert_hidden_dim) ? r1 : (expert_hidden_dim - 1u);

    const uint32_t num_groups = latent_dim >> 5;
    const uint32_t n_kchunks = latent_dim >> 7;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = unique_slots[u_idx];
    const uint4* w_r0 = reinterpret_cast<const uint4*>(
        slot + w1_data_off + static_cast<size_t>(r0_s) * (latent_dim >> 1));
    const uint4* w_r1 = reinterpret_cast<const uint4*>(
        slot + w1_data_off + static_cast<size_t>(r1_s) * (latent_dim >> 1));
    const uint32_t* s_r0 = reinterpret_cast<const uint32_t*>(
        slot + w1_scale_off + static_cast<size_t>(r0_s) * num_groups);
    const uint32_t* s_r1 = reinterpret_cast<const uint32_t*>(
        slot + w1_scale_off + static_cast<size_t>(r1_s) * num_groups);

    __shared__ uint32_t s_tok[8];
    __shared__ float s_red[4][4][32];

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint8_t* xg = (static_cast<uint32_t>(g) < tc)
                                ? (x_fp8 + static_cast<size_t>(s_tok[g]) * latent_dim)
                                : nullptr;
        const uint32_t* xsg = (static_cast<uint32_t>(g) < tc)
                                  ? reinterpret_cast<const uint32_t*>(
                                        x_ue8m0 + static_cast<size_t>(s_tok[g]) * num_groups)
                                  : nullptr;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
            const uint4 q0 = l2::ld_stream<l2::Evict::first>(w_r0 + kc * 4u + static_cast<uint32_t>(t), pol);
            const uint4 q1 = l2::ld_stream<l2::Evict::first>(w_r1 + kc * 4u + static_cast<uint32_t>(t), pol);
            const uint32_t sfa = (t == 0) ? __ldg(s_r0 + kc) : ((t == 1) ? __ldg(s_r1 + kc) : 0x7f7f7f7fu);
            const uint32_t sfb = (xsg && t == 0) ? __ldg(xsg + kc) : 0x7f7f7f7fu;
            const uint8_t* xk = xg ? (xg + static_cast<size_t>(kc) * 128u) : nullptr;

            uint32_t a0, a1, a2, a3, b0, b1;
            extract_w4a8_a_frags(q0, q1, g, t, 0, a0, a1, a2, a3);
            b0 = xk ? __ldg(reinterpret_cast<const uint32_t*>(xk + 0u + t * 4u)) : 0u;
            b1 = xk ? __ldg(reinterpret_cast<const uint32_t*>(xk + 16u + t * 4u)) : 0u;
            mma_m16n8k32_w4a8_ue8m0<0, 0>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

            extract_w4a8_a_frags(q0, q1, g, t, 1, a0, a1, a2, a3);
            b0 = xk ? __ldg(reinterpret_cast<const uint32_t*>(xk + 32u + t * 4u)) : 0u;
            b1 = xk ? __ldg(reinterpret_cast<const uint32_t*>(xk + 48u + t * 4u)) : 0u;
            mma_m16n8k32_w4a8_ue8m0<1, 1>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

            extract_w4a8_a_frags(q0, q1, g, t, 2, a0, a1, a2, a3);
            b0 = xk ? __ldg(reinterpret_cast<const uint32_t*>(xk + 64u + t * 4u)) : 0u;
            b1 = xk ? __ldg(reinterpret_cast<const uint32_t*>(xk + 80u + t * 4u)) : 0u;
            mma_m16n8k32_w4a8_ue8m0<2, 2>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

            extract_w4a8_a_frags(q0, q1, g, t, 3, a0, a1, a2, a3);
            b0 = xk ? __ldg(reinterpret_cast<const uint32_t*>(xk + 96u + t * 4u)) : 0u;
            b1 = xk ? __ldg(reinterpret_cast<const uint32_t*>(xk + 112u + t * 4u)) : 0u;
            mma_m16n8k32_w4a8_ue8m0<3, 3>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }

#pragma unroll
        for (int v = 0; v < 4; ++v) s_red[warp][v][lane] = d[v];
        __syncthreads();

        if (warp == 0u) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += s_red[w][v][lane];
            }
            const uint32_t col0 = static_cast<uint32_t>(2 * t);
            const uint32_t col1 = col0 + 1u;
            if (r0 < expert_hidden_dim) {
                if (col0 < tc)
                    inter_f32[static_cast<size_t>(off + t0 + col0) * expert_hidden_dim + r0] =
                        mxfp4_clamped_relu2_f32(s[0], clamp_scale, inv_clamp_scale);
                if (col1 < tc)
                    inter_f32[static_cast<size_t>(off + t0 + col1) * expert_hidden_dim + r0] =
                        mxfp4_clamped_relu2_f32(s[1], clamp_scale, inv_clamp_scale);
            }
            if (r1 < expert_hidden_dim) {
                if (col0 < tc)
                    inter_f32[static_cast<size_t>(off + t0 + col0) * expert_hidden_dim + r1] =
                        mxfp4_clamped_relu2_f32(s[2], clamp_scale, inv_clamp_scale);
                if (col1 < tc)
                    inter_f32[static_cast<size_t>(off + t0 + col1) * expert_hidden_dim + r1] =
                        mxfp4_clamped_relu2_f32(s[3], clamp_scale, inv_clamp_scale);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok;
    (void) x_fp8; (void) x_ue8m0; (void) inter_f32;
    (void) latent_dim; (void) expert_hidden_dim;
    (void) w1_data_off; (void) w1_scale_off; (void) clamp_scale; (void) inv_clamp_scale;
    (void) num_unique_dev;
    __trap();
#endif
}

// Grouped batched W4A8 W2 + weighted atomicAdd (Split-K 4-warp, N<=8 per slice):
// Grid: (ceil(latent_dim / 16), num_unique), Block: 128.
__global__ void __launch_bounds__(128, 6)
mxfp4_grouped_w2_accum_w4a8_n8_kernel(const uint8_t* const* __restrict__ unique_slots,
                                      const uint32_t* __restrict__ unique_off,
                                      const uint32_t* __restrict__ unique_cnt,
                                      const uint32_t* __restrict__ pair_tok,
                                      const float* __restrict__ pair_w,
                                      const uint8_t* __restrict__ inter_fp8,
                                      const uint8_t* __restrict__ inter_ue8m0,
                                      float* __restrict__ out,
                                      uint32_t latent_dim,
                                      uint32_t expert_hidden_dim,
                                      uint64_t w2_data_off,
                                      uint64_t w2_scale_off,
                                      const uint32_t* __restrict__ num_unique_dev) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int g = static_cast<int>(lane >> 2);
    const int t = static_cast<int>(lane & 3u);

    const uint32_t row_base = blockIdx.x * 16u;
    const uint32_t r0 = row_base + static_cast<uint32_t>(g);
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_s = (r0 < latent_dim) ? r0 : (latent_dim - 1u);
    const uint32_t r1_s = (r1 < latent_dim) ? r1 : (latent_dim - 1u);

    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint32_t n_kchunks = expert_hidden_dim >> 7;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = unique_slots[u_idx];
    const uint4* w_r0 = reinterpret_cast<const uint4*>(
        slot + w2_data_off + static_cast<size_t>(r0_s) * (expert_hidden_dim >> 1));
    const uint4* w_r1 = reinterpret_cast<const uint4*>(
        slot + w2_data_off + static_cast<size_t>(r1_s) * (expert_hidden_dim >> 1));
    const uint32_t* s_r0 = reinterpret_cast<const uint32_t*>(
        slot + w2_scale_off + static_cast<size_t>(r0_s) * num_groups);
    const uint32_t* s_r1 = reinterpret_cast<const uint32_t*>(
        slot + w2_scale_off + static_cast<size_t>(r1_s) * num_groups);

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];
    __shared__ float s_red[4][4][32];

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid];
        }
        __syncthreads();

        const uint8_t* hg = (static_cast<uint32_t>(g) < tc)
                                ? (inter_fp8 + static_cast<size_t>(off + t0 + static_cast<uint32_t>(g)) * expert_hidden_dim)
                                : nullptr;
        const uint32_t* hsg = (static_cast<uint32_t>(g) < tc)
                                  ? reinterpret_cast<const uint32_t*>(
                                        inter_ue8m0 + static_cast<size_t>(off + t0 + static_cast<uint32_t>(g)) * num_groups)
                                  : nullptr;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
            const uint4 q0 = l2::ld_stream<l2::Evict::first>(w_r0 + kc * 4u + static_cast<uint32_t>(t), pol);
            const uint4 q1 = l2::ld_stream<l2::Evict::first>(w_r1 + kc * 4u + static_cast<uint32_t>(t), pol);
            const uint32_t sfa = (t == 0) ? __ldg(s_r0 + kc) : ((t == 1) ? __ldg(s_r1 + kc) : 0x7f7f7f7fu);
            const uint32_t sfb = (hsg && t == 0) ? __ldg(hsg + kc) : 0x7f7f7f7fu;
            const uint8_t* hk = hg ? (hg + static_cast<size_t>(kc) * 128u) : nullptr;

            uint32_t a0, a1, a2, a3, b0, b1;
            extract_w4a8_a_frags(q0, q1, g, t, 0, a0, a1, a2, a3);
            b0 = hk ? __ldg(reinterpret_cast<const uint32_t*>(hk + 0u + t * 4u)) : 0u;
            b1 = hk ? __ldg(reinterpret_cast<const uint32_t*>(hk + 16u + t * 4u)) : 0u;
            mma_m16n8k32_w4a8_ue8m0<0, 0>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

            extract_w4a8_a_frags(q0, q1, g, t, 1, a0, a1, a2, a3);
            b0 = hk ? __ldg(reinterpret_cast<const uint32_t*>(hk + 32u + t * 4u)) : 0u;
            b1 = hk ? __ldg(reinterpret_cast<const uint32_t*>(hk + 48u + t * 4u)) : 0u;
            mma_m16n8k32_w4a8_ue8m0<1, 1>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

            extract_w4a8_a_frags(q0, q1, g, t, 2, a0, a1, a2, a3);
            b0 = hk ? __ldg(reinterpret_cast<const uint32_t*>(hk + 64u + t * 4u)) : 0u;
            b1 = hk ? __ldg(reinterpret_cast<const uint32_t*>(hk + 80u + t * 4u)) : 0u;
            mma_m16n8k32_w4a8_ue8m0<2, 2>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);

            extract_w4a8_a_frags(q0, q1, g, t, 3, a0, a1, a2, a3);
            b0 = hk ? __ldg(reinterpret_cast<const uint32_t*>(hk + 96u + t * 4u)) : 0u;
            b1 = hk ? __ldg(reinterpret_cast<const uint32_t*>(hk + 112u + t * 4u)) : 0u;
            mma_m16n8k32_w4a8_ue8m0<3, 3>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }

#pragma unroll
        for (int v = 0; v < 4; ++v) s_red[warp][v][lane] = d[v];
        __syncthreads();

        if (warp == 0u) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += s_red[w][v][lane];
            }
            const uint32_t col0 = static_cast<uint32_t>(2 * t);
            const uint32_t col1 = col0 + 1u;
            if (r0 < latent_dim) {
                if (col0 < tc) atomicAdd(out + static_cast<size_t>(s_tok[col0]) * latent_dim + r0, s[0] * s_w[col0]);
                if (col1 < tc) atomicAdd(out + static_cast<size_t>(s_tok[col1]) * latent_dim + r0, s[1] * s_w[col1]);
            }
            if (r1 < latent_dim) {
                if (col0 < tc) atomicAdd(out + static_cast<size_t>(s_tok[col0]) * latent_dim + r1, s[2] * s_w[col0]);
                if (col1 < tc) atomicAdd(out + static_cast<size_t>(s_tok[col1]) * latent_dim + r1, s[3] * s_w[col1]);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok; (void) pair_w;
    (void) inter_fp8; (void) inter_ue8m0; (void) out;
    (void) latent_dim; (void) expert_hidden_dim;
    (void) w2_data_off; (void) w2_scale_off; (void) num_unique_dev;
    __trap();
#endif
}

// Wide-tile grouped batched W4A8 W1 + Clamped ReLU^2 (4 warps x 16 rows = 64 rows/CTA, N=32 reuse per weight load!):
// Grid: (ceil(expert_hidden_dim / 64), num_unique), Block: 128.
__global__ void __launch_bounds__(128, 4)
mxfp4_grouped_w1_act_w4a8_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                     const uint32_t* __restrict__ unique_off,
                                     const uint32_t* __restrict__ unique_cnt,
                                     const uint32_t* __restrict__ pair_tok,
                                     const uint8_t* __restrict__ x_fp8,
                                     const uint8_t* __restrict__ x_ue8m0,
                                     float* __restrict__ inter_f32,
                                     uint32_t latent_dim,
                                     uint32_t expert_hidden_dim,
                                     uint64_t w1_data_off,
                                     uint64_t w1_scale_off,
                                     float clamp_scale,
                                     float inv_clamp_scale,
                                     const uint32_t* __restrict__ num_unique_dev) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int g = static_cast<int>(lane >> 2);
    const int t = static_cast<int>(lane & 3u);

    const uint32_t row_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = row_base + static_cast<uint32_t>(g);
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_s = (r0 < expert_hidden_dim) ? r0 : (expert_hidden_dim - 1u);
    const uint32_t r1_s = (r1 < expert_hidden_dim) ? r1 : (expert_hidden_dim - 1u);

    const uint32_t num_groups = latent_dim >> 5;
    const uint32_t n_kchunks = latent_dim >> 7;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = unique_slots[u_idx];
    const uint4* w_r0 = reinterpret_cast<const uint4*>(
        slot + w1_data_off + static_cast<size_t>(r0_s) * (latent_dim >> 1));
    const uint4* w_r1 = reinterpret_cast<const uint4*>(
        slot + w1_data_off + static_cast<size_t>(r1_s) * (latent_dim >> 1));
    const uint32_t* s_r0 = reinterpret_cast<const uint32_t*>(
        slot + w1_scale_off + static_cast<size_t>(r0_s) * num_groups);
    const uint32_t* s_r1 = reinterpret_cast<const uint32_t*>(
        slot + w1_scale_off + static_cast<size_t>(r1_s) * num_groups);

    __shared__ uint32_t s_tok[32];

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint8_t* xg[4];
        const uint32_t* xsg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + static_cast<uint32_t>(g);
            xg[s] = (tg < tc) ? (x_fp8 + static_cast<size_t>(s_tok[tg]) * latent_dim) : nullptr;
            xsg[s] = (tg < tc) ? reinterpret_cast<const uint32_t*>(
                                     x_ue8m0 + static_cast<size_t>(s_tok[tg]) * num_groups)
                               : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll 1
        for (uint32_t kc = 0u; kc < n_kchunks; ++kc) {
            const uint4 q0 = l2::ld_stream<l2::Evict::first>(w_r0 + kc * 4u + static_cast<uint32_t>(t), pol);
            const uint4 q1 = l2::ld_stream<l2::Evict::first>(w_r1 + kc * 4u + static_cast<uint32_t>(t), pol);
            const uint32_t sfa = (t == 0) ? __ldg(s_r0 + kc) : ((t == 1) ? __ldg(s_r1 + kc) : 0x7f7f7f7fu);
            uint32_t sfb[4];
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                sfb[s] = (xsg[s] && t == 0) ? __ldg(xsg[s] + kc) : 0x7f7f7f7fu;
            }

            auto step_kk = [&](auto kk_tag) {
                constexpr int KK = decltype(kk_tag)::value;
                uint32_t a0, a1, a2, a3;
                extract_w4a8_a_frags(q0, q1, g, t, KK, a0, a1, a2, a3);
                const size_t x_off = static_cast<size_t>(kc) * 128u + static_cast<size_t>(KK) * 32u + static_cast<size_t>(t) * 4u;
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    if (s * 8u >= tc) break;
                    const uint32_t b0 = xg[s] ? __ldg(reinterpret_cast<const uint32_t*>(xg[s] + x_off)) : 0u;
                    const uint32_t b1 = xg[s] ? __ldg(reinterpret_cast<const uint32_t*>(xg[s] + x_off + 16u)) : 0u;
                    mma_m16n8k32_w4a8_ue8m0<KK, KK>(d[s], a0, a1, a2, a3, b0, b1, sfa, sfb[s]);
                }
            };
            step_kk(std::integral_constant<int, 0>{});
            step_kk(std::integral_constant<int, 1>{});
            step_kk(std::integral_constant<int, 2>{});
            step_kk(std::integral_constant<int, 3>{});
        }

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (s * 8u >= tc) break;
            const uint32_t col0 = s * 8u + static_cast<uint32_t>(2 * t);
            const uint32_t col1 = col0 + 1u;
            if (r0 < expert_hidden_dim) {
                if (col0 < tc)
                    inter_f32[static_cast<size_t>(off + t0 + col0) * expert_hidden_dim + r0] =
                        mxfp4_clamped_relu2_f32(d[s][0], clamp_scale, inv_clamp_scale);
                if (col1 < tc)
                    inter_f32[static_cast<size_t>(off + t0 + col1) * expert_hidden_dim + r0] =
                        mxfp4_clamped_relu2_f32(d[s][1], clamp_scale, inv_clamp_scale);
            }
            if (r1 < expert_hidden_dim) {
                if (col0 < tc)
                    inter_f32[static_cast<size_t>(off + t0 + col0) * expert_hidden_dim + r1] =
                        mxfp4_clamped_relu2_f32(d[s][2], clamp_scale, inv_clamp_scale);
                if (col1 < tc)
                    inter_f32[static_cast<size_t>(off + t0 + col1) * expert_hidden_dim + r1] =
                        mxfp4_clamped_relu2_f32(d[s][3], clamp_scale, inv_clamp_scale);
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok;
    (void) x_fp8; (void) x_ue8m0; (void) inter_f32;
    (void) latent_dim; (void) expert_hidden_dim;
    (void) w1_data_off; (void) w1_scale_off; (void) clamp_scale; (void) inv_clamp_scale;
    (void) num_unique_dev;
    __trap();
#endif
}

// Wide-tile grouped batched W4A8 W2 + weighted atomicAdd (4 warps x 16 rows = 64 rows/CTA, N=32 reuse!):
// Grid: (ceil(latent_dim / 64), num_unique), Block: 128.
__global__ void __launch_bounds__(128, 4)
mxfp4_grouped_w2_accum_w4a8_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ unique_off,
                                       const uint32_t* __restrict__ unique_cnt,
                                       const uint32_t* __restrict__ pair_tok,
                                       const float* __restrict__ pair_w,
                                       const uint8_t* __restrict__ inter_fp8,
                                       const uint8_t* __restrict__ inter_ue8m0,
                                       float* __restrict__ out,
                                       uint32_t latent_dim,
                                       uint32_t expert_hidden_dim,
                                       uint64_t w2_data_off,
                                       uint64_t w2_scale_off,
                                       const uint32_t* __restrict__ num_unique_dev) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int g = static_cast<int>(lane >> 2);
    const int t = static_cast<int>(lane & 3u);

    const uint32_t row_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = row_base + static_cast<uint32_t>(g);
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_s = (r0 < latent_dim) ? r0 : (latent_dim - 1u);
    const uint32_t r1_s = (r1 < latent_dim) ? r1 : (latent_dim - 1u);

    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint32_t n_kchunks = expert_hidden_dim >> 7;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = unique_slots[u_idx];
    const uint4* w_r0 = reinterpret_cast<const uint4*>(
        slot + w2_data_off + static_cast<size_t>(r0_s) * (expert_hidden_dim >> 1));
    const uint4* w_r1 = reinterpret_cast<const uint4*>(
        slot + w2_data_off + static_cast<size_t>(r1_s) * (expert_hidden_dim >> 1));
    const uint32_t* s_r0 = reinterpret_cast<const uint32_t*>(
        slot + w2_scale_off + static_cast<size_t>(r0_s) * num_groups);
    const uint32_t* s_r1 = reinterpret_cast<const uint32_t*>(
        slot + w2_scale_off + static_cast<size_t>(r1_s) * num_groups);

    __shared__ uint32_t s_tok[32];
    __shared__ float s_w[32];

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid];
        }
        __syncthreads();

        const uint8_t* hg[4];
        const uint32_t* hsg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + static_cast<uint32_t>(g);
            hg[s] = (tg < tc) ? (inter_fp8 + static_cast<size_t>(off + t0 + tg) * expert_hidden_dim) : nullptr;
            hsg[s] = (tg < tc) ? reinterpret_cast<const uint32_t*>(
                                     inter_ue8m0 + static_cast<size_t>(off + t0 + tg) * num_groups)
                               : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll 1
        for (uint32_t kc = 0u; kc < n_kchunks; ++kc) {
            const uint4 q0 = l2::ld_stream<l2::Evict::first>(w_r0 + kc * 4u + static_cast<uint32_t>(t), pol);
            const uint4 q1 = l2::ld_stream<l2::Evict::first>(w_r1 + kc * 4u + static_cast<uint32_t>(t), pol);
            const uint32_t sfa = (t == 0) ? __ldg(s_r0 + kc) : ((t == 1) ? __ldg(s_r1 + kc) : 0x7f7f7f7fu);
            uint32_t sfb[4];
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                sfb[s] = (hsg[s] && t == 0) ? __ldg(hsg[s] + kc) : 0x7f7f7f7fu;
            }

            auto step_kk = [&](auto kk_tag) {
                constexpr int KK = decltype(kk_tag)::value;
                uint32_t a0, a1, a2, a3;
                extract_w4a8_a_frags(q0, q1, g, t, KK, a0, a1, a2, a3);
                const size_t h_off = static_cast<size_t>(kc) * 128u + static_cast<size_t>(KK) * 32u + static_cast<size_t>(t) * 4u;
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    if (s * 8u >= tc) break;
                    const uint32_t b0 = hg[s] ? __ldg(reinterpret_cast<const uint32_t*>(hg[s] + h_off)) : 0u;
                    const uint32_t b1 = hg[s] ? __ldg(reinterpret_cast<const uint32_t*>(hg[s] + h_off + 16u)) : 0u;
                    mma_m16n8k32_w4a8_ue8m0<KK, KK>(d[s], a0, a1, a2, a3, b0, b1, sfa, sfb[s]);
                }
            };
            step_kk(std::integral_constant<int, 0>{});
            step_kk(std::integral_constant<int, 1>{});
            step_kk(std::integral_constant<int, 2>{});
            step_kk(std::integral_constant<int, 3>{});
        }

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (s * 8u >= tc) break;
            const uint32_t col0 = s * 8u + static_cast<uint32_t>(2 * t);
            const uint32_t col1 = col0 + 1u;
            if (r0 < latent_dim) {
                if (col0 < tc) atomicAdd(out + static_cast<size_t>(s_tok[col0]) * latent_dim + r0, d[s][0] * s_w[col0]);
                if (col1 < tc) atomicAdd(out + static_cast<size_t>(s_tok[col1]) * latent_dim + r0, d[s][1] * s_w[col1]);
            }
            if (r1 < latent_dim) {
                if (col0 < tc) atomicAdd(out + static_cast<size_t>(s_tok[col0]) * latent_dim + r1, d[s][2] * s_w[col0]);
                if (col1 < tc) atomicAdd(out + static_cast<size_t>(s_tok[col1]) * latent_dim + r1, d[s][3] * s_w[col1]);
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok; (void) pair_w;
    (void) inter_fp8; (void) inter_ue8m0; (void) out;
    (void) latent_dim; (void) expert_hidden_dim;
    (void) w2_data_off; (void) w2_scale_off; (void) num_unique_dev;
    __trap();
#endif
}

inline bool check_cuda(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + ": " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

inline bool should_use_w4a8(MxFp4Path path, uint32_t latent_dim, uint32_t expert_hidden_dim, std::string& err) {
    const bool aligned128 = ((latent_dim & 127u) == 0u) && ((expert_hidden_dim & 127u) == 0u);
    if (path == MxFp4Path::PortableW4A16) return false;
    const bool hw_ok = mxfp4_w4a8_supported();
    if (path == MxFp4Path::BlackwellW4A8) {
        if (!hw_ok) {
            err = "MxFp4Path::BlackwellW4A8 requested on non-sm_120a GPU";
            return false;
        }
        if (!aligned128) {
            err = "MxFp4Path::BlackwellW4A8 requires latent_dim and expert_hidden_dim multiples of 128";
            return false;
        }
        return true;
    }
    return hw_ok && aligned128;
}

}  // namespace

bool mxfp4_w4a8_supported() {
    if (query_device_cc() < 120) return false;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, mxfp4_w1_act_decode_w4a8_kernel) != cudaSuccess) {
        return false;
    }
    // Ensure device code was actually compiled with sm_120+ W4A8 PTX (not JIT-upgraded from sm_89 fallback).
    return attr.ptxVersion >= 120 && attr.binaryVersion >= 120;
}

bool mxfp4_quantize_act_f32_to_mxfp8(const float* src_f32_dev,
                                     uint8_t* dst_fp8_dev,
                                     uint8_t* dst_ue8m0_dev,
                                     uint32_t n_rows,
                                     uint32_t cols,
                                     void* stream,
                                     std::string& err) {
    if (n_rows == 0u) return true;
    if ((cols & 31u) != 0u || cols == 0u) {
        err = "mxfp4_quantize_act_f32_to_mxfp8 requires cols > 0 and cols % 32 == 0";
        return false;
    }
    const uint32_t num_groups = cols >> 5;
    const dim3 grid(n_rows, (num_groups + 3u) >> 2);
    quantize_act_f32_to_mxfp8_kernel<<<grid, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        src_f32_dev, dst_fp8_dev, dst_ue8m0_dev, n_rows, cols);
    return check_cuda("quantize_act_f32_to_mxfp8_kernel", err);
}

uint64_t mxfp4_decode_scratch_bytes(uint32_t topk, uint32_t latent_dim, uint32_t expert_hidden_dim) {
    const uint64_t inter_f32 = align256(static_cast<uint64_t>(topk) * expert_hidden_dim * sizeof(float));
    const uint64_t partial_f32 = align256(static_cast<uint64_t>(topk) * latent_dim * sizeof(float));
    const uint64_t x_fp8 = align256(static_cast<uint64_t>(latent_dim));
    const uint64_t x_sc = align256(static_cast<uint64_t>(latent_dim >> 5));
    const uint64_t inter_fp8 = align256(static_cast<uint64_t>(topk) * expert_hidden_dim);
    const uint64_t inter_sc = align256(static_cast<uint64_t>(topk) * (expert_hidden_dim >> 5));
    return inter_f32 + partial_f32 + x_fp8 + x_sc + inter_fp8 + inter_sc;
}

uint64_t mxfp4_grouped_scratch_bytes(uint32_t batch,
                                     uint32_t total_pairs,
                                     uint32_t latent_dim,
                                     uint32_t expert_hidden_dim) {
    const uint64_t inter_f32 = align256(static_cast<uint64_t>(total_pairs) * expert_hidden_dim * sizeof(float));
    const uint64_t x_fp8 = align256(static_cast<uint64_t>(batch) * latent_dim);
    const uint64_t x_sc = align256(static_cast<uint64_t>(batch) * (latent_dim >> 5));
    const uint64_t inter_fp8 = align256(static_cast<uint64_t>(total_pairs) * expert_hidden_dim);
    const uint64_t inter_sc = align256(static_cast<uint64_t>(total_pairs) * (expert_hidden_dim >> 5));
    return inter_f32 + x_fp8 + x_sc + inter_fp8 + inter_sc;
}

bool mxfp4_experts_topk_decode(const uint8_t* const* slot_ptrs_dev,
                               const float* weights_dev,
                               const float* x_dev,
                               void* scratch_dev,
                               float* out_dev,
                               uint32_t topk,
                               const MxFp4ExpertLayout& layout,
                               float clamp_scale,
                               void* stream,
                               std::string& err,
                               MxFp4Path path,
                               bool zero_out) {
    if (topk == 0u) {
        if (zero_out && layout.latent_dim > 0u) {
            const cudaError_t e = cudaMemsetAsync(
                out_dev, 0, static_cast<size_t>(layout.latent_dim) * sizeof(float), static_cast<cudaStream_t>(stream));
            if (e != cudaSuccess) {
                err = std::string("mxfp4_experts_topk_decode memset: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }
    if ((layout.latent_dim & 31u) != 0u || (layout.expert_hidden_dim & 31u) != 0u ||
        layout.latent_dim == 0u || layout.expert_hidden_dim == 0u) {
        err = "mxfp4_experts_topk_decode requires latent_dim and expert_hidden_dim > 0 and % 32 == 0";
        return false;
    }
    if (!(clamp_scale > 0.0f)) {
        err = "mxfp4_experts_topk_decode requires clamp_scale > 0";
        return false;
    }

    err.clear();
    const bool use_w4a8 = should_use_w4a8(path, layout.latent_dim, layout.expert_hidden_dim, err);
    if (!err.empty()) return false;

    auto cs = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    const uint64_t inter_f32_b = align256(static_cast<uint64_t>(topk) * layout.expert_hidden_dim * sizeof(float));
    const uint64_t partial_f32_b = align256(static_cast<uint64_t>(topk) * layout.latent_dim * sizeof(float));
    auto* inter_f32 = reinterpret_cast<float*>(base);
    auto* partial_f32 = reinterpret_cast<float*>(base + inter_f32_b);
    const float inv_clamp = 1.0f / clamp_scale;

    if (use_w4a8) {
        const uint64_t x_fp8_b = align256(static_cast<uint64_t>(layout.latent_dim));
        const uint64_t x_sc_b = align256(static_cast<uint64_t>(layout.latent_dim >> 5));
        const uint64_t inter_fp8_b = align256(static_cast<uint64_t>(topk) * layout.expert_hidden_dim);
        uint8_t* x_fp8 = base + inter_f32_b + partial_f32_b;
        uint8_t* x_sc = x_fp8 + x_fp8_b;
        uint8_t* inter_fp8 = x_sc + x_sc_b;
        uint8_t* inter_sc = inter_fp8 + inter_fp8_b;

        if (!mxfp4_quantize_act_f32_to_mxfp8(x_dev, x_fp8, x_sc, 1u, layout.latent_dim, stream, err)) {
            return false;
        }
        const dim3 grid_w1((layout.expert_hidden_dim + 15u) >> 4, topk);
        mxfp4_w1_act_decode_w4a8_kernel<<<grid_w1, 128u, 0, cs>>>(
            slot_ptrs_dev, x_fp8, x_sc, inter_f32,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w1_data_off, layout.w1_scale_off,
            clamp_scale, inv_clamp);
        if (!check_cuda("mxfp4_w1_act_decode_w4a8_kernel", err)) return false;

        if (!mxfp4_quantize_act_f32_to_mxfp8(inter_f32, inter_fp8, inter_sc, topk, layout.expert_hidden_dim, stream, err)) {
            return false;
        }
        const dim3 grid_w2((layout.latent_dim + 15u) >> 4, topk);
        mxfp4_w2_partial_decode_w4a8_kernel<<<grid_w2, 128u, 0, cs>>>(
            slot_ptrs_dev, inter_fp8, inter_sc, partial_f32,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w2_data_off, layout.w2_scale_off);
        if (!check_cuda("mxfp4_w2_partial_decode_w4a8_kernel", err)) return false;
    } else {
        const dim3 grid_w1((layout.expert_hidden_dim + 7u) >> 3, topk);
        const dim3 block(32u, 8u);
        const size_t smem_x = static_cast<size_t>(layout.latent_dim) * sizeof(float);
        mxfp4_w1_act_decode_portable_kernel<<<grid_w1, block, smem_x, cs>>>(
            slot_ptrs_dev, x_dev, inter_f32,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w1_data_off, layout.w1_scale_off,
            clamp_scale, inv_clamp);
        if (!check_cuda("mxfp4_w1_act_decode_portable_kernel", err)) return false;

        const dim3 grid_w2((layout.latent_dim + 7u) >> 3, topk);
        mxfp4_w2_partial_decode_portable_kernel<<<grid_w2, block, 0, cs>>>(
            slot_ptrs_dev, inter_f32, partial_f32,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w2_data_off, layout.w2_scale_off);
        if (!check_cuda("mxfp4_w2_partial_decode_portable_kernel", err)) return false;
    }

    const uint32_t red_blocks = (layout.latent_dim + 255u) >> 8;
    if (zero_out) {
        mxfp4_reduce_topk_partials_kernel<true><<<red_blocks, 256u, 0, cs>>>(
            partial_f32, weights_dev, out_dev, topk, layout.latent_dim);
    } else {
        mxfp4_reduce_topk_partials_kernel<false><<<red_blocks, 256u, 0, cs>>>(
            partial_f32, weights_dev, out_dev, topk, layout.latent_dim);
    }
    return check_cuda("mxfp4_reduce_topk_partials_kernel", err);
}

bool mxfp4_experts_batch_grouped(const uint8_t* const* unique_slots_dev,
                                 const uint32_t* unique_off_dev,
                                 const uint32_t* unique_cnt_dev,
                                 uint32_t num_unique,
                                 const uint32_t* pair_tok_dev,
                                 const float* pair_w_dev,
                                 const float* x_dev,
                                 void* scratch_dev,
                                 float* out_dev,
                                 uint32_t batch,
                                 uint32_t total_pairs,
                                 const MxFp4ExpertLayout& layout,
                                 float clamp_scale,
                                 void* stream,
                                 std::string& err,
                                 MxFp4Path path,
                                 bool zero_out,
                                 const uint32_t* num_unique_dev) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (zero_out && batch > 0u && layout.latent_dim > 0u) {
        const cudaError_t e = cudaMemsetAsync(
            out_dev, 0, static_cast<size_t>(batch) * layout.latent_dim * sizeof(float), cs);
        if (e != cudaSuccess) {
            err = std::string("mxfp4_experts_batch_grouped memset: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (batch == 0u || num_unique == 0u || total_pairs == 0u) return true;
    if ((layout.latent_dim & 31u) != 0u || (layout.expert_hidden_dim & 31u) != 0u ||
        layout.latent_dim == 0u || layout.expert_hidden_dim == 0u) {
        err = "mxfp4_experts_batch_grouped requires latent_dim and expert_hidden_dim > 0 and % 32 == 0";
        return false;
    }
    if (!(clamp_scale > 0.0f)) {
        err = "mxfp4_experts_batch_grouped requires clamp_scale > 0";
        return false;
    }

    err.clear();
    const bool use_w4a8 = should_use_w4a8(path, layout.latent_dim, layout.expert_hidden_dim, err);
    if (!err.empty()) return false;

    auto* base = static_cast<uint8_t*>(scratch_dev);
    const uint64_t inter_f32_b = align256(static_cast<uint64_t>(total_pairs) * layout.expert_hidden_dim * sizeof(float));
    auto* inter_f32 = reinterpret_cast<float*>(base);
    const float inv_clamp = 1.0f / clamp_scale;

    if (use_w4a8) {
        const uint64_t x_fp8_b = align256(static_cast<uint64_t>(batch) * layout.latent_dim);
        const uint64_t x_sc_b = align256(static_cast<uint64_t>(batch) * (layout.latent_dim >> 5));
        const uint64_t inter_fp8_b = align256(static_cast<uint64_t>(total_pairs) * layout.expert_hidden_dim);
        uint8_t* x_fp8 = base + inter_f32_b;
        uint8_t* x_sc = x_fp8 + x_fp8_b;
        uint8_t* inter_fp8 = x_sc + x_sc_b;
        uint8_t* inter_sc = inter_fp8 + inter_fp8_b;

        if (!mxfp4_quantize_act_f32_to_mxfp8(x_dev, x_fp8, x_sc, batch, layout.latent_dim, stream, err)) {
            return false;
        }

        const bool use_wide = (batch > 8u);
        if (use_wide) {
            const dim3 grid_w1((layout.expert_hidden_dim + 63u) >> 6, num_unique);
            mxfp4_grouped_w1_act_w4a8_n32_kernel<<<grid_w1, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_fp8, x_sc, inter_f32,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w1_data_off, layout.w1_scale_off,
                clamp_scale, inv_clamp, num_unique_dev);
            if (!check_cuda("mxfp4_grouped_w1_act_w4a8_n32_kernel", err)) return false;

            if (!mxfp4_quantize_act_f32_to_mxfp8(
                    inter_f32, inter_fp8, inter_sc, total_pairs, layout.expert_hidden_dim, stream, err)) {
                return false;
            }

            const dim3 grid_w2((layout.latent_dim + 63u) >> 6, num_unique);
            mxfp4_grouped_w2_accum_w4a8_n32_kernel<<<grid_w2, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                inter_fp8, inter_sc, out_dev,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w2_data_off, layout.w2_scale_off, num_unique_dev);
            return check_cuda("mxfp4_grouped_w2_accum_w4a8_n32_kernel", err);
        } else {
            const dim3 grid_w1((layout.expert_hidden_dim + 15u) >> 4, num_unique);
            mxfp4_grouped_w1_act_w4a8_n8_kernel<<<grid_w1, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_fp8, x_sc, inter_f32,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w1_data_off, layout.w1_scale_off,
                clamp_scale, inv_clamp, num_unique_dev);
            if (!check_cuda("mxfp4_grouped_w1_act_w4a8_n8_kernel", err)) return false;

            if (!mxfp4_quantize_act_f32_to_mxfp8(
                    inter_f32, inter_fp8, inter_sc, total_pairs, layout.expert_hidden_dim, stream, err)) {
                return false;
            }

            const dim3 grid_w2((layout.latent_dim + 15u) >> 4, num_unique);
            mxfp4_grouped_w2_accum_w4a8_n8_kernel<<<grid_w2, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                inter_fp8, inter_sc, out_dev,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w2_data_off, layout.w2_scale_off, num_unique_dev);
            return check_cuda("mxfp4_grouped_w2_accum_w4a8_n8_kernel", err);
        }
    }

    const dim3 block(32u, 8u);
    const dim3 grid_w1((layout.expert_hidden_dim + 7u) >> 3, num_unique);
    mxfp4_grouped_w1_act_portable_kernel<<<grid_w1, block, 0, cs>>>(
        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
        x_dev, inter_f32,
        layout.latent_dim, layout.expert_hidden_dim,
        layout.w1_data_off, layout.w1_scale_off,
        clamp_scale, inv_clamp, num_unique_dev);
    if (!check_cuda("mxfp4_grouped_w1_act_portable_kernel", err)) return false;

    const dim3 grid_w2((layout.latent_dim + 7u) >> 3, num_unique);
    mxfp4_grouped_w2_accum_portable_kernel<<<grid_w2, block, 0, cs>>>(
        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
        inter_f32, out_dev,
        layout.latent_dim, layout.expert_hidden_dim,
        layout.w2_data_off, layout.w2_scale_off, num_unique_dev);
    return check_cuda("mxfp4_grouped_w2_accum_portable_kernel", err);
}

}  // namespace extensa::ops
