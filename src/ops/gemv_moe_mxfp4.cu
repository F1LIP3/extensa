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
#include <cstdlib>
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

__device__ __forceinline__ uint8_t mxfp8_ue8m0_from_amax(float amax) {
    if (!(amax > 0.0f)) return 127u;
    const float raw_s = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(raw_s);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t e = exp + (((mant != 0u) && ((exp != 0u) || (mant > 0x400000u))) ? 1u : 0u);
    if (e == 0u) e = 1u;
    if (e > 254u) e = 254u;
    return static_cast<uint8_t>(e);
}

__device__ __forceinline__ uint8_t mxfp8_quantize_elem(float v, uint8_t e_byte, float inv_scale) {
    float scaled;
    if (e_byte == 254u) {
        // Avoid subnormal flush-to-zero on 2^-127 by halving first and multiplying by 2^-126.
        scaled = (v * 0.5f) * __uint_as_float(1u << 23);
    } else {
        scaled = v * inv_scale;
    }
    return f32_to_e4m3_sat(scaled);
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

    const uint8_t e_byte = mxfp8_ue8m0_from_amax(amax);
    uint8_t q_byte = 0u;
    if (amax > 0.0f) {
        const float inv_scale = (e_byte == 254u)
                                    ? 0.0f
                                    : __uint_as_float((254u - static_cast<uint32_t>(e_byte)) << 23);
        q_byte = mxfp8_quantize_elem(v, e_byte, inv_scale);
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

// Exact 64-bit signed fixed-point (scale 2^26) accumulation when det_acc != nullptr so grouped
// MoE prefill produces bit-identical results across runs regardless of CTA scheduling order.
// Non-finite or oversized (|v| >= 2^20) values fall back to float atomicAdd on out so NaN/Inf propagate.
__device__ __forceinline__ void mxfp4_out_add_f32(float* out, uint64_t* det_acc, size_t idx, float v) {
    if (det_acc != nullptr && fabsf(v) < 0x1p20f) {
        const long long q = __float2ll_rn(v * 0x1p26f);
        atomicAdd(reinterpret_cast<unsigned long long*>(det_acc + idx),
                  static_cast<unsigned long long>(q));
        return;
    }
    atomicAdd(out + idx, v);
}

__global__ void mxfp4_det_acc_finalize_f32_kernel(const uint64_t* __restrict__ det_acc,
                                                  float* __restrict__ out,
                                                  size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int64_t q = static_cast<int64_t>(det_acc[i]);
        out[i] += static_cast<float>(static_cast<double>(q) * 0x1p-26);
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
                                       const uint32_t* __restrict__ num_unique_dev,
                                       uint64_t* __restrict__ det_acc) {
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
                    mxfp4_out_add_f32(out, det_acc, static_cast<size_t>(s_tok[ti]) * latent_dim + row, v * s_w[ti]);
                }
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// =============================================================================
// Path A2: sm_80+ 2xFP16 Paired-Activation W4A16 Tensor-Core Grouped MoE
//   - Preserves ~21-bit IEEE precision (rel_l2 < 1e-5 vs FP64 gold, identical to
//     PortableW4A16 & decode F16Tc) while running 6-10x faster via mma.m16n8k16.
//   - Zero extra scratch bytes: stores intermediate activations as planar 2xFP16
//     pairs [total_pairs * 2, expert_hidden_dim] == exact inter_f32 buffer size!
//   - Full det_acc fixed-point determinism support; falls back to portable SIMT
//     on < sm_80 or dims not divisible by 64.
// =============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint32_t mxfp4_smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mxfp4_cp_async_cg_16(void* smem_dst, const void* gmem_src, int src_bytes) {
    const uint32_t dst_addr = mxfp4_smem_u32addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void mxfp4_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void mxfp4_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void mxfp4_out_add_f32x2(float* out, uint64_t* det_acc, size_t idx, float v0, float v1) {
    if (det_acc != nullptr) {
        mxfp4_out_add_f32(out, det_acc, idx, v0);
        mxfp4_out_add_f32(out, det_acc, idx + 1u, v1);
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
                 :: "l"(out + idx), "f"(v0), "f"(v1) : "memory");
#else
    atomicAdd(out + idx, v0);
    atomicAdd(out + idx + 1u, v1);
#endif
}

__device__ __forceinline__ void mxfp4_mma_m16n8k16_f16_sm80(float (&d)[4],
                                                            uint32_t a0, uint32_t a1,
                                                            uint32_t a2, uint32_t a3,
                                                            uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t mxfp4_e2m1x2_to_f16x2_u32(uint8_t byte) {
    const __half2_raw h2 = fp4x2_e2m1_to_halfraw2(byte);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void mxfp4_f32_to_f16_pair_u16(float v, uint16_t& hi_out, uint16_t& lo_out) {
    const float vc = fminf(fmaxf(v, -65504.0f), 65504.0f);
    const __half hh = __float2half_rn(vc);
    const float rem = (vc - __half2float(hh)) * 1024.0f;
    const __half hl = __float2half_rn(fminf(fmaxf(rem, -65504.0f), 65504.0f));
    hi_out = *reinterpret_cast<const uint16_t*>(&hh);
    lo_out = *reinterpret_cast<const uint16_t*>(&hl);
}

// Cooperatively load X[s_tok[0..tc-1]][k_base .. k_base+63] and convert to paired 2xFP16
// (hi, lo * 1024) in 16B XOR-swizzled SMEM s_x_stage[kBN][8] (0% bank conflicts).
template <int kTok, int BLOCK_THREADS>
__device__ __forceinline__ void mxfp4_load_x_f32_pair_stage_u4(const float* __restrict__ x,
                                                               const uint32_t* __restrict__ s_tok,
                                                               uint32_t cols,
                                                               uint32_t tc,
                                                               uint32_t k_base,
                                                               uint4 (&s_x_stage)[kTok * 2][8],
                                                               uint32_t tid) {
    constexpr uint32_t kTotalV4 = static_cast<uint32_t>(kTok) * 16u;
#pragma unroll 1
    for (uint32_t idx = tid; idx < kTotalV4; idx += static_cast<uint32_t>(BLOCK_THREADS)) {
        const uint32_t t = idx >> 4;
        const uint32_t k4 = idx & 15u;
        const uint32_t q = k4 >> 1;
        const uint32_t half_q = k4 & 1u;
        const uint32_t b_hi = t << 1;
        const uint32_t b_lo = b_hi | 1u;
        uint2 packed_hi = make_uint2(0u, 0u);
        uint2 packed_lo = make_uint2(0u, 0u);
        if (t < tc) {
            const float4 fv = __ldg(reinterpret_cast<const float4*>(
                x + static_cast<size_t>(s_tok[t]) * cols + k_base + (k4 << 2)));
            auto cl = [](float f) -> float { return fminf(fmaxf(f, -65504.0f), 65504.0f); };
            const float x0 = cl(fv.x), x1 = cl(fv.y), x2 = cl(fv.z), x3 = cl(fv.w);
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
        reinterpret_cast<uint2*>(&s_x_stage[b_hi][q ^ (b_hi & 7u)])[half_q] = packed_hi;
        reinterpret_cast<uint2*>(&s_x_stage[b_lo][q ^ (b_lo & 7u)])[half_q] = packed_lo;
    }
}

// Async cp.async.cg 16B load of pre-split planar 2xFP16 inter_pair into XOR-swizzled s_x_stage[kBN][8].
template <int kTok, int BLOCK_THREADS>
__device__ __forceinline__ void mxfp4_load_inter_pair_stage_async(const uint16_t* __restrict__ inter_pair,
                                                                  uint32_t pair_base,
                                                                  uint32_t cols,
                                                                  uint32_t tc,
                                                                  uint32_t k_base,
                                                                  uint4 (&s_x_stage)[kTok * 2][8],
                                                                  uint32_t tid) {
    constexpr uint32_t kBN = static_cast<uint32_t>(kTok * 2);
    constexpr uint32_t kTotalU4 = kBN * 8u;
    const uint32_t active_rows = tc << 1;
#pragma unroll 1
    for (uint32_t idx = tid; idx < kTotalU4; idx += static_cast<uint32_t>(BLOCK_THREADS)) {
        const uint32_t b = idx >> 3;
        const uint32_t q = idx & 7u;
        const bool ok = (b < active_rows);
        const uint16_t* src = inter_pair
            + static_cast<size_t>(pair_base * 2u + (ok ? b : 0u)) * cols + k_base + (q << 3);
        mxfp4_cp_async_cg_16(&s_x_stage[b][q ^ (b & 7u)], src, ok ? 16 : 0);
    }
}

// Unpack one 32-element MXFP4 group (2 x k16 chunks) for one m16 tile into FP16x2 A fragments.
__device__ __forceinline__ void mxfp4_unpack_group32_a_f16(uint2 q0_src,
                                                           uint2 q1_src,
                                                           uint32_t g,
                                                           uint32_t c,
                                                           uint32_t grp_in_64,
                                                           uint32_t& a0_0, uint32_t& a1_0,
                                                           uint32_t& a2_0, uint32_t& a3_0,
                                                           uint32_t& a0_1, uint32_t& a1_1,
                                                           uint32_t& a2_1, uint32_t& a3_1) {
    const uint32_t lane_c0 = (g << 2) | (grp_in_64 << 1);
    const uint32_t lane_c1 = lane_c0 | 1u;
    const uint32_t sh = c << 3;

    const uint32_t w0_0x = __shfl_sync(0xffffffffu, q0_src.x, lane_c0);
    const uint32_t w0_0y = __shfl_sync(0xffffffffu, q0_src.y, lane_c0);
    const uint32_t w1_0x = __shfl_sync(0xffffffffu, q1_src.x, lane_c0);
    const uint32_t w1_0y = __shfl_sync(0xffffffffu, q1_src.y, lane_c0);

    a0_0 = mxfp4_e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w0_0x >> sh) & 0xFFu));
    a1_0 = mxfp4_e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w1_0x >> sh) & 0xFFu));
    a2_0 = mxfp4_e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w0_0y >> sh) & 0xFFu));
    a3_0 = mxfp4_e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w1_0y >> sh) & 0xFFu));

    const uint32_t w0_1x = __shfl_sync(0xffffffffu, q0_src.x, lane_c1);
    const uint32_t w0_1y = __shfl_sync(0xffffffffu, q0_src.y, lane_c1);
    const uint32_t w1_1x = __shfl_sync(0xffffffffu, q1_src.x, lane_c1);
    const uint32_t w1_1y = __shfl_sync(0xffffffffu, q1_src.y, lane_c1);

    a0_1 = mxfp4_e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w0_1x >> sh) & 0xFFu));
    a1_1 = mxfp4_e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w1_1x >> sh) & 0xFFu));
    a2_1 = mxfp4_e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w0_1y >> sh) & 0xFFu));
    a3_1 = mxfp4_e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w1_1y >> sh) & 0xFFu));
}

// Contract ONE 32-element MXFP4 group against N_TILES for 1 m16 tile per warp.
template <int N_TILES, int kBN>
__device__ __forceinline__ void mxfp4_group32_f16tc_mma_1m(float (&d)[N_TILES][4],
                                                           uint2 q0_src,
                                                           uint2 q1_src,
                                                           uint32_t g,
                                                           uint32_t c,
                                                           uint32_t grp_in_64,
                                                           float sc0,
                                                           float sc1,
                                                           uint32_t base_bn,
                                                           uint32_t local_tc,
                                                           const uint4 (&s_x_stage)[kBN][8]) {
    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
    mxfp4_unpack_group32_a_f16(q0_src, q1_src, g, c, grp_in_64,
                               a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1);
    const uint32_t q0_idx = (grp_in_64 * 4u + 0u) ^ g;
    const uint32_t q1_idx = (grp_in_64 * 4u + 1u) ^ g;
    const uint32_t q2_idx = (grp_in_64 * 4u + 2u) ^ g;
    const uint32_t q3_idx = (grp_in_64 * 4u + 3u) ^ g;

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        if (static_cast<uint32_t>(nt) * 4u >= local_tc) break;
        const uint32_t row_b = base_bn + static_cast<uint32_t>(nt) * 8u + g;
        float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&s_x_stage[row_b][q0_idx])[c];
            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&s_x_stage[row_b][q1_idx])[c];
            mxfp4_mma_m16n8k16_f16_sm80(t, a0_0, a1_0, a2_0, a3_0, b0, b1);
        }
        {
            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&s_x_stage[row_b][q2_idx])[c];
            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&s_x_stage[row_b][q3_idx])[c];
            mxfp4_mma_m16n8k16_f16_sm80(t, a0_1, a1_1, a2_1, a3_1, b0, b1);
        }
        d[nt][0] = fmaf(t[0], sc0, d[nt][0]);
        d[nt][1] = fmaf(t[1], sc0, d[nt][1]);
        d[nt][2] = fmaf(t[2], sc1, d[nt][2]);
        d[nt][3] = fmaf(t[3], sc1, d[nt][3]);
    }
}

#endif  // __CUDA_ARCH__ >= 800

// Grouped W1 + Clamped ReLU^2 -> planar 2xFP16 inter_pair[total_pairs * 2, expert_hidden_dim].
// Small/medium batch tier: Grid (ceil(I / 64), num_unique), Block 128 (4 warps x 16 rows).
template <int N_TILES>
__global__ void __launch_bounds__(128, 4)
mxfp4_grouped_w1_act_f16tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                  const uint32_t* __restrict__ unique_off,
                                  const uint32_t* __restrict__ unique_cnt,
                                  const uint32_t* __restrict__ pair_tok,
                                  const float* __restrict__ x,
                                  uint16_t* __restrict__ inter_pair,
                                  uint32_t latent_dim,
                                  uint32_t expert_hidden_dim,
                                  uint64_t w1_data_off,
                                  uint64_t w1_scale_off,
                                  float clamp_scale,
                                  float inv_clamp_scale,
                                  const uint32_t* __restrict__ num_unique_dev) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t off = unique_off[u_idx];

    constexpr int kTok = N_TILES * 4;
    constexpr int kBN = N_TILES * 8;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t loc_r0 = warp * 16u + g;
    const uint32_t loc_r1 = loc_r0 + 8u;
    const uint32_t r0 = m0 + loc_r0;
    const uint32_t r1 = m0 + loc_r1;
    const uint32_t r0_s = (r0 < expert_hidden_dim) ? r0 : (expert_hidden_dim - 1u);
    const uint32_t r1_s = (r1 < expert_hidden_dim) ? r1 : (expert_hidden_dim - 1u);

    const uint32_t n_pairs = latent_dim >> 6;
    const uint32_t num_groups = latent_dim >> 5;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = unique_slots[u_idx];
    const uint32_t r0_w_base = static_cast<uint32_t>(w1_data_off) + r0_s * (latent_dim >> 1) + (c << 3);
    const uint32_t r1_w_base = static_cast<uint32_t>(w1_data_off) + r1_s * (latent_dim >> 1) + (c << 3);
    const uint32_t r0_s_base = static_cast<uint32_t>(w1_scale_off) + r0_s * num_groups;
    const uint32_t r1_s_base = static_cast<uint32_t>(w1_scale_off) + r1_s * num_groups;

    struct EpiW1 {
        alignas(16) uint16_t hi[kTok][72];
        alignas(16) uint16_t lo[kTok][72];
    };
    __shared__ union {
        uint4 s_x[2][kBN][8];
        EpiW1 epi;
    } smem;
    __shared__ uint32_t s_tok[kTok];

    for (uint32_t t0 = 0u; t0 < cnt; t0 += static_cast<uint32_t>(kTok)) {
        const uint32_t tc = (cnt - t0 < static_cast<uint32_t>(kTok)) ? (cnt - t0) : static_cast<uint32_t>(kTok);
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        float d[N_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            d[nt][0] = 0.0f; d[nt][1] = 0.0f; d[nt][2] = 0.0f; d[nt][3] = 0.0f;
        }

        mxfp4_load_x_f32_pair_stage_u4<kTok, 128>(x, s_tok, latent_dim, tc, 0u, smem.s_x[0], tid);
        __syncthreads();

#pragma unroll 1
        for (uint32_t kp = 0u; kp < n_pairs; ++kp) {
            const uint32_t cur = kp & 1u;
            const uint32_t nxt = cur ^ 1u;
            const uint32_t kp32 = kp << 5;
            const uint2 q0 = l2::ld_stream_u2<l2::Evict::first>(slot + (r0_w_base + kp32), pol);
            const uint2 q1 = l2::ld_stream_u2<l2::Evict::first>(slot + (r1_w_base + kp32), pol);
            const uint16_t sc0_pair = __ldg(reinterpret_cast<const uint16_t*>(slot + (r0_s_base + (kp << 1))));
            const uint16_t sc1_pair = __ldg(reinterpret_cast<const uint16_t*>(slot + (r1_s_base + (kp << 1))));

            if (kp + 1u < n_pairs) {
                mxfp4_load_x_f32_pair_stage_u4<kTok, 128>(x, s_tok, latent_dim, tc, (kp + 1u) << 6, smem.s_x[nxt], tid);
            }

            const float sc0_a = mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sc0_pair & 0xFFu));
            const float sc1_a = mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sc1_pair & 0xFFu));
            const float sc0_b = mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sc0_pair >> 8));
            const float sc1_b = mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sc1_pair >> 8));

            mxfp4_group32_f16tc_mma_1m<N_TILES, kBN>(d, q0, q1, g, c, 0u, sc0_a, sc1_a, 0u, tc, smem.s_x[cur]);
            mxfp4_group32_f16tc_mma_1m<N_TILES, kBN>(d, q0, q1, g, c, 1u, sc0_b, sc1_b, 0u, tc, smem.s_x[cur]);

            if (kp + 1u < n_pairs) {
                __syncthreads();
            }
        }
        __syncthreads();

        constexpr float kInv1024 = 1.0f / 1024.0f;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint32_t ti = static_cast<uint32_t>(nt) * 4u + c;
            if (ti < tc) {
                const float act0 = mxfp4_clamped_relu2_f32(
                    fmaf(d[nt][1], kInv1024, d[nt][0]), clamp_scale, inv_clamp_scale);
                const float act1 = mxfp4_clamped_relu2_f32(
                    fmaf(d[nt][3], kInv1024, d[nt][2]), clamp_scale, inv_clamp_scale);
                uint16_t h0 = 0u, l0 = 0u, h1 = 0u, l1 = 0u;
                mxfp4_f32_to_f16_pair_u16(act0, h0, l0);
                mxfp4_f32_to_f16_pair_u16(act1, h1, l1);
                smem.epi.hi[ti][loc_r0] = h0;
                smem.epi.lo[ti][loc_r0] = l0;
                smem.epi.hi[ti][loc_r1] = h1;
                smem.epi.lo[ti][loc_r1] = l1;
            }
        }
        __syncthreads();

        const uint32_t t_loc = tid >> 3;  // 0..15
        const uint32_t seg = tid & 7u;    // 0..7 -> 64 halfs = 8 x uint4
        const uint32_t col_out = m0 + seg * 8u;
        if (t_loc < tc && col_out < expert_hidden_dim) {
            const size_t p_idx = static_cast<size_t>(off + t0 + t_loc);
            *reinterpret_cast<uint4*>(inter_pair + (p_idx * 2u + 0u) * expert_hidden_dim + col_out) =
                *reinterpret_cast<const uint4*>(&smem.epi.hi[t_loc][seg * 8u]);
            *reinterpret_cast<uint4*>(inter_pair + (p_idx * 2u + 1u) * expert_hidden_dim + col_out) =
                *reinterpret_cast<const uint4*>(&smem.epi.lo[t_loc][seg * 8u]);
        }
        if (t0 + static_cast<uint32_t>(kTok) < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok;
    (void) x; (void) inter_pair; (void) latent_dim; (void) expert_hidden_dim;
    (void) w1_data_off; (void) w1_scale_off; (void) clamp_scale; (void) inv_clamp_scale;
    (void) num_unique_dev;
#endif
}

// Grouped W2 from planar 2xFP16 inter_pair + coalesced float2 weighted accumulate.
// Small/medium batch tier: Grid (ceil(L / 64), num_unique), Block 128 (4 warps x 16 rows).
template <int N_TILES>
__global__ void __launch_bounds__(128, 4)
mxfp4_grouped_w2_accum_f16tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ unique_off,
                                    const uint32_t* __restrict__ unique_cnt,
                                    const uint32_t* __restrict__ pair_tok,
                                    const float* __restrict__ pair_w,
                                    const uint16_t* __restrict__ inter_pair,
                                    float* __restrict__ out,
                                    uint32_t latent_dim,
                                    uint32_t expert_hidden_dim,
                                    uint64_t w2_data_off,
                                    uint64_t w2_scale_off,
                                    const uint32_t* __restrict__ num_unique_dev,
                                    uint64_t* __restrict__ det_acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t off = unique_off[u_idx];

    constexpr int kTok = N_TILES * 4;
    constexpr int kBN = N_TILES * 8;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t loc_r0 = warp * 16u + g;
    const uint32_t loc_r1 = loc_r0 + 8u;
    const uint32_t r0 = m0 + loc_r0;
    const uint32_t r1 = m0 + loc_r1;
    const uint32_t r0_s = (r0 < latent_dim) ? r0 : (latent_dim - 1u);
    const uint32_t r1_s = (r1 < latent_dim) ? r1 : (latent_dim - 1u);

    const uint32_t n_pairs = expert_hidden_dim >> 6;
    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = unique_slots[u_idx];
    const uint32_t r0_w_base = static_cast<uint32_t>(w2_data_off) + r0_s * (expert_hidden_dim >> 1) + (c << 3);
    const uint32_t r1_w_base = static_cast<uint32_t>(w2_data_off) + r1_s * (expert_hidden_dim >> 1) + (c << 3);
    const uint32_t r0_s_base = static_cast<uint32_t>(w2_scale_off) + r0_s * num_groups;
    const uint32_t r1_s_base = static_cast<uint32_t>(w2_scale_off) + r1_s * num_groups;

    __shared__ union {
        uint4 s_x[2][kBN][8];
        float out_tile[kTok][68];
    } smem;
    __shared__ uint32_t s_tok[kTok];
    __shared__ float s_w[kTok];

    for (uint32_t t0 = 0u; t0 < cnt; t0 += static_cast<uint32_t>(kTok)) {
        const uint32_t tc = (cnt - t0 < static_cast<uint32_t>(kTok)) ? (cnt - t0) : static_cast<uint32_t>(kTok);
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid];
        }
        __syncthreads();

        float d[N_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            d[nt][0] = 0.0f; d[nt][1] = 0.0f; d[nt][2] = 0.0f; d[nt][3] = 0.0f;
        }

        mxfp4_load_inter_pair_stage_async<kTok, 128>(inter_pair, off + t0, expert_hidden_dim, tc, 0u, smem.s_x[0], tid);
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();

#pragma unroll 1
        for (uint32_t kp = 0u; kp < n_pairs; ++kp) {
            const uint32_t cur = kp & 1u;
            const uint32_t nxt = cur ^ 1u;
            if (kp + 1u < n_pairs) {
                mxfp4_load_inter_pair_stage_async<kTok, 128>(
                    inter_pair, off + t0, expert_hidden_dim, tc, (kp + 1u) << 6, smem.s_x[nxt], tid);
                mxfp4_cp_async_commit();
            }

            const uint32_t kp32 = kp << 5;
            const uint2 q0 = l2::ld_stream_u2<l2::Evict::first>(slot + (r0_w_base + kp32), pol);
            const uint2 q1 = l2::ld_stream_u2<l2::Evict::first>(slot + (r1_w_base + kp32), pol);
            const uint16_t sc0_pair = __ldg(reinterpret_cast<const uint16_t*>(slot + (r0_s_base + (kp << 1))));
            const uint16_t sc1_pair = __ldg(reinterpret_cast<const uint16_t*>(slot + (r1_s_base + (kp << 1))));

            const float sc0_a = mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sc0_pair & 0xFFu));
            const float sc1_a = mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sc1_pair & 0xFFu));
            const float sc0_b = mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sc0_pair >> 8));
            const float sc1_b = mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sc1_pair >> 8));

            mxfp4_group32_f16tc_mma_1m<N_TILES, kBN>(d, q0, q1, g, c, 0u, sc0_a, sc1_a, 0u, tc, smem.s_x[cur]);
            mxfp4_group32_f16tc_mma_1m<N_TILES, kBN>(d, q0, q1, g, c, 1u, sc0_b, sc1_b, 0u, tc, smem.s_x[cur]);

            if (kp + 1u < n_pairs) {
                mxfp4_cp_async_wait<0>();
                __syncthreads();
            }
        }
        __syncthreads();

        constexpr float kInv1024 = 1.0f / 1024.0f;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint32_t ti = static_cast<uint32_t>(nt) * 4u + c;
            if (ti < tc) {
                const float wt = s_w[ti];
                smem.out_tile[ti][loc_r0] = fmaf(d[nt][1], kInv1024, d[nt][0]) * wt;
                smem.out_tile[ti][loc_r1] = fmaf(d[nt][3], kInv1024, d[nt][2]) * wt;
            }
        }
        __syncthreads();

        const uint32_t r2_off = (tid & 31u) * 2u;  // 0, 2, ..., 62
        const uint32_t t_lane = tid >> 5;          // 0..3
        const uint32_t row_out = m0 + r2_off;
        if (row_out < latent_dim) {
            for (uint32_t lt = t_lane; lt < tc; lt += 4u) {
                const float2 v = *reinterpret_cast<const float2*>(&smem.out_tile[lt][r2_off]);
                mxfp4_out_add_f32x2(out, det_acc, static_cast<size_t>(s_tok[lt]) * latent_dim + row_out, v.x, v.y);
            }
        }
        if (t0 + static_cast<uint32_t>(kTok) < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok;
    (void) pair_w; (void) inter_pair; (void) out; (void) latent_dim; (void) expert_hidden_dim;
    (void) w2_data_off; (void) w2_scale_off; (void) num_unique_dev; (void) det_acc;
#endif
}

// High-throughput bulk W1 + Clamped ReLU^2 -> planar 2xFP16 (BM=128, BT=64, 256 threads = 4M x 2N).
// 32M x 32T per warp (2x SMEM reuse per B load, 2x fewer X conversions, coalesced uint4 SMEM epilogue).
// Grid: (ceil(I / 128), z_split, num_unique), Block: 256.
__global__ void __launch_bounds__(256, 2)
mxfp4_grouped_w1_act_f16tc_bm128_n64_kernel(const uint8_t* const* __restrict__ unique_slots,
                                            const uint32_t* __restrict__ unique_off,
                                            const uint32_t* __restrict__ unique_cnt,
                                            const uint32_t* __restrict__ pair_tok,
                                            const float* __restrict__ x,
                                            uint16_t* __restrict__ inter_pair,
                                            uint32_t latent_dim,
                                            uint32_t expert_hidden_dim,
                                            uint64_t w1_data_off,
                                            uint64_t w1_scale_off,
                                            float clamp_scale,
                                            float inv_clamp_scale,
                                            const uint32_t* __restrict__ num_unique_dev) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t u_idx = blockIdx.z;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t bz = blockIdx.y;
    if (bz * 64u >= cnt) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t w_m = warp >> 1;    // 0..3 -> 32 rows/warp
    const uint32_t w_n = warp & 1u;    // 0..1 -> 32 tokens/warp

    const uint32_t m0 = blockIdx.x * 128u;
    const uint32_t loc_m0_r0 = w_m * 32u + g;
    const uint32_t loc_m0_r1 = loc_m0_r0 + 8u;
    const uint32_t loc_m1_r0 = loc_m0_r0 + 16u;
    const uint32_t loc_m1_r1 = loc_m1_r0 + 8u;

    const bool warp_m_ok = (m0 + w_m * 32u < expert_hidden_dim);
    const uint32_t n_pairs = latent_dim >> 6;
    const uint32_t num_groups = latent_dim >> 5;
    const uint32_t row_bytes = latent_dim >> 1;
    const uint32_t w_stride8 = row_bytes << 3;
    const uint32_t s_stride8 = num_groups << 3;

    const uint8_t* slot = unique_slots[u_idx];
    const uint8_t* w00_ptr = slot + w1_data_off
        + static_cast<size_t>(warp_m_ok ? (m0 + loc_m0_r0) : 0u) * row_bytes + (c << 3);
    const uint8_t* s00_ptr = slot + w1_scale_off
        + static_cast<size_t>(warp_m_ok ? (m0 + loc_m0_r0) : 0u) * num_groups;

    struct EpiW1 {
        alignas(16) uint16_t hi[32][136];
        alignas(16) uint16_t lo[32][136];
    };
    __shared__ union {
        uint4 s_x[2][128][8];  // 32,768 B
        EpiW1 epi;             // 17,408 B
    } smem;
    __shared__ uint32_t s_tok[64];

    const uint32_t n_step = gridDim.y * 64u;
    const uint32_t base_t = w_n * 32u;
    const uint32_t base_bn = w_n * 64u;

    for (uint32_t t0 = bz * 64u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 64u) ? (cnt - t0) : 64u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint32_t local_tc = (tc > base_t) ? ((tc - base_t < 32u) ? (tc - base_t) : 32u) : 0u;
        const bool warp_active = warp_m_ok && (local_tc > 0u);
        float d[2][8][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                d[m][nt][0] = 0.0f; d[m][nt][1] = 0.0f; d[m][nt][2] = 0.0f; d[m][nt][3] = 0.0f;
            }
        }

        mxfp4_load_x_f32_pair_stage_u4<64, 256>(x, s_tok, latent_dim, tc, 0u, smem.s_x[0], tid);
        __syncthreads();

#pragma unroll 1
        for (uint32_t kp = 0u; kp < n_pairs; ++kp) {
            const uint32_t cur = kp & 1u;
            const uint32_t nxt = cur ^ 1u;
            if (kp + 1u < n_pairs) {
                mxfp4_load_x_f32_pair_stage_u4<64, 256>(x, s_tok, latent_dim, tc, (kp + 1u) << 6, smem.s_x[nxt], tid);
            }

            if (warp_active) {
                const uint8_t* wk = w00_ptr + (kp << 5);
                const uint8_t* sk = s00_ptr + (kp << 1);
                {
                    const uint2 q0_m0 = __ldg(reinterpret_cast<const uint2*>(wk));
                    const uint2 q1_m0 = __ldg(reinterpret_cast<const uint2*>(wk + w_stride8));
                    const uint16_t sp00 = __ldg(reinterpret_cast<const uint16_t*>(sk));
                    const uint16_t sp01 = __ldg(reinterpret_cast<const uint16_t*>(sk + s_stride8));
                    mxfp4_group32_f16tc_mma_1m<8, 128>(
                        d[0], q0_m0, q1_m0, g, c, 0u,
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp00 & 0xFFu)),
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp01 & 0xFFu)),
                        base_bn, local_tc, smem.s_x[cur]);
                    mxfp4_group32_f16tc_mma_1m<8, 128>(
                        d[0], q0_m0, q1_m0, g, c, 1u,
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp00 >> 8)),
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp01 >> 8)),
                        base_bn, local_tc, smem.s_x[cur]);
                }
                {
                    const uint2 q0_m1 = __ldg(reinterpret_cast<const uint2*>(wk + w_stride8 * 2u));
                    const uint2 q1_m1 = __ldg(reinterpret_cast<const uint2*>(wk + w_stride8 * 3u));
                    const uint16_t sp10 = __ldg(reinterpret_cast<const uint16_t*>(sk + s_stride8 * 2u));
                    const uint16_t sp11 = __ldg(reinterpret_cast<const uint16_t*>(sk + s_stride8 * 3u));
                    mxfp4_group32_f16tc_mma_1m<8, 128>(
                        d[1], q0_m1, q1_m1, g, c, 0u,
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp10 & 0xFFu)),
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp11 & 0xFFu)),
                        base_bn, local_tc, smem.s_x[cur]);
                    mxfp4_group32_f16tc_mma_1m<8, 128>(
                        d[1], q0_m1, q1_m1, g, c, 1u,
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp10 >> 8)),
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp11 >> 8)),
                        base_bn, local_tc, smem.s_x[cur]);
                }
            }

            if (kp + 1u < n_pairs) {
                __syncthreads();
            }
        }
        __syncthreads();

        constexpr float kInv1024 = 1.0f / 1024.0f;
        const uint32_t t_loc = tid >> 4;   // 0..15
        const uint32_t seg = tid & 15u;    // 0..15 -> 128 halfs = 16 x uint4
        const uint32_t col_out = m0 + seg * 8u;
        const bool col_ok = (col_out < expert_hidden_dim);

#pragma unroll 1
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t h_off = half * 32u;
            if (h_off >= tc) break;
            const uint32_t h_tc = (tc - h_off < 32u) ? (tc - h_off) : 32u;
            if (warp_m_ok && w_n == half) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t ti = static_cast<uint32_t>(nt) * 4u + c;
                    if (ti < h_tc) {
                        uint16_t h, l;
                        mxfp4_f32_to_f16_pair_u16(
                            mxfp4_clamped_relu2_f32(fmaf(d[0][nt][1], kInv1024, d[0][nt][0]), clamp_scale, inv_clamp_scale), h, l);
                        smem.epi.hi[ti][loc_m0_r0] = h; smem.epi.lo[ti][loc_m0_r0] = l;
                        mxfp4_f32_to_f16_pair_u16(
                            mxfp4_clamped_relu2_f32(fmaf(d[0][nt][3], kInv1024, d[0][nt][2]), clamp_scale, inv_clamp_scale), h, l);
                        smem.epi.hi[ti][loc_m0_r1] = h; smem.epi.lo[ti][loc_m0_r1] = l;
                        mxfp4_f32_to_f16_pair_u16(
                            mxfp4_clamped_relu2_f32(fmaf(d[1][nt][1], kInv1024, d[1][nt][0]), clamp_scale, inv_clamp_scale), h, l);
                        smem.epi.hi[ti][loc_m1_r0] = h; smem.epi.lo[ti][loc_m1_r0] = l;
                        mxfp4_f32_to_f16_pair_u16(
                            mxfp4_clamped_relu2_f32(fmaf(d[1][nt][3], kInv1024, d[1][nt][2]), clamp_scale, inv_clamp_scale), h, l);
                        smem.epi.hi[ti][loc_m1_r1] = h; smem.epi.lo[ti][loc_m1_r1] = l;
                    }
                }
            }
            __syncthreads();
            if (col_ok) {
                for (uint32_t lt = t_loc; lt < h_tc; lt += 16u) {
                    const size_t p_idx = static_cast<size_t>(off + t0 + h_off + lt);
                    *reinterpret_cast<uint4*>(inter_pair + (p_idx * 2u + 0u) * expert_hidden_dim + col_out) =
                        *reinterpret_cast<const uint4*>(&smem.epi.hi[lt][seg * 8u]);
                    *reinterpret_cast<uint4*>(inter_pair + (p_idx * 2u + 1u) * expert_hidden_dim + col_out) =
                        *reinterpret_cast<const uint4*>(&smem.epi.lo[lt][seg * 8u]);
                }
            }
            if ((h_off + 32u < tc) || (t0 + n_step < cnt)) {
                __syncthreads();
            }
        }
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok;
    (void) x; (void) inter_pair; (void) latent_dim; (void) expert_hidden_dim;
    (void) w1_data_off; (void) w1_scale_off; (void) clamp_scale; (void) inv_clamp_scale;
    (void) num_unique_dev;
#endif
}

// High-throughput bulk W2 from planar 2xFP16 inter_pair + coalesced float2 weighted accumulate.
// BM=128, BT=64, 256 threads = 4M x 2N, cp.async.cg 16B double-buffered inter_pair pipeline.
// Grid: (ceil(L / 128), z_split, num_unique), Block: 256.
__global__ void __launch_bounds__(256, 2)
mxfp4_grouped_w2_accum_f16tc_bm128_n64_kernel(const uint8_t* const* __restrict__ unique_slots,
                                              const uint32_t* __restrict__ unique_off,
                                              const uint32_t* __restrict__ unique_cnt,
                                              const uint32_t* __restrict__ pair_tok,
                                              const float* __restrict__ pair_w,
                                              const uint16_t* __restrict__ inter_pair,
                                              float* __restrict__ out,
                                              uint32_t latent_dim,
                                              uint32_t expert_hidden_dim,
                                              uint64_t w2_data_off,
                                              uint64_t w2_scale_off,
                                              const uint32_t* __restrict__ num_unique_dev,
                                              uint64_t* __restrict__ det_acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t u_idx = blockIdx.z;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t bz = blockIdx.y;
    if (bz * 64u >= cnt) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t w_m = warp >> 1;    // 0..3 -> 32 rows/warp
    const uint32_t w_n = warp & 1u;    // 0..1 -> 32 tokens/warp

    const uint32_t m0 = blockIdx.x * 128u;
    const uint32_t loc_m0_r0 = w_m * 32u + g;
    const uint32_t loc_m0_r1 = loc_m0_r0 + 8u;
    const uint32_t loc_m1_r0 = loc_m0_r0 + 16u;
    const uint32_t loc_m1_r1 = loc_m1_r0 + 8u;

    const bool warp_m_ok = (m0 + w_m * 32u < latent_dim);
    const uint32_t n_pairs = expert_hidden_dim >> 6;
    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint32_t row_bytes = expert_hidden_dim >> 1;
    const uint32_t w_stride8 = row_bytes << 3;
    const uint32_t s_stride8 = num_groups << 3;

    const uint8_t* slot = unique_slots[u_idx];
    const uint8_t* w00_ptr = slot + w2_data_off
        + static_cast<size_t>(warp_m_ok ? (m0 + loc_m0_r0) : 0u) * row_bytes + (c << 3);
    const uint8_t* s00_ptr = slot + w2_scale_off
        + static_cast<size_t>(warp_m_ok ? (m0 + loc_m0_r0) : 0u) * num_groups;

    __shared__ union {
        uint4 s_x[2][128][8];     // 32,768 B
        float out_tile[32][132];  // 16,896 B
    } smem;
    __shared__ uint32_t s_tok[64];
    __shared__ float s_w[64];

    const uint32_t n_step = gridDim.y * 64u;
    const uint32_t base_t = w_n * 32u;
    const uint32_t base_bn = w_n * 64u;

    for (uint32_t t0 = bz * 64u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 64u) ? (cnt - t0) : 64u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid];
        }
        __syncthreads();

        const uint32_t local_tc = (tc > base_t) ? ((tc - base_t < 32u) ? (tc - base_t) : 32u) : 0u;
        const bool warp_active = warp_m_ok && (local_tc > 0u);
        float d[2][8][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                d[m][nt][0] = 0.0f; d[m][nt][1] = 0.0f; d[m][nt][2] = 0.0f; d[m][nt][3] = 0.0f;
            }
        }

        mxfp4_load_inter_pair_stage_async<64, 256>(inter_pair, off + t0, expert_hidden_dim, tc, 0u, smem.s_x[0], tid);
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();

#pragma unroll 1
        for (uint32_t kp = 0u; kp < n_pairs; ++kp) {
            const uint32_t cur = kp & 1u;
            const uint32_t nxt = cur ^ 1u;
            if (kp + 1u < n_pairs) {
                mxfp4_load_inter_pair_stage_async<64, 256>(
                    inter_pair, off + t0, expert_hidden_dim, tc, (kp + 1u) << 6, smem.s_x[nxt], tid);
                mxfp4_cp_async_commit();
            }

            if (warp_active) {
                const uint8_t* wk = w00_ptr + (kp << 5);
                const uint8_t* sk = s00_ptr + (kp << 1);
                {
                    const uint2 q0_m0 = __ldg(reinterpret_cast<const uint2*>(wk));
                    const uint2 q1_m0 = __ldg(reinterpret_cast<const uint2*>(wk + w_stride8));
                    const uint16_t sp00 = __ldg(reinterpret_cast<const uint16_t*>(sk));
                    const uint16_t sp01 = __ldg(reinterpret_cast<const uint16_t*>(sk + s_stride8));
                    mxfp4_group32_f16tc_mma_1m<8, 128>(
                        d[0], q0_m0, q1_m0, g, c, 0u,
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp00 & 0xFFu)),
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp01 & 0xFFu)),
                        base_bn, local_tc, smem.s_x[cur]);
                    mxfp4_group32_f16tc_mma_1m<8, 128>(
                        d[0], q0_m0, q1_m0, g, c, 1u,
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp00 >> 8)),
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp01 >> 8)),
                        base_bn, local_tc, smem.s_x[cur]);
                }
                {
                    const uint2 q0_m1 = __ldg(reinterpret_cast<const uint2*>(wk + w_stride8 * 2u));
                    const uint2 q1_m1 = __ldg(reinterpret_cast<const uint2*>(wk + w_stride8 * 3u));
                    const uint16_t sp10 = __ldg(reinterpret_cast<const uint16_t*>(sk + s_stride8 * 2u));
                    const uint16_t sp11 = __ldg(reinterpret_cast<const uint16_t*>(sk + s_stride8 * 3u));
                    mxfp4_group32_f16tc_mma_1m<8, 128>(
                        d[1], q0_m1, q1_m1, g, c, 0u,
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp10 & 0xFFu)),
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp11 & 0xFFu)),
                        base_bn, local_tc, smem.s_x[cur]);
                    mxfp4_group32_f16tc_mma_1m<8, 128>(
                        d[1], q0_m1, q1_m1, g, c, 1u,
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp10 >> 8)),
                        mxfp4_ue8m0_to_f32(static_cast<uint8_t>(sp11 >> 8)),
                        base_bn, local_tc, smem.s_x[cur]);
                }
            }

            if (kp + 1u < n_pairs) {
                mxfp4_cp_async_wait<0>();
                __syncthreads();
            }
        }
        __syncthreads();

        constexpr float kInv1024 = 1.0f / 1024.0f;
        const uint32_t r2_off = (tid & 63u) * 2u;  // 0, 2, ..., 126
        const uint32_t t_lane = tid >> 6;          // 0..3
        const uint32_t row_out = m0 + r2_off;
        const bool row_ok = (row_out < latent_dim);

#pragma unroll 1
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t h_off = half * 32u;
            if (h_off >= tc) break;
            const uint32_t h_tc = (tc - h_off < 32u) ? (tc - h_off) : 32u;
            if (warp_m_ok && w_n == half) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t ti = static_cast<uint32_t>(nt) * 4u + c;
                    if (ti < h_tc) {
                        const float wt = s_w[h_off + ti];
                        smem.out_tile[ti][loc_m0_r0] = fmaf(d[0][nt][1], kInv1024, d[0][nt][0]) * wt;
                        smem.out_tile[ti][loc_m0_r1] = fmaf(d[0][nt][3], kInv1024, d[0][nt][2]) * wt;
                        smem.out_tile[ti][loc_m1_r0] = fmaf(d[1][nt][1], kInv1024, d[1][nt][0]) * wt;
                        smem.out_tile[ti][loc_m1_r1] = fmaf(d[1][nt][3], kInv1024, d[1][nt][2]) * wt;
                    }
                }
            }
            __syncthreads();
            if (row_ok) {
                for (uint32_t lt = t_lane; lt < h_tc; lt += 4u) {
                    const float2 v = *reinterpret_cast<const float2*>(&smem.out_tile[lt][r2_off]);
                    mxfp4_out_add_f32x2(
                        out, det_acc, static_cast<size_t>(s_tok[h_off + lt]) * latent_dim + row_out, v.x, v.y);
                }
            }
            if ((h_off + 32u < tc) || (t0 + n_step < cnt)) {
                __syncthreads();
            }
        }
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok;
    (void) pair_w; (void) inter_pair; (void) out; (void) latent_dim; (void) expert_hidden_dim;
    (void) w2_data_off; (void) w2_scale_off; (void) num_unique_dev; (void) det_acc;
#endif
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

template <int BidA, int BidB, int TidA = 0, int TidB = 0>
__device__ __forceinline__ void mma_m16n8k32_w4a8_ue8m0(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%12, %14}, %11, {%13, %15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb), "n"(BidA), "n"(BidB), "n"(TidA), "n"(TidB));
}

__device__ __forceinline__ void mxfp4_cp_async_ca_4(void* smem_dst, const void* gmem_src, int src_bytes) {
    const uint32_t dst_addr = mxfp4_smem_u32addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
}

// Fused Clamped ReLU^2 + bit-exact block-32 OCP MXFP8 quantization across one warp's 32M rows.
// Must be called uniformly by all 32 lanes of a warp; reduces amax across g=0..7 (same t=lane&3)
// with zero SMEM and zero __syncthreads().
__device__ __forceinline__ void mxfp4_w1_epi_quantize_col(
    float d00, float d02, float d10, float d12,
    float clamp_scale, float inv_clamp_scale,
    uint8_t& q0, uint8_t& q1, uint8_t& q2, uint8_t& q3, uint8_t& e_byte) {
    const float v0 = mxfp4_clamped_relu2_f32(d00, clamp_scale, inv_clamp_scale);
    const float v1 = mxfp4_clamped_relu2_f32(d02, clamp_scale, inv_clamp_scale);
    const float v2 = mxfp4_clamped_relu2_f32(d10, clamp_scale, inv_clamp_scale);
    const float v3 = mxfp4_clamped_relu2_f32(d12, clamp_scale, inv_clamp_scale);
    float amax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    e_byte = mxfp8_ue8m0_from_amax(amax);
    if (amax > 0.0f) {
        const float inv_scale = (e_byte == 254u)
                                    ? 0.0f
                                    : __uint_as_float((254u - static_cast<uint32_t>(e_byte)) << 23);
        q0 = mxfp8_quantize_elem(v0, e_byte, inv_scale);
        q1 = mxfp8_quantize_elem(v1, e_byte, inv_scale);
        q2 = mxfp8_quantize_elem(v2, e_byte, inv_scale);
        q3 = mxfp8_quantize_elem(v3, e_byte, inv_scale);
    } else {
        q0 = 0u;
        q1 = 0u;
        q2 = 0u;
        q3 = 0u;
    }
}

// Load and unpack the 4 E2M1 A-fragments for one 16x32 tile (rows mr0 and mr0+8) from
// XOR-swizzled SMEM uint4 w[BM][4] without warp shuffles (0 bank conflicts).
template <int KK>
__device__ __forceinline__ void mxfp4_load_a_frags_smem(
    const uint4 (&w_smem)[4], const uint4 (&w_smem_hi)[4],
    uint32_t g, uint32_t t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const uint32_t wch = static_cast<uint32_t>(KK) ^ ((g >> 1) & 3u);
    const uint32_t w_idx = t >> 1;
    const uint32_t w_sh = (t & 1u) ? 16u : 0u;
    const auto* p0 = reinterpret_cast<const uint32_t*>(&w_smem[wch]);
    const auto* p1 = reinterpret_cast<const uint32_t*>(&w_smem_hi[wch]);
    const uint32_t lo0 = p0[w_idx] >> w_sh;
    const uint32_t hi0 = p0[w_idx + 2u] >> w_sh;
    const uint32_t lo1 = p1[w_idx] >> w_sh;
    const uint32_t hi1 = p1[w_idx + 2u] >> w_sh;
    a0 = mxfp4_unpack_4_to_u8x4(lo0);
    a1 = mxfp4_unpack_4_to_u8x4(lo1);
    a2 = mxfp4_unpack_4_to_u8x4(hi0);
    a3 = mxfp4_unpack_4_to_u8x4(hi1);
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
                                      const uint32_t* __restrict__ num_unique_dev,
                                      uint64_t* __restrict__ det_acc) {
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
                if (col0 < tc) mxfp4_out_add_f32(out, det_acc, static_cast<size_t>(s_tok[col0]) * latent_dim + r0, s[0] * s_w[col0]);
                if (col1 < tc) mxfp4_out_add_f32(out, det_acc, static_cast<size_t>(s_tok[col1]) * latent_dim + r0, s[1] * s_w[col1]);
            }
            if (r1 < latent_dim) {
                if (col0 < tc) mxfp4_out_add_f32(out, det_acc, static_cast<size_t>(s_tok[col0]) * latent_dim + r1, s[2] * s_w[col0]);
                if (col1 < tc) mxfp4_out_add_f32(out, det_acc, static_cast<size_t>(s_tok[col1]) * latent_dim + r1, s[3] * s_w[col1]);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok; (void) pair_w;
    (void) inter_fp8; (void) inter_ue8m0; (void) out; (void) det_acc;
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
                                       const uint32_t* __restrict__ num_unique_dev,
                                       uint64_t* __restrict__ det_acc) {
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
                if (col0 < tc) mxfp4_out_add_f32(out, det_acc, static_cast<size_t>(s_tok[col0]) * latent_dim + r0, d[s][0] * s_w[col0]);
                if (col1 < tc) mxfp4_out_add_f32(out, det_acc, static_cast<size_t>(s_tok[col1]) * latent_dim + r0, d[s][1] * s_w[col1]);
            }
            if (r1 < latent_dim) {
                if (col0 < tc) mxfp4_out_add_f32(out, det_acc, static_cast<size_t>(s_tok[col0]) * latent_dim + r1, d[s][2] * s_w[col0]);
                if (col1 < tc) mxfp4_out_add_f32(out, det_acc, static_cast<size_t>(s_tok[col1]) * latent_dim + r1, d[s][3] * s_w[col1]);
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok; (void) pair_w;
    (void) inter_fp8; (void) inter_ue8m0; (void) out; (void) det_acc;
    (void) latent_dim; (void) expert_hidden_dim;
    (void) w2_data_off; (void) w2_scale_off; (void) num_unique_dev;
    __trap();
#endif
}

// =============================================================================
// Path B-V2: Fused Blackwell sm_120a W4A8 Grouped MXFP4 Prefill (n16 / n64 / n128)
// - 2-stage cp.async.cg (16B) + cp.async.ca (4B UE8M0 scales) with BK = 128
// - Zero-bank-conflict XOR-swizzled SMEM, <= 42.5 KiB/CTA -> 2 CTAs/SM on RTX 5090 (100 KiB SMEM/SM)
// - Zero l2::Evict::first weight rereads; weights stay L2-resident across z_split CTAs
// - Fused Clamped ReLU^2 + bit-exact block-32 MXFP8 quantization in W1 epilogue (32M/warp, 0 SMEM reduce)
// - Eliminates inter_f32 intermediate buffer completely (W1 -> inter_fp8/inter_ue8m0 -> W2)
// - Coalesced float2 vector reduction (red.relaxed.gpu.global.add.v2.f32) in W2 epilogue
// =============================================================================

// Tier 2A (avg_cnt >= 96): BM=64, BN=128, BK=128, 256 threads (8 warps: 2M x 4N, 32M x 32N/warp).
// Static SMEM = 43,008 B (42.0 KiB) -> 2 CTAs/SM = 84.0 KiB <= 100 KiB RTX 5090 limit.
// Grid: (expert_hidden_dim / 64, z_split, num_unique).
__global__ void __launch_bounds__(256, 2)
mxfp4_grouped_w1_mxfp8_w4a8_n128_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint8_t* __restrict__ x_fp8,
                                        const uint8_t* __restrict__ x_ue8m0,
                                        uint8_t* __restrict__ inter_fp8,
                                        uint8_t* __restrict__ inter_ue8m0,
                                        uint32_t latent_dim,
                                        uint32_t expert_hidden_dim,
                                        uint64_t w1_data_off,
                                        uint64_t w1_scale_off,
                                        float clamp_scale,
                                        float inv_clamp_scale,
                                        const uint32_t* __restrict__ num_unique_dev) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t u_idx = blockIdx.z;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t bz = blockIdx.y;
    if (bz * 128u >= cnt) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;      // 0..7
    const uint32_t t = lane & 3u;      // 0..3
    const uint32_t w_m = warp >> 2;    // 0..1 -> 32 rows/warp (1 block-32 MXFP8 group!)
    const uint32_t w_n = warp & 3u;    // 0..3 -> 32 tokens/warp (4 x n8 slices)

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t row_data_bytes = latent_dim >> 1;
    const uint32_t num_groups = latent_dim >> 5;
    const uint32_t num_k128 = latent_dim >> 7;
    const uint32_t inter_num_groups = expert_hidden_dim >> 5;
    const uint8_t* slot = unique_slots[u_idx];

    // Precompute W data & scale pointers once across all K and N tiles.
    const uint32_t wr = tid >> 2;      // 0..63
    const uint32_t wch = tid & 3u;     // 0..3
    const uint32_t wswz = wch ^ ((wr >> 1) & 3u);
    const bool w_ok = (m0 + wr < expert_hidden_dim);
    const uint32_t wrow_cl = w_ok ? (m0 + wr) : (expert_hidden_dim - 1u);
    const uint8_t* g_w_base = slot + w1_data_off + static_cast<size_t>(wrow_cl) * row_data_bytes + wch * 16u;
    const int w_src_bytes = w_ok ? 16 : 0;

    const uint8_t* g_sw_base = nullptr;
    int sw_src_bytes = 0;
    if (tid < 64u) {
        const bool sok = (m0 + tid < expert_hidden_dim);
        const uint32_t srow_cl = sok ? (m0 + tid) : (expert_hidden_dim - 1u);
        g_sw_base = slot + w1_scale_off + static_cast<size_t>(srow_cl) * num_groups;
        sw_src_bytes = sok ? 4 : 0;
    }

    struct PipeStage {
        uint4 w[64][4];     //  4,096 B
        uint4 x[128][8];    // 16,384 B
        uint32_t sw[64];    //    256 B
        uint32_t sx[128];   //    512 B
    };                      // 21,248 B -> 2 stages = 42,496 B (41.5 KiB)
    struct EpiStage {
        alignas(16) uint8_t qdata[128][64];  // 8,192 B
        alignas(4) uint8_t qsc[128][4];      //   512 B (2 UE8M0 bytes used/tok, padded to 4B)
    };
    __shared__ union {
        PipeStage pipe[2];
        EpiStage epi;
    } smem;
    __shared__ uint32_t s_tok[128];          //   512 B -> Total SMEM = 43,008 B (42.0 KiB)

    const uint32_t xr0 = tid >> 3;           // 0..31
    const uint32_t xch = tid & 7u;           // 0..7
    const uint32_t xswz = xch ^ (xr0 & 7u);
    const uint32_t m0_r0 = w_m * 32u + g;
    const uint32_t m0_r1 = m0_r0 + 8u;
    const uint32_t m1_r0 = m0_r0 + 16u;
    const uint32_t m1_r1 = m1_r0 + 8u;
    const uint32_t base_n = w_n * 32u;
    const uint32_t n_step = gridDim.y * 128u;

    for (uint32_t t0 = bz * 128u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 128u) ? (cnt - t0) : 128u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        auto issue_stage = [&](uint32_t stage, uint32_t kc) {
            const size_t w_off = static_cast<size_t>(kc) * 64u;
            const size_t x_off = static_cast<size_t>(kc) * 128u + xch * 16u;
            const size_t sc_off = static_cast<size_t>(kc) * 4u;
            mxfp4_cp_async_cg_16(&smem.pipe[stage].w[wr][wswz], g_w_base + w_off, w_src_bytes);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t xr = xr0 + j * 32u;
                const bool xok = (xr < tc);
                const uint32_t xtok = xok ? s_tok[xr] : 0u;
                mxfp4_cp_async_cg_16(&smem.pipe[stage].x[xr][xswz],
                                     x_fp8 + static_cast<size_t>(xtok) * latent_dim + x_off,
                                     xok ? 16 : 0);
            }
            if (tid < 64u) {
                mxfp4_cp_async_ca_4(&smem.pipe[stage].sw[tid], g_sw_base + sc_off, sw_src_bytes);
            } else if (tid < 192u) {
                const uint32_t xt = tid - 64u;
                const bool sxok = (xt < tc);
                const uint32_t sxtok = sxok ? s_tok[xt] : 0u;
                mxfp4_cp_async_ca_4(&smem.pipe[stage].sx[xt],
                                    x_ue8m0 + static_cast<size_t>(sxtok) * num_groups + sc_off,
                                    sxok ? 4 : 0);
            }
        };

        issue_stage(0u, 0u);
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();

        float d[2][4][4] = {
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}},
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}
        };

#pragma unroll 1
        for (uint32_t kc = 0u; kc < num_k128; ++kc) {
            const uint32_t cur_st = kc & 1u;
            const uint32_t nxt_st = cur_st ^ 1u;
            if (kc + 1u < num_k128) {
                issue_stage(nxt_st, kc + 1u);
                mxfp4_cp_async_commit();
            }

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
                const uint32_t sfa0 = st.sw[m0_r0 + (t & 1u) * 8u];
                const uint32_t sfa1 = st.sw[m1_r0 + (t & 1u) * 8u];
                const uint32_t sfb = st.sx[base_n + t * 8u + g];

                auto step_kk = [&](auto kk_tag) {
                    constexpr int KK = decltype(kk_tag)::value;
                    uint32_t a0_0, a0_1, a0_2, a0_3;
                    uint32_t a1_0, a1_1, a1_2, a1_3;
                    mxfp4_load_a_frags_smem<KK>(st.w[m0_r0], st.w[m0_r1], g, t, a0_0, a0_1, a0_2, a0_3);
                    mxfp4_load_a_frags_smem<KK>(st.w[m1_r0], st.w[m1_r1], g, t, a1_0, a1_1, a1_2, a1_3);
                    const uint32_t xch0 = (static_cast<uint32_t>(KK) * 2u) ^ g;
                    const uint32_t xch1 = (static_cast<uint32_t>(KK) * 2u + 1u) ^ g;
                    {
                        const uint32_t tr = base_n + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[0][0], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[1][0], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 8u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[0][1], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[1][1], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 16u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 2>(d[0][2], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 2>(d[1][2], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 24u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 3>(d[0][3], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 3>(d[1][3], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                };
                step_kk(std::integral_constant<int, 0>{});
                step_kk(std::integral_constant<int, 1>{});
                step_kk(std::integral_constant<int, 2>{});
                step_kk(std::integral_constant<int, 3>{});
            }

            if (kc + 1u < num_k128) {
                mxfp4_cp_async_wait<0>();
            }
            __syncthreads();
        }

        // Fused W1 Epilogue: Clamped ReLU^2 + zero-SMEM-reduce block-32 MXFP8 quantization!
        if (base_n < tc) {
            const uint32_t r_base = w_m * 32u + g;
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = base_n + s * 8u + 2u * t;
                const uint32_t col1 = col0 + 1u;
                uint8_t q0, q1, q2, q3, eb;
                mxfp4_w1_epi_quantize_col(d[0][s][0], d[0][s][2], d[1][s][0], d[1][s][2],
                                          clamp_scale, inv_clamp_scale, q0, q1, q2, q3, eb);
                if (col0 < tc) {
                    smem.epi.qdata[col0][r_base] = q0;
                    smem.epi.qdata[col0][r_base + 8u] = q1;
                    smem.epi.qdata[col0][r_base + 16u] = q2;
                    smem.epi.qdata[col0][r_base + 24u] = q3;
                    if (g == 0u) smem.epi.qsc[col0][w_m] = eb;
                }
                mxfp4_w1_epi_quantize_col(d[0][s][1], d[0][s][3], d[1][s][1], d[1][s][3],
                                          clamp_scale, inv_clamp_scale, q0, q1, q2, q3, eb);
                if (col1 < tc) {
                    smem.epi.qdata[col1][r_base] = q0;
                    smem.epi.qdata[col1][r_base + 8u] = q1;
                    smem.epi.qdata[col1][r_base + 16u] = q2;
                    smem.epi.qdata[col1][r_base + 24u] = q3;
                    if (g == 0u) smem.epi.qsc[col1][w_m] = eb;
                }
            }
        }
        __syncthreads();

        // Coalesced global stores: 256 threads write 128 x 64B (uint4) + 128 x 2B (uint16_t) scales.
        const uint32_t t_loc = tid >> 2;  // 0..63
        const uint32_t seg = tid & 3u;    // 0..3 (16B each)
        if (t_loc < tc) {
            const size_t p = static_cast<size_t>(off + t0 + t_loc);
            reinterpret_cast<uint4*>(inter_fp8 + p * expert_hidden_dim + m0)[seg] =
                reinterpret_cast<const uint4*>(&smem.epi.qdata[t_loc][0])[seg];
        }
        if (t_loc + 64u < tc) {
            const size_t p = static_cast<size_t>(off + t0 + t_loc + 64u);
            reinterpret_cast<uint4*>(inter_fp8 + p * expert_hidden_dim + m0)[seg] =
                reinterpret_cast<const uint4*>(&smem.epi.qdata[t_loc + 64u][0])[seg];
        }
        if (tid < tc) {
            const size_t p = static_cast<size_t>(off + t0 + tid);
            *reinterpret_cast<uint16_t*>(inter_ue8m0 + p * inter_num_groups + (m0 >> 5)) =
                *reinterpret_cast<const uint16_t*>(&smem.epi.qsc[tid][0]);
        }

        if (t0 + n_step < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok;
    (void) x_fp8; (void) x_ue8m0; (void) inter_fp8; (void) inter_ue8m0;
    (void) latent_dim; (void) expert_hidden_dim;
    (void) w1_data_off; (void) w1_scale_off; (void) clamp_scale; (void) inv_clamp_scale;
    (void) num_unique_dev;
    __trap();
#endif
}

// Tier 2A W2 (avg_cnt >= 96): BM=64, BN=128, BK=128, 256 threads (8 warps: 2M x 4N, 32M x 32N/warp).
// Static SMEM = 43,520 B (42.5 KiB) -> 2 CTAs/SM = 85.0 KiB <= 100 KiB RTX 5090 limit.
// Coalesced float2 atomicAdd epilogue via out_tile[64][68] (0 bank conflicts).
// Grid: (latent_dim / 64, z_split, num_unique).
__global__ void __launch_bounds__(256, 2)
mxfp4_grouped_w2_accum_w4a8_n128_kernel(const uint8_t* const* __restrict__ unique_slots,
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
                                        const uint32_t* __restrict__ num_unique_dev,
                                        uint64_t* __restrict__ det_acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t u_idx = blockIdx.z;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t bz = blockIdx.y;
    if (bz * 128u >= cnt) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t w_m = warp >> 2;    // 0..1 -> 32 rows/warp
    const uint32_t w_n = warp & 3u;    // 0..3 -> 32 tokens/warp

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t row_data_bytes = expert_hidden_dim >> 1;
    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint32_t num_k128 = expert_hidden_dim >> 7;
    const uint8_t* slot = unique_slots[u_idx];

    const uint32_t wr = tid >> 2;
    const uint32_t wch = tid & 3u;
    const uint32_t wswz = wch ^ ((wr >> 1) & 3u);
    const bool w_ok = (m0 + wr < latent_dim);
    const uint32_t wrow_cl = w_ok ? (m0 + wr) : (latent_dim - 1u);
    const uint8_t* g_w_base = slot + w2_data_off + static_cast<size_t>(wrow_cl) * row_data_bytes + wch * 16u;
    const int w_src_bytes = w_ok ? 16 : 0;

    const uint8_t* g_sw_base = nullptr;
    int sw_src_bytes = 0;
    if (tid < 64u) {
        const bool sok = (m0 + tid < latent_dim);
        const uint32_t srow_cl = sok ? (m0 + tid) : (latent_dim - 1u);
        g_sw_base = slot + w2_scale_off + static_cast<size_t>(srow_cl) * num_groups;
        sw_src_bytes = sok ? 4 : 0;
    }

    struct PipeStage {
        uint4 w[64][4];     //  4,096 B
        uint4 x[128][8];    // 16,384 B
        uint32_t sw[64];    //    256 B
        uint32_t sx[128];   //    512 B
    };                      // 21,248 B -> 2 stages = 42,496 B
    __shared__ union {
        PipeStage pipe[2];
        float out_tile[64][68];  // 17,408 B (stride 68 = 4 mod 32 -> 0 bank conflicts!)
    } smem;
    __shared__ uint32_t s_tok[128];  // 512 B
    __shared__ float s_w[128];       // 512 B -> Total SMEM = 43,520 B (42.5 KiB)

    const uint32_t xr0 = tid >> 3;
    const uint32_t xch = tid & 7u;
    const uint32_t xswz = xch ^ (xr0 & 7u);
    const uint32_t m0_r0 = w_m * 32u + g;
    const uint32_t m0_r1 = m0_r0 + 8u;
    const uint32_t m1_r0 = m0_r0 + 16u;
    const uint32_t m1_r1 = m1_r0 + 8u;
    const uint32_t base_n = w_n * 32u;
    const uint32_t n_step = gridDim.y * 128u;

    for (uint32_t t0 = bz * 128u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 128u) ? (cnt - t0) : 128u;
        if (tid < tc) {
            const uint32_t p = off + t0 + tid;
            s_tok[tid] = pair_tok[p];
            s_w[tid] = pair_w[p];
        }
        __syncthreads();

        auto issue_stage = [&](uint32_t stage, uint32_t kc) {
            const size_t w_off = static_cast<size_t>(kc) * 64u;
            const size_t x_off = static_cast<size_t>(kc) * 128u + xch * 16u;
            const size_t sc_off = static_cast<size_t>(kc) * 4u;
            mxfp4_cp_async_cg_16(&smem.pipe[stage].w[wr][wswz], g_w_base + w_off, w_src_bytes);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t xr = xr0 + j * 32u;
                const bool xok = (xr < tc);
                const size_t p_cl = static_cast<size_t>(off + t0 + (xok ? xr : 0u));
                mxfp4_cp_async_cg_16(&smem.pipe[stage].x[xr][xswz],
                                     inter_fp8 + p_cl * expert_hidden_dim + x_off,
                                     xok ? 16 : 0);
            }
            if (tid < 64u) {
                mxfp4_cp_async_ca_4(&smem.pipe[stage].sw[tid], g_sw_base + sc_off, sw_src_bytes);
            } else if (tid < 192u) {
                const uint32_t xt = tid - 64u;
                const bool sxok = (xt < tc);
                const size_t sp_cl = static_cast<size_t>(off + t0 + (sxok ? xt : 0u));
                mxfp4_cp_async_ca_4(&smem.pipe[stage].sx[xt],
                                    inter_ue8m0 + sp_cl * num_groups + sc_off,
                                    sxok ? 4 : 0);
            }
        };

        issue_stage(0u, 0u);
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();

        float d[2][4][4] = {
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}},
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}
        };

#pragma unroll 1
        for (uint32_t kc = 0u; kc < num_k128; ++kc) {
            const uint32_t cur_st = kc & 1u;
            const uint32_t nxt_st = cur_st ^ 1u;
            if (kc + 1u < num_k128) {
                issue_stage(nxt_st, kc + 1u);
                mxfp4_cp_async_commit();
            }

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
                const uint32_t sfa0 = st.sw[m0_r0 + (t & 1u) * 8u];
                const uint32_t sfa1 = st.sw[m1_r0 + (t & 1u) * 8u];
                const uint32_t sfb = st.sx[base_n + t * 8u + g];

                auto step_kk = [&](auto kk_tag) {
                    constexpr int KK = decltype(kk_tag)::value;
                    uint32_t a0_0, a0_1, a0_2, a0_3;
                    uint32_t a1_0, a1_1, a1_2, a1_3;
                    mxfp4_load_a_frags_smem<KK>(st.w[m0_r0], st.w[m0_r1], g, t, a0_0, a0_1, a0_2, a0_3);
                    mxfp4_load_a_frags_smem<KK>(st.w[m1_r0], st.w[m1_r1], g, t, a1_0, a1_1, a1_2, a1_3);
                    const uint32_t xch0 = (static_cast<uint32_t>(KK) * 2u) ^ g;
                    const uint32_t xch1 = (static_cast<uint32_t>(KK) * 2u + 1u) ^ g;
                    {
                        const uint32_t tr = base_n + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[0][0], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[1][0], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 8u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[0][1], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[1][1], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 16u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 2>(d[0][2], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 2>(d[1][2], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 24u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 3>(d[0][3], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 3>(d[1][3], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                };
                step_kk(std::integral_constant<int, 0>{});
                step_kk(std::integral_constant<int, 1>{});
                step_kk(std::integral_constant<int, 2>{});
                step_kk(std::integral_constant<int, 3>{});
            }

            if (kc + 1u < num_k128) {
                mxfp4_cp_async_wait<0>();
            }
            __syncthreads();
        }

        // Coalesced float2 atomicAdd epilogue: 2 halves of 64 tokens (1 warp = 64 floats = 2 full cache lines!).
        const uint32_t r2_off = (tid & 31u) * 2u;  // 0, 2, ..., 62
        const uint32_t row_out = m0 + r2_off;
        const bool row_ok = (row_out < latent_dim);
#pragma unroll 1
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t h_off = half * 64u;
            if (h_off >= tc) break;
            const uint32_t h_tc = (tc - h_off < 64u) ? (tc - h_off) : 64u;
            if ((w_n >> 1) == half) {
                const uint32_t loc_n = (w_n & 1u) * 32u;
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t lc0 = loc_n + s * 8u + 2u * t;
                    const uint32_t lc1 = lc0 + 1u;
                    const float w0 = (lc0 < h_tc) ? s_w[h_off + lc0] : 0.0f;
                    const float w1 = (lc1 < h_tc) ? s_w[h_off + lc1] : 0.0f;
                    smem.out_tile[lc0][m0_r0] = d[0][s][0] * w0;
                    smem.out_tile[lc1][m0_r0] = d[0][s][1] * w1;
                    smem.out_tile[lc0][m0_r1] = d[0][s][2] * w0;
                    smem.out_tile[lc1][m0_r1] = d[0][s][3] * w1;
                    smem.out_tile[lc0][m1_r0] = d[1][s][0] * w0;
                    smem.out_tile[lc1][m1_r0] = d[1][s][1] * w1;
                    smem.out_tile[lc0][m1_r1] = d[1][s][2] * w0;
                    smem.out_tile[lc1][m1_r1] = d[1][s][3] * w1;
                }
            }
            __syncthreads();
            if (row_ok) {
                for (uint32_t lt = (tid >> 5); lt < h_tc; lt += 8u) {
                    const uint32_t tok = s_tok[h_off + lt];
                    const float2 v = *reinterpret_cast<const float2*>(&smem.out_tile[lt][r2_off]);
                    mxfp4_out_add_f32x2(out, det_acc, static_cast<size_t>(tok) * latent_dim + row_out, v.x, v.y);
                }
            }
            if ((h_off + 64u < tc) || (t0 + n_step < cnt)) {
                __syncthreads();
            }
        }
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok; (void) pair_w;
    (void) inter_fp8; (void) inter_ue8m0; (void) out; (void) det_acc;
    (void) latent_dim; (void) expert_hidden_dim;
    (void) w2_data_off; (void) w2_scale_off; (void) num_unique_dev;
    __trap();
#endif
}

// Tier 2B (16 <= avg_cnt < 96): BM=128, BN=64, BK=128, 256 threads (8 warps: 4M x 2N, 32M x 32N/warp).
// Static SMEM = 34,560 B (33.75 KiB) -> 2 CTAs/SM = 67.5 KiB <= 100 KiB RTX 5090 limit.
// Grid: (expert_hidden_dim / 128, z_split, num_unique).
__global__ void __launch_bounds__(256, 2)
mxfp4_grouped_w1_mxfp8_w4a8_n64_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ unique_off,
                                       const uint32_t* __restrict__ unique_cnt,
                                       const uint32_t* __restrict__ pair_tok,
                                       const uint8_t* __restrict__ x_fp8,
                                       const uint8_t* __restrict__ x_ue8m0,
                                       uint8_t* __restrict__ inter_fp8,
                                       uint8_t* __restrict__ inter_ue8m0,
                                       uint32_t latent_dim,
                                       uint32_t expert_hidden_dim,
                                       uint64_t w1_data_off,
                                       uint64_t w1_scale_off,
                                       float clamp_scale,
                                       float inv_clamp_scale,
                                       const uint32_t* __restrict__ num_unique_dev) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t u_idx = blockIdx.z;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t bz = blockIdx.y;
    if (bz * 64u >= cnt) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t w_m = warp >> 1;    // 0..3 -> 32 rows/warp (1 block-32 MXFP8 group!)
    const uint32_t w_n = warp & 1u;    // 0..1 -> 32 tokens/warp (4 x n8 slices)

    const uint32_t m0 = blockIdx.x * 128u;
    const uint32_t row_data_bytes = latent_dim >> 1;
    const uint32_t num_groups = latent_dim >> 5;
    const uint32_t num_k128 = latent_dim >> 7;
    const uint32_t inter_num_groups = expert_hidden_dim >> 5;
    const uint8_t* slot = unique_slots[u_idx];

    const uint32_t wr0 = tid >> 2;     // 0..63
    const uint32_t wr1 = wr0 + 64u;    // 64..127
    const uint32_t wch = tid & 3u;
    const uint32_t wswz = wch ^ ((wr0 >> 1) & 3u);
    const bool w0_ok = (m0 + wr0 < expert_hidden_dim);
    const bool w1_ok = (m0 + wr1 < expert_hidden_dim);
    const uint8_t* g_w0_base = slot + w1_data_off
        + static_cast<size_t>(w0_ok ? (m0 + wr0) : (expert_hidden_dim - 1u)) * row_data_bytes + wch * 16u;
    const uint8_t* g_w1_base = slot + w1_data_off
        + static_cast<size_t>(w1_ok ? (m0 + wr1) : (expert_hidden_dim - 1u)) * row_data_bytes + wch * 16u;
    const int w0_src_bytes = w0_ok ? 16 : 0;
    const int w1_src_bytes = w1_ok ? 16 : 0;

    const uint8_t* g_sw_base = nullptr;
    int sw_src_bytes = 0;
    if (tid < 128u) {
        const bool sok = (m0 + tid < expert_hidden_dim);
        const uint32_t srow_cl = sok ? (m0 + tid) : (expert_hidden_dim - 1u);
        g_sw_base = slot + w1_scale_off + static_cast<size_t>(srow_cl) * num_groups;
        sw_src_bytes = sok ? 4 : 0;
    }

    struct PipeStage {
        uint4 w[128][4];    // 8,192 B
        uint4 x[64][8];     // 8,192 B
        uint32_t sw[128];   //   512 B
        uint32_t sx[64];    //   256 B
    };                      // 17,152 B -> 2 stages = 34,304 B (33.5 KiB)
    struct EpiStage {
        alignas(16) uint8_t qdata[64][128];  // 8,192 B
        alignas(4) uint8_t qsc[64][4];       //   256 B (4 UE8M0 bytes/tok = BM/32)
    };
    __shared__ union {
        PipeStage pipe[2];
        EpiStage epi;
    } smem;
    __shared__ uint32_t s_tok[64];           //   256 B -> Total SMEM = 34,560 B (33.75 KiB)

    const uint32_t xr0 = tid >> 3;           // 0..31
    const uint32_t xch = tid & 7u;           // 0..7
    const uint32_t xswz = xch ^ (xr0 & 7u);
    const uint32_t m0_r0 = w_m * 32u + g;
    const uint32_t m0_r1 = m0_r0 + 8u;
    const uint32_t m1_r0 = m0_r0 + 16u;
    const uint32_t m1_r1 = m1_r0 + 8u;
    const uint32_t base_n = w_n * 32u;
    const uint32_t n_step = gridDim.y * 64u;

    for (uint32_t t0 = bz * 64u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 64u) ? (cnt - t0) : 64u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        auto issue_stage = [&](uint32_t stage, uint32_t kc) {
            const size_t w_off = static_cast<size_t>(kc) * 64u;
            const size_t x_off = static_cast<size_t>(kc) * 128u + xch * 16u;
            const size_t sc_off = static_cast<size_t>(kc) * 4u;
            mxfp4_cp_async_cg_16(&smem.pipe[stage].w[wr0][wswz], g_w0_base + w_off, w0_src_bytes);
            mxfp4_cp_async_cg_16(&smem.pipe[stage].w[wr1][wswz], g_w1_base + w_off, w1_src_bytes);
            {
                const bool x0_ok = (xr0 < tc);
                const uint32_t x0_tok = x0_ok ? s_tok[xr0] : 0u;
                mxfp4_cp_async_cg_16(&smem.pipe[stage].x[xr0][xswz],
                                     x_fp8 + static_cast<size_t>(x0_tok) * latent_dim + x_off,
                                     x0_ok ? 16 : 0);
                const uint32_t xr1 = xr0 + 32u;
                const bool x1_ok = (xr1 < tc);
                const uint32_t x1_tok = x1_ok ? s_tok[xr1] : 0u;
                mxfp4_cp_async_cg_16(&smem.pipe[stage].x[xr1][xswz],
                                     x_fp8 + static_cast<size_t>(x1_tok) * latent_dim + x_off,
                                     x1_ok ? 16 : 0);
            }
            if (tid < 128u) {
                mxfp4_cp_async_ca_4(&smem.pipe[stage].sw[tid], g_sw_base + sc_off, sw_src_bytes);
            } else if (tid < 192u) {
                const uint32_t xt = tid - 128u;
                const bool sxok = (xt < tc);
                const uint32_t sxtok = sxok ? s_tok[xt] : 0u;
                mxfp4_cp_async_ca_4(&smem.pipe[stage].sx[xt],
                                    x_ue8m0 + static_cast<size_t>(sxtok) * num_groups + sc_off,
                                    sxok ? 4 : 0);
            }
        };

        issue_stage(0u, 0u);
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();

        float d[2][4][4] = {
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}},
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}
        };

#pragma unroll 1
        for (uint32_t kc = 0u; kc < num_k128; ++kc) {
            const uint32_t cur_st = kc & 1u;
            const uint32_t nxt_st = cur_st ^ 1u;
            if (kc + 1u < num_k128) {
                issue_stage(nxt_st, kc + 1u);
                mxfp4_cp_async_commit();
            }

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
                const uint32_t sfa0 = st.sw[m0_r0 + (t & 1u) * 8u];
                const uint32_t sfa1 = st.sw[m1_r0 + (t & 1u) * 8u];
                const uint32_t sfb = st.sx[base_n + t * 8u + g];

                auto step_kk = [&](auto kk_tag) {
                    constexpr int KK = decltype(kk_tag)::value;
                    uint32_t a0_0, a0_1, a0_2, a0_3;
                    uint32_t a1_0, a1_1, a1_2, a1_3;
                    mxfp4_load_a_frags_smem<KK>(st.w[m0_r0], st.w[m0_r1], g, t, a0_0, a0_1, a0_2, a0_3);
                    mxfp4_load_a_frags_smem<KK>(st.w[m1_r0], st.w[m1_r1], g, t, a1_0, a1_1, a1_2, a1_3);
                    const uint32_t xch0 = (static_cast<uint32_t>(KK) * 2u) ^ g;
                    const uint32_t xch1 = (static_cast<uint32_t>(KK) * 2u + 1u) ^ g;
                    {
                        const uint32_t tr = base_n + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[0][0], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[1][0], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 8u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[0][1], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[1][1], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 16u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 2>(d[0][2], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 2>(d[1][2], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 24u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 3>(d[0][3], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 3>(d[1][3], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                };
                step_kk(std::integral_constant<int, 0>{});
                step_kk(std::integral_constant<int, 1>{});
                step_kk(std::integral_constant<int, 2>{});
                step_kk(std::integral_constant<int, 3>{});
            }

            if (kc + 1u < num_k128) {
                mxfp4_cp_async_wait<0>();
            }
            __syncthreads();
        }

        // Fused W1 Epilogue: Clamped ReLU^2 + zero-SMEM-reduce block-32 MXFP8 quantization!
        if (base_n < tc) {
            const uint32_t r_base = w_m * 32u + g;
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = base_n + s * 8u + 2u * t;
                const uint32_t col1 = col0 + 1u;
                uint8_t q0, q1, q2, q3, eb;
                mxfp4_w1_epi_quantize_col(d[0][s][0], d[0][s][2], d[1][s][0], d[1][s][2],
                                          clamp_scale, inv_clamp_scale, q0, q1, q2, q3, eb);
                if (col0 < tc) {
                    smem.epi.qdata[col0][r_base] = q0;
                    smem.epi.qdata[col0][r_base + 8u] = q1;
                    smem.epi.qdata[col0][r_base + 16u] = q2;
                    smem.epi.qdata[col0][r_base + 24u] = q3;
                    if (g == 0u) smem.epi.qsc[col0][w_m] = eb;
                }
                mxfp4_w1_epi_quantize_col(d[0][s][1], d[0][s][3], d[1][s][1], d[1][s][3],
                                          clamp_scale, inv_clamp_scale, q0, q1, q2, q3, eb);
                if (col1 < tc) {
                    smem.epi.qdata[col1][r_base] = q0;
                    smem.epi.qdata[col1][r_base + 8u] = q1;
                    smem.epi.qdata[col1][r_base + 16u] = q2;
                    smem.epi.qdata[col1][r_base + 24u] = q3;
                    if (g == 0u) smem.epi.qsc[col1][w_m] = eb;
                }
            }
        }
        __syncthreads();

        // Coalesced global stores: 256 threads write 64 x 128B (uint4) + 64 x 4B (uint32_t) scales.
        const uint32_t t_loc = tid >> 3;  // 0..31
        const uint32_t seg = tid & 7u;    // 0..7 (16B each -> 128B/tok)
        if (t_loc < tc) {
            const size_t p = static_cast<size_t>(off + t0 + t_loc);
            reinterpret_cast<uint4*>(inter_fp8 + p * expert_hidden_dim + m0)[seg] =
                reinterpret_cast<const uint4*>(&smem.epi.qdata[t_loc][0])[seg];
        }
        if (t_loc + 32u < tc) {
            const size_t p = static_cast<size_t>(off + t0 + t_loc + 32u);
            reinterpret_cast<uint4*>(inter_fp8 + p * expert_hidden_dim + m0)[seg] =
                reinterpret_cast<const uint4*>(&smem.epi.qdata[t_loc + 32u][0])[seg];
        }
        if (tid < tc) {
            const size_t p = static_cast<size_t>(off + t0 + tid);
            *reinterpret_cast<uint32_t*>(inter_ue8m0 + p * inter_num_groups + (m0 >> 5)) =
                *reinterpret_cast<const uint32_t*>(&smem.epi.qsc[tid][0]);
        }

        if (t0 + n_step < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok;
    (void) x_fp8; (void) x_ue8m0; (void) inter_fp8; (void) inter_ue8m0;
    (void) latent_dim; (void) expert_hidden_dim;
    (void) w1_data_off; (void) w1_scale_off; (void) clamp_scale; (void) inv_clamp_scale;
    (void) num_unique_dev;
    __trap();
#endif
}

// Tier 2B W2 (16 <= avg_cnt < 96): BM=128, BN=64, BK=128, 256 threads (8 warps: 4M x 2N, 32M x 32N/warp).
// Static SMEM = 34,816 B (34.0 KiB) -> 2 CTAs/SM = 68.0 KiB <= 100 KiB RTX 5090 limit.
// Coalesced float2 atomicAdd epilogue via out_tile[32][132] (0 bank conflicts).
// Grid: (latent_dim / 128, z_split, num_unique).
__global__ void __launch_bounds__(256, 2)
mxfp4_grouped_w2_accum_w4a8_n64_kernel(const uint8_t* const* __restrict__ unique_slots,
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
                                       const uint32_t* __restrict__ num_unique_dev,
                                       uint64_t* __restrict__ det_acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t u_idx = blockIdx.z;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t bz = blockIdx.y;
    if (bz * 64u >= cnt) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t w_m = warp >> 1;    // 0..3 -> 32 rows/warp
    const uint32_t w_n = warp & 1u;    // 0..1 -> 32 tokens/warp

    const uint32_t m0 = blockIdx.x * 128u;
    const uint32_t row_data_bytes = expert_hidden_dim >> 1;
    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint32_t num_k128 = expert_hidden_dim >> 7;
    const uint8_t* slot = unique_slots[u_idx];

    const uint32_t wr0 = tid >> 2;
    const uint32_t wr1 = wr0 + 64u;
    const uint32_t wch = tid & 3u;
    const uint32_t wswz = wch ^ ((wr0 >> 1) & 3u);
    const bool w0_ok = (m0 + wr0 < latent_dim);
    const bool w1_ok = (m0 + wr1 < latent_dim);
    const uint8_t* g_w0_base = slot + w2_data_off
        + static_cast<size_t>(w0_ok ? (m0 + wr0) : (latent_dim - 1u)) * row_data_bytes + wch * 16u;
    const uint8_t* g_w1_base = slot + w2_data_off
        + static_cast<size_t>(w1_ok ? (m0 + wr1) : (latent_dim - 1u)) * row_data_bytes + wch * 16u;
    const int w0_src_bytes = w0_ok ? 16 : 0;
    const int w1_src_bytes = w1_ok ? 16 : 0;

    const uint8_t* g_sw_base = nullptr;
    int sw_src_bytes = 0;
    if (tid < 128u) {
        const bool sok = (m0 + tid < latent_dim);
        const uint32_t srow_cl = sok ? (m0 + tid) : (latent_dim - 1u);
        g_sw_base = slot + w2_scale_off + static_cast<size_t>(srow_cl) * num_groups;
        sw_src_bytes = sok ? 4 : 0;
    }

    struct PipeStage {
        uint4 w[128][4];    // 8,192 B
        uint4 x[64][8];     // 8,192 B
        uint32_t sw[128];   //   512 B
        uint32_t sx[64];    //   256 B
    };                      // 17,152 B -> 2 stages = 34,304 B
    __shared__ union {
        PipeStage pipe[2];
        float out_tile[32][132];  // 16,896 B (stride 132 = 4 mod 32 -> 0 bank conflicts!)
    } smem;
    __shared__ uint32_t s_tok[64];  // 256 B
    __shared__ float s_w[64];       // 256 B -> Total SMEM = 34,816 B (34.0 KiB)

    const uint32_t xr0 = tid >> 3;
    const uint32_t xch = tid & 7u;
    const uint32_t xswz = xch ^ (xr0 & 7u);
    const uint32_t m0_r0 = w_m * 32u + g;
    const uint32_t m0_r1 = m0_r0 + 8u;
    const uint32_t m1_r0 = m0_r0 + 16u;
    const uint32_t m1_r1 = m1_r0 + 8u;
    const uint32_t base_n = w_n * 32u;
    const uint32_t n_step = gridDim.y * 64u;

    for (uint32_t t0 = bz * 64u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 64u) ? (cnt - t0) : 64u;
        if (tid < tc) {
            const uint32_t p = off + t0 + tid;
            s_tok[tid] = pair_tok[p];
            s_w[tid] = pair_w[p];
        }
        __syncthreads();

        auto issue_stage = [&](uint32_t stage, uint32_t kc) {
            const size_t w_off = static_cast<size_t>(kc) * 64u;
            const size_t x_off = static_cast<size_t>(kc) * 128u + xch * 16u;
            const size_t sc_off = static_cast<size_t>(kc) * 4u;
            mxfp4_cp_async_cg_16(&smem.pipe[stage].w[wr0][wswz], g_w0_base + w_off, w0_src_bytes);
            mxfp4_cp_async_cg_16(&smem.pipe[stage].w[wr1][wswz], g_w1_base + w_off, w1_src_bytes);
            {
                const bool x0_ok = (xr0 < tc);
                const size_t p0_cl = static_cast<size_t>(off + t0 + (x0_ok ? xr0 : 0u));
                mxfp4_cp_async_cg_16(&smem.pipe[stage].x[xr0][xswz],
                                     inter_fp8 + p0_cl * expert_hidden_dim + x_off,
                                     x0_ok ? 16 : 0);
                const uint32_t xr1 = xr0 + 32u;
                const bool x1_ok = (xr1 < tc);
                const size_t p1_cl = static_cast<size_t>(off + t0 + (x1_ok ? xr1 : 0u));
                mxfp4_cp_async_cg_16(&smem.pipe[stage].x[xr1][xswz],
                                     inter_fp8 + p1_cl * expert_hidden_dim + x_off,
                                     x1_ok ? 16 : 0);
            }
            if (tid < 128u) {
                mxfp4_cp_async_ca_4(&smem.pipe[stage].sw[tid], g_sw_base + sc_off, sw_src_bytes);
            } else if (tid < 192u) {
                const uint32_t xt = tid - 128u;
                const bool sxok = (xt < tc);
                const size_t sp_cl = static_cast<size_t>(off + t0 + (sxok ? xt : 0u));
                mxfp4_cp_async_ca_4(&smem.pipe[stage].sx[xt],
                                    inter_ue8m0 + sp_cl * num_groups + sc_off,
                                    sxok ? 4 : 0);
            }
        };

        issue_stage(0u, 0u);
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();

        float d[2][4][4] = {
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}},
            {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}
        };

#pragma unroll 1
        for (uint32_t kc = 0u; kc < num_k128; ++kc) {
            const uint32_t cur_st = kc & 1u;
            const uint32_t nxt_st = cur_st ^ 1u;
            if (kc + 1u < num_k128) {
                issue_stage(nxt_st, kc + 1u);
                mxfp4_cp_async_commit();
            }

            if (base_n < tc) {
                const auto& st = smem.pipe[cur_st];
                const uint32_t sfa0 = st.sw[m0_r0 + (t & 1u) * 8u];
                const uint32_t sfa1 = st.sw[m1_r0 + (t & 1u) * 8u];
                const uint32_t sfb = st.sx[base_n + t * 8u + g];

                auto step_kk = [&](auto kk_tag) {
                    constexpr int KK = decltype(kk_tag)::value;
                    uint32_t a0_0, a0_1, a0_2, a0_3;
                    uint32_t a1_0, a1_1, a1_2, a1_3;
                    mxfp4_load_a_frags_smem<KK>(st.w[m0_r0], st.w[m0_r1], g, t, a0_0, a0_1, a0_2, a0_3);
                    mxfp4_load_a_frags_smem<KK>(st.w[m1_r0], st.w[m1_r1], g, t, a1_0, a1_1, a1_2, a1_3);
                    const uint32_t xch0 = (static_cast<uint32_t>(KK) * 2u) ^ g;
                    const uint32_t xch1 = (static_cast<uint32_t>(KK) * 2u + 1u) ^ g;
                    {
                        const uint32_t tr = base_n + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[0][0], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[1][0], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 8u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[0][1], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[1][1], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 16u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 2>(d[0][2], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 2>(d[1][2], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                    {
                        const uint32_t tr = base_n + 24u + g;
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch0])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[tr][xch1])[t];
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 3>(d[0][3], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                        mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 3>(d[1][3], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                    }
                };
                step_kk(std::integral_constant<int, 0>{});
                step_kk(std::integral_constant<int, 1>{});
                step_kk(std::integral_constant<int, 2>{});
                step_kk(std::integral_constant<int, 3>{});
            }

            if (kc + 1u < num_k128) {
                mxfp4_cp_async_wait<0>();
            }
            __syncthreads();
        }

        // Coalesced float2 atomicAdd epilogue: 2 halves of 32 tokens (64 threads cover 128 floats via float2).
        const uint32_t r2_off = (tid & 63u) * 2u;  // 0, 2, ..., 126
        const uint32_t t_lane = tid >> 6;          // 0..3 -> 4 tokens/iter
        const uint32_t row_out = m0 + r2_off;
        const bool row_ok = (row_out < latent_dim);
#pragma unroll 1
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t h_off = half * 32u;
            if (h_off >= tc) break;
            const uint32_t h_tc = (tc - h_off < 32u) ? (tc - h_off) : 32u;
            if (w_n == half) {
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t lc0 = s * 8u + 2u * t;
                    const uint32_t lc1 = lc0 + 1u;
                    const float w0 = (lc0 < h_tc) ? s_w[h_off + lc0] : 0.0f;
                    const float w1 = (lc1 < h_tc) ? s_w[h_off + lc1] : 0.0f;
                    smem.out_tile[lc0][m0_r0] = d[0][s][0] * w0;
                    smem.out_tile[lc1][m0_r0] = d[0][s][1] * w1;
                    smem.out_tile[lc0][m0_r1] = d[0][s][2] * w0;
                    smem.out_tile[lc1][m0_r1] = d[0][s][3] * w1;
                    smem.out_tile[lc0][m1_r0] = d[1][s][0] * w0;
                    smem.out_tile[lc1][m1_r0] = d[1][s][1] * w1;
                    smem.out_tile[lc0][m1_r1] = d[1][s][2] * w0;
                    smem.out_tile[lc1][m1_r1] = d[1][s][3] * w1;
                }
            }
            __syncthreads();
            if (row_ok) {
                for (uint32_t lt = t_lane; lt < h_tc; lt += 4u) {
                    const uint32_t tok = s_tok[h_off + lt];
                    const float2 v = *reinterpret_cast<const float2*>(&smem.out_tile[lt][r2_off]);
                    mxfp4_out_add_f32x2(out, det_acc, static_cast<size_t>(tok) * latent_dim + row_out, v.x, v.y);
                }
            }
            if ((h_off + 32u < tc) || (t0 + n_step < cnt)) {
                __syncthreads();
            }
        }
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok; (void) pair_w;
    (void) inter_fp8; (void) inter_ue8m0; (void) out; (void) det_acc;
    (void) latent_dim; (void) expert_hidden_dim;
    (void) w2_data_off; (void) w2_scale_off; (void) num_unique_dev;
    __trap();
#endif
}

// Tier 1 (avg_cnt < 16): BM=64, BN=16, BK=128, 64 threads (2 warps: 2M x 1N, 32M x 16N/warp).
// Static SMEM = 12,992 B (12.7 KiB) -> 6+ CTAs/SM, eliminates inter_f32 for ALL expert counts!
// Grid: (expert_hidden_dim / 64, num_unique).
__global__ void __launch_bounds__(64, 6)
mxfp4_grouped_w1_mxfp8_w4a8_n16_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ unique_off,
                                       const uint32_t* __restrict__ unique_cnt,
                                       const uint32_t* __restrict__ pair_tok,
                                       const uint8_t* __restrict__ x_fp8,
                                       const uint8_t* __restrict__ x_ue8m0,
                                       uint8_t* __restrict__ inter_fp8,
                                       uint8_t* __restrict__ inter_ue8m0,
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
    const uint32_t w_m = tid >> 5;     // 0..1 -> 32 rows/warp
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t row_data_bytes = latent_dim >> 1;
    const uint32_t num_groups = latent_dim >> 5;
    const uint32_t num_k128 = latent_dim >> 7;
    const uint32_t inter_num_groups = expert_hidden_dim >> 5;
    const uint8_t* slot = unique_slots[u_idx];

    const uint32_t wr0 = tid >> 2;     // 0..15
    const uint32_t wch = tid & 3u;
    const uint32_t wswz = wch ^ ((wr0 >> 1) & 3u);
    const uint32_t xr0 = tid >> 3;     // 0..7
    const uint32_t xch = tid & 7u;
    const uint32_t xswz = xch ^ (xr0 & 7u);

    const bool sw_ok = (m0 + tid < expert_hidden_dim);
    const uint8_t* g_sw_base = slot + w1_scale_off
        + static_cast<size_t>(sw_ok ? (m0 + tid) : (expert_hidden_dim - 1u)) * num_groups;
    const int sw_src_bytes = sw_ok ? 4 : 0;

    struct PipeStage {
        uint4 w[64][4];     // 4,096 B
        uint4 x[16][8];     // 2,048 B
        uint32_t sw[64];    //   256 B
        uint32_t sx[16];    //    64 B
    };                      // 6,464 B -> 2 stages = 12,928 B
    struct EpiStage {
        alignas(16) uint8_t qdata[16][64];  // 1,024 B
        alignas(4) uint8_t qsc[16][4];      //    64 B
    };
    __shared__ union {
        PipeStage pipe[2];
        EpiStage epi;
    } smem;
    __shared__ uint32_t s_tok[16];          //    64 B -> Total SMEM = 12,992 B (12.7 KiB)

    const uint32_t m0_r0 = w_m * 32u + g;
    const uint32_t m0_r1 = m0_r0 + 8u;
    const uint32_t m1_r0 = m0_r0 + 16u;
    const uint32_t m1_r1 = m1_r0 + 8u;

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 16u) {
        const uint32_t tc = (cnt - t0 < 16u) ? (cnt - t0) : 16u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        auto issue_stage = [&](uint32_t stage, uint32_t kc) {
            const size_t w_off = static_cast<size_t>(kc) * 64u + wch * 16u;
            const size_t x_off = static_cast<size_t>(kc) * 128u + xch * 16u;
            const size_t sc_off = static_cast<size_t>(kc) * 4u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t wr = wr0 + j * 16u;
                const bool wok = (m0 + wr < expert_hidden_dim);
                const uint32_t wrow_cl = wok ? (m0 + wr) : (expert_hidden_dim - 1u);
                mxfp4_cp_async_cg_16(&smem.pipe[stage].w[wr][wswz],
                                     slot + w1_data_off + static_cast<size_t>(wrow_cl) * row_data_bytes + w_off,
                                     wok ? 16 : 0);
            }
            {
                const bool x0_ok = (xr0 < tc);
                const uint32_t x0_tok = x0_ok ? s_tok[xr0] : 0u;
                mxfp4_cp_async_cg_16(&smem.pipe[stage].x[xr0][xswz],
                                     x_fp8 + static_cast<size_t>(x0_tok) * latent_dim + x_off,
                                     x0_ok ? 16 : 0);
                const uint32_t xr1 = xr0 + 8u;
                const bool x1_ok = (xr1 < tc);
                const uint32_t x1_tok = x1_ok ? s_tok[xr1] : 0u;
                mxfp4_cp_async_cg_16(&smem.pipe[stage].x[xr1][xswz],
                                     x_fp8 + static_cast<size_t>(x1_tok) * latent_dim + x_off,
                                     x1_ok ? 16 : 0);
            }
            mxfp4_cp_async_ca_4(&smem.pipe[stage].sw[tid], g_sw_base + sc_off, sw_src_bytes);
            if (tid < 16u) {
                const bool sxok = (tid < tc);
                const uint32_t sxtok = sxok ? s_tok[tid] : 0u;
                mxfp4_cp_async_ca_4(&smem.pipe[stage].sx[tid],
                                    x_ue8m0 + static_cast<size_t>(sxtok) * num_groups + sc_off,
                                    sxok ? 4 : 0);
            }
        };

        issue_stage(0u, 0u);
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();

        float d[2][2][4] = {
            {{0, 0, 0, 0}, {0, 0, 0, 0}},
            {{0, 0, 0, 0}, {0, 0, 0, 0}}
        };

#pragma unroll 1
        for (uint32_t kc = 0u; kc < num_k128; ++kc) {
            const uint32_t cur_st = kc & 1u;
            const uint32_t nxt_st = cur_st ^ 1u;
            if (kc + 1u < num_k128) {
                issue_stage(nxt_st, kc + 1u);
                mxfp4_cp_async_commit();
            }

            const auto& st = smem.pipe[cur_st];
            const uint32_t sfa0 = st.sw[m0_r0 + (t & 1u) * 8u];
            const uint32_t sfa1 = st.sw[m1_r0 + (t & 1u) * 8u];
            const uint32_t sfb = st.sx[(t & 1u) * 8u + g];

            auto step_kk = [&](auto kk_tag) {
                constexpr int KK = decltype(kk_tag)::value;
                uint32_t a0_0, a0_1, a0_2, a0_3;
                uint32_t a1_0, a1_1, a1_2, a1_3;
                mxfp4_load_a_frags_smem<KK>(st.w[m0_r0], st.w[m0_r1], g, t, a0_0, a0_1, a0_2, a0_3);
                mxfp4_load_a_frags_smem<KK>(st.w[m1_r0], st.w[m1_r1], g, t, a1_0, a1_1, a1_2, a1_3);
                const uint32_t xch0 = (static_cast<uint32_t>(KK) * 2u) ^ g;
                const uint32_t xch1 = (static_cast<uint32_t>(KK) * 2u + 1u) ^ g;
                {
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[g][xch0])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[g][xch1])[t];
                    mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[0][0], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                    mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[1][0], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                }
                if (tc > 8u) {
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[8u + g][xch0])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[8u + g][xch1])[t];
                    mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[0][1], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                    mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[1][1], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                }
            };
            step_kk(std::integral_constant<int, 0>{});
            step_kk(std::integral_constant<int, 1>{});
            step_kk(std::integral_constant<int, 2>{});
            step_kk(std::integral_constant<int, 3>{});

            if (kc + 1u < num_k128) {
                mxfp4_cp_async_wait<0>();
            }
            __syncthreads();
        }

        const uint32_t r_base = w_m * 32u + g;
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            if (s * 8u >= tc) break;
            const uint32_t col0 = s * 8u + 2u * t;
            const uint32_t col1 = col0 + 1u;
            uint8_t q0, q1, q2, q3, eb;
            mxfp4_w1_epi_quantize_col(d[0][s][0], d[0][s][2], d[1][s][0], d[1][s][2],
                                      clamp_scale, inv_clamp_scale, q0, q1, q2, q3, eb);
            if (col0 < tc) {
                smem.epi.qdata[col0][r_base] = q0;
                smem.epi.qdata[col0][r_base + 8u] = q1;
                smem.epi.qdata[col0][r_base + 16u] = q2;
                smem.epi.qdata[col0][r_base + 24u] = q3;
                if (g == 0u) smem.epi.qsc[col0][w_m] = eb;
            }
            mxfp4_w1_epi_quantize_col(d[0][s][1], d[0][s][3], d[1][s][1], d[1][s][3],
                                      clamp_scale, inv_clamp_scale, q0, q1, q2, q3, eb);
            if (col1 < tc) {
                smem.epi.qdata[col1][r_base] = q0;
                smem.epi.qdata[col1][r_base + 8u] = q1;
                smem.epi.qdata[col1][r_base + 16u] = q2;
                smem.epi.qdata[col1][r_base + 24u] = q3;
                if (g == 0u) smem.epi.qsc[col1][w_m] = eb;
            }
        }
        __syncthreads();

        const uint32_t t_loc = tid >> 2;  // 0..15
        const uint32_t seg = tid & 3u;    // 0..3
        if (t_loc < tc) {
            const size_t p = static_cast<size_t>(off + t0 + t_loc);
            reinterpret_cast<uint4*>(inter_fp8 + p * expert_hidden_dim + m0)[seg] =
                reinterpret_cast<const uint4*>(&smem.epi.qdata[t_loc][0])[seg];
        }
        if (tid < tc) {
            const size_t p = static_cast<size_t>(off + t0 + tid);
            *reinterpret_cast<uint16_t*>(inter_ue8m0 + p * inter_num_groups + (m0 >> 5)) =
                *reinterpret_cast<const uint16_t*>(&smem.epi.qsc[tid][0]);
        }

        if (t0 + 16u < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok;
    (void) x_fp8; (void) x_ue8m0; (void) inter_fp8; (void) inter_ue8m0;
    (void) latent_dim; (void) expert_hidden_dim;
    (void) w1_data_off; (void) w1_scale_off; (void) clamp_scale; (void) inv_clamp_scale;
    (void) num_unique_dev;
    __trap();
#endif
}

// Tier 1 W2 (avg_cnt < 16): BM=64, BN=16, BK=128, 64 threads (2 warps: 2M x 1N, 32M x 16N/warp).
// Static SMEM = 13,056 B (12.75 KiB) -> 6+ CTAs/SM, coalesced float2 atomicAdd epilogue.
// Grid: (latent_dim / 64, num_unique).
__global__ void __launch_bounds__(64, 6)
mxfp4_grouped_w2_accum_w4a8_n16_kernel(const uint8_t* const* __restrict__ unique_slots,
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
                                       const uint32_t* __restrict__ num_unique_dev,
                                       uint64_t* __restrict__ det_acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0u) return;
    const uint32_t off = unique_off[u_idx];

    const uint32_t tid = threadIdx.x;
    const uint32_t w_m = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t m0 = blockIdx.x * 64u;
    const uint32_t row_data_bytes = expert_hidden_dim >> 1;
    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint32_t num_k128 = expert_hidden_dim >> 7;
    const uint8_t* slot = unique_slots[u_idx];

    const uint32_t wr0 = tid >> 2;
    const uint32_t wch = tid & 3u;
    const uint32_t wswz = wch ^ ((wr0 >> 1) & 3u);
    const uint32_t xr0 = tid >> 3;
    const uint32_t xch = tid & 7u;
    const uint32_t xswz = xch ^ (xr0 & 7u);

    const bool sw_ok = (m0 + tid < latent_dim);
    const uint8_t* g_sw_base = slot + w2_scale_off
        + static_cast<size_t>(sw_ok ? (m0 + tid) : (latent_dim - 1u)) * num_groups;
    const int sw_src_bytes = sw_ok ? 4 : 0;

    struct PipeStage {
        uint4 w[64][4];     // 4,096 B
        uint4 x[16][8];     // 2,048 B
        uint32_t sw[64];    //   256 B
        uint32_t sx[16];    //    64 B
    };                      // 6,464 B -> 2 stages = 12,928 B
    __shared__ union {
        PipeStage pipe[2];
        float out_tile[16][68];  // 4,352 B
    } smem;
    __shared__ uint32_t s_tok[16];  // 64 B
    __shared__ float s_w[16];       // 64 B -> Total SMEM = 13,056 B (12.75 KiB)

    const uint32_t m0_r0 = w_m * 32u + g;
    const uint32_t m0_r1 = m0_r0 + 8u;
    const uint32_t m1_r0 = m0_r0 + 16u;
    const uint32_t m1_r1 = m1_r0 + 8u;

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 16u) {
        const uint32_t tc = (cnt - t0 < 16u) ? (cnt - t0) : 16u;
        if (tid < tc) {
            const uint32_t p = off + t0 + tid;
            s_tok[tid] = pair_tok[p];
            s_w[tid] = pair_w[p];
        }
        __syncthreads();

        auto issue_stage = [&](uint32_t stage, uint32_t kc) {
            const size_t w_off = static_cast<size_t>(kc) * 64u + wch * 16u;
            const size_t x_off = static_cast<size_t>(kc) * 128u + xch * 16u;
            const size_t sc_off = static_cast<size_t>(kc) * 4u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t wr = wr0 + j * 16u;
                const bool wok = (m0 + wr < latent_dim);
                const uint32_t wrow_cl = wok ? (m0 + wr) : (latent_dim - 1u);
                mxfp4_cp_async_cg_16(&smem.pipe[stage].w[wr][wswz],
                                     slot + w2_data_off + static_cast<size_t>(wrow_cl) * row_data_bytes + w_off,
                                     wok ? 16 : 0);
            }
            {
                const bool x0_ok = (xr0 < tc);
                const size_t p0_cl = static_cast<size_t>(off + t0 + (x0_ok ? xr0 : 0u));
                mxfp4_cp_async_cg_16(&smem.pipe[stage].x[xr0][xswz],
                                     inter_fp8 + p0_cl * expert_hidden_dim + x_off,
                                     x0_ok ? 16 : 0);
                const uint32_t xr1 = xr0 + 8u;
                const bool x1_ok = (xr1 < tc);
                const size_t p1_cl = static_cast<size_t>(off + t0 + (x1_ok ? xr1 : 0u));
                mxfp4_cp_async_cg_16(&smem.pipe[stage].x[xr1][xswz],
                                     inter_fp8 + p1_cl * expert_hidden_dim + x_off,
                                     x1_ok ? 16 : 0);
            }
            mxfp4_cp_async_ca_4(&smem.pipe[stage].sw[tid], g_sw_base + sc_off, sw_src_bytes);
            if (tid < 16u) {
                const bool sxok = (tid < tc);
                const size_t sp_cl = static_cast<size_t>(off + t0 + (sxok ? tid : 0u));
                mxfp4_cp_async_ca_4(&smem.pipe[stage].sx[tid],
                                    inter_ue8m0 + sp_cl * num_groups + sc_off,
                                    sxok ? 4 : 0);
            }
        };

        issue_stage(0u, 0u);
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();

        float d[2][2][4] = {
            {{0, 0, 0, 0}, {0, 0, 0, 0}},
            {{0, 0, 0, 0}, {0, 0, 0, 0}}
        };

#pragma unroll 1
        for (uint32_t kc = 0u; kc < num_k128; ++kc) {
            const uint32_t cur_st = kc & 1u;
            const uint32_t nxt_st = cur_st ^ 1u;
            if (kc + 1u < num_k128) {
                issue_stage(nxt_st, kc + 1u);
                mxfp4_cp_async_commit();
            }

            const auto& st = smem.pipe[cur_st];
            const uint32_t sfa0 = st.sw[m0_r0 + (t & 1u) * 8u];
            const uint32_t sfa1 = st.sw[m1_r0 + (t & 1u) * 8u];
            const uint32_t sfb = st.sx[(t & 1u) * 8u + g];

            auto step_kk = [&](auto kk_tag) {
                constexpr int KK = decltype(kk_tag)::value;
                uint32_t a0_0, a0_1, a0_2, a0_3;
                uint32_t a1_0, a1_1, a1_2, a1_3;
                mxfp4_load_a_frags_smem<KK>(st.w[m0_r0], st.w[m0_r1], g, t, a0_0, a0_1, a0_2, a0_3);
                mxfp4_load_a_frags_smem<KK>(st.w[m1_r0], st.w[m1_r1], g, t, a1_0, a1_1, a1_2, a1_3);
                const uint32_t xch0 = (static_cast<uint32_t>(KK) * 2u) ^ g;
                const uint32_t xch1 = (static_cast<uint32_t>(KK) * 2u + 1u) ^ g;
                {
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[g][xch0])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[g][xch1])[t];
                    mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[0][0], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                    mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 0>(d[1][0], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                }
                if (tc > 8u) {
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&st.x[8u + g][xch0])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&st.x[8u + g][xch1])[t];
                    mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[0][1], a0_0, a0_1, a0_2, a0_3, b0, b1, sfa0, sfb);
                    mma_m16n8k32_w4a8_ue8m0<KK, KK, 0, 1>(d[1][1], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb);
                }
            };
            step_kk(std::integral_constant<int, 0>{});
            step_kk(std::integral_constant<int, 1>{});
            step_kk(std::integral_constant<int, 2>{});
            step_kk(std::integral_constant<int, 3>{});

            if (kc + 1u < num_k128) {
                mxfp4_cp_async_wait<0>();
            }
            __syncthreads();
        }

#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            if (s * 8u >= tc) break;
            const uint32_t lc0 = s * 8u + 2u * t;
            const uint32_t lc1 = lc0 + 1u;
            const float w0 = (lc0 < tc) ? s_w[lc0] : 0.0f;
            const float w1 = (lc1 < tc) ? s_w[lc1] : 0.0f;
            smem.out_tile[lc0][m0_r0] = d[0][s][0] * w0;
            smem.out_tile[lc1][m0_r0] = d[0][s][1] * w1;
            smem.out_tile[lc0][m0_r1] = d[0][s][2] * w0;
            smem.out_tile[lc1][m0_r1] = d[0][s][3] * w1;
            smem.out_tile[lc0][m1_r0] = d[1][s][0] * w0;
            smem.out_tile[lc1][m1_r0] = d[1][s][1] * w1;
            smem.out_tile[lc0][m1_r1] = d[1][s][2] * w0;
            smem.out_tile[lc1][m1_r1] = d[1][s][3] * w1;
        }
        __syncthreads();

        const uint32_t r2_off = (tid & 31u) * 2u;
        const uint32_t row_out = m0 + r2_off;
        if (row_out < latent_dim) {
            for (uint32_t lt = w_m; lt < tc; lt += 2u) {
                const uint32_t tok = s_tok[lt];
                const float2 v = *reinterpret_cast<const float2*>(&smem.out_tile[lt][r2_off]);
                mxfp4_out_add_f32x2(out, det_acc, static_cast<size_t>(tok) * latent_dim + row_out, v.x, v.y);
            }
        }
        if (t0 + 16u < cnt) __syncthreads();
    }
#else
    (void) unique_slots; (void) unique_off; (void) unique_cnt; (void) pair_tok; (void) pair_w;
    (void) inter_fp8; (void) inter_ue8m0; (void) out; (void) det_acc;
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

inline bool launch_grouped_w4a8_v2(const uint8_t* const* unique_slots_dev,
                                   const uint32_t* unique_off_dev,
                                   const uint32_t* unique_cnt_dev,
                                   uint32_t num_unique,
                                   const uint32_t* pair_tok_dev,
                                   const float* pair_w_dev,
                                   const uint8_t* x_fp8,
                                   const uint8_t* x_sc,
                                   uint8_t* inter_fp8,
                                   uint8_t* inter_sc,
                                   float* out_dev,
                                   uint32_t total_pairs,
                                   const MxFp4ExpertLayout& layout,
                                   float clamp_scale,
                                   cudaStream_t cs,
                                   std::string& err,
                                   const uint32_t* num_unique_dev,
                                   uint64_t* det_acc_dev) {
    const float inv_clamp = 1.0f / clamp_scale;
    const uint32_t avg_cnt = (total_pairs + num_unique - 1u) / num_unique;
    const uint32_t est_peak = (num_unique >= 4u)
                                  ? std::min<uint32_t>(total_pairs, avg_cnt * 2u)
                                  : total_pairs;

    if (avg_cnt >= 96u) {
        const uint32_t z_w1 = std::clamp<uint32_t>((est_peak + 127u) / 128u, 1u, 6u);
        const uint32_t z_w2 = std::clamp<uint32_t>((est_peak + 127u) / 128u, 1u, 4u);
        const dim3 grid_w1((layout.expert_hidden_dim + 63u) >> 6, z_w1, num_unique);
        mxfp4_grouped_w1_mxfp8_w4a8_n128_kernel<<<grid_w1, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
            x_fp8, x_sc, inter_fp8, inter_sc,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w1_data_off, layout.w1_scale_off,
            clamp_scale, inv_clamp, num_unique_dev);
        if (!check_cuda("mxfp4_grouped_w1_mxfp8_w4a8_n128_kernel", err)) return false;

        const dim3 grid_w2((layout.latent_dim + 63u) >> 6, z_w2, num_unique);
        mxfp4_grouped_w2_accum_w4a8_n128_kernel<<<grid_w2, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_fp8, inter_sc, out_dev,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w2_data_off, layout.w2_scale_off, num_unique_dev, det_acc_dev);
        return check_cuda("mxfp4_grouped_w2_accum_w4a8_n128_kernel", err);
    }

    if (avg_cnt >= 16u) {
        const uint32_t z_w1 = std::clamp<uint32_t>((est_peak + 63u) / 64u, 1u, 4u);
        const uint32_t z_w2 = std::clamp<uint32_t>((est_peak + 63u) / 64u, 1u, 4u);
        const dim3 grid_w1((layout.expert_hidden_dim + 127u) >> 7, z_w1, num_unique);
        mxfp4_grouped_w1_mxfp8_w4a8_n64_kernel<<<grid_w1, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
            x_fp8, x_sc, inter_fp8, inter_sc,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w1_data_off, layout.w1_scale_off,
            clamp_scale, inv_clamp, num_unique_dev);
        if (!check_cuda("mxfp4_grouped_w1_mxfp8_w4a8_n64_kernel", err)) return false;

        const dim3 grid_w2((layout.latent_dim + 127u) >> 7, z_w2, num_unique);
        mxfp4_grouped_w2_accum_w4a8_n64_kernel<<<grid_w2, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_fp8, inter_sc, out_dev,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w2_data_off, layout.w2_scale_off, num_unique_dev, det_acc_dev);
        return check_cuda("mxfp4_grouped_w2_accum_w4a8_n64_kernel", err);
    }

    const dim3 grid_w1((layout.expert_hidden_dim + 63u) >> 6, num_unique);
    mxfp4_grouped_w1_mxfp8_w4a8_n16_kernel<<<grid_w1, 64u, 0, cs>>>(
        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
        x_fp8, x_sc, inter_fp8, inter_sc,
        layout.latent_dim, layout.expert_hidden_dim,
        layout.w1_data_off, layout.w1_scale_off,
        clamp_scale, inv_clamp, num_unique_dev);
    if (!check_cuda("mxfp4_grouped_w1_mxfp8_w4a8_n16_kernel", err)) return false;

    const dim3 grid_w2((layout.latent_dim + 63u) >> 6, num_unique);
    mxfp4_grouped_w2_accum_w4a8_n16_kernel<<<grid_w2, 64u, 0, cs>>>(
        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
        inter_fp8, inter_sc, out_dev,
        layout.latent_dim, layout.expert_hidden_dim,
        layout.w2_data_off, layout.w2_scale_off, num_unique_dev, det_acc_dev);
    return check_cuda("mxfp4_grouped_w2_accum_w4a8_n16_kernel", err);
}

inline bool launch_grouped_w4a8_v1(const uint8_t* const* unique_slots_dev,
                                   const uint32_t* unique_off_dev,
                                   const uint32_t* unique_cnt_dev,
                                   uint32_t num_unique,
                                   const uint32_t* pair_tok_dev,
                                   const float* pair_w_dev,
                                   const uint8_t* x_fp8,
                                   const uint8_t* x_sc,
                                   uint8_t* inter_fp8,
                                   uint8_t* inter_sc,
                                   float* inter_f32,
                                   float* out_dev,
                                   uint32_t batch,
                                   uint32_t total_pairs,
                                   const MxFp4ExpertLayout& layout,
                                   float clamp_scale,
                                   void* stream,
                                   cudaStream_t cs,
                                   std::string& err,
                                   const uint32_t* num_unique_dev,
                                   uint64_t* det_acc_dev) {
    const float inv_clamp = 1.0f / clamp_scale;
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
            layout.w2_data_off, layout.w2_scale_off, num_unique_dev, det_acc_dev);
        return check_cuda("mxfp4_grouped_w2_accum_w4a8_n32_kernel", err);
    }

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
        layout.w2_data_off, layout.w2_scale_off, num_unique_dev, det_acc_dev);
    return check_cuda("mxfp4_grouped_w2_accum_w4a8_n8_kernel", err);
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

bool mxfp4_prefill_moe_v2_enabled() {
    if (!mxfp4_w4a8_supported()) return false;
    if (const char* v = std::getenv("EXTENSA_M5_PREFILL_MOE_V2"); v && v[0] != '\0') {
        if (std::atoi(v) == 0) return false;
    }
    return true;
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

uint64_t mxfp4_grouped_inter_scratch_bytes(uint32_t total_pairs, uint32_t expert_hidden_dim) {
    const uint64_t inter_fp8 = align256(static_cast<uint64_t>(total_pairs) * expert_hidden_dim);
    const uint64_t inter_sc = align256(static_cast<uint64_t>(total_pairs) * (expert_hidden_dim >> 5));
    if (mxfp4_prefill_moe_v2_enabled()) {
        return inter_fp8 + inter_sc;
    }
    const uint64_t inter_f32 = align256(static_cast<uint64_t>(total_pairs) * expert_hidden_dim * sizeof(float));
    return inter_fp8 + inter_sc + inter_f32;
}

uint64_t mxfp4_grouped_scratch_bytes(uint32_t batch,
                                     uint32_t total_pairs,
                                     uint32_t latent_dim,
                                     uint32_t expert_hidden_dim,
                                     MxFp4Path path) {
    const uint64_t inter_f32 = align256(static_cast<uint64_t>(total_pairs) * expert_hidden_dim * sizeof(float));
    if (path == MxFp4Path::PortableW4A16) {
        return inter_f32;
    }
    const uint64_t x_fp8 = align256(static_cast<uint64_t>(batch) * latent_dim);
    const uint64_t x_sc = align256(static_cast<uint64_t>(batch) * (latent_dim >> 5));
    const uint64_t inter_fp8 = align256(static_cast<uint64_t>(total_pairs) * expert_hidden_dim);
    const uint64_t inter_sc = align256(static_cast<uint64_t>(total_pairs) * (expert_hidden_dim >> 5));
    const uint64_t v2_bytes = x_fp8 + x_sc + inter_fp8 + inter_sc;
    if (mxfp4_prefill_moe_v2_enabled()) {
        if (path == MxFp4Path::BlackwellW4A8) {
            return v2_bytes;  // Eliminates 256 MiB inter_f32 buffer on sm_120a!
        }
        // Auto: must safely cover both PortableW4A16 (uses [0..inter_f32)) and V2 BlackwellW4A8 (uses [0..v2_bytes)).
        return std::max(inter_f32, v2_bytes);
    }
    // V1 rollback uses x_fp8 + x_sc + inter_fp8 + inter_sc + inter_f32 simultaneously.
    return v2_bytes + inter_f32;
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

bool mxfp4_det_acc_finalize_f32(const uint64_t* det_acc_dev,
                                float* out_dev,
                                size_t n,
                                void* stream,
                                std::string& err) {
    if (n == 0u || det_acc_dev == nullptr) return true;
    const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((n + 255u) / 256u, 4096u));
    mxfp4_det_acc_finalize_f32_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        det_acc_dev, out_dev, n);
    return check_cuda("mxfp4_det_acc_finalize_f32_kernel", err);
}

bool mxfp4_experts_batch_grouped_mxfp8(const uint8_t* const* unique_slots_dev,
                                       const uint32_t* unique_off_dev,
                                       const uint32_t* unique_cnt_dev,
                                       uint32_t num_unique,
                                       const uint32_t* pair_tok_dev,
                                       const float* pair_w_dev,
                                       const uint8_t* x_fp8_dev,
                                       const uint8_t* x_ue8m0_dev,
                                       void* inter_scratch_dev,
                                       float* out_dev,
                                       uint32_t batch,
                                       uint32_t total_pairs,
                                       const MxFp4ExpertLayout& layout,
                                       float clamp_scale,
                                       void* stream,
                                       std::string& err,
                                       bool zero_out,
                                       const uint32_t* num_unique_dev,
                                       uint64_t* det_acc_dev) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (zero_out && batch > 0u && layout.latent_dim > 0u) {
        const cudaError_t e = cudaMemsetAsync(
            out_dev, 0, static_cast<size_t>(batch) * layout.latent_dim * sizeof(float), cs);
        if (e != cudaSuccess) {
            err = std::string("mxfp4_experts_batch_grouped_mxfp8 memset: ") + cudaGetErrorString(e);
            return false;
        }
        if (det_acc_dev != nullptr) {
            const cudaError_t de = cudaMemsetAsync(
                det_acc_dev, 0, static_cast<size_t>(batch) * layout.latent_dim * sizeof(uint64_t), cs);
            if (de != cudaSuccess) {
                err = std::string("mxfp4_experts_batch_grouped_mxfp8 det_acc memset: ") + cudaGetErrorString(de);
                return false;
            }
        }
    }
    if (batch == 0u || num_unique == 0u || total_pairs == 0u) return true;
    if ((layout.latent_dim & 127u) != 0u || (layout.expert_hidden_dim & 127u) != 0u ||
        layout.latent_dim == 0u || layout.expert_hidden_dim == 0u) {
        err = "mxfp4_experts_batch_grouped_mxfp8 requires latent_dim and expert_hidden_dim > 0 and % 128 == 0";
        return false;
    }
    if (!(clamp_scale > 0.0f)) {
        err = "mxfp4_experts_batch_grouped_mxfp8 requires clamp_scale > 0";
        return false;
    }
    if (!mxfp4_w4a8_supported()) {
        err = "mxfp4_experts_batch_grouped_mxfp8 requires sm_120a W4A8 support";
        return false;
    }

    auto* base = static_cast<uint8_t*>(inter_scratch_dev);
    const uint64_t inter_fp8_b = align256(static_cast<uint64_t>(total_pairs) * layout.expert_hidden_dim);
    const uint64_t inter_sc_b = align256(static_cast<uint64_t>(total_pairs) * (layout.expert_hidden_dim >> 5));
    uint8_t* inter_fp8 = base;
    uint8_t* inter_sc = inter_fp8 + inter_fp8_b;

    if (mxfp4_prefill_moe_v2_enabled()) {
        return launch_grouped_w4a8_v2(unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                      pair_tok_dev, pair_w_dev, x_fp8_dev, x_ue8m0_dev,
                                      inter_fp8, inter_sc, out_dev, total_pairs, layout,
                                      clamp_scale, cs, err, num_unique_dev, det_acc_dev);
    }

    auto* inter_f32 = reinterpret_cast<float*>(inter_sc + inter_sc_b);
    return launch_grouped_w4a8_v1(unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                  pair_tok_dev, pair_w_dev, x_fp8_dev, x_ue8m0_dev,
                                  inter_fp8, inter_sc, inter_f32, out_dev, batch, total_pairs, layout,
                                  clamp_scale, stream, cs, err, num_unique_dev, det_acc_dev);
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
                                 const uint32_t* num_unique_dev,
                                 bool x_mxfp8_ready,
                                 uint64_t* det_acc_dev) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (zero_out && batch > 0u && layout.latent_dim > 0u) {
        const cudaError_t e = cudaMemsetAsync(
            out_dev, 0, static_cast<size_t>(batch) * layout.latent_dim * sizeof(float), cs);
        if (e != cudaSuccess) {
            err = std::string("mxfp4_experts_batch_grouped memset: ") + cudaGetErrorString(e);
            return false;
        }
        if (det_acc_dev != nullptr) {
            const cudaError_t de = cudaMemsetAsync(
                det_acc_dev, 0, static_cast<size_t>(batch) * layout.latent_dim * sizeof(uint64_t), cs);
            if (de != cudaSuccess) {
                err = std::string("mxfp4_experts_batch_grouped det_acc memset: ") + cudaGetErrorString(de);
                return false;
            }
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
    const float inv_clamp = 1.0f / clamp_scale;

    if (use_w4a8) {
        // Place x_fp8 and x_sc at the front of scratch_dev so their addresses depend ONLY on
        // (batch, latent_dim) and stay invariant across multi-wave calls with varying total_pairs!
        const uint64_t x_fp8_b = align256(static_cast<uint64_t>(batch) * layout.latent_dim);
        const uint64_t x_sc_b = align256(static_cast<uint64_t>(batch) * (layout.latent_dim >> 5));
        const uint64_t inter_fp8_b = align256(static_cast<uint64_t>(total_pairs) * layout.expert_hidden_dim);
        const uint64_t inter_sc_b = align256(static_cast<uint64_t>(total_pairs) * (layout.expert_hidden_dim >> 5));
        uint8_t* x_fp8 = base;
        uint8_t* x_sc = x_fp8 + x_fp8_b;
        uint8_t* inter_fp8 = x_sc + x_sc_b;
        uint8_t* inter_sc = inter_fp8 + inter_fp8_b;

        if (!x_mxfp8_ready) {
            if (!mxfp4_quantize_act_f32_to_mxfp8(x_dev, x_fp8, x_sc, batch, layout.latent_dim, stream, err)) {
                return false;
            }
        }

        if (mxfp4_prefill_moe_v2_enabled()) {
            return launch_grouped_w4a8_v2(unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                          pair_tok_dev, pair_w_dev, x_fp8, x_sc,
                                          inter_fp8, inter_sc, out_dev, total_pairs, layout,
                                          clamp_scale, cs, err, num_unique_dev, det_acc_dev);
        }

        auto* inter_f32 = reinterpret_cast<float*>(inter_sc + inter_sc_b);
        return launch_grouped_w4a8_v1(unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                      pair_tok_dev, pair_w_dev, x_fp8, x_sc,
                                      inter_fp8, inter_sc, inter_f32, out_dev, batch, total_pairs, layout,
                                      clamp_scale, stream, cs, err, num_unique_dev, det_acc_dev);
    }

    if (query_device_cc() >= 80 && (layout.latent_dim & 63u) == 0u && (layout.expert_hidden_dim & 63u) == 0u) {
        // 2xFP16 paired-activation Tensor-Core W4A16 (rel_l2 < 1e-5 vs FP64 gold, fits inside
        // existing inter_f32 scratch with zero extra VRAM allocation).
        auto* inter_pair = reinterpret_cast<uint16_t*>(base);
        const uint32_t avg_cnt = (total_pairs + num_unique - 1u) / num_unique;
        if (avg_cnt >= 16u) {
            const uint32_t est_peak = (num_unique >= 4u)
                                          ? std::min<uint32_t>(total_pairs, avg_cnt * 2u)
                                          : total_pairs;
            const uint32_t z_split = std::clamp<uint32_t>((est_peak + 63u) / 64u, 1u, 2u);
            const dim3 grid_w1((layout.expert_hidden_dim + 127u) >> 7, z_split, num_unique);
            mxfp4_grouped_w1_act_f16tc_bm128_n64_kernel<<<grid_w1, 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_pair,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w1_data_off, layout.w1_scale_off,
                clamp_scale, inv_clamp, num_unique_dev);
            if (!check_cuda("mxfp4_grouped_w1_act_f16tc_bm128_n64_kernel", err)) return false;

            const dim3 grid_w2((layout.latent_dim + 127u) >> 7, z_split, num_unique);
            mxfp4_grouped_w2_accum_f16tc_bm128_n64_kernel<<<grid_w2, 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                inter_pair, out_dev,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w2_data_off, layout.w2_scale_off, num_unique_dev, det_acc_dev);
            return check_cuda("mxfp4_grouped_w2_accum_f16tc_bm128_n64_kernel", err);
        }

        const dim3 grid_w1((layout.expert_hidden_dim + 63u) >> 6, num_unique);
        const dim3 grid_w2((layout.latent_dim + 63u) >> 6, num_unique);
        auto launch_f16tc = [&]<int N_TILES>() -> bool {
            mxfp4_grouped_w1_act_f16tc_kernel<N_TILES><<<grid_w1, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_pair,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w1_data_off, layout.w1_scale_off,
                clamp_scale, inv_clamp, num_unique_dev);
            if (!check_cuda("mxfp4_grouped_w1_act_f16tc_kernel", err)) return false;

            mxfp4_grouped_w2_accum_f16tc_kernel<N_TILES><<<grid_w2, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                inter_pair, out_dev,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w2_data_off, layout.w2_scale_off, num_unique_dev, det_acc_dev);
            return check_cuda("mxfp4_grouped_w2_accum_f16tc_kernel", err);
        };
        if (avg_cnt > 4u) {
            return launch_f16tc.template operator()<4>();
        }
        return launch_f16tc.template operator()<2>();
    }

    auto* inter_f32 = reinterpret_cast<float*>(base);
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
        layout.w2_data_off, layout.w2_scale_off, num_unique_dev, det_acc_dev);
    return check_cuda("mxfp4_grouped_w2_accum_portable_kernel", err);
}

}  // namespace extensa::ops
