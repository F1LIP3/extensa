// Module: Unified FP16-TC W4A16 Grouped MoE Decode/Verify (B=1..32) + Path B2 Pure-FP32 SIMT-v2 Fallback.
//
// Design invariants (avoiding all proven dead ends in DEAD_ENDS_M5.md):
//   - NO W4A8 E4M3 activation quantization in decode (preserves 10-bit FP16 activations in F16Tc,
//     or full 24-bit FP32 activations in SimtV2).
//   - Exact E2M1 -> FP16 unpack (hardware cvt.rn.f16x2.e2m1x2 on sm_100+, exact SWAR on sm_80..89).
//   - Exact FP32 UE8M0 block-32 scale applied OUTSIDE mma.sync.aligned.m16n8k16.f32.f16.f16.f32
//     (zero FP16 exponent overflow/underflow, zero HMUL2 overhead).
//   - Fused Clamped ReLU^2 -> inter_f16 in W1 epilogue (range [0, 256] << 65504, halves inter traffic).
//   - Coalesced 32-byte GDDR7 sector loads (uint2 = 8B/lane x 4 lanes = 64 K-elements = 2 MXFP4 groups)
//     with 4-warp Split-K across K (L=768 -> 12/4=3 iters, I=4096 -> 64/4=16 iters: 0% dead lanes!).
//   - ZERO atomicAdd in W2: writes partial_f32[pair, row] and reduces in exact router order k=0..topk-1
//     so B=2..32 verify is bit-identical to B=1 decode.
//   - Runtime mode switch: EXTENSA_M5_DECODE_MOE_MODE=f16tc|simt_v2|legacy (default=f16tc on sm_80+).

#include "extensa/ops/gemv_moe_mxfp4_decode_tc.hpp"
#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/l2.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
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

inline bool check_cuda(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + ": " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

inline uint64_t align256(uint64_t n) {
    return (n + 255ull) & ~255ull;
}

inline std::string to_lower_ascii(const char* s) {
    std::string out;
    if (!s) return out;
    for (; *s != '\0'; ++s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*s))));
    }
    return out;
}

// =============================================================================
// Device Math & PTX Helpers (portable across sm_61..sm_120a)
// =============================================================================

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale, float inv_clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
    const float t = tanhf(x * inv_clamp_scale);
    const float y = fminf(fmaxf(0.0f, clamp_scale * t), clamp_scale);
    return y * y;
}

__device__ __forceinline__ void f32_to_f16_pair_u16(float v, uint16_t& hi_out, uint16_t& lo_out) {
    const float vc = fminf(fmaxf(v, -65504.0f), 65504.0f);
    const __half hh = __float2half_rn(vc);
    const float rem = (vc - __half2float(hh)) * 1024.0f;
    const __half hl = __float2half_rn(fminf(fmaxf(rem, -65504.0f), 65504.0f));
    hi_out = *reinterpret_cast<const uint16_t*>(&hh);
    lo_out = *reinterpret_cast<const uint16_t*>(&hl);
}

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_u32(uint8_t byte) {
    const __half2_raw h2 = fp4x2_e2m1_to_halfraw2(byte);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t byte) {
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

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
__device__ __forceinline__ float h16_lane_to_f32(uint32_t bits, int hi) {
    const uint16_t u = static_cast<uint16_t>(hi ? (bits >> 16) : (bits & 0xFFFFu));
    return __half2float(__ushort_as_half(u));
}
#endif

__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4],
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a2), "r"(a3), "r"(b1));
#else
    constexpr uint32_t mask = 0xffffffffu;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const float fa0[2] = {h16_lane_to_f32(a0, 0), h16_lane_to_f32(a0, 1)};
    const float fa1[2] = {h16_lane_to_f32(a1, 0), h16_lane_to_f32(a1, 1)};
    const float fa2[2] = {h16_lane_to_f32(a2, 0), h16_lane_to_f32(a2, 1)};
    const float fa3[2] = {h16_lane_to_f32(a3, 0), h16_lane_to_f32(a3, 1)};
    const float fb0[2] = {h16_lane_to_f32(b0, 0), h16_lane_to_f32(b0, 1)};
    const float fb1[2] = {h16_lane_to_f32(b1, 0), h16_lane_to_f32(b1, 1)};
    float d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int hi = k & 1;
        const int tig = (k & 7) >> 1;
        const float av = __shfl_sync(mask, (k < 8 ? fa0 : fa2)[hi], 4 * g + tig);
        const float av8 = __shfl_sync(mask, (k < 8 ? fa1 : fa3)[hi], 4 * g + tig);
        const float bv0 = __shfl_sync(mask, (k < 8 ? fb0 : fb1)[hi], 4 * (2 * t) + tig);
        const float bv1 = __shfl_sync(mask, (k < 8 ? fb0 : fb1)[hi], 4 * (2 * t + 1) + tig);
        d0 = fmaf(av, bv0, d0);
        d1 = fmaf(av, bv1, d1);
        d2 = fmaf(av8, bv0, d2);
        d3 = fmaf(av8, bv1, d3);
    }
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
#endif
}

// Redistribute a 32-byte sector load (uint2 per lane across c=0..3, covering 64 K-elements = 2 MXFP4 groups)
// so every lane c in 0..3 receives:
//   - w_blk0: bytes [c*4 .. c*4+3] of group 0 (weights k = c*8 .. c*8+7)
//   - w_blk1: bytes [c*4 .. c*4+3] of group 1 (weights k = 32 + c*8 .. 32 + c*8+7)
// Preserves 100% coalesced 32-byte GDDR7 sector loads while keeping all 4 c-lanes inside the SAME
// MXFP4 group so exact FP32 UE8M0 scaling happens cleanly outside the MMA!
__device__ __forceinline__ void split_64k_sector(uint2 q,
                                                 uint32_t g,
                                                 uint32_t c,
                                                 uint32_t& w_blk0,
                                                 uint32_t& w_blk1) {
    const uint32_t src0 = (g << 2) | (c >> 1);
    const uint32_t src1 = (g << 2) | 2u | (c >> 1);
    const uint32_t x0 = __shfl_sync(0xffffffffu, q.x, src0);
    const uint32_t y0 = __shfl_sync(0xffffffffu, q.y, src0);
    const uint32_t x1 = __shfl_sync(0xffffffffu, q.x, src1);
    const uint32_t y1 = __shfl_sync(0xffffffffu, q.y, src1);
    const bool odd = (c & 1u) != 0u;
    w_blk0 = odd ? y0 : x0;
    w_blk1 = odd ? y1 : x1;
}

// Execute one MXFP4 group-32 contraction (2x m16n8k16) + exact FP32 UE8M0 scale outside MMA.
template <bool HalfTile, bool TwoN>
__device__ __forceinline__ void mxfp4_f16tc_group32_step(float (&d0)[4],
                                                         float (&d1)[4],
                                                         uint32_t w0,
                                                         uint32_t w1,
                                                         float sc0,
                                                         float sc1,
                                                         const uint16_t* x_g0,
                                                         const uint16_t* x_g1,
                                                         uint32_t x_off,
                                                         bool run_n1) {
    const uint32_t a0_0 = e2m1x2_to_f16x2_u32(static_cast<uint8_t>(w0 & 0xFFu));
    const uint32_t a2_0 = e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w0 >> 8) & 0xFFu));
    const uint32_t a0_1 = e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w0 >> 16) & 0xFFu));
    const uint32_t a2_1 = e2m1x2_to_f16x2_u32(static_cast<uint8_t>(w0 >> 24));

    const uint32_t a1_0 = HalfTile ? 0u : e2m1x2_to_f16x2_u32(static_cast<uint8_t>(w1 & 0xFFu));
    const uint32_t a3_0 = HalfTile ? 0u : e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w1 >> 8) & 0xFFu));
    const uint32_t a1_1 = HalfTile ? 0u : e2m1x2_to_f16x2_u32(static_cast<uint8_t>((w1 >> 16) & 0xFFu));
    const uint32_t a3_1 = HalfTile ? 0u : e2m1x2_to_f16x2_u32(static_cast<uint8_t>(w1 >> 24));

    {
        const uint4 xv = x_g0 ? __ldg(reinterpret_cast<const uint4*>(x_g0 + x_off)) : make_uint4(0u, 0u, 0u, 0u);
        float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_m16n8k16_f16(t, a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
        mma_m16n8k16_f16(t, a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
        d0[0] = fmaf(t[0], sc0, d0[0]);
        d0[1] = fmaf(t[1], sc0, d0[1]);
        if constexpr (!HalfTile) {
            d0[2] = fmaf(t[2], sc1, d0[2]);
            d0[3] = fmaf(t[3], sc1, d0[3]);
        }
    }
    if constexpr (TwoN) {
        if (run_n1) {
            const uint4 xv = x_g1 ? __ldg(reinterpret_cast<const uint4*>(x_g1 + x_off)) : make_uint4(0u, 0u, 0u, 0u);
            float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_m16n8k16_f16(t, a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
            mma_m16n8k16_f16(t, a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
            d1[0] = fmaf(t[0], sc0, d1[0]);
            d1[1] = fmaf(t[1], sc0, d1[1]);
            if constexpr (!HalfTile) {
                d1[2] = fmaf(t[2], sc1, d1[2]);
                d1[3] = fmaf(t[3], sc1, d1[3]);
            }
        }
    }
}

__device__ __forceinline__ float subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
    return v;
}

__device__ __forceinline__ float warp32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

// =============================================================================
// Shared Conversion & Zero-Atomic Deterministic Router-Order Reduce Kernels
// =============================================================================

// Split FP32 x [batch, dim] into 2xFP16 (hi, lo * 1024) stored as [batch * 2, dim]:
//   row 2*b + 0: hi = f16(x)
//   row 2*b + 1: lo = f16((x - f32(hi)) * 1024)
// Preserves ~21-bit IEEE precision (4096x better than plain FP16, zero subnormal loss for |x| >= 2^-14)
// while fitting hi & lo into adjacent columns (2*c, 2*c+1) of the SAME mma.m16n8k16 instruction!
__global__ void __launch_bounds__(256)
f32_to_f16_pair_vec4_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, uint32_t dim) {
    const uint32_t b = blockIdx.y;
    const uint32_t idx = (blockIdx.x * 256u + threadIdx.x) * 4u;
    const float* srow = src + static_cast<size_t>(b) * dim;
    uint16_t* dhi = dst + static_cast<size_t>(b * 2u) * dim;
    uint16_t* dlo = dst + static_cast<size_t>(b * 2u + 1u) * dim;
    if (idx + 3u < dim) {
        const float4 v = *reinterpret_cast<const float4*>(srow + idx);
        auto cl = [](float f) -> float { return fminf(fmaxf(f, -65504.0f), 65504.0f); };
        const float x0 = cl(v.x), x1 = cl(v.y), x2 = cl(v.z), x3 = cl(v.w);
        const __half2 h0 = __floats2half2_rn(x0, x1);
        const __half2 h1 = __floats2half2_rn(x2, x3);
        const float2 hf0 = __half22float2(h0);
        const float2 hf1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(cl((x0 - hf0.x) * 1024.0f), cl((x1 - hf0.y) * 1024.0f));
        const __half2 l1 = __floats2half2_rn(cl((x2 - hf1.x) * 1024.0f), cl((x3 - hf1.y) * 1024.0f));
        *reinterpret_cast<uint2*>(dhi + idx) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1));
        *reinterpret_cast<uint2*>(dlo + idx) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&l0),
            *reinterpret_cast<const uint32_t*>(&l1));
        return;
    }
    for (uint32_t i = idx; i < dim; ++i) {
        uint16_t hi = 0u, lo = 0u;
        f32_to_f16_pair_u16(srow[i], hi, lo);
        dhi[i] = hi;
        dlo[i] = lo;
    }
}

// Deterministic router-order weighted partial reduction (zero atomicAdd!).
// Sums k = 0..topk-1 strictly in router order using pair_pos[tok * topk + k] (when HasPairPos=true)
// or direct p = tok * topk + k (when HasPairPos=false).
template <bool ZeroOut, bool HasPairPos>
__global__ void __launch_bounds__(256)
mxfp4_reduce_topk_partials_batch_kernel(const float* __restrict__ partial,
                                        const float* __restrict__ topk_weights,
                                        const uint32_t* __restrict__ pair_pos,
                                        float* __restrict__ out,
                                        uint32_t batch,
                                        uint32_t topk,
                                        uint32_t latent_dim) {
    const uint32_t row = blockIdx.x * 256u + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (row >= latent_dim || tok >= batch) return;
    const size_t out_idx = static_cast<size_t>(tok) * latent_dim + row;
    float sum = ZeroOut ? 0.0f : out[out_idx];
    const size_t base = static_cast<size_t>(tok) * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint32_t p = HasPairPos ? pair_pos[base + k] : static_cast<uint32_t>(base + k);
        sum = fmaf(partial[static_cast<size_t>(p) * latent_dim + row], topk_weights[base + k], sum);
    }
    out[out_idx] = sum;
}

// Tiny helper for EXTENSA_M5_DECODE_MOE_MODE=legacy on grouped inputs: reconstructs per-row slot_ptrs
// in original router order [batch * topk] so mxfp4_experts_topk_decode runs bit-identically per row.
__global__ void __launch_bounds__(256)
legacy_reconstruct_row_slots_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ unique_off,
                                    const uint32_t* __restrict__ unique_cnt,
                                    uint32_t max_unique,
                                    const uint32_t* __restrict__ num_unique_dev,
                                    const uint32_t* __restrict__ pair_pos,
                                    uint32_t total_pairs,
                                    const uint8_t** __restrict__ tmp_pair_slots,
                                    const uint8_t** __restrict__ out_row_slots) {
    const uint32_t tid = threadIdx.x;
    const uint32_t U = num_unique_dev ? min(*num_unique_dev, max_unique) : max_unique;
    for (uint32_t u = tid; u < U; u += 256u) {
        const uint8_t* sl = unique_slots[u];
        const uint32_t off = unique_off[u];
        const uint32_t cnt = unique_cnt[u];
        for (uint32_t i = 0u; i < cnt; ++i) {
            tmp_pair_slots[off + i] = sl;
        }
    }
    __syncthreads();
    for (uint32_t orig = tid; orig < total_pairs; orig += 256u) {
        const uint32_t p = pair_pos ? pair_pos[orig] : orig;
        out_row_slots[orig] = tmp_pair_slots[p];
    }
}

// =============================================================================
// Path B1: Unified FP16-TC W4A16 Grouped MoE Kernels (B = 1..32)
//   - W1 + fused Clamped ReLU^2 -> inter_f16 (0% dead lanes on L=768, 1536)
//   - W2 -> partial_f32 (0% dead lanes on I=4096, 7168; zero atomicAdd)
//   - Requires latent_dim % 64 == 0 and expert_hidden_dim % 64 == 0.
// =============================================================================

template <bool IsGrouped, bool TwoN>
__global__ void __launch_bounds__(128, TwoN ? 6 : 8)
mxfp4_w1_act_f16tc_kernel(const uint8_t* const* __restrict__ slots,
                          const uint32_t* __restrict__ unique_off,
                          const uint32_t* __restrict__ unique_cnt,
                          const uint32_t* __restrict__ pair_tok,
                          const uint16_t* __restrict__ x_f16,
                          uint16_t* __restrict__ inter_f16,
                          uint32_t latent_dim,
                          uint32_t expert_hidden_dim,
                          uint64_t w1_data_off,
                          uint64_t w1_scale_off,
                          float clamp_scale,
                          float inv_clamp_scale,
                          const uint32_t* __restrict__ num_unique_dev) {
    const uint32_t u_idx = blockIdx.y;
    if constexpr (IsGrouped) {
        if (num_unique_dev && u_idx >= *num_unique_dev) return;
    }
    const uint32_t cnt = IsGrouped ? unique_cnt[u_idx] : 1u;
    if (cnt == 0u) return;
    const uint32_t off = IsGrouped ? unique_off[u_idx] : u_idx;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < expert_hidden_dim);
    const bool r1_ok = (r1 < expert_hidden_dim);
    const uint32_t r0_s = r0_ok ? r0 : (expert_hidden_dim - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (expert_hidden_dim - 1u);

    const uint32_t n_pairs = latent_dim >> 6;  // K / 64 (Nano: 12 -> 3 iters/warp; Flash: 24 -> 6 iters/warp)
    const uint32_t num_groups = latent_dim >> 5;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = slots[u_idx];
    const uint32_t r0_w_base = static_cast<uint32_t>(w1_data_off) + r0_s * (latent_dim >> 1) + (c << 3);
    const uint32_t r1_w_base = static_cast<uint32_t>(w1_data_off) + r1_s * (latent_dim >> 1) + (c << 3);
    const uint32_t r0_s_base = static_cast<uint32_t>(w1_scale_off) + r0_s * num_groups;
    const uint32_t r1_s_base = static_cast<uint32_t>(w1_scale_off) + r1_s * num_groups;

    constexpr uint32_t kTileTok = TwoN ? 8u : 4u;
    __shared__ uint32_t s_tok[kTileTok];
    __shared__ float s_red[TwoN ? 2u : 1u][4][4][32];  // 2 KiB (TwoN=0) or 4 KiB (TwoN=1), 0 bank conflicts!

    const uint32_t tok_slot0 = g >> 1;
    const uint32_t is_lo0 = g & 1u;

    for (uint32_t t0 = 0u; t0 < cnt; t0 += kTileTok) {
        const uint32_t tc = (cnt - t0 < kTileTok) ? (cnt - t0) : kTileTok;
        if constexpr (IsGrouped) {
            if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
            __syncthreads();
        }
        const bool run_n1 = TwoN && (tc > 4u);
        const uint16_t* x_g0 = IsGrouped
                                   ? ((tok_slot0 < tc) ? (x_f16 + static_cast<size_t>(s_tok[tok_slot0] * 2u + is_lo0) * latent_dim) : nullptr)
                                   : ((g < 2u) ? (x_f16 + static_cast<size_t>(g) * latent_dim) : nullptr);
        const uint16_t* x_g1 = (TwoN && IsGrouped && (tok_slot0 + 4u < tc))
                                   ? (x_f16 + static_cast<size_t>(s_tok[tok_slot0 + 4u] * 2u + is_lo0) * latent_dim)
                                   : nullptr;

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
        for (uint32_t kp = warp; kp < n_pairs; kp += 4u) {
            const uint32_t kp32 = kp << 5;
            const uint2 q0 = l2::ld_stream_u2<l2::Evict::first>(slot + (r0_w_base + kp32), pol);
            const uint2 q1 = l2::ld_stream_u2<l2::Evict::first>(slot + (r1_w_base + kp32), pol);
            const uint16_t sc0_pair = __ldg(reinterpret_cast<const uint16_t*>(slot + (r0_s_base + (kp << 1))));
            const uint16_t sc1_pair = __ldg(reinterpret_cast<const uint16_t*>(slot + (r1_s_base + (kp << 1))));

            uint32_t w0_a, w0_b, w1_a, w1_b;
            split_64k_sector(q0, g, c, w0_a, w0_b);
            split_64k_sector(q1, g, c, w1_a, w1_b);

            const float sc0_a = ue8m0_to_f32(static_cast<uint8_t>(sc0_pair & 0xFFu));
            const float sc1_a = ue8m0_to_f32(static_cast<uint8_t>(sc1_pair & 0xFFu));
            const float sc0_b = ue8m0_to_f32(static_cast<uint8_t>(sc0_pair >> 8));
            const float sc1_b = ue8m0_to_f32(static_cast<uint8_t>(sc1_pair >> 8));

            const uint32_t k0 = (kp << 6) + (c << 3);
            mxfp4_f16tc_group32_step<false, TwoN>(d0, d1, w0_a, w1_a, sc0_a, sc1_a, x_g0, x_g1, k0, run_n1);
            mxfp4_f16tc_group32_step<false, TwoN>(d0, d1, w0_b, w1_b, sc0_b, sc1_b, x_g0, x_g1, k0 + 32u, run_n1);
        }

#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            s_red[0][warp][v][lane] = d0[v];
        }
        if constexpr (TwoN) {
            if (run_n1) {
#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) {
                    s_red[1][warp][v][lane] = d1[v];
                }
            }
        }
        __syncthreads();

        if (warp == 0u || (TwoN && run_n1 && warp == 1u)) {
            const uint32_t s_idx = (TwoN && warp == 1u) ? 1u : 0u;
            const uint32_t tok_idx = s_idx * 4u + c;

            // Fixed binary tree reduction order matching B=1 and B=2..32 bit-identically.
            // (v0, v1) = (hi, lo*1024) for r0; (v2, v3) = (hi, lo*1024) for r1.
            const float v0 = (s_red[s_idx][0][0][lane] + s_red[s_idx][1][0][lane]) +
                             (s_red[s_idx][2][0][lane] + s_red[s_idx][3][0][lane]);
            const float v1 = (s_red[s_idx][0][1][lane] + s_red[s_idx][1][1][lane]) +
                             (s_red[s_idx][2][1][lane] + s_red[s_idx][3][1][lane]);
            const float v2 = (s_red[s_idx][0][2][lane] + s_red[s_idx][1][2][lane]) +
                             (s_red[s_idx][2][2][lane] + s_red[s_idx][3][2][lane]);
            const float v3 = (s_red[s_idx][0][3][lane] + s_red[s_idx][1][3][lane]) +
                             (s_red[s_idx][2][3][lane] + s_red[s_idx][3][3][lane]);

            if (tok_idx < tc) {
                const size_t p_idx = static_cast<size_t>(off + t0 + tok_idx);
                if (r0_ok) {
                    const float act0 = clamped_relu2_f32(fmaf(v1, 1.0f / 1024.0f, v0), clamp_scale, inv_clamp_scale);
                    uint16_t h0 = 0u, l0 = 0u;
                    f32_to_f16_pair_u16(act0, h0, l0);
                    inter_f16[(p_idx * 2u + 0u) * expert_hidden_dim + r0] = h0;
                    inter_f16[(p_idx * 2u + 1u) * expert_hidden_dim + r0] = l0;
                }
                if (r1_ok) {
                    const float act1 = clamped_relu2_f32(fmaf(v3, 1.0f / 1024.0f, v2), clamp_scale, inv_clamp_scale);
                    uint16_t h1 = 0u, l1 = 0u;
                    f32_to_f16_pair_u16(act1, h1, l1);
                    inter_f16[(p_idx * 2u + 0u) * expert_hidden_dim + r1] = h1;
                    inter_f16[(p_idx * 2u + 1u) * expert_hidden_dim + r1] = l1;
                }
            }
        }
        if constexpr (IsGrouped) {
            if (t0 + kTileTok < cnt) __syncthreads();
        }
    }
}

template <bool IsGrouped, bool HalfTile, bool TwoN>
__global__ void __launch_bounds__(128, TwoN ? 6 : 8)
mxfp4_w2_partial_f16tc_kernel(const uint8_t* const* __restrict__ slots,
                              const uint32_t* __restrict__ unique_off,
                              const uint32_t* __restrict__ unique_cnt,
                              const uint16_t* __restrict__ inter_f16,
                              float* __restrict__ partial_f32,
                              uint32_t latent_dim,
                              uint32_t expert_hidden_dim,
                              uint64_t w2_data_off,
                              uint64_t w2_scale_off,
                              const uint32_t* __restrict__ num_unique_dev) {
    const uint32_t u_idx = blockIdx.y;
    if constexpr (IsGrouped) {
        if (num_unique_dev && u_idx >= *num_unique_dev) return;
    }
    const uint32_t cnt = IsGrouped ? unique_cnt[u_idx] : 1u;
    if (cnt == 0u) return;
    const uint32_t off = IsGrouped ? unique_off[u_idx] : u_idx;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = blockIdx.x * (HalfTile ? 8u : 16u);
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < latent_dim);
    const bool r1_ok = !HalfTile && (r1 < latent_dim);
    const uint32_t r0_s = r0_ok ? r0 : (latent_dim - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (latent_dim - 1u);

    const uint32_t n_pairs = expert_hidden_dim >> 6;  // Nano: 64 -> 16 iters/warp; Flash: 112 -> 28 iters/warp
    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint8_t* slot = slots[u_idx];
    const uint32_t r0_w_base = static_cast<uint32_t>(w2_data_off) + r0_s * (expert_hidden_dim >> 1) + (c << 3);
    const uint32_t r1_w_base = HalfTile ? 0u : (static_cast<uint32_t>(w2_data_off) + r1_s * (expert_hidden_dim >> 1) + (c << 3));
    const uint32_t r0_s_base = static_cast<uint32_t>(w2_scale_off) + r0_s * num_groups;
    const uint32_t r1_s_base = HalfTile ? 0u : (static_cast<uint32_t>(w2_scale_off) + r1_s * num_groups);

    constexpr uint32_t kTileTok = TwoN ? 8u : 4u;
    constexpr uint32_t kV = HalfTile ? 2u : 4u;
    __shared__ float s_red[TwoN ? 2u : 1u][4][kV][32];

    const uint32_t tok_slot0 = g >> 1;
    const uint32_t is_lo0 = g & 1u;

    for (uint32_t t0 = 0u; t0 < cnt; t0 += kTileTok) {
        const uint32_t tc = (cnt - t0 < kTileTok) ? (cnt - t0) : kTileTok;
        const bool run_n1 = TwoN && (tc > 4u);
        const uint16_t* h_g0 = (tok_slot0 < tc)
                                   ? (inter_f16 + static_cast<size_t>((off + t0 + tok_slot0) * 2u + is_lo0) * expert_hidden_dim)
                                   : nullptr;
        const uint16_t* h_g1 = (TwoN && (tok_slot0 + 4u < tc))
                                   ? (inter_f16 + static_cast<size_t>((off + t0 + tok_slot0 + 4u) * 2u + is_lo0) * expert_hidden_dim)
                                   : nullptr;

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
        for (uint32_t kp = warp; kp < n_pairs; kp += 4u) {
            const uint32_t kp32 = kp << 5;
            const uint2 q0 = l2::ld_stream_u2<l2::Evict::first>(slot + (r0_w_base + kp32), pol);
            const uint2 q1 = HalfTile ? make_uint2(0u, 0u)
                                      : l2::ld_stream_u2<l2::Evict::first>(slot + (r1_w_base + kp32), pol);
            const uint16_t sc0_pair = __ldg(reinterpret_cast<const uint16_t*>(slot + (r0_s_base + (kp << 1))));
            const uint16_t sc1_pair = HalfTile ? 0u : __ldg(reinterpret_cast<const uint16_t*>(slot + (r1_s_base + (kp << 1))));

            uint32_t w0_a, w0_b, w1_a = 0u, w1_b = 0u;
            split_64k_sector(q0, g, c, w0_a, w0_b);
            if constexpr (!HalfTile) {
                split_64k_sector(q1, g, c, w1_a, w1_b);
            }

            const float sc0_a = ue8m0_to_f32(static_cast<uint8_t>(sc0_pair & 0xFFu));
            const float sc1_a = HalfTile ? 0.0f : ue8m0_to_f32(static_cast<uint8_t>(sc1_pair & 0xFFu));
            const float sc0_b = ue8m0_to_f32(static_cast<uint8_t>(sc0_pair >> 8));
            const float sc1_b = HalfTile ? 0.0f : ue8m0_to_f32(static_cast<uint8_t>(sc1_pair >> 8));

            const uint32_t k0 = (kp << 6) + (c << 3);
            mxfp4_f16tc_group32_step<HalfTile, TwoN>(d0, d1, w0_a, w1_a, sc0_a, sc1_a, h_g0, h_g1, k0, run_n1);
            mxfp4_f16tc_group32_step<HalfTile, TwoN>(d0, d1, w0_b, w1_b, sc0_b, sc1_b, h_g0, h_g1, k0 + 32u, run_n1);
        }

#pragma unroll
        for (uint32_t v = 0u; v < kV; ++v) {
            s_red[0][warp][v][lane] = d0[v];
        }
        if constexpr (TwoN) {
            if (run_n1) {
#pragma unroll
                for (uint32_t v = 0u; v < kV; ++v) {
                    s_red[1][warp][v][lane] = d1[v];
                }
            }
        }
        __syncthreads();

        if (warp == 0u || (TwoN && run_n1 && warp == 1u)) {
            const uint32_t s_idx = (TwoN && warp == 1u) ? 1u : 0u;
            const uint32_t tok_idx = s_idx * 4u + c;

            const float v0 = (s_red[s_idx][0][0][lane] + s_red[s_idx][1][0][lane]) +
                             (s_red[s_idx][2][0][lane] + s_red[s_idx][3][0][lane]);
            const float v1 = (s_red[s_idx][0][1][lane] + s_red[s_idx][1][1][lane]) +
                             (s_red[s_idx][2][1][lane] + s_red[s_idx][3][1][lane]);
            if (r0_ok && tok_idx < tc) {
                partial_f32[static_cast<size_t>(off + t0 + tok_idx) * latent_dim + r0] =
                    fmaf(v1, 1.0f / 1024.0f, v0);
            }
            if constexpr (!HalfTile) {
                const float v2 = (s_red[s_idx][0][2][lane] + s_red[s_idx][1][2][lane]) +
                                 (s_red[s_idx][2][2][lane] + s_red[s_idx][3][2][lane]);
                const float v3 = (s_red[s_idx][0][3][lane] + s_red[s_idx][1][3][lane]) +
                                 (s_red[s_idx][2][3][lane] + s_red[s_idx][3][3][lane]);
                if (r1_ok && tok_idx < tc) {
                    partial_f32[static_cast<size_t>(off + t0 + tok_idx) * latent_dim + r1] =
                        fmaf(v3, 1.0f / 1024.0f, v2);
                }
            }
        }
        if constexpr (IsGrouped) {
            if (t0 + kTileTok < cnt) __syncthreads();
        }
    }
}

// =============================================================================
// Path B2 Fallback: Pure FP32 SIMT-v2 W4A16 (hoisted E2M1->FP32, tiled SMEM x/inter,
// 0% dead lanes on W1/W2, zero atomicAdd, bit-identical across B=1..32!)
// =============================================================================

// W1 SIMT-v2: Grid (ceil(I / 32), num_unique), Block 256 (32 sub-warps of 8 lanes = 32 rows/CTA).
// 0% dead lanes on Nano (24 groups / 8 = 3) and Flash (48 groups / 8 = 6).
// Stages 8 groups (256 floats) x up to 8 tokens in 8 KiB SMEM, hoisting E2M1->FP32 unpack OUTSIDE token loop.
template <bool IsGrouped>
__global__ void __launch_bounds__(256)
mxfp4_w1_act_simt_v2_kernel(const uint8_t* const* __restrict__ slots,
                            const uint32_t* __restrict__ unique_off,
                            const uint32_t* __restrict__ unique_cnt,
                            const uint32_t* __restrict__ pair_tok,
                            const float* __restrict__ x_f32,
                            float* __restrict__ inter_f32,
                            uint32_t latent_dim,
                            uint32_t expert_hidden_dim,
                            uint64_t w1_data_off,
                            uint64_t w1_scale_off,
                            float clamp_scale,
                            float inv_clamp_scale,
                            const uint32_t* __restrict__ num_unique_dev) {
    const uint32_t u_idx = blockIdx.y;
    if constexpr (IsGrouped) {
        if (num_unique_dev && u_idx >= *num_unique_dev) return;
    }
    const uint32_t cnt = IsGrouped ? unique_cnt[u_idx] : 1u;
    if (cnt == 0u) return;
    const uint32_t off = IsGrouped ? unique_off[u_idx] : u_idx;

    const uint32_t tid = threadIdx.x;
    const uint32_t sub_warp = tid >> 3;   // 0..31 -> 32 output rows per CTA
    const uint32_t sub_lane = tid & 7u;   // 0..7  -> 8 lanes per row (0% dead lanes on 24/48 groups!)
    const uint32_t row = blockIdx.x * 32u + sub_warp;
    const bool row_ok = (row < expert_hidden_dim);
    const uint32_t row_s = row_ok ? row : (expert_hidden_dim - 1u);

    const uint32_t num_groups = latent_dim >> 5;
    const uint64_t pol = l2::policy<l2::Evict::first>();
    const uint8_t* slot = slots[u_idx];
    const uint4* w_row = reinterpret_cast<const uint4*>(
        slot + w1_data_off + static_cast<size_t>(row_s) * (latent_dim >> 1));
    const uint8_t* s_row = slot + w1_scale_off + static_cast<size_t>(row_s) * num_groups;

    constexpr uint32_t kTokTile = 8u;
    constexpr uint32_t kGrpTile = 8u;                 // 8 groups = 256 floats = 64 float4 per token
    __shared__ uint32_t s_tok[kTokTile];
    __shared__ float4 s_x4[kTokTile][kGrpTile * 8u];  // 8 * 64 * 16 B = 8 KiB SMEM

    for (uint32_t t0 = 0u; t0 < cnt; t0 += kTokTile) {
        const uint32_t tc = (cnt - t0 < kTokTile) ? (cnt - t0) : kTokTile;
        if constexpr (IsGrouped) {
            if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
            __syncthreads();
        }

        float acc[kTokTile] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (uint32_t g0 = 0u; g0 < num_groups; g0 += kGrpTile) {
            const uint32_t ng = (num_groups - g0 < kGrpTile) ? (num_groups - g0) : kGrpTile;
            const uint32_t tile_f4 = ng << 3;  // ng * 8 float4
            const uint32_t total_f4 = tc * tile_f4;
            for (uint32_t idx = tid; idx < total_f4; idx += 256u) {
                const uint32_t ti = idx / tile_f4;
                const uint32_t f4i = idx - ti * tile_f4;
                const uint32_t tok = IsGrouped ? s_tok[ti] : 0u;
                const float4* src4 = reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(tok) * latent_dim) + (g0 << 3);
                s_x4[ti][f4i] = __ldg(src4 + f4i);
            }
            __syncthreads();

            if (row_ok && sub_lane < ng) {
                const uint32_t g = g0 + sub_lane;
                const uint4 q = l2::ld_stream<l2::Evict::first>(w_row + g, pol);
                const float sc = ue8m0_to_f32(__ldg(s_row + g));
                const uint32_t words[4] = {q.x, q.y, q.z, q.w};
                float gsum[kTokTile] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w = words[wi];
                    // Hoisted E2M1 -> FP32 unpack ONCE for all tc tokens!
                    const float2 p0 = e2m1x2_to_f32x2(static_cast<uint8_t>(w & 0xFFu));
                    const float2 p1 = e2m1x2_to_f32x2(static_cast<uint8_t>((w >> 8) & 0xFFu));
                    const float2 p2 = e2m1x2_to_f32x2(static_cast<uint8_t>((w >> 16) & 0xFFu));
                    const float2 p3 = e2m1x2_to_f32x2(static_cast<uint8_t>(w >> 24));
                    const uint32_t x_off = (sub_lane << 3) + static_cast<uint32_t>(wi) * 2u;

#pragma unroll
                    for (uint32_t ti = 0u; ti < kTokTile; ++ti) {
                        if (ti >= tc) break;
                        const float4 a0 = s_x4[ti][x_off + 0u];
                        const float4 a1 = s_x4[ti][x_off + 1u];
                        float s = gsum[ti];
                        s = fmaf(p0.x, a0.x, s);
                        s = fmaf(p0.y, a0.y, s);
                        s = fmaf(p1.x, a0.z, s);
                        s = fmaf(p1.y, a0.w, s);
                        s = fmaf(p2.x, a1.x, s);
                        s = fmaf(p2.y, a1.y, s);
                        s = fmaf(p3.x, a1.z, s);
                        s = fmaf(p3.y, a1.w, s);
                        gsum[ti] = s;
                    }
                }
#pragma unroll
                for (uint32_t ti = 0u; ti < kTokTile; ++ti) {
                    if (ti >= tc) break;
                    acc[ti] = fmaf(gsum[ti], sc, acc[ti]);
                }
            }
            if (g0 + kGrpTile < num_groups) __syncthreads();
        }

        if (row_ok) {
#pragma unroll
            for (uint32_t ti = 0u; ti < kTokTile; ++ti) {
                if (ti >= tc) break;
                const float v = subwarp8_sum(acc[ti]);
                if (sub_lane == 0u) {
                    inter_f32[static_cast<size_t>(off + t0 + ti) * expert_hidden_dim + row] =
                        clamped_relu2_f32(v, clamp_scale, inv_clamp_scale);
                }
            }
        }
        if constexpr (IsGrouped) {
            if (t0 + kTokTile < cnt) __syncthreads();
        }
    }
}

// W2 SIMT-v2: Grid (ceil(L / 8), num_unique), Block 256 (8 warps of 32 lanes = 8 rows/CTA).
// Stages 32 groups (1024 floats) x up to 4 tokens in 16 KiB SMEM, hoisting E2M1->FP32 unpack OUTSIDE token loop.
// Zero atomicAdd: writes partial_f32[pair_idx, row] for deterministic router-order reduction.
template <bool IsGrouped>
__global__ void __launch_bounds__(256)
mxfp4_w2_partial_simt_v2_kernel(const uint8_t* const* __restrict__ slots,
                                const uint32_t* __restrict__ unique_off,
                                const uint32_t* __restrict__ unique_cnt,
                                const float* __restrict__ inter_f32,
                                float* __restrict__ partial_f32,
                                uint32_t latent_dim,
                                uint32_t expert_hidden_dim,
                                uint64_t w2_data_off,
                                uint64_t w2_scale_off,
                                const uint32_t* __restrict__ num_unique_dev) {
    const uint32_t u_idx = blockIdx.y;
    if constexpr (IsGrouped) {
        if (num_unique_dev && u_idx >= *num_unique_dev) return;
    }
    const uint32_t cnt = IsGrouped ? unique_cnt[u_idx] : 1u;
    if (cnt == 0u) return;
    const uint32_t off = IsGrouped ? unique_off[u_idx] : u_idx;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const bool row_ok = (row < latent_dim);
    const uint32_t row_s = row_ok ? row : (latent_dim - 1u);

    const uint32_t num_groups = expert_hidden_dim >> 5;
    const uint64_t pol = l2::policy<l2::Evict::first>();
    const uint8_t* slot = slots[u_idx];
    const uint4* w_row = reinterpret_cast<const uint4*>(
        slot + w2_data_off + static_cast<size_t>(row_s) * (expert_hidden_dim >> 1));
    const uint8_t* s_row = slot + w2_scale_off + static_cast<size_t>(row_s) * num_groups;

    constexpr uint32_t kTokTile = 4u;
    constexpr uint32_t kGrpTile = 32u;                // 32 groups = 1024 floats = 256 float4 per token
    __shared__ float4 s_h4[kTokTile][kGrpTile * 8u];  // 4 * 256 * 16 B = 16 KiB SMEM

    for (uint32_t t0 = 0u; t0 < cnt; t0 += kTokTile) {
        const uint32_t tc = (cnt - t0 < kTokTile) ? (cnt - t0) : kTokTile;
        float acc[kTokTile] = {0.f, 0.f, 0.f, 0.f};

        for (uint32_t g0 = 0u; g0 < num_groups; g0 += kGrpTile) {
            const uint32_t ng = (num_groups - g0 < kGrpTile) ? (num_groups - g0) : kGrpTile;
            const uint32_t tile_f4 = ng << 3;
            const uint32_t total_f4 = tc * tile_f4;
            for (uint32_t idx = tid; idx < total_f4; idx += 256u) {
                const uint32_t ti = idx / tile_f4;
                const uint32_t f4i = idx - ti * tile_f4;
                const float4* src4 = reinterpret_cast<const float4*>(
                    inter_f32 + static_cast<size_t>(off + t0 + ti) * expert_hidden_dim) + (g0 << 3);
                s_h4[ti][f4i] = __ldg(src4 + f4i);
            }
            __syncthreads();

            if (row_ok && lane < ng) {
                const uint32_t g = g0 + lane;
                const uint4 q = l2::ld_stream<l2::Evict::first>(w_row + g, pol);
                const float sc = ue8m0_to_f32(__ldg(s_row + g));
                const uint32_t words[4] = {q.x, q.y, q.z, q.w};
                float gsum[kTokTile] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w = words[wi];
                    const float2 p0 = e2m1x2_to_f32x2(static_cast<uint8_t>(w & 0xFFu));
                    const float2 p1 = e2m1x2_to_f32x2(static_cast<uint8_t>((w >> 8) & 0xFFu));
                    const float2 p2 = e2m1x2_to_f32x2(static_cast<uint8_t>((w >> 16) & 0xFFu));
                    const float2 p3 = e2m1x2_to_f32x2(static_cast<uint8_t>(w >> 24));
                    const uint32_t h_off = (lane << 3) + static_cast<uint32_t>(wi) * 2u;

#pragma unroll
                    for (uint32_t ti = 0u; ti < kTokTile; ++ti) {
                        if (ti >= tc) break;
                        const float4 a0 = s_h4[ti][h_off + 0u];
                        const float4 a1 = s_h4[ti][h_off + 1u];
                        float s = gsum[ti];
                        s = fmaf(p0.x, a0.x, s);
                        s = fmaf(p0.y, a0.y, s);
                        s = fmaf(p1.x, a0.z, s);
                        s = fmaf(p1.y, a0.w, s);
                        s = fmaf(p2.x, a1.x, s);
                        s = fmaf(p2.y, a1.y, s);
                        s = fmaf(p3.x, a1.z, s);
                        s = fmaf(p3.y, a1.w, s);
                        gsum[ti] = s;
                    }
                }
#pragma unroll
                for (uint32_t ti = 0u; ti < kTokTile; ++ti) {
                    if (ti >= tc) break;
                    acc[ti] = fmaf(gsum[ti], sc, acc[ti]);
                }
            }
            if (g0 + kGrpTile < num_groups) __syncthreads();
        }

        if (row_ok) {
#pragma unroll
            for (uint32_t ti = 0u; ti < kTokTile; ++ti) {
                if (ti >= tc) break;
                const float v = warp32_sum(acc[ti]);
                if (lane == 0u) {
                    partial_f32[static_cast<size_t>(off + t0 + ti) * latent_dim + row] = v;
                }
            }
        }
        if constexpr (IsGrouped) {
            if (t0 + kTokTile < cnt) __syncthreads();
        }
    }
}

inline MxFp4DecodeMoeMode resolve_mode(int mode_override) {
    if (mode_override >= 0 && mode_override <= 2) {
        return static_cast<MxFp4DecodeMoeMode>(mode_override);
    }
    return mxfp4_decode_moe_mode();
}

}  // namespace

MxFp4DecodeMoeMode mxfp4_decode_moe_mode() {
    if (const char* env_v = std::getenv("EXTENSA_M5_DECODE_MOE_MODE"); env_v && env_v[0] != '\0') {
        const std::string s = to_lower_ascii(env_v);
        if (s == "f16tc" || s == "tc" || s == "1") return MxFp4DecodeMoeMode::F16Tc;
        if (s == "simt_v2" || s == "simt" || s == "b2" || s == "fp32") return MxFp4DecodeMoeMode::SimtV2;
        if (s == "legacy" || s == "0" || s == "portable") return MxFp4DecodeMoeMode::Legacy;
    }
    return (query_device_cc() >= 80) ? MxFp4DecodeMoeMode::F16Tc : MxFp4DecodeMoeMode::SimtV2;
}

const char* mxfp4_decode_moe_mode_name(MxFp4DecodeMoeMode mode) {
    switch (mode) {
        case MxFp4DecodeMoeMode::F16Tc: return "f16tc";
        case MxFp4DecodeMoeMode::SimtV2: return "simt_v2";
        case MxFp4DecodeMoeMode::Legacy: return "legacy";
    }
    return "unknown";
}

uint64_t mxfp4_decode_tc_scratch_bytes(uint32_t batch,
                                       uint32_t total_pairs,
                                       uint32_t latent_dim,
                                       uint32_t expert_hidden_dim) {
    const uint64_t x_f16_b = align256(static_cast<uint64_t>(batch) * 2ull * latent_dim * sizeof(uint16_t));
    const uint64_t inter_f16_b = align256(static_cast<uint64_t>(total_pairs) * 2ull * expert_hidden_dim * sizeof(uint16_t));
    const uint64_t inter_f32_b = align256(static_cast<uint64_t>(total_pairs) * expert_hidden_dim * sizeof(float));
    const uint64_t partial_f32_b = align256(static_cast<uint64_t>(total_pairs) * latent_dim * sizeof(float));
    const uint64_t slot_tmp_b = align256(static_cast<uint64_t>(total_pairs) * sizeof(const uint8_t*)) * 2ull;

    const uint64_t f16tc_need = x_f16_b + inter_f16_b + partial_f32_b;
    const uint64_t simt_need = inter_f32_b + partial_f32_b;
    const uint64_t topk = (batch > 0u) ? ((total_pairs + batch - 1u) / batch) : total_pairs;
    const uint64_t legacy_need = slot_tmp_b + mxfp4_decode_scratch_bytes(topk, latent_dim, expert_hidden_dim);
    return std::max({f16tc_need, simt_need, legacy_need});
}

bool mxfp4_experts_decode_tc(const uint8_t* const* slot_ptrs_dev,
                             const float* weights_dev,
                             const float* x_dev,
                             void* scratch_dev,
                             float* out_dev,
                             uint32_t topk,
                             const MxFp4ExpertLayout& layout,
                             float clamp_scale,
                             void* stream,
                             std::string& err,
                             bool zero_out,
                             int mode_override) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (topk == 0u) {
        if (zero_out && layout.latent_dim > 0u) {
            const cudaError_t e = cudaMemsetAsync(
                out_dev, 0, static_cast<size_t>(layout.latent_dim) * sizeof(float), cs);
            if (e != cudaSuccess) {
                err = std::string("mxfp4_experts_decode_tc memset: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }
    if ((layout.latent_dim & 31u) != 0u || (layout.expert_hidden_dim & 31u) != 0u ||
        layout.latent_dim == 0u || layout.expert_hidden_dim == 0u) {
        err = "mxfp4_experts_decode_tc requires latent_dim and expert_hidden_dim > 0 and % 32 == 0";
        return false;
    }
    if (!(clamp_scale > 0.0f)) {
        err = "mxfp4_experts_decode_tc requires clamp_scale > 0";
        return false;
    }

    MxFp4DecodeMoeMode mode = resolve_mode(mode_override);
    if (mode == MxFp4DecodeMoeMode::Legacy) {
        return mxfp4_experts_topk_decode(slot_ptrs_dev, weights_dev, x_dev, scratch_dev, out_dev,
                                         topk, layout, clamp_scale, stream, err,
                                         MxFp4Path::PortableW4A16, zero_out);
    }

    const bool aligned64 = ((layout.latent_dim & 63u) == 0u) && ((layout.expert_hidden_dim & 63u) == 0u);
    if (mode == MxFp4DecodeMoeMode::F16Tc && !aligned64) {
        mode = MxFp4DecodeMoeMode::SimtV2;
    }

    auto* base = static_cast<uint8_t*>(scratch_dev);
    const float inv_clamp = 1.0f / clamp_scale;
    float* partial_f32 = nullptr;

    if (mode == MxFp4DecodeMoeMode::F16Tc) {
        const uint64_t x_f16_b = align256(2ull * static_cast<uint64_t>(layout.latent_dim) * sizeof(uint16_t));
        const uint64_t inter_f16_b = align256(static_cast<uint64_t>(topk) * 2ull * layout.expert_hidden_dim * sizeof(uint16_t));
        auto* x_f16 = reinterpret_cast<uint16_t*>(base);
        auto* inter_f16 = reinterpret_cast<uint16_t*>(base + x_f16_b);
        partial_f32 = reinterpret_cast<float*>(base + x_f16_b + inter_f16_b);

        const dim3 cvt_grid((layout.latent_dim + 1023u) >> 10, 1u);
        f32_to_f16_pair_vec4_kernel<<<cvt_grid, 256u, 0, cs>>>(x_dev, x_f16, layout.latent_dim);
        if (!check_cuda("f32_to_f16_pair_vec4_kernel(b1)", err)) return false;

        const dim3 grid_w1((layout.expert_hidden_dim + 15u) >> 4, topk);
        mxfp4_w1_act_f16tc_kernel<false, false><<<grid_w1, 128u, 0, cs>>>(
            slot_ptrs_dev, nullptr, nullptr, nullptr,
            x_f16, inter_f16,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w1_data_off, layout.w1_scale_off,
            clamp_scale, inv_clamp, nullptr);
        if (!check_cuda("mxfp4_w1_act_f16tc_kernel(b1)", err)) return false;

        // HalfTile=true (8 rows/CTA -> 96 * 10 = 960 CTAs on Nano) saturates 170 SMs at B=1.
        const dim3 grid_w2((layout.latent_dim + 7u) >> 3, topk);
        mxfp4_w2_partial_f16tc_kernel<false, true, false><<<grid_w2, 128u, 0, cs>>>(
            slot_ptrs_dev, nullptr, nullptr,
            inter_f16, partial_f32,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w2_data_off, layout.w2_scale_off, nullptr);
        if (!check_cuda("mxfp4_w2_partial_f16tc_kernel(b1)", err)) return false;
    } else {
        const uint64_t inter_f32_b = align256(static_cast<uint64_t>(topk) * layout.expert_hidden_dim * sizeof(float));
        auto* inter_f32 = reinterpret_cast<float*>(base);
        partial_f32 = reinterpret_cast<float*>(base + inter_f32_b);

        const dim3 grid_w1((layout.expert_hidden_dim + 31u) >> 5, topk);
        mxfp4_w1_act_simt_v2_kernel<false><<<grid_w1, 256u, 0, cs>>>(
            slot_ptrs_dev, nullptr, nullptr, nullptr,
            x_dev, inter_f32,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w1_data_off, layout.w1_scale_off,
            clamp_scale, inv_clamp, nullptr);
        if (!check_cuda("mxfp4_w1_act_simt_v2_kernel(b1)", err)) return false;

        const dim3 grid_w2((layout.latent_dim + 7u) >> 3, topk);
        mxfp4_w2_partial_simt_v2_kernel<false><<<grid_w2, 256u, 0, cs>>>(
            slot_ptrs_dev, nullptr, nullptr,
            inter_f32, partial_f32,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w2_data_off, layout.w2_scale_off, nullptr);
        if (!check_cuda("mxfp4_w2_partial_simt_v2_kernel(b1)", err)) return false;
    }

    const dim3 red_grid((layout.latent_dim + 255u) >> 8, 1u);
    if (zero_out) {
        mxfp4_reduce_topk_partials_batch_kernel<true, false><<<red_grid, 256u, 0, cs>>>(
            partial_f32, weights_dev, nullptr, out_dev, 1u, topk, layout.latent_dim);
    } else {
        mxfp4_reduce_topk_partials_batch_kernel<false, false><<<red_grid, 256u, 0, cs>>>(
            partial_f32, weights_dev, nullptr, out_dev, 1u, topk, layout.latent_dim);
    }
    return check_cuda("mxfp4_reduce_topk_partials_batch_kernel(b1)", err);
}

bool mxfp4_experts_grouped_decode_tc(const uint8_t* const* unique_slots_dev,
                                     const uint32_t* unique_off_dev,
                                     const uint32_t* unique_cnt_dev,
                                     uint32_t max_unique,
                                     const uint32_t* pair_tok_dev,
                                     const uint32_t* pair_pos_dev,
                                     const float* topk_weights_dev,
                                     const float* x_dev,
                                     void* scratch_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     uint32_t topk,
                                     const MxFp4ExpertLayout& layout,
                                     float clamp_scale,
                                     void* stream,
                                     std::string& err,
                                     bool zero_out,
                                     const uint32_t* num_unique_dev,
                                     int mode_override) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (batch == 0u || topk == 0u || max_unique == 0u) {
        if (zero_out && batch > 0u && layout.latent_dim > 0u) {
            const cudaError_t e = cudaMemsetAsync(
                out_dev, 0, static_cast<size_t>(batch) * layout.latent_dim * sizeof(float), cs);
            if (e != cudaSuccess) {
                err = std::string("mxfp4_experts_grouped_decode_tc memset: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }
    if ((layout.latent_dim & 31u) != 0u || (layout.expert_hidden_dim & 31u) != 0u ||
        layout.latent_dim == 0u || layout.expert_hidden_dim == 0u) {
        err = "mxfp4_experts_grouped_decode_tc requires latent_dim and expert_hidden_dim > 0 and % 32 == 0";
        return false;
    }
    if (!(clamp_scale > 0.0f)) {
        err = "mxfp4_experts_grouped_decode_tc requires clamp_scale > 0";
        return false;
    }

    const uint32_t total_pairs = batch * topk;
    auto* base = static_cast<uint8_t*>(scratch_dev);
    MxFp4DecodeMoeMode mode = resolve_mode(mode_override);

    if (mode == MxFp4DecodeMoeMode::Legacy) {
        const uint64_t slot_arr_b = align256(static_cast<uint64_t>(total_pairs) * sizeof(const uint8_t*));
        auto* tmp_pair_slots = reinterpret_cast<const uint8_t**>(base);
        auto* row_slots = reinterpret_cast<const uint8_t**>(base + slot_arr_b);
        void* row_scratch = base + slot_arr_b * 2ull;
        legacy_reconstruct_row_slots_kernel<<<1u, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, max_unique, num_unique_dev,
            pair_pos_dev, total_pairs, tmp_pair_slots, row_slots);
        if (!check_cuda("legacy_reconstruct_row_slots_kernel", err)) return false;

        for (uint32_t row = 0u; row < batch; ++row) {
            if (!mxfp4_experts_topk_decode(
                    row_slots + static_cast<size_t>(row) * topk,
                    topk_weights_dev + static_cast<size_t>(row) * topk,
                    x_dev + static_cast<size_t>(row) * layout.latent_dim,
                    row_scratch,
                    out_dev + static_cast<size_t>(row) * layout.latent_dim,
                    topk, layout, clamp_scale, stream, err,
                    MxFp4Path::PortableW4A16, zero_out)) {
                return false;
            }
        }
        return true;
    }

    const bool aligned64 = ((layout.latent_dim & 63u) == 0u) && ((layout.expert_hidden_dim & 63u) == 0u);
    if (mode == MxFp4DecodeMoeMode::F16Tc && !aligned64) {
        mode = MxFp4DecodeMoeMode::SimtV2;
    }

    const float inv_clamp = 1.0f / clamp_scale;
    float* partial_f32 = nullptr;

    if (mode == MxFp4DecodeMoeMode::F16Tc) {
        const uint64_t x_f16_b = align256(static_cast<uint64_t>(batch) * 2ull * layout.latent_dim * sizeof(uint16_t));
        const uint64_t inter_f16_b = align256(static_cast<uint64_t>(total_pairs) * 2ull * layout.expert_hidden_dim * sizeof(uint16_t));
        auto* x_f16 = reinterpret_cast<uint16_t*>(base);
        auto* inter_f16 = reinterpret_cast<uint16_t*>(base + x_f16_b);
        partial_f32 = reinterpret_cast<float*>(base + x_f16_b + inter_f16_b);

        const dim3 cvt_grid((layout.latent_dim + 1023u) >> 10, batch);
        f32_to_f16_pair_vec4_kernel<<<cvt_grid, 256u, 0, cs>>>(x_dev, x_f16, layout.latent_dim);
        if (!check_cuda("f32_to_f16_pair_vec4_kernel", err)) return false;

        const bool use_two_n = (batch > 4u);
        const dim3 grid_w1((layout.expert_hidden_dim + 15u) >> 4, max_unique);
        if (use_two_n) {
            mxfp4_w1_act_f16tc_kernel<true, true><<<grid_w1, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_f16, inter_f16,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w1_data_off, layout.w1_scale_off,
                clamp_scale, inv_clamp, num_unique_dev);
        } else {
            mxfp4_w1_act_f16tc_kernel<true, false><<<grid_w1, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_f16, inter_f16,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w1_data_off, layout.w1_scale_off,
                clamp_scale, inv_clamp, num_unique_dev);
        }
        if (!check_cuda("mxfp4_w1_act_f16tc_kernel(grouped)", err)) return false;

        if (batch == 1u) {
            const dim3 grid_w2((layout.latent_dim + 7u) >> 3, max_unique);
            mxfp4_w2_partial_f16tc_kernel<true, true, false><<<grid_w2, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev,
                inter_f16, partial_f32,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w2_data_off, layout.w2_scale_off, num_unique_dev);
        } else if (use_two_n) {
            const dim3 grid_w2((layout.latent_dim + 15u) >> 4, max_unique);
            mxfp4_w2_partial_f16tc_kernel<true, false, true><<<grid_w2, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev,
                inter_f16, partial_f32,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w2_data_off, layout.w2_scale_off, num_unique_dev);
        } else {
            const dim3 grid_w2((layout.latent_dim + 15u) >> 4, max_unique);
            mxfp4_w2_partial_f16tc_kernel<true, false, false><<<grid_w2, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev,
                inter_f16, partial_f32,
                layout.latent_dim, layout.expert_hidden_dim,
                layout.w2_data_off, layout.w2_scale_off, num_unique_dev);
        }
        if (!check_cuda("mxfp4_w2_partial_f16tc_kernel(grouped)", err)) return false;
    } else {
        const uint64_t inter_f32_b = align256(static_cast<uint64_t>(total_pairs) * layout.expert_hidden_dim * sizeof(float));
        auto* inter_f32 = reinterpret_cast<float*>(base);
        partial_f32 = reinterpret_cast<float*>(base + inter_f32_b);

        const dim3 grid_w1((layout.expert_hidden_dim + 31u) >> 5, max_unique);
        mxfp4_w1_act_simt_v2_kernel<true><<<grid_w1, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
            x_dev, inter_f32,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w1_data_off, layout.w1_scale_off,
            clamp_scale, inv_clamp, num_unique_dev);
        if (!check_cuda("mxfp4_w1_act_simt_v2_kernel(grouped)", err)) return false;

        const dim3 grid_w2((layout.latent_dim + 7u) >> 3, max_unique);
        mxfp4_w2_partial_simt_v2_kernel<true><<<grid_w2, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev,
            inter_f32, partial_f32,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w2_data_off, layout.w2_scale_off, num_unique_dev);
        if (!check_cuda("mxfp4_w2_partial_simt_v2_kernel(grouped)", err)) return false;
    }

    const dim3 red_grid((layout.latent_dim + 255u) >> 8, batch);
    const bool has_pos = (pair_pos_dev != nullptr);
    if (zero_out && has_pos) {
        mxfp4_reduce_topk_partials_batch_kernel<true, true><<<red_grid, 256u, 0, cs>>>(
            partial_f32, topk_weights_dev, pair_pos_dev, out_dev, batch, topk, layout.latent_dim);
    } else if (zero_out && !has_pos) {
        mxfp4_reduce_topk_partials_batch_kernel<true, false><<<red_grid, 256u, 0, cs>>>(
            partial_f32, topk_weights_dev, nullptr, out_dev, batch, topk, layout.latent_dim);
    } else if (!zero_out && has_pos) {
        mxfp4_reduce_topk_partials_batch_kernel<false, true><<<red_grid, 256u, 0, cs>>>(
            partial_f32, topk_weights_dev, pair_pos_dev, out_dev, batch, topk, layout.latent_dim);
    } else {
        mxfp4_reduce_topk_partials_batch_kernel<false, false><<<red_grid, 256u, 0, cs>>>(
            partial_f32, topk_weights_dev, nullptr, out_dev, batch, topk, layout.latent_dim);
    }
    return check_cuda("mxfp4_reduce_topk_partials_batch_kernel(grouped)", err);
}

}  // namespace extensa::ops
