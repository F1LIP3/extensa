// Module: NVFP4 MoE decode kernels (single-token, stream8, router top-8), fallbacks, and dense gemv_nvfp4*.
// Siblings: gemv_moe_nvfp4_prefill.cu (prefill + grouped dispatch); shared header: gemv_moe_nvfp4_internal.cuh.
// Entry points: nvfp4_experts_topk, moe_router_top8_fast, {set_moe_stream8_override,moe_stream8_enabled},
//   gemv_nvfp4{,_batch,_gate_up_swiglu_batch}, moe_internal::launch_grouped_{stream8,f16_tc,tc_fallback,scalar_fallback}.
// Targets: sm_120a stream8 decode (batch 1..8), sm_75-sm_89 F16-TC fallback, and non-64-aligned scalar fallback.

#include "gemv_moe_nvfp4_internal.cuh"

#include <atomic>
#include <cstdio>

namespace extensa::ops {
using namespace detail;
using namespace moe_internal;

namespace {

// Grid: (ceil(inter_size / 8), topk), Block: (32, 8) = 256 threads (8 rows per block).
// Caches x[hidden_size] in shared memory ONCE per block, loads 16B (2 groups = 32 FP4 weights) via uint4!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void nvfp4_gate_up_swiglu_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                            const float* __restrict__ x,
                                            float* __restrict__ inter,
                                            uint32_t hidden_size,
                                            uint32_t inter_size,
                                            uint64_t gate_data_off,
                                            uint64_t gate_scale_off,
                                            uint64_t up_data_off,
                                            uint64_t up_scale_off,
                                            uint64_t meta_off,
                                            float gate_softcap = 0.0f,
                                            float up_softcap = 0.0f) {
    extern __shared__ float s_x[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const float4* x_g4 = reinterpret_cast<const float4*>(x);
    float4* x_s4 = reinterpret_cast<float4*>(s_x);
    const uint32_t n_f4 = hidden_size >> 2;
    for (uint32_t i = tid; i < n_f4; i += 256u) {
        x_s4[i] = x_g4[i];
    }
    __syncthreads();

    const uint32_t k_idx = blockIdx.y;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= inter_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = slot_ptrs[k_idx];
    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * sc_stride;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * sc_stride;
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const uint32_t g_base = Sc6 ? (meta->sc6_bases & 0xFFu) : 0u;
    const uint32_t u_base = Sc6 ? ((meta->sc6_bases >> 8) & 0xFFu) : 0u;

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if ((num_groups & 1u) == 0 && (num_groups >= 64u)) {
        // Coalesced 16-byte (uint4 = 2 groups = 32 weights) vector loads!
        const uint4* g_v4 = reinterpret_cast<const uint4*>(g_data);
        const uint4* u_v4 = reinterpret_cast<const uint4*>(u_data);
        const uint16_t* g_s2 = reinterpret_cast<const uint16_t*>(g_scale);
        const uint16_t* u_s2 = reinterpret_cast<const uint16_t*>(u_scale);
        const uint32_t num_pairs = num_groups >> 1;
        for (uint32_t p = lane; p < num_pairs; p += 32u) {
            const uint4 gv = g_v4[p];
            const uint4 uv = u_v4[p];
            const uint16_t gs = Sc6 ? sc6_load_pair(g_scale, p, g_base) : g_s2[p];
            const uint16_t us = Sc6 ? sc6_load_pair(u_scale, p, u_base) : u_s2[p];
            const float4* xp0 = x_s4 + p * 8u;
            const float4* xp1 = xp0 + 4u;
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.x, gv.y), static_cast<uint8_t>(gs & 0xFFu), xp0);
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.z, gv.w), static_cast<uint8_t>(gs >> 8), xp1);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.x, uv.y), static_cast<uint8_t>(us & 0xFFu), xp0);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.z, uv.w), static_cast<uint8_t>(us >> 8), xp1);
        }
    } else {
        const uint2* g_v2 = reinterpret_cast<const uint2*>(g_data);
        const uint2* u_v2 = reinterpret_cast<const uint2*>(u_data);
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            const float4* xg = x_s4 + g * 4u;
            const uint8_t gs = Sc6 ? sc6_load_1(g_scale, g, g_base) : g_scale[g];
            const uint8_t us = Sc6 ? sc6_load_1(u_scale, g, u_base) : u_scale[g];
            g_acc += nvfp4_group16_dot_hw(g_v2[g], gs, xg);
            u_acc += nvfp4_group16_dot_hw(u_v2[g], us, xg);
        }
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);
    if (lane == 0) {
        const float gv = g_acc * meta->gate_weight_scale2;
        const float uv = u_acc * meta->up_weight_scale2;
        if constexpr (HasSoftcap) {
            inter[static_cast<size_t>(k_idx) * inter_size + row] = gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
        } else {
            const float silu_g = gv / (1.0f + expf(-gv));
            inter[static_cast<size_t>(k_idx) * inter_size + row] = silu_g * uv;
        }
    }
}

// Grid: (ceil(hidden_size / 8), 1), Block: (32, 8) = 256 threads (8 output rows per block).
// Caches ALL topk * inter_size floats in shared memory ONCE per block (16 KB for topk=8, inter=512)!
template <bool Sc6 = false>
__global__ void nvfp4_down_reduce_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                         const float* __restrict__ weights,
                                         const float* __restrict__ inter,
                                         float* __restrict__ out,
                                         uint32_t topk,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         uint64_t down_data_off,
                                         uint64_t down_scale_off,
                                         uint64_t meta_off) {
    extern __shared__ float s_inter[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t total_f4 = (topk * inter_size) >> 2;
    const float4* in_f4 = reinterpret_cast<const float4*>(inter);
    float4* sh_f4 = reinterpret_cast<float4*>(s_inter);
    for (uint32_t i = tid; i < total_f4; i += 256u) {
        sh_f4[i] = in_f4[i];
    }
    __shared__ const uint8_t* s_ptrs[16];
    __shared__ float s_wscale[16];
    __shared__ uint32_t s_dbase[16];
    if (tid < topk) {
        const uint8_t* sp = slot_ptrs[tid];
        s_ptrs[tid] = sp;
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sp + meta_off);
        s_wscale[tid] = meta->down_weight_scale2 * weights[tid];
        s_dbase[tid] = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= hidden_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = inter_size >> 4;  // 512 / 16 = 32 -> 1 group per lane!
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;

    float total = 0.0f;
    for (uint32_t k_idx = 0; k_idx < topk; ++k_idx) {
        const uint8_t* slot = s_ptrs[k_idx];
        const uint2* d_v2 = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * row_data_bytes);
        const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * sc_stride;
        const float4* h4 = sh_f4 + (static_cast<size_t>(k_idx) * inter_size >> 2);
        const uint32_t d_base = Sc6 ? s_dbase[k_idx] : 0u;

        float acc = 0.0f;
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            const uint8_t ds = Sc6 ? sc6_load_1(d_scale, g, d_base) : d_scale[g];
            acc += nvfp4_group16_dot_hw(d_v2[g], ds, h4 + g * 4u);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            total = fmaf(acc, s_wscale[k_idx], total);
        }
    }
    if (lane == 0) {
        out[row] = total;
    }
}

// =============================================================================
// qwengine 2.0 Blackwell sm_120a 8-CTA/SM Streaming NVFP4 MoE Decode +
// Bank-Conflict-Free part[4][32] & 4-Way Warp-Parallel ybuf Combine +
// Native cvt.rn.bf16x2.e4m3x2 / cvt.rn.f16x2.e2m1x2 + Top-8-Before-Softmax Router
// =============================================================================

template <bool StreamHints>
__device__ __forceinline__ uint4 stream8_ld_w_v4(const void* p, uint64_t pol) {
#if EXTENSA_L2_HINTS
    if constexpr (StreamHints) {
        uint4 v;
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(static_cast<unsigned long long>(pol)));
        return v;
    }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void) pol;
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    (void) pol;
    return *reinterpret_cast<const uint4*>(p);
#endif
}

template <bool StreamHints>
__device__ __forceinline__ uint2 stream8_ld_w_v2(const void* p, uint64_t pol) {
#if EXTENSA_L2_HINTS
    if constexpr (StreamHints) {
        uint2 v;
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(p), "l"(static_cast<unsigned long long>(pol)));
        return v;
    }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void) pol;
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
#else
    (void) pol;
    return *reinterpret_cast<const uint2*>(p);
#endif
}

template <bool StreamHints = false>
__device__ __forceinline__ uint16_t stream8_ld_scale2(const void* p, uint64_t pol = 0ull) {
#if EXTENSA_L2_HINTS
    if constexpr (StreamHints) {
        uint16_t v;
        asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
                     : "=h"(v)
                     : "l"(p), "l"(static_cast<unsigned long long>(pol)));
        return v;
    }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void) pol;
    uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    (void) pol;
    return *reinterpret_cast<const uint16_t*>(p);
#endif
}

__device__ __forceinline__ const uint8_t* stream8_ld_coherent_ptr(const uint8_t* const* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned long long v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return reinterpret_cast<const uint8_t*>(v);
#else
    return *p;
#endif
}

// GPU-scope settled loads ahead of pdl_wait() (for data whose writer grid completed before
// predecessor triggered PDL, e.g. router/plan outputs read by down while gate_up finishes).
// Bypasses potentially stale SM L1 lines from an earlier layer on Hopper/Blackwell (>= sm_90).
__device__ __forceinline__ uint32_t stream8_ld_settled_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ float stream8_ld_settled_f32(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float v;
    asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ const uint8_t* stream8_ld_settled_ptr(const uint8_t* const* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p));
    return reinterpret_cast<const uint8_t*>(v);
#else
    return *p;
#endif
}

// Cooperative 4-lane PAIRED SC6 scale unpack for stream8 (packs both tensors' 16-bit loads into one 32-bit word:
// 2 __shfl_sync TOTAL instead of 4, AND allows all 4 global loads to issue back-to-back before any shuffle stall!).
__device__ __forceinline__ void sc6_stream8_unpack_dual_pairs(uint16_t raw_a,
                                                              uint16_t raw_b,
                                                              uint32_t g,
                                                              uint32_t t,
                                                              uint32_t base_a,
                                                              uint32_t base_b,
                                                              uint16_t& out_a,
                                                              uint16_t& out_b) {
    const uint32_t packed = static_cast<uint32_t>(raw_a) | (static_cast<uint32_t>(raw_b) << 16);
    const uint32_t base_lane = g << 2;
    const uint32_t p0 = __shfl_sync(0xffffffffu, packed, base_lane | (t >> 1));
    const uint32_t p1 = __shfl_sync(0xffffffffu, packed, base_lane | ((t >> 1) + 1u));
    const uint32_t sh = ((t & 1u) ? 12u : 0u) + ((t >> 1) ? 8u : 0u);
    const uint32_t va = ((p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16)) >> sh;
    const uint32_t vb = ((p0 >> 16) | (p1 & 0xFFFF0000u)) >> sh;
    out_a = static_cast<uint16_t>(((va & 0x3Fu) + base_a) | ((((va >> 6) & 0x3Fu) + base_a) << 8));
    out_b = static_cast<uint16_t>(((vb & 0x3Fu) + base_b) | ((((vb >> 6) & 0x3Fu) + base_b) << 8));
}

// Native Blackwell sm_120a E4M3x2 -> BF16x2 conversion (qwengine 2.0 commit 8f50fa4).
[[maybe_unused]] __device__ __forceinline__ uint32_t stream8_e4m3x2_to_bf16x2_u32(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return out;
#else
    const __half2 h2 = __half2(fp8x2_e4m3_to_halfraw2(pair));
    const float2 f2 = __half22float2(h2);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&b2);
#endif
}

// Decode 1x32-bit NVFP4 word (8 E2M1 weights -> 4 packed FP16x2 registers).
// On Blackwell (>= sm_100), uses a single mov.b32 unpack + 4 hardware cvt.rn.f16x2.e2m1x2 instructions.
__device__ __forceinline__ void stream8_f16x2_from_e2m1x4(uint32_t w, uint32_t (&o)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
        : "r"(w));
#else
    const __half2_raw h0 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w & 0xFFu));
    const __half2_raw h1 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 8) & 0xFFu));
    const __half2_raw h2 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 16) & 0xFFu));
    const __half2_raw h3 = fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w >> 24));
    o[0] = *reinterpret_cast<const uint32_t*>(&h0);
    o[1] = *reinterpret_cast<const uint32_t*>(&h1);
    o[2] = *reinterpret_cast<const uint32_t*>(&h2);
    o[3] = *reinterpret_cast<const uint32_t*>(&h3);
#endif
}

// Stream one 32-bit NVFP4 word (8 weights = 2 MMAs) at a time for a 128-K chunk (32 weights/lane).
// Keeps only 8 decoded FP16x2 registers live (down from 32), enabling 8 CTAs/SM on sm_120a!
template <bool PdlV2>
__device__ __forceinline__ void stream8_mma_chunk128(
    float (&d)[4],
    const uint4& q0, uint16_t s0_pair,
    const uint4& q1, uint16_t s1_pair,
    const uint16_t* x_ptr) {
    const __half2 s0_h2 = __half2(fp8x2_e4m3_to_halfraw2(s0_pair));
    const __half2 s1_h2 = __half2(fp8x2_e4m3_to_halfraw2(s1_pair));
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        stream8_f16x2_from_e2m1x4(w0[w], a);
        stream8_f16x2_from_e2m1x4(w1[w], b);
        const __half2 sc0 = (w < 2) ? __low2half2(s0_h2) : __high2half2(s0_h2);
        const __half2 sc1 = (w < 2) ? __low2half2(s1_h2) : __high2half2(s1_h2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 ca = __hmul2(*reinterpret_cast<const __half2*>(&a[k]), sc0);
            const __half2 cb = __hmul2(*reinterpret_cast<const __half2*>(&b[k]), sc1);
            a[k] = *reinterpret_cast<const uint32_t*>(&ca);
            b[k] = *reinterpret_cast<const uint32_t*>(&cb);
        }
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (x_ptr != nullptr) {
            xv = PdlV2 ? ld_coherent_u4(x_ptr + w * 8u) : *reinterpret_cast<const uint4*>(x_ptr + w * 8u);
        }
        mma_m16n8k16_f16(d, a[0], b[0], a[1], b[1], xv.x, xv.y);
        mma_m16n8k16_f16(d, a[2], b[2], a[3], b[3], xv.z, xv.w);
    }
}

// 8-row variant of stream8_mma_chunk128: MMA rows 8..15 are constant zero (no second-row load or
// unpack). Row g sees exactly the MMA sequence of the 16-row helper, so its result is bit-identical.
template <bool PdlV2>
__device__ __forceinline__ void stream8_mma_chunk128_r8(float (&d)[4], const uint4& q0, uint16_t s0_pair,
                                                        const uint16_t* x_ptr) {
    const __half2 s0_h2 = __half2(fp8x2_e4m3_to_halfraw2(s0_pair));
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4];
        stream8_f16x2_from_e2m1x4(w0[w], a);
        const __half2 sc0 = (w < 2) ? __low2half2(s0_h2) : __high2half2(s0_h2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 ca = __hmul2(*reinterpret_cast<const __half2*>(&a[k]), sc0);
            a[k] = *reinterpret_cast<const uint32_t*>(&ca);
        }
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (x_ptr != nullptr) {
            xv = PdlV2 ? ld_coherent_u4(x_ptr + w * 8u) : *reinterpret_cast<const uint4*>(x_ptr + w * 8u);
        }
        mma_m16n8k16_f16(d, a[0], 0u, a[1], 0u, xv.x, xv.y);
        mma_m16n8k16_f16(d, a[2], 0u, a[3], 0u, xv.z, xv.w);
    }
}

// 8-CTA/SM Streaming NVFP4 Grouped Gate+Up+SwiGLU Decode Kernel (batch <= 8, hidden_size % 128 == 0):
// - Grid: (ceil(inter_size / 8), num_unique), Block: 128 (4 warps splitting K across 128-col chunks).
// - MMA rows 0..7 = Gate[tile*8..+7], MMA rows 8..15 = Up[tile*8..+7]: zero cross-warp up exchange!
// - Single 64-bit `slot` + 32-bit offsets keeps BOTH PdlV2=1 and Sc6=1 at <= 64 regs & 0 stack spills (8 CTAs/SM)!
// - Bank-conflict-free s_red[4][4][32] warp reduction + L2::evict_first + Blackwell PDL v2 + SC6 6-bit scales!
template <bool HasSoftcap, bool StreamHints, bool PdlV2, bool Sc6 = false>
__global__ void __launch_bounds__(128, 8)
nvfp4_grouped_gate_up_stream8_kernel(const uint8_t* const* __restrict__ unique_slots,
                                     const uint32_t* __restrict__ unique_off,
                                     const uint32_t* __restrict__ unique_cnt,
                                     const uint32_t* __restrict__ pair_tok,
                                     const uint16_t* __restrict__ x_f16,
                                     uint16_t* __restrict__ inter_f16,
                                     uint32_t hidden_size,
                                     uint32_t inter_size,
                                     uint64_t gate_data_off,
                                     uint64_t gate_scale_off,
                                     uint64_t up_data_off,
                                     uint64_t up_scale_off,
                                     uint64_t meta_off,
                                     const uint32_t* __restrict__ num_unique_dev = nullptr,
                                     float gate_softcap = 0.0f,
                                     float up_softcap = 0.0f,
                                     bool early_trigger = false) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev) {
        if (u_idx >= (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev)) {
            if constexpr (PdlV2) ::extensa::pdl_trigger();
            return;
        }
    }
    const uint32_t off = PdlV2 ? ld_coherent_u32(unique_off + u_idx) : unique_off[u_idx];
    const uint32_t cnt = PdlV2 ? ld_coherent_u32(unique_cnt + u_idx) : unique_cnt[u_idx];
    if (cnt == 0u) {
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t row = blockIdx.x * 8u + g;
    const bool row_ok = (row < inter_size);
    const uint32_t row_s = row_ok ? row : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_off = row_s * (hidden_size >> 1);
    const uint32_t row_scale_off = row_s * row_scale_bytes;
    const uint32_t n_kchunks = hidden_size >> 7;  // K / 128

    const uint8_t* slot = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u_idx) : unique_slots[u_idx];

    __shared__ uint32_t s_tok[8];
    __shared__ float s_red[4][4][32];
    __shared__ float s_sc2[2];
    __shared__ uint32_t s_sc6_bases;
    if (tid == 0u) {
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
        s_sc2[0] = meta->gate_weight_scale2;
        s_sc2[1] = meta->up_weight_scale2;
        if constexpr (Sc6) s_sc6_bases = meta->sc6_bases;
    }

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = PdlV2 ? ld_coherent_u32(pair_tok + off + t0 + tid) : pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (x_f16 + static_cast<size_t>(s_tok[g]) * hidden_size) : nullptr;
        const uint32_t bases = Sc6 ? s_sc6_bases : 0u;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
        for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
            const uint32_t c = (kc << 2) + t;  // 32-element block index
            const uint32_t w_off = row_data_off + (c << 4);
            const uint32_t sc_off = row_scale_off + (Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1));
            const uint4 qg = stream8_ld_w_v4<StreamHints>(slot + (static_cast<uint32_t>(gate_data_off) + w_off), pol);
            const uint4 qu = stream8_ld_w_v4<StreamHints>(slot + (static_cast<uint32_t>(up_data_off) + w_off), pol);
            uint16_t sg = stream8_ld_scale2(slot + (static_cast<uint32_t>(gate_scale_off) + sc_off));
            uint16_t su = stream8_ld_scale2(slot + (static_cast<uint32_t>(up_scale_off) + sc_off));
            if constexpr (Sc6) {
                sc6_stream8_unpack_dual_pairs(sg, su, g, t, bases & 0xFFu, (bases >> 8) & 0xFFu, sg, su);
            }
            const uint16_t* xp = x_g ? (x_g + (c << 5)) : nullptr;
            stream8_mma_chunk128<PdlV2>(d, qg, sg, qu, su, xp);
        }

#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            s_red[warp][v][lane] = d[v];
        }
        __syncthreads();

        if constexpr (PdlV2) {
            // Wave 5A P6: early trigger — every warp has completed the final K-loop MMA
            // (this barrier synchronizes them), so signal the dependent launch BEFORE the
            // SwiGLU store epilogue: down_stream8's pre-pdl_wait() SMEM zeroing overlaps
            // our tail wave. Its pdl_wait() still blocks until this grid fully completes,
            // so the epilogue stores below remain race-free.
            if (early_trigger && (t0 + 8u >= cnt)) ::extensa::pdl_trigger();
        }

        if (warp == 0u && row_ok) {
            const float g_sc2 = s_sc2[0];
            const float u_sc2 = s_sc2[1];
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) {
                    s[v] += s_red[ww][v][lane];
                }
            }
            const uint32_t col0 = 2u * t;
            const uint32_t col1 = col0 + 1u;
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
            if (col0 < tc) {
                inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + row] =
                    sw_f16(s[0] * g_sc2, s[2] * u_sc2);
            }
            if (col1 < tc) {
                inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + row] =
                    sw_f16(s[1] * g_sc2, s[3] * u_sc2);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
    if constexpr (PdlV2) {
        // Legacy trigger position (EXTENSA_PDL_EARLY_TRIGGER=0): after the SwiGLU stores.
        if (!early_trigger) ::extensa::pdl_trigger();
    }
}

// Bank-Conflict-Free part[2][kDownWarps][4][32] + Wave-Aligned DownPar={1,2,4} NVFP4 Down Decode Kernel:
// - Grid: (ceil(hidden_size / 16)), Block: 4 * DownPar * 32 (4 K-groups x DownPar experts in flight).
// - DownPar=4 (default): 512 thr @ 2 CTAs/SM (4 K-groups x 4 experts in flight).
//   DownPar=1/2 wave-align modes were rejected on A/B/B/A testing.
// - ZERO global atomicAdd contention, ZERO cudaMemsetAsync when ZeroOut == true, L2::evict_first, PDL v2, SC6!
template <bool ZeroOut, uint32_t DownPar = 4u, bool StreamHints = true, bool PdlV2 = true, bool Sc6 = false>
__global__ void __launch_bounds__(4u * DownPar * 32u, (DownPar == 1u) ? 8 : ((DownPar == 2u) ? 4 : 2))
nvfp4_grouped_down_stream8_kernel(const uint8_t* const* __restrict__ unique_slots,
                                  const uint32_t* __restrict__ unique_off,
                                  const uint32_t* __restrict__ unique_cnt,
                                  uint32_t max_unique,
                                  const uint32_t* __restrict__ pair_tok,
                                  const float* __restrict__ pair_w,
                                  const uint16_t* __restrict__ inter_f16,
                                  float* __restrict__ out,
                                  uint32_t batch,
                                  uint32_t hidden_size,
                                  uint32_t inter_size,
                                  uint64_t down_data_off,
                                  uint64_t down_scale_off,
                                  uint64_t meta_off,
                                  const uint32_t* __restrict__ num_unique_dev = nullptr) {
    constexpr uint32_t kDownGroups = 4u;
    constexpr uint32_t kDownWarps = kDownGroups * DownPar;
    constexpr uint32_t kThreads = kDownWarps * 32u;
    constexpr uint32_t kMaxM = 8u;
    constexpr uint32_t kTile = 16u;
    constexpr uint32_t kYbufStride = kTile + 2u;  // 18 floats -> 0 bank conflicts on epilogue reads
    constexpr uint32_t kMaxCachedU = 64u;

    __shared__ float s_part[2][kDownWarps][4][32];
    __shared__ float s_ybuf[DownPar][kMaxM][kYbufStride];
    __shared__ const uint8_t* s_slot[kMaxCachedU];
    __shared__ uint32_t s_off[kMaxCachedU];
    __shared__ uint32_t s_cnt[kMaxCachedU];
    __shared__ float s_sc2[kMaxCachedU];
    __shared__ uint8_t s_dbase[kMaxCachedU];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t tile = blockIdx.x;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // Zero-init s_ybuf BEFORE pdl_wait() so SMEM init overlaps with gate_up_stream8 epilogue!
    constexpr uint32_t kYbufElems = DownPar * kMaxM * kYbufStride;
    float* ybuf_flat = &s_ybuf[0][0][0];
    for (uint32_t i = tid; i < kYbufElems; i += kThreads) {
        ybuf_flat[i] = 0.0f;
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    uint32_t U = num_unique_dev ? (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev) : max_unique;
    if (U > max_unique) U = max_unique;

    // Preload all unique expert headers into SMEM once (up to 64 unique experts for batch <= 8, topk = 8).
    if (tid < U && tid < kMaxCachedU) {
        const uint8_t* sl = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + tid) : unique_slots[tid];
        s_slot[tid] = sl;
        s_off[tid] = PdlV2 ? ld_coherent_u32(unique_off + tid) : unique_off[tid];
        s_cnt[tid] = PdlV2 ? ld_coherent_u32(unique_cnt + tid) : unique_cnt[tid];
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sl + meta_off);
        s_sc2[tid] = meta->down_weight_scale2;
        if constexpr (Sc6) s_dbase[tid] = static_cast<uint8_t>((meta->sc6_bases >> 16) & 0xFFu);
    }
    __syncthreads();

    const uint32_t p = (DownPar == 1u) ? 0u : (warp / kDownGroups);
    const uint32_t j_warp = warp & (kDownGroups - 1u);
    const uint32_t r0 = tile * kTile + g;
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_s = (r0 < hidden_size) ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = (r1 < hidden_size) ? r1 : (hidden_size - 1u);
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t r0_data_off = r0_s * (inter_size >> 1);
    const uint32_t r1_data_off = r1_s * (inter_size >> 1);
    const uint32_t r0_scale_off = r0_s * row_scale_bytes;
    const uint32_t r1_scale_off = r1_s * row_scale_bytes;

    uint32_t stage = 0u;
#pragma unroll 1
    for (uint32_t base = 0u; base < U; base += DownPar) {
        const uint32_t st = stage;
        const uint32_t u = base + p;
        const uint32_t cnt = (u < U) ? ((u < kMaxCachedU) ? s_cnt[u] : (PdlV2 ? ld_coherent_u32(unique_cnt + u) : unique_cnt[u])) : 0u;
        const uint32_t off = (cnt > 0u) ? ((u < kMaxCachedU) ? s_off[u] : (PdlV2 ? ld_coherent_u32(unique_off + u) : unique_off[u])) : 0u;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (cnt > 0u) {
            const uint8_t* slot = (u < kMaxCachedU) ? s_slot[u] : (PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]);
            const uint8_t* dw_base = slot + down_data_off;
            const uint8_t* ds_base = slot + down_scale_off;
            const uint32_t d_base = Sc6 ? ((u < kMaxCachedU)
                                               ? static_cast<uint32_t>(s_dbase[u])
                                               : ((reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off)->sc6_bases >> 16) & 0xFFu))
                                        : 0u;
            const uint16_t* x_g = (g < cnt) ? (inter_f16 + static_cast<size_t>(off + g) * inter_size) : nullptr;
            const uint32_t n_kchunks = inter_size >> 7;
#pragma unroll 1
            for (uint32_t kc = j_warp; kc < n_kchunks; kc += kDownGroups) {
                const uint32_t c = (kc << 2) + t;
                const uint32_t c16 = c << 4;
                const uint32_t sc_step = Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1);
                const uint4 q0 = stream8_ld_w_v4<StreamHints>(dw_base + (r0_data_off + c16), pol);
                const uint4 q1 = stream8_ld_w_v4<StreamHints>(dw_base + (r1_data_off + c16), pol);
                uint16_t sc0 = stream8_ld_scale2(ds_base + (r0_scale_off + sc_step));
                uint16_t sc1 = stream8_ld_scale2(ds_base + (r1_scale_off + sc_step));
                if constexpr (Sc6) {
                    sc6_stream8_unpack_dual_pairs(sc0, sc1, g, t, d_base, d_base, sc0, sc1);
                }
                const uint16_t* xp = x_g ? (x_g + (c << 5)) : nullptr;
                stream8_mma_chunk128<PdlV2>(d, q0, sc0, q1, sc1, xp);
            }
        }

#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            s_part[st][warp][v][lane] = d[v];
        }
        __syncthreads();

        if (cnt > 0u) {
            const uint32_t col = 2u * t + (j_warp & 1u);
            if (col < cnt && col < kMaxM) {
                float sum = 0.0f;
#pragma unroll
                for (uint32_t grp = 0u; grp < kDownGroups; ++grp) {
                    sum += s_part[st][p * kDownGroups + grp][j_warp][lane];
                }
                const uint32_t tok = PdlV2 ? ld_coherent_u32(pair_tok + off + col) : pair_tok[off + col];
                const float sc2 = (u < kMaxCachedU)
                    ? s_sc2[u]
                    : reinterpret_cast<const ExpertMetaSc6Pod*>((PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]) + meta_off)->down_weight_scale2;
                const float w_eff = (PdlV2 ? ld_coherent_f32(pair_w + off + col) : pair_w[off + col]) * sc2;
                const uint32_t ch = g + ((j_warp >> 1) << 3);
                if (tok < batch) {
                    s_ybuf[p][tok][ch] = fmaf(sum, w_eff, s_ybuf[p][tok][ch]);
                }
            }
        }
        stage ^= 1u;
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
    __syncthreads();

    for (uint32_t idx = tid; idx < kTile * batch; idx += kThreads) {
        const uint32_t r = idx & (kTile - 1u);
        const uint32_t n = idx >> 4;
        const uint32_t row = tile * kTile + r;
        if (row < hidden_size) {
            float acc = 0.0f;
#pragma unroll
            for (uint32_t pp = 0u; pp < DownPar; ++pp) {
                acc += s_ybuf[pp][n][r];
            }
            const size_t dst_idx = static_cast<size_t>(n) * hidden_size + row;
            if constexpr (ZeroOut) {
                out[dst_idx] = acc;
            } else {
                out[dst_idx] += acc;
            }
        }
    }
}

// Multi-CTA PDL-v2 per-stream RMSNorm from pre-accumulated 16-row tile sum-of-squares (batch >= 2):
// Replaces the single-CTA Phase C1+C2 epilogue of nvfp4_grouped_down_stream8_fused_kernel at B=2..8,
// where 1 CTA had to stream 512 KB (R + xn_out) through a single SM! Launches (hidden/512) x (batch*4)
// = 128 CTAs at B=8 (4 CTAs per (n, c) stream, 1 float4 per thread), preloads immutable next_gamma
// BEFORE pdl_wait(), and reduces tile_ss in the exact same warp-0 32-lane order as the 1-CTA path
// (0-ULP bit-exact!). Zero extra VRAM (reuses tile_ss_scratch_dev), zero retirement atomics.
template <bool PdlV2>
__global__ void __launch_bounds__(128)
hc_rmsnorm_from_tile_ss_kernel(const float* __restrict__ R,
                               const float* __restrict__ next_gamma,
                               const float* __restrict__ tile_ss,
                               float* __restrict__ xn_out,
                               uint32_t hidden_size,
                               uint32_t num_tiles,
                               float eps,
                               bool early_trigger = false) {
    constexpr uint32_t kHc = 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t s = blockIdx.y;        // n * 4 + c
    const uint32_t c = s & (kHc - 1u);
    const uint32_t d4 = blockIdx.x * 128u + tid;
    const uint32_t n_f4 = hidden_size >> 2;

    // Preload immutable next_gamma[c, d4] BEFORE pdl_wait().
    float4 g4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (d4 < n_f4) {
        const auto* g_f4 = reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(c) * hidden_size);
        g4 = g_f4[d4];
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        if (early_trigger) ::extensa::pdl_trigger();
        asm volatile("" ::: "memory");
    }

    __shared__ float s_inv_rms;
    if (tid < 32u) {
        float sum = 0.0f;
        const float* ss_row = tile_ss + static_cast<size_t>(s) * num_tiles;
        for (uint32_t ti = tid; ti < num_tiles; ti += 32u) {
            sum += PdlV2 ? ld_coherent_f32(ss_row + ti) : __ldcg(ss_row + ti);
        }
        sum = warp_sum(sum);
        if (tid == 0u) {
            s_inv_rms = rsqrtf(sum * (1.0f / static_cast<float>(hidden_size)) + eps);
        }
    }
    __syncthreads();

    if (d4 < n_f4) {
        const float sc = s_inv_rms;
        const size_t idx4 = static_cast<size_t>(s) * n_f4 + d4;
        const float* r_ptr = R + idx4 * 4u;
        const float4 rv = PdlV2 ? ld_coherent_f4(r_ptr) : __ldcg(reinterpret_cast<const float4*>(r_ptr));
        reinterpret_cast<float4*>(xn_out)[idx4] =
            make_float4(rv.x * sc * g4.x, rv.y * sc * g4.y, rv.z * sc * g4.z, rv.w * sc * g4.w);
    }
    if constexpr (PdlV2) {
        if (!early_trigger) ::extensa::pdl_trigger();
    }
}

// Fused NVFP4 Down Decode + Shared Expert + 4-Stream HC Post-Residual Write (+ Optional Next Per-Stream RMSNorm):
// - Identical MMA loop and s_ybuf accumulation as nvfp4_grouped_down_stream8_kernel (bit-exact routed output).
// - Epilogue fuses:
//     bo[n, row] = fmaf(shared_out[n, row], sigmoid(shared_gate[n]), routed_acc)
//     R[n, c, row] = fmaf(bo[n, row], 2 * sigmoid(inject[n, c] / 4), R[n, c, row])   for c = 0..3
// - When EmitTileSs == true: each CTA reduces its 16-row partial sum_sq per (n, c) via a 4-instruction
//   half-warp butterfly and writes tile_ss[(n*4 + c) * gridDim.x + tile] (16 KB max, fits in d_b_block_out_).
// - When DoNorm == true (B=1 single-launch path):
//     Self-resetting retirement counter -> last CTA reduces tile_ss -> streams R -> xn_out in 1 launch.
// - When EmitTileSs == true && DoNorm == false (B=2..8 multi-CTA norm path):
//     Skips retirement barrier & 1-CTA 512 KB bottleneck; chains 128-CTA hc_rmsnorm_from_tile_ss_kernel via PDL.
template <bool DoNorm, bool EmitTileSs, uint32_t DownPar = 4u, bool StreamHints = false, bool PdlV2 = true, bool Sc6 = false>
__global__ void __launch_bounds__(4u * DownPar * 32u, (DownPar == 1u) ? 8 : ((DownPar == 2u) ? 4 : 2))
nvfp4_grouped_down_stream8_fused_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        uint32_t max_unique,
                                        const uint32_t* __restrict__ pair_tok,
                                        const float* __restrict__ pair_w,
                                        const uint16_t* __restrict__ inter_f16,
                                        uint32_t batch,
                                        uint32_t hidden_size,
                                        uint32_t inter_size,
                                        uint64_t down_data_off,
                                        uint64_t down_scale_off,
                                        uint64_t meta_off,
                                        const uint32_t* __restrict__ num_unique_dev,
                                        float* __restrict__ R,
                                        const float* __restrict__ shared_out,
                                        const float* __restrict__ shared_gate_scalars,
                                        const float* __restrict__ inject,
                                        const float* __restrict__ next_gamma,
                                        float* __restrict__ xn_out,
                                        float* __restrict__ tile_ss,
                                        uint32_t* __restrict__ retire_ctr,
                                        float eps,
                                        bool early_trigger) {
    constexpr uint32_t kDownGroups = 4u;
    constexpr uint32_t kDownWarps = kDownGroups * DownPar;
    constexpr uint32_t kThreads = kDownWarps * 32u;
    constexpr uint32_t kMaxM = 8u;
    constexpr uint32_t kTile = 16u;
    constexpr uint32_t kYbufStride = kTile + 2u;  // 18 floats -> 0 bank conflicts on epilogue reads
    constexpr uint32_t kMaxCachedU = 64u;
    constexpr uint32_t kHc = 4u;

    __shared__ float s_part[2][kDownWarps][4][32];
    __shared__ float s_ybuf[DownPar][kMaxM][kYbufStride];
    __shared__ const uint8_t* s_slot[kMaxCachedU];
    __shared__ uint32_t s_off[kMaxCachedU];
    __shared__ uint32_t s_cnt[kMaxCachedU];
    __shared__ float s_sc2[kMaxCachedU];
    __shared__ uint8_t s_dbase[kMaxCachedU];
    __shared__ float s_sg[kMaxM];
    __shared__ float s_inj_w[kMaxM * kHc];
    __shared__ float s_inv_rms[kMaxM * kHc];
    __shared__ uint32_t s_is_last;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t tile = blockIdx.x;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // Zero-init s_ybuf BEFORE pdl_wait() so SMEM init overlaps with gate_up_stream8 epilogue.
    constexpr uint32_t kYbufElems = DownPar * kMaxM * kYbufStride;
    float* ybuf_flat = &s_ybuf[0][0][0];
    for (uint32_t i = tid; i < kYbufElems; i += kThreads) {
        ybuf_flat[i] = 0.0f;
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    uint32_t U = num_unique_dev ? (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev) : max_unique;
    if (U > max_unique) U = max_unique;

    // Preload unique expert headers on threads 0..U-1 and epilogue scalars on warps 2..3 (idle otherwise)
    // before the single header __syncthreads(). Zero extra barriers, 100% PDL-coherent.
    if (tid < U && tid < kMaxCachedU) {
        const uint8_t* sl = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + tid) : unique_slots[tid];
        s_slot[tid] = sl;
        s_off[tid] = PdlV2 ? ld_coherent_u32(unique_off + tid) : unique_off[tid];
        s_cnt[tid] = PdlV2 ? ld_coherent_u32(unique_cnt + tid) : unique_cnt[tid];
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sl + meta_off);
        s_sc2[tid] = meta->down_weight_scale2;
        if constexpr (Sc6) s_dbase[tid] = static_cast<uint8_t>((meta->sc6_bases >> 16) & 0xFFu);
    } else if (tid >= 64u && tid < 64u + batch) {
        const uint32_t n = tid - 64u;
        const float raw_sg = PdlV2 ? ld_coherent_f32(shared_gate_scalars + n) : shared_gate_scalars[n];
        s_sg[n] = 1.0f / (1.0f + expf(-raw_sg));
    } else if (tid >= 96u && tid < 96u + batch * kHc) {
        const uint32_t sc_idx = tid - 96u;
        const float raw_inj = PdlV2 ? ld_coherent_f32(inject + sc_idx) : inject[sc_idx];
        s_inj_w[sc_idx] = 2.0f / (1.0f + expf(-(raw_inj * 0.25f)));
    }
    __syncthreads();

    const uint32_t p = (DownPar == 1u) ? 0u : (warp / kDownGroups);
    const uint32_t j_warp = warp & (kDownGroups - 1u);
    const uint32_t r0 = tile * kTile + g;
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_s = (r0 < hidden_size) ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = (r1 < hidden_size) ? r1 : (hidden_size - 1u);
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t r0_data_off = r0_s * (inter_size >> 1);
    const uint32_t r1_data_off = r1_s * (inter_size >> 1);
    const uint32_t r0_scale_off = r0_s * row_scale_bytes;
    const uint32_t r1_scale_off = r1_s * row_scale_bytes;

    uint32_t stage = 0u;
    bool ran_fast512 = false;
    if constexpr (!DoNorm) {
        if (inter_size == 512u) {
            ran_fast512 = true;
            // B=2..8 fast path for Qwen4 kMoeInter=512 (n_kchunks == 4 == kDownGroups -> 1 K-chunk per warp per expert):
            // Software-pipeline expert group `base + DownPar` weight loads across s_part store, __syncthreads(),
            // and s_ybuf accumulation using the SAME 8 weight registers (0 spills, 62-64 regs!).
            const uint32_t c = (j_warp << 2) + t;
            const uint32_t c16 = c << 4;
            const uint32_t sc_step = Sc6 ? (j_warp * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1);
            auto load_exp = [&](uint32_t u, uint32_t& cnt_o, uint32_t& off_o,
                                uint4& q0_o, uint4& q1_o, uint16_t& sc0_o, uint16_t& sc1_o, uint32_t& d_base_o) {
                cnt_o = (u < U) ? ((u < kMaxCachedU) ? s_cnt[u] : (PdlV2 ? ld_coherent_u32(unique_cnt + u) : unique_cnt[u])) : 0u;
                off_o = (cnt_o > 0u) ? ((u < kMaxCachedU) ? s_off[u] : (PdlV2 ? ld_coherent_u32(unique_off + u) : unique_off[u])) : 0u;
                if (cnt_o > 0u) {
                    const uint8_t* slot = (u < kMaxCachedU) ? s_slot[u] : (PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]);
                    const uint8_t* dw_base = slot + down_data_off;
                    const uint8_t* ds_base = slot + down_scale_off;
                    d_base_o = Sc6 ? ((u < kMaxCachedU)
                                          ? static_cast<uint32_t>(s_dbase[u])
                                          : ((reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off)->sc6_bases >> 16) & 0xFFu))
                                   : 0u;
                    q0_o = stream8_ld_w_v4<StreamHints>(dw_base + (r0_data_off + c16), pol);
                    q1_o = stream8_ld_w_v4<StreamHints>(dw_base + (r1_data_off + c16), pol);
                    sc0_o = stream8_ld_scale2(ds_base + (r0_scale_off + sc_step));
                    sc1_o = stream8_ld_scale2(ds_base + (r1_scale_off + sc_step));
                }
            };
            uint32_t cnt = 0u, off = 0u, d_base = 0u;
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sc0 = 0u, sc1 = 0u;
            if (U > 0u) load_exp(p, cnt, off, q0, q1, sc0, sc1, d_base);

#pragma unroll 1
            for (uint32_t base = 0u; base < U; base += DownPar) {
                const uint32_t st = stage;
                const uint32_t u = base + p;
                const uint32_t cur_cnt = cnt;
                const uint32_t cur_off = off;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (cur_cnt > 0u) {
                    if constexpr (Sc6) {
                        sc6_stream8_unpack_dual_pairs(sc0, sc1, g, t, d_base, d_base, sc0, sc1);
                    }
                    const uint16_t* xp = (g < cur_cnt) ? (inter_f16 + static_cast<size_t>(cur_off + g) * 512u + (c << 5)) : nullptr;
                    stream8_mma_chunk128<PdlV2>(d, q0, sc0, q1, sc1, xp);
                }
                // Issue next expert group's weight loads NOW (q0/q1 dead) to overlap s_part + __syncthreads() + s_ybuf!
                if (base + DownPar < U) {
                    load_exp(base + DownPar + p, cnt, off, q0, q1, sc0, sc1, d_base);
                }

#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) {
                    s_part[st][warp][v][lane] = d[v];
                }
                __syncthreads();

                if (cur_cnt > 0u) {
                    const uint32_t col = 2u * t + (j_warp & 1u);
                    if (col < cur_cnt && col < kMaxM) {
                        float sum = 0.0f;
#pragma unroll
                        for (uint32_t grp = 0u; grp < kDownGroups; ++grp) {
                            sum += s_part[st][p * kDownGroups + grp][j_warp][lane];
                        }
                        const uint32_t tok = PdlV2 ? ld_coherent_u32(pair_tok + cur_off + col) : pair_tok[cur_off + col];
                        const float sc2 = (u < kMaxCachedU)
                            ? s_sc2[u]
                            : reinterpret_cast<const ExpertMetaSc6Pod*>((PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]) + meta_off)->down_weight_scale2;
                        const float w_eff = (PdlV2 ? ld_coherent_f32(pair_w + cur_off + col) : pair_w[cur_off + col]) * sc2;
                        const uint32_t ch = g + ((j_warp >> 1) << 3);
                        if (tok < batch) {
                            s_ybuf[p][tok][ch] = fmaf(sum, w_eff, s_ybuf[p][tok][ch]);
                        }
                    }
                }
                stage ^= 1u;
            }
        }
    }
    if (!ran_fast512) {
#pragma unroll 1
    for (uint32_t base = 0u; base < U; base += DownPar) {
        const uint32_t st = stage;
        const uint32_t u = base + p;
        const uint32_t cnt = (u < U) ? ((u < kMaxCachedU) ? s_cnt[u] : (PdlV2 ? ld_coherent_u32(unique_cnt + u) : unique_cnt[u])) : 0u;
        const uint32_t off = (cnt > 0u) ? ((u < kMaxCachedU) ? s_off[u] : (PdlV2 ? ld_coherent_u32(unique_off + u) : unique_off[u])) : 0u;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (cnt > 0u) {
            const uint8_t* slot = (u < kMaxCachedU) ? s_slot[u] : (PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]);
            const uint8_t* dw_base = slot + down_data_off;
            const uint8_t* ds_base = slot + down_scale_off;
            const uint32_t d_base = Sc6 ? ((u < kMaxCachedU)
                                               ? static_cast<uint32_t>(s_dbase[u])
                                               : ((reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off)->sc6_bases >> 16) & 0xFFu))
                                        : 0u;
            const uint16_t* x_g = (g < cnt) ? (inter_f16 + static_cast<size_t>(off + g) * inter_size) : nullptr;
            const uint32_t n_kchunks = inter_size >> 7;
#pragma unroll 1
            for (uint32_t kc = j_warp; kc < n_kchunks; kc += kDownGroups) {
                const uint32_t c = (kc << 2) + t;
                const uint32_t c16 = c << 4;
                const uint32_t sc_step = Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1);
                const uint4 q0 = stream8_ld_w_v4<StreamHints>(dw_base + (r0_data_off + c16), pol);
                const uint4 q1 = stream8_ld_w_v4<StreamHints>(dw_base + (r1_data_off + c16), pol);
                uint16_t sc0 = stream8_ld_scale2(ds_base + (r0_scale_off + sc_step));
                uint16_t sc1 = stream8_ld_scale2(ds_base + (r1_scale_off + sc_step));
                if constexpr (Sc6) {
                    sc6_stream8_unpack_dual_pairs(sc0, sc1, g, t, d_base, d_base, sc0, sc1);
                }
                const uint16_t* xp = x_g ? (x_g + (c << 5)) : nullptr;
                stream8_mma_chunk128<PdlV2>(d, q0, sc0, q1, sc1, xp);
            }
        }

#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            s_part[st][warp][v][lane] = d[v];
        }
        __syncthreads();

        if (cnt > 0u) {
            const uint32_t col = 2u * t + (j_warp & 1u);
            if (col < cnt && col < kMaxM) {
                float sum = 0.0f;
#pragma unroll
                for (uint32_t grp = 0u; grp < kDownGroups; ++grp) {
                    sum += s_part[st][p * kDownGroups + grp][j_warp][lane];
                }
                const uint32_t tok = PdlV2 ? ld_coherent_u32(pair_tok + off + col) : pair_tok[off + col];
                const float sc2 = (u < kMaxCachedU)
                    ? s_sc2[u]
                    : reinterpret_cast<const ExpertMetaSc6Pod*>((PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]) + meta_off)->down_weight_scale2;
                const float w_eff = (PdlV2 ? ld_coherent_f32(pair_w + off + col) : pair_w[off + col]) * sc2;
                const uint32_t ch = g + ((j_warp >> 1) << 3);
                if (tok < batch) {
                    s_ybuf[p][tok][ch] = fmaf(sum, w_eff, s_ybuf[p][tok][ch]);
                }
            }
        }
        stage ^= 1u;
    }
    }
    __syncthreads();

    // Epilogue Step E1: reduce DownPar slots + fuse gated shared_out into s_ybuf[0][n][r].
    // Each thread tid < 16*batch owns a unique (n, r), so in-place store into s_ybuf[0][n][r] is race-free.
    if (tid < kTile * batch) {
        const uint32_t r = tid & (kTile - 1u);
        const uint32_t n = tid >> 4;
        const uint32_t row = tile * kTile + r;
        if (row < hidden_size) {
            float acc = 0.0f;
#pragma unroll
            for (uint32_t pp = 0u; pp < DownPar; ++pp) {
                acc += s_ybuf[pp][n][r];
            }
            const size_t sh_idx = static_cast<size_t>(n) * hidden_size + row;
            const float sh = PdlV2 ? ld_coherent_f32(shared_out + sh_idx) : shared_out[sh_idx];
            s_ybuf[0][n][r] = fmaf(sh, s_sg[n], acc);
        }
    }
    __syncthreads();

    // Epilogue Step E2: coalesced 4-stream HC post-residual write (+ 16-lane half-warp sum_sq when DoNorm).
    // batch * 64 <= 512 == kThreads and is always a multiple of 32, so every active warp executes uniformly.
    if (tid < batch * (kHc * kTile)) {
        const uint32_t r = tid & (kTile - 1u);
        const uint32_t sc_idx = tid >> 4;  // n * 4 + c
        const uint32_t n = sc_idx >> 2;
        const uint32_t row = tile * kTile + r;
        float sq = 0.0f;
        if (row < hidden_size) {
            const float bo = s_ybuf[0][n][r];
            const float w = s_inj_w[sc_idx];
            const size_t r_idx = static_cast<size_t>(sc_idx) * hidden_size + row;
            const float rv = fmaf(bo, w, R[r_idx]);
            R[r_idx] = rv;
            if constexpr (EmitTileSs) {
                sq = rv * rv;
            }
        }
        if constexpr (EmitTileSs) {
            sq += __shfl_xor_sync(0xffffffffu, sq, 8);
            sq += __shfl_xor_sync(0xffffffffu, sq, 4);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            if (r == 0u) {
                tile_ss[static_cast<size_t>(sc_idx) * gridDim.x + tile] = sq;
            }
        }
    }

    if constexpr (!DoNorm) {
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        return;
    }

    // Epilogue Step E3 (DoNorm): self-resetting retirement barrier -> last CTA computes exact RMSNorm -> xn_out.
    __syncthreads();
    if (tid == 0u) {
        __threadfence();  // release: R and tile_ss stores globally visible before counter increment
        const uint32_t old = atomicAdd(retire_ctr, 1u);
        const uint32_t is_last = (old == gridDim.x - 1u) ? 1u : 0u;
        s_is_last = is_last;
        if (is_last != 0u) {
            __threadfence();  // acquire: observe all sibling CTAs' R and tile_ss stores
            atomicExch(retire_ctr, 0u);  // self-reset: CUDA-graph-replay safe with zero memset
        }
    }
    __syncthreads();
    if (s_is_last == 0u) {
        return;
    }
    if constexpr (PdlV2) {
        if (early_trigger) ::extensa::pdl_trigger();
    }

    // Last CTA Phase C1: deterministic reduction of tile_ss[s, 0..gridDim.x-1] -> s_inv_rms[s].
    const uint32_t num_streams = batch * kHc;
    const uint32_t num_tiles = gridDim.x;
    const float inv_hidden = 1.0f / static_cast<float>(hidden_size);
    for (uint32_t s = warp; s < num_streams; s += kDownWarps) {
        float sum = 0.0f;
        const float* ss_row = tile_ss + static_cast<size_t>(s) * num_tiles;
        for (uint32_t ti = lane; ti < num_tiles; ti += 32u) {
            sum += __ldcg(ss_row + ti);
        }
        sum = warp_sum(sum);
        if (lane == 0u) {
            s_inv_rms[s] = rsqrtf(sum * inv_hidden + eps);
        }
    }
    __syncthreads();

    // Last CTA Phase C2: vectorized float4 R -> xn_out, reading next_gamma[c] ONCE across all batch tokens!
    const uint32_t n_f4 = hidden_size >> 2;
    const auto* r_f4 = reinterpret_cast<const float4*>(R);
    auto* xn_f4 = reinterpret_cast<float4*>(xn_out);
    for (uint32_t c = 0u; c < kHc; ++c) {
        const auto* g_f4 = reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(c) * hidden_size);
        for (uint32_t d4 = tid; d4 < n_f4; d4 += kThreads) {
            const float4 g4 = g_f4[d4];
            for (uint32_t n = 0u; n < batch; ++n) {
                const uint32_t sc_idx = (n << 2) | c;
                const size_t base4 = static_cast<size_t>(sc_idx) * n_f4;
                const float4 rv = __ldcg(r_f4 + base4 + d4);
                const float sc = s_inv_rms[sc_idx];
                xn_f4[base4 + d4] =
                    make_float4(rv.x * sc * g4.x, rv.y * sc * g4.y, rv.z * sc * g4.z, rv.w * sc * g4.w);
            }
        }
    }

    if constexpr (PdlV2) {
        if (!early_trigger) ::extensa::pdl_trigger();
    }
}

// =============================================================================
// Large-Blackwell (sm_120a, >= 128 SMs) Software-Pipelined NVFP4 MoE Decode/Verify Kernels:
// - Specialized for Qwen4-35B-A3B (H=2048, I=512, batch in [1..8], max_unique <= 64).
// - Gate+Up (8 CTAs/SM, <= 64 regs, STACK:0):
//     * Unrolled K=2048 (UP_ITERS=4) next-Frag double-buffering (weights + FP16 activations)
//     * Register-streamed 8-weight / 2-MMA FP16 decode (0-ULP bit-exact with stream8)
//     * Zero pre-loop __syncthreads() (warp-local __shfl_sync for pair_tok)
//     * Immediate post-pdl_wait() pdl_trigger() so down prefetches settled metadata + first 4 W2 experts
// - Down & Down-Fused (DownPar=4, 128 CTAs = 1 CTA/SM on 170-SM 5090, __launch_bounds__(512, 1), STACK:0):
//     * Pre-pdl_wait() settled router/plan header preload + SMEM s_u_tok/s_u_w cache + first 4 experts W2 prefetch
//     * Full-iteration Stream8Frag double-buffering (next 4 experts W2 + inter_f16 issued BEFORE current MMA)
//     * Contiguous s_ybuf[MaxM][DownPar][18] (zeroes only batch*4*18 floats) + single-step fused epilogue (-1 barrier)
// - Strictly gated to large Blackwell (>= 128 SMs) via EXTENSA_MOE_T8_PIPE (default on; =0 opts out).
//   8 GB RTX 5060 and non-Qwen4 shapes stay 100% bit-identical on legacy stream8.
// =============================================================================

struct Stream8WFrag {
    uint4 q0, q1;      // 32 E2M1 weights for MMA rows 0..7 and rows 8..15
    uint16_t s0, s1;   // 2 E4M3 block scales each (16 elements/scale)
};

struct Stream8Frag {
    uint4 q0, q1;      // 32 E2M1 weights for MMA rows 0..7 and rows 8..15
    uint16_t s0, s1;   // 2 E4M3 block scales each (16 elements/scale)
    uint32_t x[16];    // 32 FP16 activations (4 x uint4)
};

template <bool PdlV2>
__device__ __forceinline__ void stream8_load_x_frag(Stream8Frag& f, const uint16_t* x_row, uint32_t c) {
    if (x_row != nullptr) {
        const uint16_t* xp = x_row + (c << 5);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = PdlV2 ? ld_coherent_u4(xp + v * 8u) : *reinterpret_cast<const uint4*>(xp + v * 8u);
            f.x[4 * v + 0] = q.x;
            f.x[4 * v + 1] = q.y;
            f.x[4 * v + 2] = q.z;
            f.x[4 * v + 3] = q.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) f.x[v] = 0u;
    }
}

__device__ __forceinline__ void stream8_mma_frag_f16(const Stream8Frag& f, float (&d)[4]) {
    const __half2 s0_h2 = __half2(fp8x2_e4m3_to_halfraw2(f.s0));
    const __half2 s1_h2 = __half2(fp8x2_e4m3_to_halfraw2(f.s1));
    const uint32_t w0[4] = {f.q0.x, f.q0.y, f.q0.z, f.q0.w};
    const uint32_t w1[4] = {f.q1.x, f.q1.y, f.q1.z, f.q1.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        stream8_f16x2_from_e2m1x4(w0[w], a);
        stream8_f16x2_from_e2m1x4(w1[w], b);
        const __half2 sc0 = (w < 2) ? __low2half2(s0_h2) : __high2half2(s0_h2);
        const __half2 sc1 = (w < 2) ? __low2half2(s1_h2) : __high2half2(s1_h2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 ca = __hmul2(*reinterpret_cast<const __half2*>(&a[k]), sc0);
            const __half2 cb = __hmul2(*reinterpret_cast<const __half2*>(&b[k]), sc1);
            a[k] = *reinterpret_cast<const uint32_t*>(&ca);
            b[k] = *reinterpret_cast<const uint32_t*>(&cb);
        }
        mma_m16n8k16_f16(d, a[0], b[0], a[1], b[1], f.x[4 * w + 0], f.x[4 * w + 1]);
        mma_m16n8k16_f16(d, a[2], b[2], a[3], b[3], f.x[4 * w + 2], f.x[4 * w + 3]);
    }
}

template <bool HasSoftcap, bool StreamHints, bool PdlV2, bool Sc6 = false>
__global__ void __launch_bounds__(128, 8)
nvfp4_grouped_gate_up_stream8_bw_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint16_t* __restrict__ x_f16,
                                        uint16_t* __restrict__ inter_f16,
                                        uint64_t gate_data_off,
                                        uint64_t gate_scale_off,
                                        uint64_t up_data_off,
                                        uint64_t up_scale_off,
                                        uint64_t meta_off,
                                        const uint32_t* __restrict__ num_unique_dev,
                                        float gate_softcap,
                                        float up_softcap,
                                        bool early_trigger) {
    constexpr uint32_t kH = 2048u;
    constexpr uint32_t kI = 512u;
    constexpr uint32_t kUpIters = 4u;  // (kH / 128) / 4 warps = 4 pipelined chunks/warp
    constexpr uint32_t kRowDataBytes = kH >> 1;  // 1024
    constexpr uint32_t kNumGroups = kH >> 4;     // 128
    constexpr uint32_t kRowScaleBytes = Sc6 ? ((kNumGroups * 3u) >> 2) : kNumGroups;

    const uint64_t pol = stream_evict_policy<StreamHints>();
    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        if (early_trigger) ::extensa::pdl_trigger();
        asm volatile("" ::: "memory");
    }

    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev) {
        if (u_idx >= (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev)) {
            if constexpr (PdlV2) {
                if (!early_trigger) ::extensa::pdl_trigger();
            }
            return;
        }
    }
    const uint32_t off = PdlV2 ? ld_coherent_u32(unique_off + u_idx) : unique_off[u_idx];
    const uint32_t cnt = PdlV2 ? ld_coherent_u32(unique_cnt + u_idx) : unique_cnt[u_idx];
    if (cnt == 0u) {
        if constexpr (PdlV2) {
            if (!early_trigger) ::extensa::pdl_trigger();
        }
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t row = blockIdx.x * 8u + g;
    const uint32_t row_data_off = row * kRowDataBytes;
    const uint32_t row_scale_off = row * kRowScaleBytes;

    const uint8_t* slot = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u_idx) : unique_slots[u_idx];
    __shared__ float s_red[4][4][32];
    __shared__ uint32_t s_sc6_bases;
    if constexpr (Sc6) {
        if (tid == 0u) s_sc6_bases = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off)->sc6_bases;
        __syncthreads();
    }

    auto load_gu_w = [&](Stream8WFrag& f, uint32_t kc) {
        const uint32_t c = (kc << 2) + t;
        const uint32_t w_off = row_data_off + (c << 4);
        const uint32_t sc_off = row_scale_off + (Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1));
        f.q0 = stream8_ld_w_v4<StreamHints>(slot + (static_cast<uint32_t>(gate_data_off) + w_off), pol);
        f.q1 = stream8_ld_w_v4<StreamHints>(slot + (static_cast<uint32_t>(up_data_off) + w_off), pol);
        f.s0 = stream8_ld_scale2<StreamHints>(slot + (static_cast<uint32_t>(gate_scale_off) + sc_off), pol);
        f.s1 = stream8_ld_scale2<StreamHints>(slot + (static_cast<uint32_t>(up_scale_off) + sc_off), pol);
    };

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        const uint32_t tok_l = (lane < tc)
            ? (PdlV2 ? ld_coherent_u32(pair_tok + off + t0 + lane) : pair_tok[off + t0 + lane])
            : 0u;
        const uint32_t tok_g = __shfl_sync(0xffffffffu, tok_l, g);
        const uint16_t* x_g = (g < tc) ? (x_f16 + static_cast<size_t>(tok_g) * kH) : nullptr;
        const uint32_t bases = Sc6 ? s_sc6_bases : 0u;

        Stream8WFrag nxt;
        load_gu_w(nxt, warp);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
        for (uint32_t it = 0u; it < kUpIters; ++it) {
            Stream8WFrag cur = nxt;
            const uint32_t kc_c = warp + (it << 2);
            if (it + 1u < kUpIters) {
                load_gu_w(nxt, kc_c + 4u);
            }
            if constexpr (Sc6) {
                sc6_stream8_unpack_dual_pairs(cur.s0, cur.s1, g, t, bases & 0xFFu, (bases >> 8) & 0xFFu,
                                              cur.s0, cur.s1);
            }
            const uint32_t c_cur = (kc_c << 2) + t;
            const uint16_t* xp = x_g ? (x_g + (c_cur << 5)) : nullptr;
            stream8_mma_chunk128<PdlV2>(d, cur.q0, cur.s0, cur.q1, cur.s1, xp);
        }

#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            s_red[warp][v][lane] = d[v];
        }
        __syncthreads();

        if (warp == 0u) {
            const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
            const float g_sc2 = meta->gate_weight_scale2;
            const float u_sc2 = meta->up_weight_scale2;
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) {
                    s[v] += s_red[ww][v][lane];
                }
            }
            const uint32_t col0 = 2u * t;
            const uint32_t col1 = col0 + 1u;
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
            if (col0 < tc) {
                inter_f16[static_cast<size_t>(off + t0 + col0) * kI + row] =
                    sw_f16(s[0] * g_sc2, s[2] * u_sc2);
            }
            if (col1 < tc) {
                inter_f16[static_cast<size_t>(off + t0 + col1) * kI + row] =
                    sw_f16(s[1] * g_sc2, s[3] * u_sc2);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
    if constexpr (PdlV2) {
        if (!early_trigger) ::extensa::pdl_trigger();
    }
}
template <bool ZeroOut, bool StreamHints, bool PdlV2, bool Sc6 = false>
__global__ void __launch_bounds__(512, 1)
nvfp4_grouped_down_stream8_bw_kernel(const uint8_t* const* __restrict__ unique_slots,
                                     const uint32_t* __restrict__ unique_off,
                                     const uint32_t* __restrict__ unique_cnt,
                                     uint32_t max_unique,
                                     const uint32_t* __restrict__ pair_tok,
                                     const float* __restrict__ pair_w,
                                     const uint16_t* __restrict__ inter_f16,
                                     float* __restrict__ out,
                                     uint32_t batch,
                                     uint64_t down_data_off,
                                     uint64_t down_scale_off,
                                     uint64_t meta_off,
                                     const uint32_t* __restrict__ num_unique_dev,
                                     bool early_trigger) {
    constexpr uint32_t kH = 2048u;
    constexpr uint32_t kI = 512u;
    constexpr uint32_t kDownGroups = 4u;
    constexpr uint32_t kDownPar = 4u;
    constexpr uint32_t kDownWarps = kDownGroups * kDownPar;
    constexpr uint32_t kThreads = kDownWarps * 32u;
    constexpr uint32_t kMaxM = 8u;
    constexpr uint32_t kTile = 16u;
    constexpr uint32_t kYbufStride = kTile + 2u;  // 18 floats -> 0 bank conflicts
    constexpr uint32_t kMaxCachedU = 64u;
    constexpr uint32_t kRowDataBytes = kI >> 1;   // 256
    constexpr uint32_t kNumGroups = kI >> 4;      // 32
    constexpr uint32_t kRowScaleBytes = Sc6 ? ((kNumGroups * 3u) >> 2) : kNumGroups;

    __shared__ float s_part[2][kDownWarps][4][32];
    __shared__ float s_ybuf[kMaxM][kDownPar][kYbufStride];
    __shared__ const uint8_t* s_slot[kMaxCachedU];
    __shared__ uint32_t s_off[kMaxCachedU];
    __shared__ uint32_t s_cnt[kMaxCachedU];
    __shared__ float s_sc2[kMaxCachedU];
    __shared__ uint8_t s_dbase[kMaxCachedU];
    __shared__ uint8_t s_u_tok[kMaxCachedU][kMaxM];
    __shared__ float s_u_w[kMaxCachedU][kMaxM];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t tile = blockIdx.x;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // Zero active prefix of s_ybuf BEFORE pdl_wait() (B=1 -> 72 floats, B=8 -> 576 floats).
    const uint32_t ybuf_elems = batch * kDownPar * kYbufStride;
    float* ybuf_flat = &s_ybuf[0][0][0];
    for (uint32_t i = tid; i < ybuf_elems; i += kThreads) {
        ybuf_flat[i] = 0.0f;
    }

    const uint32_t p = warp >> 2;
    const uint32_t j_warp = warp & (kDownGroups - 1u);
    const uint32_t r0 = tile * kTile + g;
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_data_off = r0 * kRowDataBytes;
    const uint32_t r1_data_off = r1 * kRowDataBytes;
    const uint32_t r0_scale_off = r0 * kRowScaleBytes;
    const uint32_t r1_scale_off = r1 * kRowScaleBytes;
    const uint32_t c = (j_warp << 2) + t;
    const uint32_t c16 = c << 4;
    const uint32_t sc_step = Sc6 ? (j_warp * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1);

    auto load_dn_w = [&](uint32_t u, Stream8Frag& f, uint32_t& cnt_o, uint32_t& off_o, uint32_t& d_base_o) {
        cnt_o = s_cnt[u];
        off_o = s_off[u];
        if (cnt_o > 0u) {
            const uint8_t* slot = s_slot[u];
            const uint8_t* dw_base = slot + down_data_off;
            const uint8_t* ds_base = slot + down_scale_off;
            d_base_o = Sc6 ? static_cast<uint32_t>(s_dbase[u]) : 0u;
            f.q0 = stream8_ld_w_v4<StreamHints>(dw_base + (r0_data_off + c16), pol);
            f.q1 = stream8_ld_w_v4<StreamHints>(dw_base + (r1_data_off + c16), pol);
            f.s0 = stream8_ld_scale2<StreamHints>(ds_base + (r0_scale_off + sc_step), pol);
            f.s1 = stream8_ld_scale2<StreamHints>(ds_base + (r1_scale_off + sc_step), pol);
        }
    };
    auto load_dn_x = [&](Stream8Frag& f, uint32_t cnt_v, uint32_t off_v) {
        const uint16_t* x_g = (cnt_v > 0u && g < cnt_v) ? (inter_f16 + static_cast<size_t>(off_v + g) * kI) : nullptr;
        stream8_load_x_frag<PdlV2>(f, x_g, c);
    };

    // Preload settled router/plan metadata + meta scalars BEFORE pdl_wait() via GPU-scope settled loads
    // (ld.relaxed.gpu.global), safe even if a hybrid 5090 caller promoted/rewrote expert slots before gate_up_bw.
    // First-group W2 .nc loads are deferred until after pdl_wait() in this unfused kernel so hybrid slot rewrites
    // can never observe stale SM L1 lines (the strictly all_vram fused kernel keeps pre-wait W2 prefetch).
    const bool can_preload = (max_unique > 0u);
    uint32_t U = 0u;
    Stream8Frag nxt;
    uint32_t nxt_cnt = 0u, nxt_off = 0u, nxt_dbase = 0u;
    if (can_preload) {
        U = num_unique_dev ? stream8_ld_settled_u32(num_unique_dev) : max_unique;
        if (U > max_unique) U = max_unique;
        if (tid < U) {
            const uint8_t* sl = stream8_ld_settled_ptr(unique_slots + tid);
            s_slot[tid] = sl;
            s_off[tid] = stream8_ld_settled_u32(unique_off + tid);
            s_cnt[tid] = stream8_ld_settled_u32(unique_cnt + tid);
            const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sl + meta_off);
            s_sc2[tid] = stream8_ld_settled_f32(&meta->down_weight_scale2);
            if constexpr (Sc6) s_dbase[tid] = static_cast<uint8_t>((stream8_ld_settled_u32(&meta->sc6_bases) >> 16) & 0xFFu);
        }
        __syncthreads();
        const uint32_t u_t = tid >> 3;
        const uint32_t ci_t = tid & 7u;
        if (u_t < U && ci_t < s_cnt[u_t]) {
            const uint32_t pidx = s_off[u_t] + ci_t;
            s_u_tok[u_t][ci_t] = static_cast<uint8_t>(stream8_ld_settled_u32(pair_tok + pidx));
            s_u_w[u_t][ci_t] = stream8_ld_settled_f32(pair_w + pidx) * s_sc2[u_t];
        }
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        if (early_trigger) ::extensa::pdl_trigger();
        asm volatile("" ::: "memory");
    }

    if (p < U) {
        load_dn_w(p, nxt, nxt_cnt, nxt_off, nxt_dbase);
        load_dn_x(nxt, nxt_cnt, nxt_off);
    }
    __syncthreads();

    uint32_t stage = 0u;
#pragma unroll 1
    for (uint32_t base = 0u; base < U; base += kDownPar) {
        const uint32_t st = stage;
        const uint32_t u = base + p;
        Stream8Frag cur = nxt;
        const uint32_t cur_cnt = nxt_cnt;
        const uint32_t cur_dbase = nxt_dbase;

        if (u + kDownPar < U) {
            load_dn_w(u + kDownPar, nxt, nxt_cnt, nxt_off, nxt_dbase);
            load_dn_x(nxt, nxt_cnt, nxt_off);
        } else {
            nxt_cnt = 0u;
        }

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (cur_cnt > 0u) {
            if constexpr (Sc6) {
                sc6_stream8_unpack_dual_pairs(cur.s0, cur.s1, g, t, cur_dbase, cur_dbase, cur.s0, cur.s1);
            }
            stream8_mma_frag_f16(cur, d);
        }

#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            s_part[st][warp][v][lane] = d[v];
        }
        __syncthreads();

        if (cur_cnt > 0u) {
            const uint32_t col = 2u * t + (j_warp & 1u);
            if (col < cur_cnt && col < kMaxM) {
                float sum = 0.0f;
#pragma unroll
                for (uint32_t grp = 0u; grp < kDownGroups; ++grp) {
                    sum += s_part[st][p * kDownGroups + grp][j_warp][lane];
                }
                const uint32_t tok = static_cast<uint32_t>(s_u_tok[u][col]);
                const float w_eff = s_u_w[u][col];
                const uint32_t ch = g + ((j_warp >> 1) << 3);
                if (tok < batch) {
                    s_ybuf[tok][p][ch] = fmaf(sum, w_eff, s_ybuf[tok][p][ch]);
                }
            }
        }
        stage ^= 1u;
    }
    if constexpr (PdlV2) {
        if (!early_trigger) ::extensa::pdl_trigger();
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < kTile * batch; idx += kThreads) {
        const uint32_t r = idx & (kTile - 1u);
        const uint32_t n = idx >> 4;
        const uint32_t row = tile * kTile + r;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t pp = 0u; pp < kDownPar; ++pp) {
            acc += s_ybuf[n][pp][r];
        }
        const size_t dst_idx = static_cast<size_t>(n) * kH + row;
        if constexpr (ZeroOut) {
            out[dst_idx] = acc;
        } else {
            out[dst_idx] += acc;
        }
    }
}

template <bool EmitTileSs, bool StreamHints, bool PdlV2, bool Sc6 = false>
__global__ void __launch_bounds__(512, 1)
nvfp4_grouped_down_stream8_fused_bw_kernel(const uint8_t* const* __restrict__ unique_slots,
                                           const uint32_t* __restrict__ unique_off,
                                           const uint32_t* __restrict__ unique_cnt,
                                           uint32_t max_unique,
                                           const uint32_t* __restrict__ pair_tok,
                                           const float* __restrict__ pair_w,
                                           const uint16_t* __restrict__ inter_f16,
                                           uint32_t batch,
                                           uint64_t down_data_off,
                                           uint64_t down_scale_off,
                                           uint64_t meta_off,
                                           const uint32_t* __restrict__ num_unique_dev,
                                           float* __restrict__ R,
                                           const float* __restrict__ shared_out,
                                           const float* __restrict__ shared_gate_scalars,
                                           const float* __restrict__ inject,
                                           float* __restrict__ tile_ss,
                                           bool early_trigger) {
    constexpr uint32_t kH = 2048u;
    constexpr uint32_t kI = 512u;
    constexpr uint32_t kDownGroups = 4u;
    constexpr uint32_t kDownPar = 4u;
    constexpr uint32_t kDownWarps = kDownGroups * kDownPar;
    constexpr uint32_t kThreads = kDownWarps * 32u;
    constexpr uint32_t kMaxM = 8u;
    constexpr uint32_t kTile = 16u;
    constexpr uint32_t kYbufStride = kTile + 2u;
    constexpr uint32_t kMaxCachedU = 64u;
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kRowDataBytes = kI >> 1;   // 256
    constexpr uint32_t kNumGroups = kI >> 4;      // 32
    constexpr uint32_t kRowScaleBytes = Sc6 ? ((kNumGroups * 3u) >> 2) : kNumGroups;

    __shared__ float s_part[2][kDownWarps][4][32];
    __shared__ float s_ybuf[kMaxM][kDownPar][kYbufStride];
    __shared__ const uint8_t* s_slot[kMaxCachedU];
    __shared__ uint32_t s_off[kMaxCachedU];
    __shared__ uint32_t s_cnt[kMaxCachedU];
    __shared__ float s_sc2[kMaxCachedU];
    __shared__ uint8_t s_dbase[kMaxCachedU];
    __shared__ uint8_t s_u_tok[kMaxCachedU][kMaxM];
    __shared__ float s_u_w[kMaxCachedU][kMaxM];
    __shared__ float s_sg[kMaxM];
    __shared__ float s_inj_w[kMaxM * kHc];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t tile = blockIdx.x;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    // Zero active prefix of s_ybuf BEFORE pdl_wait() (B=1 -> 72 floats, B=8 -> 576 floats).
    const uint32_t ybuf_elems = batch * kDownPar * kYbufStride;
    float* ybuf_flat = &s_ybuf[0][0][0];
    for (uint32_t i = tid; i < ybuf_elems; i += kThreads) {
        ybuf_flat[i] = 0.0f;
    }

    const uint32_t p = warp >> 2;
    const uint32_t j_warp = warp & (kDownGroups - 1u);
    const uint32_t r0 = tile * kTile + g;
    const uint32_t r1 = r0 + 8u;
    const uint32_t r0_data_off = r0 * kRowDataBytes;
    const uint32_t r1_data_off = r1 * kRowDataBytes;
    const uint32_t r0_scale_off = r0 * kRowScaleBytes;
    const uint32_t r1_scale_off = r1 * kRowScaleBytes;
    const uint32_t c = (j_warp << 2) + t;
    const uint32_t c16 = c << 4;
    const uint32_t sc_step = Sc6 ? (j_warp * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1);

    auto load_dn_w = [&](uint32_t u, Stream8Frag& f, uint32_t& cnt_o, uint32_t& off_o, uint32_t& d_base_o) {
        cnt_o = s_cnt[u];
        off_o = s_off[u];
        if (cnt_o > 0u) {
            const uint8_t* slot = s_slot[u];
            const uint8_t* dw_base = slot + down_data_off;
            const uint8_t* ds_base = slot + down_scale_off;
            d_base_o = Sc6 ? static_cast<uint32_t>(s_dbase[u]) : 0u;
            f.q0 = stream8_ld_w_v4<StreamHints>(dw_base + (r0_data_off + c16), pol);
            f.q1 = stream8_ld_w_v4<StreamHints>(dw_base + (r1_data_off + c16), pol);
            f.s0 = stream8_ld_scale2<StreamHints>(ds_base + (r0_scale_off + sc_step), pol);
            f.s1 = stream8_ld_scale2<StreamHints>(ds_base + (r1_scale_off + sc_step), pol);
        }
    };
    auto load_dn_x = [&](Stream8Frag& f, uint32_t cnt_v, uint32_t off_v) {
        const uint16_t* x_g = (cnt_v > 0u && g < cnt_v) ? (inter_f16 + static_cast<size_t>(off_v + g) * kI) : nullptr;
        stream8_load_x_frag<PdlV2>(f, x_g, c);
    };

    // Preload settled router/plan metadata + inject scalars + first DownPar=4 experts W2 BEFORE pdl_wait().
    const bool can_preload = (max_unique > 0u);
    uint32_t U = 0u;
    Stream8Frag nxt;
    uint32_t nxt_cnt = 0u, nxt_off = 0u, nxt_dbase = 0u;
    if (can_preload) {
        U = num_unique_dev ? stream8_ld_settled_u32(num_unique_dev) : max_unique;
        if (U > max_unique) U = max_unique;
        if (tid < U) {
            const uint8_t* sl = stream8_ld_settled_ptr(unique_slots + tid);
            s_slot[tid] = sl;
            s_off[tid] = stream8_ld_settled_u32(unique_off + tid);
            s_cnt[tid] = stream8_ld_settled_u32(unique_cnt + tid);
            const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sl + meta_off);
            s_sc2[tid] = stream8_ld_settled_f32(&meta->down_weight_scale2);
            if constexpr (Sc6) s_dbase[tid] = static_cast<uint8_t>((stream8_ld_settled_u32(&meta->sc6_bases) >> 16) & 0xFFu);
        } else if (tid >= 96u && tid < 96u + batch * kHc) {
            const uint32_t sc_idx = tid - 96u;
            const float raw_inj = stream8_ld_settled_f32(inject + sc_idx);
            s_inj_w[sc_idx] = 2.0f / (1.0f + expf(-(raw_inj * 0.25f)));
        }
        __syncthreads();
        if (p < U) {
            load_dn_w(p, nxt, nxt_cnt, nxt_off, nxt_dbase);
        }
        const uint32_t u_t = tid >> 3;
        const uint32_t ci_t = tid & 7u;
        if (u_t < U && ci_t < s_cnt[u_t]) {
            const uint32_t pidx = s_off[u_t] + ci_t;
            s_u_tok[u_t][ci_t] = static_cast<uint8_t>(stream8_ld_settled_u32(pair_tok + pidx));
            s_u_w[u_t][ci_t] = stream8_ld_settled_f32(pair_w + pidx) * s_sc2[u_t];
        }
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        // Downstream hc_rmsnorm_from_tile_ss / next-layer gr_norm_down only read immutable weights
        // before their own pdl_wait(); triggering here overlaps their preload with our entire W2 loop.
        if (early_trigger) ::extensa::pdl_trigger();
        asm volatile("" ::: "memory");
    }

    if (p < U) {
        load_dn_x(nxt, nxt_cnt, nxt_off);
    }
    if (tid < batch) {
        const float raw_sg = PdlV2 ? ld_coherent_f32(shared_gate_scalars + tid) : shared_gate_scalars[tid];
        s_sg[tid] = 1.0f / (1.0f + expf(-raw_sg));
    } else if (!can_preload && tid >= 96u && tid < 96u + batch * kHc) {
        const uint32_t sc_idx = tid - 96u;
        const float raw_inj = PdlV2 ? ld_coherent_f32(inject + sc_idx) : inject[sc_idx];
        s_inj_w[sc_idx] = 2.0f / (1.0f + expf(-(raw_inj * 0.25f)));
    }
    __syncthreads();

    uint32_t stage = 0u;
#pragma unroll 1
    for (uint32_t base = 0u; base < U; base += kDownPar) {
        const uint32_t st = stage;
        const uint32_t u = base + p;
        Stream8Frag cur = nxt;
        const uint32_t cur_cnt = nxt_cnt;
        const uint32_t cur_dbase = nxt_dbase;

        if (u + kDownPar < U) {
            load_dn_w(u + kDownPar, nxt, nxt_cnt, nxt_off, nxt_dbase);
            load_dn_x(nxt, nxt_cnt, nxt_off);
        } else {
            nxt_cnt = 0u;
        }

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (cur_cnt > 0u) {
            if constexpr (Sc6) {
                sc6_stream8_unpack_dual_pairs(cur.s0, cur.s1, g, t, cur_dbase, cur_dbase, cur.s0, cur.s1);
            }
            stream8_mma_frag_f16(cur, d);
        }

#pragma unroll
        for (uint32_t v = 0u; v < 4u; ++v) {
            s_part[st][warp][v][lane] = d[v];
        }
        __syncthreads();

        if (cur_cnt > 0u) {
            const uint32_t col = 2u * t + (j_warp & 1u);
            if (col < cur_cnt && col < kMaxM) {
                float sum = 0.0f;
#pragma unroll
                for (uint32_t grp = 0u; grp < kDownGroups; ++grp) {
                    sum += s_part[st][p * kDownGroups + grp][j_warp][lane];
                }
                const uint32_t tok = static_cast<uint32_t>(s_u_tok[u][col]);
                const float w_eff = s_u_w[u][col];
                const uint32_t ch = g + ((j_warp >> 1) << 3);
                if (tok < batch) {
                    s_ybuf[tok][p][ch] = fmaf(sum, w_eff, s_ybuf[tok][p][ch]);
                }
            }
        }
        stage ^= 1u;
    }
    __syncthreads();

    // Single-step fused epilogue (eliminates E1->E2 barrier):
    // Threads 0..batch*64-1 own unique (n, c, r); streams c=0..3 share s_ybuf[n][0..3][r] & shared_out[n, row]
    // via conflict-free SMEM/L1 broadcast, write R[n, c, row], and reduce 16-lane half-warp tile_ss.
    if (tid < batch * (kHc * kTile)) {
        const uint32_t r = tid & (kTile - 1u);
        const uint32_t sc_idx = tid >> 4;  // n * 4 + c
        const uint32_t n = sc_idx >> 2;
        const uint32_t row = tile * kTile + r;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t pp = 0u; pp < kDownPar; ++pp) {
            acc += s_ybuf[n][pp][r];
        }
        const size_t sh_idx = static_cast<size_t>(n) * kH + row;
        const float sh = PdlV2 ? ld_coherent_f32(shared_out + sh_idx) : shared_out[sh_idx];
        const float bo = fmaf(sh, s_sg[n], acc);
        const float w = s_inj_w[sc_idx];
        const size_t r_idx = static_cast<size_t>(sc_idx) * kH + row;
        const float rv = fmaf(bo, w, R[r_idx]);
        R[r_idx] = rv;
        if constexpr (EmitTileSs) {
            float sq = rv * rv;
            sq += __shfl_xor_sync(0xffffffffu, sq, 8);
            sq += __shfl_xor_sync(0xffffffffu, sq, 4);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            if (r == 0u) {
                tile_ss[static_cast<size_t>(sc_idx) * gridDim.x + tile] = sq;
            }
        }
    }
    if constexpr (PdlV2) {
        if (!early_trigger) ::extensa::pdl_trigger();
    }
}

// =============================================================================
// Large-Blackwell Dedicated B=1 Vector NVFP4 MoE Decode Kernels (170-SM RTX 5090):
// - Replaces m16n8k16 TC stream8 kernels at B=1 (where 7/8 MMA N-columns are zero and
//   down_stream8_fused launches only 128 CTAs, leaving 42 of 170 SMs completely idle).
// - Gate+Up: 4 rows/CTA (1 warp/row), 1024 CTAs = 6.02 CTAs/SM, ZERO SMEM, ZERO barriers.
// - Down (+ Fused Epilogue): 4 rows/CTA (1 warp/row), 512 CTAs = 3.01 CTAs/SM across ALL
//   170 SMs, 8 KiB SMEM staging for inter_f16[<=8, 512], ZERO s_part/s_ybuf/MMA waste.
// - Exact FP32 dot16 accumulation using Blackwell cvt.rn.f16x2.e2m1x2 (immune to FP16 overflow).
// - Down and Down-Fused share b1_moe_down_row_accum() for 0-ULP bit-exact routed parity.
// =============================================================================
__device__ __forceinline__ float b1_nvfp4_dot16_f16x_f32(uint2 qw, uint4 x0, uint4 x1) {
    uint32_t w0[4], w1[4];
    stream8_f16x2_from_e2m1x4(qw.x, w0);
    stream8_f16x2_from_e2m1x4(qw.y, w1);
    const uint32_t xv0[4] = {x0.x, x0.y, x0.z, x0.w};
    const uint32_t xv1[4] = {x1.x, x1.y, x1.z, x1.w};
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&w0[i]));
        const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&xv0[i]));
        acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&w1[i]));
        const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&xv1[i]));
        acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
    }
    return acc;
}

template <bool HasSoftcap, bool StreamHints, bool PdlV2, bool Sc6 = false>
__global__ void __launch_bounds__(128, 6)
nvfp4_grouped_gate_up_b1_vec_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ unique_off,
                                    const uint32_t* __restrict__ unique_cnt,
                                    const uint32_t* __restrict__ pair_tok,
                                    const uint16_t* __restrict__ x_f16,
                                    uint16_t* __restrict__ inter_f16,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t meta_off,
                                    const uint32_t* __restrict__ num_unique_dev,
                                    float gate_softcap,
                                    float up_softcap,
                                    bool early_trigger) {
    const uint64_t pol = stream_evict_policy<StreamHints>();
    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev) {
        if (u_idx >= (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev)) {
            if constexpr (PdlV2) ::extensa::pdl_trigger();
            return;
        }
    }
    const uint32_t off = PdlV2 ? ld_coherent_u32(unique_off + u_idx) : unique_off[u_idx];
    const uint32_t cnt = PdlV2 ? ld_coherent_u32(unique_cnt + u_idx) : unique_cnt[u_idx];
    if (cnt == 0u) {
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        return;
    }

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= inter_size) {
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        return;
    }

    const uint8_t* slot = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u_idx) : unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;
    const uint32_t g_base = Sc6 ? (meta->sc6_bases & 0xFFu) : 0u;
    const uint32_t u_base = Sc6 ? ((meta->sc6_bases >> 8) & 0xFFu) : 0u;

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t num_pairs = num_groups >> 1;  // 64 for H=2048 -> 2 uint4 loads/lane
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_off = row * (hidden_size >> 1);
    const uint32_t row_scale_off = row * row_scale_bytes;
    const uint8_t* g_data = slot + gate_data_off + row_data_off;
    const uint8_t* g_scale = slot + gate_scale_off + row_scale_off;
    const uint8_t* u_data = slot + up_data_off + row_data_off;
    const uint8_t* u_scale = slot + up_scale_off + row_scale_off;

    for (uint32_t ci = 0u; ci < cnt; ++ci) {
        const uint32_t tok = PdlV2 ? ld_coherent_u32(pair_tok + off + ci) : pair_tok[off + ci];
        const uint16_t* x_row = x_f16 + static_cast<size_t>(tok) * hidden_size;
        float g_acc = 0.0f;
        float u_acc = 0.0f;

#pragma unroll 2
        for (uint32_t p = lane; p < num_pairs; p += 32u) {
            const uint4 qg = stream8_ld_w_v4<StreamHints>(g_data + (p << 4), pol);
            const uint4 qu = stream8_ld_w_v4<StreamHints>(u_data + (p << 4), pol);
            const uint16_t sg_pair = Sc6 ? sc6_load_pair(g_scale, p, g_base) : stream8_ld_scale2(g_scale + (p << 1));
            const uint16_t su_pair = Sc6 ? sc6_load_pair(u_scale, p, u_base) : stream8_ld_scale2(u_scale + (p << 1));
            const uint32_t xk = p << 5;
            const uint4 x0 = PdlV2 ? ld_coherent_u4(x_row + xk)       : *reinterpret_cast<const uint4*>(x_row + xk);
            const uint4 x1 = PdlV2 ? ld_coherent_u4(x_row + xk + 8u)  : *reinterpret_cast<const uint4*>(x_row + xk + 8u);
            const uint4 x2 = PdlV2 ? ld_coherent_u4(x_row + xk + 16u) : *reinterpret_cast<const uint4*>(x_row + xk + 16u);
            const uint4 x3 = PdlV2 ? ld_coherent_u4(x_row + xk + 24u) : *reinterpret_cast<const uint4*>(x_row + xk + 24u);

            const float2 sg_f = __half22float2(__half2(fp8x2_e4m3_to_halfraw2(sg_pair)));
            const float2 su_f = __half22float2(__half2(fp8x2_e4m3_to_halfraw2(su_pair)));
            g_acc = fmaf(b1_nvfp4_dot16_f16x_f32(make_uint2(qg.x, qg.y), x0, x1), sg_f.x, g_acc);
            g_acc = fmaf(b1_nvfp4_dot16_f16x_f32(make_uint2(qg.z, qg.w), x2, x3), sg_f.y, g_acc);
            u_acc = fmaf(b1_nvfp4_dot16_f16x_f32(make_uint2(qu.x, qu.y), x0, x1), su_f.x, u_acc);
            u_acc = fmaf(b1_nvfp4_dot16_f16x_f32(make_uint2(qu.z, qu.w), x2, x3), su_f.y, u_acc);
        }

        g_acc = warp_sum(g_acc);
        u_acc = warp_sum(u_acc);
        if constexpr (PdlV2) {
            if (early_trigger && (ci + 1u >= cnt)) ::extensa::pdl_trigger();
        }
        if (lane == 0u) {
            const float gv = g_acc * g_sc2;
            const float uv = u_acc * u_sc2;
            uint16_t out_h;
            if constexpr (HasSoftcap) {
                out_h = f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
            } else {
                out_h = f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
            }
            inter_f16[static_cast<size_t>(off + ci) * inter_size + row] = out_h;
        }
    }
    if constexpr (PdlV2) {
        if (!early_trigger) ::extensa::pdl_trigger();
    }
}

template <bool StreamHints, bool PdlV2, bool Sc6>
__device__ __forceinline__ float b1_moe_down_row_accum(const uint8_t* const* s_slot,
                                                       const uint32_t* s_off,
                                                       const uint32_t* s_cnt,
                                                       const float* s_wscale,
                                                       const uint8_t* s_dbase,
                                                       const uint16_t* s_inter,
                                                       bool use_smem_inter,
                                                       const uint16_t* inter_f16,
                                                       const float* pair_w,
                                                       uint32_t U,
                                                       uint32_t row,
                                                       uint32_t inter_size,
                                                       uint64_t down_data_off,
                                                       uint64_t down_scale_off,
                                                       uint32_t lane,
                                                       uint64_t pol) {
    const uint32_t num_groups = inter_size >> 4;  // 32 for inter=512 -> 1 exact group/lane!
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_off = row * (inter_size >> 1);
    const uint32_t row_scale_off = row * row_scale_bytes;

    float total = 0.0f;
#pragma unroll 1
    for (uint32_t u = 0u; u < U; ++u) {
        const uint32_t cnt = s_cnt[u];
        if (cnt == 0u) continue;
        const uint8_t* slot = s_slot[u];
        const uint8_t* dw_row = slot + down_data_off + row_data_off;
        const uint8_t* ds_row = slot + down_scale_off + row_scale_off;
        const uint32_t d_base = Sc6 ? static_cast<uint32_t>(s_dbase[u]) : 0u;
        const uint32_t off = s_off[u];
        const float sc2 = s_wscale[u];

        for (uint32_t ci = 0u; ci < cnt; ++ci) {
            const uint16_t* x_u = (use_smem_inter && ci == 0u && cnt == 1u)
                                      ? (s_inter + static_cast<size_t>(u) * inter_size)
                                      : (inter_f16 + static_cast<size_t>(off + ci) * inter_size);
            float acc = 0.0f;
#pragma unroll 1
            for (uint32_t g = lane; g < num_groups; g += 32u) {
                const uint2 qw = stream8_ld_w_v2<StreamHints>(dw_row + (g << 3), pol);
                const uint8_t sc_u8 = Sc6 ? sc6_load_1(ds_row, g, d_base) : __ldg(ds_row + g);
                const uint4 x0 = (use_smem_inter && ci == 0u && cnt == 1u)
                                     ? *reinterpret_cast<const uint4*>(x_u + (g << 4))
                                     : (PdlV2 ? ld_coherent_u4(x_u + (g << 4))
                                              : *reinterpret_cast<const uint4*>(x_u + (g << 4)));
                const uint4 x1 = (use_smem_inter && ci == 0u && cnt == 1u)
                                     ? *reinterpret_cast<const uint4*>(x_u + (g << 4) + 8u)
                                     : (PdlV2 ? ld_coherent_u4(x_u + (g << 4) + 8u)
                                              : *reinterpret_cast<const uint4*>(x_u + (g << 4) + 8u));
                const float sc = __half2float(__half(fp8_e4m3_to_halfraw(sc_u8)));
                acc = fmaf(b1_nvfp4_dot16_f16x_f32(qw, x0, x1), sc, acc);
            }
            acc = warp_sum(acc);
            if (lane == 0u) {
                const float pw = PdlV2 ? ld_coherent_f32(pair_w + off + ci) : pair_w[off + ci];
                total = fmaf(acc, pw * sc2, total);
            }
        }
    }
    return total;
}

template <bool ZeroOut, bool StreamHints, bool PdlV2, bool Sc6 = false>
__global__ void __launch_bounds__(128, 6)
nvfp4_grouped_down_b1_vec_kernel(const uint8_t* const* __restrict__ unique_slots,
                                 const uint32_t* __restrict__ unique_off,
                                 const uint32_t* __restrict__ unique_cnt,
                                 uint32_t max_unique,
                                 const float* __restrict__ pair_w,
                                 const uint16_t* __restrict__ inter_f16,
                                 float* __restrict__ out,
                                 uint32_t hidden_size,
                                 uint32_t inter_size,
                                 uint64_t down_data_off,
                                 uint64_t down_scale_off,
                                 uint64_t meta_off,
                                 const uint32_t* __restrict__ num_unique_dev) {
    constexpr uint32_t kMaxU = 8u;
    constexpr uint32_t kMaxSmemInter = 4096u;  // 8 KiB = 8 experts x 512 FP16
    __shared__ alignas(16) uint16_t s_inter[kMaxSmemInter];
    __shared__ const uint8_t* s_slot[kMaxU];
    __shared__ uint32_t s_off[kMaxU];
    __shared__ uint32_t s_cnt[kMaxU];
    __shared__ float s_sc2[kMaxU];
    __shared__ uint8_t s_dbase[kMaxU];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    uint32_t U = num_unique_dev ? (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev) : max_unique;
    if (U > max_unique) U = max_unique;
    if (U > kMaxU) U = kMaxU;

    if (tid < U) {
        const uint8_t* sl = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + tid) : unique_slots[tid];
        s_slot[tid] = sl;
        s_off[tid] = PdlV2 ? ld_coherent_u32(unique_off + tid) : unique_off[tid];
        s_cnt[tid] = PdlV2 ? ld_coherent_u32(unique_cnt + tid) : unique_cnt[tid];
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sl + meta_off);
        s_sc2[tid] = meta->down_weight_scale2;
        if constexpr (Sc6) s_dbase[tid] = static_cast<uint8_t>((meta->sc6_bases >> 16) & 0xFFu);
    }
    __syncthreads();

    const bool use_smem_inter = (U > 0u && U * inter_size <= kMaxSmemInter);
    if (use_smem_inter) {
        const uint32_t inter_u4 = inter_size >> 3;
        for (uint32_t u = 0u; u < U; ++u) {
            if (s_cnt[u] == 1u) {
                const uint16_t* src = inter_f16 + static_cast<size_t>(s_off[u]) * inter_size;
                uint4* dst4 = reinterpret_cast<uint4*>(s_inter + static_cast<size_t>(u) * inter_size);
                for (uint32_t i = tid; i < inter_u4; i += 128u) {
                    dst4[i] = PdlV2 ? ld_coherent_u4(src + (i << 3))
                                    : reinterpret_cast<const uint4*>(src)[i];
                }
            }
        }
        __syncthreads();
    }

    if (row < hidden_size) {
        const float total = b1_moe_down_row_accum<StreamHints, PdlV2, Sc6>(
            s_slot, s_off, s_cnt, s_sc2, s_dbase, s_inter, use_smem_inter,
            inter_f16, pair_w, U, row, inter_size, down_data_off, down_scale_off, lane, pol);
        if (lane == 0u) {
            if constexpr (ZeroOut) {
                out[row] = total;
            } else {
                out[row] += total;
            }
        }
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

template <bool DoNorm, bool StreamHints, bool PdlV2, bool Sc6 = false>
__global__ void __launch_bounds__(128, 6)
nvfp4_grouped_down_b1_vec_fused_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ unique_off,
                                       const uint32_t* __restrict__ unique_cnt,
                                       uint32_t max_unique,
                                       const float* __restrict__ pair_w,
                                       const uint16_t* __restrict__ inter_f16,
                                       uint32_t hidden_size,
                                       uint32_t inter_size,
                                       uint64_t down_data_off,
                                       uint64_t down_scale_off,
                                       uint64_t meta_off,
                                       const uint32_t* __restrict__ num_unique_dev,
                                       float* __restrict__ R,
                                       const float* __restrict__ shared_out,
                                       const float* __restrict__ shared_gate_scalars,
                                       const float* __restrict__ inject,
                                       const float* __restrict__ next_gamma,
                                       float* __restrict__ xn_out,
                                       float* __restrict__ tile_ss,
                                       uint32_t* __restrict__ retire_ctr,
                                       float eps,
                                       bool early_trigger) {
    constexpr uint32_t kMaxU = 8u;
    constexpr uint32_t kMaxSmemInter = 4096u;  // 8 KiB = 8 experts x 512 FP16
    constexpr uint32_t kHc = 4u;
    __shared__ alignas(16) uint16_t s_inter[kMaxSmemInter];
    __shared__ const uint8_t* s_slot[kMaxU];
    __shared__ uint32_t s_off[kMaxU];
    __shared__ uint32_t s_cnt[kMaxU];
    __shared__ float s_sc2[kMaxU];
    __shared__ uint8_t s_dbase[kMaxU];
    __shared__ float s_sg;
    __shared__ float s_inj_w[kHc];
    __shared__ float s_bo[4];
    __shared__ float s_inv_rms[kHc];
    __shared__ uint32_t s_is_last;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    uint32_t U = num_unique_dev ? (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev) : max_unique;
    if (U > max_unique) U = max_unique;
    if (U > kMaxU) U = kMaxU;

    if (tid < U) {
        const uint8_t* sl = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + tid) : unique_slots[tid];
        s_slot[tid] = sl;
        s_off[tid] = PdlV2 ? ld_coherent_u32(unique_off + tid) : unique_off[tid];
        s_cnt[tid] = PdlV2 ? ld_coherent_u32(unique_cnt + tid) : unique_cnt[tid];
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sl + meta_off);
        s_sc2[tid] = meta->down_weight_scale2;
        if constexpr (Sc6) s_dbase[tid] = static_cast<uint8_t>((meta->sc6_bases >> 16) & 0xFFu);
    } else if (tid == 32u) {
        const float raw_sg = PdlV2 ? ld_coherent_f32(shared_gate_scalars) : shared_gate_scalars[0];
        s_sg = 1.0f / (1.0f + expf(-raw_sg));
    } else if (tid >= 64u && tid < 64u + kHc) {
        const uint32_t c = tid - 64u;
        const float raw_inj = PdlV2 ? ld_coherent_f32(inject + c) : inject[c];
        s_inj_w[c] = 2.0f / (1.0f + expf(-(raw_inj * 0.25f)));
    }
    __syncthreads();

    const bool use_smem_inter = (U > 0u && U * inter_size <= kMaxSmemInter);
    if (use_smem_inter) {
        const uint32_t inter_u4 = inter_size >> 3;
        for (uint32_t u = 0u; u < U; ++u) {
            if (s_cnt[u] == 1u) {
                const uint16_t* src = inter_f16 + static_cast<size_t>(s_off[u]) * inter_size;
                uint4* dst4 = reinterpret_cast<uint4*>(s_inter + static_cast<size_t>(u) * inter_size);
                for (uint32_t i = tid; i < inter_u4; i += 128u) {
                    dst4[i] = PdlV2 ? ld_coherent_u4(src + (i << 3))
                                    : reinterpret_cast<const uint4*>(src)[i];
                }
            }
        }
        __syncthreads();
    }

    const float total = (row < hidden_size)
                            ? b1_moe_down_row_accum<StreamHints, PdlV2, Sc6>(
                                  s_slot, s_off, s_cnt, s_sc2, s_dbase, s_inter, use_smem_inter,
                                  inter_f16, pair_w, U, row, inter_size, down_data_off, down_scale_off, lane, pol)
                            : 0.0f;
    if (lane == 0u) {
        if (row < hidden_size) {
            const float sh = PdlV2 ? ld_coherent_f32(shared_out + row) : shared_out[row];
            s_bo[warp] = fmaf(sh, s_sg, total);
        } else {
            s_bo[warp] = 0.0f;
        }
    }
    __syncthreads();

    // Epilogue Step E2: coalesced 4-stream HC post-residual write (+ 4-lane sum_sq per stream when DoNorm).
    if (warp == 0u) {
        float sq = 0.0f;
        if (lane < 16u) {
            const uint32_t c = lane >> 2;
            const uint32_t r = lane & 3u;
            const uint32_t row_r = blockIdx.x * 4u + r;
            if (row_r < hidden_size) {
                const size_t r_idx = static_cast<size_t>(c) * hidden_size + row_r;
                const float rv = fmaf(s_bo[r], s_inj_w[c], R[r_idx]);
                R[r_idx] = rv;
                if constexpr (DoNorm) sq = rv * rv;
            }
        }
        if constexpr (DoNorm) {
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            if (lane < 16u && (lane & 3u) == 0u) {
                tile_ss[static_cast<size_t>(lane >> 2) * gridDim.x + blockIdx.x] = sq;
            }
        }
    }

    if constexpr (!DoNorm) {
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        return;
    }

    // Epilogue Step E3 (DoNorm): self-resetting retirement barrier -> last CTA computes exact RMSNorm -> xn_out.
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
    if (s_is_last == 0u) {
        return;
    }
    if constexpr (PdlV2) {
        if (early_trigger) ::extensa::pdl_trigger();
    }

    // Last CTA Phase C1: 4 warps = 1 warp per HC stream c = 0..3 reduces tile_ss[c, 0..gridDim.x-1].
    const uint32_t num_tiles = gridDim.x;
    const float inv_hidden = 1.0f / static_cast<float>(hidden_size);
    {
        float sum = 0.0f;
        const float* ss_row = tile_ss + static_cast<size_t>(warp) * num_tiles;
        for (uint32_t ti = lane; ti < num_tiles; ti += 32u) {
            sum += __ldcg(ss_row + ti);
        }
        sum = warp_sum(sum);
        if (lane == 0u) {
            s_inv_rms[warp] = rsqrtf(sum * inv_hidden + eps);
        }
    }
    __syncthreads();

    // Last CTA Phase C2: vectorized float4 R -> xn_out across all 4 streams (L2-hot).
    const uint32_t n_f4 = hidden_size >> 2;
    const auto* r_f4 = reinterpret_cast<const float4*>(R);
    auto* xn_f4 = reinterpret_cast<float4*>(xn_out);
    for (uint32_t c = 0u; c < kHc; ++c) {
        const auto* g_f4 = reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(c) * hidden_size);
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

// Large-Blackwell 8-row NVFP4 Down Decode Kernel (170-SM RTX 5090: 256 CTAs instead of 128):
// - Grid: (ceil(hidden_size / 8)), Block: 512 (4 K-groups x DownPar=4 expert slots), 2 CTAs/SM.
// - Each warp streams TWO experts per iteration (slot p handles u = base + p and u = base + p + 4),
//   so every CTA keeps the 16-row kernel's bytes in flight while halving the serial expert loop.
// - Slot p still accumulates experts p, p+4, p+8, ... in the same order with the same fmaf chain,
//   and each row's MMA sequence is unchanged: output is bit-identical to the 16-row kernel.
// - ZERO global atomics, ZERO memset, CUDA-graph safe via num_unique_dev.
template <bool ZeroOut, bool StreamHints = false, bool PdlV2 = true, bool Sc6 = false>
__global__ void __launch_bounds__(512, 2)
nvfp4_grouped_down_stream8_r8_kernel(const uint8_t* const* __restrict__ unique_slots,
                                     const uint32_t* __restrict__ unique_off,
                                     const uint32_t* __restrict__ unique_cnt,
                                     uint32_t max_unique,
                                     const uint32_t* __restrict__ pair_tok,
                                     const float* __restrict__ pair_w,
                                     const uint16_t* __restrict__ inter_f16,
                                     float* __restrict__ out,
                                     uint32_t batch,
                                     uint32_t hidden_size,
                                     uint32_t inter_size,
                                     uint64_t down_data_off,
                                     uint64_t down_scale_off,
                                     uint64_t meta_off,
                                     const uint32_t* __restrict__ num_unique_dev = nullptr) {
    constexpr uint32_t DownPar = 4u;
    constexpr uint32_t kDownGroups = 4u;
    constexpr uint32_t kDownWarps = kDownGroups * DownPar;
    constexpr uint32_t kThreads = kDownWarps * 32u;
    constexpr uint32_t kMaxM = 8u;
    constexpr uint32_t kTile = 8u;
    constexpr uint32_t kYbufStride = kTile + 2u;
    constexpr uint32_t kMaxCachedU = 64u;
    constexpr uint32_t kExpPerWarp = 2u;
    constexpr uint32_t kUStep = DownPar * kExpPerWarp;

    __shared__ float s_part[2][kDownWarps][kExpPerWarp][2][32];
    __shared__ float s_ybuf[DownPar][kMaxM][kYbufStride];
    __shared__ const uint8_t* s_slot[kMaxCachedU];
    __shared__ uint32_t s_off[kMaxCachedU];
    __shared__ uint32_t s_cnt[kMaxCachedU];
    __shared__ float s_sc2[kMaxCachedU];
    __shared__ uint8_t s_dbase[kMaxCachedU];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t tile = blockIdx.x;
    const uint64_t pol = stream_evict_policy<StreamHints>();

    constexpr uint32_t kYbufElems = DownPar * kMaxM * kYbufStride;
    float* ybuf_flat = &s_ybuf[0][0][0];
    for (uint32_t i = tid; i < kYbufElems; i += kThreads) {
        ybuf_flat[i] = 0.0f;
    }

    if constexpr (PdlV2) {
        ::extensa::pdl_wait();
        asm volatile("" ::: "memory");
    }

    uint32_t U = num_unique_dev ? (PdlV2 ? ld_coherent_u32(num_unique_dev) : *num_unique_dev) : max_unique;
    if (U > max_unique) U = max_unique;

    if (tid < U && tid < kMaxCachedU) {
        const uint8_t* sl = PdlV2 ? stream8_ld_coherent_ptr(unique_slots + tid) : unique_slots[tid];
        s_slot[tid] = sl;
        s_off[tid] = PdlV2 ? ld_coherent_u32(unique_off + tid) : unique_off[tid];
        s_cnt[tid] = PdlV2 ? ld_coherent_u32(unique_cnt + tid) : unique_cnt[tid];
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(sl + meta_off);
        s_sc2[tid] = meta->down_weight_scale2;
        if constexpr (Sc6) s_dbase[tid] = static_cast<uint8_t>((meta->sc6_bases >> 16) & 0xFFu);
    }
    __syncthreads();

    const uint32_t p = warp / kDownGroups;
    const uint32_t j_warp = warp & (kDownGroups - 1u);
    const uint32_t r0 = tile * kTile + g;
    const uint32_t r0_s = (r0 < hidden_size) ? r0 : (hidden_size - 1u);
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t r0_data_off = r0_s * (inter_size >> 1);
    const uint32_t r0_scale_off = r0_s * row_scale_bytes;
    const uint32_t n_kchunks = inter_size >> 7;

    const auto ld_cnt = [&](uint32_t u) -> uint32_t {
        return (u < U) ? ((u < kMaxCachedU) ? s_cnt[u] : (PdlV2 ? ld_coherent_u32(unique_cnt + u) : unique_cnt[u])) : 0u;
    };
    const auto ld_off = [&](uint32_t u) -> uint32_t {
        return (u < kMaxCachedU) ? s_off[u] : (PdlV2 ? ld_coherent_u32(unique_off + u) : unique_off[u]);
    };
    const auto ld_slot = [&](uint32_t u) -> const uint8_t* {
        return (u < kMaxCachedU) ? s_slot[u] : (PdlV2 ? stream8_ld_coherent_ptr(unique_slots + u) : unique_slots[u]);
    };

    uint32_t stage = 0u;
#pragma unroll 1
    for (uint32_t base = 0u; base < U; base += kUStep) {
        const uint32_t st = stage;
        const uint32_t ua = base + p;
        const uint32_t ub = ua + DownPar;
        const uint32_t cnt_a = ld_cnt(ua);
        const uint32_t cnt_b = ld_cnt(ub);
        const uint32_t off_a = (cnt_a > 0u) ? ld_off(ua) : 0u;
        const uint32_t off_b = (cnt_b > 0u) ? ld_off(ub) : 0u;
        float da[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (cnt_a > 0u || cnt_b > 0u) {
            // Warp-uniform: cnt_a/cnt_b depend only on (base, p).
            const uint8_t* slot_a = (cnt_a > 0u) ? ld_slot(ua) : nullptr;
            const uint8_t* slot_b = (cnt_b > 0u) ? ld_slot(ub) : nullptr;
            uint32_t dbase_a = 0u, dbase_b = 0u;
            if constexpr (Sc6) {
                if (cnt_a > 0u) {
                    dbase_a = (ua < kMaxCachedU) ? static_cast<uint32_t>(s_dbase[ua])
                                                 : ((reinterpret_cast<const ExpertMetaSc6Pod*>(slot_a + meta_off)->sc6_bases >> 16) & 0xFFu);
                }
                if (cnt_b > 0u) {
                    dbase_b = (ub < kMaxCachedU) ? static_cast<uint32_t>(s_dbase[ub])
                                                 : ((reinterpret_cast<const ExpertMetaSc6Pod*>(slot_b + meta_off)->sc6_bases >> 16) & 0xFFu);
                }
            }
            const uint16_t* x_a = (g < cnt_a) ? (inter_f16 + static_cast<size_t>(off_a + g) * inter_size) : nullptr;
            const uint16_t* x_b = (g < cnt_b) ? (inter_f16 + static_cast<size_t>(off_b + g) * inter_size) : nullptr;
#pragma unroll 1
            for (uint32_t kc = j_warp; kc < n_kchunks; kc += kDownGroups) {
                const uint32_t c = (kc << 2) + t;
                const uint32_t c16 = c << 4;
                const uint32_t sc_step = Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1);
                // Issue both experts' weight + scale loads before any MMA.
                uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = make_uint4(0u, 0u, 0u, 0u);
                uint16_t sa = 0u, sb = 0u;
                if (cnt_a > 0u) {
                    qa = stream8_ld_w_v4<StreamHints>(slot_a + down_data_off + (r0_data_off + c16), pol);
                    sa = stream8_ld_scale2(slot_a + down_scale_off + (r0_scale_off + sc_step));
                }
                if (cnt_b > 0u) {
                    qb = stream8_ld_w_v4<StreamHints>(slot_b + down_data_off + (r0_data_off + c16), pol);
                    sb = stream8_ld_scale2(slot_b + down_scale_off + (r0_scale_off + sc_step));
                }
                if constexpr (Sc6) {
                    sc6_stream8_unpack_dual_pairs(sa, sb, g, t, dbase_a, dbase_b, sa, sb);
                }
                if (cnt_a > 0u) stream8_mma_chunk128_r8<PdlV2>(da, qa, sa, x_a ? (x_a + (c << 5)) : nullptr);
                if (cnt_b > 0u) stream8_mma_chunk128_r8<PdlV2>(db, qb, sb, x_b ? (x_b + (c << 5)) : nullptr);
            }
        }

        s_part[st][warp][0][0][lane] = da[0];
        s_part[st][warp][0][1][lane] = da[1];
        s_part[st][warp][1][0][lane] = db[0];
        s_part[st][warp][1][1][lane] = db[1];
        __syncthreads();

        // A token can change column parity (and thus writer warp) between experts.
        // Finish a before b to preserve the 16-row kernel's ascending-u order per slot.
#pragma unroll
        for (uint32_t e = 0u; e < kExpPerWarp; ++e) {
            if (j_warp < 2u) {
                const uint32_t v = j_warp;
                const uint32_t col = 2u * t + v;
                const uint32_t cnt = e ? cnt_b : cnt_a;
                if (cnt > 0u && col < cnt && col < kMaxM) {
                    const uint32_t u = e ? ub : ua;
                    const uint32_t off = e ? off_b : off_a;
                    float sum = 0.0f;
#pragma unroll
                    for (uint32_t grp = 0u; grp < kDownGroups; ++grp) {
                        sum += s_part[st][p * kDownGroups + grp][e][v][lane];
                    }
                    const uint32_t tok = PdlV2 ? ld_coherent_u32(pair_tok + off + col) : pair_tok[off + col];
                    const float sc2 = (u < kMaxCachedU)
                        ? s_sc2[u]
                        : reinterpret_cast<const ExpertMetaSc6Pod*>(ld_slot(u) + meta_off)->down_weight_scale2;
                    const float w_eff = (PdlV2 ? ld_coherent_f32(pair_w + off + col) : pair_w[off + col]) * sc2;
                    if (tok < batch) {
                        s_ybuf[p][tok][g] = fmaf(sum, w_eff, s_ybuf[p][tok][g]);
                    }
                }
            }
            if (e + 1u < kExpPerWarp) __syncthreads();
        }
        stage ^= 1u;
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
    __syncthreads();

    for (uint32_t idx = tid; idx < kTile * batch; idx += kThreads) {
        const uint32_t r = idx & (kTile - 1u);
        const uint32_t n = idx >> 3;
        const uint32_t row = tile * kTile + r;
        if (row < hidden_size) {
            float acc = 0.0f;
#pragma unroll
            for (uint32_t pp = 0u; pp < DownPar; ++pp) {
                acc += s_ybuf[pp][n][r];
            }
            const size_t dst_idx = static_cast<size_t>(n) * hidden_size + row;
            if constexpr (ZeroOut) {
                out[dst_idx] = acc;
            } else {
                out[dst_idx] += acc;
            }
        }
    }
}

// qwengine 2.0 commit f7fd539: Select top-8 raw logits BEFORE softmax (256 -> 8 expf calls!).
// Softmax is strictly monotone and top-8 weights are renormalized, so the full-256 denominator cancels
// identically while preserving exact tie-breaking (lower expert id wins via q6_lmhead_order_key).
__global__ void __launch_bounds__(32)
moe_router_top8_first_kernel(const float* __restrict__ logits,
                             int32_t* __restrict__ ids,
                             float* __restrict__ weights,
                             uint32_t batch) {
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (t >= batch) return;
    const float* row = logits + static_cast<size_t>(t) * 256u;

    uint64_t keys[8];
    uint64_t my_best = 0ull;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint64_t key = q6_lmhead_order_key(row[lane + i * 32u], lane + i * 32u);
        keys[i] = key;
        if (key > my_best) my_best = key;
    }

    int32_t my_sel_e = 0;
    float my_sel_v = 0.0f;
    float vmax = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint64_t win = my_best;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xffffffffu, win, off);
            if (other > win) win = other;
        }
        if (k == 0u) vmax = q6_lmhead_key_to_f32(win);
        if (lane == k) {
            my_sel_e = q6_lmhead_key_to_id(win);
            my_sel_v = q6_lmhead_key_to_f32(win);
        }
        if (my_best == win) {
            uint64_t next = 0ull;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (keys[i] == win) {
                    keys[i] = 0ull;
                } else if (keys[i] > next) {
                    next = keys[i];
                }
            }
            my_best = next;
        }
    }

    if (lane < 8u) {
        const float w_raw = expf(my_sel_v - vmax);
        float wsum = w_raw;
        wsum += __shfl_xor_sync(0xffu, wsum, 4);
        wsum += __shfl_xor_sync(0xffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffu, wsum, 1);
        const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        ids[static_cast<size_t>(t) * 8u + lane] = my_sel_e;
        weights[static_cast<size_t>(t) * 8u + lane] = w_raw * inv_w;
    }
}

// Hardware FP8-E4M3x2 -> packed FP16x2 (sm_89+ / sm_120a) or branchless SWAR unpack (sm_86) for mma.sync.m16n8k16.f16.

template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_f16_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ unique_off,
                                    const uint32_t* __restrict__ unique_cnt,
                                    const uint32_t* __restrict__ pair_tok,
                                    const uint16_t* __restrict__ x_f16,
                                    uint16_t* __restrict__ inter_f16,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t meta_off,
                                    const uint32_t* __restrict__ num_unique_dev = nullptr,
                                    float gate_softcap = 0.0f,
                                    float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0 || blockIdx.x * 32u >= inter_size) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint32_t sc_base = Sc6 ? (is_up ? ((meta->sc6_bases >> 8) & 0xFFu) : (meta->sc6_bases & 0xFFu)) : 0u;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_up_out[32][8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (x_f16 + static_cast<size_t>(s_tok[g]) * hidden_size) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (x_g) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
                xv0 = xp[0];
                xv1 = xp[1];
            }

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }

        const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
            s_up_out[lr0][col0] = d[0] * sc2;
            s_up_out[lr0][col1] = d[1] * sc2;
            s_up_out[lr1][col0] = d[2] * sc2;
            s_up_out[lr1][col1] = d[3] * sc2;
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
            if (r0_ok) {
                if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = sw_f16(d[0] * sc2, s_up_out[lr0][col0]);
                if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = sw_f16(d[1] * sc2, s_up_out[lr0][col1]);
            }
            if (r1_ok) {
                if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = sw_f16(d[2] * sc2, s_up_out[lr1][col0]);
                if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = sw_f16(d[3] * sc2, s_up_out[lr1][col1]);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Zero-barrier Direct-FP16 Grouped NVFP4 Down + Atomic Accumulate kernel (321 GB/s on GDDR7!).
template <bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_f16_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ unique_off,
                                       const uint32_t* __restrict__ unique_cnt,
                                       const uint32_t* __restrict__ pair_tok,
                                       const float* __restrict__ pair_w,
                                       const uint16_t* __restrict__ inter_f16,
                                       float* __restrict__ out,
                                       uint32_t hidden_size,
                                       uint32_t inter_size,
                                       uint64_t down_data_off,
                                       uint64_t down_scale_off,
                                       uint64_t meta_off,
                                       const uint32_t* __restrict__ num_unique_dev = nullptr) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0 || blockIdx.x * 64u >= hidden_size) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t sc_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + g) * inter_size) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (x_g) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
                xv0 = xp[0];
                xv1 = xp[1];
            }

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }

        const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
        if (r0_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[0] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[1] * s_w[col1]);
        }
        if (r1_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[2] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[3] * s_w[col1]);
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Blackwell FP16 Tensor Core grouped NVFP4 Gate + Up + SwiGLU kernel!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                const uint32_t* __restrict__ unique_off,
                                const uint32_t* __restrict__ unique_cnt,
                                const uint32_t* __restrict__ pair_tok,
                                const float* __restrict__ x,
                                float* __restrict__ inter,
                                uint32_t hidden_size,
                                uint32_t inter_size,
                                uint64_t gate_data_off,
                                uint64_t gate_scale_off,
                                uint64_t up_data_off,
                                uint64_t up_scale_off,
                                uint64_t meta_off,
                                float gate_softcap = 0.0f,
                                float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0 || blockIdx.x * 32u >= inter_size) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint32_t sc_base = Sc6 ? (is_up ? ((meta->sc6_bases >> 8) & 0xFFu) : (meta->sc6_bases & 0xFFu)) : 0u;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint16_t s_x[2][8][72];
    __shared__ uint32_t s_tok[8];
    __shared__ float s_up_out[32][8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t stage = 0;
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t j = idx & 63u;
                s_x[stage][b][j] = (b < tc) ? f32_to_f16_clamped(x[static_cast<size_t>(s_tok[b]) * hidden_size + k0 + j]) : 0u;
            }
            __syncthreads();

            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
            stage ^= 1u;
        }

        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        const uint32_t lr0 = sub_w * 16u + g;
        const uint32_t lr1 = lr0 + 8u;
        if (is_up) {
            s_up_out[lr0][col0] = d[0] * sc2;
            s_up_out[lr0][col1] = d[1] * sc2;
            s_up_out[lr1][col0] = d[2] * sc2;
            s_up_out[lr1][col1] = d[3] * sc2;
        }
        __syncthreads();
        if (!is_up) {
            auto swiglu_val = [&](float gv, float uv) -> float {
                if constexpr (HasSoftcap) {
                    return gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
                } else {
                    return (gv / (1.0f + expf(-gv))) * uv;
                }
            };
            if (r0_ok) {
                if (col0 < tc) inter[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = swiglu_val(d[0] * sc2, s_up_out[lr0][col0]);
                if (col1 < tc) inter[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = swiglu_val(d[1] * sc2, s_up_out[lr0][col1]);
            }
            if (r1_ok) {
                if (col0 < tc) inter[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = swiglu_val(d[2] * sc2, s_up_out[lr1][col0]);
                if (col1 < tc) inter[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = swiglu_val(d[3] * sc2, s_up_out[lr1][col1]);
            }
        }
        __syncthreads();
    }
}

// Blackwell FP16 Tensor Core grouped NVFP4 Down + Atomic Accumulate kernel!
template <bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                   const uint32_t* __restrict__ unique_off,
                                   const uint32_t* __restrict__ unique_cnt,
                                   const uint32_t* __restrict__ pair_tok,
                                   const float* __restrict__ pair_w,
                                   const float* __restrict__ inter,
                                   float* __restrict__ out,
                                   uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint64_t down_data_off,
                                   uint64_t down_scale_off,
                                   uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0 || blockIdx.x * 64u >= hidden_size) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t sc_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * sc_stride;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * sc_stride;

    __shared__ uint16_t s_x[2][8][72];
    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t stage = 0;
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                if constexpr (Sc6) {
                    const uint32_t boff = ((gbase >> 2) + c) * 3u;
                    sc0_pack = in_bounds ? sc6_load_4_u32(s_r0 + boff, sc_base) : 0u;
                    sc1_pack = in_bounds ? sc6_load_4_u32(s_r1 + boff, sc_base) : 0u;
                } else {
                    sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                    sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
                }
            }
            for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t j = idx & 63u;
                s_x[stage][b][j] = (b < tc) ? f32_to_f16_clamped(inter[static_cast<size_t>(off + t0 + b) * inter_size + k0 + j]) : 0u;
            }
            __syncthreads();

            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
            stage ^= 1u;
        }

        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        if (r0_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[0] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[1] * s_w[col1]);
        }
        if (r1_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[2] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[3] * s_w[col1]);
        }
        __syncthreads();
    }
}

// Grouped NVFP4 gate/up + SwiGLU kernel:
// Grid: (ceil(inter_size / 8), num_unique), Block: (32, 8).
// Reads gate+up NVFP4 weights ONCE per tile of up to 4 tokens routed to the same expert!
template <bool HasSoftcap, bool Sc6 = false>
__global__ void nvfp4_grouped_gate_up_kernel(const uint8_t* const* __restrict__ unique_slots,
                                             const uint32_t* __restrict__ unique_off,
                                             const uint32_t* __restrict__ unique_cnt,
                                             const uint32_t* __restrict__ pair_tok,
                                             const float* __restrict__ x,
                                             float* __restrict__ inter,
                                             uint32_t hidden_size,
                                             uint32_t inter_size,
                                             uint64_t gate_data_off,
                                             uint64_t gate_scale_off,
                                             uint64_t up_data_off,
                                             uint64_t up_scale_off,
                                             uint64_t meta_off,
                                             float gate_softcap = 0.0f,
                                             float up_softcap = 0.0f) {
    extern __shared__ float s_x[];  // 4 * hidden_size floats (32 KB for H=2048)
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_f4 = hidden_size >> 2;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;
    const uint32_t g_base = Sc6 ? (meta->sc6_bases & 0xFFu) : 0u;
    const uint32_t u_base = Sc6 ? ((meta->sc6_bases >> 8) & 0xFFu) : 0u;

    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * sc_stride;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * sc_stride;

    const uint4* g_v4 = reinterpret_cast<const uint4*>(g_data);
    const uint4* u_v4 = reinterpret_cast<const uint4*>(u_data);
    const uint16_t* g_s2 = reinterpret_cast<const uint16_t*>(g_scale);
    const uint16_t* u_s2 = reinterpret_cast<const uint16_t*>(u_scale);
    const uint32_t num_pairs = num_groups >> 1;

    float4* s_x4 = reinterpret_cast<float4*>(s_x);
    const float4* x_g4 = reinterpret_cast<const float4*>(x);

    for (uint32_t t0 = 0; t0 < cnt; t0 += 4u) {
        const uint32_t tc = (cnt - t0 < 4u) ? (cnt - t0) : 4u;
        for (uint32_t j = 0; j < tc; ++j) {
            const uint32_t tok = pair_tok[off + t0 + j];
            const float4* src = x_g4 + static_cast<size_t>(tok) * n_f4;
            float4* dst = s_x4 + static_cast<size_t>(j) * n_f4;
            for (uint32_t i = tid; i < n_f4; i += 256u) {
                dst[i] = src[i];
            }
        }
        __syncthreads();

        if (row < inter_size) {
            float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (uint32_t p = lane; p < num_pairs; p += 32u) {
                const uint4 gv = g_v4[p];
                const uint4 uv = u_v4[p];
                const uint16_t gs = Sc6 ? sc6_load_pair(g_scale, p, g_base) : g_s2[p];
                const uint16_t us = Sc6 ? sc6_load_pair(u_scale, p, u_base) : u_s2[p];
                const uint2 g0 = make_uint2(gv.x, gv.y);
                const uint2 g1 = make_uint2(gv.z, gv.w);
                const uint2 u0 = make_uint2(uv.x, uv.y);
                const uint2 u1 = make_uint2(uv.z, uv.w);
                const uint8_t gs0 = static_cast<uint8_t>(gs & 0xFFu);
                const uint8_t gs1 = static_cast<uint8_t>(gs >> 8);
                const uint8_t us0 = static_cast<uint8_t>(us & 0xFFu);
                const uint8_t us1 = static_cast<uint8_t>(us >> 8);

                for (uint32_t j = 0; j < tc; ++j) {
                    const float4* xp0 = s_x4 + static_cast<size_t>(j) * n_f4 + p * 8u;
                    const float4* xp1 = xp0 + 4u;
                    g_acc[j] += nvfp4_group16_dot_hw(g0, gs0, xp0);
                    g_acc[j] += nvfp4_group16_dot_hw(g1, gs1, xp1);
                    u_acc[j] += nvfp4_group16_dot_hw(u0, us0, xp0);
                    u_acc[j] += nvfp4_group16_dot_hw(u1, us1, xp1);
                }
            }

            for (uint32_t j = 0; j < tc; ++j) {
                const float gsum = warp_sum(g_acc[j]);
                const float usum = warp_sum(u_acc[j]);
                if (lane == 0) {
                    const float gv = gsum * g_sc2;
                    const float uv = usum * u_sc2;
                    if constexpr (HasSoftcap) {
                        inter[static_cast<size_t>(off + t0 + j) * inter_size + row] =
                            gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
                    } else {
                        const float silu_g = gv / (1.0f + expf(-gv));
                        inter[static_cast<size_t>(off + t0 + j) * inter_size + row] = silu_g * uv;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Grouped NVFP4 down projection + atomic accumulate into out[tok, row]:
// Grid: (ceil(hidden_size / 8), num_unique), Block: (32, 8).
// Reads down NVFP4 weights ONCE per tile of up to 8 tokens routed to the same expert!
template <bool Sc6 = false>
__global__ void nvfp4_grouped_down_accum_kernel(const uint8_t* const* __restrict__ unique_slots,
                                                const uint32_t* __restrict__ unique_off,
                                                const uint32_t* __restrict__ unique_cnt,
                                                const uint32_t* __restrict__ pair_tok,
                                                const float* __restrict__ pair_w,
                                                const float* __restrict__ inter,
                                                float* __restrict__ out,
                                                uint32_t hidden_size,
                                                uint32_t inter_size,
                                                uint64_t down_data_off,
                                                uint64_t down_scale_off,
                                                uint64_t meta_off) {
    extern __shared__ float s_inter[];  // 8 * inter_size floats (16 KB for inter=512)
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_f4 = inter_size >> 2;
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t sc_stride = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t row_data_bytes = inter_size >> 1;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint32_t d_base = Sc6 ? ((meta->sc6_bases >> 16) & 0xFFu) : 0u;
    const uint2* d_v2 = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * row_data_bytes);
    const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * sc_stride;

    float4* sh_f4 = reinterpret_cast<float4*>(s_inter);
    const float4* in_f4 = reinterpret_cast<const float4*>(inter);

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        const uint32_t total_f4 = tc * n_f4;
        const float4* src_base = in_f4 + static_cast<size_t>(off + t0) * n_f4;
        for (uint32_t i = tid; i < total_f4; i += 256u) {
            sh_f4[i] = src_base[i];
        }
        __syncthreads();

        if (row < hidden_size) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t g = lane; g < num_groups; g += 32u) {
                const uint2 dv = d_v2[g];
                const uint8_t ds = Sc6 ? sc6_load_1(d_scale, g, d_base) : d_scale[g];
                for (uint32_t j = 0; j < tc; ++j) {
                    acc[j] += nvfp4_group16_dot_hw(dv, ds, sh_f4 + static_cast<size_t>(j) * n_f4 + g * 4u);
                }
            }
            for (uint32_t j = 0; j < tc; ++j) {
                const float sum = warp_sum(acc[j]);
                if (lane == 0) {
                    atomicAdd(&out[static_cast<size_t>(s_tok[j]) * hidden_size + row], sum * s_w[j]);
                }
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// NVFP4 Four-over-Six dense GEMV & Blackwell FP16 Tensor Core batched GEMV
// -----------------------------------------------------------------------------
__global__ void gemv_nvfp4_warp_kernel(const uint8_t* __restrict__ w_data,
                                       const uint8_t* __restrict__ g_scales,
                                       const float* __restrict__ r_scales,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = cols >> 4;
    const uint2* w_v2 = reinterpret_cast<const uint2*>(w_data + static_cast<size_t>(row) * (cols >> 1));
    const uint8_t* gs = g_scales + static_cast<size_t>(row) * num_groups;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        acc += nvfp4_group16_dot_hw(w_v2[g], gs[g], x4 + g * 4u);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y[row] = acc * r_scales[row];
    }
}

// Blackwell W4A16 FP16 Tensor Core batched NVFP4 GEMM (exact FP16 activations + Four-over-Six NVFP4 weights!).
// Uses coalesced 16B (4x uint32) scale prefetch across 4 K-tiles + native cvt.rn.f16x2.e2m1x2 -> ~6% RMSE (2x cleaner than W4A4!).
__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_batch8_large_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ g_scales,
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

    const uint32_t warp_row0 = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = warp_row0 + g;
    const uint32_t r1 = warp_row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = g_scales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = g_scales + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint16_t s_x[2][8][72];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t stage = 0;

    uint32_t sc0_pack = 0u, sc1_pack = 0u;
    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        const uint32_t sub = (k0 >> 6) & 3u;
        if (sub == 0u) {
            const uint32_t gbase = k0 >> 4;
            const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
            sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
            sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
        }
        for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
            const uint32_t b = idx >> 6;
            const uint32_t j = idx & 63u;
            s_x[stage][b][j] = (b < batch) ? f32_to_f16_clamped(x[static_cast<size_t>(b) * cols + k0 + j]) : 0u;
        }
        __syncthreads();

        const uint32_t src_lane = (g << 2) | sub;
        const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
        const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];

        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
            xv1.z, xv1.w);
        stage ^= 1u;
    }

    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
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

__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_batch8_small_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ g_scales,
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

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = g_scales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = g_scales + static_cast<size_t>(r1_s) * num_groups;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    auto run_k64 = [&](uint32_t k0, uint32_t s0_word, uint32_t s1_word) {
        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
            xv1.z, xv1.w);
    };

    if ((cols & 255u) == 0u) {
        // Coalesced 16B scale prefetch: 4 lanes c=0..3 load 16 contiguous group scales once per 256 cols!
        for (uint32_t k0 = warp * 256u; k0 < cols; k0 += 1024u) {
            const uint32_t s0_chunk = reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4))[c];
            const uint32_t s1_chunk = reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                const uint32_t s0_word = __shfl_sync(0xffffffffu, s0_chunk, src_lane);
                const uint32_t s1_word = __shfl_sync(0xffffffffu, s1_chunk, src_lane);
                run_k64(k0 + sub * 64u, s0_word, s1_word);
            }
        }
    } else {
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            const uint32_t s0_word = *reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4));
            const uint32_t s1_word = *reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4));
            run_k64(k0, s0_word, s1_word);
        }
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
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
    ::extensa::pdl_trigger();
}

// Fused NVFP4 (4/6) Gate + Up + SwiGLU TC GEMV (1 <= batch <= 8, 16 rows/block, 4-warp Split-K, coalesced 16B scales):
// Reads x ONCE for both gate and up, eliminates 2 extra launches & 384 KB intermediate R/W per DFlash2 MLP layer!
__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_gate_up_swiglu_kernel(const uint8_t* __restrict__ g_data,
                                    const uint8_t* __restrict__ g_gscales,
                                    const float* __restrict__ g_rscales,
                                    const uint8_t* __restrict__ u_data,
                                    const uint8_t* __restrict__ u_gscales,
                                    const float* __restrict__ u_rscales,
                                    const float* __restrict__ x,
                                    float* __restrict__ out,
                                    uint32_t batch,
                                    uint32_t rows,
                                    uint32_t cols) {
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

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* gw_r0 = g_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* gw_r1 = g_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* gs_r0 = g_gscales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* gs_r1 = g_gscales + static_cast<size_t>(r1_s) * num_groups;
    const uint8_t* uw_r0 = u_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* uw_r1 = u_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* us_r0 = u_gscales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* us_r1 = u_gscales + static_cast<size_t>(r1_s) * num_groups;

    float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float du[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ::extensa::pdl_wait();

    auto run_k64 = [&](uint32_t k0, uint32_t gs0_w, uint32_t gs1_w, uint32_t us0_w, uint32_t us1_w) {
        const uint32_t grp = (k0 >> 4) + c;
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        {
            const uint2 u0 = reinterpret_cast<const uint2*>(gw_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(gw_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_w >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_w >> (c * 8u)) & 0xFFu))));
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }
        {
            const uint2 u0 = reinterpret_cast<const uint2*>(uw_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(uw_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((us0_w >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((us1_w >> (c * 8u)) & 0xFFu))));
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }
    };

    if ((cols & 255u) == 0u) {
        for (uint32_t k0 = warp * 256u; k0 < cols; k0 += 1024u) {
            const uint32_t gs0_c = reinterpret_cast<const uint32_t*>(gs_r0 + (k0 >> 4))[c];
            const uint32_t gs1_c = reinterpret_cast<const uint32_t*>(gs_r1 + (k0 >> 4))[c];
            const uint32_t us0_c = reinterpret_cast<const uint32_t*>(us_r0 + (k0 >> 4))[c];
            const uint32_t us1_c = reinterpret_cast<const uint32_t*>(us_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                run_k64(k0 + sub * 64u,
                        __shfl_sync(0xffffffffu, gs0_c, src_lane),
                        __shfl_sync(0xffffffffu, gs1_c, src_lane),
                        __shfl_sync(0xffffffffu, us0_c, src_lane),
                        __shfl_sync(0xffffffffu, us1_c, src_lane));
            }
        }
    } else {
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            run_k64(k0,
                    *reinterpret_cast<const uint32_t*>(gs_r0 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(gs_r1 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(us_r0 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(us_r1 + (k0 >> 4)));
        }
    }

    __shared__ float s_g[4][16][8];
    __shared__ float s_u[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_g[warp][g][col0] = dg[0];
    s_g[warp][g][col1] = dg[1];
    s_g[warp][g + 8u][col0] = dg[2];
    s_g[warp][g + 8u][col1] = dg[3];
    s_u[warp][g][col0] = du[0];
    s_u[warp][g][col1] = du[1];
    s_u[warp][g + 8u][col0] = du[2];
    s_u[warp][g + 8u][col1] = du[3];
    __syncthreads();

    if (warp == 0) {
        auto swiglu_val = [](float gv, float uv) -> float {
            return (gv / (1.0f + expf(-gv))) * uv;
        };
        if (r0_ok) {
            const float gsc = g_rscales[r0];
            const float usc = u_rscales[r0];
            if (col0 < batch) {
                const float gv = (s_g[0][g][col0] + s_g[1][g][col0] + s_g[2][g][col0] + s_g[3][g][col0]) * gsc;
                const float uv = (s_u[0][g][col0] + s_u[1][g][col0] + s_u[2][g][col0] + s_u[3][g][col0]) * usc;
                out[static_cast<size_t>(col0) * rows + r0] = swiglu_val(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_g[0][g][col1] + s_g[1][g][col1] + s_g[2][g][col1] + s_g[3][g][col1]) * gsc;
                const float uv = (s_u[0][g][col1] + s_u[1][g][col1] + s_u[2][g][col1] + s_u[3][g][col1]) * usc;
                out[static_cast<size_t>(col1) * rows + r0] = swiglu_val(gv, uv);
            }
        }
        if (r1_ok) {
            const float gsc = g_rscales[r1];
            const float usc = u_rscales[r1];
            if (col0 < batch) {
                const float gv = (s_g[0][g + 8u][col0] + s_g[1][g + 8u][col0] + s_g[2][g + 8u][col0] + s_g[3][g + 8u][col0]) * gsc;
                const float uv = (s_u[0][g + 8u][col0] + s_u[1][g + 8u][col0] + s_u[2][g + 8u][col0] + s_u[3][g + 8u][col0]) * usc;
                out[static_cast<size_t>(col0) * rows + r1] = swiglu_val(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_g[0][g + 8u][col1] + s_g[1][g + 8u][col1] + s_g[2][g + 8u][col1] + s_g[3][g + 8u][col1]) * gsc;
                const float uv = (s_u[0][g + 8u][col1] + s_u[1][g + 8u][col1] + s_u[2][g + 8u][col1] + s_u[3][g + 8u][col1]) * usc;
                out[static_cast<size_t>(col1) * rows + r1] = swiglu_val(gv, uv);
            }
        }
    }
    ::extensa::pdl_trigger();
}




}  // namespace

bool nvfp4_experts_topk(const uint8_t* const* slot_ptrs_dev,
                        const float* weights_dev,
                        const float* x_dev,
                        float* inter_dev,
                        float* out_dev,
                        uint32_t topk,
                        uint32_t hidden_size,
                        uint32_t inter_size,
                        uint64_t gate_data_off,
                        uint64_t gate_scale_off,
                        uint64_t up_data_off,
                        uint64_t up_scale_off,
                        uint64_t down_data_off,
                        uint64_t down_scale_off,
                        uint64_t meta_off,
                        void* stream,
                        std::string& err,
                        float gate_softcap,
                        float up_softcap) {
    if (topk == 0) return true;
    if ((hidden_size & 15u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_topk requires hidden/inter % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_sc6 = is_sc6_scale_layout(hidden_size, inter_size,
                                             gate_scale_off, up_data_off, up_scale_off,
                                             down_data_off, down_scale_off, meta_off);
    const dim3 block(32u, 8u);
    const dim3 grid_gu((inter_size + 7u) / 8u, topk);
    const size_t smem_gu = static_cast<size_t>(hidden_size) * sizeof(float);
    const dim3 grid_d((hidden_size + 7u) / 8u);
    const size_t smem_d = static_cast<size_t>(topk) * inter_size * sizeof(float);
    auto run_topk = [&](auto sc6_tag) -> bool {
        constexpr bool Sc6 = decltype(sc6_tag)::value;
        if (gate_softcap > 0.0f || up_softcap > 0.0f) {
            nvfp4_gate_up_swiglu_kernel<true, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                gate_softcap, up_softcap);
        } else {
            nvfp4_gate_up_swiglu_kernel<false, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_gate_up_swiglu launch: ") + cudaGetErrorString(e);
            return false;
        }
        nvfp4_down_reduce_kernel<Sc6><<<grid_d, block, smem_d, cs>>>(
            slot_ptrs_dev, weights_dev, inter_dev, out_dev, topk, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_down_reduce launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    };
    return use_sc6 ? run_topk(std::true_type{}) : run_topk(std::false_type{});
}

namespace {
std::atomic<int> g_moe_stream8_override{-1};
std::atomic<int> g_moe_l2_hints_override{-1};
std::atomic<int> g_fused_moe_epilogue_override{-1};
std::atomic<int> g_b1_moe_vec_override{-1};
std::atomic<int> g_moe_t8_pipe_override{-1};
std::atomic<int> g_bw120_e4_kernels_override{-1};

// Wave 5A P6: EXTENSA_PDL_EARLY_TRIGGER (default 1) moves nvfp4_grouped_gate_up_stream8's
// pdl_trigger() from after the SwiGLU global stores to immediately before the SwiGLU store
// epilogue (right after the final K-loop MMA completes at its barrier), so that
// nvfp4_grouped_down_stream8's pre-pdl_wait() s_ybuf zeroing overlaps gate_up's tail wave.
// The dependent grid's pdl_wait() still blocks until gate_up fully completes, so the
// epilogue stores remain race-free at either trigger position. =0 restores the legacy
// post-store trigger position. Wave 5B: parsed ONCE by the shared
// ::extensa::ops::pdl_early_trigger_enabled() helper (gemv_q6.cu / extensa/ops/gemv.hpp).

bool is_ada_or_newer_gpu_cached() {
    return detail::current_device_cc() >= 89;
}
}  // namespace

void set_moe_stream8_override(int mode) {
    g_moe_stream8_override.store(mode, std::memory_order_relaxed);
}

bool moe_stream8_enabled() {
    const int ov = g_moe_stream8_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env_mode = [] {
        const char* env = std::getenv("EXTENSA_MOE_STREAM8");
        return env && env[0] != '\0' ? int(std::atoi(env) != 0) : -1;
    }();
    return env_mode >= 0 ? env_mode != 0 : is_ada_or_newer_gpu_cached();
}

bool moe_l2_hints_compiled_support() {
    return l2::compiled_support();
}

void set_moe_l2_hints_override(int mode) {
    g_moe_l2_hints_override.store(mode, std::memory_order_relaxed);
}

int moe_l2_hints_get_override() {
    return g_moe_l2_hints_override.load(std::memory_order_relaxed);
}

namespace {
int moe_l2_hints_env_raw() {
    static const int env_raw = [] {
        const char* env = std::getenv("EXTENSA_MOE_L2_HINTS");
        if (!env || env[0] == '\0') return -1;
        return std::atoi(env) != 0 ? 1 : 0;
    }();
    return env_raw;
}

bool moe_t8_pipe_l2_hints_enabled() {
    return moe_t8_pipe_l2_hints_active(l2::compiled_support(),
                                       moe_l2_hints_env_raw(),
                                       g_moe_l2_hints_override.load(std::memory_order_relaxed));
}
}  // namespace

void set_moe_t8_pipe_override(int mode) {
    g_moe_t8_pipe_override.store(mode, std::memory_order_relaxed);
}

int get_moe_t8_pipe_override() {
    return g_moe_t8_pipe_override.load(std::memory_order_relaxed);
}

bool moe_t8_pipe_enabled() {
    const int ov = g_moe_t8_pipe_override.load(std::memory_order_relaxed);
    static const int env_val = [] {
        const char* env = std::getenv("EXTENSA_MOE_T8_PIPE");
        return (env && env[0] != '\0') ? std::atoi(env) : -1;
    }();
    return moe_t8_pipe_dispatch_active(large_blackwell_decode(), detail::sm61_device(), env_val, ov);
}

void bw120_e4_kernels_set_override(int mode) {
    g_bw120_e4_kernels_override.store(mode, std::memory_order_relaxed);
}

int bw120_e4_kernels_get_override() {
    return g_bw120_e4_kernels_override.load(std::memory_order_relaxed);
}

bool bw120_e4_kernels_enabled() {
    const int ov = g_bw120_e4_kernels_override.load(std::memory_order_relaxed);
    static const int env_val = [] {
        const char* env = std::getenv("EXTENSA_BW120_E4_KERNELS");
        return (env && env[0] != '\0') ? std::atoi(env) : -1;
    }();
    return bw120_e4_kernels_active(large_blackwell_decode(), detail::sm61_device(), env_val, ov);
}

bool moe_l2_hints_enabled() {
    const int env_raw = moe_l2_hints_env_raw();
    const int env_val = (env_raw > 0) ? 1 : 0;
    const int ov = g_moe_l2_hints_override.load(std::memory_order_relaxed);
    const bool requested = (ov >= 0) ? (ov != 0) : (env_val > 0);
    if (requested && !l2::compiled_support()) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[extensa] EXTENSA_MOE_L2_HINTS requested, but binary was compiled with "
                         "CUDART_VERSION=%d (< 13040 / CUDA 13.4+ required for safe Blackwell L2::cache_hint); "
                         "running as a safe no-op with StreamHints=false.\n",
#ifdef CUDART_VERSION
                         static_cast<int>(CUDART_VERSION)
#else
                         0
#endif
            );
        }
        return false;
    }
    return moe_l2_hints_dispatch_active(large_blackwell_decode(), l2::compiled_support(), env_val, ov);
}

void set_fused_moe_epilogue_override(int mode) {
    g_fused_moe_epilogue_override.store(mode, std::memory_order_relaxed);
}

int get_fused_moe_epilogue_override() {
    return g_fused_moe_epilogue_override.load(std::memory_order_relaxed);
}

void set_b1_moe_vec_override(int mode) {
    g_b1_moe_vec_override.store(mode, std::memory_order_relaxed);
}

int get_b1_moe_vec_override() {
    return g_b1_moe_vec_override.load(std::memory_order_relaxed);
}

bool b1_moe_vec_enabled() {
    const int ov = g_b1_moe_vec_override.load(std::memory_order_relaxed);
    if (ov >= 0) return !detail::sm61_device() && (ov != 0);
    static const int env_val = [] {
        const char* env = std::getenv("EXTENSA_B1_MOE_VEC");
        return (env && env[0] != '\0') ? std::atoi(env) : -1;
    }();
    return b1_moe_vec_dispatch_active(large_blackwell_decode(), detail::sm61_device(), env_val, -1);
}

bool fused_moe_epilogue_enabled() {
    const int ov = g_fused_moe_epilogue_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env_mode = [] {
        const char* env = std::getenv("EXTENSA_FUSED_MOE_EPILOGUE");
        return env && env[0] != '\0' ? int(std::atoi(env) != 0) : -1;
    }();
    return env_mode >= 0 ? env_mode != 0 : large_blackwell_decode();
}

bool fused_moe_epilogue_eligible(const FusedMoeEpilogueInputs& in) {
    return in.all_vram && in.large_blackwell && !in.is_sm61 &&
           in.stream8_enabled && in.epilogue_enabled && in.retire_ctr_ready &&
           in.batch >= 1u && in.batch <= 8u && in.hc == 4u &&
           in.hidden_size >= 128u && (in.hidden_size & 127u) == 0u &&
           in.inter_size >= 128u && (in.inter_size & 127u) == 0u;
}

bool moe_router_top8_fast(const float* logits_dev,
                          int32_t* ids_dev,
                          float* weights_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err) {
    if (batch == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    moe_router_top8_first_kernel<<<batch, 32u, 0, cs>>>(logits_dev, ids_dev, weights_dev, batch);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("moe_router_top8_fast launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

namespace moe_internal {

template <bool Sc6>
bool launch_grouped_stream8(const uint8_t* const* unique_slots_dev,
                            const uint32_t* unique_off_dev,
                            const uint32_t* unique_cnt_dev,
                            uint32_t num_unique,
                            const uint32_t* pair_tok_dev,
                            const float* pair_w_dev,
                            const uint16_t* x_f16_dev,
                            uint16_t* inter_f16,
                            float* out_dev,
                            uint32_t batch,
                            uint32_t hidden_size,
                            uint32_t inter_size,
                            uint64_t gate_data_off,
                            uint64_t gate_scale_off,
                            uint64_t up_data_off,
                            uint64_t up_scale_off,
                            uint64_t down_data_off,
                            uint64_t down_scale_off,
                            uint64_t meta_off,
                            const uint32_t* num_unique_dev,
                            bool has_softcap,
                            bool zero_out,
                            float gate_softcap,
                            float up_softcap,
                            cudaStream_t cs,
                            std::string& err) {
                    const bool use_pdl_v2 = pdl_v2_enabled();
                    const bool use_l2_hints = moe_l2_hints_enabled();
                    const bool use_b1_vec = (batch == 1u && num_unique <= 8u &&
                                             hidden_size >= 128u && (hidden_size & 127u) == 0u &&
                                             inter_size >= 128u && (inter_size & 127u) == 0u &&
                                             b1_moe_vec_enabled());
                    if (use_b1_vec) {
                        const bool early_trig = pdl_early_trigger_enabled();
                        const dim3 grid_gu_b1((inter_size + 3u) / 4u, num_unique);
                        const dim3 grid_dn_b1((hidden_size + 3u) / 4u);
                        auto launch_b1_vec = [&](auto pdl_tag, auto hints_tag) -> bool {
                            constexpr bool PDL = decltype(pdl_tag)::value;
                            constexpr bool HINTS = decltype(hints_tag)::value;
                            if (num_unique > 0u) {
                                const auto gu_k = has_softcap
                                    ? nvfp4_grouped_gate_up_b1_vec_kernel<true, HINTS, PDL, Sc6>
                                    : nvfp4_grouped_gate_up_b1_vec_kernel<false, HINTS, PDL, Sc6>;
                                if constexpr (PDL) {
                                    if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_b1_vec", err, gu_k,
                                                               grid_gu_b1, dim3(128u), 0, cs,
                                                               unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                                               x_f16_dev, inter_f16, hidden_size, inter_size,
                                                               gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                                               num_unique_dev,
                                                               has_softcap ? gate_softcap : 0.0f,
                                                               has_softcap ? up_softcap : 0.0f,
                                                               early_trig)) return false;
                                } else {
                                    gu_k<<<grid_gu_b1, 128u, 0, cs>>>(
                                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                        x_f16_dev, inter_f16, hidden_size, inter_size,
                                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                        num_unique_dev,
                                        has_softcap ? gate_softcap : 0.0f,
                                        has_softcap ? up_softcap : 0.0f,
                                        early_trig);
                                    const cudaError_t ce = cudaGetLastError();
                                    if (ce != cudaSuccess) {
                                        err = std::string("nvfp4_grouped_gate_up_b1_vec launch: ") + cudaGetErrorString(ce);
                                        return false;
                                    }
                                }
                            }
                            const auto dn_k = zero_out
                                ? nvfp4_grouped_down_b1_vec_kernel<true, HINTS, PDL, Sc6>
                                : nvfp4_grouped_down_b1_vec_kernel<false, HINTS, PDL, Sc6>;
                            if constexpr (PDL) {
                                return ::extensa::pdl_launch("nvfp4_grouped_down_b1_vec", err, dn_k,
                                                             grid_dn_b1, dim3(128u), 0, cs,
                                                             unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                                             pair_w_dev, inter_f16, out_dev, hidden_size, inter_size,
                                                             down_data_off, down_scale_off, meta_off, num_unique_dev);
                            } else {
                                dn_k<<<grid_dn_b1, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                    pair_w_dev, inter_f16, out_dev, hidden_size, inter_size,
                                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                                const cudaError_t ce = cudaGetLastError();
                                if (ce != cudaSuccess) {
                                    err = std::string("nvfp4_grouped_down_b1_vec launch: ") + cudaGetErrorString(ce);
                                    return false;
                                }
                                return true;
                            }
                        };
                        if (use_l2_hints) {
                            return use_pdl_v2 ? launch_b1_vec(std::true_type{}, std::true_type{})
                                              : launch_b1_vec(std::false_type{}, std::true_type{});
                        }
                        return use_pdl_v2 ? launch_b1_vec(std::true_type{}, std::false_type{})
                                          : launch_b1_vec(std::false_type{}, std::false_type{});
                    }
                    const bool use_bw_pipe = (batch >= 1u && batch <= 8u &&
                                              hidden_size == 2048u && inter_size == 512u &&
                                              num_unique <= 64u &&
                                              moe_t8_pipe_enabled());
                    if (use_bw_pipe) {
                        const bool early_trig = pdl_early_trigger_enabled();
                        const bool pipe_hints = moe_t8_pipe_l2_hints_enabled();
                        const dim3 grid_gu_bw(64u, num_unique);
                        const dim3 grid_dn_bw(128u);
                        auto launch_bw = [&](auto pdl_tag, auto hints_tag) -> bool {
                            constexpr bool PDL = decltype(pdl_tag)::value;
                            constexpr bool HINTS = decltype(hints_tag)::value;
                            if (num_unique > 0u) {
                                const auto gu_k = has_softcap
                                    ? nvfp4_grouped_gate_up_stream8_bw_kernel<true, HINTS, PDL, Sc6>
                                    : nvfp4_grouped_gate_up_stream8_bw_kernel<false, HINTS, PDL, Sc6>;
                                if constexpr (PDL) {
                                    if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_stream8_bw", err, gu_k,
                                                               grid_gu_bw, dim3(128u), 0, cs,
                                                               unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                                               x_f16_dev, inter_f16,
                                                               gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                                               num_unique_dev,
                                                               has_softcap ? gate_softcap : 0.0f,
                                                               has_softcap ? up_softcap : 0.0f,
                                                               early_trig)) return false;
                                } else {
                                    gu_k<<<grid_gu_bw, 128u, 0, cs>>>(
                                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                        x_f16_dev, inter_f16,
                                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                        num_unique_dev,
                                        has_softcap ? gate_softcap : 0.0f,
                                        has_softcap ? up_softcap : 0.0f,
                                        early_trig);
                                    const cudaError_t ce = cudaGetLastError();
                                    if (ce != cudaSuccess) {
                                        err = std::string("nvfp4_grouped_gate_up_stream8_bw launch: ") + cudaGetErrorString(ce);
                                        return false;
                                    }
                                }
                            }
                            const auto dn_k = zero_out
                                ? nvfp4_grouped_down_stream8_bw_kernel<true, HINTS, PDL, Sc6>
                                : nvfp4_grouped_down_stream8_bw_kernel<false, HINTS, PDL, Sc6>;
                            if constexpr (PDL) {
                                return ::extensa::pdl_launch("nvfp4_grouped_down_stream8_bw", err, dn_k,
                                                             grid_dn_bw, dim3(512u), 0, cs,
                                                             unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                                             pair_tok_dev, pair_w_dev, inter_f16, out_dev, batch,
                                                             down_data_off, down_scale_off, meta_off, num_unique_dev,
                                                             early_trig);
                            } else {
                                dn_k<<<grid_dn_bw, 512u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                    pair_tok_dev, pair_w_dev, inter_f16, out_dev, batch,
                                    down_data_off, down_scale_off, meta_off, num_unique_dev,
                                    early_trig);
                                const cudaError_t ce = cudaGetLastError();
                                if (ce != cudaSuccess) {
                                    err = std::string("nvfp4_grouped_down_stream8_bw launch: ") + cudaGetErrorString(ce);
                                    return false;
                                }
                                return true;
                            }
                        };
                        if (pipe_hints) {
                            return use_pdl_v2 ? launch_bw(std::true_type{}, std::true_type{})
                                              : launch_bw(std::false_type{}, std::true_type{});
                        }
                        return use_pdl_v2 ? launch_bw(std::true_type{}, std::false_type{})
                                          : launch_bw(std::false_type{}, std::false_type{});
                    }
                    const dim3 grid_gu_s8((inter_size + 7u) / 8u, num_unique);
                    // Large Blackwell (>= 128 SMs): 8-row down tiles -> 256 CTAs (2 resident/SM) instead of 128.
                    // Benchmark on RTX 5090 showed the 16-row stream8 down kernel beats the 8-row split
                    // (full m16 MMA utilization + single barrier per 8-expert group; -0.22 ms/round).
                    const bool down_r8 = false;
                    const dim3 grid_d_s8(down_r8 ? (hidden_size + 7u) / 8u : (hidden_size + 15u) / 16u);
                    auto launch_down = [&](auto pdl_tag, auto hints_tag) -> bool {
                        constexpr bool PDL = decltype(pdl_tag)::value;
                        constexpr bool HINTS = decltype(hints_tag)::value;
                        constexpr uint32_t DownPar = 4u;
                        constexpr uint32_t kDownThr = 4u * DownPar * 32u;
                        if (down_r8) {
                            const auto kernel = zero_out ? nvfp4_grouped_down_stream8_r8_kernel<true, HINTS, PDL, Sc6>
                                                         : nvfp4_grouped_down_stream8_r8_kernel<false, HINTS, PDL, Sc6>;
                            if constexpr (PDL) {
                                return ::extensa::pdl_launch("nvfp4_grouped_down_stream8_r8", err, kernel,
                                                             grid_d_s8, dim3(kDownThr), 0, cs,
                                                             unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                                             inter_f16, out_dev, batch, hidden_size, inter_size,
                                                             down_data_off, down_scale_off, meta_off, num_unique_dev);
                            } else {
                                kernel<<<grid_d_s8, kDownThr, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                    inter_f16, out_dev, batch, hidden_size, inter_size,
                                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                                const cudaError_t ce = cudaGetLastError();
                                if (ce != cudaSuccess) {
                                    err = std::string("nvfp4_grouped_down_stream8_r8 launch: ") + cudaGetErrorString(ce);
                                    return false;
                                }
                                return true;
                            }
                        }
                        if constexpr (PDL) {
                            if (zero_out) {
                                return ::extensa::pdl_launch("nvfp4_grouped_down_stream8", err,
                                                             nvfp4_grouped_down_stream8_kernel<true, DownPar, HINTS, true, Sc6>,
                                                             grid_d_s8, dim3(kDownThr), 0, cs,
                                                             unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                                             inter_f16, out_dev, batch, hidden_size, inter_size,
                                                             down_data_off, down_scale_off, meta_off, num_unique_dev);
                            } else {
                                return ::extensa::pdl_launch("nvfp4_grouped_down_stream8", err,
                                                             nvfp4_grouped_down_stream8_kernel<false, DownPar, HINTS, true, Sc6>,
                                                             grid_d_s8, dim3(kDownThr), 0, cs,
                                                             unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                                             inter_f16, out_dev, batch, hidden_size, inter_size,
                                                             down_data_off, down_scale_off, meta_off, num_unique_dev);
                            }
                        } else {
                            if (zero_out) {
                                nvfp4_grouped_down_stream8_kernel<true, DownPar, HINTS, false, Sc6><<<grid_d_s8, kDownThr, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                    inter_f16, out_dev, batch, hidden_size, inter_size,
                                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                            } else {
                                nvfp4_grouped_down_stream8_kernel<false, DownPar, HINTS, false, Sc6><<<grid_d_s8, kDownThr, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                    inter_f16, out_dev, batch, hidden_size, inter_size,
                                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                            }
                            cudaError_t ce = cudaGetLastError();
                            if (ce != cudaSuccess) {
                                err = std::string("nvfp4_grouped_down_stream8 launch: ") + cudaGetErrorString(ce);
                                return false;
                            }
                            return true;
                        }
                    };
                    auto launch_s8 = [&](auto pdl_tag, auto hints_tag) -> bool {
                        constexpr bool PDL = decltype(pdl_tag)::value;
                        constexpr bool HINTS = decltype(hints_tag)::value;
                        // Wave 5A P6: early-trigger gate (EXTENSA_PDL_EARLY_TRIGGER, default 1).
                        const bool early_trig = pdl_early_trigger_enabled();
                        if constexpr (PDL) {
                            if (has_softcap) {
                                if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_stream8", err,
                                                           nvfp4_grouped_gate_up_stream8_kernel<true, HINTS, true, Sc6>,
                                                           grid_gu_s8, dim3(128u), 0, cs,
                                                           unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                                           x_f16_dev, inter_f16, hidden_size, inter_size,
                                                           gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                                           num_unique_dev, gate_softcap, up_softcap, early_trig)) return false;
                            } else {
                                if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_stream8", err,
                                                           nvfp4_grouped_gate_up_stream8_kernel<false, HINTS, true, Sc6>,
                                                           grid_gu_s8, dim3(128u), 0, cs,
                                                           unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                                           x_f16_dev, inter_f16, hidden_size, inter_size,
                                                           gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                                           num_unique_dev, 0.0f, 0.0f, early_trig)) return false;
                            }
                        } else {
                            if (has_softcap) {
                                nvfp4_grouped_gate_up_stream8_kernel<true, HINTS, false, Sc6><<<grid_gu_s8, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                                    gate_softcap, up_softcap, early_trig);
                            } else {
                                nvfp4_grouped_gate_up_stream8_kernel<false, HINTS, false, Sc6><<<grid_gu_s8, 128u, 0, cs>>>(
                                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                    x_f16_dev, inter_f16, hidden_size, inter_size,
                                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                                    0.0f, 0.0f, early_trig);
                            }
                            cudaError_t ce = cudaGetLastError();
                            if (ce != cudaSuccess) {
                                err = std::string("nvfp4_grouped_gate_up_stream8 launch: ") + cudaGetErrorString(ce);
                                return false;
                            }
                        }
                        return launch_down(pdl_tag, hints_tag);
                    };
                    if (use_l2_hints) {
                        return use_pdl_v2 ? launch_s8(std::true_type{}, std::true_type{})
                                          : launch_s8(std::false_type{}, std::true_type{});
                    }
                    return use_pdl_v2 ? launch_s8(std::true_type{}, std::false_type{})
                                      : launch_s8(std::false_type{}, std::false_type{});
}

template <bool Sc6>
bool launch_grouped_f16_tc(const uint8_t* const* unique_slots_dev,
                           const uint32_t* unique_off_dev,
                           const uint32_t* unique_cnt_dev,
                           uint32_t num_unique,
                           const uint32_t* pair_tok_dev,
                           const float* pair_w_dev,
                           const uint16_t* x_f16_dev,
                           uint16_t* inter_f16,
                           float* out_dev,
                           uint32_t hidden_size,
                           uint32_t inter_size,
                           uint64_t gate_data_off,
                           uint64_t gate_scale_off,
                           uint64_t up_data_off,
                           uint64_t up_scale_off,
                           uint64_t down_data_off,
                           uint64_t down_scale_off,
                           uint64_t meta_off,
                           const uint32_t* num_unique_dev,
                           bool has_softcap,
                           float gate_softcap,
                           float up_softcap,
                           cudaStream_t cs,
                           std::string& err) {
    const dim3 grid_gu((inter_size + 31u) / 32u, num_unique);
    const dim3 grid_d((hidden_size + 63u) / 64u, num_unique);
    cudaError_t e;
                if (has_softcap) {
                    nvfp4_grouped_gate_up_f16_tc_kernel<true, Sc6><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                        gate_softcap, up_softcap);
                } else {
                    nvfp4_grouped_gate_up_f16_tc_kernel<false, Sc6><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev);
                }
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_gate_up_f16_tc launch: ") + cudaGetErrorString(e);
                    return false;
                }
                nvfp4_grouped_down_accum_f16_tc_kernel<Sc6><<<grid_d, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                    inter_f16, out_dev, hidden_size, inter_size,
                    down_data_off, down_scale_off, meta_off, num_unique_dev);
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_down_accum_f16_tc launch: ") + cudaGetErrorString(e);
                    return false;
                }
                return true;
}

template <bool Sc6>
bool launch_grouped_tc_fallback(const uint8_t* const* unique_slots_dev,
                                const uint32_t* unique_off_dev,
                                const uint32_t* unique_cnt_dev,
                                uint32_t num_unique,
                                const uint32_t* pair_tok_dev,
                                const float* pair_w_dev,
                                const float* x_dev,
                                float* inter_dev,
                                float* out_dev,
                                uint32_t hidden_size,
                                uint32_t inter_size,
                                uint64_t gate_data_off,
                                uint64_t gate_scale_off,
                                uint64_t up_data_off,
                                uint64_t up_scale_off,
                                uint64_t down_data_off,
                                uint64_t down_scale_off,
                                uint64_t meta_off,
                                bool has_softcap,
                                float gate_softcap,
                                float up_softcap,
                                cudaStream_t cs,
                                std::string& err) {
    const dim3 grid_gu((inter_size + 31u) / 32u, num_unique);
    const dim3 grid_d((hidden_size + 63u) / 64u, num_unique);
    cudaError_t e;
            if (has_softcap) {
                nvfp4_grouped_gate_up_tc_kernel<true, Sc6><<<grid_gu, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                    x_dev, inter_dev, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                    gate_softcap, up_softcap);
            } else {
                nvfp4_grouped_gate_up_tc_kernel<false, Sc6><<<grid_gu, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                    x_dev, inter_dev, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("nvfp4_grouped_gate_up_tc launch: ") + cudaGetErrorString(e);
                return false;
            }
            nvfp4_grouped_down_accum_tc_kernel<Sc6><<<grid_d, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                inter_dev, out_dev, hidden_size, inter_size,
                down_data_off, down_scale_off, meta_off);
            e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("nvfp4_grouped_down_accum_tc launch: ") + cudaGetErrorString(e);
                return false;
            }
            return true;
}

template <bool Sc6>
bool launch_grouped_scalar_fallback(const uint8_t* const* unique_slots_dev,
                                    const uint32_t* unique_off_dev,
                                    const uint32_t* unique_cnt_dev,
                                    uint32_t num_unique,
                                    const uint32_t* pair_tok_dev,
                                    const float* pair_w_dev,
                                    const float* x_dev,
                                    float* inter_dev,
                                    float* out_dev,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t down_data_off,
                                    uint64_t down_scale_off,
                                    uint64_t meta_off,
                                    bool has_softcap,
                                    float gate_softcap,
                                    float up_softcap,
                                    cudaStream_t cs,
                                    std::string& err) {
    cudaError_t e;
        const dim3 block(32u, 8u);
        const dim3 grid_gu((inter_size + 7u) / 8u, num_unique);
        const size_t smem_gu = 4ull * hidden_size * sizeof(float);  // 32 KB for H=2048
        if (has_softcap) {
            nvfp4_grouped_gate_up_kernel<true, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                gate_softcap, up_softcap);
        } else {
            nvfp4_grouped_gate_up_kernel<false, Sc6><<<grid_gu, block, smem_gu, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_gate_up launch: ") + cudaGetErrorString(e);
            return false;
        }

        const dim3 grid_d((hidden_size + 7u) / 8u, num_unique);
        const size_t smem_d = 8ull * inter_size * sizeof(float);  // 16 KB for inter=512
        nvfp4_grouped_down_accum_kernel<Sc6><<<grid_d, block, smem_d, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_dev, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_down_accum launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
}

template bool launch_grouped_stream8<false>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const uint16_t*, uint16_t*, float*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, const uint32_t*, bool, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_stream8<true>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const uint16_t*, uint16_t*, float*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, const uint32_t*, bool, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_f16_tc<false>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const uint16_t*, uint16_t*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, const uint32_t*, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_f16_tc<true>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const uint16_t*, uint16_t*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, const uint32_t*, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_tc_fallback<false>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const float*, float*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_tc_fallback<true>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const float*, float*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_scalar_fallback<false>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const float*, float*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, float, cudaStream_t, std::string&);
template bool launch_grouped_scalar_fallback<true>(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const float*, const float*, float*, float*, uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, bool, float, float, cudaStream_t, std::string&);

}  // namespace moe_internal

bool nvfp4_experts_batch_grouped_fused_epilogue(const uint8_t* const* unique_slots_dev,
                                                const uint32_t* unique_off_dev,
                                                const uint32_t* unique_cnt_dev,
                                                uint32_t num_unique,
                                                const uint32_t* pair_tok_dev,
                                                const float* pair_w_dev,
                                                const float* x_dev,
                                                float* inter_dev,
                                                uint32_t batch,
                                                uint32_t hidden_size,
                                                uint32_t inter_size,
                                                uint64_t gate_data_off,
                                                uint64_t gate_scale_off,
                                                uint64_t up_data_off,
                                                uint64_t up_scale_off,
                                                uint64_t down_data_off,
                                                uint64_t down_scale_off,
                                                uint64_t meta_off,
                                                const MoeDownFusedEpilogue& epi,
                                                void* stream,
                                                std::string& err,
                                                uint16_t* x_f16_dev,
                                                bool x_f16_ready,
                                                const uint32_t* num_unique_dev,
                                                float gate_softcap,
                                                float up_softcap) {
    if (batch == 0u) return true;
    if (batch > 8u) {
        err = "nvfp4_experts_batch_grouped_fused_epilogue requires 1 <= batch <= 8";
        return false;
    }
    if (epi.hc != 4u) {
        err = "nvfp4_experts_batch_grouped_fused_epilogue requires hc == 4";
        return false;
    }
    if (hidden_size < 128u || (hidden_size & 127u) != 0u || inter_size < 128u || (inter_size & 127u) != 0u) {
        err = "nvfp4_experts_batch_grouped_fused_epilogue requires hidden/inter >= 128 and % 128 == 0";
        return false;
    }
    if (x_f16_dev == nullptr || epi.R_dev == nullptr || epi.shared_out_dev == nullptr ||
        epi.shared_gate_dev == nullptr || epi.inject_dev == nullptr) {
        err = "nvfp4_experts_batch_grouped_fused_epilogue: missing required device pointer";
        return false;
    }
    const bool do_norm = (epi.next_gamma_dev != nullptr || epi.xn_out_dev != nullptr);
    if (do_norm) {
        if (epi.next_gamma_dev == nullptr || epi.xn_out_dev == nullptr ||
            epi.tile_ss_scratch_dev == nullptr || epi.retire_ctr_dev == nullptr) {
            err = "nvfp4_experts_batch_grouped_fused_epilogue: RMSNorm epilogue requires next_gamma, xn_out, tile_ss_scratch, and retire_ctr";
            return false;
        }
        const uintptr_t align16 = reinterpret_cast<uintptr_t>(epi.R_dev) |
                                  reinterpret_cast<uintptr_t>(epi.next_gamma_dev) |
                                  reinterpret_cast<uintptr_t>(epi.xn_out_dev);
        if ((align16 & 15u) != 0u) {
            err = "nvfp4_experts_batch_grouped_fused_epilogue: R, next_gamma, and xn_out must be 16-byte aligned";
            return false;
        }
    }
    if (detail::sm61_device()) {
        err = "nvfp4_experts_batch_grouped_fused_epilogue is not supported on sm_61";
        return false;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    if (!x_f16_ready) {
        if (x_dev == nullptr) {
            err = "nvfp4_experts_batch_grouped_fused_epilogue: x_dev required when x_f16_ready is false";
            return false;
        }
        launch_f32_to_f16_vec(x_dev, x_f16_dev, batch * hidden_size, cs);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("nvfp4_experts_batch_grouped_fused_epilogue f32_to_f16 launch: ") + cudaGetErrorString(ce);
            return false;
        }
    }

    const bool has_softcap = (gate_softcap > 0.0f || up_softcap > 0.0f);
    const bool use_sc6 = is_sc6_scale_layout(hidden_size, inter_size,
                                             gate_scale_off, up_data_off, up_scale_off,
                                             down_data_off, down_scale_off, meta_off);
    const bool use_pdl_v2 = pdl_v2_enabled();
    const bool early_trig = pdl_early_trigger_enabled();
    auto* inter_f16 = reinterpret_cast<uint16_t*>(inter_dev);

    auto run_fused = [&](auto sc6_tag, auto pdl_tag, auto hints_tag) -> bool {
        constexpr bool Sc6 = decltype(sc6_tag)::value;
        constexpr bool PDL = decltype(pdl_tag)::value;
        constexpr bool HINTS = decltype(hints_tag)::value;
        constexpr uint32_t DownPar = 4u;
        constexpr uint32_t kDownThr = 4u * DownPar * 32u;
        const bool use_b1_vec = (batch == 1u && num_unique <= 8u && b1_moe_vec_enabled());
        const bool use_bw_pipe = (!use_b1_vec && batch >= 1u && batch <= 8u &&
                                  hidden_size == 2048u && inter_size == 512u &&
                                  num_unique <= 64u && moe_t8_pipe_enabled());

        // E4.2: On large Blackwell pipelined MoE (use_bw_pipe), join forked shared_expert (ev_moe_join_)
        // BEFORE gate_up_bw rather than between gate_up_bw and down_bw. shared_expert (~7.5 us) already
        // finished during router + route_plan (~9-10 us), gate_up_bw has zero pre-pdl_wait work, and
        // removing the mid-pair cudaStreamWaitEvent restores all 40 direct gate_up_bw -> down_bw hardware
        // PDL transitions (overlapping down_bw s_ybuf zero + metadata cache + 4-expert W2 preload!).
        bool waited_pre_down = false;
        if (!use_b1_vec && use_bw_pipe && bw120_e4_kernels_enabled() && epi.pre_down_wait_event != nullptr) {
            const cudaError_t we = cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(epi.pre_down_wait_event), 0);
            if (we != cudaSuccess) {
                err = std::string("nvfp4_grouped_gate_up_stream8_bw pre-wait event: ") + cudaGetErrorString(we);
                return false;
            }
            if (epi.pre_down_event_waited != nullptr) {
                *epi.pre_down_event_waited = true;
            }
            waited_pre_down = true;
        }

        // 1. Grouped gate_up (overlaps forked shared_expert on moe_aux_stream_).
        if (num_unique > 0u) {
            if (use_b1_vec) {
                const dim3 grid_gu_b1((inter_size + 3u) / 4u, num_unique);
                const auto gu_k = has_softcap
                    ? nvfp4_grouped_gate_up_b1_vec_kernel<true, HINTS, PDL, Sc6>
                    : nvfp4_grouped_gate_up_b1_vec_kernel<false, HINTS, PDL, Sc6>;
                if constexpr (PDL) {
                    if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_b1_vec", err, gu_k,
                                               grid_gu_b1, dim3(128u), 0, cs,
                                               unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                               x_f16_dev, inter_f16, hidden_size, inter_size,
                                               gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                               num_unique_dev,
                                               has_softcap ? gate_softcap : 0.0f,
                                               has_softcap ? up_softcap : 0.0f,
                                               early_trig)) return false;
                } else {
                    gu_k<<<grid_gu_b1, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                        num_unique_dev,
                        has_softcap ? gate_softcap : 0.0f,
                        has_softcap ? up_softcap : 0.0f,
                        early_trig);
                    const cudaError_t ce = cudaGetLastError();
                    if (ce != cudaSuccess) {
                        err = std::string("nvfp4_grouped_gate_up_b1_vec launch: ") + cudaGetErrorString(ce);
                        return false;
                    }
                }
            } else if (use_bw_pipe) {
                const dim3 grid_gu_bw(64u, num_unique);
                const auto gu_k = has_softcap
                    ? nvfp4_grouped_gate_up_stream8_bw_kernel<true, HINTS, PDL, Sc6>
                    : nvfp4_grouped_gate_up_stream8_bw_kernel<false, HINTS, PDL, Sc6>;
                if constexpr (PDL) {
                    if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_stream8_bw", err, gu_k,
                                               grid_gu_bw, dim3(128u), 0, cs,
                                               unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                               x_f16_dev, inter_f16,
                                               gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                               num_unique_dev,
                                               has_softcap ? gate_softcap : 0.0f,
                                               has_softcap ? up_softcap : 0.0f,
                                               early_trig)) return false;
                } else {
                    gu_k<<<grid_gu_bw, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                        num_unique_dev,
                        has_softcap ? gate_softcap : 0.0f,
                        has_softcap ? up_softcap : 0.0f,
                        early_trig);
                    const cudaError_t ce = cudaGetLastError();
                    if (ce != cudaSuccess) {
                        err = std::string("nvfp4_grouped_gate_up_stream8_bw launch: ") + cudaGetErrorString(ce);
                        return false;
                    }
                }
            } else {
                const dim3 grid_gu_s8((inter_size + 7u) / 8u, num_unique);
                if constexpr (PDL) {
                    if (has_softcap) {
                        if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_stream8", err,
                                                   nvfp4_grouped_gate_up_stream8_kernel<true, HINTS, true, Sc6>,
                                                   grid_gu_s8, dim3(128u), 0, cs,
                                                   unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                                   x_f16_dev, inter_f16, hidden_size, inter_size,
                                                   gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                                   num_unique_dev, gate_softcap, up_softcap, early_trig)) return false;
                    } else {
                        if (!::extensa::pdl_launch("nvfp4_grouped_gate_up_stream8", err,
                                                   nvfp4_grouped_gate_up_stream8_kernel<false, HINTS, true, Sc6>,
                                                   grid_gu_s8, dim3(128u), 0, cs,
                                                   unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                                                   x_f16_dev, inter_f16, hidden_size, inter_size,
                                                   gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                                                   num_unique_dev, 0.0f, 0.0f, early_trig)) return false;
                    }
                } else {
                    if (has_softcap) {
                        nvfp4_grouped_gate_up_stream8_kernel<true, HINTS, false, Sc6><<<grid_gu_s8, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_f16_dev, inter_f16, hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                            gate_softcap, up_softcap, early_trig);
                    } else {
                        nvfp4_grouped_gate_up_stream8_kernel<false, HINTS, false, Sc6><<<grid_gu_s8, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_f16_dev, inter_f16, hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                            0.0f, 0.0f, early_trig);
                    }
                    const cudaError_t ce = cudaGetLastError();
                    if (ce != cudaSuccess) {
                        err = std::string("nvfp4_grouped_gate_up_stream8 launch: ") + cudaGetErrorString(ce);
                        return false;
                    }
                }
            }
        }

        // 2. Join forked shared_expert (ev_moe_join_) right before down_stream8_fused reads shared_out/shared_gate.
        if (!waited_pre_down && epi.pre_down_wait_event != nullptr) {
            const cudaError_t we = cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(epi.pre_down_wait_event), 0);
            if (we != cudaSuccess) {
                err = std::string("nvfp4_grouped_down_stream8_fused wait event: ") + cudaGetErrorString(we);
                return false;
            }
            if (epi.pre_down_event_waited != nullptr) {
                *epi.pre_down_event_waited = true;
            }
        }

        // 3a. Large-Blackwell B=1 vector path: fused down + shared + HC post-residual (+ optional norm).
        if (use_b1_vec) {
            const dim3 grid_dn_b1((hidden_size + 3u) / 4u);
            auto launch_fused_b1 = [&](auto norm_tag) -> bool {
                constexpr bool DoNorm = decltype(norm_tag)::value;
                const auto kernel = nvfp4_grouped_down_b1_vec_fused_kernel<DoNorm, HINTS, PDL, Sc6>;
                if constexpr (PDL) {
                    return ::extensa::pdl_launch(
                        DoNorm ? "nvfp4_grouped_down_b1_vec_fused_norm" : "nvfp4_grouped_down_b1_vec_fused",
                        err, kernel, grid_dn_b1, dim3(128u), 0, cs,
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_w_dev,
                        inter_f16, hidden_size, inter_size,
                        down_data_off, down_scale_off, meta_off, num_unique_dev,
                        epi.R_dev, epi.shared_out_dev, epi.shared_gate_dev, epi.inject_dev,
                        DoNorm ? epi.next_gamma_dev : nullptr, DoNorm ? epi.xn_out_dev : nullptr,
                        DoNorm ? epi.tile_ss_scratch_dev : nullptr, DoNorm ? epi.retire_ctr_dev : nullptr,
                        epi.eps, early_trig);
                } else {
                    kernel<<<grid_dn_b1, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_w_dev,
                        inter_f16, hidden_size, inter_size,
                        down_data_off, down_scale_off, meta_off, num_unique_dev,
                        epi.R_dev, epi.shared_out_dev, epi.shared_gate_dev, epi.inject_dev,
                        DoNorm ? epi.next_gamma_dev : nullptr, DoNorm ? epi.xn_out_dev : nullptr,
                        DoNorm ? epi.tile_ss_scratch_dev : nullptr, DoNorm ? epi.retire_ctr_dev : nullptr,
                        epi.eps, early_trig);
                    const cudaError_t ce = cudaGetLastError();
                    if (ce != cudaSuccess) {
                        err = std::string("nvfp4_grouped_down_b1_vec_fused launch: ") + cudaGetErrorString(ce);
                        return false;
                    }
                    return true;
                }
            };
            return do_norm ? launch_fused_b1(std::true_type{}) : launch_fused_b1(std::false_type{});
        }
        // 3b. Fused down_stream8 + shared + 4-stream HC post-residual (+ optional next-layer per-stream RMSNorm).
        // Skip the 1-CTA retirement barrier & single-SM bottleneck on B=2..8 and large-Blackwell B=1 (G-ENG-A4a):
        // down_stream8_fused (DoNorm=false, EmitSs=true) emits tile_ss with zero retirement atomics and
        // immediately chains the multi-CTA PDL-v2 hc_rmsnorm_from_tile_ss_kernel (16 CTAs @ B=1, 128 CTAs @ B=8,
        // 0-ULP bit-exact!).
        const dim3 grid_d_s8((hidden_size + 15u) / 16u);
        const bool multi_cta_norm = do_norm && (batch >= 2u || large_blackwell_decode() || use_bw_pipe);
        auto launch_fused_down = [&](auto do_norm_tag, auto emit_ss_tag) -> bool {
            constexpr bool DoNorm = decltype(do_norm_tag)::value;
            constexpr bool EmitSs = decltype(emit_ss_tag)::value;
            if constexpr (!DoNorm) {
                if (use_bw_pipe) {
                    const auto bw_k = nvfp4_grouped_down_stream8_fused_bw_kernel<EmitSs, HINTS, PDL, Sc6>;
                    const char* kname = EmitSs ? "nvfp4_grouped_down_stream8_fused_bw_ss"
                                               : "nvfp4_grouped_down_stream8_fused_bw";
                    if constexpr (PDL) {
                        if (!::extensa::pdl_launch(
                                kname, err, bw_k, dim3(128u), dim3(512u), 0, cs,
                                unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                                inter_f16, batch,
                                down_data_off, down_scale_off, meta_off, num_unique_dev,
                                epi.R_dev, epi.shared_out_dev, epi.shared_gate_dev, epi.inject_dev,
                                EmitSs ? epi.tile_ss_scratch_dev : nullptr, early_trig)) {
                            return false;
                        }
                    } else {
                        bw_k<<<dim3(128u), 512u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                            inter_f16, batch,
                            down_data_off, down_scale_off, meta_off, num_unique_dev,
                            epi.R_dev, epi.shared_out_dev, epi.shared_gate_dev, epi.inject_dev,
                            EmitSs ? epi.tile_ss_scratch_dev : nullptr, early_trig);
                        const cudaError_t ce = cudaGetLastError();
                        if (ce != cudaSuccess) {
                            err = std::string(kname) + " launch: " + cudaGetErrorString(ce);
                            return false;
                        }
                    }
                    if constexpr (EmitSs) {
                        const uint32_t chunks_per_stream = ((hidden_size >> 2) + 127u) / 128u;
                        const dim3 grid_norm(chunks_per_stream, batch * epi.hc);
                        if constexpr (PDL) {
                            return ::extensa::pdl_launch(
                                "hc_rmsnorm_from_tile_ss", err, hc_rmsnorm_from_tile_ss_kernel<true>,
                                grid_norm, dim3(128u), 0, cs,
                                epi.R_dev, epi.next_gamma_dev, epi.tile_ss_scratch_dev, epi.xn_out_dev,
                                hidden_size, 128u, epi.eps, early_trig);
                        } else {
                            hc_rmsnorm_from_tile_ss_kernel<false><<<grid_norm, 128u, 0, cs>>>(
                                epi.R_dev, epi.next_gamma_dev, epi.tile_ss_scratch_dev, epi.xn_out_dev,
                                hidden_size, 128u, epi.eps, false);
                            const cudaError_t ce = cudaGetLastError();
                            if (ce != cudaSuccess) {
                                err = std::string("hc_rmsnorm_from_tile_ss launch: ") + cudaGetErrorString(ce);
                                return false;
                            }
                        }
                    }
                    return true;
                }
            }
            const auto kernel = nvfp4_grouped_down_stream8_fused_kernel<DoNorm, EmitSs, DownPar, HINTS, PDL, Sc6>;
            const char* kname = DoNorm ? "nvfp4_grouped_down_stream8_fused_norm"
                              : EmitSs ? "nvfp4_grouped_down_stream8_fused_ss"
                                       : "nvfp4_grouped_down_stream8_fused";
            if constexpr (PDL) {
                if (!::extensa::pdl_launch(
                        kname, err, kernel, grid_d_s8, dim3(kDownThr), 0, cs,
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                        inter_f16, batch, hidden_size, inter_size,
                        down_data_off, down_scale_off, meta_off, num_unique_dev,
                        epi.R_dev, epi.shared_out_dev, epi.shared_gate_dev, epi.inject_dev,
                        DoNorm ? epi.next_gamma_dev : nullptr, DoNorm ? epi.xn_out_dev : nullptr,
                        EmitSs ? epi.tile_ss_scratch_dev : nullptr, DoNorm ? epi.retire_ctr_dev : nullptr,
                        epi.eps, early_trig)) {
                    return false;
                }
            } else {
                kernel<<<grid_d_s8, kDownThr, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                    inter_f16, batch, hidden_size, inter_size,
                    down_data_off, down_scale_off, meta_off, num_unique_dev,
                    epi.R_dev, epi.shared_out_dev, epi.shared_gate_dev, epi.inject_dev,
                    DoNorm ? epi.next_gamma_dev : nullptr, DoNorm ? epi.xn_out_dev : nullptr,
                    EmitSs ? epi.tile_ss_scratch_dev : nullptr, DoNorm ? epi.retire_ctr_dev : nullptr,
                    epi.eps, early_trig);
                const cudaError_t ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string(kname) + " launch: " + cudaGetErrorString(ce);
                    return false;
                }
            }
            if constexpr (EmitSs && !DoNorm) {
                const uint32_t chunks_per_stream = ((hidden_size >> 2) + 127u) / 128u;
                const dim3 grid_norm(chunks_per_stream, batch * epi.hc);
                if constexpr (PDL) {
                    return ::extensa::pdl_launch(
                        "hc_rmsnorm_from_tile_ss", err, hc_rmsnorm_from_tile_ss_kernel<true>,
                        grid_norm, dim3(128u), 0, cs,
                        epi.R_dev, epi.next_gamma_dev, epi.tile_ss_scratch_dev, epi.xn_out_dev,
                        hidden_size, grid_d_s8.x, epi.eps, false);
                } else {
                    hc_rmsnorm_from_tile_ss_kernel<false><<<grid_norm, 128u, 0, cs>>>(
                        epi.R_dev, epi.next_gamma_dev, epi.tile_ss_scratch_dev, epi.xn_out_dev,
                        hidden_size, grid_d_s8.x, epi.eps, false);
                    const cudaError_t ce = cudaGetLastError();
                    if (ce != cudaSuccess) {
                        err = std::string("hc_rmsnorm_from_tile_ss launch: ") + cudaGetErrorString(ce);
                        return false;
                    }
                }
            }
            return true;
        };
        if (multi_cta_norm) return launch_fused_down(std::false_type{}, std::true_type{});
        return do_norm ? launch_fused_down(std::true_type{}, std::true_type{})
                       : launch_fused_down(std::false_type{}, std::false_type{});
    };

    // Same EXTENSA_MOE_L2_HINTS switch as the unfused stream8 path (default on inside moe_t8_pipe on CUDA >= 13.4).
    const bool bw_pipe_top = (!(batch == 1u && num_unique <= 8u && b1_moe_vec_enabled()) &&
                              batch >= 1u && batch <= 8u &&
                              hidden_size == 2048u && inter_size == 512u &&
                              num_unique <= 64u && moe_t8_pipe_enabled());
    const bool use_l2_hints = bw_pipe_top ? moe_t8_pipe_l2_hints_enabled() : moe_l2_hints_enabled();
    auto dispatch = [&](auto sc6_tag) -> bool {
        if (use_l2_hints) {
            return use_pdl_v2 ? run_fused(sc6_tag, std::true_type{}, std::true_type{})
                              : run_fused(sc6_tag, std::false_type{}, std::true_type{});
        }
        return use_pdl_v2 ? run_fused(sc6_tag, std::true_type{}, std::false_type{})
                          : run_fused(sc6_tag, std::false_type{}, std::false_type{});
    };
    return use_sc6 ? dispatch(std::true_type{}) : dispatch(std::false_type{});
}

bool gemv_nvfp4(const Nvfp4Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "gemv_nvfp4 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 4u);
    const dim3 grid((w.rows + 3u) / 4u);
    gemv_nvfp4_warp_kernel<<<grid, block, 0, cs>>>(w.data, w.group_scales, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_nvfp4 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_nvfp4_batch(const Nvfp4Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err) {
    if (batch == 0) return true;
    if (batch == 1) return gemv_nvfp4(w, x_dev, y_dev, stream, err);
    if ((w.cols & 63u) != 0) {
        err = "gemv_nvfp4_batch requires cols % 64 == 0";
        return false;
    }
    if (detail::sm61_device()) {
        return detail::gemv_nvfp4_batch_sm61(w, x_dev, y_dev, batch, stream, err);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_nvfp4(w, xb, yb, stream, err)) return false;
        } else if (w.rows <= 8192u && w.cols >= 256u) {
            const uint32_t grid = (w.rows + 15u) / 16u;
            if (!::extensa::pdl_launch("gemv_nvfp4_batch", err, gemv_nvfp4_tc_batch8_small_kernel,
                                       dim3(grid), dim3(128u), 0, cs,
                                       w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols)) {
                return false;
            }
        } else {
            const uint32_t grid = (w.rows + 63u) / 64u;
            gemv_nvfp4_tc_batch8_large_kernel<<<grid, 128u, 0, cs>>>(
                w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("gemv_nvfp4_batch launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
        off += b;
    }
    return true;
}

bool gemv_nvfp4_gate_up_swiglu_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err) {
    if (batch == 0) return true;
    if (gate_w.rows != up_w.rows || gate_w.cols != up_w.cols) {
        err = "gemv_nvfp4_gate_up_swiglu_batch shape mismatch";
        return false;
    }
    if ((gate_w.cols & 63u) != 0) {
        err = "gemv_nvfp4_gate_up_swiglu_batch requires cols % 64 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (detail::sm61_device()) {
        return detail::gemv_nvfp4_gate_up_swiglu_batch_sm61(gate_w, up_w, x_dev, out_dev, batch, cs, err);
    }
    const uint32_t grid = (gate_w.rows + 15u) / 16u;
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * gate_w.cols;
        float* ob = out_dev + static_cast<size_t>(off) * gate_w.rows;
        if (!::extensa::pdl_launch("gemv_nvfp4_gate_up_swiglu_batch", err, gemv_nvfp4_tc_gate_up_swiglu_kernel,
                                   dim3(grid), dim3(128u), 0, cs,
                                   gate_w.data, gate_w.group_scales, gate_w.row_scales,
                                   up_w.data, up_w.group_scales, up_w.row_scales,
                                   xb, ob, b, gate_w.rows, gate_w.cols)) {
            return false;
        }
        off += b;
    }
    return true;
}


}  // namespace extensa::ops
