// Module: Single-weight-read wide-window (batch 9..32) NVFP4 routed MoE & device route planner.
// Header: include/extensa/ops/gemv_moe_nvfp4_wide.hpp
// Siblings: gemv_moe_nvfp4_decode.cu (batch 1..8 stream8, untouched), gemv_moe_nvfp4_prefill.cu.
// Targets: sm_80+ native FP16-TC MMA (Blackwell sm_120a cvt.rn.f16x2.e2m1x2 + PDL v2);
//   portable fallback to nvfp4_experts_batch_grouped on < sm_80 or unaligned dimensions.

#include "extensa/ops/gemv_moe_nvfp4_wide.hpp"
#include "extensa/ops/gemv_nvfp4.hpp"
#include "gemv_moe_nvfp4_internal.cuh"

namespace extensa::ops {
using namespace detail;
using namespace moe_internal;

namespace {

__device__ __forceinline__ uint4 wide_ld_w_v4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint16_t wide_ld_scale2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint16_t*>(p);
#endif
}

__device__ __forceinline__ const uint8_t* wide_ld_coherent_ptr(const uint8_t* const* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned long long v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return reinterpret_cast<const uint8_t*>(v);
#else
    return *p;
#endif
}

__device__ __forceinline__ void wide_sc6_unpack_dual_pairs(uint16_t raw_a,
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

__device__ __forceinline__ void wide_f16x2_from_e2m1x4(uint32_t w, uint32_t (&o)[4]) {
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

template <bool PdlV2>
__device__ __forceinline__ void wide_mma_apply_tile(float (&d)[4],
                                                    const uint32_t (&a)[4],
                                                    const uint32_t (&b)[4],
                                                    const uint16_t* xp) {
    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    if (xp != nullptr) {
        xv = PdlV2 ? ld_coherent_u4(xp) : *reinterpret_cast<const uint4*>(xp);
    }
    mma_m16n8k16_f16(d, a[0], b[0], a[1], b[1], xv.x, xv.y);
    mma_m16n8k16_f16(d, a[2], b[2], a[3], b[3], xv.z, xv.w);
}

// Single-tile fast path (cnt <= 8: ~75% of experts at V=32) — zero runtime branches inside K-loop!
template <bool PdlV2>
__device__ __forceinline__ void wide_mma_chunk128_n1(float (&d0)[4],
                                                     const uint4& q0,
                                                     uint16_t s0_pair,
                                                     const uint4& q1,
                                                     uint16_t s1_pair,
                                                     const uint16_t* xp0) {
    const __half2 s0_h2 = __half2(fp8x2_e4m3_to_halfraw2(s0_pair));
    const __half2 s1_h2 = __half2(fp8x2_e4m3_to_halfraw2(s1_pair));
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        wide_f16x2_from_e2m1x4(w0[w], a);
        wide_f16x2_from_e2m1x4(w1[w], b);
        const __half2 sc0 = (w < 2) ? __low2half2(s0_h2) : __high2half2(s0_h2);
        const __half2 sc1 = (w < 2) ? __low2half2(s1_h2) : __high2half2(s1_h2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 ca = __hmul2(*reinterpret_cast<const __half2*>(&a[k]), sc0);
            const __half2 cb = __hmul2(*reinterpret_cast<const __half2*>(&b[k]), sc1);
            a[k] = *reinterpret_cast<const uint32_t*>(&ca);
            b[k] = *reinterpret_cast<const uint32_t*>(&cb);
        }
        const uint32_t w_off = static_cast<uint32_t>(w) * 8u;
        wide_mma_apply_tile<PdlV2>(d0, a, b, xp0 ? (xp0 + w_off) : nullptr);
    }
}

// Decode each 128-K NVFP4 weight chunk ONCE and contract across up to 4 N-tiles (32 active tokens).
// Named accumulators d0..d3 keep all 16 accumulator floats in registers (0 local/stack spills).
template <bool PdlV2>
__device__ __forceinline__ void wide_mma_chunk128_n4(float (&d0)[4],
                                                     float (&d1)[4],
                                                     float (&d2)[4],
                                                     float (&d3)[4],
                                                     uint32_t n_tiles,
                                                     const uint4& q0,
                                                     uint16_t s0_pair,
                                                     const uint4& q1,
                                                     uint16_t s1_pair,
                                                     const uint16_t* xp0,
                                                     const uint16_t* xp1,
                                                     const uint16_t* xp2,
                                                     const uint16_t* xp3) {
    const __half2 s0_h2 = __half2(fp8x2_e4m3_to_halfraw2(s0_pair));
    const __half2 s1_h2 = __half2(fp8x2_e4m3_to_halfraw2(s1_pair));
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        wide_f16x2_from_e2m1x4(w0[w], a);
        wide_f16x2_from_e2m1x4(w1[w], b);
        const __half2 sc0 = (w < 2) ? __low2half2(s0_h2) : __high2half2(s0_h2);
        const __half2 sc1 = (w < 2) ? __low2half2(s1_h2) : __high2half2(s1_h2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 ca = __hmul2(*reinterpret_cast<const __half2*>(&a[k]), sc0);
            const __half2 cb = __hmul2(*reinterpret_cast<const __half2*>(&b[k]), sc1);
            a[k] = *reinterpret_cast<const uint32_t*>(&ca);
            b[k] = *reinterpret_cast<const uint32_t*>(&cb);
        }
        const uint32_t w_off = static_cast<uint32_t>(w) * 8u;
        wide_mma_apply_tile<PdlV2>(d0, a, b, xp0 ? (xp0 + w_off) : nullptr);
        if (n_tiles > 1u) wide_mma_apply_tile<PdlV2>(d1, a, b, xp1 ? (xp1 + w_off) : nullptr);
        if (n_tiles > 2u) wide_mma_apply_tile<PdlV2>(d2, a, b, xp2 ? (xp2 + w_off) : nullptr);
        if (n_tiles > 3u) wide_mma_apply_tile<PdlV2>(d3, a, b, xp3 ? (xp3 + w_off) : nullptr);
    }
}

__global__ void wide_zero_f32_kernel(float* __restrict__ dst, uint32_t n) {
    const uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (idx + 3u < n) {
        *reinterpret_cast<float4*>(dst + idx) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        for (uint32_t i = idx; i < n; ++i) dst[i] = 0.0f;
    }
    ::extensa::pdl_trigger();
}

__global__ void wide_f32_to_f16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, uint32_t n) {
    const uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (idx + 3u < n) {
        const float4 f = *reinterpret_cast<const float4*>(src + idx);
        auto cl = [](float v) -> float { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
        const __half2 h0 = __floats2half2_rn(cl(f.x), cl(f.y));
        const __half2 h1 = __floats2half2_rn(cl(f.z), cl(f.w));
        *reinterpret_cast<uint2*>(dst + idx) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    } else {
        for (uint32_t i = idx; i < n; ++i) dst[i] = f32_to_f16_clamped(src[i]);
    }
}

// =============================================================================
// Device-Side Top-8 Router + Route Planner for Wide Verify (1 <= batch <= 32)
// =============================================================================
__global__ void __launch_bounds__(256)
moe_router_top8_and_plan_wide_kernel(const float* __restrict__ logits,
                                     int32_t* __restrict__ ids,
                                     float* __restrict__ weights,
                                     const int32_t* __restrict__ layer_expert_to_slot,
                                     const uint8_t* cache_base,
                                     uint64_t slot_bytes,
                                     uint32_t batch,
                                     const uint8_t** __restrict__ out_unique_slots,
                                     uint32_t* __restrict__ out_unique_off,
                                     uint32_t* __restrict__ out_unique_cnt,
                                     uint32_t* __restrict__ out_pair_tok,
                                     float* __restrict__ out_pair_w,
                                     uint32_t* __restrict__ out_num_unique_hits) {
    __shared__ int32_t s_ids[256];
    __shared__ float s_w[256];
    __shared__ uint32_t s_num_u;
    __shared__ uint32_t s_tot_p;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const int32_t slot = layer_expert_to_slot[tid];
    ::extensa::pdl_wait();
    if (tid == 0u) {
        s_num_u = 0u;
        s_tot_p = 0u;
    }

    for (uint32_t b = warp; b < batch; b += 8u) {
        const float* lr = logits + static_cast<size_t>(b) * 256u;
        int32_t* id_out = ids + static_cast<size_t>(b) * 8u;
        float* w_out = weights + static_cast<size_t>(b) * 8u;
        uint64_t keys[8];
        uint64_t lane_best = 0ull;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float v = lr[lane + i * 32u];
            if (isnan(v)) v = -FLT_MAX;
            keys[i] = q6_lmhead_order_key(v, lane + i * 32u);
            if (keys[i] > lane_best) lane_best = keys[i];
        }

        float sel_logit = -FLT_MAX;
        for (uint32_t rank = 0u; rank < 8u; ++rank) {
            uint64_t best_k = lane_best;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
                if (ok > best_k) best_k = ok;
            }
            const int32_t best_id = q6_lmhead_key_to_id(best_k);
            const float best_v = q6_lmhead_key_to_f32(best_k);
            if ((best_id & 31) == static_cast<int32_t>(lane)) {
                const uint32_t best_slot = static_cast<uint32_t>(best_id >> 5);
                lane_best = 0ull;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (i == best_slot) keys[i] = 0ull;
                    if (keys[i] > lane_best) lane_best = keys[i];
                }
                id_out[rank] = best_id;
                s_ids[b * 8u + rank] = best_id;
            }
            if (rank == lane) sel_logit = best_v;
        }
        const float max_l = __shfl_sync(0xffffffffu, sel_logit, 0, 32);
        float sel_w = (lane < 8u) ? expf(sel_logit - max_l) : 0.0f;
        float sel_sum = sel_w;
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 4, 32);
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 2, 32);
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 1, 32);
        sel_sum = fmaxf(sel_sum, 6.103515625e-5f);
        if (lane < 8u) {
            const float wn = sel_w / sel_sum;
            w_out[lane] = wn;
            s_w[b * 8u + lane] = wn;
        }
    }
    __syncthreads();

    const uint32_t total_pairs = batch * 8u;
    if (slot >= 0) {
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < total_pairs; ++i) {
            if (s_ids[i] == static_cast<int32_t>(tid)) ++cnt;
        }
        if (cnt > 0u) {
            const uint32_t u = atomicAdd(&s_num_u, 1u);
            uint32_t base = atomicAdd(&s_tot_p, cnt);
            out_unique_slots[u] = cache_base + static_cast<uint64_t>(slot) * slot_bytes;
            out_unique_off[u] = base;
            out_unique_cnt[u] = cnt;
            for (uint32_t i = 0u; i < total_pairs; ++i) {
                if (s_ids[i] == static_cast<int32_t>(tid)) {
                    out_pair_tok[base] = i >> 3;
                    out_pair_w[base] = s_w[i];
                    ++base;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0u) {
        *out_num_unique_hits = s_num_u;
    }
    ::extensa::pdl_trigger();
}

// =============================================================================
// Single-Weight-Read Wide Gate + Up + SwiGLU (up to 32 active tokens/expert per weight pass)
// =============================================================================
template <bool HasSoftcap, bool PdlV2, bool Sc6 = false>
__global__ void __launch_bounds__(128, 6)
nvfp4_grouped_gate_up_wide_kernel(const uint8_t* const* __restrict__ unique_slots,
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

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t n_kchunks = hidden_size >> 7;

    const uint8_t* slot = PdlV2 ? wide_ld_coherent_ptr(unique_slots + u_idx) : unique_slots[u_idx];

    __shared__ uint32_t s_tok[32];
    __shared__ float s_red[4][4][32];
    __shared__ float s_sc2[2];
    __shared__ uint32_t s_sc6_bases;
    if (tid == 0u) {
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
        s_sc2[0] = meta->gate_weight_scale2;
        s_sc2[1] = meta->up_weight_scale2;
        if constexpr (Sc6) s_sc6_bases = meta->sc6_bases;
    }

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        const uint32_t n_tiles = (tc + 7u) >> 3;
        if (tid < tc) {
            s_tok[tid] = PdlV2 ? ld_coherent_u32(pair_tok + off + t0 + tid) : pair_tok[off + t0 + tid];
        }
        __syncthreads();

        const uint16_t* x0 = (g < tc) ? (x_f16 + static_cast<size_t>(s_tok[g]) * hidden_size) : nullptr;
        const uint16_t* x1 = (8u + g < tc) ? (x_f16 + static_cast<size_t>(s_tok[8u + g]) * hidden_size) : nullptr;
        const uint16_t* x2 = (16u + g < tc) ? (x_f16 + static_cast<size_t>(s_tok[16u + g]) * hidden_size) : nullptr;
        const uint16_t* x3 = (24u + g < tc) ? (x_f16 + static_cast<size_t>(s_tok[24u + g]) * hidden_size) : nullptr;
        const uint32_t bases = Sc6 ? s_sc6_bases : 0u;
        const float g_sc2 = s_sc2[0];
        const float u_sc2 = s_sc2[1];

        // 2 row-tiles (16 output rows/CTA) halves CTA launches & amortizes meta/s_tok setup.
#pragma unroll 1
        for (uint32_t rt = 0u; rt < 2u; ++rt) {
            const uint32_t row = (blockIdx.x * 2u + rt) * 8u + g;
            const bool row_ok = (row < inter_size);
            const uint32_t row_s = row_ok ? row : (inter_size - 1u);
            const uint32_t row_data_off = row_s * (hidden_size >> 1);
            const uint32_t row_scale_off = row_s * row_scale_bytes;

            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            if (n_tiles == 1u) {
#pragma unroll 1
                for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
                    const uint32_t c = (kc << 2) + t;
                    const uint32_t w_off = row_data_off + (c << 4);
                    const uint32_t sc_off = row_scale_off + (Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1));
                    const uint4 qg = wide_ld_w_v4(slot + (static_cast<uint32_t>(gate_data_off) + w_off));
                    const uint4 qu = wide_ld_w_v4(slot + (static_cast<uint32_t>(up_data_off) + w_off));
                    uint16_t sg = wide_ld_scale2(slot + (static_cast<uint32_t>(gate_scale_off) + sc_off));
                    uint16_t su = wide_ld_scale2(slot + (static_cast<uint32_t>(up_scale_off) + sc_off));
                    if constexpr (Sc6) {
                        wide_sc6_unpack_dual_pairs(sg, su, g, t, bases & 0xFFu, (bases >> 8) & 0xFFu, sg, su);
                    }
                    const uint32_t x_step = c << 5;
                    wide_mma_chunk128_n1<PdlV2>(d0, qg, sg, qu, su, x0 ? (x0 + x_step) : nullptr);
                }
            } else {
#pragma unroll 1
                for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
                    const uint32_t c = (kc << 2) + t;
                    const uint32_t w_off = row_data_off + (c << 4);
                    const uint32_t sc_off = row_scale_off + (Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1));
                    const uint4 qg = wide_ld_w_v4(slot + (static_cast<uint32_t>(gate_data_off) + w_off));
                    const uint4 qu = wide_ld_w_v4(slot + (static_cast<uint32_t>(up_data_off) + w_off));
                    uint16_t sg = wide_ld_scale2(slot + (static_cast<uint32_t>(gate_scale_off) + sc_off));
                    uint16_t su = wide_ld_scale2(slot + (static_cast<uint32_t>(up_scale_off) + sc_off));
                    if constexpr (Sc6) {
                        wide_sc6_unpack_dual_pairs(sg, su, g, t, bases & 0xFFu, (bases >> 8) & 0xFFu, sg, su);
                    }
                    const uint32_t x_step = c << 5;
                    wide_mma_chunk128_n4<PdlV2>(
                        d0, d1, d2, d3, n_tiles, qg, sg, qu, su,
                        x0 ? (x0 + x_step) : nullptr, x1 ? (x1 + x_step) : nullptr,
                        x2 ? (x2 + x_step) : nullptr, x3 ? (x3 + x_step) : nullptr);
                }
            }

            const bool last_rt = (rt == 1u);
            auto flush_tile = [&](const float (&dt)[4], uint32_t ti, bool last_tile) {
#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) s_red[warp][v][lane] = dt[v];
                __syncthreads();
                if (warp == 0u && row_ok) {
                    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
                        for (uint32_t v = 0u; v < 4u; ++v) s[v] += s_red[ww][v][lane];
                    }
                    const uint32_t col0 = ti * 8u + 2u * t;
                    const uint32_t col1 = col0 + 1u;
                    auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                        if constexpr (HasSoftcap) {
                            return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                        } else {
                            return f32_to_f16_clamped((gv / (1.0f + __expf(-gv))) * uv);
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
                if (!last_tile || !last_rt || t0 + 32u < cnt) __syncthreads();
            };

            flush_tile(d0, 0u, n_tiles == 1u);
            if (n_tiles > 1u) flush_tile(d1, 1u, n_tiles == 2u);
            if (n_tiles > 2u) flush_tile(d2, 2u, n_tiles == 3u);
            if (n_tiles > 3u) flush_tile(d3, 3u, true);
        }
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

// =============================================================================
// Single-Weight-Read Wide Down + Atomic Accumulate (up to 32 active tokens/expert per weight pass)
// =============================================================================
template <bool PdlV2, bool Sc6 = false>
__global__ void __launch_bounds__(128, 6)
nvfp4_grouped_down_accum_wide_kernel(const uint8_t* const* __restrict__ unique_slots,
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

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_scale_bytes = Sc6 ? ((num_groups * 3u) >> 2) : num_groups;
    const uint32_t n_kchunks = inter_size >> 7;

    const uint8_t* slot = PdlV2 ? wide_ld_coherent_ptr(unique_slots + u_idx) : unique_slots[u_idx];

    __shared__ uint32_t s_tok[32];
    __shared__ float s_w[32];
    __shared__ float s_red[4][4][32];
    __shared__ float s_d_sc2;
    __shared__ uint32_t s_d_base;
    if (tid == 0u) {
        const auto* meta = reinterpret_cast<const ExpertMetaSc6Pod*>(slot + meta_off);
        s_d_sc2 = meta->down_weight_scale2;
        if constexpr (Sc6) s_d_base = (meta->sc6_bases >> 16) & 0xFFu;
    }

    for (uint32_t t0 = 0u; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        const uint32_t n_tiles = (tc + 7u) >> 3;
        if (tid < tc) {
            s_tok[tid] = PdlV2 ? ld_coherent_u32(pair_tok + off + t0 + tid) : pair_tok[off + t0 + tid];
            s_w[tid] = PdlV2 ? ld_coherent_f32(pair_w + off + t0 + tid) : pair_w[off + t0 + tid];
        }
        __syncthreads();

        const float d_sc2 = s_d_sc2;
        const uint32_t d_base = Sc6 ? s_d_base : 0u;
        const uint16_t* x0 = (g < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + g) * inter_size) : nullptr;
        const uint16_t* x1 = (8u + g < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + 8u + g) * inter_size) : nullptr;
        const uint16_t* x2 = (16u + g < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + 16u + g) * inter_size) : nullptr;
        const uint16_t* x3 = (24u + g < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + 24u + g) * inter_size) : nullptr;

        // 4 row-tiles (64 hidden rows/CTA) cuts CTA launches 4x (~1M fewer empty+active CTAs/round!).
#pragma unroll 1
        for (uint32_t rt = 0u; rt < 4u; ++rt) {
            const uint32_t r0 = (blockIdx.x * 4u + rt) * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const bool r0_ok = (r0 < hidden_size);
            const bool r1_ok = (r1 < hidden_size);
            const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
            const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);
            const uint32_t r0_data_off = r0_s * (inter_size >> 1);
            const uint32_t r1_data_off = r1_s * (inter_size >> 1);
            const uint32_t r0_scale_off = r0_s * row_scale_bytes;
            const uint32_t r1_scale_off = r1_s * row_scale_bytes;

            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            if (n_tiles == 1u) {
#pragma unroll 1
                for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
                    const uint32_t c = (kc << 2) + t;
                    const uint32_t c16 = c << 4;
                    const uint32_t sc_step = Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1);
                    const uint4 q0 = wide_ld_w_v4(slot + (static_cast<uint32_t>(down_data_off) + r0_data_off + c16));
                    const uint4 q1 = wide_ld_w_v4(slot + (static_cast<uint32_t>(down_data_off) + r1_data_off + c16));
                    uint16_t sc0 = wide_ld_scale2(slot + (static_cast<uint32_t>(down_scale_off) + r0_scale_off + sc_step));
                    uint16_t sc1 = wide_ld_scale2(slot + (static_cast<uint32_t>(down_scale_off) + r1_scale_off + sc_step));
                    if constexpr (Sc6) {
                        wide_sc6_unpack_dual_pairs(sc0, sc1, g, t, d_base, d_base, sc0, sc1);
                    }
                    const uint32_t x_step = c << 5;
                    wide_mma_chunk128_n1<PdlV2>(d0, q0, sc0, q1, sc1, x0 ? (x0 + x_step) : nullptr);
                }
            } else {
#pragma unroll 1
                for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
                    const uint32_t c = (kc << 2) + t;
                    const uint32_t c16 = c << 4;
                    const uint32_t sc_step = Sc6 ? (kc * 6u + ((t < 3u) ? (t << 1) : 4u)) : (c << 1);
                    const uint4 q0 = wide_ld_w_v4(slot + (static_cast<uint32_t>(down_data_off) + r0_data_off + c16));
                    const uint4 q1 = wide_ld_w_v4(slot + (static_cast<uint32_t>(down_data_off) + r1_data_off + c16));
                    uint16_t sc0 = wide_ld_scale2(slot + (static_cast<uint32_t>(down_scale_off) + r0_scale_off + sc_step));
                    uint16_t sc1 = wide_ld_scale2(slot + (static_cast<uint32_t>(down_scale_off) + r1_scale_off + sc_step));
                    if constexpr (Sc6) {
                        wide_sc6_unpack_dual_pairs(sc0, sc1, g, t, d_base, d_base, sc0, sc1);
                    }
                    const uint32_t x_step = c << 5;
                    wide_mma_chunk128_n4<PdlV2>(
                        d0, d1, d2, d3, n_tiles, q0, sc0, q1, sc1,
                        x0 ? (x0 + x_step) : nullptr, x1 ? (x1 + x_step) : nullptr,
                        x2 ? (x2 + x_step) : nullptr, x3 ? (x3 + x_step) : nullptr);
                }
            }

            const bool last_rt = (rt == 3u);
            auto flush_tile = [&](const float (&dt)[4], uint32_t ti, bool last_tile) {
#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) s_red[warp][v][lane] = dt[v];
                __syncthreads();
                if (warp == 0u) {
                    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
                        for (uint32_t v = 0u; v < 4u; ++v) s[v] += s_red[ww][v][lane];
                    }
                    const uint32_t col0 = ti * 8u + 2u * t;
                    const uint32_t col1 = col0 + 1u;
                    const float w0 = (col0 < tc) ? (s_w[col0] * d_sc2) : 0.0f;
                    const float w1 = (col1 < tc) ? (s_w[col1] * d_sc2) : 0.0f;
                    if (r0_ok) {
                        if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], s[0] * w0);
                        if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], s[1] * w1);
                    }
                    if (r1_ok) {
                        if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], s[2] * w0);
                        if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], s[3] * w1);
                    }
                }
                if (!last_tile || !last_rt || t0 + 32u < cnt) __syncthreads();
            };

            flush_tile(d0, 0u, n_tiles == 1u);
            if (n_tiles > 1u) flush_tile(d1, 1u, n_tiles == 2u);
            if (n_tiles > 2u) flush_tile(d2, 2u, n_tiles == 3u);
            if (n_tiles > 3u) flush_tile(d3, 3u, true);
        }
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

template <bool Sc6, bool PdlV2>
bool launch_wide_pair(const uint8_t* const* unique_slots_dev,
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
    const dim3 gu_grid((inter_size + 15u) / 16u, num_unique);
    const dim3 dn_grid((hidden_size + 63u) / 64u, num_unique);
    auto run_gu = [&](auto softcap_tag) -> bool {
        constexpr bool HS = decltype(softcap_tag)::value;
        if constexpr (PdlV2) {
            return ::extensa::pdl_launch(
                "nvfp4_grouped_gate_up_wide", err, nvfp4_grouped_gate_up_wide_kernel<HS, true, Sc6>,
                gu_grid, dim3(128u), 0, cs,
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_f16_dev, inter_f16, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                num_unique_dev, gate_softcap, up_softcap);
        } else {
            nvfp4_grouped_gate_up_wide_kernel<HS, false, Sc6><<<gu_grid, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_f16_dev, inter_f16, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                num_unique_dev, gate_softcap, up_softcap);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("nvfp4_grouped_gate_up_wide launch: ") + cudaGetErrorString(e);
                return false;
            }
            return true;
        }
    };
    if (!(has_softcap ? run_gu(std::true_type{}) : run_gu(std::false_type{}))) return false;
    if constexpr (PdlV2) {
        return ::extensa::pdl_launch(
            "nvfp4_grouped_down_accum_wide", err, nvfp4_grouped_down_accum_wide_kernel<true, Sc6>,
            dn_grid, dim3(128u), 0, cs,
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_f16, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off, num_unique_dev);
    } else {
        nvfp4_grouped_down_accum_wide_kernel<false, Sc6><<<dn_grid, 128u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_f16, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off, num_unique_dev);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_down_accum_wide launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
}

}  // namespace

bool moe_router_top8_and_plan_wide(const float* logits_dev,
                                   int32_t* ids_dev,
                                   float* weights_dev,
                                   const int32_t* layer_expert_to_slot_dev,
                                   const uint8_t* cache_base,
                                   uint64_t slot_bytes,
                                   uint32_t batch,
                                   const uint8_t** out_unique_slots_dev,
                                   uint32_t* out_unique_off_dev,
                                   uint32_t* out_unique_cnt_dev,
                                   uint32_t* out_pair_tok_dev,
                                   float* out_pair_w_dev,
                                   uint32_t* out_num_unique_hits_dev,
                                   void* stream,
                                   std::string& err) {
    if (batch == 0u || batch > 32u) {
        err = "moe_router_top8_and_plan_wide requires 1 <= batch <= 32";
        return false;
    }
    return ::extensa::pdl_launch("moe_router_top8_and_plan_wide", err, moe_router_top8_and_plan_wide_kernel,
                                 dim3(1u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 logits_dev, ids_dev, weights_dev, layer_expert_to_slot_dev,
                                 cache_base, slot_bytes, batch,
                                 out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
                                 out_pair_tok_dev, out_pair_w_dev, out_num_unique_hits_dev);
}

bool nvfp4_experts_batch_grouped_wide(const uint8_t* const* unique_slots_dev,
                                      const uint32_t* unique_off_dev,
                                      const uint32_t* unique_cnt_dev,
                                      uint32_t num_unique,
                                      const uint32_t* pair_tok_dev,
                                      const float* pair_w_dev,
                                      const float* x_dev,
                                      float* inter_dev,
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
                                      void* stream,
                                      std::string& err,
                                      bool zero_out,
                                      uint16_t* x_f16_dev,
                                      bool x_f16_ready,
                                      const uint32_t* num_unique_dev,
                                      float gate_softcap,
                                      float up_softcap) {
    if (batch == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (num_unique == 0u) {
        if (zero_out) {
            const cudaError_t e = cudaMemsetAsync(out_dev, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float), cs);
            if (e != cudaSuccess) {
                err = std::string("nvfp4_experts_batch_grouped_wide memset: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }

    // Portable fallback on pre-Ampere (< sm_80), missing x_f16 scratch, or non-128-aligned dims.
    const bool wide_ok = (detail::current_device_cc() >= 80) && (x_f16_dev != nullptr) &&
                         ((hidden_size & 127u) == 0u) && ((inter_size & 127u) == 0u) &&
                         (batch <= 32u);
    if (!wide_ok) {
        return nvfp4_experts_batch_grouped(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
            x_dev, inter_dev, out_dev, batch, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, down_data_off, down_scale_off, meta_off,
            stream, err, zero_out, x_f16_dev, x_f16_ready, num_unique_dev, gate_softcap, up_softcap);
    }

    if (zero_out) {
        const uint32_t total_out = batch * hidden_size;
        if (!::extensa::pdl_launch("wide_zero_f32", err, wide_zero_f32_kernel,
                                   dim3((total_out + 1023u) / 1024u), dim3(256u), 0, cs,
                                   out_dev, total_out)) {
            return false;
        }
    }
    if (!x_f16_ready) {
        const uint32_t total_x = batch * hidden_size;
        wide_f32_to_f16_kernel<<<(total_x + 1023u) / 1024u, 256u, 0, cs>>>(x_dev, x_f16_dev, total_x);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("wide_f32_to_f16_kernel launch: ") + cudaGetErrorString(e);
            return false;
        }
    }

    auto* inter_f16 = reinterpret_cast<uint16_t*>(inter_dev);
    const bool sc6 = is_sc6_scale_layout(hidden_size, inter_size, gate_scale_off, up_data_off, up_scale_off,
                                         down_data_off, down_scale_off, meta_off);
    const bool has_softcap = (gate_softcap > 0.0f) || (up_softcap > 0.0f);
    const bool use_pdl_v2 = pdl_v2_enabled() && large_blackwell_decode();

    if (sc6) {
        return use_pdl_v2
                   ? launch_wide_pair<true, true>(unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                                  pair_tok_dev, pair_w_dev, x_f16_dev, inter_f16, out_dev,
                                                  hidden_size, inter_size, gate_data_off, gate_scale_off,
                                                  up_data_off, up_scale_off, down_data_off, down_scale_off,
                                                  meta_off, num_unique_dev, has_softcap, gate_softcap, up_softcap, cs, err)
                   : launch_wide_pair<true, false>(unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                                   pair_tok_dev, pair_w_dev, x_f16_dev, inter_f16, out_dev,
                                                   hidden_size, inter_size, gate_data_off, gate_scale_off,
                                                   up_data_off, up_scale_off, down_data_off, down_scale_off,
                                                   meta_off, num_unique_dev, has_softcap, gate_softcap, up_softcap, cs, err);
    }
    return use_pdl_v2
               ? launch_wide_pair<false, true>(unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                               pair_tok_dev, pair_w_dev, x_f16_dev, inter_f16, out_dev,
                                               hidden_size, inter_size, gate_data_off, gate_scale_off,
                                               up_data_off, up_scale_off, down_data_off, down_scale_off,
                                               meta_off, num_unique_dev, has_softcap, gate_softcap, up_softcap, cs, err)
               : launch_wide_pair<false, false>(unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
                                                pair_tok_dev, pair_w_dev, x_f16_dev, inter_f16, out_dev,
                                                hidden_size, inter_size, gate_data_off, gate_scale_off,
                                                up_data_off, up_scale_off, down_data_off, down_scale_off,
                                                meta_off, num_unique_dev, has_softcap, gate_softcap, up_softcap, cs, err);
}

namespace {

struct WideQ6Block256Pod {
    uint8_t lo[128];
    uint8_t hi[64];
    uint8_t gs[8];
};
static_assert(sizeof(WideQ6Block256Pod) == 200);

__device__ __forceinline__ uint32_t wide_q6_256_pair_to_f16x2_u32(uint32_t lo_byte, uint32_t hi_4bits, __half2 sc) {
    const uint32_t q0 = (lo_byte & 0xFu) | ((hi_4bits & 3u) << 4);
    const uint32_t q1 = ((lo_byte >> 4) & 0xFu) | (((hi_4bits >> 2) & 3u) << 4);
    const uint32_t raw = (q0 | (q1 << 16)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t wide_fp8_pair_to_f16x2_u32(uint32_t b0, uint32_t b1) {
    const __half2 h2 = __halves2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>(b0))),
                                      __half(fp8_e4m3_to_halfraw(static_cast<uint8_t>(b1))));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

template <int N_TILES, bool IsQ6256, uint32_t SplitK = 1u>
__global__ void __launch_bounds__(128)
hc_up_silu_mix_wide_kernel(const uint8_t* __restrict__ up_data,
                           const float* __restrict__ up_scales,
                           const float* __restrict__ lo_raw,
                           const float* __restrict__ down_scales,
                           const float* __restrict__ xn,
                           float* __restrict__ mixed,
                           uint16_t* __restrict__ mixed_f16,
                           uint32_t batch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kBN = static_cast<uint32_t>(N_TILES * 8);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;  // 0..3 = HC stream c
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    ::extensa::pdl_wait();
    const float* lo_coh = detail::pdl_coherent(lo_raw);

    __shared__ union {
        __align__(16) uint16_t s_lo[kBN][264];
        __align__(16) float s_mix[4][16][kBN];
    } smem;
    constexpr uint32_t kTotalLo4 = (kBN * kLo) >> 2;
    const size_t plane_stride = static_cast<size_t>(batch) * kLo;
#pragma unroll 1
    for (uint32_t idx = tid; idx < kTotalLo4; idx += 128u) {
        const uint32_t b = idx >> 6;
        const uint32_t k = (idx & 63u) << 2;
        uint2 packed = make_uint2(0u, 0u);
        if (b < batch) {
            float4 raw;
            if constexpr (SplitK > 1u) {
                const size_t base = static_cast<size_t>(b) * kLo + k;
                raw = detail::ld_coherent_f4(lo_coh + base);
#pragma unroll
                for (uint32_t s = 1u; s < SplitK; ++s) {
                    const float4 p = detail::ld_coherent_f4(lo_coh + static_cast<size_t>(s) * plane_stride + base);
                    raw.x += p.x;
                    raw.y += p.y;
                    raw.z += p.z;
                    raw.w += p.w;
                }
                const float4 sc = *reinterpret_cast<const float4*>(down_scales + k);
                raw.x *= sc.x;
                raw.y *= sc.y;
                raw.z *= sc.z;
                raw.w *= sc.w;
            } else {
                raw = detail::ld_coherent_f4(lo_coh + static_cast<size_t>(b) * kLo + k);
            }
            auto act = [](float x) -> float {
                const float v = x * 0.25f;
                const float sv = v / (1.0f + __expf(-v));
                return fminf(fmaxf(sv, -65504.0f), 65504.0f);
            };
            const __half2 h0 = __floats2half2_rn(act(raw.x), act(raw.y));
            const __half2 h1 = __floats2half2_rn(act(raw.z), act(raw.w));
            packed = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        }
        *reinterpret_cast<uint2*>(&smem.s_lo[b][k]) = packed;
    }
    __syncthreads();

    const uint32_t d_tile = blockIdx.x * 16u;
    const uint32_t d0 = d_tile + g;
    const uint32_t d1 = d_tile + g + 8u;
    const uint32_t r0 = warp * kHidden + d0;
    const uint32_t r1 = warp * kHidden + d1;

    float d0_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (IsQ6256) {
        const auto* b0 = reinterpret_cast<const WideQ6Block256Pod*>(up_data + static_cast<size_t>(r0) * 200ull);
        const auto* b1 = reinterpret_cast<const WideQ6Block256Pod*>(up_data + static_cast<size_t>(r1) * 200ull);
#pragma unroll 1
        for (uint32_t k0 = 0u; k0 < kLo; k0 += 64u) {
            const uint32_t k_base = k0 + c * 16u;
            const uint32_t grp = k_base >> 5;
            const __half2 gs0 = __half2half2(__half(fp8_e4m3_to_halfraw(b0->gs[grp])));
            const __half2 gs1 = __half2half2(__half(fp8_e4m3_to_halfraw(b1->gs[grp])));

            const uint2 lo0 = *reinterpret_cast<const uint2*>(b0->lo + (k_base >> 1));
            const uint2 lo1 = *reinterpret_cast<const uint2*>(b1->lo + (k_base >> 1));
            const uint32_t hi0 = *reinterpret_cast<const uint32_t*>(b0->hi + (k_base >> 2));
            const uint32_t hi1 = *reinterpret_cast<const uint32_t*>(b1->hi + (k_base >> 2));

            const uint32_t a0_0 = wide_q6_256_pair_to_f16x2_u32(lo0.x & 0xFFu, hi0 & 0xFu, gs0);
            const uint32_t a1_0 = wide_q6_256_pair_to_f16x2_u32(lo1.x & 0xFFu, hi1 & 0xFu, gs1);
            const uint32_t a2_0 = wide_q6_256_pair_to_f16x2_u32((lo0.x >> 8) & 0xFFu, (hi0 >> 4) & 0xFu, gs0);
            const uint32_t a3_0 = wide_q6_256_pair_to_f16x2_u32((lo1.x >> 8) & 0xFFu, (hi1 >> 4) & 0xFu, gs1);

            const uint32_t a0_1 = wide_q6_256_pair_to_f16x2_u32((lo0.x >> 16) & 0xFFu, (hi0 >> 8) & 0xFu, gs0);
            const uint32_t a1_1 = wide_q6_256_pair_to_f16x2_u32((lo1.x >> 16) & 0xFFu, (hi1 >> 8) & 0xFu, gs1);
            const uint32_t a2_1 = wide_q6_256_pair_to_f16x2_u32((lo0.x >> 24) & 0xFFu, (hi0 >> 12) & 0xFu, gs0);
            const uint32_t a3_1 = wide_q6_256_pair_to_f16x2_u32((lo1.x >> 24) & 0xFFu, (hi1 >> 12) & 0xFu, gs1);

            const uint32_t a0_2 = wide_q6_256_pair_to_f16x2_u32(lo0.y & 0xFFu, (hi0 >> 16) & 0xFu, gs0);
            const uint32_t a1_2 = wide_q6_256_pair_to_f16x2_u32(lo1.y & 0xFFu, (hi1 >> 16) & 0xFu, gs1);
            const uint32_t a2_2 = wide_q6_256_pair_to_f16x2_u32((lo0.y >> 8) & 0xFFu, (hi0 >> 20) & 0xFu, gs0);
            const uint32_t a3_2 = wide_q6_256_pair_to_f16x2_u32((lo1.y >> 8) & 0xFFu, (hi1 >> 20) & 0xFu, gs1);

            const uint32_t a0_3 = wide_q6_256_pair_to_f16x2_u32((lo0.y >> 16) & 0xFFu, (hi0 >> 24) & 0xFu, gs0);
            const uint32_t a1_3 = wide_q6_256_pair_to_f16x2_u32((lo1.y >> 16) & 0xFFu, (hi1 >> 24) & 0xFu, gs1);
            const uint32_t a2_3 = wide_q6_256_pair_to_f16x2_u32((lo0.y >> 24) & 0xFFu, (hi0 >> 28) & 0xFu, gs0);
            const uint32_t a3_3 = wide_q6_256_pair_to_f16x2_u32((lo1.y >> 24) & 0xFFu, (hi1 >> 28) & 0xFu, gs1);

            auto apply_tile = [&](float (&acc)[4], uint32_t row_b) {
                const uint4* sx = reinterpret_cast<const uint4*>(&smem.s_lo[row_b][k_base]);
                const uint4 xv0 = sx[0];
                const uint4 xv1 = sx[1];
                mma_m16n8k16_f16(acc, a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
                mma_m16n8k16_f16(acc, a0_1, a1_1, a2_1, a3_1, xv0.z, xv0.w);
                mma_m16n8k16_f16(acc, a0_2, a1_2, a2_2, a3_2, xv1.x, xv1.y);
                mma_m16n8k16_f16(acc, a0_3, a1_3, a2_3, a3_3, xv1.z, xv1.w);
            };
            apply_tile(d0_acc, g);
            if constexpr (N_TILES >= 2) apply_tile(d1_acc, 8u + g);
            if constexpr (N_TILES >= 3) apply_tile(d2_acc, 16u + g);
            if constexpr (N_TILES >= 4) apply_tile(d3_acc, 24u + g);
        }
    } else {
        const uint8_t* w0 = up_data + static_cast<size_t>(r0) * kLo;
        const uint8_t* w1 = up_data + static_cast<size_t>(r1) * kLo;
#pragma unroll 1
        for (uint32_t k0 = 0u; k0 < kLo; k0 += 64u) {
            const uint32_t k_base = k0 + c * 16u;
            const uint4 q0 = *reinterpret_cast<const uint4*>(w0 + k_base);
            const uint4 q1 = *reinterpret_cast<const uint4*>(w1 + k_base);

            const uint32_t a0_0 = wide_fp8_pair_to_f16x2_u32(q0.x & 0xFFu, (q0.x >> 8) & 0xFFu);
            const uint32_t a1_0 = wide_fp8_pair_to_f16x2_u32(q1.x & 0xFFu, (q1.x >> 8) & 0xFFu);
            const uint32_t a2_0 = wide_fp8_pair_to_f16x2_u32((q0.x >> 16) & 0xFFu, (q0.x >> 24) & 0xFFu);
            const uint32_t a3_0 = wide_fp8_pair_to_f16x2_u32((q1.x >> 16) & 0xFFu, (q1.x >> 24) & 0xFFu);

            const uint32_t a0_1 = wide_fp8_pair_to_f16x2_u32(q0.y & 0xFFu, (q0.y >> 8) & 0xFFu);
            const uint32_t a1_1 = wide_fp8_pair_to_f16x2_u32(q1.y & 0xFFu, (q1.y >> 8) & 0xFFu);
            const uint32_t a2_1 = wide_fp8_pair_to_f16x2_u32((q0.y >> 16) & 0xFFu, (q0.y >> 24) & 0xFFu);
            const uint32_t a3_1 = wide_fp8_pair_to_f16x2_u32((q1.y >> 16) & 0xFFu, (q1.y >> 24) & 0xFFu);

            const uint32_t a0_2 = wide_fp8_pair_to_f16x2_u32(q0.z & 0xFFu, (q0.z >> 8) & 0xFFu);
            const uint32_t a1_2 = wide_fp8_pair_to_f16x2_u32(q1.z & 0xFFu, (q1.z >> 8) & 0xFFu);
            const uint32_t a2_2 = wide_fp8_pair_to_f16x2_u32((q0.z >> 16) & 0xFFu, (q0.z >> 24) & 0xFFu);
            const uint32_t a3_2 = wide_fp8_pair_to_f16x2_u32((q1.z >> 16) & 0xFFu, (q1.z >> 24) & 0xFFu);

            const uint32_t a0_3 = wide_fp8_pair_to_f16x2_u32(q0.w & 0xFFu, (q0.w >> 8) & 0xFFu);
            const uint32_t a1_3 = wide_fp8_pair_to_f16x2_u32(q1.w & 0xFFu, (q1.w >> 8) & 0xFFu);
            const uint32_t a2_3 = wide_fp8_pair_to_f16x2_u32((q0.w >> 16) & 0xFFu, (q0.w >> 24) & 0xFFu);
            const uint32_t a3_3 = wide_fp8_pair_to_f16x2_u32((q1.w >> 16) & 0xFFu, (q1.w >> 24) & 0xFFu);

            auto apply_tile = [&](float (&acc)[4], uint32_t row_b) {
                const uint4* sx = reinterpret_cast<const uint4*>(&smem.s_lo[row_b][k_base]);
                const uint4 xv0 = sx[0];
                const uint4 xv1 = sx[1];
                mma_m16n8k16_f16(acc, a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
                mma_m16n8k16_f16(acc, a0_1, a1_1, a2_1, a3_1, xv0.z, xv0.w);
                mma_m16n8k16_f16(acc, a0_2, a1_2, a2_2, a3_2, xv1.x, xv1.y);
                mma_m16n8k16_f16(acc, a0_3, a1_3, a2_3, a3_3, xv1.z, xv1.w);
            };
            apply_tile(d0_acc, g);
            if constexpr (N_TILES >= 2) apply_tile(d1_acc, 8u + g);
            if constexpr (N_TILES >= 3) apply_tile(d2_acc, 16u + g);
            if constexpr (N_TILES >= 4) apply_tile(d3_acc, 24u + g);
        }
    }

    // Reuse s_lo SMEM for s_mix[4][16][kBN]: sync once after all warps finish reading s_lo!
    __syncthreads();

    const float sc0 = up_scales[r0];
    const float sc1 = up_scales[r1];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = col0 + 1u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };

    auto stage_mix = [&](const float (&acc)[4], uint32_t t_base) {
        const uint32_t t0 = t_base + col0;
        const uint32_t t1 = t_base + col1;
        if (t0 < batch) {
            const size_t xbase = (static_cast<size_t>(t0) * kHc + warp) * kHidden;
            smem.s_mix[warp][g][t0] = xn[xbase + d0] * sig(acc[0] * sc0);
            smem.s_mix[warp][g + 8u][t0] = xn[xbase + d1] * sig(acc[2] * sc1);
        }
        if (t1 < batch) {
            const size_t xbase = (static_cast<size_t>(t1) * kHc + warp) * kHidden;
            smem.s_mix[warp][g][t1] = xn[xbase + d0] * sig(acc[1] * sc0);
            smem.s_mix[warp][g + 8u][t1] = xn[xbase + d1] * sig(acc[3] * sc1);
        }
    };
    stage_mix(d0_acc, 0u);
    if constexpr (N_TILES >= 2) stage_mix(d1_acc, 8u);
    if constexpr (N_TILES >= 3) stage_mix(d2_acc, 16u);
    if constexpr (N_TILES >= 4) stage_mix(d3_acc, 24u);
    __syncthreads();

    // All N_TILES warps reduce & store their 8-token slice in parallel (1 barrier instead of 8)!
    if (warp < static_cast<uint32_t>(N_TILES)) {
        const uint32_t t_base = warp * 8u;
        const uint32_t t0 = t_base + col0;
        const uint32_t t1 = t_base + col1;
        if (t0 < batch) {
            const float m0 = 0.25f * (smem.s_mix[0][g][t0] + smem.s_mix[1][g][t0] + smem.s_mix[2][g][t0] + smem.s_mix[3][g][t0]);
            const float m1 = 0.25f * (smem.s_mix[0][g + 8u][t0] + smem.s_mix[1][g + 8u][t0] + smem.s_mix[2][g + 8u][t0] + smem.s_mix[3][g + 8u][t0]);
            mixed[static_cast<size_t>(t0) * kHidden + d0] = m0;
            mixed[static_cast<size_t>(t0) * kHidden + d1] = m1;
            if (mixed_f16 != nullptr) {
                const __half h0 = __float2half_rn(fminf(fmaxf(m0, -65504.0f), 65504.0f));
                const __half h1 = __float2half_rn(fminf(fmaxf(m1, -65504.0f), 65504.0f));
                mixed_f16[static_cast<size_t>(t0) * kHidden + d0] = *reinterpret_cast<const uint16_t*>(&h0);
                mixed_f16[static_cast<size_t>(t0) * kHidden + d1] = *reinterpret_cast<const uint16_t*>(&h1);
            }
        }
        if (t1 < batch) {
            const float m0 = 0.25f * (smem.s_mix[0][g][t1] + smem.s_mix[1][g][t1] + smem.s_mix[2][g][t1] + smem.s_mix[3][g][t1]);
            const float m1 = 0.25f * (smem.s_mix[0][g + 8u][t1] + smem.s_mix[1][g + 8u][t1] + smem.s_mix[2][g + 8u][t1] + smem.s_mix[3][g + 8u][t1]);
            mixed[static_cast<size_t>(t1) * kHidden + d0] = m0;
            mixed[static_cast<size_t>(t1) * kHidden + d1] = m1;
            if (mixed_f16 != nullptr) {
                const __half h0 = __float2half_rn(fminf(fmaxf(m0, -65504.0f), 65504.0f));
                const __half h1 = __float2half_rn(fminf(fmaxf(m1, -65504.0f), 65504.0f));
                mixed_f16[static_cast<size_t>(t1) * kHidden + d0] = *reinterpret_cast<const uint16_t*>(&h0);
                mixed_f16[static_cast<size_t>(t1) * kHidden + d1] = *reinterpret_cast<const uint16_t*>(&h1);
            }
        }
    }
    ::extensa::pdl_trigger();
#else
    (void) up_data;
    (void) up_scales;
    (void) lo_raw;
    (void) down_scales;
    (void) xn;
    (void) mixed;
    (void) mixed_f16;
    (void) batch;
#endif
}

template <bool IsQ6256, uint32_t SplitK>
bool launch_hc_up_silu_mix_wide(const Fp8Matrix& up,
                                const float* lo_raw_dev,
                                const float* down_scales,
                                const float* xn_dev,
                                float* mixed_dev,
                                uint16_t* mixed_f16_out,
                                uint32_t batch,
                                cudaStream_t cs,
                                std::string& err) {
    const dim3 grid(128u);  // 2048 / 16 = 128 blocks
    const dim3 block(128u);
    if (batch <= 8u) {
        return ::extensa::pdl_launch("hc_up_silu_mix_wide", err, hc_up_silu_mix_wide_kernel<1, IsQ6256, SplitK>,
                                     grid, block, 0, cs, up.data, up.row_scales, lo_raw_dev, down_scales, xn_dev,
                                     mixed_dev, mixed_f16_out, batch);
    }
    if (batch <= 16u) {
        return ::extensa::pdl_launch("hc_up_silu_mix_wide", err, hc_up_silu_mix_wide_kernel<2, IsQ6256, SplitK>,
                                     grid, block, 0, cs, up.data, up.row_scales, lo_raw_dev, down_scales, xn_dev,
                                     mixed_dev, mixed_f16_out, batch);
    }
    if (batch <= 24u) {
        return ::extensa::pdl_launch("hc_up_silu_mix_wide", err, hc_up_silu_mix_wide_kernel<3, IsQ6256, SplitK>,
                                     grid, block, 0, cs, up.data, up.row_scales, lo_raw_dev, down_scales, xn_dev,
                                     mixed_dev, mixed_f16_out, batch);
    }
    return ::extensa::pdl_launch("hc_up_silu_mix_wide", err, hc_up_silu_mix_wide_kernel<4, IsQ6256, SplitK>,
                                 grid, block, 0, cs, up.data, up.row_scales, lo_raw_dev, down_scales, xn_dev,
                                 mixed_dev, mixed_f16_out, batch);
}

}  // namespace

bool hc_up_silu_mix_wide(const Fp8Matrix& up,
                         const float* lo_raw_dev,
                         const float* xn_dev,
                         float* mixed_dev,
                         uint32_t batch,
                         void* stream,
                         std::string& err,
                         uint16_t* mixed_f16_out,
                         uint32_t split_k,
                         const float* down_row_scales) {
    if (batch == 0u) return true;
    if (up.rows != 8192u || up.cols != 256u || batch > 32u || up.bf16_ref != nullptr || up.is_nvfp4() ||
        up.data == nullptr || up.row_scales == nullptr || detail::current_device_cc() < 80) {
        err = "hc_up_silu_mix_wide: unsupported shape/format/cc";
        return false;
    }
    if (split_k != 1u && !(split_k == 8u && down_row_scales != nullptr)) {
        err = "hc_up_silu_mix_wide: unsupported split_k";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (split_k == 8u) {
        if (up.is_q6_256()) {
            return launch_hc_up_silu_mix_wide<true, 8u>(up, lo_raw_dev, down_row_scales, xn_dev, mixed_dev,
                                                        mixed_f16_out, batch, cs, err);
        }
        return launch_hc_up_silu_mix_wide<false, 8u>(up, lo_raw_dev, down_row_scales, xn_dev, mixed_dev,
                                                     mixed_f16_out, batch, cs, err);
    }
    if (up.is_q6_256()) {
        return launch_hc_up_silu_mix_wide<true, 1u>(up, lo_raw_dev, nullptr, xn_dev, mixed_dev,
                                                    mixed_f16_out, batch, cs, err);
    }
    return launch_hc_up_silu_mix_wide<false, 1u>(up, lo_raw_dev, nullptr, xn_dev, mixed_dev,
                                                 mixed_f16_out, batch, cs, err);
}

}  // namespace extensa::ops

// Single-model --models=qwen4_moe builds do not enable the mistral5-owned q6_b32 ops_group;
// compile gemv_q6_verify_tc_b32 / gemv_bf16_verify_tc_b32 here so single-model builds also
// get single-weight-read B=9..32 Q6/BF16 dense verify with zero duplicated kernel code.
#if !defined(EXTENSA_OPS_Q6_B32)
#include "gemv_q6_batch32.cu"
#endif
