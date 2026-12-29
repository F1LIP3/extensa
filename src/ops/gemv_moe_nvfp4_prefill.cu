// Module: Grouped NVFP4 MoE prefill kernels (Direct-FP16 f16_tc_n32) and grouped dispatcher.
// Siblings: gemv_moe_nvfp4_decode.cu (decode/router/dense), gemm_blackwell.cu (1-term W4A4 FP4-TC opt);
//   shared header: gemv_moe_nvfp4_internal.cuh.
// Entry points: prefill_fp4_tc_enabled, nvfp4_experts_batch_grouped, moe_build_all_vram_prefill_routing.
// Targets: batch>=64 Direct-FP16 f16_tc_n32; routes smaller decode batches and fallbacks to
//   moe_internal::launch_grouped_* in gemv_moe_nvfp4_decode.cu.

#include "gemv_moe_nvfp4_internal.cuh"
#include "extensa/ops/gemm.hpp"

namespace extensa::ops {
using namespace detail;
using namespace moe_internal;

namespace {

// Prefill N=32 Zero-barrier Direct-FP16 Grouped NVFP4 Gate + Up + SwiGLU kernel:
// Reuses every NVFP4 weight load + FP4->FP16 unpack across 4 x 8 = 32 tokens (4x less GDDR7 traffic & unpack!)
template <bool HasSoftcap, bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_f16_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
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
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;
    const uint32_t bz = blockIdx.z;
    if (bz * 32u >= cnt) return;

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

    __shared__ uint32_t s_tok[32];
    __shared__ float s_up_out[32][32];

    const uint32_t n_step = gridDim.z * 32u;
    for (uint32_t t0 = bz * 32u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? (x_f16 + static_cast<size_t>(s_tok[tg]) * hidden_size) : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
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

            // Unpack all 4 K=16 weight fragments ONCE and reuse across all 4 x 8-token slices!
            const uint32_t a00 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a01 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a02 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a03 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            const uint32_t a10 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a11 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a12 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a13 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            const uint32_t a20 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a21 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a22 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a23 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            const uint32_t a30 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a31 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a32 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a33 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);

#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (s * 8u >= tc) break;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (xg[s]) {
                    const uint4* xp = reinterpret_cast<const uint4*>(xg[s] + k0 + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                mma_m16n8k16_f16(d[s], a00, a01, a02, a03, xv0.x, xv0.y);
                mma_m16n8k16_f16(d[s], a10, a11, a12, a13, xv0.z, xv0.w);
                mma_m16n8k16_f16(d[s], a20, a21, a22, a23, xv1.x, xv1.y);
                mma_m16n8k16_f16(d[s], a30, a31, a32, a33, xv1.z, xv1.w);
            }
        }

        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                s_up_out[lr0][col0] = d[s][0] * sc2;
                s_up_out[lr0][col1] = d[s][1] * sc2;
                s_up_out[lr1][col0] = d[s][2] * sc2;
                s_up_out[lr1][col1] = d[s][3] * sc2;
            }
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
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                if (r0_ok) {
                    if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = sw_f16(d[s][0] * sc2, s_up_out[lr0][col0]);
                    if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = sw_f16(d[s][1] * sc2, s_up_out[lr0][col1]);
                }
                if (r1_ok) {
                    if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = sw_f16(d[s][2] * sc2, s_up_out[lr1][col0]);
                    if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = sw_f16(d[s][3] * sc2, s_up_out[lr1][col1]);
                }
            }
        }
        if (t0 + n_step < cnt) __syncthreads();
    }
}

// Prefill N=32 Zero-barrier Direct-FP16 Grouped NVFP4 Down + Atomic Accumulate kernel (4x less weight reads!).
template <bool Sc6 = false>
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_f16_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                           const uint32_t* __restrict__ unique_off,
                                           const uint32_t* __restrict__ unique_cnt,
                                           const uint32_t* __restrict__ pair_tok,
                                           const float* __restrict__ pair_w,
                                           const uint16_t* __restrict__ inter_f16,
                                           float* __restrict__ out,
                                           float* __restrict__ acc,
                                           uint32_t hidden_size,
                                           uint32_t inter_size,
                                           uint64_t down_data_off,
                                           uint64_t down_scale_off,
                                           uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;
    const uint32_t bz = blockIdx.z;
    if (bz * 32u >= cnt) return;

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

    __shared__ uint32_t s_tok[32];
    __shared__ float s_w[32];

    const uint32_t n_step = gridDim.z * 32u;
    for (uint32_t t0 = bz * 32u; t0 < cnt; t0 += n_step) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        const uint16_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + tg) * inter_size) : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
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

            const uint32_t a00 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a01 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a02 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a03 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            const uint32_t a10 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a11 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a12 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a13 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            const uint32_t a20 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a21 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a22 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a23 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            const uint32_t a30 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a31 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a32 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a33 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);

#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (s * 8u >= tc) break;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (xg[s]) {
                    const uint4* xp = reinterpret_cast<const uint4*>(xg[s] + k0 + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                mma_m16n8k16_f16(d[s], a00, a01, a02, a03, xv0.x, xv0.y);
                mma_m16n8k16_f16(d[s], a10, a11, a12, a13, xv0.z, xv0.w);
                mma_m16n8k16_f16(d[s], a20, a21, a22, a23, xv1.x, xv1.y);
                mma_m16n8k16_f16(d[s], a30, a31, a32, a33, xv1.z, xv1.w);
            }
        }

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
            if (r0_ok) {
                if (col0 < tc) detail::moe_out_add(out, acc, static_cast<size_t>(s_tok[col0]) * hidden_size + r0, d[s][0] * s_w[col0]);
                if (col1 < tc) detail::moe_out_add(out, acc, static_cast<size_t>(s_tok[col1]) * hidden_size + r0, d[s][1] * s_w[col1]);
            }
            if (r1_ok) {
                if (col0 < tc) detail::moe_out_add(out, acc, static_cast<size_t>(s_tok[col0]) * hidden_size + r1, d[s][2] * s_w[col0]);
                if (col1 < tc) detail::moe_out_add(out, acc, static_cast<size_t>(s_tok[col1]) * hidden_size + r1, d[s][3] * s_w[col1]);
            }
        }
        if (t0 + n_step < cnt) __syncthreads();
    }
}

// One histogram row per CTA. No global atomics, even for a single hot expert.
__global__ void moe_route_hist_kernel(const int32_t* ids, uint32_t pairs, uint32_t* hist, uint32_t experts) {
    extern __shared__ uint32_t bins[];
    const uint32_t t = threadIdx.x, p = blockIdx.x * 256u + t;
    for (uint32_t e = t; e < experts; e += blockDim.x) bins[e] = 0;
    __syncthreads();
    if (p < pairs) atomicAdd(bins + ids[p], 1u);
    __syncthreads();
    for (uint32_t e = t; e < experts; e += blockDim.x) hist[blockIdx.x * experts + e] = bins[e];
}

__global__ void moe_route_prefix_kernel(uint32_t* hist, uint32_t blocks, uint32_t* offsets,
                                        uint32_t* counts, const int32_t* map, const uint8_t* cache,
                                        uint64_t stride, const uint8_t** slots, float* hits, bool first,
                                        uint32_t experts) {
    __shared__ uint32_t warp_totals[16];
    const uint32_t e = threadIdx.x, lane = e & 31u, warp = e >> 5;
    uint32_t sum = 0;
    for (uint32_t b = 0; e < experts && b < blocks; ++b) {
        uint32_t& bin = hist[b * experts + e];
        const uint32_t n = bin;
        bin = sum;
        sum += n;
    }
    if (e < experts) {
        counts[e] = sum;
        if (hits) hits[e] = (first ? 0.0f : hits[e]) + static_cast<float>(sum);
        if (slots) slots[e] = cache + static_cast<uint64_t>(map[e]) * stride;
    }
    uint32_t scan = sum;
#pragma unroll
    for (uint32_t d = 1; d < 32; d <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, scan, d);
        if (lane >= d) scan += prev;
    }
    if (lane == 31) warp_totals[warp] = scan;
    __syncthreads();
    for (uint32_t w = 0; w < warp; ++w) scan += warp_totals[w];
    if (e < experts) offsets[e] = scan - sum;
}

__global__ void moe_route_scatter_kernel(const int32_t* ids, const float* weights, uint32_t pairs,
                                         uint32_t top_k, uint32_t base, const uint32_t* offsets,
                                         const uint32_t* hist, uint32_t* tokens, float* sorted_weights,
                                         uint32_t experts) {
    extern __shared__ uint32_t bins[];
    const uint32_t t = threadIdx.x, warp = t >> 5, lane = t & 31u;
    const uint32_t p = blockIdx.x * 256u + t;
    const uint32_t e = p < pairs ? ids[p] : 0u;
    for (uint32_t i = t; i < 8u * experts; i += blockDim.x) bins[i] = 0;
    __syncthreads();
#if __CUDA_ARCH__ >= 700
    const uint32_t peers = __match_any_sync(0xffffffffu, e);
#else
    uint32_t peers = 0xffffffffu;
#pragma unroll
    for (unsigned bit = 1; bit < experts; bit <<= 1) {
        const uint32_t mask = __ballot_sync(0xffffffffu, (e & bit) != 0);
        peers &= (e & bit) ? mask : ~mask;
    }
#endif
    uint32_t rank = __popc(peers & ((1u << lane) - 1u));
    if (rank == 0) bins[warp * experts + e] = __popc(peers);
    __syncthreads();
    // Padding lanes follow all valid pairs, so cannot contribute to their rank.
    if (p >= pairs) return;
    for (uint32_t w = 0; w < warp; ++w) rank += bins[w * experts + e];
    const uint32_t pos = offsets[e] + hist[blockIdx.x * experts + e] + rank;
    tokens[pos] = (base + p) / top_k;
    sorted_weights[pos] = weights[p];
}

// out += fixed-point accumulator (0 + x == x). hi * 2^21 + lo is the exact integer sum of v * 2^26 (below 2^45, so
// exact in double); the sum is rounded to FP32 once.
__global__ void moe_fixed_acc_add_f32_kernel(const float4* __restrict__ acc, float2* __restrict__ out, size_t n2) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n2;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float4 a = acc[i];
        const float2 o = out[i];
        const double s0 = (static_cast<double>(a.x) * 0x1p21 + static_cast<double>(a.y)) * 0x1p-26;
        const double s1 = (static_cast<double>(a.z) * 0x1p21 + static_cast<double>(a.w)) * 0x1p-26;
        out[i] = make_float2(o.x + static_cast<float>(s0), o.y + static_cast<float>(s1));
    }
}

}  // namespace

bool moe_fixed_acc_add_f32(const float* acc_dev, float* out_dev, size_t n, void* stream, std::string& err) {
    if (n == 0u) return true;
    if ((n & 1u) != 0u) {
        err = "moe_fixed_acc_add_f32 requires an even element count";
        return false;
    }
    const size_t n2 = n >> 1;
    const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((n2 + 255u) / 256u, 4096u));
    moe_fixed_acc_add_f32_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(acc_dev), reinterpret_cast<float2*>(out_dev), n2);
    const cudaError_t ce = cudaGetLastError();
    if (ce == cudaSuccess) return true;
    err = std::string("moe_fixed_acc_add_f32: ") + cudaGetErrorString(ce);
    return false;
}

bool moe_build_all_vram_prefill_routing(const int32_t* ids, const float* weights,
                                        uint32_t pairs, uint32_t top_k,
                                        uint32_t* offsets, uint32_t* counts,
                                        uint32_t* tokens, float* sorted_weights,
                                        uint32_t* scratch, void* stream, std::string& err,
                                        uint32_t pair_base, const int32_t* layer_map,
                                        const uint8_t* cache, uint64_t slot_bytes,
                                        const uint8_t** slots, float* layer_hits, uint32_t num_experts) {
    if (!num_experts || num_experts > 512 || !top_k || (slots && (!layer_map || !cache || !slot_bytes))) {
        err = "invalid all-VRAM MoE routing arguments";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t blocks = (pairs + 255u) >> 8;
    const size_t row_bytes = num_experts * sizeof(uint32_t);
    const uint32_t threads = (num_experts + 31u) & ~31u;  // Full warps for the prefix scan.
    if (blocks) moe_route_hist_kernel<<<blocks, 256, row_bytes, cs>>>(ids, pairs, scratch, num_experts);
    moe_route_prefix_kernel<<<1, threads, 0, cs>>>(scratch, blocks, offsets, counts, layer_map, cache,
                                                  slot_bytes, slots, layer_hits, pair_base == 0, num_experts);
    if (blocks) moe_route_scatter_kernel<<<blocks, 256, 8 * row_bytes, cs>>>(
        ids, weights, pairs, top_k, pair_base, offsets, scratch, tokens, sorted_weights, num_experts);
    const cudaError_t ce = cudaGetLastError();
    if (ce == cudaSuccess) return true;
    err = std::string("all-VRAM MoE routing: ") + cudaGetErrorString(ce);
    return false;
}

bool prefill_fp4_tc_enabled() {
#if !EXTENSA_HAVE_CUDA_FP4
    return false;
#else
    if (const char* env_v = std::getenv("EXTENSA_PREFILL_FP4_TC"); env_v && env_v[0] != '\0') {
        if (std::atoi(env_v) == 0) return false;
    }
    return detail::current_device_cc() >= 120;
#endif
}

bool nvfp4_experts_batch_grouped(const uint8_t* const* unique_slots_dev,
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
                                 float up_softcap,
                                 float* fixed_acc_dev) {
    auto cs = static_cast<cudaStream_t>(stream);
    cudaError_t e = cudaSuccess;
    const bool has_softcap = (gate_softcap > 0.0f || up_softcap > 0.0f);
    const bool use_stream8 =
        (moe_stream8_enabled() && !detail::sm61_device() && x_f16_dev != nullptr &&
         num_unique > 0u && batch >= 1u && batch <= 8u &&
         (hidden_size & 127u) == 0u && (inter_size & 127u) == 0u);
    if (zero_out && !use_stream8) {
        e = cudaMemsetAsync(out_dev, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float), cs);
        if (e != cudaSuccess) {
            err = std::string("nvfp4_experts_batch_grouped memset: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (num_unique == 0 || batch == 0) return true;
    if ((hidden_size & 31u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_batch_grouped requires hidden % 32 == 0 and inter % 16 == 0";
        return false;
    }

    if (detail::sm61_device() && x_f16_dev != nullptr && (hidden_size & 15u) == 0 && (inter_size & 15u) == 0) {
        return detail::nvfp4_experts_batch_grouped_f16_sm61(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique,
            pair_tok_dev, pair_w_dev, x_dev, inter_dev, out_dev,
            batch, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off,
            down_data_off, down_scale_off, meta_off,
            cs, err, x_f16_dev, x_f16_ready, num_unique_dev,
            has_softcap, gate_softcap, up_softcap);
    }

    const bool use_sc6 = is_sc6_scale_layout(hidden_size, inter_size,
                                             gate_scale_off, up_data_off, up_scale_off,
                                             down_data_off, down_scale_off, meta_off);

    auto run_grouped = [&](auto sc6_tag) -> bool {
        constexpr bool Sc6 = decltype(sc6_tag)::value;
        if ((hidden_size & 63u) == 0 && (inter_size & 63u) == 0) {
            const dim3 grid_gu((inter_size + 31u) / 32u, num_unique);
            const dim3 grid_d((hidden_size + 63u) / 64u, num_unique);
            if (x_f16_dev != nullptr) {
                auto* inter_f16 = reinterpret_cast<uint16_t*>(inter_dev);

                // Zero-barrier Direct-FP16 Blackwell TC path (~275+ GB/s, 87% GDDR7 roof!)
                if (!x_f16_ready) {
                    const uint32_t total_x = batch * hidden_size;
                    launch_f32_to_f16_vec(x_dev, x_f16_dev, total_x, cs);
                }
                if (batch >= 64u) {
                    const uint32_t f16_z = (batch >= 256u) ? 4u : 1u;
                    const dim3 grid_gu_z(grid_gu.x, grid_gu.y, f16_z);
                    const dim3 grid_d_z(grid_d.x, grid_d.y, f16_z);
                    if (has_softcap) {
                        nvfp4_grouped_gate_up_f16_tc_n32_kernel<true, Sc6><<<grid_gu_z, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_f16_dev, inter_f16, hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                            gate_softcap, up_softcap);
                    } else {
                        nvfp4_grouped_gate_up_f16_tc_n32_kernel<false, Sc6><<<grid_gu_z, 128u, 0, cs>>>(
                            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                            x_f16_dev, inter_f16, hidden_size, inter_size,
                            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                    }
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_gate_up_f16_tc_n32 launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                    nvfp4_grouped_down_accum_f16_tc_n32_kernel<Sc6><<<grid_d_z, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                        inter_f16, out_dev, fixed_acc_dev, hidden_size, inter_size,
                        down_data_off, down_scale_off, meta_off);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) {
                        err = std::string("nvfp4_grouped_down_accum_f16_tc_n32 launch: ") + cudaGetErrorString(e);
                        return false;
                    }
                    return true;
                }
                if (use_stream8) {
                    return moe_internal::launch_grouped_stream8<Sc6>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                        x_f16_dev, inter_f16, out_dev, batch, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off,
                        down_data_off, down_scale_off, meta_off, num_unique_dev,
                        has_softcap, zero_out, gate_softcap, up_softcap, cs, err);
                }
                return moe_internal::launch_grouped_f16_tc<Sc6>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                    x_f16_dev, inter_f16, out_dev, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off,
                    down_data_off, down_scale_off, meta_off, num_unique_dev,
                    has_softcap, gate_softcap, up_softcap, cs, err);
            }
            return moe_internal::launch_grouped_tc_fallback<Sc6>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
                x_dev, inter_dev, out_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off,
                down_data_off, down_scale_off, meta_off,
                has_softcap, gate_softcap, up_softcap, cs, err);
        }
        return moe_internal::launch_grouped_scalar_fallback<Sc6>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, num_unique, pair_tok_dev, pair_w_dev,
            x_dev, inter_dev, out_dev, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off,
            down_data_off, down_scale_off, meta_off,
            has_softcap, gate_softcap, up_softcap, cs, err);
    };
    return use_sc6 ? run_grouped(std::true_type{}) : run_grouped(std::false_type{});
}

}  // namespace extensa::ops
