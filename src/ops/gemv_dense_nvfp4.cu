#include "gemv_common.cuh"

namespace extensa::ops {
using namespace detail;

namespace {

// =============================================================================
// Phase 14A: Fused Blackwell NVFP4 Shared Expert (Gate + Up + SwiGLU + Gate-Scalar + x->FP16 + Down)
// =============================================================================
// Kernel 1:
//   - Blocks 0..n_gu_blocks-1 (256 threads = 8 warps):
//       Warps 0..3 compute 4-way Split-K NVFP4 gate_w @ x_f32;
//       Warps 4..7 compute 4-way Split-K NVFP4 up_w   @ x_f32;
//       Uses native Blackwell cvt.rn.f16x2.e2m1x2 + coalesced 16B scale prefetch + zero barriers in K-loop;
//       Fuses SwiGLU -> inter_f16 [batch, inter_size].
//   - Tail block n_gu_blocks:
//       Computes shared_expert_gate [1, hidden_size] BF16 dot x_f32 [batch, hidden_size] -> gate_scalar[batch]
//       AND simultaneously writes x_f16_out [batch, hidden_size] (if non-null) for zero-launch-cost MoE reuse!
// Decode 1x32-bit NVFP4 word (8 E2M1 weights -> 4 packed FP16x2 registers) using native sm_100+ hardware cvt.
__device__ __forceinline__ void dense_f16x2_from_e2m1x4(uint32_t w, uint32_t (&o)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && EXTENSA_HAVE_CUDA_FP4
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

template <bool TwoN, bool PdlV2, bool XF16In>
__device__ __forceinline__ void dense_nvfp4_mma_chunk128(
    float (&d0)[4], float (&d1)[4],
    const uint4& q0, uint16_t s0_pair,
    const uint4& q1, uint16_t s1_pair,
    const float* x0_f32, const float* x1_f32,
    const uint16_t* x0_f16, const uint16_t* x1_f16) {
    const __half2 s0_h2 = __half2(fp8x2_e4m3_to_halfraw2(s0_pair));
    const __half2 s1_h2 = __half2(fp8x2_e4m3_to_halfraw2(s1_pair));
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
    auto cl = [](float v) -> float { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
    auto load_x8_f16 = [&](const float* pf32, const uint16_t* pf16, uint32_t w_idx) -> uint4 {
        if constexpr (XF16In) {
            if (pf16 == nullptr) return make_uint4(0u, 0u, 0u, 0u);
            return PdlV2 ? ld_coherent_u4(pf16 + w_idx * 8u)
                         : *reinterpret_cast<const uint4*>(pf16 + w_idx * 8u);
        } else {
            if (pf32 == nullptr) return make_uint4(0u, 0u, 0u, 0u);
            const float* p = pf32 + w_idx * 8u;
            const float4 f0 = PdlV2 ? ld_coherent_f4(p) : *reinterpret_cast<const float4*>(p);
            const float4 f1 = PdlV2 ? ld_coherent_f4(p + 4u) : *reinterpret_cast<const float4*>(p + 4u);
            const __half2 h0 = __floats2half2_rn(cl(f0.x), cl(f0.y));
            const __half2 h1 = __floats2half2_rn(cl(f0.z), cl(f0.w));
            const __half2 h2 = __floats2half2_rn(cl(f1.x), cl(f1.y));
            const __half2 h3 = __floats2half2_rn(cl(f1.z), cl(f1.w));
            return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                              *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        }
    };
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        dense_f16x2_from_e2m1x4(w0[w], a);
        dense_f16x2_from_e2m1x4(w1[w], b);
        const __half2 sc0 = (w < 2) ? __low2half2(s0_h2) : __high2half2(s0_h2);
        const __half2 sc1 = (w < 2) ? __low2half2(s1_h2) : __high2half2(s1_h2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 ca = __hmul2(*reinterpret_cast<const __half2*>(&a[k]), sc0);
            const __half2 cb = __hmul2(*reinterpret_cast<const __half2*>(&b[k]), sc1);
            a[k] = *reinterpret_cast<const uint32_t*>(&ca);
            b[k] = *reinterpret_cast<const uint32_t*>(&cb);
        }
        const uint4 xv = load_x8_f16(x0_f32, x0_f16, static_cast<uint32_t>(w));
        mma_m16n8k16_f16(d0, a[0], b[0], a[1], b[1], xv.x, xv.y);
        mma_m16n8k16_f16(d0, a[2], b[2], a[3], b[3], xv.z, xv.w);
        if constexpr (TwoN) {
            const uint4 yv = load_x8_f16(x1_f32, x1_f16, static_cast<uint32_t>(w));
            mma_m16n8k16_f16(d1, a[0], b[0], a[1], b[1], yv.x, yv.y);
            mma_m16n8k16_f16(d1, a[2], b[2], a[3], b[3], yv.z, yv.w);
        }
    }
}

template <bool TwoN, bool PdlV2, bool XF16Ready>
__global__ void __launch_bounds__(256)
shared_gate_up_swiglu_gate_nvfp4_tc_kernel(const uint8_t* __restrict__ gate_w,
                                           const uint8_t* __restrict__ gate_gs,
                                           const float* __restrict__ gate_rs,
                                           const uint8_t* __restrict__ up_w,
                                           const uint8_t* __restrict__ up_gs,
                                           const float* __restrict__ up_rs,
                                           const uint16_t* __restrict__ exp_gate_bf16,
                                           const float* __restrict__ x_f32,
                                           uint16_t* __restrict__ x_f16_out,
                                           uint16_t* __restrict__ inter_f16,
                                           float* __restrict__ gate_scalar,
                                           uint32_t batch,
                                           uint32_t inter_size,
                                           uint32_t hidden_size,
                                           uint32_t n_gu_blocks) {
    constexpr uint32_t kMaxB = TwoN ? 16u : 8u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x == n_gu_blocks) {
        const bool do_gate = (exp_gate_bf16 != nullptr && gate_scalar != nullptr);
        if constexpr (PdlV2) ::extensa::pdl_wait();
        const float* x_coh = PdlV2 ? pdl_coherent(x_f32) : x_f32;
        float acc[kMaxB];
#pragma unroll
        for (uint32_t b = 0u; b < kMaxB; ++b) acc[b] = 0.0f;

        for (uint32_t k = tid * 4u; k < hidden_size; k += 256u * 4u) {
            float2 w01 = make_float2(0.0f, 0.0f);
            float2 w23 = make_float2(0.0f, 0.0f);
            if (do_gate) {
                const uint2 wb = *reinterpret_cast<const uint2*>(exp_gate_bf16 + k);
                w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
                w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
            }
#pragma unroll
            for (uint32_t b = 0u; b < kMaxB; ++b) {
                if (b < batch) {
                    const float* xp = x_coh + static_cast<size_t>(b) * hidden_size + k;
                    const float4 xv = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
                    if constexpr (!XF16Ready) {
                        if (x_f16_out != nullptr) {
                            const __half2 h01 = __floats2half2_rn(
                                fminf(fmaxf(xv.x, -65504.0f), 65504.0f),
                                fminf(fmaxf(xv.y, -65504.0f), 65504.0f));
                            const __half2 h23 = __floats2half2_rn(
                                fminf(fmaxf(xv.z, -65504.0f), 65504.0f),
                                fminf(fmaxf(xv.w, -65504.0f), 65504.0f));
                            *reinterpret_cast<uint2*>(x_f16_out + static_cast<size_t>(b) * hidden_size + k) = make_uint2(
                                *reinterpret_cast<const uint32_t*>(&h01),
                                *reinterpret_cast<const uint32_t*>(&h23));
                        }
                    }
                    if (do_gate) {
                        acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                    }
                }
            }
        }
        if (do_gate) {
            __shared__ float s_g[kMaxB][8];
#pragma unroll
            for (uint32_t b = 0u; b < kMaxB; ++b) {
                if (b < batch) {
                    const float ws = warp_sum(acc[b]);
                    if (lane == 0u) s_g[b][warp] = ws;
                }
            }
            __syncthreads();
            if (tid < batch) {
                float sum = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) sum += s_g[tid][w];
                gate_scalar[tid] = sum;
            }
        }
        ::extensa::pdl_trigger();
        return;
    }

    const bool is_up = (warp >= 4u);
    const uint32_t sw = warp & 3u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_bytes = hidden_size >> 1;
    const uint8_t* w_base = is_up ? up_w : gate_w;
    const uint8_t* s_base = is_up ? up_gs : gate_gs;
    const uint8_t* w_r0 = w_base + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_base + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = s_base + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = s_base + static_cast<size_t>(r1_s) * num_groups;

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const bool use_u4 = ((hidden_size & 127u) == 0u);
    const uint32_t n_kchunks = hidden_size >> 7;
    uint4 pre_q0 = make_uint4(0u, 0u, 0u, 0u), pre_q1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t pre_s0 = 0u, pre_s1 = 0u;
    if constexpr (PdlV2) {
        if (use_u4 && sw < n_kchunks) {
            const uint32_t blk32 = (sw << 2) + c;
            pre_q0 = *reinterpret_cast<const uint4*>(w_r0 + (static_cast<size_t>(blk32) << 4));
            pre_q1 = *reinterpret_cast<const uint4*>(w_r1 + (static_cast<size_t>(blk32) << 4));
            pre_s0 = *reinterpret_cast<const uint16_t*>(s_r0 + (static_cast<size_t>(blk32) << 1));
            pre_s1 = *reinterpret_cast<const uint16_t*>(s_r1 + (static_cast<size_t>(blk32) << 1));
        }
        ::extensa::pdl_wait();
    }
    const float* x_coh = PdlV2 ? pdl_coherent(x_f32) : x_f32;
    const uint16_t* xf16_coh = (XF16Ready && x_f16_out != nullptr) ? (PdlV2 ? pdl_coherent(x_f16_out) : x_f16_out) : nullptr;

    if (use_u4) {
        const float* x0_row = (!XF16Ready && g < batch) ? (x_coh + static_cast<size_t>(g) * hidden_size) : nullptr;
        const float* x1_row = (!XF16Ready && TwoN && (g + 8u < batch)) ? (x_coh + static_cast<size_t>(g + 8u) * hidden_size) : nullptr;
        const uint16_t* xf0_row = (XF16Ready && g < batch) ? (xf16_coh + static_cast<size_t>(g) * hidden_size) : nullptr;
        const uint16_t* xf1_row = (XF16Ready && TwoN && (g + 8u < batch)) ? (xf16_coh + static_cast<size_t>(g + 8u) * hidden_size) : nullptr;
        for (uint32_t kc = sw; kc < n_kchunks; kc += 4u) {
            const uint32_t blk32 = (kc << 2) + c;
            const bool use_pre = (PdlV2 && kc == sw);
            const uint4 q0 = use_pre ? pre_q0 : *reinterpret_cast<const uint4*>(w_r0 + (static_cast<size_t>(blk32) << 4));
            const uint4 q1 = use_pre ? pre_q1 : *reinterpret_cast<const uint4*>(w_r1 + (static_cast<size_t>(blk32) << 4));
            const uint16_t s0_pair = use_pre ? pre_s0 : *reinterpret_cast<const uint16_t*>(s_r0 + (static_cast<size_t>(blk32) << 1));
            const uint16_t s1_pair = use_pre ? pre_s1 : *reinterpret_cast<const uint16_t*>(s_r1 + (static_cast<size_t>(blk32) << 1));
            const size_t k_off = static_cast<size_t>(blk32) << 5;
            dense_nvfp4_mma_chunk128<TwoN, PdlV2, XF16Ready>(
                d0, d1, q0, s0_pair, q1, s1_pair,
                x0_row ? (x0_row + k_off) : nullptr,
                x1_row ? (x1_row + k_off) : nullptr,
                xf0_row ? (xf0_row + k_off) : nullptr,
                xf1_row ? (xf1_row + k_off) : nullptr);
        }
    } else {
        auto run_k64 = [&](uint32_t k0, uint32_t s0_word, uint32_t s1_word) {
            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = *(reinterpret_cast<const uint2*>(w_r0) + grp);
            const uint2 u1 = *(reinterpret_cast<const uint2*>(w_r1) + grp);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (g < batch) {
                if constexpr (PdlV2) load_x_f16_16_clamped_coherent(x_coh + static_cast<size_t>(g) * hidden_size + k0 + c * 16u, xv0, xv1);
                else                 load_x_f16_16_clamped(x_coh + static_cast<size_t>(g) * hidden_size + k0 + c * 16u, xv0, xv1);
            }
            uint4 yv0 = make_uint4(0, 0, 0, 0), yv1 = make_uint4(0, 0, 0, 0);
            if constexpr (TwoN) {
                if (g + 8u < batch) {
                    if constexpr (PdlV2) load_x_f16_16_clamped_coherent(x_coh + static_cast<size_t>(g + 8u) * hidden_size + k0 + c * 16u, yv0, yv1);
                    else                 load_x_f16_16_clamped(x_coh + static_cast<size_t>(g + 8u) * hidden_size + k0 + c * 16u, yv0, yv1);
                }
            }
            {
                const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
                const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
                const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
                const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
                mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv0.x, xv0.y);
                if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv0.x, yv0.y);
            }
            {
                const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
                const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
                const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
                const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
                mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv0.z, xv0.w);
                if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv0.z, yv0.w);
            }
            {
                const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
                const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
                const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
                const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
                mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv1.x, xv1.y);
                if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv1.x, yv1.y);
            }
            {
                const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
                const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
                const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
                const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);
                mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv1.z, xv1.w);
                if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv1.z, yv1.w);
            }
        };
        for (uint32_t k0 = sw * 64u; k0 < hidden_size; k0 += 256u) {
            const uint32_t s0_word = *reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4));
            const uint32_t s1_word = *reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4));
            run_k64(k0, s0_word, s1_word);
        }
    }

    if constexpr (PdlV2) ::extensa::pdl_trigger();

    __shared__ float s_red[8][16][kMaxB];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d0[0];
    s_red[warp][g][col1] = d0[1];
    s_red[warp][g + 8u][col0] = d0[2];
    s_red[warp][g + 8u][col1] = d0[3];
    if constexpr (TwoN) {
        s_red[warp][g][col0 + 8u] = d1[0];
        s_red[warp][g][col1 + 8u] = d1[1];
        s_red[warp][g + 8u][col0 + 8u] = d1[2];
        s_red[warp][g + 8u][col1 + 8u] = d1[3];
    }
    __syncthreads();

    if (warp == 0u || (TwoN && warp == 1u)) {
        const uint32_t b_off = (TwoN && warp == 1u) ? 8u : 0u;
        const uint32_t c0 = b_off + col0;
        const uint32_t c1 = b_off + col1;
        auto swiglu_f16 = [](float gv, float uv) -> uint16_t {
            return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
        };
        if (r0_ok) {
            const float gsc = gate_rs[r0], usc = up_rs[r0];
            if (c0 < batch) {
                const float gv = ((s_red[0][g][c0] + s_red[1][g][c0]) + (s_red[2][g][c0] + s_red[3][g][c0])) * gsc;
                const float uv = ((s_red[4][g][c0] + s_red[5][g][c0]) + (s_red[6][g][c0] + s_red[7][g][c0])) * usc;
                inter_f16[static_cast<size_t>(c0) * inter_size + r0] = swiglu_f16(gv, uv);
            }
            if (c1 < batch) {
                const float gv = ((s_red[0][g][c1] + s_red[1][g][c1]) + (s_red[2][g][c1] + s_red[3][g][c1])) * gsc;
                const float uv = ((s_red[4][g][c1] + s_red[5][g][c1]) + (s_red[6][g][c1] + s_red[7][g][c1])) * usc;
                inter_f16[static_cast<size_t>(c1) * inter_size + r0] = swiglu_f16(gv, uv);
            }
        }
        if (r1_ok) {
            const float gsc = gate_rs[r1], usc = up_rs[r1];
            if (c0 < batch) {
                const float gv = ((s_red[0][g + 8u][c0] + s_red[1][g + 8u][c0]) + (s_red[2][g + 8u][c0] + s_red[3][g + 8u][c0])) * gsc;
                const float uv = ((s_red[4][g + 8u][c0] + s_red[5][g + 8u][c0]) + (s_red[6][g + 8u][c0] + s_red[7][g + 8u][c0])) * usc;
                inter_f16[static_cast<size_t>(c0) * inter_size + r1] = swiglu_f16(gv, uv);
            }
            if (c1 < batch) {
                const float gv = ((s_red[0][g + 8u][c1] + s_red[1][g + 8u][c1]) + (s_red[2][g + 8u][c1] + s_red[3][g + 8u][c1])) * gsc;
                const float uv = ((s_red[4][g + 8u][c1] + s_red[5][g + 8u][c1]) + (s_red[6][g + 8u][c1] + s_red[7][g + 8u][c1])) * usc;
                inter_f16[static_cast<size_t>(c1) * inter_size + r1] = swiglu_f16(gv, uv);
            }
        }
    }
    if constexpr (!PdlV2) ::extensa::pdl_trigger();
}

// Kernel 2: 4-way Split-K NVFP4 down_proj reading FP16 activations directly from L1/L2,
// upgraded to 16B uint4 + L1::no_allocate.L2::evict_first, PDL weight-preload-before-wait,
// coherent activation loads, and pdl_trigger() for downstream stream8 MoE!
template <bool TwoN, bool ApplyGate, bool PdlV2>
__global__ void __launch_bounds__(128)
shared_down_nvfp4_f16in_tc_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ w_gs,
                                  const float* __restrict__ w_rs,
                                  const uint16_t* __restrict__ x_f16,
                                  const float* __restrict__ gate_scalar,
                                  float* __restrict__ y,
                                  uint32_t batch,
                                  uint32_t rows,
                                  uint32_t cols) {
    constexpr uint32_t kMaxB = TwoN ? 16u : 8u;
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
    const uint8_t* s_r0 = w_gs + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = w_gs + static_cast<size_t>(r1_s) * num_groups;

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // PDL weight-preload-before-wait: issue first K=128 NVFP4 uint4 weight loads BEFORE pdl_wait()!
    const bool use_u4 = ((cols & 127u) == 0u);
    const uint32_t n_kchunks = cols >> 7;
    uint4 pre_q0 = make_uint4(0u, 0u, 0u, 0u), pre_q1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t pre_s0 = 0u, pre_s1 = 0u;
    if constexpr (PdlV2) {
        if (use_u4 && warp < n_kchunks) {
            const uint32_t blk32 = (warp << 2) + c;
            pre_q0 = *reinterpret_cast<const uint4*>(w_r0 + (static_cast<size_t>(blk32) << 4));
            pre_q1 = *reinterpret_cast<const uint4*>(w_r1 + (static_cast<size_t>(blk32) << 4));
            pre_s0 = *reinterpret_cast<const uint16_t*>(s_r0 + (static_cast<size_t>(blk32) << 1));
            pre_s1 = *reinterpret_cast<const uint16_t*>(s_r1 + (static_cast<size_t>(blk32) << 1));
        }
    }
    ::extensa::pdl_wait();

    const uint16_t* xf16_coh = PdlV2 ? pdl_coherent(x_f16) : x_f16;
    const float* gate_coh = PdlV2 ? pdl_coherent(gate_scalar) : gate_scalar;
    const uint16_t* x_g0 = (g < batch) ? (xf16_coh + static_cast<size_t>(g) * cols) : nullptr;
    const uint16_t* x_g1 = (TwoN && (g + 8u < batch)) ? (xf16_coh + static_cast<size_t>(g + 8u) * cols) : nullptr;

    if (use_u4) {
        for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
            const uint32_t blk32 = (kc << 2) + c;
            const bool use_pre = (PdlV2 && kc == warp);
            const uint4 q0 = use_pre ? pre_q0 : *reinterpret_cast<const uint4*>(w_r0 + (static_cast<size_t>(blk32) << 4));
            const uint4 q1 = use_pre ? pre_q1 : *reinterpret_cast<const uint4*>(w_r1 + (static_cast<size_t>(blk32) << 4));
            const uint16_t s0_pair = use_pre ? pre_s0 : *reinterpret_cast<const uint16_t*>(s_r0 + (static_cast<size_t>(blk32) << 1));
            const uint16_t s1_pair = use_pre ? pre_s1 : *reinterpret_cast<const uint16_t*>(s_r1 + (static_cast<size_t>(blk32) << 1));
            const size_t k_off = static_cast<size_t>(blk32) << 5;
            dense_nvfp4_mma_chunk128<TwoN, PdlV2, true>(
                d0, d1, q0, s0_pair, q1, s1_pair,
                nullptr, nullptr,
                x_g0 ? (x_g0 + k_off) : nullptr,
                x_g1 ? (x_g1 + k_off) : nullptr);
        }
    } else {
        auto run_k64 = [&](uint32_t k0, uint32_t s0_word, uint32_t s1_word) {
            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = *(reinterpret_cast<const uint2*>(w_r0) + grp);
            const uint2 u1 = *(reinterpret_cast<const uint2*>(w_r1) + grp);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (x_g0 != nullptr) {
                const uint16_t* xp = x_g0 + k0 + c * 16u;
                xv0 = PdlV2 ? ld_coherent_u4(xp) : reinterpret_cast<const uint4*>(xp)[0];
                xv1 = PdlV2 ? ld_coherent_u4(xp + 8u) : reinterpret_cast<const uint4*>(xp)[1];
            }
            uint4 yv0 = make_uint4(0, 0, 0, 0), yv1 = make_uint4(0, 0, 0, 0);
            if constexpr (TwoN) {
                if (x_g1 != nullptr) {
                    const uint16_t* yp = x_g1 + k0 + c * 16u;
                    yv0 = PdlV2 ? ld_coherent_u4(yp) : reinterpret_cast<const uint4*>(yp)[0];
                    yv1 = PdlV2 ? ld_coherent_u4(yp + 8u) : reinterpret_cast<const uint4*>(yp)[1];
                }
            }
            {
                const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
                const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
                const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
                const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
                mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv0.x, xv0.y);
                if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv0.x, yv0.y);
            }
            {
                const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
                const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
                const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
                const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
                mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv0.z, xv0.w);
                if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv0.z, yv0.w);
            }
            {
                const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
                const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
                const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
                const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
                mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv1.x, xv1.y);
                if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv1.x, yv1.y);
            }
            {
                const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
                const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
                const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
                const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);
                mma_m16n8k16_f16(d0, a0, a1, a2, a3, xv1.z, xv1.w);
                if constexpr (TwoN) mma_m16n8k16_f16(d1, a0, a1, a2, a3, yv1.z, yv1.w);
            }
        };
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            const uint32_t s0_word = *reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4));
            const uint32_t s1_word = *reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4));
            run_k64(k0, s0_word, s1_word);
        }
    }

    if constexpr (PdlV2) ::extensa::pdl_trigger();

    __shared__ float s_red[4][16][kMaxB];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d0[0];
    s_red[warp][g][col1] = d0[1];
    s_red[warp][g + 8u][col0] = d0[2];
    s_red[warp][g + 8u][col1] = d0[3];
    if constexpr (TwoN) {
        s_red[warp][g][col0 + 8u] = d1[0];
        s_red[warp][g][col1 + 8u] = d1[1];
        s_red[warp][g + 8u][col0 + 8u] = d1[2];
        s_red[warp][g + 8u][col1 + 8u] = d1[3];
    }
    __syncthreads();

    if (warp == 0u || (TwoN && warp == 1u)) {
        const uint32_t b_off = (TwoN && warp == 1u) ? 8u : 0u;
        const uint32_t c0 = b_off + col0;
        const uint32_t c1 = b_off + col1;
        float g0 = 1.0f, g1 = 1.0f;
        if constexpr (ApplyGate) {
            if (c0 < batch) {
                const float gs0 = PdlV2 ? ld_coherent_f32(&gate_coh[c0]) : gate_coh[c0];
                g0 = 1.0f / (1.0f + expf(-gs0));
            }
            if (c1 < batch) {
                const float gs1 = PdlV2 ? ld_coherent_f32(&gate_coh[c1]) : gate_coh[c1];
                g1 = 1.0f / (1.0f + expf(-gs1));
            }
        }
        if (r0_ok) {
            const float rsc0 = w_rs[r0];
            if (c0 < batch) {
                const float v = ((s_red[0][g][c0] + s_red[1][g][c0]) + (s_red[2][g][c0] + s_red[3][g][c0])) * rsc0;
                y[static_cast<size_t>(c0) * rows + r0] = ApplyGate ? (v * g0) : v;
            }
            if (c1 < batch) {
                const float v = ((s_red[0][g][c1] + s_red[1][g][c1]) + (s_red[2][g][c1] + s_red[3][g][c1])) * rsc0;
                y[static_cast<size_t>(c1) * rows + r0] = ApplyGate ? (v * g1) : v;
            }
        }
        if (r1_ok) {
            const float rsc1 = w_rs[r1];
            if (c0 < batch) {
                const float v = ((s_red[0][g + 8u][c0] + s_red[1][g + 8u][c0]) + (s_red[2][g + 8u][c0] + s_red[3][g + 8u][c0])) * rsc1;
                y[static_cast<size_t>(c0) * rows + r1] = ApplyGate ? (v * g0) : v;
            }
            if (c1 < batch) {
                const float v = ((s_red[0][g + 8u][c1] + s_red[1][g + 8u][c1]) + (s_red[2][g + 8u][c1] + s_red[3][g + 8u][c1])) * rsc1;
                y[static_cast<size_t>(c1) * rows + r1] = ApplyGate ? (v * g1) : v;
            }
        }
    }
    if constexpr (!PdlV2) ::extensa::pdl_trigger();
}

// =============================================================================
// Phase 14A / Wave 3D: Blackwell PDL v2 4-way Split-K NVFP4 hc.down (128B LDG.128 + 2-stage reg pipeline)
//                      + 128-CTA wave-aligned NVFP4 hc.up + silu + mix + fused mixed_f16
// =============================================================================
// Exact drop-in partial[4, B, 256] contract with hc_down_splitk_q6_tc_kernel / hc_up_silu_mix_4sk_fp8_tc_kernel!
template <bool PdlV2>
__global__ void __launch_bounds__(128)
hc_down_splitk_nvfp4_tc_kernel(const uint8_t* __restrict__ w_data,
                               const uint8_t* __restrict__ w_gs,
                               const float* __restrict__ r_scales,
                               const float* __restrict__ xn,
                               float* __restrict__ partial,
                               uint32_t batch,
                               const uint16_t* __restrict__ block_inject_bf16,
                               float* __restrict__ inject_out) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kRowBytes = kCols >> 1;    // 4096 B
    constexpr uint32_t kNumGroups = kCols >> 4;   // 512 groups
    constexpr uint32_t kSlice = 2048u;            // 8192 / 4

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Fused tail blocks 64..67 compute block_inject [4, 8192] BF16 dot xn [B, 8192]
    if (blockIdx.x >= 64u) {
        const uint32_t r = blockIdx.x - 64u;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        uint2 pre_wb = make_uint2(0u, 0u);
        if constexpr (PdlV2) {
            pre_wb = *reinterpret_cast<const uint2*>(wr + tid * 4u);
            ::extensa::pdl_wait();
        }
        const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = (PdlV2 && k == tid * 4u) ? pre_wb : *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (b < batch) {
                    const float* xp = xn_coh + static_cast<size_t>(b) * kCols + k;
                    const float4 xv = PdlV2 ? ld_coherent_f4(xp) : *reinterpret_cast<const float4*>(xp);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        if constexpr (PdlV2) ::extensa::pdl_trigger();
        __shared__ float s_inj[8][4];
#pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0u) s_inj[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = (blockIdx.x & 15u) * 16u;
    const uint32_t sk = blockIdx.x >> 4;  // 0..3
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;

    const uint4* w_r0 = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(r0) * kRowBytes);
    const uint4* w_r1 = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(r1) * kRowBytes);
    const uint32_t k_warp_base = sk * kSlice + warp * 512u;

    // 1 single coalesced LDG.64 loads ALL 32 group scales for this warp's 512 cols (32B sector across c=0..3).
    // Preload scales + step 0 weights BEFORE pdl_wait() so GDDR7 latency overlaps predecessor epilogue!
    const uint2 s0_all = reinterpret_cast<const uint2*>(w_gs + static_cast<size_t>(r0) * kNumGroups + (k_warp_base >> 4))[c];
    const uint2 s1_all = reinterpret_cast<const uint2*>(w_gs + static_cast<size_t>(r1) * kNumGroups + (k_warp_base >> 4))[c];
    const uint32_t u4_base = k_warp_base >> 5;  // 1 uint4 = 16 B = 32 NVFP4 weights
    uint4 q0_cur = w_r0[u4_base + c];
    uint4 q1_cur = w_r1[u4_base + c];

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dummy_d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        uint4 q0_nxt = q0_cur, q1_nxt = q1_cur;
        if (step + 1u < 4u) {
            q0_nxt = w_r0[u4_base + (step + 1u) * 4u + c];
            q1_nxt = w_r1[u4_base + (step + 1u) * 4u + c];
        }

        const uint32_t src_lane = (g << 2) | step;
        const uint32_t s0_x = __shfl_sync(0xffffffffu, s0_all.x, src_lane);
        const uint32_t s0_y = __shfl_sync(0xffffffffu, s0_all.y, src_lane);
        const uint32_t s1_x = __shfl_sync(0xffffffffu, s1_all.x, src_lane);
        const uint32_t s1_y = __shfl_sync(0xffffffffu, s1_all.y, src_lane);
        const uint32_t s0_w = (c & 2u) ? s0_y : s0_x;
        const uint32_t s1_w = (c & 2u) ? s1_y : s1_x;
        const uint16_t s0_pair = static_cast<uint16_t>((c & 1u) ? (s0_w >> 16) : (s0_w & 0xFFFFu));
        const uint16_t s1_pair = static_cast<uint16_t>((c & 1u) ? (s1_w >> 16) : (s1_w & 0xFFFFu));

        const uint32_t k0 = k_warp_base + step * 128u + c * 32u;
        const float* x0_ptr = (g < batch) ? (xn_coh + static_cast<size_t>(g) * kCols + k0) : nullptr;
        dense_nvfp4_mma_chunk128<false, PdlV2, false>(
            d, dummy_d1, q0_cur, s0_pair, q1_cur, s1_pair, x0_ptr, nullptr, nullptr, nullptr);

        q0_cur = q0_nxt;
        q1_cur = q1_nxt;
    }

    if constexpr (PdlV2) ::extensa::pdl_trigger();

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
        const float sc0 = r_scales[r0];
        const float sc1 = r_scales[r1];
        const size_t sk_base = static_cast<size_t>(sk) * batch * kRows;
        if (col0 < batch) {
            partial[sk_base + static_cast<size_t>(col0) * kRows + r0] =
                (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            partial[sk_base + static_cast<size_t>(col0) * kRows + r1] =
                (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
        }
        if (col1 < batch) {
            partial[sk_base + static_cast<size_t>(col1) * kRows + r0] =
                (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
            partial[sk_base + static_cast<size_t>(col1) * kRows + r1] =
                (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
}

// 64-CTA 2-tile NVFP4 hc.up + silu(x/4) + pre_gated_mix + fused mixed_f16:
// - 2-stage register tile pipeline: tile 0 preloaded BEFORE pdl_wait() & s_lo reduce; tile 1 preloaded BEFORE tile 0 MMAs!
// - Vectorized float4 (LDG.128) + STS.64 s_lo Split-K reduction (4 iters/thread, 2x less L2 traffic than 128-CTA)!
// - Native Blackwell cvt.rn.f16x2.e2m1x2 + fast __expf SFU + bank-conflict-free s_mix[4][16][9] + early pdl_trigger!
template <bool PdlV2>
__global__ void __launch_bounds__(128)
hc_up_silu_mix_4sk_nvfp4_tc_kernel(const uint8_t* __restrict__ up_data,
                                   const uint8_t* __restrict__ up_gs,
                                   const float* __restrict__ up_rscales,
                                   const float* __restrict__ partial,
                                   const float* __restrict__ xn,
                                   float* __restrict__ mixed,
                                   uint16_t* __restrict__ mixed_f16,
                                   uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kRowBytes = kLo >> 1;    // 128 B = 8 uint4
    constexpr uint32_t kNumGroups = kLo >> 4;   // 16 groups
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 = HC stream c
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    struct HcUpNvfp4Tile {
        uint4 q0_0, q1_0, q0_1, q1_1;
        uint32_t s0, s1;
    };
    const auto load_tile = [&](uint32_t tile, HcUpNvfp4Tile& st) {
        const uint32_t d_tile = (blockIdx.x * 2u + tile) * 16u;
        const uint32_t r0 = warp * kHidden + d_tile + g;
        const uint32_t r1 = r0 + 8u;
        const uint4* w_r0 = reinterpret_cast<const uint4*>(up_data + static_cast<size_t>(r0) * kRowBytes);
        const uint4* w_r1 = reinterpret_cast<const uint4*>(up_data + static_cast<size_t>(r1) * kRowBytes);
        st.q0_0 = w_r0[c];
        st.q1_0 = w_r1[c];
        st.q0_1 = w_r0[4u + c];
        st.q1_1 = w_r1[4u + c];
        st.s0 = reinterpret_cast<const uint32_t*>(up_gs + static_cast<size_t>(r0) * kNumGroups)[c];
        st.s1 = reinterpret_cast<const uint32_t*>(up_gs + static_cast<size_t>(r1) * kNumGroups)[c];
    };

    // Issue tile 0's static NVFP4 weight + scale loads BEFORE pdl_wait() & s_lo reduce!
    HcUpNvfp4Tile cur;
    load_tile(0u, cur);

    if constexpr (PdlV2) ::extensa::pdl_wait();
    const float* partial_coh = PdlV2 ? pdl_coherent(partial) : partial;
    const float* xn_coh = PdlV2 ? pdl_coherent(xn) : xn;

    // 1. Vectorized float4 (LDG.128) + STS.64 Split-K reduce + silu(x/4) -> FP16 ONCE per CTA.
    alignas(16) __shared__ uint16_t s_lo[8][264];
    auto silu_clamped = [](float sum) -> float {
        const float v = sum * 0.25f;
        const float y = v / (1.0f + __expf(-v));
        return fminf(fmaxf(y, -65504.0f), 65504.0f);
    };
#pragma unroll
    for (uint32_t idx = tid; idx < 8u * (kLo >> 2); idx += 128u) {
        const uint32_t b = idx >> 6;
        const uint32_t k4 = (idx & 63u) << 2;
        if (b < batch) {
            const float* p0p = &partial_coh[(static_cast<size_t>(0) * batch + b) * kLo + k4];
            const float* p1p = &partial_coh[(static_cast<size_t>(1) * batch + b) * kLo + k4];
            const float* p2p = &partial_coh[(static_cast<size_t>(2) * batch + b) * kLo + k4];
            const float* p3p = &partial_coh[(static_cast<size_t>(3) * batch + b) * kLo + k4];
            const float4 p0 = PdlV2 ? ld_coherent_f4(p0p) : *reinterpret_cast<const float4*>(p0p);
            const float4 p1 = PdlV2 ? ld_coherent_f4(p1p) : *reinterpret_cast<const float4*>(p1p);
            const float4 p2 = PdlV2 ? ld_coherent_f4(p2p) : *reinterpret_cast<const float4*>(p2p);
            const float4 p3 = PdlV2 ? ld_coherent_f4(p3p) : *reinterpret_cast<const float4*>(p3p);
            const __half2 h01 = __floats2half2_rn(silu_clamped(p0.x + p1.x + p2.x + p3.x),
                                                  silu_clamped(p0.y + p1.y + p2.y + p3.y));
            const __half2 h23 = __floats2half2_rn(silu_clamped(p0.z + p1.z + p2.z + p3.z),
                                                  silu_clamped(p0.w + p1.w + p2.w + p3.w));
            *reinterpret_cast<uint2*>(&s_lo[b][k4]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        } else {
            *reinterpret_cast<uint2*>(&s_lo[b][k4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    __shared__ float s_mix[4][16][9];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };

#pragma unroll
    for (uint32_t tile = 0u; tile < 2u; ++tile) {
        const uint32_t d_tile = (blockIdx.x * 2u + tile) * 16u;
        const uint32_t d0 = d_tile + g;
        const uint32_t d1 = d_tile + g + 8u;
        const uint32_t r0 = warp * kHidden + d0;
        const uint32_t r1 = warp * kHidden + d1;

        HcUpNvfp4Tile nxt = cur;
        if (tile == 0u) load_tile(1u, nxt);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dummy_d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        // Chunk 0 (k = 0..127)
        {
            const uint32_t src_lane = (g << 2) | (c >> 1);
            const uint32_t s0_w = __shfl_sync(0xffffffffu, cur.s0, src_lane);
            const uint32_t s1_w = __shfl_sync(0xffffffffu, cur.s1, src_lane);
            const uint16_t s0_pair = static_cast<uint16_t>((c & 1u) ? (s0_w >> 16) : (s0_w & 0xFFFFu));
            const uint16_t s1_pair = static_cast<uint16_t>((c & 1u) ? (s1_w >> 16) : (s1_w & 0xFFFFu));
            dense_nvfp4_mma_chunk128<false, false, true>(
                d, dummy_d1, cur.q0_0, s0_pair, cur.q1_0, s1_pair, nullptr, nullptr, &s_lo[g][c * 32u], nullptr);
        }
        // Chunk 1 (k = 128..255)
        {
            const uint32_t src_lane = (g << 2) | 2u | (c >> 1);
            const uint32_t s0_w = __shfl_sync(0xffffffffu, cur.s0, src_lane);
            const uint32_t s1_w = __shfl_sync(0xffffffffu, cur.s1, src_lane);
            const uint16_t s0_pair = static_cast<uint16_t>((c & 1u) ? (s0_w >> 16) : (s0_w & 0xFFFFu));
            const uint16_t s1_pair = static_cast<uint16_t>((c & 1u) ? (s1_w >> 16) : (s1_w & 0xFFFFu));
            dense_nvfp4_mma_chunk128<false, false, true>(
                d, dummy_d1, cur.q0_1, s0_pair, cur.q1_1, s1_pair, nullptr, nullptr, &s_lo[g][128u + c * 32u], nullptr);
        }

        const float sc0 = up_rscales[r0];
        const float sc1 = up_rscales[r1];
        if (col0 < batch) {
            const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
            const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
            const float x1 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d1]) : xn_coh[xbase + d1];
            s_mix[warp][g][col0] = x0 * sig(d[0] * sc0);
            s_mix[warp][g + 8u][col0] = x1 * sig(d[2] * sc1);
        }
        if (col1 < batch) {
            const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
            const float x0 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d0]) : xn_coh[xbase + d0];
            const float x1 = PdlV2 ? ld_coherent_f32(&xn_coh[xbase + d1]) : xn_coh[xbase + d1];
            s_mix[warp][g][col1] = x0 * sig(d[1] * sc0);
            s_mix[warp][g + 8u][col1] = x1 * sig(d[3] * sc1);
        }
        __syncthreads();

        if (warp == 0u) {
            if (col0 < batch) {
                const float m0 = 0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
                const float m1 = 0.25f * (s_mix[0][g + 8u][col0] + s_mix[1][g + 8u][col0] + s_mix[2][g + 8u][col0] + s_mix[3][g + 8u][col0]);
                mixed[static_cast<size_t>(col0) * kHidden + d0] = m0;
                mixed[static_cast<size_t>(col0) * kHidden + d1] = m1;
                if (mixed_f16 != nullptr) {
                    mixed_f16[static_cast<size_t>(col0) * kHidden + d0] = f32_to_f16_clamped(m0);
                    mixed_f16[static_cast<size_t>(col0) * kHidden + d1] = f32_to_f16_clamped(m1);
                }
            }
            if (col1 < batch) {
                const float m0 = 0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
                const float m1 = 0.25f * (s_mix[0][g + 8u][col1] + s_mix[1][g + 8u][col1] + s_mix[2][g + 8u][col1] + s_mix[3][g + 8u][col1]);
                mixed[static_cast<size_t>(col1) * kHidden + d0] = m0;
                mixed[static_cast<size_t>(col1) * kHidden + d1] = m1;
                if (mixed_f16 != nullptr) {
                    mixed_f16[static_cast<size_t>(col1) * kHidden + d0] = f32_to_f16_clamped(m0);
                    mixed_f16[static_cast<size_t>(col1) * kHidden + d1] = f32_to_f16_clamped(m1);
                }
            }
        }
        if (tile == 0u) __syncthreads();
        cur = nxt;
    }
    if constexpr (PdlV2) ::extensa::pdl_trigger();
}

}  // namespace

namespace detail {

bool launch_hc_down_splitk_nvfp4(const Nvfp4Matrix& down,
                                 const float* xn_dev,
                                 float* partial_dev,
                                 uint32_t batch,
                                 cudaStream_t cs,
                                 std::string& err,
                                 const uint16_t* block_inject_bf16,
                                 float* inject_out_dev,
                                 bool use_pdl_v2) {
    const uint32_t grid_down = (block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 68u : 64u;
    if (use_pdl_v2) {
        return ::extensa::pdl_launch("hc_down_splitk_nvfp4", err, hc_down_splitk_nvfp4_tc_kernel<true>,
                                     dim3(grid_down), dim3(128u), 0, cs,
                                     down.data, down.group_scales, down.row_scales, xn_dev, partial_dev, batch,
                                     block_inject_bf16, inject_out_dev);
    }
    hc_down_splitk_nvfp4_tc_kernel<false><<<grid_down, 128u, 0, cs>>>(
        down.data, down.group_scales, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_down_splitk_nvfp4 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool launch_hc_up_silu_mix_4sk_nvfp4(const Nvfp4Matrix& up,
                                     const float* partial_dev,
                                     const float* xn_dev,
                                     float* mixed_dev,
                                     uint32_t batch,
                                     cudaStream_t cs,
                                     std::string& err,
                                     uint16_t* mixed_f16_dev,
                                     bool use_pdl_v2) {
    if (use_pdl_v2) {
        return ::extensa::pdl_launch("hc_up_silu_mix_4sk_nvfp4", err, hc_up_silu_mix_4sk_nvfp4_tc_kernel<true>,
                                     dim3(64u), dim3(128u), 0, cs,
                                     up.data, up.group_scales, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev, batch);
    }
    hc_up_silu_mix_4sk_nvfp4_tc_kernel<false><<<64u, 128u, 0, cs>>>(
        up.data, up.group_scales, up.row_scales, partial_dev, xn_dev, mixed_dev, mixed_f16_dev, batch);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_silu_mix_4sk_nvfp4 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace detail

bool shared_expert_fused_nvfp4_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const Nvfp4Matrix& down_w,
                                     const uint16_t* expert_gate_bf16,
                                     const float* x_dev,
                                     uint16_t* x_f16_dev,
                                     uint16_t* inter_f16_dev,
                                     float* out_dev,
                                     float* gate_scalar_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err,
                                     bool apply_sigmoid_gate,
                                     bool x_f16_ready) {
    if (batch == 0u) return true;
    if (batch > 16u || (gate_w.cols & 63u) != 0u || (gate_w.rows & 63u) != 0u ||
        up_w.rows != gate_w.rows || up_w.cols != gate_w.cols ||
        down_w.rows != gate_w.cols || down_w.cols != gate_w.rows) {
        err = "shared_expert_fused_nvfp4_batch: invalid shape or batch > 16";
        return false;
    }
    if (apply_sigmoid_gate && (expert_gate_bf16 == nullptr || gate_scalar_dev == nullptr)) {
        err = "shared_expert_fused_nvfp4_batch: apply_sigmoid_gate requires expert_gate_bf16 and gate_scalar_dev";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_gu_blocks = (gate_w.rows + 15u) / 16u;
    const uint32_t n_dn_blocks = (down_w.rows + 15u) / 16u;
    const bool use_pdl_v2 = pdl_v2_enabled();
    const bool xf_ready = x_f16_ready && (x_f16_dev != nullptr);

    auto dispatch = [&](auto two_n_tag, auto pdl_tag) -> bool {
        constexpr bool TwoN = decltype(two_n_tag)::value;
        constexpr bool PDL = decltype(pdl_tag)::value;
        if (xf_ready) {
            if (!::extensa::pdl_launch("shared_gate_up_swiglu_gate_nvfp4_tc", err,
                                       shared_gate_up_swiglu_gate_nvfp4_tc_kernel<TwoN, PDL, true>,
                                       dim3(n_gu_blocks + 1u), dim3(256u), 0, cs,
                                       gate_w.data, gate_w.group_scales, gate_w.row_scales,
                                       up_w.data, up_w.group_scales, up_w.row_scales,
                                       expert_gate_bf16, x_dev, x_f16_dev, inter_f16_dev, gate_scalar_dev,
                                       batch, gate_w.rows, gate_w.cols, n_gu_blocks)) {
                return false;
            }
        } else {
            if (!::extensa::pdl_launch("shared_gate_up_swiglu_gate_nvfp4_tc", err,
                                       shared_gate_up_swiglu_gate_nvfp4_tc_kernel<TwoN, PDL, false>,
                                       dim3(n_gu_blocks + 1u), dim3(256u), 0, cs,
                                       gate_w.data, gate_w.group_scales, gate_w.row_scales,
                                       up_w.data, up_w.group_scales, up_w.row_scales,
                                       expert_gate_bf16, x_dev, x_f16_dev, inter_f16_dev, gate_scalar_dev,
                                       batch, gate_w.rows, gate_w.cols, n_gu_blocks)) {
                return false;
            }
        }
        if (apply_sigmoid_gate) {
            return ::extensa::pdl_launch("shared_down_nvfp4_f16in_tc_gated", err,
                                         shared_down_nvfp4_f16in_tc_kernel<TwoN, true, PDL>,
                                         dim3(n_dn_blocks), dim3(128u), 0, cs,
                                         down_w.data, down_w.group_scales, down_w.row_scales,
                                         inter_f16_dev, gate_scalar_dev, out_dev, batch, down_w.rows, down_w.cols);
        }
        return ::extensa::pdl_launch("shared_down_nvfp4_f16in_tc", err,
                                     shared_down_nvfp4_f16in_tc_kernel<TwoN, false, PDL>,
                                     dim3(n_dn_blocks), dim3(128u), 0, cs,
                                     down_w.data, down_w.group_scales, down_w.row_scales,
                                     inter_f16_dev, gate_scalar_dev, out_dev, batch, down_w.rows, down_w.cols);
    };

    if (batch <= 8u) {
        if (use_pdl_v2) return dispatch(std::false_type{}, std::true_type{});
        return dispatch(std::false_type{}, std::false_type{});
    } else {
        if (use_pdl_v2) return dispatch(std::true_type{}, std::true_type{});
        return dispatch(std::true_type{}, std::false_type{});
    }
}

}  // namespace extensa::ops
