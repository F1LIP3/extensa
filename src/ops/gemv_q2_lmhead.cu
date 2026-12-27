// Module: Standalone 2-bit (Q2_32) screened lm_head — packer, top-K screening GEMV, exact rescore.
// Siblings: gemv_q6_lmhead.cu (Q6_32 bit-plane screened head), fp8_pack.cu (Q6_32/NVFP4 packers),
//   gemv_q6.cu (gemv_q6_gather_batch, reused for the Q6_32 exact rescore path).
// Entry points: m5_q2_lmhead_{enabled,set_override}, pack_bf16_to_q2_32, gemv_q2_lmhead_screen_topk,
//   gemv_q2_lmhead_rescore_{bf16,mxfp8,fp8_row,q6}, gemv_q2_lmhead_finalize_topk,
//   gemv_q2_lmhead_screened_topk.
// Targets: sm_89 & sm_120a (portable half2-FMA path; no arch-specific intrinsics, no PDL).
//
// Format (9 B / 32 weights = 0.28125 B/w; 217.0 MiB for [262144, 3072] vs 630.2 MiB Q6_32):
//   value ≈ (2*code - 3) * fp8_e4m3(group_scales[r, c/32]) * row_scales[r],  code ∈ {0,1,2,3}
// Scale hierarchy mirrors bf16_to_q6_32_kernel (fp8_pack.cu): row_scales[r] = row_amax / (3*256) keeps
// every group scale <= 256 (E4M3 headroom to 448), and the group scale is CEIL-rounded to FP8 so the
// stored scale never clips the group peak (avoids the RN clip bug at fp8_pack.cu:590-599).
//
// Pipeline: pack (once at load) -> screen (all rows, ~226 MB read, batch-shared) -> select top-K
// candidates per batch row -> exact rescore of candidates only -> exact argmax / top-K finalize.

#include "extensa/ops/gemv_q2_lmhead.hpp"

#include "extensa/ops/gemv.hpp"  // gemv_q6_gather_batch (Q6_32 exact rescore path)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace extensa::ops {
namespace {

// ---------------------------------------------------------------------------
// Portable FP8-E4M3 codec (host + device, no cuda_fp8.h dependency so the same
// code runs in CPU unit tests). E4M3: 1 sign, 4 exponent (bias 7), 3 mantissa.
// Positive values map monotonically to bytes 0x00..0x7E (0x7F = NaN); max finite
// = 448 (0x7E), min subnormal = 2^-9 (0x01), min normal = 2^-6 (0x08).
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ uint32_t q2_f32_as_uint(float v) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(v);
#else
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
#endif
}

__host__ __device__ __forceinline__ float q2_uint_as_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float v;
    std::memcpy(&v, &u, sizeof(v));
    return v;
#endif
}

__host__ __device__ __forceinline__ float q2_fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    float mag;
    if (e == 0u) {
        mag = ldexpf(static_cast<float>(m), -9);  // subnormal: m * 2^-9
    } else if (e == 15u && m == 7u) {
        mag = nanf("");                            // 0x7F / 0xFF = NaN
    } else {
        mag = ldexpf(static_cast<float>(8u + m), static_cast<int>(e) - 10);  // (1.m) * 2^(e-7)
    }
    return (b & 0x80u) ? -mag : mag;
}

// Encode a positive finite float to E4M3. Ceil=true rounds UP (never clips the input);
// Ceil=false rounds to nearest-even. Both saturate at 448 (0x7E); x <= 0 or NaN -> 0.
template <bool Ceil>
__host__ __device__ __forceinline__ uint8_t q2_f32_to_e4m3_pos(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    int e;
    const float m = frexpf(x, &e);  // x = m * 2^e, m in [0.5, 1)
    const int E = e + 6;             // normal bin: value = (8 + mm) * 2^(E-10) with mm = 16*m - 8
    const float r = (E >= 1) ? (m * 16.0f - 8.0f) : ldexpf(x, 9);  // subnormal: value = mm * 2^-9
    const float fl = floorf(r);
    uint32_t i = static_cast<uint32_t>(fl);
    const float frac = r - fl;
    if (Ceil ? (frac > 0.0f) : (frac > 0.5f || (frac == 0.5f && (i & 1u)))) ++i;
    if (E >= 1) {
        uint32_t Eu = static_cast<uint32_t>(E);
        if (i >= 8u) { i = 0u; ++Eu; }       // mantissa carry into the next exponent bin
        if (Eu > 15u) return 0x7Eu;           // saturate
        if (Eu == 15u && i > 6u) i = 6u;      // 0x7F is NaN; clamp to 448
        return static_cast<uint8_t>((Eu << 3) | i);
    }
    if (i >= 8u) return 0x08u;                // rounds up to min normal (E=1, mm=0)
    return static_cast<uint8_t>(i);
}

// Round toward -inf (floor) to E4M3, returning the BYTE: largest representable value <= x.
// Used for the asym zero-point so level_0 <= group min (never clips the low extreme).
__host__ __device__ __forceinline__ uint8_t q2_f32_to_e4m3_floor_byte(float x) {
    if (isnan(x)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    if (x <= -448.0f) return 0xFEu;  // -448
    if (x >= 0.0f) {
        uint8_t b = q2_f32_to_e4m3_pos<false>(x);
        while (b > 0u && q2_fp8_e4m3_to_f32(b) > x) --b;
        return b;
    }
    return static_cast<uint8_t>(0x80u | q2_f32_to_e4m3_pos<true>(-x));  // floor(x) = -ceil(|x|)
}
// Monotonic uint64 order key for exact argmax/top-K (bit-exact semantics with
// gemv_common.cuh q6_lmhead_order_key: score descending, ties toward the lower row id).
__host__ __device__ __forceinline__ uint64_t q2_lmhead_order_key(float v, uint32_t id) {
    if (isnan(v)) v = -FLT_MAX;
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = q2_f32_as_uint(v);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - id);
}
__host__ __device__ __forceinline__ float q2_lmhead_key_to_f32(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return q2_uint_as_f32(bits);
}
__host__ __device__ __forceinline__ int32_t q2_lmhead_key_to_id(uint64_t key) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

// Nearest level code for v/s with symmetric levels {-3,-1,+1,+3}*s (code c <-> level 2c-3),
// clamped to [0, 3] (clipping only possible in MseSearch mode).
__host__ __device__ __forceinline__ uint32_t q2_level_code(float v_over_s) {
#if defined(__CUDA_ARCH__)
    int ci = __float2int_rn((v_over_s + 3.0f) * 0.5f);
#else
    int ci = static_cast<int>(lrintf((v_over_s + 3.0f) * 0.5f));  // lrintf = round-to-nearest-even
#endif
    ci = ci < 0 ? 0 : (ci > 3 ? 3 : ci);
    return static_cast<uint32_t>(ci);
}

// ---------------------------------------------------------------------------
// Stage 0: BF16 -> Q2_32 packer.
// Grid: (rows), Block: 256 (8 warps; warp w handles groups g = w, w+8, ...).
// Mode 0 (NoClipAmax) / 1 (MseSearch): symmetric levels, row scale = rmax/(3*256).
// Mode 2 (AsymZeroPoint): levels {min + k*delta}, row scale = rmax/(1.5*256) so the
// normalized group range (<= 2*384) keeps delta <= 256 within E4M3 range; min stored as
// FP8 floor, delta as FP8 ceil of range/3 -> level_0 <= group min, level_3 >= group max.
// ---------------------------------------------------------------------------
template <int Mode>
__global__ void __launch_bounds__(256)
pack_bf16_to_q2_32_kernel(const __nv_bfloat16* __restrict__ src,
                          uint8_t* __restrict__ codes,
                          uint8_t* __restrict__ gscales,
                          uint8_t* __restrict__ gmins,
                          float* __restrict__ rscales,
                          uint32_t rows,
                          uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<uint64_t>(row) * cols;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Per-row amax (same reduction shape as bf16_to_q6_32_kernel).
    float max_abs = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        const float v = fabsf(__bfloat162float(row_in[c]));
        if (v > max_abs) max_abs = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, off));
    }
    __shared__ float warp_max[8];
    if (lane == 0u) warp_max[wid] = max_abs;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < 8u) ? warp_max[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0u) warp_max[0] = v;
    }
    __syncthreads();

    const float rmax = warp_max[0];
    const float divisor = (Mode == 2) ? (1.5f * 256.0f) : (3.0f * 256.0f);
    const float rscale = (rmax > 0.0f) ? fmaxf(rmax / divisor, 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? (1.0f / rscale) : 0.0f;
    if (tid == 0u) rscales[row] = rscale;

    uint8_t* row_codes = codes + static_cast<uint64_t>(row) * (cols >> 2);
    uint8_t* row_gs = gscales + static_cast<uint64_t>(row) * (cols >> 5);
    uint8_t* row_gmins = gmins ? gmins + static_cast<uint64_t>(row) * (cols >> 5) : nullptr;
    const uint32_t ngroups = cols >> 5;

    for (uint32_t g = wid; g < ngroups; g += 8u) {
        const float w = __bfloat162float(row_in[g * 32u + lane]) * inv_rscale;
        uint8_t gs_byte = 0u;
        uint8_t gm_byte = 0u;
        float s = 0.0f;      // symmetric scale (normalized units)
        float min_n = 0.0f;  // asym zero-point (normalized units)
        float delta_n = 0.0f; // asym step (normalized units)
        uint32_t code = 0u;

        if constexpr (Mode == 2) {
            float wmin = w, wmax = w;
            for (int off = 16; off > 0; off >>= 1) {
                wmin = fminf(wmin, __shfl_xor_sync(0xFFFFFFFFu, wmin, off));
                wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
            }
            gm_byte = q2_f32_to_e4m3_floor_byte(wmin);
            min_n = q2_fp8_e4m3_to_f32(gm_byte);
            const float range_n = wmax - min_n;
            if (range_n >= 3.0f * 0x1p-10f) {
                gs_byte = q2_f32_to_e4m3_pos<true>(range_n / 3.0f);
                delta_n = q2_fp8_e4m3_to_f32(gs_byte);
            }
            if (delta_n > 0.0f) {
                int ci = __float2int_rn((w - min_n) / delta_n);
                ci = ci < 0 ? 0 : (ci > 3 ? 3 : ci);
                code = static_cast<uint32_t>(ci);
            }
        } else {
            float amax = fabsf(w);
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            if (amax > 0.0f) {
                const float need = amax / 3.0f;
                if constexpr (Mode == 0) {
                    // No-clip policy: ceil-round the scale so 3*s >= amax always. Groups whose peak
                    // is below half the E4M3 min subnormal (2^-10) store scale 0 and contribute
                    // nothing — their absolute error is negligible.
                    gs_byte = (need >= 0x1p-10f) ? q2_f32_to_e4m3_pos<true>(need) : 0u;
                    s = q2_fp8_e4m3_to_f32(gs_byte);
                } else {
                    // Per-group MSE search over 8 FP8 candidates around need (scale 0 included;
                    // clipping of the group peak is priced into the MSE).
                    const uint8_t base = q2_f32_to_e4m3_pos<false>(need);
                    float best_mse = FLT_MAX;
                    uint8_t best_b = (need >= 0x1p-10f) ? q2_f32_to_e4m3_pos<true>(need) : 0u;
                    float best_s = q2_fp8_e4m3_to_f32(best_b);
                    for (int k = -3; k <= 4; ++k) {
                        const int cb = static_cast<int>(base) + k;
                        if (cb < 0 || cb > 0x7E) continue;
                        const uint8_t cand = static_cast<uint8_t>(cb);
                        const float sc = q2_fp8_e4m3_to_f32(cand);
                        float e;
                        if (sc > 0.0f) {
                            const uint32_t c = q2_level_code(w / sc);
                            const float q = (2.0f * static_cast<float>(c) - 3.0f) * sc;
                            e = w - q;
                        } else {
                            e = w;
                        }
                        float mse = e * e;
                        for (int off = 16; off > 0; off >>= 1) {
                            mse += __shfl_xor_sync(0xFFFFFFFFu, mse, off);
                        }
                        if (mse < best_mse) { best_mse = mse; best_b = cand; best_s = sc; }
                    }
                    gs_byte = best_b;
                    s = best_s;
                }
            }
            if (s > 0.0f) code = q2_level_code(w / s);
        }
        if (lane == 0u) {
            row_gs[g] = gs_byte;
            if (row_gmins) row_gmins[g] = gm_byte;
        }

        // Pack: lanes 0..7 gather the codes of lanes 4j..4j+3 into byte j of the group.
        if (lane < 8u) {
            uint32_t byte = 0u;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t ck = __shfl_sync(0xFFFFFFFFu, code, lane * 4u + k);
                byte |= (ck & 3u) << (2u * k);
            }
            row_codes[g * 8u + lane] = static_cast<uint8_t>(byte);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1a: FP32 x -> half2 pairs (clamped to +/-65504, same as load_x_f16_16_clamped).
// ---------------------------------------------------------------------------
__global__ void q2_lmhead_prep_x_kernel(const float* __restrict__ x,
                                        uint32_t* __restrict__ xh2,
                                        uint32_t n_half2) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_half2) return;
    const float2 v = reinterpret_cast<const float2*>(x)[i];
    const float cx = fminf(fmaxf(v.x, -65504.0f), 65504.0f);
    const float cy = fminf(fmaxf(v.y, -65504.0f), 65504.0f);
    const __half2 h = __floats2half2_rn(cx, cy);
    xh2[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// ---------------------------------------------------------------------------
// Stage 1b: Q2_32 screening GEMV. Grid: (ceil(rows/8)), Block: 256 (8 warps, one row per warp).
// Each warp reads its row's screening copy once and applies it to all B batch vectors
// (weight-stationary). Symmetric path: per 32-weight group, 8 code bytes -> 8 shared-LUT
// lookups -> 16 half2 FMAs per batch element, group scale applied in FP32 across groups.
// Asym path: per group, min/delta are folded with the row scale into half2 pairs and each
// code byte is expanded through a 16-entry nibble LUT (code pairs as half) + 2 level FMAs,
// so levels stay in actual weight units and the half accumulator sees the same magnitudes
// as the symmetric path.
// ---------------------------------------------------------------------------
template <int B, bool Asym>
__global__ void __launch_bounds__(256)
gemv_q2_lmhead_screen_kernel(const uint8_t* __restrict__ codes,
                             const uint8_t* __restrict__ gscales,
                             const uint8_t* __restrict__ gmins,  // nullptr when !Asym
                             const float* __restrict__ rscales,
                             const uint32_t* __restrict__ xh2,  // [B, cols/2] half2 pairs
                             float* __restrict__ scores,        // [B, rows]
                             uint32_t rows,
                             uint32_t cols) {
    // Symmetric: shared LUT code byte -> two half2 level pairs {(w0,w1), (w2,w3)}, w = 2*code - 3.
    // Asym: shared nibble LUT -> half2(code0, code1) with codes as half values 0..3.
    __shared__ uint2 s_lut[256];
    __shared__ uint32_t s_nib[16];
    if constexpr (Asym) {
        if (threadIdx.x < 16u) {
            const uint32_t n = threadIdx.x;
            const __half2 h = __floats2half2_rn(static_cast<float>(n & 3u),
                                                static_cast<float>((n >> 2) & 3u));
            s_nib[n] = *reinterpret_cast<const uint32_t*>(&h);
        }
    } else {
        const uint32_t byte = threadIdx.x;
        const uint32_t c0 = byte & 3u;
        const uint32_t c1 = (byte >> 2) & 3u;
        const uint32_t c2 = (byte >> 4) & 3u;
        const uint32_t c3 = (byte >> 6) & 3u;
        const __half2 h01 = __floats2half2_rn(2.0f * static_cast<float>(c0) - 3.0f,
                                              2.0f * static_cast<float>(c1) - 3.0f);
        const __half2 h23 = __floats2half2_rn(2.0f * static_cast<float>(c2) - 3.0f,
                                              2.0f * static_cast<float>(c3) - 3.0f);
        s_lut[byte] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                 *reinterpret_cast<const uint32_t*>(&h23));
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    if (row >= rows) return;

    const float rscale = rscales[row];
    const uint8_t* row_codes = codes + static_cast<uint64_t>(row) * (cols >> 2);
    const uint8_t* row_gs = gscales + static_cast<uint64_t>(row) * (cols >> 5);
    const uint8_t* row_gmins = Asym ? gmins + static_cast<uint64_t>(row) * (cols >> 5) : nullptr;
    const uint32_t ngroups = cols >> 5;
    const uint32_t nh2 = cols >> 1;

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t g = lane; g < ngroups; g += 32u) {
        const uint2 c8 = *reinterpret_cast<const uint2*>(row_codes + g * 8u);
        float s = 0.0f;
        __half2 min_h2 = __float2half2_rn(0.0f);
        __half2 delta_h2 = __float2half2_rn(0.0f);
        if constexpr (Asym) {
            // Fold the row scale into min/delta so levels are in actual weight units.
            const float min_a = q2_fp8_e4m3_to_f32(row_gmins[g]) * rscale;
            const float delta_a = q2_fp8_e4m3_to_f32(row_gs[g]) * rscale;
            min_h2 = __float2half2_rn(min_a);
            delta_h2 = __float2half2_rn(delta_a);
        } else {
            s = q2_fp8_e4m3_to_f32(row_gs[g]) * rscale;
        }
        uint2 lu[8];
        if constexpr (!Asym) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t byte = (j < 4u) ? ((c8.x >> (8u * j)) & 0xFFu)
                                               : ((c8.y >> (8u * (j - 4u))) & 0xFFu);
                lu[j] = s_lut[byte];
            }
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint32_t* xb = xh2 + static_cast<uint64_t>(b) * nh2 + g * 16u;
            __half2 h = __float2half2_rn(0.0f);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const __half2 x0 = *reinterpret_cast<const __half2*>(xb + 2u * j);
                const __half2 x1 = *reinterpret_cast<const __half2*>(xb + 2u * j + 1u);
                if constexpr (Asym) {
                    const uint32_t byte = (j < 4u) ? ((c8.x >> (8u * j)) & 0xFFu)
                                                   : ((c8.y >> (8u * (j - 4u))) & 0xFFu);
                    const __half2 c01 = *reinterpret_cast<const __half2*>(&s_nib[byte & 0xFu]);
                    const __half2 c23 = *reinterpret_cast<const __half2*>(&s_nib[byte >> 4]);
                    const __half2 l01 = __hfma2(c01, delta_h2, min_h2);
                    const __half2 l23 = __hfma2(c23, delta_h2, min_h2);
                    h = __hfma2(l01, x0, h);
                    h = __hfma2(l23, x1, h);
                } else {
                    h = __hfma2(*reinterpret_cast<const __half2*>(&lu[j].x), x0, h);
                    h = __hfma2(*reinterpret_cast<const __half2*>(&lu[j].y), x1, h);
                }
            }
            if constexpr (Asym) {
                acc[b] += __low2float(h) + __high2float(h);
            } else {
                acc[b] = fmaf(s, __low2float(h) + __high2float(h), acc[b]);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < B; ++b) {
        float v = acc[b];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        acc[b] = v;
    }

    if (lane == 0u) {
#pragma unroll
        for (int b = 0; b < B; ++b) scores[static_cast<uint64_t>(b) * rows + row] = acc[b];
    }
}

// ---------------------------------------------------------------------------
// Stage 2: candidate selection. One CTA (256 threads) per batch row streams the
// [rows] screened scores (1 MB for 262K vocab, L2-resident) up to 7 times:
//   pass 1  : block min/max
//   pass 2.. : 1024-bin shared histogram over the current [lo, hi] window; walk from the
//              top bin until the cumulative count reaches top_k -> theta = bin lower edge;
//              the exact count of scores >= theta is that cumulative count. If it exceeds
//              max_cand, refine the window to [theta, hi] and repeat (converges in <= 3
//              iterations because each refinement shrinks the excess ~1024x).
//   final   : compact all rows with score >= theta into out_ids (capped at max_cand).
// Result: top_k <= |candidates| <= max_cand per batch row (degenerate all-equal scores
// collapse to the max_cand cap). Candidate ORDER is nondeterministic (atomic tickets);
// the finalize stage is order-independent.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t q2_score_bin(float v, float lo, float hi, float scale) {
    if (v >= hi) return 1023u;
    if (!(scale > 0.0f)) return 0u;
    const uint32_t bin = static_cast<uint32_t>((v - lo) * scale);
    return (bin > 1023u) ? 1023u : bin;
}

__global__ void __launch_bounds__(256)
gemv_q2_lmhead_select_topk_kernel(const float* __restrict__ scores,  // [B, rows]
                                  int32_t* __restrict__ out_ids,     // [B, max_cand]
                                  uint32_t* __restrict__ out_counts, // [B]
                                  uint32_t rows,
                                  uint32_t top_k,
                                  uint32_t max_cand) {
    const uint32_t b = blockIdx.x;
    const float* sc = scores + static_cast<uint64_t>(b) * rows;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Pass 1: block min/max.
    float vmin = FLT_MAX, vmax = -FLT_MAX;
    for (uint32_t r = tid; r < rows; r += 256u) {
        const float v = sc[r];
        vmin = fminf(vmin, v);
        vmax = fmaxf(vmax, v);
    }
    for (int off = 16; off > 0; off >>= 1) {
        vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
    }
    __shared__ float s_wmin[8], s_wmax[8];
    if (lane == 0u) { s_wmin[wid] = vmin; s_wmax[wid] = vmax; }
    __syncthreads();
    if (wid == 0u) {
        float mn = (lane < 8u) ? s_wmin[lane] : FLT_MAX;
        float mx = (lane < 8u) ? s_wmax[lane] : -FLT_MAX;
        for (int off = 16; off > 0; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        }
        if (lane == 0u) { s_wmin[0] = mn; s_wmax[0] = mx; }
    }
    __syncthreads();

    __shared__ float s_lo, s_hi, s_final_lo, s_final_hi, s_final_scale;
    __shared__ uint32_t s_hist[1024];
    __shared__ uint32_t s_pos, s_refine, s_final_bin, s_need_two_pass;
    if (tid == 0u) {
        s_lo = s_wmin[0];
        s_hi = s_wmax[0];
        s_final_lo = s_wmin[0];
        s_final_hi = s_wmax[0];
        s_final_scale = 0.0f;
        s_final_bin = 0u;
        s_need_two_pass = 0u;
    }
    __syncthreads();

    for (uint32_t iter = 0u; iter < 12u; ++iter) {
        const float lo = s_lo;
        const float hi = s_hi;
        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        __syncthreads();
        const float span = hi - lo;
        const bool span_ok = (span > 0.0f && isfinite(span));
        const float scale = span_ok ? __fdiv_rn(1024.0f, span) : 0.0f;
        for (uint32_t r = tid; r < rows; r += 256u) {
            const float v = sc[r];
            if (v >= lo) {
                atomicAdd(&s_hist[q2_score_bin(v, lo, hi, scale)], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t cum = 0u;
            uint32_t bin = 1024u;
            while (bin > 0u && cum < top_k) {
                --bin;
                cum += s_hist[bin];
            }
            s_final_lo = lo;
            s_final_hi = hi;
            s_final_scale = scale;
            s_final_bin = bin;
            s_need_two_pass = (cum > max_cand) ? 1u : 0u;

            uint32_t do_refine = 0u;
            if (cum > max_cand && hi > lo) {
                const float inv1024 = 1.0f / 1024.0f;
                const float bin_lo = (bin > 0u && span_ok) ? (lo + span * (static_cast<float>(bin) * inv1024)) : lo;
                const float bin_hi = (bin < 1023u && span_ok)
                                         ? (lo + span * (static_cast<float>(bin + 1u) * inv1024))
                                         : hi;
                if (bin == 0u) {
                    // Single-bin overflow in bin 0 (e.g. extreme upper outlier): shrink hi into bin 0
                    // while keeping values >= new_hi clamped into bin 1023 on the next pass.
                    float new_hi = bin_hi;
                    if (!(new_hi > lo && new_hi < hi) && span_ok) {
                        new_hi = lo + span * 0.5f;
                    }
                    if (new_hi > lo && new_hi < hi) {
                        s_hi = new_hi;
                        do_refine = 1u;
                    }
                } else {
                    // 1-ULP (and opposite-sign cancellation) boundary safety when bin > 0 so no score
                    // that binned into >= bin is dropped by v >= s_lo on the next pass.
                    const float th_ulp = nextafterf(bin_lo, -FLT_MAX);
                    const float th_span = span_ok ? (bin_lo - span * 0x1p-21f) : th_ulp;
                    const float new_lo = fmaxf(lo, fminf(th_ulp, th_span));
                    const float new_hi = (bin_hi > new_lo && bin_hi < hi) ? bin_hi : hi;
                    if (new_lo > lo || new_hi < hi) {
                        s_lo = new_lo;
                        s_hi = new_hi;
                        do_refine = 1u;
                    }
                }
            }
            s_refine = do_refine;
        }
        __syncthreads();
        if (!s_refine) break;
    }

    // Final compaction pass using the exact same q2_score_bin predicate as the final histogram pass
    // (guarantees count == cum with zero 1-ULP drop or bloat). When > max_cand ties remain after
    // refinement, emit strictly-greater scores first so true top elements cannot be evicted.
    const float final_lo = s_final_lo;
    const float final_hi = s_final_hi;
    const float final_scale = s_final_scale;
    const uint32_t final_bin = s_final_bin;
    if (tid == 0u) s_pos = 0u;
    __syncthreads();
    if (s_need_two_pass) {
        for (uint32_t r = tid; r < rows; r += 256u) {
            const float v = sc[r];
            const bool strictly_above =
                (final_bin == 1023u) ? (v > final_hi)
                                     : (v >= final_lo && q2_score_bin(v, final_lo, final_hi, final_scale) > final_bin);
            if (strictly_above) {
                const uint32_t pos = atomicAdd(&s_pos, 1u);
                if (pos < max_cand) {
                    out_ids[static_cast<uint64_t>(b) * max_cand + pos] = static_cast<int32_t>(r);
                }
            }
        }
        __syncthreads();
        for (uint32_t r = tid; r < rows; r += 256u) {
            const float v = sc[r];
            const bool in_bin =
                (final_bin == 1023u)
                    ? (v >= final_lo && v <= final_hi && q2_score_bin(v, final_lo, final_hi, final_scale) == 1023u)
                    : (v >= final_lo && q2_score_bin(v, final_lo, final_hi, final_scale) == final_bin);
            if (in_bin) {
                const uint32_t pos = atomicAdd(&s_pos, 1u);
                if (pos < max_cand) {
                    out_ids[static_cast<uint64_t>(b) * max_cand + pos] = static_cast<int32_t>(r);
                }
            }
        }
    } else {
        for (uint32_t r = tid; r < rows; r += 256u) {
            const float v = sc[r];
            if (v >= final_lo && q2_score_bin(v, final_lo, final_hi, final_scale) >= final_bin) {
                const uint32_t pos = atomicAdd(&s_pos, 1u);
                if (pos < max_cand) {
                    out_ids[static_cast<uint64_t>(b) * max_cand + pos] = static_cast<int32_t>(r);
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0u) out_counts[b] = min(s_pos, max_cand);
}

// ---------------------------------------------------------------------------
// Stage 3: exact rescore of candidate rows. Grid: (ceil(max_cand/8), batch),
// Block: 256 (8 warps; warp w handles candidate slot blockIdx.x*8 + w of batch blockIdx.y).
// Mode 0: BF16 weights. Mode 1: MXFP8 (E4M3 data + UE8M0 per-32 scales).
// Mode 2: FP8-E4M3 rowwise (data + per-row FP32 scale).
// ---------------------------------------------------------------------------
template <int Mode>
__global__ void __launch_bounds__(256)
q2_lmhead_rescore_kernel(const void* __restrict__ wdata,
                         const void* __restrict__ waux,
                         const float* __restrict__ wrow_scales,
                         const int32_t* __restrict__ cand_ids,
                         const uint32_t* __restrict__ cand_counts,
                         const float* __restrict__ x,
                         float* __restrict__ out_logits,
                         uint32_t max_cand,
                         uint32_t cols,
                         uint32_t total_rows) {
    const uint32_t b = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t c = blockIdx.x * 8u + warp;
    if (c >= max_cand || c >= cand_counts[b]) return;
    const int32_t row = cand_ids[static_cast<uint64_t>(b) * max_cand + c];
    if (row < 0 || static_cast<uint32_t>(row) >= total_rows) return;

    const float* xb = x + static_cast<uint64_t>(b) * cols;
    float acc = 0.0f;
    if constexpr (Mode == 0) {
        const uint16_t* wr = static_cast<const uint16_t*>(wdata) + static_cast<uint64_t>(row) * cols;
        for (uint32_t i = lane; i < cols; i += 32u) {
            acc = fmaf(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(wr + i)), xb[i], acc);
        }
    } else if constexpr (Mode == 1) {
        const uint8_t* wd = static_cast<const uint8_t*>(wdata) + static_cast<uint64_t>(row) * cols;
        const uint8_t* ws = static_cast<const uint8_t*>(waux) + static_cast<uint64_t>(row) * (cols >> 5);
        const uint32_t ng = cols >> 5;
        for (uint32_t g = lane; g < ng; g += 32u) {
            const float s = ldexpf(1.0f, static_cast<int>(ws[g]) - 127);
            float gs = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint32_t i = g * 32u + j;
                gs = fmaf(q2_fp8_e4m3_to_f32(wd[i]), xb[i], gs);
            }
            acc = fmaf(s, gs, acc);
        }
    } else {
        const uint8_t* wd = static_cast<const uint8_t*>(wdata) + static_cast<uint64_t>(row) * cols;
        const float rs = wrow_scales[row];
        for (uint32_t i = lane; i < cols; i += 32u) {
            acc = fmaf(q2_fp8_e4m3_to_f32(wd[i]) * rs, xb[i], acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0u) out_logits[static_cast<uint64_t>(b) * max_cand + c] = acc;
}

// ---------------------------------------------------------------------------
// Stage 4: exact top-K over rescored candidate logits. One CTA (256 threads) per batch
// row bitonic-sorts all max_cand <= 1024 (score, row-id) order keys in shared memory
// (descending; ties toward the lower row id) and emits the first top_k.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q2_bitonic_sort_1024_desc(uint64_t* s, uint32_t tid) {
    for (uint32_t k = 2u; k <= 1024u; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t i = tid + 256u * m;
                const uint32_t p = i ^ j;
                if (p > i) {
                    const bool desc = ((i & k) == 0u);
                    const uint64_t a = s[i];
                    const uint64_t bb = s[p];
                    if (desc ? (a < bb) : (a > bb)) {
                        s[i] = bb;
                        s[p] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256)
q2_lmhead_finalize_topk_kernel(const float* __restrict__ logits,     // [B, max_cand]
                               const int32_t* __restrict__ cand_ids, // [B, max_cand]
                               const uint32_t* __restrict__ counts,  // [B]
                               int32_t* __restrict__ out_ids,        // [B, top_k]
                               float* __restrict__ out_vals,         // [B, top_k]
                               uint32_t max_cand,
                               uint32_t top_k) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ uint64_t s_keys[1024];
    const uint32_t n = min(counts[b], max_cand);
    for (uint32_t m = 0u; m < 4u; ++m) {
        const uint32_t i = tid + 256u * m;
        uint64_t key = 0ull;
        if (i < n) {
            const uint64_t base = static_cast<uint64_t>(b) * max_cand + i;
            key = q2_lmhead_order_key(logits[base], static_cast<uint32_t>(cand_ids[base]));
        }
        s_keys[i] = key;
    }
    __syncthreads();
    q2_bitonic_sort_1024_desc(s_keys, tid);
    const uint32_t k = min(top_k, n);
    if (tid < k) {
        out_ids[static_cast<uint64_t>(b) * top_k + tid] = q2_lmhead_key_to_id(s_keys[tid]);
        out_vals[static_cast<uint64_t>(b) * top_k + tid] = q2_lmhead_key_to_f32(s_keys[tid]);
    }
}

// ---------------------------------------------------------------------------
// Host helpers.
// ---------------------------------------------------------------------------
uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

struct Q2ScratchLayout {
    uint32_t* xh2;
    float* scores;
    int32_t* ids;
    uint32_t* counts;
    float* logits;
};

Q2ScratchLayout q2_scratch_layout(void* scratch, uint32_t cols, uint32_t rows, uint32_t batch, uint32_t max_cand) {
    auto* base = static_cast<uint8_t*>(scratch);
    uint64_t pos = 0ull;
    Q2ScratchLayout L{};
    L.xh2 = reinterpret_cast<uint32_t*>(base + pos);
    pos += align256(static_cast<uint64_t>(batch) * (cols >> 1) * sizeof(uint32_t));
    L.scores = reinterpret_cast<float*>(base + pos);
    pos += align256(static_cast<uint64_t>(batch) * rows * sizeof(float));
    L.ids = reinterpret_cast<int32_t*>(base + pos);
    pos += align256(static_cast<uint64_t>(batch) * max_cand * sizeof(int32_t));
    L.counts = reinterpret_cast<uint32_t*>(base + pos);
    pos += align256(static_cast<uint64_t>(batch) * sizeof(uint32_t));
    L.logits = reinterpret_cast<float*>(base + pos);
    return L;
}

bool q2_check_launch(const char* what, std::string& err) {
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string(what) + " launch failed: " + cudaGetErrorString(st);
        return false;
    }
    return true;
}

std::atomic<int> g_m5_q2_lmhead_override{-1};

}  // namespace

bool m5_q2_lmhead_enabled() {
    const int ov = g_m5_q2_lmhead_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* env_v = std::getenv("EXTENSA_M5_Q2_LMHEAD");
        return env_v && env_v[0] != '\0' && std::atoi(env_v) != 0;
    }();
    return env_on;
}

void m5_q2_lmhead_set_override(int mode) {
    g_m5_q2_lmhead_override.store(mode, std::memory_order_relaxed);
}

uint64_t q2_lmhead_total_bytes(uint32_t rows, uint32_t cols, Q2PackMode mode) {
    return static_cast<uint64_t>(rows) * (cols >> 2)   // codes
         + static_cast<uint64_t>(rows) * (cols >> 5)   // group scales (symmetric scale or asym delta)
         + (mode == Q2PackMode::AsymZeroPoint ? static_cast<uint64_t>(rows) * (cols >> 5) : 0ull)
         + static_cast<uint64_t>(rows) * sizeof(float); // row scales
}

uint64_t q2_lmhead_pipeline_scratch_bytes(uint32_t cols, uint32_t rows, uint32_t batch, uint32_t max_cand) {
    uint64_t total = 0ull;
    total += align256(static_cast<uint64_t>(batch) * (cols >> 1) * sizeof(uint32_t));
    total += align256(static_cast<uint64_t>(batch) * rows * sizeof(float));
    total += align256(static_cast<uint64_t>(batch) * max_cand * sizeof(int32_t));
    total += align256(static_cast<uint64_t>(batch) * sizeof(uint32_t));
    total += align256(static_cast<uint64_t>(batch) * max_cand * sizeof(float));
    return total;
}

bool pack_bf16_to_q2_32(const void* src_bf16_dev,
                        Q2LmheadMatrix& dst,
                        Q2PackMode mode,
                        void* stream,
                        std::string& err) {
    if (src_bf16_dev == nullptr || dst.codes == nullptr || dst.group_scales == nullptr ||
        dst.row_scales == nullptr || dst.rows == 0u || dst.cols == 0u) {
        err = "pack_bf16_to_q2_32 invalid args";
        return false;
    }
    if ((dst.cols & 31u) != 0u) {
        err = "pack_bf16_to_q2_32 requires cols % 32 == 0";
        return false;
    }
    if (mode == Q2PackMode::AsymZeroPoint && dst.group_mins == nullptr) {
        err = "pack_bf16_to_q2_32 AsymZeroPoint requires dst.group_mins";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* src = static_cast<const __nv_bfloat16*>(src_bf16_dev);
    switch (mode) {
        case Q2PackMode::NoClipAmax:
            pack_bf16_to_q2_32_kernel<0><<<dst.rows, 256u, 0, cs>>>(src, dst.codes, dst.group_scales,
                                                                    dst.group_mins, dst.row_scales,
                                                                    dst.rows, dst.cols);
            break;
        case Q2PackMode::MseSearch:
            pack_bf16_to_q2_32_kernel<1><<<dst.rows, 256u, 0, cs>>>(src, dst.codes, dst.group_scales,
                                                                    dst.group_mins, dst.row_scales,
                                                                    dst.rows, dst.cols);
            break;
        case Q2PackMode::AsymZeroPoint:
            pack_bf16_to_q2_32_kernel<2><<<dst.rows, 256u, 0, cs>>>(src, dst.codes, dst.group_scales,
                                                                     dst.group_mins, dst.row_scales,
                                                                     dst.rows, dst.cols);
            break;
    }
    return q2_check_launch("pack_bf16_to_q2_32_kernel", err);
}

bool gemv_q2_lmhead_screen_topk(const Q2LmheadMatrix& w,
                                const float* x_dev,
                                uint32_t batch,
                                uint32_t top_k,
                                uint32_t max_cand,
                                void* scratch_dev,
                                int32_t* out_ids_dev,
                                uint32_t* out_counts_dev,
                                void* stream,
                                std::string& err) {
    if (batch == 0u || batch > 8u || w.rows == 0u || x_dev == nullptr || scratch_dev == nullptr ||
        out_ids_dev == nullptr || out_counts_dev == nullptr || w.codes == nullptr ||
        w.group_scales == nullptr || w.row_scales == nullptr) {
        err = "gemv_q2_lmhead_screen_topk invalid args";
        return false;
    }
    if ((w.cols & 31u) != 0u || top_k == 0u || top_k > max_cand || max_cand > 1024u) {
        err = "gemv_q2_lmhead_screen_topk requires cols % 32 == 0 and 1 <= top_k <= max_cand <= 1024";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const Q2ScratchLayout L = q2_scratch_layout(scratch_dev, w.cols, w.rows, batch, max_cand);

    const uint32_t n_half2 = batch * (w.cols >> 1);
    q2_lmhead_prep_x_kernel<<<(n_half2 + 255u) / 256u, 256u, 0, cs>>>(x_dev, L.xh2, n_half2);
    if (!q2_check_launch("q2_lmhead_prep_x_kernel", err)) return false;

    const uint32_t grid = (w.rows + 7u) / 8u;
    const bool asym = (w.group_mins != nullptr);
    if (asym && w.group_scales == nullptr) {
        err = "gemv_q2_lmhead_screen_topk asym matrix missing group_scales";
        return false;
    }
#define Q2_LAUNCH_SCREEN(B)                                                                \
    do {                                                                                   \
        if (asym) {                                                                        \
            gemv_q2_lmhead_screen_kernel<B, true><<<grid, 256u, 0, cs>>>(                  \
                w.codes, w.group_scales, w.group_mins, w.row_scales, L.xh2, L.scores,      \
                w.rows, w.cols);                                                           \
        } else {                                                                           \
            gemv_q2_lmhead_screen_kernel<B, false><<<grid, 256u, 0, cs>>>(                 \
                w.codes, w.group_scales, nullptr, w.row_scales, L.xh2, L.scores,           \
                w.rows, w.cols);                                                           \
        }                                                                                  \
    } while (0)
    switch (batch) {
        case 1u: Q2_LAUNCH_SCREEN(1); break;
        case 2u: Q2_LAUNCH_SCREEN(2); break;
        case 3u: Q2_LAUNCH_SCREEN(3); break;
        case 4u: Q2_LAUNCH_SCREEN(4); break;
        case 5u: Q2_LAUNCH_SCREEN(5); break;
        case 6u: Q2_LAUNCH_SCREEN(6); break;
        case 7u: Q2_LAUNCH_SCREEN(7); break;
        default: Q2_LAUNCH_SCREEN(8); break;
    }
#undef Q2_LAUNCH_SCREEN
    if (!q2_check_launch("gemv_q2_lmhead_screen_kernel", err)) return false;

    gemv_q2_lmhead_select_topk_kernel<<<batch, 256u, 0, cs>>>(L.scores, out_ids_dev, out_counts_dev,
                                                              w.rows, top_k, max_cand);
    return q2_check_launch("gemv_q2_lmhead_select_topk_kernel", err);
}

bool gemv_q2_lmhead_rescore_bf16(const uint16_t* w_bf16_dev,
                                 uint32_t total_rows,
                                 uint32_t cols,
                                 const int32_t* cand_ids_dev,
                                 const uint32_t* cand_counts_dev,
                                 const float* x_dev,
                                 uint32_t batch,
                                 uint32_t max_cand,
                                 float* out_logits_dev,
                                 void* stream,
                                 std::string& err) {
    if (w_bf16_dev == nullptr || cand_ids_dev == nullptr || cand_counts_dev == nullptr || x_dev == nullptr ||
        out_logits_dev == nullptr || batch == 0u || batch > 8u || max_cand == 0u || max_cand > 1024u ||
        (cols & 31u) != 0u) {
        err = "gemv_q2_lmhead_rescore_bf16 invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid((max_cand + 7u) / 8u, batch);
    q2_lmhead_rescore_kernel<0><<<grid, 256u, 0, cs>>>(w_bf16_dev, nullptr, nullptr, cand_ids_dev,
                                                       cand_counts_dev, x_dev, out_logits_dev,
                                                       max_cand, cols, total_rows);
    return q2_check_launch("q2_lmhead_rescore_kernel<bf16>", err);
}

bool gemv_q2_lmhead_rescore_mxfp8(const uint8_t* w_data_dev,
                                  const uint8_t* w_scales_dev,
                                  uint32_t total_rows,
                                  uint32_t cols,
                                  const int32_t* cand_ids_dev,
                                  const uint32_t* cand_counts_dev,
                                  const float* x_dev,
                                  uint32_t batch,
                                  uint32_t max_cand,
                                  float* out_logits_dev,
                                  void* stream,
                                  std::string& err) {
    if (w_data_dev == nullptr || w_scales_dev == nullptr || cand_ids_dev == nullptr ||
        cand_counts_dev == nullptr || x_dev == nullptr || out_logits_dev == nullptr || batch == 0u ||
        batch > 8u || max_cand == 0u || max_cand > 1024u || (cols & 31u) != 0u) {
        err = "gemv_q2_lmhead_rescore_mxfp8 invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid((max_cand + 7u) / 8u, batch);
    q2_lmhead_rescore_kernel<1><<<grid, 256u, 0, cs>>>(w_data_dev, w_scales_dev, nullptr, cand_ids_dev,
                                                       cand_counts_dev, x_dev, out_logits_dev,
                                                       max_cand, cols, total_rows);
    return q2_check_launch("q2_lmhead_rescore_kernel<mxfp8>", err);
}

bool gemv_q2_lmhead_rescore_fp8_row(const uint8_t* w_data_dev,
                                    const float* w_row_scales_dev,
                                    uint32_t total_rows,
                                    uint32_t cols,
                                    const int32_t* cand_ids_dev,
                                    const uint32_t* cand_counts_dev,
                                    const float* x_dev,
                                    uint32_t batch,
                                    uint32_t max_cand,
                                    float* out_logits_dev,
                                    void* stream,
                                    std::string& err) {
    if (w_data_dev == nullptr || w_row_scales_dev == nullptr || cand_ids_dev == nullptr ||
        cand_counts_dev == nullptr || x_dev == nullptr || out_logits_dev == nullptr || batch == 0u ||
        batch > 8u || max_cand == 0u || max_cand > 1024u || (cols & 31u) != 0u) {
        err = "gemv_q2_lmhead_rescore_fp8_row invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 grid((max_cand + 7u) / 8u, batch);
    q2_lmhead_rescore_kernel<2><<<grid, 256u, 0, cs>>>(w_data_dev, nullptr, w_row_scales_dev, cand_ids_dev,
                                                       cand_counts_dev, x_dev, out_logits_dev,
                                                       max_cand, cols, total_rows);
    return q2_check_launch("q2_lmhead_rescore_kernel<fp8_row>", err);
}

bool gemv_q2_lmhead_rescore_q6(const Q6Matrix& w,
                               const int32_t* cand_ids_dev,
                               const uint32_t* cand_counts_dev,
                               const float* x_dev,
                               uint32_t batch,
                               uint32_t max_cand,
                               float* out_logits_dev,
                               void* stream,
                               std::string& err) {
    if (cand_ids_dev == nullptr || cand_counts_dev == nullptr || x_dev == nullptr ||
        out_logits_dev == nullptr || batch == 0u || batch > 8u || max_cand == 0u || max_cand > 1024u) {
        err = "gemv_q2_lmhead_rescore_q6 invalid args";
        return false;
    }
    // Reuse the bit-exact indirect-row Q6_32 GEMV (gemv_q6.cu) — no Q6 block layout is
    // reimplemented here. One gather call per batch row (counts differ per row).
    for (uint32_t b = 0u; b < batch; ++b) {
        if (!gemv_q6_gather_batch(w,
                                  cand_ids_dev + static_cast<uint64_t>(b) * max_cand,
                                  cand_counts_dev + b,
                                  max_cand,
                                  x_dev + static_cast<uint64_t>(b) * w.cols,
                                  out_logits_dev + static_cast<uint64_t>(b) * max_cand,
                                  1u, stream, err)) {
            return false;
        }
    }
    return true;
}

bool gemv_q2_lmhead_finalize_topk(const float* logits_dev,
                                  const int32_t* cand_ids_dev,
                                  const uint32_t* cand_counts_dev,
                                  uint32_t batch,
                                  uint32_t max_cand,
                                  uint32_t top_k,
                                  int32_t* out_ids_dev,
                                  float* out_vals_dev,
                                  void* stream,
                                  std::string& err) {
    if (logits_dev == nullptr || cand_ids_dev == nullptr || cand_counts_dev == nullptr ||
        out_ids_dev == nullptr || out_vals_dev == nullptr || batch == 0u || batch > 8u ||
        top_k == 0u || top_k > 64u || max_cand == 0u || max_cand > 1024u) {
        err = "gemv_q2_lmhead_finalize_topk invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    q2_lmhead_finalize_topk_kernel<<<batch, 256u, 0, cs>>>(logits_dev, cand_ids_dev, cand_counts_dev,
                                                           out_ids_dev, out_vals_dev, max_cand, top_k);
    return q2_check_launch("q2_lmhead_finalize_topk_kernel", err);
}

bool gemv_q2_lmhead_screened_topk(const Q2LmheadMatrix& q2,
                                  Q2ExactFormat format,
                                  const void* exact_w,
                                  const void* exact_aux,
                                  const Q6Matrix* exact_q6,
                                  uint32_t total_rows,
                                  uint32_t cols,
                                  const float* x_dev,
                                  uint32_t batch,
                                  uint32_t top_k,
                                  uint32_t screen_k,
                                  uint32_t max_cand,
                                  void* scratch_dev,
                                  int32_t* out_ids_dev,
                                  float* out_vals_dev,
                                  void* stream,
                                  std::string& err) {
    if (q2.rows == 0u || q2.cols != cols || scratch_dev == nullptr || out_ids_dev == nullptr ||
        out_vals_dev == nullptr || top_k == 0u || screen_k < top_k || screen_k > max_cand) {
        err = "gemv_q2_lmhead_screened_topk invalid args";
        return false;
    }
    const Q2ScratchLayout L = q2_scratch_layout(scratch_dev, cols, q2.rows, batch, max_cand);
    if (!gemv_q2_lmhead_screen_topk(q2, x_dev, batch, screen_k, max_cand, scratch_dev, L.ids, L.counts,
                                    stream, err)) {
        return false;
    }
    bool ok = false;
    switch (format) {
        case Q2ExactFormat::Bf16:
            ok = gemv_q2_lmhead_rescore_bf16(static_cast<const uint16_t*>(exact_w), total_rows, cols,
                                             L.ids, L.counts, x_dev, batch, max_cand, L.logits, stream, err);
            break;
        case Q2ExactFormat::MxFp8:
            ok = gemv_q2_lmhead_rescore_mxfp8(static_cast<const uint8_t*>(exact_w),
                                              static_cast<const uint8_t*>(exact_aux), total_rows, cols,
                                              L.ids, L.counts, x_dev, batch, max_cand, L.logits, stream, err);
            break;
        case Q2ExactFormat::Fp8Row:
            ok = gemv_q2_lmhead_rescore_fp8_row(static_cast<const uint8_t*>(exact_w),
                                                static_cast<const float*>(exact_aux), total_rows, cols,
                                                L.ids, L.counts, x_dev, batch, max_cand, L.logits, stream, err);
            break;
        case Q2ExactFormat::Q6_32:
            if (exact_q6 == nullptr) {
                err = "gemv_q2_lmhead_screened_topk: Q6_32 format requires exact_q6";
                return false;
            }
            ok = gemv_q2_lmhead_rescore_q6(*exact_q6, L.ids, L.counts, x_dev, batch, max_cand, L.logits,
                                           stream, err);
            break;
    }
    if (!ok) return false;
    return gemv_q2_lmhead_finalize_topk(L.logits, L.ids, L.counts, batch, max_cand, top_k,
                                        out_ids_dev, out_vals_dev, stream, err);
}

bool gemv_q2_lmhead_screened_topk(const Q2LmheadMatrix& q2,
                                  Q2ExactFormat format,
                                  const void* exact_w,
                                  const void* exact_aux,
                                  const Q6Matrix* exact_q6,
                                  uint32_t total_rows,
                                  uint32_t cols,
                                  const float* x_dev,
                                  uint32_t batch,
                                  uint32_t top_k,
                                  uint32_t max_cand,
                                  void* scratch_dev,
                                  int32_t* out_ids_dev,
                                  float* out_vals_dev,
                                  void* stream,
                                  std::string& err) {
    const uint32_t screen_k = std::max(top_k, max_cand / 2u);
    return gemv_q2_lmhead_screened_topk(q2, format, exact_w, exact_aux, exact_q6, total_rows, cols,
                                        x_dev, batch, top_k, screen_k, max_cand, scratch_dev,
                                        out_ids_dev, out_vals_dev, stream, err);
}

}  // namespace extensa::ops
