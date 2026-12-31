// Self-contained, zero-spill CUDA kernels for model-agnostic kit::DFlash2Drafter.
// Supports H=2048/3072/general, B=1..16, conv_k in {2,4}, top_k <= 64 (tlwu top_k=32!),
// rope_theta=10000 / 1e7 / general + no_rope layers, BF16 & INT8 KV rings,
// FP16-TC NVFP4 GEMVs on sm_80+ with portable FP32 SIMT fallback, and lossless Sun Block Verify w/ min_p.

#include "extensa/kit/dflash2_drafter.hpp"

#include "extensa/core/pdl.cuh"
#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/philox.hpp"
#include "../../ops/gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace extensa::kit {
namespace {

__device__ __forceinline__ float kit_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float kit_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    }
    return v;
}

__device__ __forceinline__ uint16_t kit_f32_to_f16(float f) {
    __half h = __float2half_rn(fminf(fmaxf(f, -65504.0f), 65504.0f));
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float kit_f16_to_f32(uint16_t u) {
    return __half2float(*reinterpret_cast<const __half*>(&u));
}

__device__ __forceinline__ float kit_bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t kit_f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float kit_e2m1_to_f32(uint32_t nibble) {
    const uint32_t sign = nibble >> 3;
    const uint32_t mag = nibble & 7u;
    float v = 0.0f;
    switch (mag) {
        case 0u: v = 0.0f; break;
        case 1u: v = 0.5f; break;
        case 2u: v = 1.0f; break;
        case 3u: v = 1.5f; break;
        case 4u: v = 2.0f; break;
        case 5u: v = 3.0f; break;
        case 6u: v = 4.0f; break;
        default: v = 6.0f; break;
    }
    return sign ? -v : v;
}

// Precomputed RoPE inv_freq for head_dim=128 at theta=10000 (tlwu / TensorFold) and theta=1e7 (Qwen4).
__constant__ float kKitRope128Theta1e4[64] = {
    1.000000000e+00f, 8.659643234e-01f, 7.498942093e-01f, 6.493816316e-01f,
    5.623413252e-01f, 4.869675252e-01f, 4.216965034e-01f, 3.651741273e-01f,
    3.162277660e-01f, 2.738419634e-01f, 2.371373706e-01f, 2.053525026e-01f,
    1.778279410e-01f, 1.539926526e-01f, 1.333521432e-01f, 1.154781985e-01f,
    1.000000000e-01f, 8.659643234e-02f, 7.498942093e-02f, 6.493816316e-02f,
    5.623413252e-02f, 4.869675252e-02f, 4.216965034e-02f, 3.651741273e-02f,
    3.162277660e-02f, 2.738419634e-02f, 2.371373706e-02f, 2.053525026e-02f,
    1.778279410e-02f, 1.539926526e-02f, 1.333521432e-02f, 1.154781985e-02f,
    1.000000000e-02f, 8.659643234e-03f, 7.498942093e-03f, 6.493816316e-03f,
    5.623413252e-03f, 4.869675252e-03f, 4.216965034e-03f, 3.651741273e-03f,
    3.162277660e-03f, 2.738419634e-03f, 2.371373706e-03f, 2.053525026e-03f,
    1.778279410e-03f, 1.539926526e-03f, 1.333521432e-03f, 1.154781985e-03f,
    1.000000000e-03f, 8.659643234e-04f, 7.498942093e-04f, 6.493816316e-04f,
    5.623413252e-04f, 4.869675252e-04f, 4.216965034e-04f, 3.651741273e-04f,
    3.162277660e-04f, 2.738419634e-04f, 2.371373706e-04f, 2.053525026e-04f,
    1.778279410e-04f, 1.539926526e-04f, 1.333521432e-04f, 1.154781985e-04f,
};

__constant__ float kKitRope128Theta1e7[64] = {
    1.000000000e+00f, 7.773650302e-01f, 6.042963902e-01f, 4.697588817e-01f,
    3.651741273e-01f, 2.838735965e-01f, 2.206734069e-01f, 1.715437896e-01f,
    1.333521432e-01f, 1.036632928e-01f, 8.058421878e-02f, 6.264335367e-02f,
    4.869675252e-02f, 3.785515249e-02f, 2.942727176e-02f, 2.287573200e-02f,
    1.778279410e-02f, 1.382372227e-02f, 1.074607828e-02f, 8.353625470e-03f,
    6.493816316e-03f, 5.048065717e-03f, 3.924189758e-03f, 3.050527890e-03f,
    2.371373706e-03f, 1.843422992e-03f, 1.433012570e-03f, 1.113973860e-03f,
    8.659643234e-04f, 6.731703824e-04f, 5.232991147e-04f, 4.067944321e-04f,
    3.162277660e-04f, 2.458244069e-04f, 1.910952975e-04f, 1.485508017e-04f,
    1.154781985e-04f, 8.976871324e-05f, 6.978305849e-05f, 5.424690937e-05f,
    4.216965034e-05f, 3.278121151e-05f, 2.548296748e-05f, 1.980956779e-05f,
    1.539926526e-05f, 1.197085030e-05f, 9.305720409e-06f, 7.233941627e-06f,
    5.623413252e-06f, 4.371444813e-06f, 3.398208329e-06f, 2.641648320e-06f,
    2.053525026e-06f, 1.596338544e-06f, 1.240937761e-06f, 9.646616199e-07f,
    7.498942093e-07f, 5.829415347e-07f, 4.531583638e-07f, 3.522694651e-07f,
    2.738419634e-07f, 2.128751662e-07f, 1.654817100e-07f, 1.286396945e-07f,
};

// ---------------------------------------------------------------------------
// 1. Tap copy & compaction
// ---------------------------------------------------------------------------

__global__ void kit_tap_copy_kernel(const float* __restrict__ src,
                                    float* __restrict__ taps,
                                    uint32_t batch,
                                    uint32_t num_slots,
                                    uint32_t slot,
                                    uint32_t hidden) {
    const uint32_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || d >= hidden) return;
    taps[(static_cast<size_t>(b) * num_slots + slot) * hidden + d] = src[static_cast<size_t>(b) * hidden + d];
}

__global__ void kit_compact_taps_kernel(const float* __restrict__ src_taps,
                                        float* __restrict__ dst_taps,
                                        const DFlashCommitMeta* __restrict__ meta_dev,
                                        uint32_t max_rows,
                                        uint32_t row_floats) {
    const uint32_t row = blockIdx.y;
    if (row >= max_rows) return;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    ::extensa::pdl_wait();
    const uint32_t count = meta_dev->count;
    if (count == 0u || col >= row_floats) {
        ::extensa::pdl_trigger();
        return;
    }
    uint32_t src_row = 0u;
    if (row < count) {
        const uint64_t packed = meta_dev->path_packed;
        if (packed != 0ull) src_row = static_cast<uint32_t>((packed >> (8u * row)) & 0xFFull);
        else if (meta_dev->branch_b_start > 0u && row > 0u) src_row = meta_dev->branch_b_start + row - 1u;
        else src_row = row;
    }
    dst_taps[static_cast<size_t>(row) * row_floats + col] =
        src_taps[static_cast<size_t>(src_row) * row_floats + col];
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 2. Generalized RMSNorm & dynamic grouped temporal convolution (conv_k=2 or 4)
// ---------------------------------------------------------------------------

__global__ void kit_bf16_to_f32_rmsnorm_kernel(const uint16_t* __restrict__ in,
                                               const float* __restrict__ w,
                                               float* __restrict__ out_f32,
                                               float* __restrict__ out_norm,
                                               uint16_t* __restrict__ out_norm_f16,
                                               uint32_t cols,
                                               float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint16_t* ir = in + static_cast<size_t>(row) * cols;
    float* fr = out_f32 + static_cast<size_t>(row) * cols;
    float* nr = out_norm + static_cast<size_t>(row) * cols;
    uint16_t* nf = (out_norm_f16 != nullptr) ? (out_norm_f16 + static_cast<size_t>(row) * cols) : nullptr;

    ::extensa::pdl_wait();
    float sq = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        const float v = kit_bf16_to_f32(ir[c]);
        fr[c] = v;
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem[8];
    sq = kit_warp_sum(sq);
    if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 8u) ? smem[tid] : 0.0f;
        tot = kit_warp_sum(tot);
        if (tid == 0u) smem[0] = rsqrtf(tot / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (uint32_t c = tid; c < cols; c += 256u) {
        const float yv = fr[c] * inv * w[c];
        nr[c] = yv;
        if (nf != nullptr) nf[c] = kit_f32_to_f16(yv);
    }
    ::extensa::pdl_trigger();
}

__global__ void kit_rmsnorm_rows_kernel(const float* __restrict__ x,
                                        const float* __restrict__ w,
                                        float* __restrict__ out,
                                        uint16_t* __restrict__ out_f16,
                                        uint32_t cols,
                                        float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* xr = ::extensa::ops::detail::pdl_coherent(x) + static_cast<size_t>(row) * cols;
    float* yr = (out != nullptr) ? (out + static_cast<size_t>(row) * cols) : nullptr;
    uint16_t* yf = (out_f16 != nullptr) ? (out_f16 + static_cast<size_t>(row) * cols) : nullptr;

    ::extensa::pdl_wait();
    float sq = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        const float v = ::extensa::ops::detail::ld_coherent_f32(xr + c);
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem[8];
    sq = kit_warp_sum(sq);
    if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 8u) ? smem[tid] : 0.0f;
        tot = kit_warp_sum(tot);
        if (tid == 0u) smem[0] = rsqrtf(tot / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (uint32_t c = tid; c < cols; c += 256u) {
        const float yv = xr[c] * inv * w[c];
        if (yr != nullptr) yr[c] = yv;
        if (yf != nullptr) yf[c] = kit_f32_to_f16(yv);
    }
    ::extensa::pdl_trigger();
}

template <uint32_t ConvK>
__global__ void kit_dyn_conv_kernel(const float* __restrict__ x,
                                    const float* __restrict__ dyn,
                                    uint32_t ld_dyn,
                                    const float* __restrict__ base,
                                    float* __restrict__ out,
                                    uint16_t* __restrict__ out_f16,
                                    uint32_t T,
                                    uint32_t H,
                                    uint32_t group,
                                    uint32_t groups) {
    const uint32_t t = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= H) return;
    const uint32_t g = c / group;
    ::extensa::pdl_wait();
    const float* dt = ::extensa::ops::detail::pdl_coherent(dyn) + static_cast<size_t>(t) * ld_dyn;
    const float* xc = ::extensa::ops::detail::pdl_coherent(x);
    float acc = 0.0f;
#pragma unroll
    for (uint32_t tap = 0u; tap < ConvK; ++tap) {
        if (t >= tap) {
            const float k = base[static_cast<size_t>(tap) * H + c] +
                            ::extensa::ops::detail::ld_coherent_f32(dt + static_cast<size_t>(tap) * groups + g);
            acc = fmaf(k, ::extensa::ops::detail::ld_coherent_f32(xc + static_cast<size_t>(t - tap) * H + c), acc);
        }
    }
    const size_t oidx = static_cast<size_t>(t) * H + c;
    if (out != nullptr) out[oidx] = acc;
    if (out_f16 != nullptr) out_f16[oidx] = kit_f32_to_f16(acc);
    ::extensa::pdl_trigger();
}

template <uint32_t ConvK>
__global__ void kit_dyn_conv_add_rmsnorm_kernel(const float* __restrict__ x_conv,
                                                const float* __restrict__ dyn,
                                                uint32_t ld_dyn,
                                                const float* __restrict__ base,
                                                float* __restrict__ resid_inout,
                                                const float* __restrict__ ln_w,
                                                float* __restrict__ xn_out,
                                                uint16_t* __restrict__ xn_out_f16,
                                                uint32_t H,
                                                uint32_t group,
                                                uint32_t groups,
                                                float eps,
                                                uint32_t out_row_start) {
    const uint32_t t = out_row_start + blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* dt = dyn + static_cast<size_t>(t) * ld_dyn;
    const float* xc = ::extensa::ops::detail::pdl_coherent(x_conv);
    float* res_row = resid_inout + static_cast<size_t>(t) * H;
    float* xn_row = (xn_out != nullptr) ? (xn_out + static_cast<size_t>(blockIdx.x) * H) : nullptr;
    uint16_t* xn_f16_row = (xn_out_f16 != nullptr) ? (xn_out_f16 + static_cast<size_t>(blockIdx.x) * H) : nullptr;

    ::extensa::pdl_wait();
    float sq = 0.0f;
    for (uint32_t c = tid; c < H; c += 256u) {
        const uint32_t g = c / group;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t tap = 0u; tap < ConvK; ++tap) {
            if (t >= tap) {
                const float k = base[static_cast<size_t>(tap) * H + c] + dt[static_cast<size_t>(tap) * groups + g];
                acc = fmaf(k, ::extensa::ops::detail::ld_coherent_f32(xc + static_cast<size_t>(t - tap) * H + c), acc);
            }
        }
        const float rv = res_row[c] + acc;
        res_row[c] = rv;
        sq = fmaf(rv, rv, sq);
    }
    __shared__ float smem[8];
    sq = kit_warp_sum(sq);
    if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 8u) ? smem[tid] : 0.0f;
        tot = kit_warp_sum(tot);
        if (tid == 0u) smem[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (uint32_t c = tid; c < H; c += 256u) {
        const float yv = res_row[c] * inv * ln_w[c];
        if (xn_row != nullptr) xn_row[c] = yv;
        if (xn_f16_row != nullptr) xn_f16_row[c] = kit_f32_to_f16(yv);
    }
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 3. Self-contained NVFP4 (4/6, group=16) GEMV & Gate+Up+SwiGLU (B=1..16)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void kit_f16x2_from_e2m1x4(uint32_t w, uint32_t (&o)[4]) {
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
    const __half2_raw h0 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w & 0xFFu));
    const __half2_raw h1 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 8) & 0xFFu));
    const __half2_raw h2 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>((w >> 16) & 0xFFu));
    const __half2_raw h3 = ::extensa::ops::fp4x2_e2m1_to_halfraw2(static_cast<uint8_t>(w >> 24));
    o[0] = *reinterpret_cast<const uint32_t*>(&h0);
    o[1] = *reinterpret_cast<const uint32_t*>(&h1);
    o[2] = *reinterpret_cast<const uint32_t*>(&h2);
    o[3] = *reinterpret_cast<const uint32_t*>(&h3);
#endif
}

__device__ __forceinline__ void kit_nvfp4_mma_chunk128_f16in(
    float (&d)[4],
    const uint4& q0, uint16_t s0_pair,
    const uint4& q1, uint16_t s1_pair,
    const uint16_t* x_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __half2 s0_h2 = __half2(::extensa::ops::fp8x2_e4m3_to_halfraw2(s0_pair));
    const __half2 s1_h2 = __half2(::extensa::ops::fp8x2_e4m3_to_halfraw2(s1_pair));
    const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        kit_f16x2_from_e2m1x4(w0[w], a);
        kit_f16x2_from_e2m1x4(w1[w], b);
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
        if (x_ptr != nullptr) xv = ::extensa::ops::detail::ld_coherent_u4(x_ptr + w * 8u);
        ::extensa::ops::detail::mma_m16n8k16_f16(d, a[0], b[0], a[1], b[1], xv.x, xv.y);
        ::extensa::ops::detail::mma_m16n8k16_f16(d, a[2], b[2], a[3], b[3], xv.z, xv.w);
    }
#else
    (void) d; (void) q0; (void) s0_pair; (void) q1; (void) s1_pair; (void) x_ptr;
#endif
}

// Fast FP16-in TC NVFP4 GEMV supporting B = 1..16 via grid.y batch tiles of <= 8.
__global__ void __launch_bounds__(128, 6)
kit_nvfp4_gemv_f16tc_kernel(const uint8_t* __restrict__ w_data,
                            const uint8_t* __restrict__ w_gsc,
                            const float* __restrict__ w_rsc,
                            const uint16_t* __restrict__ x_f16,
                            float* __restrict__ y,
                            uint32_t total_batch,
                            uint32_t rows,
                            uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t b_base = blockIdx.y * 8u;
    const uint32_t batch = min(8u, total_batch - b_base);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const size_t row_d_bytes = static_cast<size_t>(cols >> 1);
    const size_t row_s_bytes = static_cast<size_t>(cols >> 4);
    const uint8_t* wd0 = w_data + static_cast<size_t>(r0_s) * row_d_bytes;
    const uint8_t* wd1 = w_data + static_cast<size_t>(r1_s) * row_d_bytes;
    const uint8_t* ws0 = w_gsc + static_cast<size_t>(r0_s) * row_s_bytes;
    const uint8_t* ws1 = w_gsc + static_cast<size_t>(r1_s) * row_s_bytes;
    const uint32_t n_kchunks = cols >> 7;

    const float sc0 = (warp == 0u && r0_ok) ? w_rsc[r0_s] : 0.0f;
    const float sc1 = (warp == 0u && r1_ok) ? w_rsc[r1_s] : 0.0f;

    ::extensa::pdl_wait();
    const uint16_t* x_coh = ::extensa::ops::detail::pdl_coherent(x_f16) + static_cast<size_t>(b_base) * cols;
    const uint16_t* x_g = (g < batch) ? (x_coh + static_cast<size_t>(g) * cols) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
        const uint32_t c = (kc << 2) + t;
        const uint4 q0 = *reinterpret_cast<const uint4*>(wd0 + (c << 4));
        const uint4 q1 = *reinterpret_cast<const uint4*>(wd1 + (c << 4));
        const uint16_t s0 = *reinterpret_cast<const uint16_t*>(ws0 + (c << 1));
        const uint16_t s1 = *reinterpret_cast<const uint16_t*>(ws1 + (c << 1));
        kit_nvfp4_mma_chunk128_f16in(d, q0, s0, q1, s1, x_g ? (x_g + (c << 5)) : nullptr);
    }

    __shared__ float s_red[4][4][32];
#pragma unroll
    for (uint32_t v = 0u; v < 4u; ++v) s_red[warp][v][lane] = d[v];
    __syncthreads();

    if (warp == 0u) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) s[v] += s_red[ww][v][lane];
        }
        const uint32_t col0 = 2u * t;
        const uint32_t col1 = col0 + 1u;
        float* yb = y + static_cast<size_t>(b_base) * rows;
        if (r0_ok) {
            if (col0 < batch) yb[static_cast<size_t>(col0) * rows + r0] = s[0] * sc0;
            if (col1 < batch) yb[static_cast<size_t>(col1) * rows + r0] = s[1] * sc0;
        }
        if (r1_ok) {
            if (col0 < batch) yb[static_cast<size_t>(col0) * rows + r1] = s[2] * sc1;
            if (col1 < batch) yb[static_cast<size_t>(col1) * rows + r1] = s[3] * sc1;
        }
    }
    ::extensa::pdl_trigger();
#else
    (void) w_data; (void) w_gsc; (void) w_rsc; (void) x_f16; (void) y; (void) total_batch; (void) rows; (void) cols;
#endif
}

// Fast FP16-in TC Fused Gate+Up+SwiGLU supporting B = 1..16 via grid.y batch tiles of <= 8.
__global__ void __launch_bounds__(128, 6)
kit_nvfp4_gate_up_swiglu_f16tc_kernel(const uint8_t* __restrict__ g_data,
                                      const uint8_t* __restrict__ g_gsc,
                                      const float* __restrict__ g_rsc,
                                      const uint8_t* __restrict__ u_data,
                                      const uint8_t* __restrict__ u_gsc,
                                      const float* __restrict__ u_rsc,
                                      const uint16_t* __restrict__ x_f16,
                                      float* __restrict__ out_f32,
                                      uint16_t* __restrict__ out_f16,
                                      uint32_t total_batch,
                                      uint32_t rows,
                                      uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t b_base = blockIdx.y * 8u;
    const uint32_t batch = min(8u, total_batch - b_base);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t row = blockIdx.x * 8u + g;
    const bool row_ok = (row < rows);
    const uint32_t row_s = row_ok ? row : (rows - 1u);

    const size_t row_d_off = static_cast<size_t>(row_s) * (cols >> 1);
    const size_t row_s_off = static_cast<size_t>(row_s) * (cols >> 4);
    const uint8_t* gd = g_data + row_d_off;
    const uint8_t* gs = g_gsc + row_s_off;
    const uint8_t* ud = u_data + row_d_off;
    const uint8_t* us = u_gsc + row_s_off;
    const uint32_t n_kchunks = cols >> 7;
    const float g_sc = (warp == 0u && row_ok) ? g_rsc[row_s] : 0.0f;
    const float u_sc = (warp == 0u && row_ok) ? u_rsc[row_s] : 0.0f;

    ::extensa::pdl_wait();
    const uint16_t* x_coh = ::extensa::ops::detail::pdl_coherent(x_f16) + static_cast<size_t>(b_base) * cols;
    const uint16_t* x_g = (g < batch) ? (x_coh + static_cast<size_t>(g) * cols) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t kc = warp; kc < n_kchunks; kc += 4u) {
        const uint32_t c = (kc << 2) + t;
        const uint4 qg = *reinterpret_cast<const uint4*>(gd + (c << 4));
        const uint4 qu = *reinterpret_cast<const uint4*>(ud + (c << 4));
        const uint16_t sg = *reinterpret_cast<const uint16_t*>(gs + (c << 1));
        const uint16_t su = *reinterpret_cast<const uint16_t*>(us + (c << 1));
        kit_nvfp4_mma_chunk128_f16in(d, qg, sg, qu, su, x_g ? (x_g + (c << 5)) : nullptr);
    }

    __shared__ float s_red[4][4][32];
#pragma unroll
    for (uint32_t v = 0u; v < 4u; ++v) s_red[warp][v][lane] = d[v];
    __syncthreads();

    if (warp == 0u && row_ok) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t ww = 0u; ww < 4u; ++ww) {
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) s[v] += s_red[ww][v][lane];
        }
        const uint32_t col0 = 2u * t;
        const uint32_t col1 = col0 + 1u;
        if (col0 < batch) {
            const float gv = s[0] * g_sc;
            const float uv = s[2] * u_sc;
            const float yv = (gv / (1.0f + expf(-gv))) * uv;
            const size_t oidx = static_cast<size_t>(b_base + col0) * rows + row;
            if (out_f32 != nullptr) out_f32[oidx] = yv;
            if (out_f16 != nullptr) out_f16[oidx] = kit_f32_to_f16(yv);
        }
        if (col1 < batch) {
            const float gv = s[1] * g_sc;
            const float uv = s[3] * u_sc;
            const float yv = (gv / (1.0f + expf(-gv))) * uv;
            const size_t oidx = static_cast<size_t>(b_base + col1) * rows + row;
            if (out_f32 != nullptr) out_f32[oidx] = yv;
            if (out_f16 != nullptr) out_f16[oidx] = kit_f32_to_f16(yv);
        }
    }
    ::extensa::pdl_trigger();
#else
    (void) g_data; (void) g_gsc; (void) g_rsc; (void) u_data; (void) u_gsc; (void) u_rsc;
    (void) x_f16; (void) out_f32; (void) out_f16; (void) total_batch; (void) rows; (void) cols;
#endif
}

// Portable FP32 SIMT NVFP4 GEMV fallback (sm_61..sm_120a, any batch, cols % 16 == 0, 0 local spills).
__global__ void __launch_bounds__(128, 4)
kit_nvfp4_gemv_simt_kernel(const uint8_t* __restrict__ w_data,
                           const uint8_t* __restrict__ w_gsc,
                           const float* __restrict__ w_rsc,
                           const float* __restrict__ x_f32,
                           float* __restrict__ y,
                           uint32_t batch,
                           uint32_t rows,
                           uint32_t cols) {
    const uint32_t b = blockIdx.y;
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (b >= batch || row >= rows) return;

    const uint32_t n_groups = cols >> 4;
    const uint8_t* wd = w_data + static_cast<size_t>(row) * (cols >> 1);
    const uint8_t* ws = w_gsc + static_cast<size_t>(row) * n_groups;
    const float* xr = x_f32 + static_cast<size_t>(b) * cols;

    float acc = 0.0f;
    for (uint32_t g = lane; g < n_groups; g += 32u) {
        const float gs = __half2float(__half(::extensa::ops::fp8_e4m3_to_halfraw(ws[g])));
        const uint8_t* gp = wd + static_cast<size_t>(g) * 8u;
        const float* xp = xr + static_cast<size_t>(g) * 16u;
        float gdot = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint8_t byte = gp[i];
            gdot = fmaf(kit_e2m1_to_f32(byte & 0xFu), xp[2u * i], gdot);
            gdot = fmaf(kit_e2m1_to_f32(byte >> 4), xp[2u * i + 1u], gdot);
        }
        acc = fmaf(gdot, gs, acc);
    }
    acc = kit_warp_sum(acc);
    if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = acc * w_rsc[row];
}

__global__ void __launch_bounds__(128, 4)
kit_nvfp4_gate_up_swiglu_simt_kernel(const uint8_t* __restrict__ g_data,
                                     const uint8_t* __restrict__ g_gsc,
                                     const float* __restrict__ g_rsc,
                                     const uint8_t* __restrict__ u_data,
                                     const uint8_t* __restrict__ u_gsc,
                                     const float* __restrict__ u_rsc,
                                     const float* __restrict__ x_f32,
                                     float* __restrict__ out_f32,
                                     uint16_t* __restrict__ out_f16,
                                     uint32_t batch,
                                     uint32_t rows,
                                     uint32_t cols) {
    const uint32_t b = blockIdx.y;
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (b >= batch || row >= rows) return;

    const uint32_t n_groups = cols >> 4;
    const uint8_t* gd = g_data + static_cast<size_t>(row) * (cols >> 1);
    const uint8_t* gs_p = g_gsc + static_cast<size_t>(row) * n_groups;
    const uint8_t* ud = u_data + static_cast<size_t>(row) * (cols >> 1);
    const uint8_t* us_p = u_gsc + static_cast<size_t>(row) * n_groups;
    const float* xr = x_f32 + static_cast<size_t>(b) * cols;

    float ga = 0.0f, ua = 0.0f;
    for (uint32_t g = lane; g < n_groups; g += 32u) {
        const float gs = __half2float(__half(::extensa::ops::fp8_e4m3_to_halfraw(gs_p[g])));
        const float us = __half2float(__half(::extensa::ops::fp8_e4m3_to_halfraw(us_p[g])));
        const uint8_t* gp = gd + static_cast<size_t>(g) * 8u;
        const uint8_t* up = ud + static_cast<size_t>(g) * 8u;
        const float* xp = xr + static_cast<size_t>(g) * 16u;
        float gd_sum = 0.0f, ud_sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float x0 = xp[2u * i];
            const float x1 = xp[2u * i + 1u];
            const uint8_t gb = gp[i];
            const uint8_t ub = up[i];
            gd_sum = fmaf(kit_e2m1_to_f32(gb & 0xFu), x0, gd_sum);
            gd_sum = fmaf(kit_e2m1_to_f32(gb >> 4), x1, gd_sum);
            ud_sum = fmaf(kit_e2m1_to_f32(ub & 0xFu), x0, ud_sum);
            ud_sum = fmaf(kit_e2m1_to_f32(ub >> 4), x1, ud_sum);
        }
        ga = fmaf(gd_sum, gs, ga);
        ua = fmaf(ud_sum, us, ua);
    }
    ga = kit_warp_sum(ga);
    ua = kit_warp_sum(ua);
    if (lane == 0u) {
        const float gv = ga * g_rsc[row];
        const float uv = ua * u_rsc[row];
        const float yv = (gv / (1.0f + expf(-gv))) * uv;
        const size_t oidx = static_cast<size_t>(b) * rows + row;
        if (out_f32 != nullptr) out_f32[oidx] = yv;
        if (out_f16 != nullptr) out_f16[oidx] = kit_f32_to_f16(yv);
    }
}

// ---------------------------------------------------------------------------
// 4. QK RMSNorm + RoPE (optional no_rope!) + BF16/INT8 KV Ring Write & SWA GQA
// ---------------------------------------------------------------------------

template <bool Int8Ring>
__global__ void kit_qk_rope_ring_write_kernel(const float* __restrict__ q_in,
                                              const float* __restrict__ k_in,
                                              const float* __restrict__ v_in,
                                              const float* __restrict__ q_norm,
                                              const float* __restrict__ k_norm,
                                              float* __restrict__ q_out,
                                              uint16_t* __restrict__ ring_k,
                                              uint16_t* __restrict__ ring_v,
                                              uint16_t* __restrict__ ring_k_sc,
                                              uint16_t* __restrict__ ring_v_sc,
                                              int32_t pos0_val,
                                              const int32_t* __restrict__ pos0_dev,
                                              uint32_t ring_cap,
                                              uint32_t n_q,
                                              uint32_t n_kv,
                                              uint32_t head_dim,
                                              float eps,
                                              float neg_log_theta,
                                              int theta_kind,
                                              bool apply_rope,
                                              uint32_t kv_row_stride,
                                              const uint32_t* __restrict__ count_dev) {
    const uint32_t h_all = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (d >= head_dim) return;

    const bool is_q = (h_all < n_q);
    const uint32_t h = is_q ? h_all : (h_all - n_q);
    const float* nw = is_q ? q_norm : k_norm;
    const float nw_d = nw[d];

    ::extensa::pdl_wait();
    if (count_dev != nullptr && t >= *count_dev) {
        ::extensa::pdl_trigger();
        return;
    }
    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t pos = pos0 + static_cast<int32_t>(t);
    const uint32_t half = head_dim >> 1;
    const size_t kv_stride = (kv_row_stride > 0u) ? static_cast<size_t>(kv_row_stride)
                                                  : (static_cast<size_t>(n_kv) * head_dim);
    const float* src = is_q ? (q_in + (static_cast<size_t>(t) * n_q + h) * head_dim)
                            : (k_in + static_cast<size_t>(t) * kv_stride + static_cast<size_t>(h) * head_dim);

    __shared__ float s_vec[128];
    const float val = src[d];
    __shared__ float smem[4];
    float sq = kit_warp_sum(val * val);
    if ((d & 31u) == 0u) smem[d >> 5] = sq;
    __syncthreads();
    if (d < 32u) {
        float tot = (d < 4u) ? smem[d] : 0.0f;
        tot = kit_warp_sum(tot);
        if (d == 0u) smem[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    s_vec[d] = val * smem[0] * nw_d;
    __syncthreads();

    float rot = s_vec[d];
    if (apply_rope) {
        const uint32_t p = (d < half) ? d : (d - half);
        double inv_f = 0.0;
        if (head_dim == 128u && theta_kind == 1) {
            inv_f = static_cast<double>(kKitRope128Theta1e4[p]);
        } else if (head_dim == 128u && theta_kind == 2) {
            inv_f = static_cast<double>(kKitRope128Theta1e7[p]);
        } else {
            inv_f = static_cast<double>(__expf(neg_log_theta * (2.0f * static_cast<float>(p) / static_cast<float>(head_dim))));
        }
        const double ang = static_cast<double>(pos) * inv_f;
        constexpr double kInvTwoPi = 0.15915494309189533577;
        constexpr double kTwoPi = 6.28318530717958623200;
        const double turns = rint(ang * kInvTwoPi);
        const float ang_red = static_cast<float>(ang - turns * kTwoPi);
        float c = 1.0f, s = 0.0f;
        __sincosf(ang_red, &s, &c);
        const float x0 = s_vec[p];
        const float x1 = s_vec[p + half];
        rot = (d < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[(static_cast<size_t>(t) * n_q + h) * head_dim + d] = rot;
    } else {
        const uint32_t cell = static_cast<uint32_t>(pos) % ring_cap;
        const size_t head_slot = static_cast<size_t>(cell) * n_kv + h;
        const size_t ring_off = head_slot * head_dim + d;
        const float vval = v_in[static_cast<size_t>(t) * kv_stride + static_cast<size_t>(h) * head_dim + d];
        if constexpr (Int8Ring) {
            float k_am = kit_warp_max(fabsf(rot));
            float v_am = kit_warp_max(fabsf(vval));
            __shared__ float s_kam[4];
            __shared__ float s_vam[4];
            if ((d & 31u) == 0u) {
                s_kam[d >> 5] = k_am;
                s_vam[d >> 5] = v_am;
            }
            __syncthreads();
            const float kam = fmaxf(fmaxf(s_kam[0], s_kam[1]), fmaxf(s_kam[2], s_kam[3]));
            const float vam = fmaxf(fmaxf(s_vam[0], s_vam[1]), fmaxf(s_vam[2], s_vam[3]));
            const float k_sc = (kam > 1e-30f) ? (kam / 127.0f) : 0.0f;
            const float v_sc = (vam > 1e-30f) ? (vam / 127.0f) : 0.0f;
            const float k_inv = (kam > 1e-30f) ? (127.0f / kam) : 0.0f;
            const float v_inv = (vam > 1e-30f) ? (127.0f / vam) : 0.0f;
            reinterpret_cast<int8_t*>(ring_k)[ring_off] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(rot * k_inv))));
            reinterpret_cast<int8_t*>(ring_v)[ring_off] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vval * v_inv))));
            if (d == 0u) {
                ring_k_sc[head_slot] = kit_f32_to_f16(k_sc);
                ring_v_sc[head_slot] = kit_f32_to_f16(v_sc);
            }
        } else {
            ring_k[ring_off] = kit_f32_to_bf16(rot);
            ring_v[ring_off] = kit_f32_to_bf16(vval);
        }
    }
    ::extensa::pdl_trigger();
}

template <bool Int8Ring>
__global__ void __launch_bounds__(128, 4)
kit_sliding_window_gqa_kernel(const float* __restrict__ q,
                              const uint16_t* __restrict__ ring_k,
                              const uint16_t* __restrict__ ring_v,
                              const uint16_t* __restrict__ ring_k_sc,
                              const uint16_t* __restrict__ ring_v_sc,
                              float* __restrict__ out,
                              uint16_t* __restrict__ out_f16,
                              uint32_t T,
                              int32_t pos0_val,
                              const int32_t* __restrict__ pos0_dev,
                              uint32_t window,
                              uint32_t ring_cap,
                              bool causal,
                              uint32_t n_q,
                              uint32_t n_kv,
                              uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t kv_h = h / (n_q / n_kv);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float* qh = q + (static_cast<size_t>(t) * n_q + h) * head_dim;
    const float4 qv = reinterpret_cast<const float4*>(qh)[lane];

    ::extensa::pdl_wait();
    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t p_q = pos0 + static_cast<int32_t>(t);
    const int32_t block_end = pos0 + static_cast<int32_t>(T);
    const uint32_t eff_win = (window > 0u) ? window : ring_cap;
    const int32_t hi = causal ? (p_q + 1) : block_end;
    int32_t lo = (p_q + 1 > static_cast<int32_t>(eff_win)) ? (p_q + 1 - static_cast<int32_t>(eff_win)) : 0;
    const int32_t ring_lo = block_end - static_cast<int32_t>(ring_cap);
    if (lo < ring_lo) lo = ring_lo;

    float w_max = -FLT_MAX;
    float w_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int32_t p = lo + static_cast<int32_t>(warp); p < hi; p += 4) {
        const uint32_t cell = static_cast<uint32_t>(p) % ring_cap;
        const size_t head_slot = static_cast<size_t>(cell) * n_kv + kv_h;
        const size_t base_off = head_slot * head_dim;
        float2 k01, k23, v01, v23;
        if constexpr (Int8Ring) {
            const float ksc = kit_f16_to_f32(ring_k_sc[head_slot]);
            const float vsc = kit_f16_to_f32(ring_v_sc[head_slot]);
            const int32_t kp = reinterpret_cast<const int32_t*>(reinterpret_cast<const int8_t*>(ring_k) + base_off)[lane];
            const int32_t vp = reinterpret_cast<const int32_t*>(reinterpret_cast<const int8_t*>(ring_v) + base_off)[lane];
            k01 = make_float2(static_cast<float>(static_cast<int8_t>(kp & 0xFF)) * ksc,
                              static_cast<float>(static_cast<int8_t>((kp >> 8) & 0xFF)) * ksc);
            k23 = make_float2(static_cast<float>(static_cast<int8_t>((kp >> 16) & 0xFF)) * ksc,
                              static_cast<float>(static_cast<int8_t>((kp >> 24) & 0xFF)) * ksc);
            v01 = make_float2(static_cast<float>(static_cast<int8_t>(vp & 0xFF)) * vsc,
                              static_cast<float>(static_cast<int8_t>((vp >> 8) & 0xFF)) * vsc);
            v23 = make_float2(static_cast<float>(static_cast<int8_t>((vp >> 16) & 0xFF)) * vsc,
                              static_cast<float>(static_cast<int8_t>((vp >> 24) & 0xFF)) * vsc);
        } else {
            const uint2 kb = reinterpret_cast<const uint2*>(ring_k + base_off)[lane];
            k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.x));
            k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.y));
            const uint2 vb = reinterpret_cast<const uint2*>(ring_v + base_off)[lane];
            v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
            v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));
        }

        float dot = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
        dot = kit_warp_sum(dot) * scale;
        const float new_max = fmaxf(w_max, dot);
        const float corr = expf(w_max - new_max);
        const float wgt = expf(dot - new_max);
        w_sum = w_sum * corr + wgt;
        acc0 = acc0 * corr + wgt * v01.x;
        acc1 = acc1 * corr + wgt * v01.y;
        acc2 = acc2 * corr + wgt * v23.x;
        acc3 = acc3 * corr + wgt * v23.y;
        w_max = new_max;
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][128];
    if (lane == 0u) {
        s_max[warp] = w_max;
        s_sum[warp] = w_sum;
    }
    s_acc[warp][lane * 4u + 0u] = acc0;
    s_acc[warp][lane * 4u + 1u] = acc1;
    s_acc[warp][lane * 4u + 2u] = acc2;
    s_acc[warp][lane * 4u + 3u] = acc3;
    __syncthreads();

    const float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float g_sum = 0.0f;
    float g_val = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_sum[w] > 0.0f) {
            const float f = expf(s_max[w] - g_max);
            g_sum += s_sum[w] * f;
            g_val += s_acc[w][tid] * f;
        }
    }
    const float res = (g_sum > 0.0f) ? (g_val / g_sum) : 0.0f;
    const size_t oidx = (static_cast<size_t>(t) * n_q + h) * head_dim + tid;
    if (out != nullptr) out[oidx] = res;
    if (out_f16 != nullptr) out_f16[oidx] = kit_f32_to_f16(res);
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 5. 2-Stage Shared-Memory Top-K LogProbs (supports K <= 64 + 1024 OOV supplement)
// ---------------------------------------------------------------------------

constexpr uint32_t kKitTopkChunk = 2048u;
constexpr uint32_t kKitTopkMaxK = 64u;
constexpr uint32_t kKitTopkStride = 2u + 2u * kKitTopkMaxK;

__device__ __forceinline__ bool kit_topk_better(float v, int32_t i, float bv, int32_t bi) {
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ bool kit_topk_after(float v, int32_t i, float pv, int32_t pi) {
    return v < pv || (v == pv && i > pi);
}

__device__ __forceinline__ void kit_block_best_256(float& bv, int32_t& bi, float* s_v, int32_t* s_i, uint32_t tid) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
        if (kit_topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31u) == 0u) {
        s_v[tid >> 5] = bv;
        s_i[tid >> 5] = bi;
    }
    __syncthreads();
    bv = s_v[0];
    bi = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (kit_topk_better(s_v[w], s_i[w], bv, bi)) { bv = s_v[w]; bi = s_i[w]; }
    }
    __syncthreads();
}

__global__ void kit_topk_chunk_kernel(const float* __restrict__ logits,
                                      uint32_t vocab,
                                      uint32_t total_vocab,
                                      const float* __restrict__ sp_logits,
                                      uint32_t sp_count,
                                      const int32_t* __restrict__ sp_ids,
                                      const uint32_t* __restrict__ sp_count_dev,
                                      uint32_t top_k,
                                      uint32_t n_lo_chunks,
                                      uint32_t n_chunks,
                                      float* __restrict__ scratch,
                                      float output_multiplier) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const bool is_sp = (sp_logits != nullptr && chunk == n_lo_chunks);
    const uint32_t i0 = is_sp ? 0u : (chunk * kKitTopkChunk);
    ::extensa::pdl_wait();
    const uint32_t n = is_sp
        ? ((sp_count_dev != nullptr) ? min(sp_count, *sp_count_dev) : sp_count)
        : ((i0 + kKitTopkChunk <= vocab) ? kKitTopkChunk : (vocab - i0));
    const float* src = is_sp
        ? (sp_logits + static_cast<size_t>(row) * sp_count)
        : (logits + static_cast<size_t>(row) * vocab + i0);
    float* part = scratch + (static_cast<size_t>(row) * n_chunks + chunk) * kKitTopkStride;

    if (n == 0u) {
        if (tid == 0u) {
            part[0] = -FLT_MAX;
            part[1] = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                reinterpret_cast<int32_t*>(part)[2u + k] = -1;
                part[2u + kKitTopkMaxK + k] = -FLT_MAX;
            }
        }
        ::extensa::pdl_trigger();
        return;
    }

    __shared__ float s_x[kKitTopkChunk];
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];

    float mx = -FLT_MAX;
    for (uint32_t i = tid; i < n; i += 256u) {
        bool valid = true;
        if (is_sp && sp_ids != nullptr) {
            const int32_t sid = sp_ids[i];
            valid = (sid >= static_cast<int32_t>(vocab) && static_cast<uint32_t>(sid) < total_vocab);
        }
        const float v = valid ? (src[i] * output_multiplier) : -FLT_MAX;
        s_x[i] = v;
        if (valid) mx = fmaxf(mx, v);
    }
    int32_t dummy = 0;
    kit_block_best_256(mx, dummy, s_v, s_i, tid);

    float sum = 0.0f;
    if (mx > -FLT_MAX * 0.5f) {
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = s_x[i];
            if (v > -FLT_MAX * 0.5f) sum += expf(v - mx);
        }
    }
    sum = kit_warp_sum(sum);
    if ((tid & 31u) == 0u) s_v[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        part[0] = mx;
        part[1] = tot;
    }
    __syncthreads();

    float pv = FLT_MAX;
    int32_t pi = -1;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = s_x[i];
            if (v <= -FLT_MAX * 0.5f) continue;
            const int32_t idx = (is_sp && sp_ids != nullptr) ? sp_ids[i] : static_cast<int32_t>(i0 + i);
            if (kit_topk_after(v, idx, pv, pi) && kit_topk_better(v, idx, bv, bi)) {
                bv = v;
                bi = idx;
            }
        }
        kit_block_best_256(bv, bi, s_v, s_i, tid);
        if (tid == 0u) {
            reinterpret_cast<int32_t*>(part)[2u + k] = (bv > -FLT_MAX * 0.5f) ? bi : -1;
            part[2u + kKitTopkMaxK + k] = bv;
        }
        pv = bv;
        pi = bi;
    }
    ::extensa::pdl_trigger();
}

__global__ void kit_topk_merge_kernel(uint32_t vocab,
                                      uint32_t top_k,
                                      uint32_t n_chunks,
                                      const float* __restrict__ scratch,
                                      int32_t* __restrict__ out_ids,
                                      float* __restrict__ out_lp,
                                      float* __restrict__ out_lse) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* parts = scratch + static_cast<size_t>(row) * n_chunks * kKitTopkStride;

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_lse;

    ::extensa::pdl_wait();
    float mx = -FLT_MAX;
    for (uint32_t c = tid; c < n_chunks; c += 256u) {
        mx = fmaxf(mx, parts[static_cast<size_t>(c) * kKitTopkStride]);
    }
    int32_t dummy = 0;
    kit_block_best_256(mx, dummy, s_v, s_i, tid);

    float sum = 0.0f;
    for (uint32_t c = tid; c < n_chunks; c += 256u) {
        const float cmx = parts[static_cast<size_t>(c) * kKitTopkStride];
        const float csum = parts[static_cast<size_t>(c) * kKitTopkStride + 1u];
        if (csum > 0.0f) sum += csum * expf(cmx - mx);
    }
    sum = kit_warp_sum(sum);
    if ((tid & 31u) == 0u) s_v[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        s_lse = mx + logf(tot);
        if (out_lse != nullptr) out_lse[row] = s_lse;
    }
    __syncthreads();
    const float lse = s_lse;

    const uint32_t total_cands = n_chunks * top_k;
    float pv = FLT_MAX;
    int32_t pi = -1;
    for (uint32_t j = 0u; j < top_k; ++j) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (uint32_t idx = tid; idx < total_cands; idx += 256u) {
            const uint32_t c = idx / top_k;
            const uint32_t k = idx - c * top_k;
            const float* part = parts + static_cast<size_t>(c) * kKitTopkStride;
            const int32_t id = reinterpret_cast<const int32_t*>(part)[2u + k];
            const float v = part[2u + kKitTopkMaxK + k];
            if (id >= 0 && static_cast<uint32_t>(id) < vocab &&
                kit_topk_after(v, id, pv, pi) && kit_topk_better(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
        kit_block_best_256(bv, bi, s_v, s_i, tid);
        if (tid == 0u) {
            out_ids[static_cast<size_t>(row) * top_k + j] = bi;
            out_lp[static_cast<size_t>(row) * top_k + j] = bv - lse;
        }
        pv = bv;
        pi = bi;
    }
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 6. GPU Lazy Rank-256 Candidate Selector & Stochastic Sampler (top_k <= 64!)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float kit_dot8_bf16_u4(const uint4 raw, const float* __restrict__ s_ph, uint32_t r0) {
    float dot = 0.0f;
    dot = fmaf(s_ph[r0 + 0u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.x & 0xFFFFu))), dot);
    dot = fmaf(s_ph[r0 + 1u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.x >> 16))), dot);
    dot = fmaf(s_ph[r0 + 2u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.y & 0xFFFFu))), dot);
    dot = fmaf(s_ph[r0 + 3u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.y >> 16))), dot);
    dot = fmaf(s_ph[r0 + 4u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.z & 0xFFFFu))), dot);
    dot = fmaf(s_ph[r0 + 5u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.z >> 16))), dot);
    dot = fmaf(s_ph[r0 + 6u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.w & 0xFFFFu))), dot);
    dot = fmaf(s_ph[r0 + 7u], __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(raw.w >> 16))), dot);
    return dot;
}

__global__ void __launch_bounds__(512, 1)
kit_lazy_select_kernel(const int32_t* __restrict__ cand_ids,
                       const float* __restrict__ cand_lp,
                       const float* __restrict__ sel_h,
                       const uint16_t* __restrict__ pred_cb,
                       const uint16_t* __restrict__ succ_cb,
                       const int32_t* __restrict__ anchor_tok_dev,
                       uint32_t n_pos,
                       uint32_t top_k,
                       uint32_t vocab_size,
                       int32_t* __restrict__ out_tokens,
                       float* __restrict__ out_probs,
                       float* __restrict__ out_conf) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ float s_ph[256];
    __shared__ float s_score[DraftPosDist::kMaxK];
    __shared__ float s_lp[DraftPosDist::kMaxK];
    __shared__ int32_t s_cid[DraftPosDist::kMaxK];
    __shared__ int32_t s_prev;

    ::extensa::pdl_wait();
    int32_t prev = *anchor_tok_dev;

    for (uint32_t p = 0u; p < n_pos; ++p) {
        if (tid < 256u) {
            const uint32_t prev_u =
                (prev >= 0 && static_cast<uint32_t>(prev) < vocab_size) ? static_cast<uint32_t>(prev) : 0u;
            s_ph[tid] = __bfloat162float(__ushort_as_bfloat16(pred_cb[static_cast<size_t>(prev_u) * 256u + tid])) *
                        sel_h[static_cast<size_t>(p) * 256u + tid];
        }
        __syncthreads();

        for (uint32_t c = warp; c < top_k; c += 16u) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * top_k + c];
            const uint32_t cid_u =
                (cid >= 0 && static_cast<uint32_t>(cid) < vocab_size) ? static_cast<uint32_t>(cid) : 0u;
            const uint4 raw = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid_u) * 256u)[lane];
            const float dot = kit_warp_sum(kit_dot8_bf16_u4(raw, s_ph, lane * 8u));
            if (lane == 0u) {
                const float lp = cand_lp[static_cast<size_t>(p) * top_k + c];
                s_score[c] = lp + dot;
                s_lp[c] = lp;
                s_cid[c] = cid;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float best_score = -FLT_MAX;
            float best_lp = -10.0f;
            int32_t best_id = s_cid[0];
            for (uint32_t c = 0u; c < top_k; ++c) {
                if (s_score[c] > best_score) {
                    best_score = s_score[c];
                    best_lp = s_lp[c];
                    best_id = s_cid[c];
                }
            }
            out_tokens[p] = best_id;
            if (out_probs != nullptr) out_probs[p] = expf(fminf(0.0f, best_lp));
            if (out_conf != nullptr) {
                float z = 0.0f;
                for (uint32_t c = 0u; c < top_k; ++c) z += expf(s_score[c] - best_score);
                out_conf[p] = (z > 0.0f) ? (1.0f / z) : 1.0f;
            }
            s_prev = best_id;
        }
        __syncthreads();
        prev = s_prev;
    }
    ::extensa::pdl_trigger();
}

__global__ void __launch_bounds__(512, 1)
kit_lazy_sample_kernel(const int32_t* __restrict__ cand_ids,
                       const float* __restrict__ cand_lp,
                       const float* __restrict__ sel_h,
                       const uint16_t* __restrict__ pred_cb,
                       const uint16_t* __restrict__ succ_cb,
                       const int32_t* __restrict__ anchor_tok_dev,
                       const DraftStochParams* __restrict__ params,
                       uint32_t n_pos,
                       uint32_t cand_stride,
                       uint32_t vocab_size,
                       int32_t* __restrict__ out_tokens,
                       float* __restrict__ out_probs,
                       float* __restrict__ out_conf,
                       DraftPosDist* __restrict__ out_dists) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ float s_ph[256];
    __shared__ float s_score[DraftPosDist::kMaxK];
    __shared__ float s_lp[DraftPosDist::kMaxK];
    __shared__ int32_t s_cid[DraftPosDist::kMaxK];
    __shared__ float s_probs_nom[DraftPosDist::kMaxK];
    __shared__ float s_probs[DraftPosDist::kMaxK];
    __shared__ float s_wred[2];
    __shared__ float s_Hp;
    __shared__ uint32_t s_cut;
    __shared__ int32_t s_prev;

    ::extensa::pdl_wait();
    const uint32_t eff_k = min(max(params->eff_k, 1u), min(cand_stride, DraftPosDist::kMaxK));
    const float target_t = fmaxf(params->target_temp, 1e-4f);
    const float inv_target_t = 1.0f / target_t;
    int32_t prev = *anchor_tok_dev;

    for (uint32_t p = 0u; p < n_pos; ++p) {
        if (tid < 256u) {
            const uint32_t prev_u =
                (prev >= 0 && static_cast<uint32_t>(prev) < vocab_size) ? static_cast<uint32_t>(prev) : 0u;
            s_ph[tid] = __bfloat162float(__ushort_as_bfloat16(pred_cb[static_cast<size_t>(prev_u) * 256u + tid])) *
                        sel_h[static_cast<size_t>(p) * 256u + tid];
        }
        __syncthreads();

        for (uint32_t c = warp; c < eff_k; c += 16u) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * cand_stride + c];
            const uint32_t cid_u =
                (cid >= 0 && static_cast<uint32_t>(cid) < vocab_size) ? static_cast<uint32_t>(cid) : 0u;
            const uint4 raw = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid_u) * 256u)[lane];
            const float dot = kit_warp_sum(kit_dot8_bf16_u4(raw, s_ph, lane * 8u));
            if (lane == 0u) {
                const float lp = cand_lp[static_cast<size_t>(p) * cand_stride + c];
                s_score[c] = lp + dot;
                s_lp[c] = lp;
                s_cid[c] = cid;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            for (uint32_t i = 1u; i < eff_k; ++i) {
                const float ks = s_score[i];
                const float klp = s_lp[i];
                const int32_t ki = s_cid[i];
                uint32_t j = i;
                while (j > 0u && (s_score[j - 1u] < ks || (s_score[j - 1u] == ks && s_cid[j - 1u] > ki))) {
                    s_score[j] = s_score[j - 1u];
                    s_lp[j] = s_lp[j - 1u];
                    s_cid[j] = s_cid[j - 1u];
                    --j;
                }
                s_score[j] = ks;
                s_lp[j] = klp;
                s_cid[j] = ki;
            }
        }
        __syncthreads();

        const float max_s = s_score[0];
        if (tid < 64u) {
            const float ex = (tid < eff_k) ? expf((s_score[tid] - max_s) * inv_target_t) : 0.0f;
            if (tid < eff_k) s_probs_nom[tid] = ex;
            const float ws = kit_warp_sum(ex);
            if (lane == 0u) s_wred[warp] = ws;
        }
        __syncthreads();
        if (tid < 64u) {
            const float sum_nom = s_wred[0] + s_wred[1];
            const float inv_nom = (sum_nom > 0.0f) ? (1.0f / sum_nom) : (1.0f / static_cast<float>(eff_k));
            float h_i = 0.0f;
            if (tid < eff_k) {
                const float pi = s_probs_nom[tid] * inv_nom;
                if (pi > 1e-7f) h_i = -pi * logf(pi);
            }
            const float wh = kit_warp_sum(h_i);
            if (lane == 0u) s_wred[warp] = wh;
        }
        __syncthreads();
        if (tid < 64u) {
            const float H_p = s_wred[0] + s_wred[1];
            if (tid == 0u) s_Hp = H_p;
            const float fm = params->fixed_mult;
            const float mult = (fm > 0.0f)
                                   ? fminf(2.0f, fmaxf(0.1f, fm))
                                   : fminf(1.25f, fmaxf(0.35f, (H_p < 1.2f) ? params->beta_low_h : params->beta_high_h));
            const float inv_dt = 1.0f / fmaxf(mult * target_t, 1e-4f);
            const float ex = (tid < eff_k) ? expf((s_score[tid] - max_s) * inv_dt) : 0.0f;
            if (tid < eff_k) s_probs[tid] = ex;
            const float ws = kit_warp_sum(ex);
            if (lane == 0u) s_wred[warp] = ws;
        }
        __syncthreads();
        if (tid < eff_k) {
            const float sum_p = s_wred[0] + s_wred[1];
            const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / static_cast<float>(eff_k));
            s_probs[tid] *= inv_sum;
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t cut = eff_k;
            if (params->top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    cum += s_probs[i];
                    if (cum >= params->top_p) {
                        cut = i + 1u;
                        break;
                    }
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < cut; ++i) nsum += s_probs[i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < cut; ++i) s_probs[i] *= inv_n;
                }
            }
            s_cut = cut;
            if (out_dists != nullptr) {
                out_dists[p].count = cut;
                out_dists[p].raw_count = eff_k;
                out_dists[p].entropy = s_Hp;
            }
            const uint32_t sample_pos = static_cast<uint32_t>(params->base_pos + 1 + static_cast<int32_t>(p));
            float draw = ops::philox_u01(params->seed, sample_pos, ops::kPhiloxDraft);
            uint32_t pick = cut - 1u;
            for (uint32_t i = 0u; i < cut; ++i) {
                draw -= s_probs[i];
                if (draw <= 0.0f) {
                    pick = i;
                    break;
                }
            }
            out_tokens[p] = s_cid[pick];
            if (out_probs != nullptr) out_probs[p] = expf(fminf(0.0f, s_lp[pick]));
            if (out_conf != nullptr) out_conf[p] = s_probs[pick];
            s_prev = s_cid[pick];
        }
        __syncthreads();
        if (out_dists != nullptr) {
            if (tid < s_cut) {
                out_dists[p].ids[tid] = s_cid[tid];
                out_dists[p].probs[tid] = s_probs[tid];
            }
            if (tid < eff_k) {
                out_dists[p].raw_ids[tid] = s_cid[tid];
                out_dists[p].raw_scores[tid] = s_score[tid];
            }
        }
        __syncthreads();
        prev = s_prev;
    }
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 7. Lossless Sun et al. Block Verification Kernel with exact min_p + top_p
//    (zero local arrays -> 0 STACK / 0 LOCAL!)
// ---------------------------------------------------------------------------

__device__ __forceinline__ double kit_lookup_q_sum_dev(const DraftPosDist* __restrict__ draft_dists,
                                                       const int32_t* __restrict__ draft_ids,
                                                       bool has_stoch_draft,
                                                       uint32_t r,
                                                       int32_t tok_id) {
    if (!has_stoch_draft || draft_dists == nullptr) return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    const DraftPosDist& qd = draft_dists[r];
    const uint32_t cnt = min(qd.count, DraftPosDist::kMaxK);
    if (cnt == 0u) return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    double sum_all = 0.0;
    double s = 0.0;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const double p = static_cast<double>(qd.probs[i]);
        sum_all += p;
        if (qd.ids[i] == tok_id) s += p;
    }
    return (sum_all > 0.0) ? (s / sum_all) : 0.0;
}

__global__ void __launch_bounds__(256, 1)
kit_verify_accept_block_min_p_kernel(const int32_t* __restrict__ tk_ids,
                                     const float* __restrict__ tk_vals,
                                     uint32_t V,
                                     uint32_t eff_k,
                                     const int32_t* __restrict__ draft_ids,
                                     const DraftPosDist* __restrict__ draft_dists,
                                     bool has_stoch_draft,
                                     bool use_block_verify,
                                     float temperature,
                                     float top_p,
                                     float min_p,
                                     uint64_t seed,
                                     int32_t base_pos,
                                     int32_t eos_id,
                                     int32_t eot_id,
                                     BlockVerifyResult* __restrict__ out_res) {
    constexpr uint32_t kMaxV = 16u;
    constexpr uint32_t kMaxK = 64u;
    __shared__ int32_t s_p_ids[kMaxV][kMaxK];
    __shared__ float s_p_probs[kMaxV][kMaxK];
    __shared__ uint32_t s_p_cnt[kMaxV];
    __shared__ double s_rho[kMaxV + 1u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rows = min(V, kMaxV);
    const uint32_t k_clamped = min(eff_k, kMaxK);
    const bool greedy = !(temperature > 0.0f);
    const float inv_t = greedy ? 1.0f : (1.0f / fmaxf(temperature, 1e-6f));

    ::extensa::pdl_wait();
    for (uint32_t r = wid; r < rows; r += 8u) {
        if (lane == 0u) {
            const size_t base = static_cast<size_t>(r) * eff_k;
            if (greedy) {
                s_p_ids[r][0] = tk_ids[base];
                s_p_probs[r][0] = 1.0f;
                s_p_cnt[r] = 1u;
            } else {
                const float ml = tk_vals[base];
                float sum = 0.0f;
                for (uint32_t i = 0u; i < k_clamped; ++i) {
                    s_p_ids[r][i] = tk_ids[base + i];
                    const float ex = expf((tk_vals[base + i] - ml) * inv_t);
                    s_p_probs[r][i] = ex;
                    sum += ex;
                }
                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(k_clamped));
                for (uint32_t i = 0u; i < k_clamped; ++i) s_p_probs[r][i] *= inv_sum;

                uint32_t cut = k_clamped;
                if (min_p > 0.0f) {
                    const float thr = min_p * s_p_probs[r][0];
                    cut = 1u;
                    while (cut < k_clamped && s_p_probs[r][cut] >= thr) ++cut;
                }
                if (top_p < 1.0f) {
                    float renorm = 0.0f;
                    for (uint32_t i = 0u; i < cut; ++i) renorm += s_p_probs[r][i];
                    const float inv_r = (renorm > 0.0f) ? (1.0f / renorm) : 1.0f;
                    float cum = 0.0f;
                    uint32_t top_cut = cut;
                    for (uint32_t i = 0u; i < cut; ++i) {
                        cum += s_p_probs[r][i] * inv_r;
                        if (cum >= top_p) {
                            top_cut = i + 1u;
                            break;
                        }
                    }
                    cut = top_cut;
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < cut; ++i) nsum += s_p_probs[r][i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < cut; ++i) s_p_probs[r][i] *= inv_n;
                }
                s_p_cnt[r] = cut;
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        const uint32_t n_draft = (rows > 0u) ? (rows - 1u) : 0u;
        auto lookup_p = [&](uint32_t r, int32_t tok_id) -> double {
            const uint32_t pc = s_p_cnt[r];
            for (uint32_t i = 0u; i < pc; ++i) {
                if (s_p_ids[r][i] == tok_id) return static_cast<double>(s_p_probs[r][i]);
            }
            return 0.0;
        };
        auto sample_from_p = [&](uint32_t r, uint32_t sample_pos, uint32_t purpose) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose));
            int32_t pick = s_p_ids[r][pc - 1u];
            for (uint32_t i = 0u; i < pc; ++i) {
                draw -= static_cast<double>(s_p_probs[r][i]);
                if (draw <= 0.0) {
                    pick = s_p_ids[r][i];
                    break;
                }
            }
            return pick;
        };
        auto sample_residual = [&](uint32_t r, double rho_scale, int32_t fallback_tok, uint32_t sample_pos) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double rem = 0.0;
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = kit_lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff > 0.0) rem += diff;
            }
            if (rem <= 0.0) return fallback_tok;
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxCorrect)) * rem;
            int32_t chosen = fallback_tok;
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = kit_lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff <= 0.0) continue;
                chosen = s_p_ids[r][i];
                draw -= diff;
                if (draw <= 0.0) break;
            }
            return chosen;
        };

        uint32_t matched = 0u;
        int32_t bonus_tok = -1;
        if (n_draft == 0u) {
            bonus_tok = greedy ? s_p_ids[0][0]
                               : sample_from_p(0u, static_cast<uint32_t>(base_pos + 1), ops::kPhiloxBonus);
        } else if (greedy) {
            for (uint32_t r = 0u; r < n_draft; ++r) {
                if (draft_ids[r] == s_p_ids[r][0]) {
                    ++matched;
                } else {
                    bonus_tok = s_p_ids[r][0];
                    break;
                }
            }
            if (bonus_tok < 0) bonus_tok = s_p_ids[n_draft][0];
        } else if (use_block_verify && has_stoch_draft) {
            s_rho[0] = 1.0;
            for (uint32_t j = 0u; j < n_draft; ++j) {
                const int32_t d = draft_ids[j];
                const double pd = lookup_p(j, d);
                const double qd = kit_lookup_q_sum_dev(draft_dists, draft_ids, true, j, d);
                s_rho[j + 1u] = (qd > 0.0) ? fmin(1.0, s_rho[j] * (pd / qd)) : 0.0;
            }
            bool resolved = false;
            const double u_full = static_cast<double>(
                ops::philox_u01(seed, static_cast<uint32_t>(base_pos + static_cast<int32_t>(n_draft)),
                                ops::kPhiloxAccept, 1u));
            if (u_full < s_rho[n_draft]) {
                matched = n_draft;
                bonus_tok = sample_from_p(
                    n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)), ops::kPhiloxBonus);
                resolved = true;
            }
            if (!resolved) {
                for (int i = static_cast<int>(n_draft) - 1; i >= 1; --i) {
                    const uint32_t iu = static_cast<uint32_t>(i);
                    const double ri = s_rho[iu];
                    if (ri <= 0.0) continue;
                    const uint32_t pc = s_p_cnt[iu];
                    double z = 0.0;
                    for (uint32_t k = 0u; k < pc; ++k) {
                        const double qx = kit_lookup_q_sum_dev(draft_dists, draft_ids, true, iu, s_p_ids[iu][k]);
                        const double diff = ri * static_cast<double>(s_p_probs[iu][k]) - qx;
                        if (diff > 0.0) z += diff;
                    }
                    const double zbar = z + (1.0 - ri);
                    const double u_i = static_cast<double>(
                        ops::philox_u01(seed, static_cast<uint32_t>(base_pos + i), ops::kPhiloxAccept, 1u));
                    if (z > 0.0 && (zbar <= 0.0 || u_i < (z / zbar))) {
                        matched = iu;
                        bonus_tok = sample_residual(iu, ri, draft_ids[iu], static_cast<uint32_t>(base_pos + 1 + i));
                        resolved = true;
                        break;
                    }
                }
            }
            if (!resolved) {
                matched = 0u;
                bonus_tok = sample_residual(0u, 1.0, draft_ids[0], static_cast<uint32_t>(base_pos + 1));
            }
        } else {
            for (uint32_t r = 0u; r < n_draft; ++r) {
                const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
                const int32_t d = draft_ids[r];
                const double pd = lookup_p(r, d);
                const double qd = kit_lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, d);
                const double accept_prob = (qd > 0.0) ? fmin(1.0, pd / qd) : fmin(1.0, pd);
                if (static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxAccept)) < accept_prob) {
                    ++matched;
                } else {
                    bonus_tok = sample_residual(r, 1.0, d, sample_pos);
                    break;
                }
            }
            if (bonus_tok < 0) {
                bonus_tok = sample_from_p(
                    n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)), ops::kPhiloxBonus);
            }
        }

        out_res->matched_drafts = matched;
        out_res->accepted = matched + 1u;
        out_res->bonus_tok = bonus_tok;
        out_res->stopped_on_eos = 0u;
        for (uint32_t i = 0u; i < 16u; ++i) out_res->emitted_tokens[i] = 0;
        for (uint32_t i = 0u; i < matched; ++i) {
            const int32_t dt = draft_ids[i];
            out_res->emitted_tokens[i] = dt;
            if (dt == eos_id || dt == eot_id) {
                out_res->matched_drafts = i + 1u;
                out_res->accepted = i + 1u;
                out_res->bonus_tok = -1;
                out_res->stopped_on_eos = 1u;
                ::extensa::pdl_trigger();
                return;
            }
        }
        out_res->emitted_tokens[matched] = bonus_tok;
        if (bonus_tok == eos_id || bonus_tok == eot_id) out_res->stopped_on_eos = 1u;
    }
    ::extensa::pdl_trigger();
}

}  // namespace

bool verify_accept_block_min_p_gpu(const int32_t* tk_ids_dev,
                                   const float* tk_vals_dev,
                                   uint32_t V,
                                   uint32_t eff_k,
                                   const int32_t* draft_ids_dev,
                                   const DraftPosDist* draft_dists_dev,
                                   bool has_stoch_draft,
                                   bool use_block_verify,
                                   float temperature,
                                   float top_p,
                                   float min_p,
                                   uint64_t seed,
                                   int32_t base_pos,
                                   int32_t eos_id,
                                   int32_t eot_id,
                                   BlockVerifyResult* out_res_dev,
                                   void* stream,
                                   std::string& err) {
    if (V == 0u || V > 16u || eff_k == 0u || eff_k > 64u || !tk_ids_dev || !tk_vals_dev || !out_res_dev ||
        (V > 1u && !draft_ids_dev)) {
        err = "verify_accept_block_min_p_gpu: invalid dimensions or null buffer";
        return false;
    }
    return ::extensa::pdl_launch("kit_verify_accept_block_min_p", err, kit_verify_accept_block_min_p_kernel,
                                 dim3(1u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 tk_ids_dev, tk_vals_dev, V, eff_k, draft_ids_dev, draft_dists_dev,
                                 has_stoch_draft, use_block_verify, temperature, top_p, min_p,
                                 seed, base_pos, eos_id, eot_id, out_res_dev);
}

namespace dflash2_ops {

void clear_last_error() { (void) cudaGetLastError(); }

bool try_alloc_device(void*& out_dev, uint64_t bytes) {
    out_dev = nullptr;
    if (bytes == 0ull) return false;
    void* p = nullptr;
    if (cudaMalloc(&p, static_cast<size_t>(bytes)) != cudaSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    out_dev = p;
    return true;
}

void free_device(void* dev) {
    if (dev != nullptr) (void) cudaFree(dev);
}

bool fast_tc_supported() {
    static std::atomic<int> s_cc_major{-1};
    int cc = s_cc_major.load(std::memory_order_acquire);
    if (cc < 0) {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            cc = maj;
        } else {
            cc = 0;
        }
        s_cc_major.store(cc, std::memory_order_release);
    }
    return cc >= 8;
}

bool tap_copy(const float* src_dev,
              float* taps_dev,
              uint32_t batch,
              uint32_t num_slots,
              uint32_t slot,
              uint32_t hidden,
              void* stream,
              std::string& err) {
    const dim3 grid((hidden + 255u) / 256u, batch);
    kit_tap_copy_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        src_dev, taps_dev, batch, num_slots, slot, hidden);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("kit_tap_copy: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool compact_taps_by_meta(const float* src_taps_dev,
                          float* dst_taps_dev,
                          const DFlashCommitMeta* meta_dev,
                          uint32_t max_rows,
                          uint32_t row_floats,
                          void* stream,
                          std::string& err) {
    if (max_rows == 0u || row_floats == 0u) return true;
    const dim3 grid((row_floats + 255u) / 256u, max_rows);
    return ::extensa::pdl_launch("kit_compact_taps", err, kit_compact_taps_kernel,
                                 grid, dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 src_taps_dev, dst_taps_dev, meta_dev, max_rows, row_floats);
}

bool bf16_to_f32_rmsnorm(const uint16_t* in_bf16,
                         const float* w_dev,
                         float* out_f32,
                         float* out_norm,
                         uint32_t rows,
                         uint32_t cols,
                         float eps,
                         void* stream,
                         std::string& err,
                         uint16_t* out_norm_f16) {
    if (rows == 0u || cols == 0u) return true;
    return ::extensa::pdl_launch("kit_bf16_to_f32_rmsnorm", err, kit_bf16_to_f32_rmsnorm_kernel,
                                 dim3(rows), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 in_bf16, w_dev, out_f32, out_norm, out_norm_f16, cols, eps);
}

bool rmsnorm_rows(const float* x_dev,
                  const float* w_dev,
                  float* out_dev,
                  uint32_t rows,
                  uint32_t cols,
                  float eps,
                  void* stream,
                  std::string& err,
                  uint16_t* out_f16) {
    if (rows == 0u || cols == 0u) return true;
    return ::extensa::pdl_launch("kit_rmsnorm_rows", err, kit_rmsnorm_rows_kernel,
                                 dim3(rows), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 x_dev, w_dev, out_dev, out_f16, cols, eps);
}

bool dyn_conv(const float* x_dev,
              const float* dyn_dev,
              uint32_t ld_dyn,
              const float* base_dev,
              float* out_dev,
              uint32_t T,
              uint32_t H,
              uint32_t conv_k,
              uint32_t group,
              void* stream,
              std::string& err,
              uint16_t* out_f16) {
    if (T == 0u || H == 0u) return true;
    const uint32_t groups = H / group;
    const dim3 grid((H + 255u) / 256u, T);
    auto cs = static_cast<cudaStream_t>(stream);
    if (conv_k == 2u) {
        return ::extensa::pdl_launch("kit_dyn_conv2", err, kit_dyn_conv_kernel<2u>,
                                     grid, dim3(256u), 0, cs,
                                     x_dev, dyn_dev, ld_dyn, base_dev, out_dev, out_f16, T, H, group, groups);
    }
    if (conv_k == 4u) {
        return ::extensa::pdl_launch("kit_dyn_conv4", err, kit_dyn_conv_kernel<4u>,
                                     grid, dim3(256u), 0, cs,
                                     x_dev, dyn_dev, ld_dyn, base_dev, out_dev, out_f16, T, H, group, groups);
    }
    err = "kit::dflash2_ops::dyn_conv: unsupported conv_k (expected 2 or 4)";
    return false;
}

bool dyn_conv_add_rmsnorm(const float* x_conv_dev,
                          const float* dyn_dev,
                          uint32_t ld_dyn,
                          const float* base_dev,
                          float* resid_inout_dev,
                          const float* ln_w_dev,
                          float* xn_out_dev,
                          uint32_t T,
                          uint32_t H,
                          uint32_t conv_k,
                          uint32_t group,
                          float eps,
                          uint32_t out_row_start,
                          void* stream,
                          std::string& err,
                          uint16_t* xn_out_f16) {
    if (T <= out_row_start || H == 0u) return true;
    const uint32_t groups = H / group;
    auto cs = static_cast<cudaStream_t>(stream);
    if (conv_k == 2u) {
        return ::extensa::pdl_launch("kit_dyn_conv2_add_rmsnorm", err, kit_dyn_conv_add_rmsnorm_kernel<2u>,
                                     dim3(T - out_row_start), dim3(256u), 0, cs,
                                     x_conv_dev, dyn_dev, ld_dyn, base_dev, resid_inout_dev, ln_w_dev,
                                     xn_out_dev, xn_out_f16, H, group, groups, eps, out_row_start);
    }
    if (conv_k == 4u) {
        return ::extensa::pdl_launch("kit_dyn_conv4_add_rmsnorm", err, kit_dyn_conv_add_rmsnorm_kernel<4u>,
                                     dim3(T - out_row_start), dim3(256u), 0, cs,
                                     x_conv_dev, dyn_dev, ld_dyn, base_dev, resid_inout_dev, ln_w_dev,
                                     xn_out_dev, xn_out_f16, H, group, groups, eps, out_row_start);
    }
    err = "kit::dflash2_ops::dyn_conv_add_rmsnorm: unsupported conv_k (expected 2 or 4)";
    return false;
}

bool nvfp4_gemv_batch(const ops::Nvfp4Matrix& w,
                      const float* x_f32_dev,
                      const uint16_t* x_f16_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err) {
    if (batch == 0u || w.rows == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (x_f16_dev != nullptr && fast_tc_supported() && (w.cols & 127u) == 0u) {
        const dim3 grid((w.rows + 15u) >> 4, (batch + 7u) >> 3);
        return ::extensa::pdl_launch("kit_nvfp4_gemv_f16tc", err, kit_nvfp4_gemv_f16tc_kernel,
                                     grid, dim3(128u), 0, cs,
                                     w.data, w.group_scales, w.row_scales, x_f16_dev, y_dev, batch, w.rows, w.cols);
    }
    if (x_f32_dev == nullptr || (w.cols & 15u) != 0u) {
        err = "kit::dflash2_ops::nvfp4_gemv_batch: null x_f32 or cols not multiple of 16";
        return false;
    }
    const dim3 grid((w.rows + 3u) >> 2, batch);
    return ::extensa::pdl_launch("kit_nvfp4_gemv_simt", err, kit_nvfp4_gemv_simt_kernel,
                                 grid, dim3(128u), 0, cs,
                                 w.data, w.group_scales, w.row_scales, x_f32_dev, y_dev, batch, w.rows, w.cols);
}

bool nvfp4_gate_up_swiglu_batch(const ops::Nvfp4Matrix& gate_w,
                                const ops::Nvfp4Matrix& up_w,
                                const float* x_f32_dev,
                                const uint16_t* x_f16_dev,
                                float* out_f32_dev,
                                uint16_t* out_f16_dev,
                                uint32_t batch,
                                void* stream,
                                std::string& err) {
    if (batch == 0u || gate_w.rows == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (x_f16_dev != nullptr && fast_tc_supported() && (gate_w.cols & 127u) == 0u) {
        const dim3 grid((gate_w.rows + 7u) >> 3, (batch + 7u) >> 3);
        return ::extensa::pdl_launch("kit_nvfp4_gate_up_swiglu_f16tc", err, kit_nvfp4_gate_up_swiglu_f16tc_kernel,
                                     grid, dim3(128u), 0, cs,
                                     gate_w.data, gate_w.group_scales, gate_w.row_scales,
                                     up_w.data, up_w.group_scales, up_w.row_scales,
                                     x_f16_dev, out_f32_dev, out_f16_dev, batch, gate_w.rows, gate_w.cols);
    }
    if (x_f32_dev == nullptr || (gate_w.cols & 15u) != 0u) {
        err = "kit::dflash2_ops::nvfp4_gate_up_swiglu_batch: null x_f32 or cols not multiple of 16";
        return false;
    }
    const dim3 grid((gate_w.rows + 3u) >> 2, batch);
    return ::extensa::pdl_launch("kit_nvfp4_gate_up_swiglu_simt", err, kit_nvfp4_gate_up_swiglu_simt_kernel,
                                 grid, dim3(128u), 0, cs,
                                 gate_w.data, gate_w.group_scales, gate_w.row_scales,
                                 up_w.data, up_w.group_scales, up_w.row_scales,
                                 x_f32_dev, out_f32_dev, out_f16_dev, batch, gate_w.rows, gate_w.cols);
}

bool qk_rope_ring_write(const float* q_in,
                        const float* k_in,
                        const float* v_in,
                        const float* q_norm,
                        const float* k_norm,
                        float* q_out,
                        uint16_t* ring_k,
                        uint16_t* ring_v,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t ring_cap,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        float eps,
                        double rope_theta,
                        bool apply_rope,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev,
                        uint32_t kv_row_stride,
                        uint16_t* ring_k_sc,
                        uint16_t* ring_v_sc,
                        const uint32_t* count_dev) {
    if (head_dim != 128u) {
        err = "kit::dflash2_ops::qk_rope_ring_write requires head_dim == 128";
        return false;
    }
    const uint32_t actual_nq = (q_in != nullptr) ? n_q : 0u;
    const dim3 grid(actual_nq + n_kv, T);
    const double safe_theta = (rope_theta > 1.0) ? rope_theta : 10000.0;
    const float neg_log_theta = static_cast<float>(-std::log(safe_theta));
    const int theta_kind = (rope_theta == 10000.0) ? 1 : ((rope_theta == 1e7) ? 2 : 0);
    auto cs = static_cast<cudaStream_t>(stream);
    if (ring_k_sc != nullptr && ring_v_sc != nullptr) {
        return ::extensa::pdl_launch("kit_qk_rope_ring_write_i8", err, kit_qk_rope_ring_write_kernel<true>,
                                     grid, dim3(head_dim), 0, cs,
                                     q_in, k_in, v_in, q_norm, k_norm, q_out, ring_k, ring_v, ring_k_sc, ring_v_sc,
                                     pos0, pos0_dev, ring_cap, actual_nq, n_kv, head_dim, eps,
                                     neg_log_theta, theta_kind, apply_rope, kv_row_stride, count_dev);
    }
    return ::extensa::pdl_launch("kit_qk_rope_ring_write", err, kit_qk_rope_ring_write_kernel<false>,
                                 grid, dim3(head_dim), 0, cs,
                                 q_in, k_in, v_in, q_norm, k_norm, q_out, ring_k, ring_v, ring_k_sc, ring_v_sc,
                                 pos0, pos0_dev, ring_cap, actual_nq, n_kv, head_dim, eps,
                                 neg_log_theta, theta_kind, apply_rope, kv_row_stride, count_dev);
}

bool sliding_window_gqa(const float* q_dev,
                        const uint16_t* ring_k,
                        const uint16_t* ring_v,
                        float* out_dev,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t window,
                        uint32_t ring_cap,
                        bool causal,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev,
                        const uint16_t* ring_k_sc,
                        const uint16_t* ring_v_sc,
                        uint16_t* out_f16_dev) {
    if (head_dim != 128u || ring_cap == 0u) {
        err = "kit::dflash2_ops::sliding_window_gqa requires head_dim == 128 and ring_cap > 0";
        return false;
    }
    const dim3 grid(n_q, T);
    auto cs = static_cast<cudaStream_t>(stream);
    if (ring_k_sc != nullptr && ring_v_sc != nullptr) {
        return ::extensa::pdl_launch("kit_sliding_window_gqa_i8", err, kit_sliding_window_gqa_kernel<true>,
                                     grid, dim3(128u), 0, cs,
                                     q_dev, ring_k, ring_v, ring_k_sc, ring_v_sc, out_dev, out_f16_dev,
                                     T, pos0, pos0_dev, window, ring_cap, causal, n_q, n_kv, head_dim);
    }
    return ::extensa::pdl_launch("kit_sliding_window_gqa", err, kit_sliding_window_gqa_kernel<false>,
                                 grid, dim3(128u), 0, cs,
                                 q_dev, ring_k, ring_v, ring_k_sc, ring_v_sc, out_dev, out_f16_dev,
                                 T, pos0, pos0_dev, window, ring_cap, causal, n_q, n_kv, head_dim);
}

uint64_t topk_logprobs_scratch_floats(uint32_t rows, uint32_t vocab, uint32_t /*top_k*/) {
    const uint32_t n_chunks = (vocab + kKitTopkChunk - 1u) / kKitTopkChunk + 1u;
    return static_cast<uint64_t>(rows) * n_chunks * kKitTopkStride;
}

bool topk_logprobs(const float* logits_dev,
                   uint32_t rows,
                   uint32_t vocab,
                   uint32_t top_k,
                   float* scratch_dev,
                   int32_t* out_ids_dev,
                   float* out_lp_dev,
                   void* stream,
                   std::string& err,
                   const float* sp_logits_dev,
                   uint32_t sp_count,
                   const int32_t* sp_ids_dev,
                   const uint32_t* sp_count_dev,
                   uint32_t total_vocab,
                   float* out_lse_dev,
                   float output_multiplier) {
    if (top_k == 0u || top_k > kKitTopkMaxK) {
        err = "kit::dflash2_ops::topk_logprobs requires 1 <= top_k <= 64";
        return false;
    }
    const uint32_t n_lo_chunks = (vocab + kKitTopkChunk - 1u) / kKitTopkChunk;
    const uint32_t n_chunks = n_lo_chunks + ((sp_logits_dev != nullptr && sp_count > 0u) ? 1u : 0u);
    const uint32_t max_valid = (total_vocab > 0u) ? total_vocab : vocab;
    auto cs = static_cast<cudaStream_t>(stream);
    if (!::extensa::pdl_launch("kit_topk_chunk", err, kit_topk_chunk_kernel,
                               dim3(n_chunks, rows), dim3(256u), 0, cs,
                               logits_dev, vocab, max_valid, sp_logits_dev, sp_count, sp_ids_dev, sp_count_dev,
                               top_k, n_lo_chunks, n_chunks, scratch_dev, output_multiplier)) {
        return false;
    }
    return ::extensa::pdl_launch("kit_topk_merge", err, kit_topk_merge_kernel,
                                 dim3(rows), dim3(256u), 0, cs,
                                 max_valid, top_k, n_chunks, scratch_dev, out_ids_dev, out_lp_dev, out_lse_dev);
}

bool lazy_select_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                uint32_t n_pos,
                                uint32_t top_k,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                float* out_conf_dev,
                                void* stream,
                                std::string& err) {
    if (rank != 256u || top_k == 0u || top_k > DraftPosDist::kMaxK) {
        err = "kit::dflash2_ops::lazy_select_candidate_path requires rank == 256 and 1 <= top_k <= 64";
        return false;
    }
    if (n_pos == 0u) return true;
    return ::extensa::pdl_launch("kit_lazy_select", err, kit_lazy_select_kernel,
                                 dim3(1u), dim3(512u), 0, static_cast<cudaStream_t>(stream),
                                 cand_ids_dev, cand_lp_dev, sel_h_dev, pred_cb_dev, succ_cb_dev, anchor_tok_dev,
                                 n_pos, top_k, vocab_size, out_tokens_dev, out_probs_dev, out_conf_dev);
}

bool lazy_sample_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                const DraftStochParams* stoch_params_dev,
                                uint32_t n_pos,
                                uint32_t cand_stride,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                float* out_conf_dev,
                                DraftPosDist* out_dists_dev,
                                void* stream,
                                std::string& err) {
    if (rank != 256u || cand_stride == 0u || cand_stride > DraftPosDist::kMaxK) {
        err = "kit::dflash2_ops::lazy_sample_candidate_path requires rank == 256 and 1 <= cand_stride <= 64";
        return false;
    }
    if (n_pos == 0u) return true;
    return ::extensa::pdl_launch("kit_lazy_sample", err, kit_lazy_sample_kernel,
                                 dim3(1u), dim3(512u), 0, static_cast<cudaStream_t>(stream),
                                 cand_ids_dev, cand_lp_dev, sel_h_dev, pred_cb_dev, succ_cb_dev, anchor_tok_dev,
                                 stoch_params_dev, n_pos, cand_stride, vocab_size,
                                 out_tokens_dev, out_probs_dev, out_conf_dev, out_dists_dev);
}

}  // namespace dflash2_ops

}  // namespace extensa::kit
