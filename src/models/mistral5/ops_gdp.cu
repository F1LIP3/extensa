#include "extensa/models/mistral5/ops_gdp.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace extensa::models::mistral5::kernels {

namespace {

constexpr uint32_t kGdpDk = 128u;
constexpr uint32_t kGdpDv = 64u;
constexpr uint32_t kGdpNh = 3u;
constexpr uint32_t kGdpConvK = 4u;
constexpr float kGdpInvSqrtDk = 0.08838834764831844f;  // 1 / sqrt(128)

// Chunkwise 2-pass WY prefill constants: 16 real tokens = 48 sub-steps per chunk.
constexpr uint32_t kWyChunkTok = 16u;
constexpr uint32_t kWyChunkSub = kWyChunkTok * kGdpNh;  // 48
constexpr uint32_t kConvPrefillChunkT = 32u;

struct alignas(128) GdpWyChunkRec {
    float M[kWyChunkSub * kWyChunkSub];  // 48 x 48 = 2304 floats (9216 B)
    float P[kWyChunkTok * kWyChunkSub];  // 16 x 48 =  768 floats (3072 B)
    float beta[kWyChunkSub];             //   48 floats ( 192 B)
    float exp_G[kWyChunkTok];            //   16 floats (  64 B)
    float exp_Glast_m_G[kWyChunkTok];    //   16 floats (  64 B)
    float inv_norm_q[kWyChunkTok];       //   16 floats (  64 B)
    float inv_norm_k[kWyChunkSub];       //   48 floats ( 192 B)
    float exp_Glast;                     //    1 float  (   4 B)
    uint32_t nb;                         //    1 uint32 (   4 B)
    uint32_t pad[14];                    //   56 B -> total 12,928 B (128B aligned)
};
static_assert(sizeof(GdpWyChunkRec) == 12928u, "GdpWyChunkRec must be 128B-aligned");

// Compact FP16-TC chunk record for v2 2-pass WY prefill (6,784 B, 1.91x smaller than legacy 12,928 B).
// M[48][48] and P[16][48] are pow2-scaled into [4.0, 8.0) before FP16 packing to prevent overflow/underflow.
// inv_norm_q stores 1/||q|| WITHOUT kGdpInvSqrtDk so Q_unit has unit L2 norm (~0.088/elem) in FP16.
struct alignas(128) GdpWyChunkRecV2 {
    __half m_f16[kWyChunkSub][kWyChunkSub];  // 48 x 48 x 2 = 4,608 B (128B aligned)
    __half p_f16[kWyChunkTok][kWyChunkSub];  // 16 x 48 x 2 = 1,536 B (128B aligned)
    float beta[kWyChunkSub];                 //   48 floats (  192 B)
    float exp_G[kWyChunkTok];                //   16 floats (   64 B)
    float exp_Glast_m_G[kWyChunkTok];        //   16 floats (   64 B)
    float inv_norm_q[kWyChunkTok];           //   16 floats (   64 B)
    float inv_norm_k[kWyChunkSub];           //   48 floats (  192 B)
    float exp_Glast;                         //    1 float  (    4 B)
    float m_inv_scale;                       //    1 float  (    4 B)
    float p_inv_scale;                       //    1 float  (    4 B)
    uint32_t nb;                             //    1 uint32 (    4 B)
    uint32_t pad[12];                        //   48 B -> total 6,784 B (128B aligned)
};
static_assert(sizeof(GdpWyChunkRecV2) == 6784u, "GdpWyChunkRecV2 must be 6,784 B (128B aligned)");

inline int gdp_current_device_cc() {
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

inline bool gdp_wy_v2_env_enabled() {
    const char* v = std::getenv("EXTENSA_M5_GDP_SCAN_V2");
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline bool gdp_wy_use_v2() {
    return gdp_wy_v2_env_enabled() && (gdp_current_device_cc() >= 80);
}

inline bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

inline void validate_params(const GdpParams& p) {
    EXTENSA_ASSERT(p.h_qk > 0u);
    EXTENSA_ASSERT(p.h_v > 0u);
    EXTENSA_ASSERT(p.h_v >= p.h_qk && (p.h_v % p.h_qk) == 0u);
    EXTENSA_ASSERT(p.d_k == kGdpDk);
    EXTENSA_ASSERT(p.d_v == kGdpDv);
    EXTENSA_ASSERT(p.n_h == kGdpNh);
    EXTENSA_ASSERT(p.conv_k == kGdpConvK);
    EXTENSA_ASSERT(p.l2_eps > 0.0f);
    EXTENSA_ASSERT(p.norm_eps > 0.0f);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
    return v;
}

// Numerically safe FP32 sigmoid even under --use_fast_math (never overflows expf to inf).
__device__ __forceinline__ float sigmoidf_fp32(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float siluf_fp32(float x) {
    return x * sigmoidf_fp32(x);
}

__device__ __forceinline__ float softplus_fp32(float u) {
    return (u > 20.0f) ? u : log1pf(expf(u));
}

// Accurate FP64 6-term Taylor for exp(g) when |g| < 1/32 (~5e-14 rel err).
// Eliminates CUDA expf's systematic +0.23 ULP upward bias near 0 that compounds
// linearly over 10^4-10^6 token long-memory GDP decay heads at 0.00 ms cost.
__device__ __forceinline__ float gdp_exp_accurate(float g) {
    if (fabsf(g) < 0.03125f) {
        const double d = static_cast<double>(g);
        const double t = 1.0 + d * (1.0 + d * (0.5 + d * ((1.0 / 6.0) + d * ((1.0 / 24.0) +
                         d * ((1.0 / 120.0) + d * (1.0 / 720.0))))));
        return static_cast<float>(t);
    }
    return expf(g);
}

__device__ __forceinline__ float bf16_to_f32_portable(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_portable(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
#else
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
#endif
}

template <bool kBf16Io>
__device__ __forceinline__ float load_io(const void* ptr, size_t idx) {
    if constexpr (kBf16Io) {
        return bf16_to_f32_portable(static_cast<const uint16_t*>(ptr)[idx]);
    } else {
        return static_cast<const float*>(ptr)[idx];
    }
}

template <bool kBf16Io>
__device__ __forceinline__ void store_io(void* ptr, size_t idx, float val) {
    if constexpr (kBf16Io) {
        static_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_portable(val);
    } else {
        static_cast<float*>(ptr)[idx] = val;
    }
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// ============================================================================
// 1. Single-Kernel Fused Rank-3 WY GDP Decode / Multi-Token Verify Window
//
// Grid: (h_v), Block: 256 (8 warps).
// State S_h[64][128] is held in 32 FP32 registers/thread (2 rows x 4 float4 cols,
// 8 lanes per row, 100% coalesced 128B cache lines).
//
// PDL prefetch: S_h, conv_w, conv_state, A_log, dt_bias, o_norm_w are loaded BEFORE
// pdl_wait(), hiding the 32 KiB state fetch behind the preceding wqkv_gate GEMM.
// ============================================================================
template <bool kBf16Io>
__global__ __launch_bounds__(256, 2) void gdp_decode_fused_kernel(
    float* __restrict__ state,
    float* __restrict__ conv_state,
    const float* __restrict__ conv_w,
    const void* __restrict__ qkv_in,
    const void* __restrict__ a_in,
    const void* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const void* __restrict__ z_in,
    const float* __restrict__ o_norm_w,
    void* __restrict__ out,
    uint32_t h_v,
    uint32_t batch_tokens,
    uint32_t qkv_row_stride,
    uint32_t a_row_stride,
    uint32_t b_row_stride,
    uint32_t z_row_stride,
    uint32_t out_row_stride,
    float l2_eps,
    float norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound,
    bool write_state) {
    const uint32_t h = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_grp = tid >> 3;   // 0..31
    const uint32_t lane_k = tid & 7u;    // 0..7
    const uint32_t r0 = row_grp;         // 0..31
    const uint32_t r1 = row_grp + 32u;   // 32..63

    const uint32_t q_dim = h_v * kGdpDk;
    const uint32_t k_dim = kGdpNh * h_v * kGdpDk;

    // Channel indices owned by this thread for depthwise causal conv1d (704 ch/head).
    // Slot 0: tid 0..127 -> q[0..127], tid 128..255 -> k0[0..127].
    // Slot 1: tid 0..127 -> k1[0..127], tid 128..255 -> k2[0..127].
    // Slot 2: tid 0..191 -> v0[0..63], v1[0..63], v2[0..63].
    const uint32_t ch0 = (tid < 128u)
                             ? (h * kGdpDk + tid)
                             : (q_dim + h * kGdpDk + (tid - 128u));
    const uint32_t ch1 = (tid < 128u)
                             ? (q_dim + (h_v + h) * kGdpDk + tid)
                             : (q_dim + (2u * h_v + h) * kGdpDk + (tid - 128u));
    const uint32_t v_j = tid >> 6;
    const uint32_t v_d = tid & 63u;
    const uint32_t ch2 = q_dim + k_dim + (v_j * h_v + h) * kGdpDv + v_d;

    __shared__ alignas(16) float4 s_cw0[256];
    __shared__ alignas(16) float4 s_cw1[256];
    __shared__ alignas(16) float4 s_cw2[192];
    __shared__ alignas(16) float s_q[kGdpDk];
    __shared__ alignas(16) float s_k[kGdpNh][kGdpDk];
    __shared__ alignas(16) float s_v[kGdpNh][kGdpDv];
    __shared__ float s_o[kGdpDv];
    __shared__ float s_sq[2][8];
    __shared__ float s_gram[6];
    __shared__ float s_beta[kGdpNh];
    __shared__ float s_alpha;
    __shared__ float s_norm[2];

    // Prefetch read-only weights (conv_w, A_log, dt_bias, o_norm_w) BEFORE pdl_wait();
    // wait for predecessor completion before reading mutable state / conv_state so back-to-back
    // PDL launches can never observe stale state or conv_state!
    s_cw0[tid] = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch0) * 4u);
    s_cw1[tid] = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch1) * 4u);
    if (tid < 192u) {
        s_cw2[tid] = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch2) * 4u);
    }

    const float neg_exp_A = -expf(A_log[h]);
    const float dt_bias_h = dt_bias[h];
    const float gamma_v = (tid < kGdpDv && o_norm_w != nullptr) ? o_norm_w[h * kGdpDv + tid] : 1.0f;

    pdl_wait();

    float* head_state = state + static_cast<size_t>(h) * kGdpDv * kGdpDk;
    float4 s0[4], s1[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t c = i * 32u + lane_k * 4u;
        s0[i] = *reinterpret_cast<const float4*>(head_state + static_cast<size_t>(r0) * kGdpDk + c);
        s1[i] = *reinterpret_cast<const float4*>(head_state + static_cast<size_t>(r1) * kGdpDk + c);
    }

    float* h0_ptr = conv_state + static_cast<size_t>(ch0) * 3u;
    float* h1_ptr = conv_state + static_cast<size_t>(ch1) * 3u;
    float h0_0 = h0_ptr[0], h0_1 = h0_ptr[1], h0_2 = h0_ptr[2];
    float h1_0 = h1_ptr[0], h1_1 = h1_ptr[1], h1_2 = h1_ptr[2];
    float h2_0 = 0.0f, h2_1 = 0.0f, h2_2 = 0.0f;
    if (tid < 192u) {
        float* h2_ptr = conv_state + static_cast<size_t>(ch2) * 3u;
        h2_0 = h2_ptr[0];
        h2_1 = h2_ptr[1];
        h2_2 = h2_ptr[2];
    }

    for (uint32_t t = 0u; t < batch_tokens; ++t) {
        const size_t qkv_base = static_cast<size_t>(t) * qkv_row_stride;

        const float4 w0 = s_cw0[tid];
        const float4 w1 = s_cw1[tid];
        const float x0 = load_io<kBf16Io>(qkv_in, qkv_base + ch0);
        const float x1 = load_io<kBf16Io>(qkv_in, qkv_base + ch1);
        const float y0 = siluf_fp32(fmaf(h0_0, w0.x, fmaf(h0_1, w0.y, fmaf(h0_2, w0.z, x0 * w0.w))));
        const float y1 = siluf_fp32(fmaf(h1_0, w1.x, fmaf(h1_1, w1.y, fmaf(h1_2, w1.z, x1 * w1.w))));
        h0_0 = h0_1;
        h0_1 = h0_2;
        h0_2 = x0;
        h1_0 = h1_1;
        h1_1 = h1_2;
        h1_2 = x1;

        if (tid < 192u) {
            const float4 w2 = s_cw2[tid];
            const float x2 = load_io<kBf16Io>(qkv_in, qkv_base + ch2);
            const float y2 = siluf_fp32(fmaf(h2_0, w2.x, fmaf(h2_1, w2.y, fmaf(h2_2, w2.z, x2 * w2.w))));
            h2_0 = h2_1;
            h2_1 = h2_2;
            h2_2 = x2;
            s_v[v_j][v_d] = y2;
        }

        // Parallel FP32 L2-norm reductions across 4 warps per 128-dim vector.
        const float sq0 = warp_sum(y0 * y0);
        const float sq1 = warp_sum(y1 * y1);
        if (lane == 0u) {
            s_sq[0][warp_id] = sq0;
            s_sq[1][warp_id] = sq1;
        }

        // Strict FP32 decay alpha & update gate beta = sigmoid(b).
        if (tid == 0u) {
            const float a_val = load_io<kBf16Io>(a_in, static_cast<size_t>(t) * a_row_stride + h);
            float g = neg_exp_A * softplus_fp32(a_val + dt_bias_h);
            if (has_decay_lower_bound && g < decay_lower_bound) {
                g = decay_lower_bound;
            }
            s_alpha = gdp_exp_accurate(g);
        }
        if (tid < kGdpNh) {
            const float b_val =
                load_io<kBf16Io>(b_in, static_cast<size_t>(t) * b_row_stride + static_cast<size_t>(tid) * h_v + h);
            s_beta[tid] = sigmoidf_fp32(b_val);
        }
        __syncthreads();

        if (tid < 128u) {
            const float inv_q =
                rsqrtf(s_sq[0][0] + s_sq[0][1] + s_sq[0][2] + s_sq[0][3] + l2_eps) * kGdpInvSqrtDk;
            const float inv_k1 = rsqrtf(s_sq[1][0] + s_sq[1][1] + s_sq[1][2] + s_sq[1][3] + l2_eps);
            s_q[tid] = y0 * inv_q;
            s_k[1][tid] = y1 * inv_k1;
        } else {
            const uint32_t d = tid - 128u;
            const float inv_k0 = rsqrtf(s_sq[0][4] + s_sq[0][5] + s_sq[0][6] + s_sq[0][7] + l2_eps);
            const float inv_k2 = rsqrtf(s_sq[1][4] + s_sq[1][5] + s_sq[1][6] + s_sq[1][7] + l2_eps);
            s_k[0][d] = y0 * inv_k0;
            s_k[2][d] = y1 * inv_k2;
        }
        __syncthreads();

        // 4x4 Gram matrix off-diagonal dot products on [k0, k1, k2, q] across warps 0..5.
        if (warp_id < 6u) {
            const float* pa = (warp_id == 0u || warp_id == 1u || warp_id == 3u)
                                  ? s_k[0]
                                  : ((warp_id == 2u || warp_id == 4u) ? s_k[1] : s_k[2]);
            const float* pb = (warp_id == 0u)
                                  ? s_k[1]
                                  : ((warp_id == 1u || warp_id == 2u) ? s_k[2] : s_q);
            const float4 va = *reinterpret_cast<const float4*>(pa + lane * 4u);
            const float4 vb = *reinterpret_cast<const float4*>(pb + lane * 4u);
            const float d = warp_sum(dot4(va, vb));
            if (lane == 0u) {
                s_gram[warp_id] = d;
            }
        }
        __syncthreads();

        // Single-pass Rank-3 WY matvec: u_j = S @ k_j, u_q = S @ q.
        float u0_0 = 0.0f, u1_0 = 0.0f, u2_0 = 0.0f, uq_0 = 0.0f;
        float u0_1 = 0.0f, u1_1 = 0.0f, u2_1 = 0.0f, uq_1 = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c = i * 32u + lane_k * 4u;
            const float4 k0v = *reinterpret_cast<const float4*>(&s_k[0][c]);
            const float4 k1v = *reinterpret_cast<const float4*>(&s_k[1][c]);
            const float4 k2v = *reinterpret_cast<const float4*>(&s_k[2][c]);
            const float4 qv = *reinterpret_cast<const float4*>(&s_q[c]);
            u0_0 += dot4(s0[i], k0v);
            u1_0 += dot4(s0[i], k1v);
            u2_0 += dot4(s0[i], k2v);
            uq_0 += dot4(s0[i], qv);
            u0_1 += dot4(s1[i], k0v);
            u1_1 += dot4(s1[i], k1v);
            u2_1 += dot4(s1[i], k2v);
            uq_1 += dot4(s1[i], qv);
        }

        u0_0 = subwarp8_sum(u0_0);
        u1_0 = subwarp8_sum(u1_0);
        u2_0 = subwarp8_sum(u2_0);
        uq_0 = subwarp8_sum(uq_0);
        u0_1 = subwarp8_sum(u0_1);
        u1_1 = subwarp8_sum(u1_1);
        u2_1 = subwarp8_sum(u2_1);
        uq_1 = subwarp8_sum(uq_1);

        const float alpha = s_alpha;
        const float b0 = s_beta[0], b1 = s_beta[1], b2 = s_beta[2];
        const float g01 = s_gram[0], g02 = s_gram[1], g12 = s_gram[2];
        const float g0q = s_gram[3], g1q = s_gram[4], g2q = s_gram[5];

        const float d0_0 = b0 * (s_v[0][r0] - alpha * u0_0);
        const float d1_0 = b1 * (s_v[1][r0] - alpha * u1_0 - d0_0 * g01);
        const float d2_0 = b2 * (s_v[2][r0] - alpha * u2_0 - d0_0 * g02 - d1_0 * g12);
        const float o_0 = fmaf(d2_0, g2q, fmaf(d1_0, g1q, fmaf(d0_0, g0q, alpha * uq_0)));

        const float d0_1 = b0 * (s_v[0][r1] - alpha * u0_1);
        const float d1_1 = b1 * (s_v[1][r1] - alpha * u1_1 - d0_1 * g01);
        const float d2_1 = b2 * (s_v[2][r1] - alpha * u2_1 - d0_1 * g02 - d1_1 * g12);
        const float o_1 = fmaf(d2_1, g2q, fmaf(d1_1, g1q, fmaf(d0_1, g0q, alpha * uq_1)));

        if (write_state || (t + 1u < batch_tokens)) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t c = i * 32u + lane_k * 4u;
                const float4 k0v = *reinterpret_cast<const float4*>(&s_k[0][c]);
                const float4 k1v = *reinterpret_cast<const float4*>(&s_k[1][c]);
                const float4 k2v = *reinterpret_cast<const float4*>(&s_k[2][c]);
                s0[i].x = fmaf(d2_0, k2v.x, fmaf(d1_0, k1v.x, fmaf(d0_0, k0v.x, alpha * s0[i].x)));
                s0[i].y = fmaf(d2_0, k2v.y, fmaf(d1_0, k1v.y, fmaf(d0_0, k0v.y, alpha * s0[i].y)));
                s0[i].z = fmaf(d2_0, k2v.z, fmaf(d1_0, k1v.z, fmaf(d0_0, k0v.z, alpha * s0[i].z)));
                s0[i].w = fmaf(d2_0, k2v.w, fmaf(d1_0, k1v.w, fmaf(d0_0, k0v.w, alpha * s0[i].w)));
                s1[i].x = fmaf(d2_1, k2v.x, fmaf(d1_1, k1v.x, fmaf(d0_1, k0v.x, alpha * s1[i].x)));
                s1[i].y = fmaf(d2_1, k2v.y, fmaf(d1_1, k1v.y, fmaf(d0_1, k0v.y, alpha * s1[i].y)));
                s1[i].z = fmaf(d2_1, k2v.z, fmaf(d1_1, k1v.z, fmaf(d0_1, k0v.z, alpha * s1[i].z)));
                s1[i].w = fmaf(d2_1, k2v.w, fmaf(d1_1, k1v.w, fmaf(d0_1, k0v.w, alpha * s1[i].w)));
            }
        }

        if (lane_k == 0u) {
            s_o[r0] = o_0;
            s_o[r1] = o_1;
        }
        __syncthreads();

        // Fused Mamba-2 Gated Group RMSNorm (norm_before_gate = False, group_size = 64).
        if (out != nullptr) {
            if (z_in != nullptr && o_norm_w != nullptr) {
                float m = 0.0f;
                if (tid < kGdpDv) {
                    const float z = load_io<kBf16Io>(
                        z_in, static_cast<size_t>(t) * z_row_stride + static_cast<size_t>(h) * kGdpDv + tid);
                    m = s_o[tid] * siluf_fp32(z);
                    const float wsq = warp_sum(m * m);
                    if (lane == 0u) {
                        s_norm[warp_id] = wsq;
                    }
                }
                __syncthreads();
                if (tid < kGdpDv) {
                    const float inv_rms = rsqrtf((s_norm[0] + s_norm[1]) * (1.0f / 64.0f) + norm_eps);
                    const float y = m * inv_rms * gamma_v;
                    store_io<kBf16Io>(
                        out, static_cast<size_t>(t) * out_row_stride + static_cast<size_t>(h) * kGdpDv + tid, y);
                }
            } else {
                if (tid < kGdpDv) {
                    store_io<kBf16Io>(
                        out, static_cast<size_t>(t) * out_row_stride + static_cast<size_t>(h) * kGdpDv + tid,
                        s_o[tid]);
                }
            }
        }
        if (t + 1u < batch_tokens) {
            __syncthreads();
        }
    }

    if (write_state) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c = i * 32u + lane_k * 4u;
            *reinterpret_cast<float4*>(head_state + static_cast<size_t>(r0) * kGdpDk + c) = s0[i];
            *reinterpret_cast<float4*>(head_state + static_cast<size_t>(r1) * kGdpDk + c) = s1[i];
        }
        h0_ptr[0] = h0_0;
        h0_ptr[1] = h0_1;
        h0_ptr[2] = h0_2;
        h1_ptr[0] = h1_0;
        h1_ptr[1] = h1_1;
        h1_ptr[2] = h1_2;
        if (tid < 192u) {
            float* h2_ptr = conv_state + static_cast<size_t>(ch2) * 3u;
            h2_ptr[0] = h2_0;
            h2_ptr[1] = h2_1;
            h2_ptr[2] = h2_2;
        }
    }
    pdl_trigger();
}

// ============================================================================
// 2. 2D-Parallel Causal Conv1d + SiLU for Prefill (handles all batch_tokens >= 1)
// ============================================================================
template <bool kBf16In>
__global__ void gdp_conv_silu_prefill_par_kernel(float* __restrict__ conv_state,
                                                 const void* __restrict__ qkv_in,
                                                 const float* __restrict__ conv_w,
                                                 float* __restrict__ qkv_out,
                                                 uint32_t batch_tokens,
                                                 uint32_t channels,
                                                 uint32_t qkv_in_stride,
                                                 uint32_t qkv_out_stride,
                                                 bool update_hist_inline) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const uint32_t ch = blockIdx.y;
    const uint32_t b0 = ch * kConvPrefillChunkT;
    if (b0 >= batch_tokens) return;
    const uint32_t b1 = (b0 + kConvPrefillChunkT < batch_tokens) ? (b0 + kConvPrefillChunkT) : batch_tokens;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c) * 4u);

    float h0, h1, h2;
    if (ch == 0u) {
        const float* h = conv_state + static_cast<size_t>(c) * 3u;
        h0 = h[0];
        h1 = h[1];
        h2 = h[2];
    } else {
        h0 = load_io<kBf16In>(qkv_in, static_cast<size_t>(b0 - 3u) * qkv_in_stride + c);
        h1 = load_io<kBf16In>(qkv_in, static_cast<size_t>(b0 - 2u) * qkv_in_stride + c);
        h2 = load_io<kBf16In>(qkv_in, static_cast<size_t>(b0 - 1u) * qkv_in_stride + c);
    }

    for (uint32_t t = b0; t < b1; ++t) {
        const float v = load_io<kBf16In>(qkv_in, static_cast<size_t>(t) * qkv_in_stride + c);
        const float sum = fmaf(h0, w.x, fmaf(h1, w.y, fmaf(h2, w.z, v * w.w)));
        qkv_out[static_cast<size_t>(t) * qkv_out_stride + c] = siluf_fp32(sum);
        h0 = h1;
        h1 = h2;
        h2 = v;
    }

    if (update_hist_inline) {
        float* h = conv_state + static_cast<size_t>(c) * 3u;
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
}

template <bool kBf16In>
__global__ void gdp_conv_update_hist_tail_kernel(float* __restrict__ conv_state,
                                                 const void* __restrict__ qkv_in,
                                                 uint32_t batch_tokens,
                                                 uint32_t channels,
                                                 uint32_t qkv_in_stride) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = conv_state + static_cast<size_t>(c) * 3u;
    h[0] = load_io<kBf16In>(qkv_in, static_cast<size_t>(batch_tokens - 3u) * qkv_in_stride + c);
    h[1] = load_io<kBf16In>(qkv_in, static_cast<size_t>(batch_tokens - 2u) * qkv_in_stride + c);
    h[2] = load_io<kBf16In>(qkv_in, static_cast<size_t>(batch_tokens - 1u) * qkv_in_stride + c);
}

// ============================================================================
// 3. Standalone Mamba-2 Gated Group RMSNorm (norm_before_gate = False, group = 64)
// Grid: (h_v, batch_tokens), Block: 64 (2 warps, exact 1 head per CTA).
// ============================================================================
template <bool kBf16ZOut>
__global__ void gdp_mamba2_gated_rmsnorm_kernel(const float* __restrict__ o_in,
                                                const void* __restrict__ z_in,
                                                const float* __restrict__ o_norm_w,
                                                void* __restrict__ out,
                                                uint32_t o_row_stride,
                                                uint32_t z_row_stride,
                                                uint32_t out_row_stride,
                                                float norm_eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;  // 0..63
    const uint32_t warp_id = d >> 5;
    const uint32_t lane = d & 31u;

    __shared__ float s_wsq[2];

    const float o_val = o_in[static_cast<size_t>(t) * o_row_stride + static_cast<size_t>(h) * kGdpDv + d];
    const float z_val =
        load_io<kBf16ZOut>(z_in, static_cast<size_t>(t) * z_row_stride + static_cast<size_t>(h) * kGdpDv + d);
    const float m = o_val * siluf_fp32(z_val);
    const float wsq = warp_sum(m * m);
    if (lane == 0u) {
        s_wsq[warp_id] = wsq;
    }
    __syncthreads();

    const float inv_rms = rsqrtf((s_wsq[0] + s_wsq[1]) * (1.0f / 64.0f) + norm_eps);
    const float y = m * inv_rms * o_norm_w[h * kGdpDv + d];
    store_io<kBf16ZOut>(out, static_cast<size_t>(t) * out_row_stride + static_cast<size_t>(h) * kGdpDv + d, y);
}

// ============================================================================
// 4. 2-Pass Chunkwise Block-WY Prefill over 3*T Sub-Steps
//
// Pass 1 (`gdp_wy_prep_kernel`, Grid: (n_chunks, h_v), Block: 256):
//   Chunk = 16 real tokens = 48 sub-steps.
//   - L2-normalizes Q[nb][128] (* 1/sqrt(128)) and K[ns][128] in FP32.
//   - Computes FP32 gates g, prefix sums G, exp_G, exp_Glast_m_G, beta = sigmoid(b).
//   - Forms strictly lower-triangular A[48][48] and causal P[16][48] in FP32.
//   - Solves M = (I + A)^-1 via 6-step parallel block-doubling (b = 1, 2, 4, 8, 16, 32).
//   Total static SMEM: 41.5 KiB (fits < 48 KiB on sm_61..sm_120a, 2 CTAs/SM on sm_89/120a).
// ============================================================================
__global__ __launch_bounds__(256, 2) void gdp_wy_prep_kernel(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    GdpWyChunkRec* __restrict__ recs,
    uint32_t batch_tokens,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t a_row_stride,
    uint32_t b_row_stride,
    uint32_t h_qk,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float l2_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound) {
    const uint32_t ch = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t qh = h / ratio_v_per_k;
    const uint32_t tid = threadIdx.x;
    const uint32_t t0 = ch * kWyChunkTok;
    const uint32_t nb = (t0 + kWyChunkTok <= batch_tokens) ? kWyChunkTok : (batch_tokens - t0);
    const uint32_t ns = nb * kGdpNh;

    const uint32_t q_dim = h_qk * kGdpDk;
    GdpWyChunkRec& rec = recs[static_cast<size_t>(h) * n_chunks + ch];

    // Union of (s_Q + s_K = 32 KiB) and (s_M + s_T = 18 KiB) keeps total SMEM at ~41.5 KiB.
    union SharedUnion {
        struct {
            float Q[kWyChunkTok][kGdpDk];  // 8 KiB
            float K[kWyChunkSub][kGdpDk];  // 24 KiB
        } qk;
        struct {
            float M[kWyChunkSub][kWyChunkSub];  // 9 KiB
            float T[kWyChunkSub][kWyChunkSub];  // 9 KiB
        } inv;
    };
    __shared__ alignas(16) SharedUnion u;
    __shared__ alignas(16) float s_A[kWyChunkSub][kWyChunkSub];  // 9 KiB
    __shared__ float s_G[kWyChunkTok];
    __shared__ float s_beta[kWyChunkSub];
    __shared__ float s_norm_sq[64];

    // Step 1: Load Q[nb][128] and K[ns][128] and compute L2 norms.
    // 64 vectors total (16 Q + 48 K); assign 4 threads per vector (32 floats/thread via 8 float4).
    const uint32_t vec_id = tid >> 2;  // 0..63
    const uint32_t sub = tid & 3u;     // 0..3 (each loads 32 floats)
    float local_sq = 0.0f;
    if (vec_id < kWyChunkTok) {
        if (vec_id < nb) {
            const float* src = qkv_conv + static_cast<size_t>(t0 + vec_id) * qkv_stride + static_cast<size_t>(qh) * kGdpDk;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t d = sub * 32u + i * 4u;
                const float4 v = *reinterpret_cast<const float4*>(src + d);
                *reinterpret_cast<float4*>(&u.qk.Q[vec_id][d]) = v;
                local_sq += dot4(v, v);
            }
        }
    } else {
        const uint32_t s = vec_id - kWyChunkTok;  // 0..47
        if (s < ns) {
            const uint32_t r_tok = s / kGdpNh;
            const uint32_t j = s - r_tok * kGdpNh;
            const float* src = qkv_conv + static_cast<size_t>(t0 + r_tok) * qkv_stride +
                               q_dim + static_cast<size_t>(j * h_qk + qh) * kGdpDk;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t d = sub * 32u + i * 4u;
                const float4 v = *reinterpret_cast<const float4*>(src + d);
                *reinterpret_cast<float4*>(&u.qk.K[s][d]) = v;
                local_sq += dot4(v, v);
            }
        }
    }

    // 4-lane reduction within warp for each of the 64 vectors.
    local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 2, 4);
    local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 1, 4);
    if (sub == 0u) {
        s_norm_sq[vec_id] = local_sq;
    }

    // Simultaneously compute FP32 gates g, prefix sum G, and beta = sigmoid(b).
    if (tid == 0u) {
        const float neg_exp_A = -expf(A_log[h]);
        const float dt_b = dt_bias[h];
        float g_acc = 0.0f;
        for (uint32_t r = 0u; r < nb; ++r) {
            const float a_val = a_in[static_cast<size_t>(t0 + r) * a_row_stride + h];
            float g = neg_exp_A * softplus_fp32(a_val + dt_b);
            if (has_decay_lower_bound && g < decay_lower_bound) {
                g = decay_lower_bound;
            }
            g_acc += g;
            s_G[r] = g_acc;
        }
        const float G_last = (nb > 0u) ? s_G[nb - 1u] : 0.0f;
        rec.exp_Glast = gdp_exp_accurate(G_last);
        rec.nb = nb;
        for (uint32_t r = 0u; r < kWyChunkTok; ++r) {
            if (r < nb) {
                rec.exp_G[r] = gdp_exp_accurate(s_G[r]);
                rec.exp_Glast_m_G[r] = gdp_exp_accurate(G_last - s_G[r]);
            } else {
                s_G[r] = G_last;
                rec.exp_G[r] = 0.0f;
                rec.exp_Glast_m_G[r] = 0.0f;
            }
        }
    }
    if (tid < kWyChunkSub) {
        float bv = 0.0f;
        if (tid < ns) {
            const uint32_t r_tok = tid / kGdpNh;
            const uint32_t j = tid - r_tok * kGdpNh;
            const float b_raw = b_in[static_cast<size_t>(t0 + r_tok) * b_row_stride + static_cast<size_t>(j) * h_v + h];
            bv = sigmoidf_fp32(b_raw);
        }
        s_beta[tid] = bv;
        rec.beta[tid] = bv;
    }
    __syncthreads();

    // Apply L2 normalization in SMEM and record inv_norm_q / inv_norm_k.
    if (vec_id < kWyChunkTok) {
        const float inv = (vec_id < nb) ? (rsqrtf(s_norm_sq[vec_id] + l2_eps) * kGdpInvSqrtDk) : 0.0f;
        if (sub == 0u) {
            rec.inv_norm_q[vec_id] = inv;
        }
        if (vec_id < nb) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t d = sub * 32u + i * 4u;
                float4 v = *reinterpret_cast<const float4*>(&u.qk.Q[vec_id][d]);
                v.x *= inv;
                v.y *= inv;
                v.z *= inv;
                v.w *= inv;
                *reinterpret_cast<float4*>(&u.qk.Q[vec_id][d]) = v;
            }
        }
    } else {
        const uint32_t s = vec_id - kWyChunkTok;
        const float inv = (s < ns) ? rsqrtf(s_norm_sq[vec_id] + l2_eps) : 0.0f;
        if (sub == 0u) {
            rec.inv_norm_k[s] = inv;
        }
        if (s < ns) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t d = sub * 32u + i * 4u;
                float4 v = *reinterpret_cast<const float4*>(&u.qk.K[s][d]);
                v.x *= inv;
                v.y *= inv;
                v.z *= inv;
                v.w *= inv;
                *reinterpret_cast<float4*>(&u.qk.K[s][d]) = v;
            }
        }
    }
    __syncthreads();

    // Step 2: Compute strictly lower-triangular A[48][48] and causal P[16][48] in FP32.
    for (uint32_t idx = tid; idx < kWyChunkSub * kWyChunkSub; idx += 256u) {
        const uint32_t i = idx / kWyChunkSub;
        const uint32_t j = idx - i * kWyChunkSub;
        float val = 0.0f;
        if (i < ns && j < i) {
            float dot = 0.0f;
#pragma unroll
            for (uint32_t d = 0u; d < kGdpDk; d += 4u) {
                const float4 ki = *reinterpret_cast<const float4*>(&u.qk.K[i][d]);
                const float4 kj = *reinterpret_cast<const float4*>(&u.qk.K[j][d]);
                dot += dot4(ki, kj);
            }
            const float decay = gdp_exp_accurate(s_G[i / kGdpNh] - s_G[j / kGdpNh]);
            val = s_beta[i] * decay * dot;
        }
        s_A[i][j] = val;
    }

    for (uint32_t idx = tid; idx < kWyChunkTok * kWyChunkSub; idx += 256u) {
        const uint32_t r = idx / kWyChunkSub;
        const uint32_t s = idx - r * kWyChunkSub;
        float val = 0.0f;
        if (r < nb && s < ns && s <= (r * kGdpNh + (kGdpNh - 1u))) {
            float dot = 0.0f;
#pragma unroll
            for (uint32_t d = 0u; d < kGdpDk; d += 4u) {
                const float4 qr = *reinterpret_cast<const float4*>(&u.qk.Q[r][d]);
                const float4 ks = *reinterpret_cast<const float4*>(&u.qk.K[s][d]);
                dot += dot4(qr, ks);
            }
            val = gdp_exp_accurate(s_G[r] - s_G[s / kGdpNh]) * dot;
        }
        rec.P[idx] = val;
    }
    __syncthreads();

    // Step 3: Solve M = (I + A)^-1 via 6-step parallel block-doubling (b = 1, 2, 4, 8, 16, 32).
    // Initialize M = I (reusing u.inv.M / u.inv.T now that u.qk is dead).
    for (uint32_t idx = tid; idx < kWyChunkSub * kWyChunkSub; idx += 256u) {
        const uint32_t i = idx / kWyChunkSub;
        const uint32_t j = idx - i * kWyChunkSub;
        u.inv.M[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // b = 1: M[2m+1][2m] = -A[2m+1][2m]
    if (tid < (kWyChunkSub >> 1)) {
        const uint32_t r = tid * 2u + 1u;
        u.inv.M[r][r - 1u] = -s_A[r][r - 1u];
    }
    __syncthreads();

    // b = 2, 4, 8, 16, 32: off-diagonal Schur merge M10 = -M11 @ (A10 @ M00).
    for (uint32_t b = 2u; b <= 32u; b <<= 1) {
        const uint32_t step = b << 1;
        // Phase A: T10 = A10 @ M00 for every (i, j) in active off-diagonal b x b blocks.
        for (uint32_t idx = tid; idx < kWyChunkSub * kWyChunkSub; idx += 256u) {
            const uint32_t i = idx / kWyChunkSub;
            const uint32_t j = idx - i * kWyChunkSub;
            const uint32_t blk = i & ~(step - 1u);
            if (i >= blk + b && j >= blk && j < blk + b) {
                float sum = 0.0f;
                for (uint32_t k = j; k < blk + b; ++k) {
                    sum = fmaf(s_A[i][k], u.inv.M[k][j], sum);
                }
                u.inv.T[i][j] = sum;
            }
        }
        __syncthreads();

        // Phase B: M10 = -M11 @ T10.
        for (uint32_t idx = tid; idx < kWyChunkSub * kWyChunkSub; idx += 256u) {
            const uint32_t i = idx / kWyChunkSub;
            const uint32_t j = idx - i * kWyChunkSub;
            const uint32_t blk = i & ~(step - 1u);
            if (i >= blk + b && j >= blk && j < blk + b) {
                float sum = 0.0f;
                for (uint32_t k = blk + b; k <= i; ++k) {
                    sum = fmaf(u.inv.M[i][k], u.inv.T[k][j], sum);
                }
                u.inv.M[i][j] = -sum;
            }
        }
        __syncthreads();
    }

    // Store M[48][48] to rec.M (coalesced).
    for (uint32_t idx = tid; idx < kWyChunkSub * kWyChunkSub; idx += 256u) {
        const uint32_t i = idx / kWyChunkSub;
        const uint32_t j = idx - i * kWyChunkSub;
        rec.M[idx] = u.inv.M[i][j];
    }
}

// ============================================================================
// Pass 2 (`gdp_wy_scan_kernel`, Grid: (2, h_v), Block: 256):
//   2 CTAs per head (each CTA owns 32 value rows of the 64x128 state).
//   State tile S[32][128] stays in 16 FP32 registers/thread across all chunks!
//   Total static SMEM: 40.5 KiB (< 48 KiB on sm_61..sm_120a, 2 CTAs/SM on sm_89/120a).
// ============================================================================
__global__ __launch_bounds__(256, 2) void gdp_wy_scan_kernel(
    float* __restrict__ state,
    const float* __restrict__ qkv_conv,
    const GdpWyChunkRec* __restrict__ recs,
    float* __restrict__ raw_out,
    uint32_t batch_tokens,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t raw_out_stride,
    uint32_t h_qk,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    bool write_state) {
    const uint32_t v_tile = blockIdx.x;  // 0 or 1 (32 rows each)
    const uint32_t h = blockIdx.y;
    const uint32_t qh = h / ratio_v_per_k;
    const uint32_t v_base = v_tile * 32u;
    const uint32_t tid = threadIdx.x;

    const uint32_t row_local = tid >> 3;  // 0..31 (state row inside this CTA's 32 rows)
    const uint32_t lane_k = tid & 7u;     // 0..7  (4 float4 cols = 16 floats along d_k)
    const uint32_t r_lane = tid & 31u;    // 0..31 (for warp-uniform row ops)
    const uint32_t warp_id = tid >> 5;    // 0..7

    const uint32_t q_dim = h_qk * kGdpDk;
    const uint32_t k_dim = kGdpNh * h_qk * kGdpDk;

    // Union of s_Q[16][128] (8 KiB) and s_delta[48][32] (6 KiB).
    union QDeltaUnion {
        float Q[kWyChunkTok][kGdpDk];      // 8 KiB
        float delta[kWyChunkSub][32];      // 6 KiB
    };
    __shared__ alignas(16) float s_K[kWyChunkSub][kGdpDk];  // 24 KiB
    __shared__ alignas(16) QDeltaUnion u;                   //  8 KiB
    __shared__ alignas(16) float s_rhs[kWyChunkSub][32];    //  6 KiB
    __shared__ alignas(16) float s_SQ[kWyChunkTok][32];     //  2 KiB
    __shared__ float s_beta[kWyChunkSub];
    __shared__ float s_exp_G[kWyChunkTok];
    __shared__ float s_exp_Glast_m_G[kWyChunkTok];

    // Load S_tile[32][128] ONCE into 16 FP32 registers/thread.
    float* head_state = state + static_cast<size_t>(h) * kGdpDv * kGdpDk;
    float4 s_reg[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t c = i * 32u + lane_k * 4u;
        s_reg[i] = *reinterpret_cast<const float4*>(
            head_state + static_cast<size_t>(v_base + row_local) * kGdpDk + c);
    }

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const GdpWyChunkRec& rec = recs[static_cast<size_t>(h) * n_chunks + ch];
        const uint32_t nb = rec.nb;
        const uint32_t ns = nb * kGdpNh;
        const uint32_t t0 = ch * kWyChunkTok;

        // Step 1: Load chunk scalars, normalized Q[nb][128], and normalized K[ns][128] into SMEM.
        if (tid < kWyChunkSub) {
            s_beta[tid] = rec.beta[tid];
        }
        if (tid < kWyChunkTok) {
            s_exp_G[tid] = rec.exp_G[tid];
            s_exp_Glast_m_G[tid] = rec.exp_Glast_m_G[tid];
        }

        const uint32_t vec_id = tid >> 2;  // 0..63
        const uint32_t sub = tid & 3u;     // 0..3
        if (vec_id < kWyChunkTok) {
            if (vec_id < nb && raw_out != nullptr) {
                const float inv = rec.inv_norm_q[vec_id];
                const float* src = qkv_conv + static_cast<size_t>(t0 + vec_id) * qkv_stride +
                                   static_cast<size_t>(qh) * kGdpDk;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t d = sub * 32u + i * 4u;
                    float4 v = *reinterpret_cast<const float4*>(src + d);
                    v.x *= inv;
                    v.y *= inv;
                    v.z *= inv;
                    v.w *= inv;
                    *reinterpret_cast<float4*>(&u.Q[vec_id][d]) = v;
                }
            }
        } else {
            const uint32_t s = vec_id - kWyChunkTok;
            if (s < ns) {
                const float inv = rec.inv_norm_k[s];
                const uint32_t r_tok = s / kGdpNh;
                const uint32_t j = s - r_tok * kGdpNh;
                const float* src = qkv_conv + static_cast<size_t>(t0 + r_tok) * qkv_stride +
                                   q_dim + static_cast<size_t>(j * h_qk + qh) * kGdpDk;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t d = sub * 32u + i * 4u;
                    float4 v = *reinterpret_cast<const float4*>(src + d);
                    v.x *= inv;
                    v.y *= inv;
                    v.z *= inv;
                    v.w *= inv;
                    *reinterpret_cast<float4*>(&s_K[s][d]) = v;
                }
            }
        }
        __syncthreads();

        // Step 2: Compute rhs[s][row_local] = beta[s] * (V[s][v_row] - exp_G[s/3] * (S @ K[s]))
        //         and SQ[r][row_local] = S @ Q[r] (if raw_out != nullptr).
        for (uint32_t s = 0u; s < ns; ++s) {
            float dot = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t c = i * 32u + lane_k * 4u;
                const float4 kv = *reinterpret_cast<const float4*>(&s_K[s][c]);
                dot += dot4(s_reg[i], kv);
            }
            dot = subwarp8_sum(dot);
            if (lane_k == 0u) {
                const uint32_t r_tok = s / kGdpNh;
                const uint32_t j = s - r_tok * kGdpNh;
                const float v_val = qkv_conv[static_cast<size_t>(t0 + r_tok) * qkv_stride +
                                             q_dim + k_dim + static_cast<size_t>(j * h_v + h) * kGdpDv +
                                             v_base + row_local];
                const float eg = s_exp_G[r_tok];
                const float sk_decayed = (eg == 0.0f) ? 0.0f : (eg * dot);
                s_rhs[s][row_local] = s_beta[s] * (v_val - sk_decayed);
            }
        }

        if (raw_out != nullptr) {
            for (uint32_t r = 0u; r < nb; ++r) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t c = i * 32u + lane_k * 4u;
                    const float4 qv = *reinterpret_cast<const float4*>(&u.Q[r][c]);
                    dot += dot4(s_reg[i], qv);
                }
                dot = subwarp8_sum(dot);
                if (lane_k == 0u) {
                    s_SQ[r][row_local] = dot;
                }
            }
        }
        __syncthreads();

        // Step 3: Delta[s][r_lane] = M[s][0..s] @ rhs[0..s][r_lane] (reusing u.delta).
        // Warp-uniform s => zero bank conflicts on s_rhs and broadcast L1 reads on rec.M!
        for (uint32_t s = warp_id; s < ns; s += 8u) {
            float acc = s_rhs[s][r_lane];
            const float* m_row = rec.M + static_cast<size_t>(s) * kWyChunkSub;
            for (uint32_t j = 0u; j < s; ++j) {
                acc = fmaf(m_row[j], s_rhs[j][r_lane], acc);
            }
            u.delta[s][r_lane] = acc;
        }
        __syncthreads();

        // Step 4: Intra-chunk output O[r][r_lane] = exp_G[r] * SQ[r] + P[r] @ Delta.
        if (raw_out != nullptr) {
            for (uint32_t r = warp_id; r < nb; r += 8u) {
                const float eg = s_exp_G[r];
                float o_val = (eg == 0.0f) ? 0.0f : (eg * s_SQ[r][r_lane]);
                const float* p_row = rec.P + static_cast<size_t>(r) * kWyChunkSub;
                const uint32_t s_end = r * kGdpNh + kGdpNh;
                for (uint32_t s = 0u; s < s_end; ++s) {
                    o_val = fmaf(p_row[s], u.delta[s][r_lane], o_val);
                }
                raw_out[static_cast<size_t>(t0 + r) * raw_out_stride +
                        static_cast<size_t>(h) * kGdpDv + v_base + r_lane] = o_val;
            }
        }

        // Step 5: Advance S_tile in registers: S = exp_Glast * S + sum_s (exp_Glast_m_G[s/3] * delta[s]) * K[s]^T.
        if (write_state || (ch + 1u < n_chunks)) {
            const float eg_last = rec.exp_Glast;
            if (eg_last == 0.0f) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    s_reg[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    s_reg[i].x *= eg_last;
                    s_reg[i].y *= eg_last;
                    s_reg[i].z *= eg_last;
                    s_reg[i].w *= eg_last;
                }
            }

            for (uint32_t s = 0u; s < ns; ++s) {
                const float d = u.delta[s][row_local] * s_exp_Glast_m_G[s / kGdpNh];
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t c = i * 32u + lane_k * 4u;
                    const float4 kv = *reinterpret_cast<const float4*>(&s_K[s][c]);
                    s_reg[i].x = fmaf(d, kv.x, s_reg[i].x);
                    s_reg[i].y = fmaf(d, kv.y, s_reg[i].y);
                    s_reg[i].z = fmaf(d, kv.z, s_reg[i].z);
                    s_reg[i].w = fmaf(d, kv.w, s_reg[i].w);
                }
            }
        }

        if (ch + 1u < n_chunks) {
            __syncthreads();
        }
    }

    if (write_state) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c = i * 32u + lane_k * 4u;
            *reinterpret_cast<float4*>(
                head_state + static_cast<size_t>(v_base + row_local) * kGdpDk + c) = s_reg[i];
        }
    }
}

// ============================================================================
// 4B. V2 FP16 Tensor-Core 2-Pass Chunkwise Block-WY Prefill (sm_80+, 16 tok = 48 sub-steps)
//
// Pass 1 (`gdp_wy_prep_v2_kernel`, Grid: (n_chunks, h_v), Block: 128, ~22.0 KiB SMEM -> 4 CTAs/SM):
//   - Warp-parallel L2-norm + FP16 swizzled Q[16][128], K[48][128] + warp-scan FP32 gates.
//   - Balanced 4-warp FP16-TC mma.m16n8k16 (FP32 acc) for lower-tri KK[48][48] and QK[16][48].
//   - Pure FP32 3-block 16x16 Schur inversion M = (I + A)^-1 (zero FP16 error in triangular solve!).
//   - Exact power-of-2 exponent scaling (gdp_pow2_scale) into [4.0, 8.0) before packing FP16 M/P.
//
// Pass 2 (`gdp_wy_scan_v2_kernel`, Grid: (4, h_v) = 96 CTAs on Nano, Block: 128, ~23.3 KiB SMEM):
//   - DV = 16 value rows/CTA -> 96 CTAs (Nano) / 160 CTAs (Flash) <= 170 SMs on RTX 5090 (0 wave tail!).
//   - Register-resident FP32 state S[4][4] (16 regs/thread; 4 warps x 32 K-cols = 128 cols).
//   - Stacked [K(48); Q(16)] @ S^T gives exact 4-warp balance (16 MMAs/warp) in Phase A+B.
//   - 0-bank-conflict XOR swizzles (swiz128 & exact bijective swiz48) + ldmatrix (.trans for K^T).
//   - Exact 5 __syncthreads() per 16-tok chunk; Phase D (Warp 3) overlaps with Phase E (Warps 0..2).
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ float gdp_warp_reduce_max_abs_f32(float v) {
#if __CUDA_ARCH__ >= 1200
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

__device__ __forceinline__ uint32_t gdp_pack_f32x2_f16x2_u32(float a, float b) {
    const __half2 h2 = __halves2half2(__float2half(a), __float2half(b));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint2 gdp_pack_f32x4_f16x4_u2(float4 v) {
    return make_uint2(gdp_pack_f32x2_f16x2_u32(v.x, v.y), gdp_pack_f32x2_f16x2_u32(v.z, v.w));
}

__device__ __forceinline__ void gdp_pow2_scale(float max_abs, float& out_scale, float& out_inv_scale) {
    if (max_abs <= 1e-30f) {
        out_scale = 1.0f;
        out_inv_scale = 1.0f;
        return;
    }
    const int bits = __float_as_int(max_abs);
    const int true_exp = ((bits >> 23) & 0xFF) - 127;
    // Scale max_abs into [4.0, 8.0) via exact power of 2 (0 rounding error, immune to FP16 overflow/underflow).
    int shift = 2 - true_exp;
    if (shift > 100) shift = 100;
    if (shift < -100) shift = -100;
    out_scale = __int_as_float((shift + 127) << 23);
    out_inv_scale = __int_as_float((-shift + 127) << 23);
}

__device__ __forceinline__ float4 gdp_ld_global_nc_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float2 gdp_ld_global_nc_f2(const float* ptr) {
    float2 v;
    asm volatile("ld.global.nc.v2.f32 {%0, %1}, [%2];\n"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 gdp_ld_global_nc_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// 16B-chunk XOR swizzles (zero bank conflicts for ldmatrix.x4 / ldmatrix.x2 / ldmatrix.x2.trans).
// swiz128: exact bijection on [0, 128).
// swiz48:  XORs only chunk bit 0 (pairs {0,1}, {2,3}, {4,5}) -> exact bijection on [0, 48) and
//          eliminates the 2-way conflict between rows r and r+4 (since 48*2 = 96B = 24 banks == -8 mod 32).
__device__ __forceinline__ int gdp_swiz128(int r, int c) {
    return (c & 7) | (((c >> 3) ^ (r & 7)) << 3);
}

__device__ __forceinline__ int gdp_swiz48(int r, int c) {
    return c ^ (((r >> 2) & 1) << 3);
}

__device__ __forceinline__ uint32_t gdp_smem_u32_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void gdp_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    const uint32_t addr = gdp_smem_u32_addr(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void gdp_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t addr = gdp_smem_u32_addr(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void gdp_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t addr = gdp_smem_u32_addr(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void gdp_mma_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int kRows>
__device__ __forceinline__ void gdp_load_a_128(
    const __half (&tile)[kRows][128], int r0, int ko, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const int lr = r0 + (lane & 15);
    const int lc = ko + ((lane >> 4) << 3);
    gdp_ldmatrix_x4(a0, a1, a2, a3, &tile[lr][gdp_swiz128(lr, lc)]);
}

template <int kRows>
__device__ __forceinline__ void gdp_load_b_128(
    const __half (&tile)[kRows][128], int c0, int ko, int lane,
    uint32_t& b0, uint32_t& b1) {
    const int lr = c0 + (lane & 7);
    const int lc = ko + (((lane >> 3) & 1) << 3);
    gdp_ldmatrix_x2(b0, b1, &tile[lr][gdp_swiz128(lr, lc)]);
}

template <int kRows>
__device__ __forceinline__ void gdp_load_b_128_trans(
    const __half (&tile)[kRows][128], int to, int kc, int lane,
    uint32_t& b0, uint32_t& b1) {
    const int lr = to + (lane & 15);
    gdp_ldmatrix_x2_trans(b0, b1, &tile[lr][gdp_swiz128(lr, kc)]);
}

template <int kRows>
__device__ __forceinline__ void gdp_load_a_48(
    const __half (&tile)[kRows][48], int r0, int ko, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const int lr = r0 + (lane & 15);
    const int lc = ko + ((lane >> 4) << 3);
    gdp_ldmatrix_x4(a0, a1, a2, a3, &tile[lr][gdp_swiz48(lr, lc)]);
}

template <int kRows>
__device__ __forceinline__ void gdp_load_b_48(
    const __half (&tile)[kRows][48], int c0, int ko, int lane,
    uint32_t& b0, uint32_t& b1) {
    const int lr = c0 + (lane & 7);
    const int lc = ko + (((lane >> 3) & 1) << 3);
    gdp_ldmatrix_x2(b0, b1, &tile[lr][gdp_swiz48(lr, lc)]);
}
#endif

struct GdpWyPrepV2Smem {
    union {
        struct {
            alignas(16) __half q[kWyChunkTok][kGdpDk];  //  4,096 B
            alignas(16) __half k[kWyChunkSub][kGdpDk];  // 12,288 B
        } qk;                                           // 16,384 B
        struct {
            alignas(16) float s_A[kWyChunkSub][49];     //  9,408 B (stride 49: 0 bank conflicts)
            alignas(16) float s_M[kWyChunkSub][49];     //  9,408 B
            union {
                alignas(16) float s_P[kWyChunkTok][48]; //  3,072 B (live Phase 2->3)
                alignas(16) float s_T[32][17];          //  2,176 B (live Phase 4->5)
            } pt;                                       //  3,072 B
        } solve;                                        // 21,888 B
    } u;                                                // 21,888 B
    float s_G[kWyChunkTok];                             //     64 B
    float s_beta[kWyChunkSub];                          //    192 B
    float s_exp_G[kWyChunkTok];                         //     64 B
    float s_exp_Glast_m_G[kWyChunkTok];                 //     64 B
    float s_inv_q[kWyChunkTok];                         //     64 B
    float s_inv_k[kWyChunkSub];                         //    192 B
    float s_wmax[4];                                    //     16 B
    float s_exp_Glast;                                  //      4 B
    uint32_t pad[3];                                    //     12 B -> total 22,560 B (22.03 KiB)
};
static_assert(sizeof(GdpWyPrepV2Smem) == 22560u, "GdpWyPrepV2Smem must be 22,560 B (<= 24 KiB -> 4 CTAs/SM)");

__global__ __launch_bounds__(128, 4) void gdp_wy_prep_v2_kernel(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    GdpWyChunkRecV2* __restrict__ recs,
    uint32_t batch_tokens,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t a_row_stride,
    uint32_t b_row_stride,
    uint32_t h_qk,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float l2_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ GdpWyPrepV2Smem sm;

    const uint32_t ch = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t qh = h / ratio_v_per_k;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    const uint32_t t0 = ch * kWyChunkTok;
    const uint32_t nb = (t0 + kWyChunkTok <= batch_tokens) ? kWyChunkTok : (batch_tokens - t0);
    const uint32_t ns = nb * kGdpNh;
    const uint32_t q_dim = h_qk * kGdpDk;
    GdpWyChunkRecV2& rec = recs[static_cast<size_t>(h) * n_chunks + ch];

    // Step 1: Load Q[16][128] and K[48][128], L2-normalize into swizzled FP16 SMEM,
    //         and compute FP32 gates G / exp_G / exp_Glast_m_G / beta in parallel.
    const int col = lane * 4;
#pragma unroll
    for (int r = wid; r < 16; r += 4) {
        const int sw = gdp_swiz128(r, col);
        if (r < static_cast<int>(nb)) {
            const float* src = qkv_conv + static_cast<size_t>(t0 + r) * qkv_stride +
                               static_cast<size_t>(qh) * kGdpDk + col;
            const float4 qv = gdp_ld_global_nc_f4(src);
            const float qsq = warp_sum(dot4(qv, qv));
            const float qi = rsqrtf(qsq + l2_eps);
            if (lane == 0) sm.s_inv_q[r] = qi;
            *reinterpret_cast<uint2*>(&sm.u.qk.q[r][sw]) =
                gdp_pack_f32x4_f16x4_u2(make_float4(qv.x * qi, qv.y * qi, qv.z * qi, qv.w * qi));
        } else {
            if (lane == 0) sm.s_inv_q[r] = 0.0f;
            *reinterpret_cast<uint2*>(&sm.u.qk.q[r][sw]) = make_uint2(0u, 0u);
        }
    }
#pragma unroll
    for (int s = wid; s < 48; s += 4) {
        const int sw = gdp_swiz128(s, col);
        if (s < static_cast<int>(ns)) {
            const uint32_t r_tok = static_cast<uint32_t>(s) / kGdpNh;
            const uint32_t j = static_cast<uint32_t>(s) - r_tok * kGdpNh;
            const float* src = qkv_conv + static_cast<size_t>(t0 + r_tok) * qkv_stride +
                               q_dim + static_cast<size_t>(j * h_qk + qh) * kGdpDk + col;
            const float4 kv = gdp_ld_global_nc_f4(src);
            const float ksq = warp_sum(dot4(kv, kv));
            const float ki = rsqrtf(ksq + l2_eps);
            if (lane == 0) sm.s_inv_k[s] = ki;
            *reinterpret_cast<uint2*>(&sm.u.qk.k[s][sw]) =
                gdp_pack_f32x4_f16x4_u2(make_float4(kv.x * ki, kv.y * ki, kv.z * ki, kv.w * ki));
        } else {
            if (lane == 0) sm.s_inv_k[s] = 0.0f;
            *reinterpret_cast<uint2*>(&sm.u.qk.k[s][sw]) = make_uint2(0u, 0u);
        }
    }

    // Warp 0: warp-parallel prefix sum for G[0..15] in FP32.
    if (wid == 0) {
        float g_val = 0.0f;
        if (lane < static_cast<int>(nb)) {
            const float neg_exp_A = -expf(A_log[h]);
            const float dt_b = dt_bias[h];
            const float a_val = a_in[static_cast<size_t>(t0 + lane) * a_row_stride + h];
            g_val = neg_exp_A * softplus_fp32(a_val + dt_b);
            if (has_decay_lower_bound && g_val < decay_lower_bound) {
                g_val = decay_lower_bound;
            }
        }
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, g_val, off);
            if (lane >= off) g_val += prev;
        }
        const float G_last = __shfl_sync(0xffffffffu, g_val, (nb > 0u) ? static_cast<int>(nb - 1u) : 0);
        if (lane < 16) {
            sm.s_G[lane] = (lane < static_cast<int>(nb)) ? g_val : G_last;
            sm.s_exp_G[lane] = (lane < static_cast<int>(nb)) ? gdp_exp_accurate(g_val) : 0.0f;
            sm.s_exp_Glast_m_G[lane] = (lane < static_cast<int>(nb)) ? gdp_exp_accurate(G_last - g_val) : 0.0f;
        }
        if (lane == 0) {
            sm.s_exp_Glast = (nb > 0u) ? gdp_exp_accurate(G_last) : 1.0f;
        }
    }
    // Warps 1..2 (tid 32..79): compute beta[0..47] = sigmoid(b).
    if (tid >= 32 && tid < 80) {
        const uint32_t s = static_cast<uint32_t>(tid - 32);
        float bv = 0.0f;
        if (s < ns) {
            const uint32_t r_tok = s / kGdpNh;
            const uint32_t j = s - r_tok * kGdpNh;
            const float b_raw =
                b_in[static_cast<size_t>(t0 + r_tok) * b_row_stride + static_cast<size_t>(j) * h_v + h];
            bv = sigmoidf_fp32(b_raw);
        }
        sm.s_beta[s] = bv;
    }
    __syncthreads();

    // Step 2: FP16-TC mma.m16n8k16 (FP32 acc) for lower-tri KK[48][48] (6 blocks) & QK[16][48] (3 blocks).
    // Warp 0 (c0=0):  KK(0,0), KK(16,0)
    // Warp 1 (c0=0):  KK(32,0), QK(0,0)
    // Warp 2 (c0=16): KK(16,16), KK(32,16), QK(0,16)
    // Warp 3 (c0=32): KK(32,32), QK(0,32)
    const int c0 = (wid <= 1) ? 0 : ((wid == 2) ? 16 : 32);
    const int k_rA = (wid == 0) ? 0 : ((wid == 2) ? 16 : 32);
    const bool has_kB = (wid == 0 || wid == 2);
    const int k_rB = (wid == 0) ? 16 : 32;
    const bool has_qk = (wid >= 1);

    float kkA0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float kkA1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float kkB0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float kkB1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qk0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qk1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        const int ko = ki * 16;
        uint32_t b00, b01, b10, b11;
        gdp_load_b_128(sm.u.qk.k, c0, ko, lane, b00, b01);
        gdp_load_b_128(sm.u.qk.k, c0 + 8, ko, lane, b10, b11);

        uint32_t a0, a1, a2, a3;
        gdp_load_a_128(sm.u.qk.k, k_rA, ko, lane, a0, a1, a2, a3);
        gdp_mma_f16_f32(kkA0[0], kkA0[1], kkA0[2], kkA0[3], a0, a1, a2, a3, b00, b01);
        gdp_mma_f16_f32(kkA1[0], kkA1[1], kkA1[2], kkA1[3], a0, a1, a2, a3, b10, b11);

        if (has_kB) {
            gdp_load_a_128(sm.u.qk.k, k_rB, ko, lane, a0, a1, a2, a3);
            gdp_mma_f16_f32(kkB0[0], kkB0[1], kkB0[2], kkB0[3], a0, a1, a2, a3, b00, b01);
            gdp_mma_f16_f32(kkB1[0], kkB1[1], kkB1[2], kkB1[3], a0, a1, a2, a3, b10, b11);
        }
        if (has_qk) {
            gdp_load_a_128(sm.u.qk.q, 0, ko, lane, a0, a1, a2, a3);
            gdp_mma_f16_f32(qk0[0], qk0[1], qk0[2], qk0[3], a0, a1, a2, a3, b00, b01);
            gdp_mma_f16_f32(qk1[0], qk1[1], qk1[2], qk1[3], a0, a1, a2, a3, b10, b11);
        }
    }
    __syncthreads();  // sm.u.qk is now dead; safe to write sm.u.solve!

    // Step 3: Materialize strictly lower-tri s_A[48][49] and causal s_P[16][48] directly from regs.
    const int col0 = c0 + t4 * 2;
    const int col1 = col0 + 1;
    const int col2 = c0 + 8 + t4 * 2;
    const int col3 = col2 + 1;

    auto write_A_block = [&](int r0, const float d0[4], const float d1[4]) {
        const int r_lo = r0 + grp;
        const int r_hi = r_lo + 8;
        auto eval_A = [&](int r, int c, float dot) -> float {
            if (r < static_cast<int>(ns) && c < r) {
                return sm.s_beta[r] * gdp_exp_accurate(sm.s_G[r / 3] - sm.s_G[c / 3]) * dot;
            }
            return 0.0f;
        };
        sm.u.solve.s_A[r_lo][col0] = eval_A(r_lo, col0, d0[0]);
        sm.u.solve.s_A[r_lo][col1] = eval_A(r_lo, col1, d0[1]);
        sm.u.solve.s_A[r_hi][col0] = eval_A(r_hi, col0, d0[2]);
        sm.u.solve.s_A[r_hi][col1] = eval_A(r_hi, col1, d0[3]);
        sm.u.solve.s_A[r_lo][col2] = eval_A(r_lo, col2, d1[0]);
        sm.u.solve.s_A[r_lo][col3] = eval_A(r_lo, col3, d1[1]);
        sm.u.solve.s_A[r_hi][col2] = eval_A(r_hi, col2, d1[2]);
        sm.u.solve.s_A[r_hi][col3] = eval_A(r_hi, col3, d1[3]);
    };

    write_A_block(k_rA, kkA0, kkA1);
    if (has_kB) {
        write_A_block(k_rB, kkB0, kkB1);
    }

    float p_max_loc = 0.0f;
    if (has_qk) {
        const int r_lo = grp;
        const int r_hi = grp + 8;
        auto eval_P = [&](int r, int c, float dot) -> float {
            if (r < static_cast<int>(nb) && c <= r * 3 + 2) {
                const float v = kGdpInvSqrtDk * gdp_exp_accurate(sm.s_G[r] - sm.s_G[c / 3]) * dot;
                p_max_loc = fmaxf(p_max_loc, fabsf(v));
                return v;
            }
            return 0.0f;
        };
        sm.u.solve.pt.s_P[r_lo][col0] = eval_P(r_lo, col0, qk0[0]);
        sm.u.solve.pt.s_P[r_lo][col1] = eval_P(r_lo, col1, qk0[1]);
        sm.u.solve.pt.s_P[r_hi][col0] = eval_P(r_hi, col0, qk0[2]);
        sm.u.solve.pt.s_P[r_hi][col1] = eval_P(r_hi, col1, qk0[3]);
        sm.u.solve.pt.s_P[r_lo][col2] = eval_P(r_lo, col2, qk1[0]);
        sm.u.solve.pt.s_P[r_lo][col3] = eval_P(r_lo, col3, qk1[1]);
        sm.u.solve.pt.s_P[r_hi][col2] = eval_P(r_hi, col2, qk1[2]);
        sm.u.solve.pt.s_P[r_hi][col3] = eval_P(r_hi, col3, qk1[3]);
    }
    p_max_loc = gdp_warp_reduce_max_abs_f32(p_max_loc);
    if (lane == 0) sm.s_wmax[wid] = p_max_loc;
    __syncthreads();

    // Emit pow2-scaled FP16 P[16][48] to rec.p_f16 while solving diagonal blocks M00/M11/M22!
    const float p_max = fmaxf(fmaxf(sm.s_wmax[0], sm.s_wmax[1]), fmaxf(sm.s_wmax[2], sm.s_wmax[3]));
    float p_scale = 1.0f, p_inv_scale = 1.0f;
    gdp_pow2_scale(p_max, p_scale, p_inv_scale);
    if (tid < 96) {
        const int r = tid / 6;
        const int c = (tid - r * 6) * 8;
        const float* pr = &sm.u.solve.pt.s_P[r][c];
        *reinterpret_cast<uint4*>(&rec.p_f16[r][c]) = make_uint4(
            gdp_pack_f32x2_f16x2_u32(pr[0] * p_scale, pr[1] * p_scale),
            gdp_pack_f32x2_f16x2_u32(pr[2] * p_scale, pr[3] * p_scale),
            gdp_pack_f32x2_f16x2_u32(pr[4] * p_scale, pr[5] * p_scale),
            gdp_pack_f32x2_f16x2_u32(pr[6] * p_scale, pr[7] * p_scale));
    }
    if (tid == 0) {
        rec.p_inv_scale = p_inv_scale;
    }

    // Zero upper-triangular 16x16 blocks of s_M: (0,16), (0,32), (16,32).
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = tid + k * 128;
        const int lr = idx >> 4;
        const int lc = idx & 15;
        sm.u.solve.s_M[lr][16 + lc] = 0.0f;
        sm.u.solve.s_M[lr][32 + lc] = 0.0f;
        sm.u.solve.s_M[16 + lr][32 + lc] = 0.0f;
    }

    // Step 4a: Pure FP32 forward substitution on the three 16x16 diagonal blocks M00, M11, M22 (48 threads).
    if (tid < 48) {
        const int blk = tid >> 4;
        const int lc = tid & 15;
        const int base = blk * 16;
        const int mc = base + lc;
        for (int lr = 0; lr < lc; ++lr) {
            sm.u.solve.s_M[base + lr][mc] = 0.0f;
        }
        sm.u.solve.s_M[mc][mc] = (mc < static_cast<int>(ns)) ? 1.0f : 0.0f;
        const int row_end = (base + 16 < static_cast<int>(ns)) ? (base + 16) : static_cast<int>(ns);
        for (int r = mc + 1; r < row_end; ++r) {
            float acc = 0.0f;
            for (int k = mc; k < r; ++k) {
                acc = fmaf(sm.u.solve.s_A[r][k], sm.u.solve.s_M[k][mc], acc);
            }
            sm.u.solve.s_M[r][mc] = -acc;
        }
        const int z_start = (mc + 1 > row_end) ? (mc + 1) : row_end;
        for (int r = z_start; r < base + 16; ++r) {
            sm.u.solve.s_M[r][mc] = 0.0f;
        }
    }
    __syncthreads();  // pt.s_P is done; M00/M11/M22 are ready; safe to reuse pt.s_T!

    // Step 4b: Pure FP32 Schur sub-diagonal blocks M10 = -M11 @ (A10 @ M00), M21 = -M22 @ (A21 @ M11).
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = tid + k * 128;
        const int lr = idx >> 4;
        const int lc = idx & 15;
        float t10 = 0.0f;
        if (16 + lr < static_cast<int>(ns)) {
            for (int j = lc; j < 16; ++j) {
                t10 = fmaf(sm.u.solve.s_A[16 + lr][j], sm.u.solve.s_M[j][lc], t10);
            }
        }
        sm.u.solve.pt.s_T[lr][lc] = t10;

        float t21 = 0.0f;
        if (32 + lr < static_cast<int>(ns)) {
            for (int j = lc; j < 16; ++j) {
                t21 = fmaf(sm.u.solve.s_A[32 + lr][16 + j], sm.u.solve.s_M[16 + j][16 + lc], t21);
            }
        }
        sm.u.solve.pt.s_T[16 + lr][lc] = t21;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = tid + k * 128;
        const int lr = idx >> 4;
        const int lc = idx & 15;
        float m10 = 0.0f;
        if (16 + lr < static_cast<int>(ns)) {
            for (int j = 0; j <= lr; ++j) {
                m10 = fmaf(sm.u.solve.s_M[16 + lr][16 + j], sm.u.solve.pt.s_T[j][lc], m10);
            }
            m10 = -m10;
        }
        sm.u.solve.s_M[16 + lr][lc] = m10;

        float m21 = 0.0f;
        if (32 + lr < static_cast<int>(ns)) {
            for (int j = 0; j <= lr; ++j) {
                m21 = fmaf(sm.u.solve.s_M[32 + lr][32 + j], sm.u.solve.pt.s_T[16 + j][lc], m21);
            }
            m21 = -m21;
        }
        sm.u.solve.s_M[32 + lr][16 + lc] = m21;
    }
    __syncthreads();

    // Step 5: Pure FP32 bottom-left Schur block M20 = -M22 @ (A20 @ M00 + A21 @ M10).
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = tid + k * 128;
        const int lr = idx >> 4;
        const int lc = idx & 15;
        float t20 = 0.0f;
        if (32 + lr < static_cast<int>(ns)) {
            for (int j = lc; j < 16; ++j) {
                t20 = fmaf(sm.u.solve.s_A[32 + lr][j], sm.u.solve.s_M[j][lc], t20);
            }
            for (int j = 0; j < 16; ++j) {
                t20 = fmaf(sm.u.solve.s_A[32 + lr][16 + j], sm.u.solve.s_M[16 + j][lc], t20);
            }
        }
        sm.u.solve.pt.s_T[lr][lc] = t20;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = tid + k * 128;
        const int lr = idx >> 4;
        const int lc = idx & 15;
        float m20 = 0.0f;
        if (32 + lr < static_cast<int>(ns)) {
            for (int j = 0; j <= lr; ++j) {
                m20 = fmaf(sm.u.solve.s_M[32 + lr][32 + j], sm.u.solve.pt.s_T[j][lc], m20);
            }
            m20 = -m20;
        }
        sm.u.solve.s_M[32 + lr][lc] = m20;
    }
    __syncthreads();

    // Step 6: Pow2-scale M[48][48] -> rec.m_f16 + store chunk metadata.
    float m_max_loc = 0.0f;
    for (int idx = tid; idx < 2304; idx += 128) {
        const int r = idx / 48;
        const int c = idx - r * 48;
        m_max_loc = fmaxf(m_max_loc, fabsf(sm.u.solve.s_M[r][c]));
    }
    m_max_loc = gdp_warp_reduce_max_abs_f32(m_max_loc);
    if (lane == 0) sm.s_wmax[wid] = m_max_loc;
    __syncthreads();

    const float m_max = fmaxf(fmaxf(sm.s_wmax[0], sm.s_wmax[1]), fmaxf(sm.s_wmax[2], sm.s_wmax[3]));
    float m_scale = 1.0f, m_inv_scale = 1.0f;
    gdp_pow2_scale(m_max, m_scale, m_inv_scale);

    for (int g = tid; g < 288; g += 128) {
        const int r = g / 6;
        const int c = (g - r * 6) * 8;
        const float* mr = &sm.u.solve.s_M[r][c];
        *reinterpret_cast<uint4*>(&rec.m_f16[r][c]) = make_uint4(
            gdp_pack_f32x2_f16x2_u32(mr[0] * m_scale, mr[1] * m_scale),
            gdp_pack_f32x2_f16x2_u32(mr[2] * m_scale, mr[3] * m_scale),
            gdp_pack_f32x2_f16x2_u32(mr[4] * m_scale, mr[5] * m_scale),
            gdp_pack_f32x2_f16x2_u32(mr[6] * m_scale, mr[7] * m_scale));
    }
    if (tid < 48) {
        rec.beta[tid] = sm.s_beta[tid];
        rec.inv_norm_k[tid] = sm.s_inv_k[tid];
    }
    if (tid < 16) {
        rec.exp_G[tid] = sm.s_exp_G[tid];
        rec.exp_Glast_m_G[tid] = sm.s_exp_Glast_m_G[tid];
        rec.inv_norm_q[tid] = sm.s_inv_q[tid];
    }
    if (tid == 0) {
        rec.exp_Glast = sm.s_exp_Glast;
        rec.m_inv_scale = m_inv_scale;
        rec.nb = nb;
    }
#else
    (void)qkv_conv; (void)a_in; (void)b_in; (void)A_log; (void)dt_bias; (void)recs;
    (void)batch_tokens; (void)n_chunks; (void)qkv_stride; (void)a_row_stride; (void)b_row_stride;
    (void)h_qk; (void)h_v; (void)ratio_v_per_k; (void)l2_eps; (void)has_decay_lower_bound;
    (void)decay_lower_bound;
#endif
}

struct GdpWyScanV2Smem {
    alignas(16) __half s_k[kWyChunkSub][kGdpDk];        // 12,288 B (live entire chunk)
    union {
        struct {
            alignas(16) __half s_q[kWyChunkTok][kGdpDk]; //  4,096 B (live Phase A+B)
            alignas(16) __half s_s[16][kGdpDk];          //  4,096 B (live Phase A+B: FP16 staging of S)
        } ab;                                            //  8,192 B
        struct {
            alignas(16) __half s_m[kWyChunkSub][kWyChunkSub];    //  4,608 B (live Phase C)
            alignas(16) __half s_p[kWyChunkTok][kWyChunkSub];    //  1,536 B (live Phase D)
            alignas(16) __half s_rhs[16][kWyChunkSub];           //  1,536 B (RHS^T, live Phase C)
        } cd;                                            //  7,680 B
    } u1;                                                //  8,192 B
    struct {
        alignas(16) __half s_dt[16][kWyChunkSub];        //  1,536 B (Delta^T, live Phase D)
        alignas(16) __half s_dst[16][kWyChunkSub];       //  1,536 B ((exp*Delta)^T, live Phase E)
    } dt;                                                //  3,072 B
    float s_beta[kWyChunkSub];                           //    192 B
    float s_exp_G[kWyChunkTok];                          //     64 B
    float s_exp_Glast_m_G[kWyChunkTok];                  //     64 B -> total 23,872 B (23.3 KiB)
};
static_assert(sizeof(GdpWyScanV2Smem) == 23872u, "GdpWyScanV2Smem must be 23,872 B (~23.3 KiB -> 4 CTAs/SM)");

__global__ __launch_bounds__(128, 4) void gdp_wy_scan_v2_kernel(
    float* __restrict__ state,
    const float* __restrict__ qkv_conv,
    const GdpWyChunkRecV2* __restrict__ recs,
    float* __restrict__ raw_out,
    uint32_t batch_tokens,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t raw_out_stride,
    uint32_t h_qk,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    bool write_state) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ GdpWyScanV2Smem sm;

    if (n_chunks == 0u) return;

    const int v_tile = static_cast<int>(blockIdx.x);  // 0..3 (varies fastest -> same head shares L2!)
    const uint32_t h = blockIdx.y;
    const uint32_t qh = h / ratio_v_per_k;
    const int v_base = v_tile * 16;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int vcol0 = t4 * 2;
    const int vcol2 = 8 + t4 * 2;

    const uint32_t q_dim = h_qk * kGdpDk;
    const uint32_t k_dim = kGdpNh * h_qk * kGdpDk;

    // 1. Load initial FP32 state S[16][128] directly into MMA accumulator registers S[4][4].
    // Each warp owns 32 K-cols (4 N-tiles of 8); state is [h_v, 64(V), 128(K)] row-major!
    float* head_state = state + static_cast<size_t>(h) * kGdpDv * kGdpDk;
    float S[4][4];
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int kc = wid * 32 + kt * 8 + t4 * 2;
        const float2 f01 = *reinterpret_cast<const float2*>(
            head_state + static_cast<size_t>(v_base + grp) * kGdpDk + kc);
        const float2 f23 = *reinterpret_cast<const float2*>(
            head_state + static_cast<size_t>(v_base + grp + 8) * kGdpDk + kc);
        S[kt][0] = f01.x;
        S[kt][1] = f01.y;
        S[kt][2] = f23.x;
        S[kt][3] = f23.y;
    }

    const GdpWyChunkRecV2* head_recs = recs + static_cast<size_t>(h) * n_chunks;
    const bool aligned_out_f2 =
        (raw_out != nullptr) && ((raw_out_stride & 1u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(raw_out) & 7u) == 0u);

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const GdpWyChunkRecV2* rec = head_recs + ch;
        const uint32_t t0 = ch * kWyChunkTok;
        const int nb = static_cast<int>(rec->nb);
        const int ns = nb * static_cast<int>(kGdpNh);

        // Stage 1 (before Barrier #1): pack reg S -> u1.ab.s_s, load normalized K -> s_k, Q -> u1.ab.s_q.
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<uint32_t*>(&sm.u1.ab.s_s[grp][gdp_swiz128(grp, kc)]) =
                gdp_pack_f32x2_f16x2_u32(S[kt][0], S[kt][1]);
            *reinterpret_cast<uint32_t*>(&sm.u1.ab.s_s[grp + 8][gdp_swiz128(grp + 8, kc)]) =
                gdp_pack_f32x2_f16x2_u32(S[kt][2], S[kt][3]);
        }

        const int col = lane * 4;
#pragma unroll
        for (int s = wid; s < 48; s += 4) {
            const int sw = gdp_swiz128(s, col);
            if (s < ns) {
                const uint32_t r_tok = static_cast<uint32_t>(s) / kGdpNh;
                const uint32_t j = static_cast<uint32_t>(s) - r_tok * kGdpNh;
                const float* src = qkv_conv + static_cast<size_t>(t0 + r_tok) * qkv_stride +
                                   q_dim + static_cast<size_t>(j * h_qk + qh) * kGdpDk + col;
                const float4 kv = gdp_ld_global_nc_f4(src);
                const float ik = rec->inv_norm_k[s];
                *reinterpret_cast<uint2*>(&sm.s_k[s][sw]) =
                    gdp_pack_f32x4_f16x4_u2(make_float4(kv.x * ik, kv.y * ik, kv.z * ik, kv.w * ik));
            } else {
                *reinterpret_cast<uint2*>(&sm.s_k[s][sw]) = make_uint2(0u, 0u);
            }
        }
        if (raw_out != nullptr) {
#pragma unroll
            for (int r = wid; r < 16; r += 4) {
                const int sw = gdp_swiz128(r, col);
                if (r < nb) {
                    const float* src = qkv_conv + static_cast<size_t>(t0 + r) * qkv_stride +
                                       static_cast<size_t>(qh) * kGdpDk + col;
                    const float4 qv = gdp_ld_global_nc_f4(src);
                    const float iq = rec->inv_norm_q[r];
                    *reinterpret_cast<uint2*>(&sm.u1.ab.s_q[r][sw]) =
                        gdp_pack_f32x4_f16x4_u2(make_float4(qv.x * iq, qv.y * iq, qv.z * iq, qv.w * iq));
                } else {
                    *reinterpret_cast<uint2*>(&sm.u1.ab.s_q[r][sw]) = make_uint2(0u, 0u);
                }
            }
        }
        if (tid < 48) {
            sm.s_beta[tid] = rec->beta[tid];
        }
        if (tid < 16) {
            sm.s_exp_G[tid] = rec->exp_G[tid];
            sm.s_exp_Glast_m_G[tid] = rec->exp_Glast_m_G[tid];
        }
        __syncthreads();  // Barrier #1

        // Prefetch V tile (Warps 0..2) and M/P records (all 4 warps) behind Phase A+B MMAs!
        float2 v_lo0 = make_float2(0.0f, 0.0f), v_lo1 = make_float2(0.0f, 0.0f);
        float2 v_hi0 = make_float2(0.0f, 0.0f), v_hi1 = make_float2(0.0f, 0.0f);
        const int s_lo = wid * 16 + grp;
        const int s_hi = s_lo + 8;
        if (wid < 3) {
            if (s_lo < ns) {
                const uint32_t rt = static_cast<uint32_t>(s_lo) / kGdpNh;
                const uint32_t j = static_cast<uint32_t>(s_lo) - rt * kGdpNh;
                const float* vp = qkv_conv + static_cast<size_t>(t0 + rt) * qkv_stride +
                                  q_dim + k_dim + static_cast<size_t>(j * h_v + h) * kGdpDv + v_base;
                v_lo0 = gdp_ld_global_nc_f2(vp + vcol0);
                v_lo1 = gdp_ld_global_nc_f2(vp + vcol2);
            }
            if (s_hi < ns) {
                const uint32_t rt = static_cast<uint32_t>(s_hi) / kGdpNh;
                const uint32_t j = static_cast<uint32_t>(s_hi) - rt * kGdpNh;
                const float* vp = qkv_conv + static_cast<size_t>(t0 + rt) * qkv_stride +
                                  q_dim + k_dim + static_cast<size_t>(j * h_v + h) * kGdpDv + v_base;
                v_hi0 = gdp_ld_global_nc_f2(vp + vcol0);
                v_hi1 = gdp_ld_global_nc_f2(vp + vcol2);
            }
        }
        const auto* m_u4 = reinterpret_cast<const uint4*>(&rec->m_f16[0][0]);
        const uint4 m_v0 = gdp_ld_global_nc_u4(m_u4 + tid);
        const uint4 m_v1 = gdp_ld_global_nc_u4(m_u4 + tid + 128);
        const uint4 m_v2 = (tid < 32) ? gdp_ld_global_nc_u4(m_u4 + tid + 256) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 p_v0 = (raw_out != nullptr && tid < 96)
                               ? gdp_ld_global_nc_u4(reinterpret_cast<const uint4*>(&rec->p_f16[0][0]) + tid)
                               : make_uint4(0u, 0u, 0u, 0u);

        // Phase A+B: Stacked [K(48); Q(16)] @ S[16, 128]^T -> exact 4-warp balance (16 MMAs/warp!).
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (wid < 3 || raw_out != nullptr) {
            const int row_base = (wid < 3) ? (wid * 16) : 0;
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int ko = ki * 16;
                uint32_t b00, b01, b10, b11;
                gdp_load_b_128(sm.u1.ab.s_s, 0, ko, lane, b00, b01);
                gdp_load_b_128(sm.u1.ab.s_s, 8, ko, lane, b10, b11);
                uint32_t a0, a1, a2, a3;
                if (wid < 3) {
                    gdp_load_a_128(sm.s_k, row_base, ko, lane, a0, a1, a2, a3);
                } else {
                    gdp_load_a_128(sm.u1.ab.s_q, 0, ko, lane, a0, a1, a2, a3);
                }
                gdp_mma_f16_f32(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b00, b01);
                gdp_mma_f16_f32(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b10, b11);
            }
        }

        // Warps 0..2: compute rhs = beta * (V - exp_G * KS0); Warp 3: keep qs0 = exp_G * kGdpInvSqrtDk * QS0!
        float rhs0_0 = 0.0f, rhs0_1 = 0.0f, rhs0_2 = 0.0f, rhs0_3 = 0.0f;
        float rhs1_0 = 0.0f, rhs1_1 = 0.0f, rhs1_2 = 0.0f, rhs1_3 = 0.0f;
        float qs0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float qs1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (wid < 3) {
            const float eg_lo = sm.s_exp_G[s_lo / 3];
            const float eg_hi = sm.s_exp_G[s_hi / 3];
            const float b_lo = sm.s_beta[s_lo];
            const float b_hi = sm.s_beta[s_hi];
            if (s_lo < ns) {
                rhs0_0 = b_lo * (v_lo0.x - ((eg_lo == 0.0f) ? 0.0f : (eg_lo * acc0[0])));
                rhs0_1 = b_lo * (v_lo0.y - ((eg_lo == 0.0f) ? 0.0f : (eg_lo * acc0[1])));
                rhs1_0 = b_lo * (v_lo1.x - ((eg_lo == 0.0f) ? 0.0f : (eg_lo * acc1[0])));
                rhs1_1 = b_lo * (v_lo1.y - ((eg_lo == 0.0f) ? 0.0f : (eg_lo * acc1[1])));
            }
            if (s_hi < ns) {
                rhs0_2 = b_hi * (v_hi0.x - ((eg_hi == 0.0f) ? 0.0f : (eg_hi * acc0[2])));
                rhs0_3 = b_hi * (v_hi0.y - ((eg_hi == 0.0f) ? 0.0f : (eg_hi * acc0[3])));
                rhs1_2 = b_hi * (v_hi1.x - ((eg_hi == 0.0f) ? 0.0f : (eg_hi * acc1[2])));
                rhs1_3 = b_hi * (v_hi1.y - ((eg_hi == 0.0f) ? 0.0f : (eg_hi * acc1[3])));
            }
        } else if (raw_out != nullptr) {
            const float eg_lo = sm.s_exp_G[grp];
            const float eg_hi = sm.s_exp_G[grp + 8];
            const float qf_lo = eg_lo * kGdpInvSqrtDk;
            const float qf_hi = eg_hi * kGdpInvSqrtDk;
            qs0[0] = (eg_lo == 0.0f) ? 0.0f : (acc0[0] * qf_lo);
            qs0[1] = (eg_lo == 0.0f) ? 0.0f : (acc0[1] * qf_lo);
            qs0[2] = (eg_hi == 0.0f) ? 0.0f : (acc0[2] * qf_hi);
            qs0[3] = (eg_hi == 0.0f) ? 0.0f : (acc0[3] * qf_hi);
            qs1[0] = (eg_lo == 0.0f) ? 0.0f : (acc1[0] * qf_lo);
            qs1[1] = (eg_lo == 0.0f) ? 0.0f : (acc1[1] * qf_lo);
            qs1[2] = (eg_hi == 0.0f) ? 0.0f : (acc1[2] * qf_hi);
            qs1[3] = (eg_hi == 0.0f) ? 0.0f : (acc1[3] * qf_hi);
        }
        __syncthreads();  // Barrier #2: u1.ab (s_q, s_s) is now dead!

        // Stage M, P, and RHS^T into u1.cd with swiz48.
        {
            const int r0m = tid / 6;
            const int c0m = (tid - r0m * 6) * 8;
            *reinterpret_cast<uint4*>(&sm.u1.cd.s_m[r0m][gdp_swiz48(r0m, c0m)]) = m_v0;

            const int idx1 = tid + 128;
            const int r1m = idx1 / 6;
            const int c1m = (idx1 - r1m * 6) * 8;
            *reinterpret_cast<uint4*>(&sm.u1.cd.s_m[r1m][gdp_swiz48(r1m, c1m)]) = m_v1;

            if (tid < 32) {
                const int idx2 = tid + 256;
                const int r2m = idx2 / 6;
                const int c2m = (idx2 - r2m * 6) * 8;
                *reinterpret_cast<uint4*>(&sm.u1.cd.s_m[r2m][gdp_swiz48(r2m, c2m)]) = m_v2;
            }
            if (raw_out != nullptr && tid < 96) {
                const int rp = tid / 6;
                const int cp = (tid - rp * 6) * 8;
                *reinterpret_cast<uint4*>(&sm.u1.cd.s_p[rp][gdp_swiz48(rp, cp)]) = p_v0;
            }
        }
        if (wid < 3) {
            sm.u1.cd.s_rhs[vcol0    ][gdp_swiz48(vcol0,     s_lo)] = __float2half(rhs0_0);
            sm.u1.cd.s_rhs[vcol0 + 1][gdp_swiz48(vcol0 + 1, s_lo)] = __float2half(rhs0_1);
            sm.u1.cd.s_rhs[vcol0    ][gdp_swiz48(vcol0,     s_hi)] = __float2half(rhs0_2);
            sm.u1.cd.s_rhs[vcol0 + 1][gdp_swiz48(vcol0 + 1, s_hi)] = __float2half(rhs0_3);
            sm.u1.cd.s_rhs[vcol2    ][gdp_swiz48(vcol2,     s_lo)] = __float2half(rhs1_0);
            sm.u1.cd.s_rhs[vcol2 + 1][gdp_swiz48(vcol2 + 1, s_lo)] = __float2half(rhs1_1);
            sm.u1.cd.s_rhs[vcol2    ][gdp_swiz48(vcol2,     s_hi)] = __float2half(rhs1_2);
            sm.u1.cd.s_rhs[vcol2 + 1][gdp_swiz48(vcol2 + 1, s_hi)] = __float2half(rhs1_3);
        }
        __syncthreads();  // Barrier #3

        // Phase C: Delta = M[48][48] @ RHS[48][16] (lower-triangular: 6 non-zero 16x16 blocks, Warps 0..2).
        if (wid < 3) {
            const int r0 = wid * 16;
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ti = 0; ti < 3; ++ti) {
                if (ti > wid) break;
                const int to = ti * 16;
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                gdp_load_a_48(sm.u1.cd.s_m, r0, to, lane, a0, a1, a2, a3);
                gdp_load_b_48(sm.u1.cd.s_rhs, 0, to, lane, b00, b01);
                gdp_load_b_48(sm.u1.cd.s_rhs, 8, to, lane, b10, b11);
                gdp_mma_f16_f32(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01);
                gdp_mma_f16_f32(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11);
            }
            const float m_inv_lo = (s_lo < ns) ? rec->m_inv_scale : 0.0f;
            const float m_inv_hi = (s_hi < ns) ? rec->m_inv_scale : 0.0f;
            d0[0] *= m_inv_lo; d0[1] *= m_inv_lo; d0[2] *= m_inv_hi; d0[3] *= m_inv_hi;
            d1[0] *= m_inv_lo; d1[1] *= m_inv_lo; d1[2] *= m_inv_hi; d1[3] *= m_inv_hi;

            if (raw_out != nullptr) {
                sm.dt.s_dt[vcol0    ][gdp_swiz48(vcol0,     s_lo)] = __float2half(d0[0]);
                sm.dt.s_dt[vcol0 + 1][gdp_swiz48(vcol0 + 1, s_lo)] = __float2half(d0[1]);
                sm.dt.s_dt[vcol0    ][gdp_swiz48(vcol0,     s_hi)] = __float2half(d0[2]);
                sm.dt.s_dt[vcol0 + 1][gdp_swiz48(vcol0 + 1, s_hi)] = __float2half(d0[3]);
                sm.dt.s_dt[vcol2    ][gdp_swiz48(vcol2,     s_lo)] = __float2half(d1[0]);
                sm.dt.s_dt[vcol2 + 1][gdp_swiz48(vcol2 + 1, s_lo)] = __float2half(d1[1]);
                sm.dt.s_dt[vcol2    ][gdp_swiz48(vcol2,     s_hi)] = __float2half(d1[2]);
                sm.dt.s_dt[vcol2 + 1][gdp_swiz48(vcol2 + 1, s_hi)] = __float2half(d1[3]);
            }
            const float egl_lo = sm.s_exp_Glast_m_G[s_lo / 3];
            const float egl_hi = sm.s_exp_Glast_m_G[s_hi / 3];
            sm.dt.s_dst[vcol0    ][gdp_swiz48(vcol0,     s_lo)] = __float2half(d0[0] * egl_lo);
            sm.dt.s_dst[vcol0 + 1][gdp_swiz48(vcol0 + 1, s_lo)] = __float2half(d0[1] * egl_lo);
            sm.dt.s_dst[vcol0    ][gdp_swiz48(vcol0,     s_hi)] = __float2half(d0[2] * egl_hi);
            sm.dt.s_dst[vcol0 + 1][gdp_swiz48(vcol0 + 1, s_hi)] = __float2half(d0[3] * egl_hi);
            sm.dt.s_dst[vcol2    ][gdp_swiz48(vcol2,     s_lo)] = __float2half(d1[0] * egl_lo);
            sm.dt.s_dst[vcol2 + 1][gdp_swiz48(vcol2 + 1, s_lo)] = __float2half(d1[1] * egl_lo);
            sm.dt.s_dst[vcol2    ][gdp_swiz48(vcol2,     s_hi)] = __float2half(d1[2] * egl_hi);
            sm.dt.s_dst[vcol2 + 1][gdp_swiz48(vcol2 + 1, s_hi)] = __float2half(d1[3] * egl_hi);
        }
        __syncthreads();  // Barrier #4

        // Phase D (Warp 3): Output O = qs0 + (P[16][48] @ Delta[48][16]) * p_inv_scale.
        // Disjoint SMEM from Phase E -> Warps 0..2 immediately proceed into Phase E with zero extra barrier!
        if (wid == 3 && raw_out != nullptr) {
            float pd0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float pd1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ti = 0; ti < 3; ++ti) {
                const int to = ti * 16;
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                gdp_load_a_48(sm.u1.cd.s_p, 0, to, lane, a0, a1, a2, a3);
                gdp_load_b_48(sm.dt.s_dt, 0, to, lane, b00, b01);
                gdp_load_b_48(sm.dt.s_dt, 8, to, lane, b10, b11);
                gdp_mma_f16_f32(pd0[0], pd0[1], pd0[2], pd0[3], a0, a1, a2, a3, b00, b01);
                gdp_mma_f16_f32(pd1[0], pd1[1], pd1[2], pd1[3], a0, a1, a2, a3, b10, b11);
            }
            const float p_inv = rec->p_inv_scale;
            const int r_lo = grp;
            const int r_hi = grp + 8;
            if (r_lo < nb) {
                float* dst = raw_out + static_cast<size_t>(t0 + r_lo) * raw_out_stride +
                             static_cast<size_t>(h) * kGdpDv + v_base;
                const float y0 = fmaf(pd0[0], p_inv, qs0[0]);
                const float y1 = fmaf(pd0[1], p_inv, qs0[1]);
                const float y2 = fmaf(pd1[0], p_inv, qs1[0]);
                const float y3 = fmaf(pd1[1], p_inv, qs1[1]);
                if (aligned_out_f2) {
                    *reinterpret_cast<float2*>(dst + vcol0) = make_float2(y0, y1);
                    *reinterpret_cast<float2*>(dst + vcol2) = make_float2(y2, y3);
                } else {
                    dst[vcol0] = y0;
                    dst[vcol0 + 1] = y1;
                    dst[vcol2] = y2;
                    dst[vcol2 + 1] = y3;
                }
            }
            if (r_hi < nb) {
                float* dst = raw_out + static_cast<size_t>(t0 + r_hi) * raw_out_stride +
                             static_cast<size_t>(h) * kGdpDv + v_base;
                const float y0 = fmaf(pd0[2], p_inv, qs0[2]);
                const float y1 = fmaf(pd0[3], p_inv, qs0[3]);
                const float y2 = fmaf(pd1[2], p_inv, qs1[2]);
                const float y3 = fmaf(pd1[3], p_inv, qs1[3]);
                if (aligned_out_f2) {
                    *reinterpret_cast<float2*>(dst + vcol0) = make_float2(y0, y1);
                    *reinterpret_cast<float2*>(dst + vcol2) = make_float2(y2, y3);
                } else {
                    dst[vcol0] = y0;
                    dst[vcol0 + 1] = y1;
                    dst[vcol2] = y2;
                    dst[vcol2 + 1] = y3;
                }
            }
        }

        // Phase E (all 4 warps): S[16][128] = exp_Glast * S + Ds^T[16][48] @ K[48][128] (12 MMAs/warp).
        if (write_state || (ch + 1u < n_chunks)) {
            const float eg_last = rec->exp_Glast;
            if (eg_last == 0.0f) {
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    S[kt][0] = 0.0f;
                    S[kt][1] = 0.0f;
                    S[kt][2] = 0.0f;
                    S[kt][3] = 0.0f;
                }
            } else {
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    S[kt][0] *= eg_last;
                    S[kt][1] *= eg_last;
                    S[kt][2] *= eg_last;
                    S[kt][3] *= eg_last;
                }
            }
#pragma unroll
            for (int ti = 0; ti < 3; ++ti) {
                const int to = ti * 16;
                uint32_t a0, a1, a2, a3;
                gdp_load_a_48(sm.dt.s_dst, 0, to, lane, a0, a1, a2, a3);
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const int kc = wid * 32 + kt * 8;
                    uint32_t b0m, b1m;
                    gdp_load_b_128_trans(sm.s_k, to, kc, lane, b0m, b1m);
                    gdp_mma_f16_f32(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0m, b1m);
                }
            }
        }

        if (ch + 1u < n_chunks) {
            __syncthreads();  // Barrier #5
        }
    }

    // 2. Store final FP32 S[16][128] back to global memory.
    if (write_state) {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<float2*>(head_state + static_cast<size_t>(v_base + grp) * kGdpDk + kc) =
                make_float2(S[kt][0], S[kt][1]);
            *reinterpret_cast<float2*>(head_state + static_cast<size_t>(v_base + grp + 8) * kGdpDk + kc) =
                make_float2(S[kt][2], S[kt][3]);
        }
    }
#else
    (void)state; (void)qkv_conv; (void)recs; (void)raw_out; (void)batch_tokens; (void)n_chunks;
    (void)qkv_stride; (void)raw_out_stride; (void)h_qk; (void)h_v; (void)ratio_v_per_k;
    (void)write_state;
#endif
}

inline void gdp_wy_v2_configure_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    const uint64_t bit = 1ull << dev;
    static std::atomic<uint64_t> configured{0};
    if (!(configured.load(std::memory_order_acquire) & bit)) {
        (void)cudaFuncSetAttribute(gdp_wy_prep_v2_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(gdp_wy_scan_v2_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        configured.fetch_or(bit, std::memory_order_release);
    }
}

// ============================================================================
// 5. MTP Zero-Snapshot Replay Commit Kernel (Single- or Multi-Layer)
//
// Grid: (h_v, num_gdp_layers), Block: 256.
// Replays `accepted_tokens` raw pre-conv tokens along `path_packed` (4 bits/step
// when non-zero, else 0..accepted_tokens-1) updating both state and conv_state in place
// with zero T-fold state snapshots!
// ============================================================================
__global__ __launch_bounds__(256, 2) void gdp_conv_replay_commit_kernel(
    float* __restrict__ state_base,
    uint64_t state_layer_stride_floats,
    float* __restrict__ conv_state_base,
    uint64_t conv_state_layer_stride_floats,
    const float* const* __restrict__ conv_w_ptrs,
    const float* __restrict__ conv_w_single,
    const float* __restrict__ verify_qkv_raw,
    const float* __restrict__ verify_a,
    const float* __restrict__ verify_b,
    const float* const* __restrict__ A_log_ptrs,
    const float* __restrict__ A_log_single,
    const float* const* __restrict__ dt_bias_ptrs,
    const float* __restrict__ dt_bias_single,
    uint32_t h_v,
    uint32_t max_window,
    uint32_t accepted_tokens,
    uint32_t qkv_row_stride,
    uint32_t a_row_stride,
    uint32_t b_row_stride,
    float l2_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound,
    uint64_t path_packed) {
    const uint32_t h = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_grp = tid >> 3;
    const uint32_t lane_k = tid & 7u;
    const uint32_t r0 = row_grp;
    const uint32_t r1 = row_grp + 32u;

    const uint32_t q_dim = h_v * kGdpDk;
    const uint32_t k_dim = kGdpNh * h_v * kGdpDk;

    float* state = state_base + static_cast<size_t>(g) * state_layer_stride_floats;
    float* conv_state = conv_state_base + static_cast<size_t>(g) * conv_state_layer_stride_floats;
    const float* conv_w = (conv_w_ptrs != nullptr) ? conv_w_ptrs[g] : conv_w_single;
    const float* A_log = (A_log_ptrs != nullptr) ? A_log_ptrs[g] : A_log_single;
    const float* dt_bias = (dt_bias_ptrs != nullptr) ? dt_bias_ptrs[g] : dt_bias_single;

    const float* qkv_layer = verify_qkv_raw + static_cast<size_t>(g) * max_window * qkv_row_stride;
    const float* a_layer = verify_a + static_cast<size_t>(g) * max_window * a_row_stride;
    const float* b_layer = verify_b + static_cast<size_t>(g) * max_window * b_row_stride;

    const uint32_t ch0 = (tid < 128u)
                             ? (h * kGdpDk + tid)
                             : (q_dim + h * kGdpDk + (tid - 128u));
    const uint32_t ch1 = (tid < 128u)
                             ? (q_dim + (h_v + h) * kGdpDk + tid)
                             : (q_dim + (2u * h_v + h) * kGdpDk + (tid - 128u));
    const uint32_t v_j = tid >> 6;
    const uint32_t v_d = tid & 63u;
    const uint32_t ch2 = q_dim + k_dim + (v_j * h_v + h) * kGdpDv + v_d;

    __shared__ alignas(16) float4 s_cw0[256];
    __shared__ alignas(16) float4 s_cw1[256];
    __shared__ alignas(16) float4 s_cw2[192];
    __shared__ alignas(16) float s_k[kGdpNh][kGdpDk];
    __shared__ alignas(16) float s_v[kGdpNh][kGdpDv];
    __shared__ float s_sq[2][8];
    __shared__ float s_gram[3];  // only g01, g02, g12 needed for state commit!
    __shared__ float s_beta[kGdpNh];
    __shared__ float s_alpha;

    float* head_state = state + static_cast<size_t>(h) * kGdpDv * kGdpDk;
    float4 s0[4], s1[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t c = i * 32u + lane_k * 4u;
        s0[i] = *reinterpret_cast<const float4*>(head_state + static_cast<size_t>(r0) * kGdpDk + c);
        s1[i] = *reinterpret_cast<const float4*>(head_state + static_cast<size_t>(r1) * kGdpDk + c);
    }

    s_cw0[tid] = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch0) * 4u);
    s_cw1[tid] = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch1) * 4u);

    float* h0_ptr = conv_state + static_cast<size_t>(ch0) * 3u;
    float* h1_ptr = conv_state + static_cast<size_t>(ch1) * 3u;
    float h0_0 = h0_ptr[0], h0_1 = h0_ptr[1], h0_2 = h0_ptr[2];
    float h1_0 = h1_ptr[0], h1_1 = h1_ptr[1], h1_2 = h1_ptr[2];
    float h2_0 = 0.0f, h2_1 = 0.0f, h2_2 = 0.0f;
    if (tid < 192u) {
        s_cw2[tid] = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch2) * 4u);
        float* h2_ptr = conv_state + static_cast<size_t>(ch2) * 3u;
        h2_0 = h2_ptr[0];
        h2_1 = h2_ptr[1];
        h2_2 = h2_ptr[2];
    }

    const float neg_exp_A = -expf(A_log[h]);
    const float dt_bias_h = dt_bias[h];

    for (uint32_t step = 0u; step < accepted_tokens; ++step) {
        const uint32_t row = (path_packed != 0ull)
                                 ? static_cast<uint32_t>((path_packed >> (step * 4u)) & 0xFu)
                                 : step;
        const size_t qkv_base = static_cast<size_t>(row) * qkv_row_stride;

        const float4 w0 = s_cw0[tid];
        const float4 w1 = s_cw1[tid];
        const float x0 = qkv_layer[qkv_base + ch0];
        const float x1 = qkv_layer[qkv_base + ch1];
        // Note: q channels (tid < 128 on slot 0) still shift conv_state so q conv history stays exact!
        const float y0 = siluf_fp32(fmaf(h0_0, w0.x, fmaf(h0_1, w0.y, fmaf(h0_2, w0.z, x0 * w0.w))));
        const float y1 = siluf_fp32(fmaf(h1_0, w1.x, fmaf(h1_1, w1.y, fmaf(h1_2, w1.z, x1 * w1.w))));
        h0_0 = h0_1;
        h0_1 = h0_2;
        h0_2 = x0;
        h1_0 = h1_1;
        h1_1 = h1_2;
        h1_2 = x1;

        if (tid < 192u) {
            const float4 w2 = s_cw2[tid];
            const float x2 = qkv_layer[qkv_base + ch2];
            const float y2 = siluf_fp32(fmaf(h2_0, w2.x, fmaf(h2_1, w2.y, fmaf(h2_2, w2.z, x2 * w2.w))));
            h2_0 = h2_1;
            h2_1 = h2_2;
            h2_2 = x2;
            s_v[v_j][v_d] = y2;
        }

        const float sq0 = warp_sum(y0 * y0);
        const float sq1 = warp_sum(y1 * y1);
        if (lane == 0u) {
            s_sq[0][warp_id] = sq0;
            s_sq[1][warp_id] = sq1;
        }

        if (tid == 0u) {
            const float a_val = a_layer[static_cast<size_t>(row) * a_row_stride + h];
            float g_val = neg_exp_A * softplus_fp32(a_val + dt_bias_h);
            if (has_decay_lower_bound && g_val < decay_lower_bound) {
                g_val = decay_lower_bound;
            }
            s_alpha = gdp_exp_accurate(g_val);
        }
        if (tid < kGdpNh) {
            const float b_val = b_layer[static_cast<size_t>(row) * b_row_stride + static_cast<size_t>(tid) * h_v + h];
            s_beta[tid] = sigmoidf_fp32(b_val);
        }
        __syncthreads();

        if (tid < 128u) {
            const float inv_k1 = rsqrtf(s_sq[1][0] + s_sq[1][1] + s_sq[1][2] + s_sq[1][3] + l2_eps);
            s_k[1][tid] = y1 * inv_k1;
        } else {
            const uint32_t d = tid - 128u;
            const float inv_k0 = rsqrtf(s_sq[0][4] + s_sq[0][5] + s_sq[0][6] + s_sq[0][7] + l2_eps);
            const float inv_k2 = rsqrtf(s_sq[1][4] + s_sq[1][5] + s_sq[1][6] + s_sq[1][7] + l2_eps);
            s_k[0][d] = y0 * inv_k0;
            s_k[2][d] = y1 * inv_k2;
        }
        __syncthreads();

        if (warp_id < 3u) {
            const float* pa = (warp_id < 2u) ? s_k[0] : s_k[1];
            const float* pb = (warp_id == 0u) ? s_k[1] : s_k[2];
            const float4 va = *reinterpret_cast<const float4*>(pa + lane * 4u);
            const float4 vb = *reinterpret_cast<const float4*>(pb + lane * 4u);
            const float d = warp_sum(dot4(va, vb));
            if (lane == 0u) {
                s_gram[warp_id] = d;
            }
        }
        __syncthreads();

        float u0_0 = 0.0f, u1_0 = 0.0f, u2_0 = 0.0f;
        float u0_1 = 0.0f, u1_1 = 0.0f, u2_1 = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c = i * 32u + lane_k * 4u;
            const float4 k0v = *reinterpret_cast<const float4*>(&s_k[0][c]);
            const float4 k1v = *reinterpret_cast<const float4*>(&s_k[1][c]);
            const float4 k2v = *reinterpret_cast<const float4*>(&s_k[2][c]);
            u0_0 += dot4(s0[i], k0v);
            u1_0 += dot4(s0[i], k1v);
            u2_0 += dot4(s0[i], k2v);
            u0_1 += dot4(s1[i], k0v);
            u1_1 += dot4(s1[i], k1v);
            u2_1 += dot4(s1[i], k2v);
        }
        u0_0 = subwarp8_sum(u0_0);
        u1_0 = subwarp8_sum(u1_0);
        u2_0 = subwarp8_sum(u2_0);
        u0_1 = subwarp8_sum(u0_1);
        u1_1 = subwarp8_sum(u1_1);
        u2_1 = subwarp8_sum(u2_1);

        const float alpha = s_alpha;
        const float b0 = s_beta[0], b1 = s_beta[1], b2 = s_beta[2];
        const float g01 = s_gram[0], g02 = s_gram[1], g12 = s_gram[2];

        const float d0_0 = b0 * (s_v[0][r0] - alpha * u0_0);
        const float d1_0 = b1 * (s_v[1][r0] - alpha * u1_0 - d0_0 * g01);
        const float d2_0 = b2 * (s_v[2][r0] - alpha * u2_0 - d0_0 * g02 - d1_0 * g12);

        const float d0_1 = b0 * (s_v[0][r1] - alpha * u0_1);
        const float d1_1 = b1 * (s_v[1][r1] - alpha * u1_1 - d0_1 * g01);
        const float d2_1 = b2 * (s_v[2][r1] - alpha * u2_1 - d0_1 * g02 - d1_1 * g12);

#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c = i * 32u + lane_k * 4u;
            const float4 k0v = *reinterpret_cast<const float4*>(&s_k[0][c]);
            const float4 k1v = *reinterpret_cast<const float4*>(&s_k[1][c]);
            const float4 k2v = *reinterpret_cast<const float4*>(&s_k[2][c]);
            s0[i].x = fmaf(d2_0, k2v.x, fmaf(d1_0, k1v.x, fmaf(d0_0, k0v.x, alpha * s0[i].x)));
            s0[i].y = fmaf(d2_0, k2v.y, fmaf(d1_0, k1v.y, fmaf(d0_0, k0v.y, alpha * s0[i].y)));
            s0[i].z = fmaf(d2_0, k2v.z, fmaf(d1_0, k1v.z, fmaf(d0_0, k0v.z, alpha * s0[i].z)));
            s0[i].w = fmaf(d2_0, k2v.w, fmaf(d1_0, k1v.w, fmaf(d0_0, k0v.w, alpha * s0[i].w)));
            s1[i].x = fmaf(d2_1, k2v.x, fmaf(d1_1, k1v.x, fmaf(d0_1, k0v.x, alpha * s1[i].x)));
            s1[i].y = fmaf(d2_1, k2v.y, fmaf(d1_1, k1v.y, fmaf(d0_1, k0v.y, alpha * s1[i].y)));
            s1[i].z = fmaf(d2_1, k2v.z, fmaf(d1_1, k1v.z, fmaf(d0_1, k0v.z, alpha * s1[i].z)));
            s1[i].w = fmaf(d2_1, k2v.w, fmaf(d1_1, k1v.w, fmaf(d0_1, k0v.w, alpha * s1[i].w)));
        }

        if (step + 1u < accepted_tokens) {
            __syncthreads();
        }
    }

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t c = i * 32u + lane_k * 4u;
        *reinterpret_cast<float4*>(head_state + static_cast<size_t>(r0) * kGdpDk + c) = s0[i];
        *reinterpret_cast<float4*>(head_state + static_cast<size_t>(r1) * kGdpDk + c) = s1[i];
    }
    h0_ptr[0] = h0_0;
    h0_ptr[1] = h0_1;
    h0_ptr[2] = h0_2;
    h1_ptr[0] = h1_0;
    h1_ptr[1] = h1_1;
    h1_ptr[2] = h1_2;
    if (tid < 192u) {
        float* h2_ptr = conv_state + static_cast<size_t>(ch2) * 3u;
        h2_ptr[0] = h2_0;
        h2_ptr[1] = h2_1;
        h2_ptr[2] = h2_2;
    }
}

template <bool kBf16Io>
bool gdp_decode_fused_impl(float* state_dev,
                           float* conv_state_dev,
                           const float* conv_w_dev,
                           const void* qkv_in_dev,
                           const void* a_in_dev,
                           const void* b_in_dev,
                           const float* A_log_dev,
                           const float* dt_bias_dev,
                           const void* z_in_dev,
                           const float* o_norm_w_dev,
                           void* out_dev,
                           const GdpParams& params,
                           uint32_t batch_tokens,
                           uint32_t qkv_row_stride,
                           uint32_t a_row_stride,
                           uint32_t b_row_stride,
                           uint32_t z_row_stride,
                           uint32_t out_row_stride,
                           bool write_state,
                           void* stream,
                           std::string& err) {
    validate_params(params);
    EXTENSA_ASSERT(params.h_qk == params.h_v);
    if (batch_tokens == 0u) return true;
    EXTENSA_ASSERT(state_dev != nullptr && conv_state_dev != nullptr && conv_w_dev != nullptr);
    EXTENSA_ASSERT(qkv_in_dev != nullptr && a_in_dev != nullptr && b_in_dev != nullptr);
    EXTENSA_ASSERT(A_log_dev != nullptr && dt_bias_dev != nullptr);
    EXTENSA_ASSERT(qkv_row_stride >= params.qkv_channels());
    EXTENSA_ASSERT(a_row_stride >= params.h_v);
    EXTENSA_ASSERT(b_row_stride >= params.n_h * params.h_v);
    if (out_dev != nullptr) {
        EXTENSA_ASSERT(out_row_stride >= params.z_dim());
        if (z_in_dev != nullptr) {
            EXTENSA_ASSERT(o_norm_w_dev != nullptr);
            EXTENSA_ASSERT(z_row_stride >= params.z_dim());
        }
    }

    return pdl_launch(kBf16Io ? "gdp_decode_fused_bf16" : "gdp_decode_fused", err,
                      gdp_decode_fused_kernel<kBf16Io>, dim3(params.h_v), dim3(256u), 0,
                      static_cast<cudaStream_t>(stream), state_dev, conv_state_dev, conv_w_dev,
                      qkv_in_dev, a_in_dev, b_in_dev, A_log_dev, dt_bias_dev, z_in_dev, o_norm_w_dev,
                      out_dev, params.h_v, batch_tokens, qkv_row_stride, a_row_stride, b_row_stride,
                      z_row_stride, out_row_stride, params.l2_eps, params.norm_eps,
                      params.has_decay_lower_bound, params.decay_lower_bound, write_state);
}

template <bool kBf16In>
bool gdp_conv_silu_prefill_impl(float* conv_state_dev,
                                const void* qkv_in_dev,
                                const float* conv_w_dev,
                                float* qkv_out_dev,
                                const GdpParams& params,
                                uint32_t batch_tokens,
                                uint32_t qkv_in_stride,
                                uint32_t qkv_out_stride,
                                bool write_state,
                                void* stream,
                                std::string& err) {
    validate_params(params);
    if (batch_tokens == 0u) return true;
    const uint32_t channels = params.qkv_channels();
    EXTENSA_ASSERT(conv_state_dev != nullptr && qkv_in_dev != nullptr && conv_w_dev != nullptr && qkv_out_dev != nullptr);
    EXTENSA_ASSERT(qkv_in_dev != static_cast<const void*>(qkv_out_dev));
    EXTENSA_ASSERT(qkv_in_stride >= channels && qkv_out_stride >= channels);

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_chunks = (batch_tokens + kConvPrefillChunkT - 1u) / kConvPrefillChunkT;
    const uint32_t blocks_x = (channels + 255u) / 256u;
    const bool inline_hist = write_state && (n_chunks == 1u);

    gdp_conv_silu_prefill_par_kernel<kBf16In><<<dim3(blocks_x, n_chunks), 256u, 0, cs>>>(
        conv_state_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, batch_tokens, channels,
        qkv_in_stride, qkv_out_stride, inline_hist);
    if (!check_launch("gdp_conv_silu_prefill_par", err)) return false;

    if (write_state && !inline_hist) {
        // n_chunks >= 2 implies batch_tokens > 32 >= 3, so reading last 3 raw rows is always in bounds.
        gdp_conv_update_hist_tail_kernel<kBf16In><<<blocks_x, 256u, 0, cs>>>(
            conv_state_dev, qkv_in_dev, batch_tokens, channels, qkv_in_stride);
        if (!check_launch("gdp_conv_update_hist_tail", err)) return false;
    }
    return true;
}

}  // namespace

bool gdp_decode_fused(float* state_dev,
                      float* conv_state_dev,
                      const float* conv_w_dev,
                      const float* qkv_in_dev,
                      const float* a_in_dev,
                      const float* b_in_dev,
                      const float* A_log_dev,
                      const float* dt_bias_dev,
                      const float* z_in_dev,
                      const float* o_norm_w_dev,
                      float* out_dev,
                      const GdpParams& params,
                      uint32_t batch_tokens,
                      uint32_t qkv_row_stride,
                      uint32_t a_row_stride,
                      uint32_t b_row_stride,
                      uint32_t z_row_stride,
                      uint32_t out_row_stride,
                      bool write_state,
                      void* stream,
                      std::string& err) {
    return gdp_decode_fused_impl<false>(
        state_dev, conv_state_dev, conv_w_dev, static_cast<const void*>(qkv_in_dev),
        static_cast<const void*>(a_in_dev), static_cast<const void*>(b_in_dev),
        A_log_dev, dt_bias_dev, static_cast<const void*>(z_in_dev), o_norm_w_dev,
        static_cast<void*>(out_dev), params, batch_tokens, qkv_row_stride, a_row_stride,
        b_row_stride, z_row_stride, out_row_stride, write_state, stream, err);
}

bool gdp_decode_fused_bf16(float* state_dev,
                           float* conv_state_dev,
                           const float* conv_w_dev,
                           const uint16_t* qkv_in_bf16_dev,
                           const uint16_t* a_in_bf16_dev,
                           const uint16_t* b_in_bf16_dev,
                           const float* A_log_dev,
                           const float* dt_bias_dev,
                           const uint16_t* z_in_bf16_dev,
                           const float* o_norm_w_dev,
                           uint16_t* out_bf16_dev,
                           const GdpParams& params,
                           uint32_t batch_tokens,
                           uint32_t qkv_row_stride,
                           uint32_t a_row_stride,
                           uint32_t b_row_stride,
                           uint32_t z_row_stride,
                           uint32_t out_row_stride,
                           bool write_state,
                           void* stream,
                           std::string& err) {
    return gdp_decode_fused_impl<true>(
        state_dev, conv_state_dev, conv_w_dev, static_cast<const void*>(qkv_in_bf16_dev),
        static_cast<const void*>(a_in_bf16_dev), static_cast<const void*>(b_in_bf16_dev),
        A_log_dev, dt_bias_dev, static_cast<const void*>(z_in_bf16_dev), o_norm_w_dev,
        static_cast<void*>(out_bf16_dev), params, batch_tokens, qkv_row_stride, a_row_stride,
        b_row_stride, z_row_stride, out_row_stride, write_state, stream, err);
}

bool gdp_conv_silu_prefill(float* conv_state_dev,
                           const float* qkv_in_dev,
                           const float* conv_w_dev,
                           float* qkv_out_dev,
                           const GdpParams& params,
                           uint32_t batch_tokens,
                           uint32_t qkv_in_stride,
                           uint32_t qkv_out_stride,
                           bool write_state,
                           void* stream,
                           std::string& err) {
    return gdp_conv_silu_prefill_impl<false>(
        conv_state_dev, static_cast<const void*>(qkv_in_dev), conv_w_dev, qkv_out_dev,
        params, batch_tokens, qkv_in_stride, qkv_out_stride, write_state, stream, err);
}

bool gdp_conv_silu_prefill_bf16(float* conv_state_dev,
                                const uint16_t* qkv_in_bf16_dev,
                                const float* conv_w_dev,
                                float* qkv_out_dev,
                                const GdpParams& params,
                                uint32_t batch_tokens,
                                uint32_t qkv_in_stride,
                                uint32_t qkv_out_stride,
                                bool write_state,
                                void* stream,
                                std::string& err) {
    return gdp_conv_silu_prefill_impl<true>(
        conv_state_dev, static_cast<const void*>(qkv_in_bf16_dev), conv_w_dev, qkv_out_dev,
        params, batch_tokens, qkv_in_stride, qkv_out_stride, write_state, stream, err);
}

bool gdp_mamba2_gated_rmsnorm(const float* o_in_dev,
                              const float* z_in_dev,
                              const float* o_norm_w_dev,
                              float* out_dev,
                              const GdpParams& params,
                              uint32_t batch_tokens,
                              uint32_t o_row_stride,
                              uint32_t z_row_stride,
                              uint32_t out_row_stride,
                              void* stream,
                              std::string& err) {
    validate_params(params);
    if (batch_tokens == 0u) return true;
    EXTENSA_ASSERT(o_in_dev != nullptr && z_in_dev != nullptr && o_norm_w_dev != nullptr && out_dev != nullptr);
    EXTENSA_ASSERT(o_row_stride >= params.z_dim());
    EXTENSA_ASSERT(z_row_stride >= params.z_dim());
    EXTENSA_ASSERT(out_row_stride >= params.z_dim());

    gdp_mamba2_gated_rmsnorm_kernel<false><<<dim3(params.h_v, batch_tokens), 64u, 0,
                                             static_cast<cudaStream_t>(stream)>>>(
        o_in_dev, static_cast<const void*>(z_in_dev), o_norm_w_dev, static_cast<void*>(out_dev),
        o_row_stride, z_row_stride, out_row_stride, params.norm_eps);
    return check_launch("gdp_mamba2_gated_rmsnorm", err);
}

bool gdp_mamba2_gated_rmsnorm_bf16(const float* o_in_dev,
                                   const uint16_t* z_in_bf16_dev,
                                   const float* o_norm_w_dev,
                                   uint16_t* out_bf16_dev,
                                   const GdpParams& params,
                                   uint32_t batch_tokens,
                                   uint32_t o_row_stride,
                                   uint32_t z_row_stride,
                                   uint32_t out_row_stride,
                                   void* stream,
                                   std::string& err) {
    validate_params(params);
    if (batch_tokens == 0u) return true;
    EXTENSA_ASSERT(o_in_dev != nullptr && z_in_bf16_dev != nullptr && o_norm_w_dev != nullptr && out_bf16_dev != nullptr);
    EXTENSA_ASSERT(o_row_stride >= params.z_dim());
    EXTENSA_ASSERT(z_row_stride >= params.z_dim());
    EXTENSA_ASSERT(out_row_stride >= params.z_dim());

    gdp_mamba2_gated_rmsnorm_kernel<true><<<dim3(params.h_v, batch_tokens), 64u, 0,
                                            static_cast<cudaStream_t>(stream)>>>(
        o_in_dev, static_cast<const void*>(z_in_bf16_dev), o_norm_w_dev, static_cast<void*>(out_bf16_dev),
        o_row_stride, z_row_stride, out_row_stride, params.norm_eps);
    return check_launch("gdp_mamba2_gated_rmsnorm_bf16", err);
}

bool gdp_wy_prefill_v2_enabled() {
    return gdp_wy_use_v2();
}

uint64_t gdp_wy_prefill_scratch_bytes_v2(uint32_t batch_tokens,
                                         const GdpParams& params,
                                         uint32_t max_chunks_per_stripe) {
    validate_params(params);
    EXTENSA_ASSERT(max_chunks_per_stripe > 0u);
    if (batch_tokens == 0u) return 0ull;
    const uint32_t total_chunks = (batch_tokens + kWyChunkTok - 1u) / kWyChunkTok;
    const uint32_t stripe_chunks = std::min(total_chunks, max_chunks_per_stripe);
    const uint64_t bytes =
        static_cast<uint64_t>(params.h_v) * static_cast<uint64_t>(stripe_chunks) * sizeof(GdpWyChunkRecV2);
    return (bytes + 255ull) & ~255ull;
}

uint64_t gdp_wy_prefill_scratch_bytes(uint32_t batch_tokens,
                                      const GdpParams& params,
                                      uint32_t max_chunks_per_stripe) {
    if (gdp_wy_use_v2()) {
        return gdp_wy_prefill_scratch_bytes_v2(batch_tokens, params, max_chunks_per_stripe);
    }
    validate_params(params);
    EXTENSA_ASSERT(max_chunks_per_stripe > 0u);
    if (batch_tokens == 0u) return 0ull;
    const uint32_t total_chunks = (batch_tokens + kWyChunkTok - 1u) / kWyChunkTok;
    const uint32_t stripe_chunks = std::min(total_chunks, max_chunks_per_stripe);
    const uint64_t bytes =
        static_cast<uint64_t>(params.h_v) * static_cast<uint64_t>(stripe_chunks) * sizeof(GdpWyChunkRec);
    return (bytes + 255ull) & ~255ull;
}

bool gdp_wy_prefill_prep_v2(const float* qkv_conv_dev,
                            const float* a_in_dev,
                            const float* b_in_dev,
                            const float* A_log_dev,
                            const float* dt_bias_dev,
                            void* scratch_dev,
                            const GdpParams& params,
                            uint32_t batch_tokens,
                            uint32_t qkv_stride,
                            uint32_t a_row_stride,
                            uint32_t b_row_stride,
                            void* stream,
                            std::string& err) {
    validate_params(params);
    if (batch_tokens == 0u) return true;
    EXTENSA_ASSERT(qkv_conv_dev != nullptr && a_in_dev != nullptr && b_in_dev != nullptr);
    EXTENSA_ASSERT(A_log_dev != nullptr && dt_bias_dev != nullptr && scratch_dev != nullptr);
    EXTENSA_ASSERT(qkv_stride >= params.qkv_channels() && (qkv_stride & 3u) == 0u);
    EXTENSA_ASSERT(a_row_stride >= params.h_v && b_row_stride >= params.n_h * params.h_v);
    if (gdp_current_device_cc() < 80) {
        err = "gdp_wy_prefill_prep_v2 requires sm_80+";
        return false;
    }

    gdp_wy_v2_configure_carveout();
    const uint32_t n_chunks = (batch_tokens + kWyChunkTok - 1u) / kWyChunkTok;
    gdp_wy_prep_v2_kernel<<<dim3(n_chunks, params.h_v), 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_conv_dev, a_in_dev, b_in_dev, A_log_dev, dt_bias_dev,
        static_cast<GdpWyChunkRecV2*>(scratch_dev), batch_tokens, n_chunks, qkv_stride, a_row_stride,
        b_row_stride, params.h_qk, params.h_v, params.h_v / params.h_qk, params.l2_eps,
        params.has_decay_lower_bound, params.decay_lower_bound);
    return check_launch("gdp_wy_prefill_prep_v2", err);
}

bool gdp_wy_prefill_prep(const float* qkv_conv_dev,
                         const float* a_in_dev,
                         const float* b_in_dev,
                         const float* A_log_dev,
                         const float* dt_bias_dev,
                         void* scratch_dev,
                         const GdpParams& params,
                         uint32_t batch_tokens,
                         uint32_t qkv_stride,
                         uint32_t a_row_stride,
                         uint32_t b_row_stride,
                         void* stream,
                         std::string& err) {
    if (gdp_wy_use_v2()) {
        return gdp_wy_prefill_prep_v2(qkv_conv_dev, a_in_dev, b_in_dev, A_log_dev, dt_bias_dev,
                                      scratch_dev, params, batch_tokens, qkv_stride, a_row_stride,
                                      b_row_stride, stream, err);
    }
    validate_params(params);
    if (batch_tokens == 0u) return true;
    EXTENSA_ASSERT(qkv_conv_dev != nullptr && a_in_dev != nullptr && b_in_dev != nullptr);
    EXTENSA_ASSERT(A_log_dev != nullptr && dt_bias_dev != nullptr && scratch_dev != nullptr);
    EXTENSA_ASSERT(qkv_stride >= params.qkv_channels() && (qkv_stride & 3u) == 0u);
    EXTENSA_ASSERT(a_row_stride >= params.h_v && b_row_stride >= params.n_h * params.h_v);

    const uint32_t n_chunks = (batch_tokens + kWyChunkTok - 1u) / kWyChunkTok;
    gdp_wy_prep_kernel<<<dim3(n_chunks, params.h_v), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_conv_dev, a_in_dev, b_in_dev, A_log_dev, dt_bias_dev,
        static_cast<GdpWyChunkRec*>(scratch_dev), batch_tokens, n_chunks, qkv_stride, a_row_stride,
        b_row_stride, params.h_qk, params.h_v, params.h_v / params.h_qk, params.l2_eps,
        params.has_decay_lower_bound, params.decay_lower_bound);
    return check_launch("gdp_wy_prefill_prep", err);
}

bool gdp_wy_prefill_scan_v2(float* state_dev,
                            const float* qkv_conv_dev,
                            const void* scratch_dev,
                            float* raw_out_dev,
                            const GdpParams& params,
                            uint32_t batch_tokens,
                            uint32_t qkv_stride,
                            uint32_t raw_out_stride,
                            bool write_state,
                            void* stream,
                            std::string& err) {
    validate_params(params);
    if (batch_tokens == 0u) return true;
    EXTENSA_ASSERT(state_dev != nullptr && qkv_conv_dev != nullptr && scratch_dev != nullptr);
    EXTENSA_ASSERT(qkv_stride >= params.qkv_channels() && (qkv_stride & 3u) == 0u);
    if (raw_out_dev != nullptr) {
        EXTENSA_ASSERT(raw_out_stride >= params.z_dim());
    }
    if (gdp_current_device_cc() < 80) {
        err = "gdp_wy_prefill_scan_v2 requires sm_80+";
        return false;
    }

    gdp_wy_v2_configure_carveout();
    const uint32_t n_chunks = (batch_tokens + kWyChunkTok - 1u) / kWyChunkTok;
    gdp_wy_scan_v2_kernel<<<dim3(4u, params.h_v), 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        state_dev, qkv_conv_dev, static_cast<const GdpWyChunkRecV2*>(scratch_dev), raw_out_dev,
        batch_tokens, n_chunks, qkv_stride, raw_out_stride, params.h_qk, params.h_v,
        params.h_v / params.h_qk, write_state);
    return check_launch("gdp_wy_prefill_scan_v2", err);
}

bool gdp_wy_prefill_scan(float* state_dev,
                         const float* qkv_conv_dev,
                         const void* scratch_dev,
                         float* raw_out_dev,
                         const GdpParams& params,
                         uint32_t batch_tokens,
                         uint32_t qkv_stride,
                         uint32_t raw_out_stride,
                         bool write_state,
                         void* stream,
                         std::string& err) {
    if (gdp_wy_use_v2()) {
        return gdp_wy_prefill_scan_v2(state_dev, qkv_conv_dev, scratch_dev, raw_out_dev, params,
                                      batch_tokens, qkv_stride, raw_out_stride, write_state, stream, err);
    }
    validate_params(params);
    if (batch_tokens == 0u) return true;
    EXTENSA_ASSERT(state_dev != nullptr && qkv_conv_dev != nullptr && scratch_dev != nullptr);
    EXTENSA_ASSERT(qkv_stride >= params.qkv_channels() && (qkv_stride & 3u) == 0u);
    if (raw_out_dev != nullptr) {
        EXTENSA_ASSERT(raw_out_stride >= params.z_dim());
    }

    const uint32_t n_chunks = (batch_tokens + kWyChunkTok - 1u) / kWyChunkTok;
    gdp_wy_scan_kernel<<<dim3(2u, params.h_v), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        state_dev, qkv_conv_dev, static_cast<const GdpWyChunkRec*>(scratch_dev), raw_out_dev,
        batch_tokens, n_chunks, qkv_stride, raw_out_stride, params.h_qk, params.h_v,
        params.h_v / params.h_qk, write_state);
    return check_launch("gdp_wy_prefill_scan", err);
}

bool gdp_wy_prefill(float* state_dev,
                    const float* qkv_conv_dev,
                    const float* a_in_dev,
                    const float* b_in_dev,
                    const float* A_log_dev,
                    const float* dt_bias_dev,
                    const float* z_in_dev,
                    const float* o_norm_w_dev,
                    float* out_dev,
                    void* scratch_dev,
                    const GdpParams& params,
                    uint32_t batch_tokens,
                    uint32_t qkv_stride,
                    uint32_t a_row_stride,
                    uint32_t b_row_stride,
                    uint32_t z_row_stride,
                    uint32_t out_row_stride,
                    bool write_state,
                    void* stream,
                    std::string& err,
                    uint32_t max_chunks_per_stripe,
                    float* raw_out_scratch_dev) {
    validate_params(params);
    EXTENSA_ASSERT(max_chunks_per_stripe > 0u);
    if (batch_tokens == 0u) return true;

    const bool apply_norm_gate = (out_dev != nullptr && z_in_dev != nullptr && o_norm_w_dev != nullptr);
    if (apply_norm_gate && out_dev == z_in_dev && raw_out_scratch_dev == nullptr) {
        err = "gdp_wy_prefill: raw_out_scratch_dev required when out_dev aliases z_in_dev";
        return false;
    }
    float* raw_dst = apply_norm_gate ? ((raw_out_scratch_dev != nullptr) ? raw_out_scratch_dev : out_dev) : out_dev;
    const uint32_t raw_stride =
        (apply_norm_gate && raw_out_scratch_dev != nullptr) ? params.z_dim() : out_row_stride;

    const uint32_t max_tok_per_stripe = max_chunks_per_stripe * kWyChunkTok;
    for (uint32_t tok_off = 0u; tok_off < batch_tokens; tok_off += max_tok_per_stripe) {
        const uint32_t stripe_tok = std::min(max_tok_per_stripe, batch_tokens - tok_off);
        const bool is_last_stripe = (tok_off + stripe_tok >= batch_tokens);
        // Intermediate stripes MUST update state_dev to carry recurrence forward; if !write_state and
        // multi-stripe, caller must supply a single stripe covering batch_tokens.
        if (!is_last_stripe && !write_state) {
            err = "gdp_wy_prefill: write_state=false requires batch_tokens <= max_chunks_per_stripe * 16";
            return false;
        }
        const float* qkv_s = qkv_conv_dev + static_cast<size_t>(tok_off) * qkv_stride;
        const float* a_s = a_in_dev + static_cast<size_t>(tok_off) * a_row_stride;
        const float* b_s = b_in_dev + static_cast<size_t>(tok_off) * b_row_stride;
        float* raw_s = (raw_dst != nullptr) ? (raw_dst + static_cast<size_t>(tok_off) * raw_stride) : nullptr;

        if (!gdp_wy_prefill_prep(qkv_s, a_s, b_s, A_log_dev, dt_bias_dev, scratch_dev, params,
                                 stripe_tok, qkv_stride, a_row_stride, b_row_stride, stream, err)) {
            return false;
        }
        if (!gdp_wy_prefill_scan(state_dev, qkv_s, scratch_dev, raw_s, params, stripe_tok,
                                 qkv_stride, raw_stride, is_last_stripe ? write_state : true, stream, err)) {
            return false;
        }
    }

    if (apply_norm_gate) {
        return gdp_mamba2_gated_rmsnorm(raw_dst, z_in_dev, o_norm_w_dev, out_dev, params, batch_tokens,
                                        raw_stride, z_row_stride, out_row_stride, stream, err);
    }
    return true;
}

bool gdp_conv_replay_commit(float* state_dev,
                            float* conv_state_dev,
                            const float* conv_w_dev,
                            const float* verify_qkv_raw_dev,
                            const float* verify_a_dev,
                            const float* verify_b_dev,
                            const float* A_log_dev,
                            const float* dt_bias_dev,
                            const GdpParams& params,
                            uint32_t accepted_tokens,
                            uint32_t qkv_row_stride,
                            uint32_t a_row_stride,
                            uint32_t b_row_stride,
                            uint64_t path_packed,
                            void* stream,
                            std::string& err) {
    validate_params(params);
    EXTENSA_ASSERT(params.h_qk == params.h_v);
    if (accepted_tokens == 0u) return true;
    EXTENSA_ASSERT(state_dev != nullptr && conv_state_dev != nullptr && conv_w_dev != nullptr);
    EXTENSA_ASSERT(verify_qkv_raw_dev != nullptr && verify_a_dev != nullptr && verify_b_dev != nullptr);
    EXTENSA_ASSERT(A_log_dev != nullptr && dt_bias_dev != nullptr);
    EXTENSA_ASSERT(qkv_row_stride >= params.qkv_channels());
    EXTENSA_ASSERT(a_row_stride >= params.h_v && b_row_stride >= params.n_h * params.h_v);
    EXTENSA_ASSERT(path_packed == 0ull || accepted_tokens <= 16u);

    gdp_conv_replay_commit_kernel<<<dim3(params.h_v, 1u), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        state_dev, 0ull, conv_state_dev, 0ull, nullptr, conv_w_dev, verify_qkv_raw_dev, verify_a_dev,
        verify_b_dev, nullptr, A_log_dev, nullptr, dt_bias_dev, params.h_v, 0u, accepted_tokens,
        qkv_row_stride, a_row_stride, b_row_stride, params.l2_eps, params.has_decay_lower_bound,
        params.decay_lower_bound, path_packed);
    return check_launch("gdp_conv_replay_commit", err);
}

bool gdp_conv_replay_commit_all_layers(float* state_base_dev,
                                       uint64_t state_layer_stride_floats,
                                       float* conv_state_base_dev,
                                       uint64_t conv_state_layer_stride_floats,
                                       const float* const* conv_w_ptrs_dev,
                                       const float* verify_qkv_raw_dev,
                                       const float* verify_a_dev,
                                       const float* verify_b_dev,
                                       const float* const* A_log_ptrs_dev,
                                       const float* const* dt_bias_ptrs_dev,
                                       const GdpParams& params,
                                       uint32_t num_gdp_layers,
                                       uint32_t max_window,
                                       uint32_t accepted_tokens,
                                       uint32_t qkv_row_stride,
                                       uint32_t a_row_stride,
                                       uint32_t b_row_stride,
                                       uint64_t path_packed,
                                       void* stream,
                                       std::string& err) {
    validate_params(params);
    EXTENSA_ASSERT(params.h_qk == params.h_v);
    if (accepted_tokens == 0u || num_gdp_layers == 0u) return true;
    EXTENSA_ASSERT(state_base_dev != nullptr && conv_state_base_dev != nullptr);
    EXTENSA_ASSERT(conv_w_ptrs_dev != nullptr && A_log_ptrs_dev != nullptr && dt_bias_ptrs_dev != nullptr);
    EXTENSA_ASSERT(verify_qkv_raw_dev != nullptr && verify_a_dev != nullptr && verify_b_dev != nullptr);
    EXTENSA_ASSERT(max_window >= accepted_tokens);
    EXTENSA_ASSERT(qkv_row_stride >= params.qkv_channels());
    EXTENSA_ASSERT(a_row_stride >= params.h_v && b_row_stride >= params.n_h * params.h_v);
    EXTENSA_ASSERT(path_packed == 0ull || accepted_tokens <= 16u);

    gdp_conv_replay_commit_kernel<<<dim3(params.h_v, num_gdp_layers), 256u, 0,
                                    static_cast<cudaStream_t>(stream)>>>(
        state_base_dev, state_layer_stride_floats, conv_state_base_dev, conv_state_layer_stride_floats,
        conv_w_ptrs_dev, nullptr, verify_qkv_raw_dev, verify_a_dev, verify_b_dev, A_log_ptrs_dev,
        nullptr, dt_bias_ptrs_dev, nullptr, params.h_v, max_window, accepted_tokens, qkv_row_stride,
        a_row_stride, b_row_stride, params.l2_eps, params.has_decay_lower_bound,
        params.decay_lower_bound, path_packed);
    return check_launch("gdp_conv_replay_commit_all_layers", err);
}

bool gdp_state_snapshot_save(const float* state_dev,
                             const float* conv_state_dev,
                             float* state_snap_dev,
                             float* conv_state_snap_dev,
                             const GdpParams& params,
                             void* stream,
                             std::string& err) {
    validate_params(params);
    EXTENSA_ASSERT(state_dev != nullptr && conv_state_dev != nullptr);
    EXTENSA_ASSERT(state_snap_dev != nullptr && conv_state_snap_dev != nullptr);
    auto cs = static_cast<cudaStream_t>(stream);
    cudaError_t e = cudaMemcpyAsync(state_snap_dev, state_dev, params.state_floats() * sizeof(float),
                                    cudaMemcpyDeviceToDevice, cs);
    if (e != cudaSuccess) {
        err = std::string("gdp_state_snapshot_save state: ") + cudaGetErrorString(e);
        return false;
    }
    e = cudaMemcpyAsync(conv_state_snap_dev, conv_state_dev, params.conv_state_floats() * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs);
    if (e != cudaSuccess) {
        err = std::string("gdp_state_snapshot_save conv: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gdp_state_snapshot_restore(float* state_dev,
                                float* conv_state_dev,
                                const float* state_snap_dev,
                                const float* conv_state_snap_dev,
                                const GdpParams& params,
                                void* stream,
                                std::string& err) {
    validate_params(params);
    EXTENSA_ASSERT(state_dev != nullptr && conv_state_dev != nullptr);
    EXTENSA_ASSERT(state_snap_dev != nullptr && conv_state_snap_dev != nullptr);
    auto cs = static_cast<cudaStream_t>(stream);
    cudaError_t e = cudaMemcpyAsync(state_dev, state_snap_dev, params.state_floats() * sizeof(float),
                                    cudaMemcpyDeviceToDevice, cs);
    if (e != cudaSuccess) {
        err = std::string("gdp_state_snapshot_restore state: ") + cudaGetErrorString(e);
        return false;
    }
    e = cudaMemcpyAsync(conv_state_dev, conv_state_snap_dev, params.conv_state_floats() * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs);
    if (e != cudaSuccess) {
        err = std::string("gdp_state_snapshot_restore conv: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace extensa::models::mistral5::kernels
