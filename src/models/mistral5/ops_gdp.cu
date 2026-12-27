#include "extensa/models/mistral5/ops_gdp.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
            s_alpha = expf(g);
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
// 4. 2-Pass Chunkwise Block-WY Prefill over 3*T Sub-Steps (DEAD_ENDS #3 compliant!)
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
        rec.exp_Glast = expf(G_last);
        rec.nb = nb;
        for (uint32_t r = 0u; r < kWyChunkTok; ++r) {
            if (r < nb) {
                rec.exp_G[r] = expf(s_G[r]);
                rec.exp_Glast_m_G[r] = expf(G_last - s_G[r]);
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
            const float decay = expf(s_G[i / kGdpNh] - s_G[j / kGdpNh]);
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
            val = expf(s_G[r] - s_G[s / kGdpNh]) * dot;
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
// 5. Wave 4 MTP Zero-Snapshot Replay Commit Kernel (Single- or Multi-Layer)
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
            s_alpha = expf(g_val);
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

uint64_t gdp_wy_prefill_scratch_bytes(uint32_t batch_tokens,
                                      const GdpParams& params,
                                      uint32_t max_chunks_per_stripe) {
    validate_params(params);
    EXTENSA_ASSERT(max_chunks_per_stripe > 0u);
    if (batch_tokens == 0u) return 0ull;
    const uint32_t total_chunks = (batch_tokens + kWyChunkTok - 1u) / kWyChunkTok;
    const uint32_t stripe_chunks = std::min(total_chunks, max_chunks_per_stripe);
    const uint64_t bytes =
        static_cast<uint64_t>(params.h_v) * static_cast<uint64_t>(stripe_chunks) * sizeof(GdpWyChunkRec);
    return (bytes + 255ull) & ~255ull;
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
