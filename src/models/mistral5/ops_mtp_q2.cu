// Zero-spill CUDA kernels for Mistral 5 Hot-K quantized MTP routed experts (Q2_32 and Q3_32).
// Unpinned cold MTP experts have slot_ptrs_dev[k] == nullptr and are skipped directly on-device
// with zero host mailbox traffic and zero PCIe/CPU misses.

#include "extensa/models/mistral5/mtp.hpp"

#include "extensa/core/pdl.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace extensa::models::mistral5 {
namespace {

constexpr uint32_t kMtpScaleBaseDev = (127u - 23u) << 3;

__device__ __forceinline__ float mtp_scale_dev(uint32_t q) {
    return __uint_as_float((q + kMtpScaleBaseDev) << 20);
}

__device__ __forceinline__ float warp_sum_mtp(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float q2_weight_from_bits(uint32_t sign_bits, uint32_t mag_bits, int k) {
    const uint32_t s = (sign_bits >> k) & 1u;
    const uint32_t m = (mag_bits >> k) & 1u;
    const float mag = m ? 3.0f : 1.0f;
    return s ? -mag : mag;
}

__device__ __forceinline__ float q3_weight_from_bits(uint32_t sign_bits, uint32_t m0_bits, uint32_t m1_bits, int k) {
    const uint32_t s = (sign_bits >> k) & 1u;
    const uint32_t code = ((m0_bits >> k) & 1u) | (((m1_bits >> k) & 1u) << 1);
    const float mag = static_cast<float>(2u * code + 1u);
    return s ? -mag : mag;
}

__device__ __forceinline__ float dot32_q2_from_ptr(uint2 a, uint32_t sc_byte, const float* x32) {
    if (sc_byte == 0u && a.x == 0u && a.y == 0u) return 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = reinterpret_cast<const float4*>(x32)[i];
        const int k0 = i * 4;
        acc = fmaf(q2_weight_from_bits(a.x, a.y, k0 + 0), v.x, acc);
        acc = fmaf(q2_weight_from_bits(a.x, a.y, k0 + 1), v.y, acc);
        acc = fmaf(q2_weight_from_bits(a.x, a.y, k0 + 2), v.z, acc);
        acc = fmaf(q2_weight_from_bits(a.x, a.y, k0 + 3), v.w, acc);
    }
    return acc * mtp_scale_dev(sc_byte);
}

__device__ __forceinline__ float dot32_q3_from_ptr(uint3 a, uint32_t sc_byte, const float* x32) {
    if (sc_byte == 0u && a.x == 0u && a.y == 0u && a.z == 0u) return 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = reinterpret_cast<const float4*>(x32)[i];
        const int k0 = i * 4;
        acc = fmaf(q3_weight_from_bits(a.x, a.y, a.z, k0 + 0), v.x, acc);
        acc = fmaf(q3_weight_from_bits(a.x, a.y, a.z, k0 + 1), v.y, acc);
        acc = fmaf(q3_weight_from_bits(a.x, a.y, a.z, k0 + 2), v.z, acc);
        acc = fmaf(q3_weight_from_bits(a.x, a.y, a.z, k0 + 3), v.w, acc);
    }
    return acc * mtp_scale_dev(sc_byte);
}

__device__ __forceinline__ bool any_nonzero32(const float* p) {
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = reinterpret_cast<const float4*>(p)[i];
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    return m > 0.0f;
}

// Pass 1 (W1 + Clamped ReLU^2): Grid (ceil(inter / 4), batch * top_k), Block 128 (4 warps = 4 rows/CTA).
// Each warp computes 1 row of W1 [inter, latent]; zero local arrays -> guaranteed 0 STACK / 0 LOCAL.
template <bool IsQ3>
__global__ void __launch_bounds__(128, 4)
mtp_hot_w1_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                  const float* __restrict__ x_latent,
                  float* __restrict__ inter_out,
                  uint32_t top_k,
                  uint32_t latent_dim,
                  uint32_t inter_dim,
                  float clamp_scale) {
    const uint32_t pair = blockIdx.y;
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t b = pair / top_k;

    ::extensa::pdl_wait();
    const uint8_t* rec = slot_ptrs[pair];
    if (rec == nullptr) {
        if (row < inter_dim && lane == 0u) {
            inter_out[static_cast<size_t>(pair) * inter_dim + row] = 0.0f;
        }
        ::extensa::pdl_trigger();
        return;
    }
    if (row >= inter_dim) {
        ::extensa::pdl_trigger();
        return;
    }

    const uint32_t groups = latent_dim >> 5;
    const size_t total_groups = static_cast<size_t>(inter_dim) * groups;
    const float* x_row = x_latent + static_cast<size_t>(b) * latent_dim;

    float sum = 0.0f;
    for (uint32_t g = lane; g < groups; g += 32u) {
        const size_t gidx = static_cast<size_t>(row) * groups + g;
        if constexpr (IsQ3) {
            const uint32_t* cptr = reinterpret_cast<const uint32_t*>(rec + gidx * 12u);
            const uint3 code = make_uint3(cptr[0], cptr[1], cptr[2]);
            const uint32_t sc = rec[total_groups * 12u + gidx];
            sum += dot32_q3_from_ptr(code, sc, x_row + static_cast<size_t>(g) * 32u);
        } else {
            const uint2 code = reinterpret_cast<const uint2*>(rec)[gidx];
            const uint32_t sc = rec[total_groups * 8u + gidx];
            sum += dot32_q2_from_ptr(code, sc, x_row + static_cast<size_t>(g) * 32u);
        }
    }
    sum = warp_sum_mtp(sum);
    if (lane == 0u) {
        float y = 0.0f;
        if (sum > 0.0f) {
            const float c = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(sum / clamp_scale)) : sum;
            y = (c > 0.0f) ? (c * c) : 0.0f;
        }
        inter_out[static_cast<size_t>(pair) * inter_dim + row] = y;
    }
    ::extensa::pdl_trigger();
}

// Pass 2 (Sparse-skipping W2 + weighted sum across top_k): Grid (ceil(latent / 4), batch), Block 128 (4 warps).
// Every thread checks if its 32-unit ReLU^2 intermediate slice is all-zero before touching W2 DRAM!
template <bool IsQ3>
__global__ void __launch_bounds__(128, 4)
mtp_hot_w2_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                  const float* __restrict__ route_weights,
                  const float* __restrict__ inter_in,
                  float* __restrict__ out_latent,
                  uint32_t top_k,
                  uint32_t latent_dim,
                  uint32_t inter_dim) {
    const uint32_t b = blockIdx.y;
    const uint32_t r0 = blockIdx.x * 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    ::extensa::pdl_wait();
    const uint32_t w1_groups = static_cast<uint32_t>(inter_dim) * (latent_dim >> 5);
    const size_t w2_off = static_cast<size_t>(w1_groups) * (IsQ3 ? 13u : 9u);
    const uint32_t groups = inter_dim >> 5;
    const size_t total_w2_groups = static_cast<size_t>(latent_dim) * groups;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint32_t pair = b * top_k + k;
        const uint8_t* rec = slot_ptrs[pair];
        if (rec == nullptr) continue;
        const float rw = route_weights[pair];
        const uint8_t* w2 = rec + w2_off;
        const float* in_row = inter_in + static_cast<size_t>(pair) * inter_dim;

        for (uint32_t g = tid; g < groups; g += 128u) {
            const float* x32 = in_row + static_cast<size_t>(g) * 32u;
            if (!any_nonzero32(x32)) continue;  // ~75-80% ReLU^2 sparse skip!
            if (r0 + 0u < latent_dim) {
                const size_t idx = static_cast<size_t>(r0 + 0u) * groups + g;
                if constexpr (IsQ3) {
                    const uint32_t* cp = reinterpret_cast<const uint32_t*>(w2 + idx * 12u);
                    acc0 += rw * dot32_q3_from_ptr(make_uint3(cp[0], cp[1], cp[2]), w2[total_w2_groups * 12u + idx], x32);
                } else {
                    acc0 += rw * dot32_q2_from_ptr(reinterpret_cast<const uint2*>(w2)[idx], w2[total_w2_groups * 8u + idx], x32);
                }
            }
            if (r0 + 1u < latent_dim) {
                const size_t idx = static_cast<size_t>(r0 + 1u) * groups + g;
                if constexpr (IsQ3) {
                    const uint32_t* cp = reinterpret_cast<const uint32_t*>(w2 + idx * 12u);
                    acc1 += rw * dot32_q3_from_ptr(make_uint3(cp[0], cp[1], cp[2]), w2[total_w2_groups * 12u + idx], x32);
                } else {
                    acc1 += rw * dot32_q2_from_ptr(reinterpret_cast<const uint2*>(w2)[idx], w2[total_w2_groups * 8u + idx], x32);
                }
            }
            if (r0 + 2u < latent_dim) {
                const size_t idx = static_cast<size_t>(r0 + 2u) * groups + g;
                if constexpr (IsQ3) {
                    const uint32_t* cp = reinterpret_cast<const uint32_t*>(w2 + idx * 12u);
                    acc2 += rw * dot32_q3_from_ptr(make_uint3(cp[0], cp[1], cp[2]), w2[total_w2_groups * 12u + idx], x32);
                } else {
                    acc2 += rw * dot32_q2_from_ptr(reinterpret_cast<const uint2*>(w2)[idx], w2[total_w2_groups * 8u + idx], x32);
                }
            }
            if (r0 + 3u < latent_dim) {
                const size_t idx = static_cast<size_t>(r0 + 3u) * groups + g;
                if constexpr (IsQ3) {
                    const uint32_t* cp = reinterpret_cast<const uint32_t*>(w2 + idx * 12u);
                    acc3 += rw * dot32_q3_from_ptr(make_uint3(cp[0], cp[1], cp[2]), w2[total_w2_groups * 12u + idx], x32);
                } else {
                    acc3 += rw * dot32_q2_from_ptr(reinterpret_cast<const uint2*>(w2)[idx], w2[total_w2_groups * 8u + idx], x32);
                }
            }
        }
    }

    acc0 = warp_sum_mtp(acc0);
    acc1 = warp_sum_mtp(acc1);
    acc2 = warp_sum_mtp(acc2);
    acc3 = warp_sum_mtp(acc3);
    __shared__ float s_red[4][4];
    if (lane == 0u) {
        s_red[0][warp] = acc0;
        s_red[1][warp] = acc1;
        s_red[2][warp] = acc2;
        s_red[3][warp] = acc3;
    }
    __syncthreads();
    if (tid < 4u && r0 + tid < latent_dim) {
        out_latent[static_cast<size_t>(b) * latent_dim + r0 + tid] =
            s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
    ::extensa::pdl_trigger();
}

template <bool IsQ3>
bool launch_mtp_hot_experts(const uint8_t* const* slot_ptrs_dev,
                            const float* route_weights_dev,
                            const float* x_latent_dev,
                            float* inter_scratch_dev,
                            float* out_latent_dev,
                            uint32_t batch,
                            uint32_t top_k,
                            uint32_t latent_dim,
                            uint32_t inter_dim,
                            float clamp_scale,
                            void* stream,
                            std::string& err) {
    if (batch == 0u || top_k == 0u) return true;
    if (!(clamp_scale > 0.0f) || !std::isfinite(clamp_scale)) {
        err = "mtp_hot_experts_gpu: requires finite clamp_scale > 0";
        return false;
    }
    if (!slot_ptrs_dev || !route_weights_dev || !x_latent_dev || !inter_scratch_dev || !out_latent_dev ||
        latent_dim < 32u || inter_dim < 32u || (latent_dim & 31u) != 0u || (inter_dim & 31u) != 0u) {
        err = "mtp_hot_experts_gpu: invalid arguments (latent_dim and inter_dim must be multiples of 32)";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 g1((inter_dim + 3u) >> 2, batch * top_k);
    if (!::extensa::pdl_launch(IsQ3 ? "mtp_hot_w1_q3" : "mtp_hot_w1_q2", err, mtp_hot_w1_kernel<IsQ3>,
                               g1, dim3(128u), 0, cs,
                               slot_ptrs_dev, x_latent_dev, inter_scratch_dev, top_k, latent_dim, inter_dim, clamp_scale)) {
        return false;
    }
    const dim3 g2((latent_dim + 3u) >> 2, batch);
    return ::extensa::pdl_launch(IsQ3 ? "mtp_hot_w2_q3" : "mtp_hot_w2_q2", err, mtp_hot_w2_kernel<IsQ3>,
                                 g2, dim3(128u), 0, cs,
                                 slot_ptrs_dev, route_weights_dev, inter_scratch_dev, out_latent_dev,
                                 top_k, latent_dim, inter_dim);
}

}  // namespace

bool mtp_hot_experts_q2_gpu(const uint8_t* const* slot_ptrs_dev,
                            const float* route_weights_dev,
                            const float* x_latent_dev,
                            float* inter_scratch_dev,
                            float* out_latent_dev,
                            uint32_t batch,
                            uint32_t top_k,
                            uint32_t latent_dim,
                            uint32_t inter_dim,
                            float clamp_scale,
                            void* stream,
                            std::string& err) {
    return launch_mtp_hot_experts<false>(slot_ptrs_dev, route_weights_dev, x_latent_dev, inter_scratch_dev,
                                         out_latent_dev, batch, top_k, latent_dim, inter_dim, clamp_scale, stream, err);
}

bool mtp_hot_experts_q3_gpu(const uint8_t* const* slot_ptrs_dev,
                            const float* route_weights_dev,
                            const float* x_latent_dev,
                            float* inter_scratch_dev,
                            float* out_latent_dev,
                            uint32_t batch,
                            uint32_t top_k,
                            uint32_t latent_dim,
                            uint32_t inter_dim,
                            float clamp_scale,
                            void* stream,
                            std::string& err) {
    return launch_mtp_hot_experts<true>(slot_ptrs_dev, route_weights_dev, x_latent_dev, inter_scratch_dev,
                                        out_latent_dev, batch, top_k, latent_dim, inter_dim, clamp_scale, stream, err);
}

}  // namespace extensa::models::mistral5
