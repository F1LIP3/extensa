// Shared GPU normalization kernels: per-stream RMSNorm (PDL-v2) and fused latent sum + RMSNorm.

#include "extensa/ops/norms.hpp"
#include "extensa/core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace extensa::ops {
namespace {

inline bool check_cuda(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + ": " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

// 1 block of 256 threads per (stream c = blockIdx.x, token b = blockIdx.y).
// Fast register-cached float4 path for hidden==2048 reads R ONCE (2x less bandwidth) and optionally emits BF16 in-register.
__global__ void rmsnorm_per_stream_kernel(const float* __restrict__ in,
                                          const float* __restrict__ gamma,
                                          float* __restrict__ out,
                                          uint16_t* __restrict__ out_bf16,
                                          uint32_t hidden,
                                          uint32_t hc,
                                          float eps) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t gamma_base = static_cast<size_t>(c) * hidden;
    const size_t io_base = (static_cast<size_t>(b) * hc + c) * hidden;
    ::extensa::pdl_wait();

    if (hidden == 2048u) {
        const uint32_t d0 = tid * 4u;
        const uint32_t d1 = d0 + 1024u;
        const float4 x0 = *reinterpret_cast<const float4*>(in + io_base + d0);
        const float4 x1 = *reinterpret_cast<const float4*>(in + io_base + d1);
        float sum_sq = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w +
                       x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
        __shared__ float smem[8];
        sum_sq = warp_sum_f32(sum_sq);
        if ((tid & 31u) == 0u) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum_f32(total);
        __shared__ float inv_rms;
        if (tid == 0u) inv_rms = rsqrtf(total * (1.0f / 2048.0f) + eps);
        __syncthreads();
        const float sc = inv_rms;
        const float4 g0 = *reinterpret_cast<const float4*>(gamma + gamma_base + d0);
        const float4 g1 = *reinterpret_cast<const float4*>(gamma + gamma_base + d1);
        const float4 y0 = make_float4(x0.x * sc * g0.x, x0.y * sc * g0.y, x0.z * sc * g0.z, x0.w * sc * g0.w);
        const float4 y1 = make_float4(x1.x * sc * g1.x, x1.y * sc * g1.y, x1.z * sc * g1.z, x1.w * sc * g1.w);
        *reinterpret_cast<float4*>(out + io_base + d0) = y0;
        *reinterpret_cast<float4*>(out + io_base + d1) = y1;
        if (out_bf16 != nullptr) {
            const __nv_bfloat162 b00 = __floats2bfloat162_rn(y0.x, y0.y);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(y0.z, y0.w);
            const __nv_bfloat162 b10 = __floats2bfloat162_rn(y1.x, y1.y);
            const __nv_bfloat162 b11 = __floats2bfloat162_rn(y1.z, y1.w);
            *reinterpret_cast<uint2*>(out_bf16 + io_base + d0) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b00), *reinterpret_cast<const uint32_t*>(&b01));
            *reinterpret_cast<uint2*>(out_bf16 + io_base + d1) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b10), *reinterpret_cast<const uint32_t*>(&b11));
        }
        ::extensa::pdl_trigger();
        return;
    }
    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float x = in[io_base + d];
        sum_sq += x * x;
    }
    __shared__ float smem[8];
    sum_sq = warp_sum_f32(sum_sq);
    if ((tid & 31u) == 0u) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    total = warp_sum_f32(total);
    __shared__ float inv_rms;
    if (tid == 0u) inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    __syncthreads();
    const float sc = inv_rms;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float y = in[io_base + d] * sc * gamma[gamma_base + d];
        out[io_base + d] = y;
        if (out_bf16 != nullptr) {
            const __nv_bfloat16 bv = __float2bfloat16(y);
            out_bf16[io_base + d] = *reinterpret_cast<const uint16_t*>(&bv);
        }
    }
    ::extensa::pdl_trigger();
}

template <bool HasCpu, bool Bf16Weight>
__global__ void __launch_bounds__(256)
moe_latent_sum_rmsnorm_kernel(const float* __restrict__ gpu_latent,
                              const float* __restrict__ cpu_latent,
                              const float* __restrict__ w_f32,
                              const uint16_t* __restrict__ w_bf16,
                              float* __restrict__ y_norm,
                              uint32_t latent_dim,
                              float eps) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const size_t row_off = static_cast<size_t>(tok) * latent_dim;
    const float* g_row = gpu_latent + row_off;
    const float* c_row = HasCpu ? (cpu_latent + row_off) : nullptr;
    float* out_row = y_norm + row_off;

    // Fast single-pass register path when latent_dim <= 2048.
    float vals[8];
    float ss = 0.0f;
    if (latent_dim <= 2048u) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t i = tid + static_cast<uint32_t>(k) * 256u;
            float v = 0.0f;
            if (i < latent_dim) {
                v = g_row[i];
                if constexpr (HasCpu) v += c_row[i];
                ss = fmaf(v, v, ss);
            }
            vals[k] = v;
        }
        ss = warp_sum_f32(ss);
        __shared__ float s_warp[8];
        if (lane == 0u) s_warp[warp] = ss;
        __syncthreads();
        if (warp == 0u) {
            float total_ss = (lane < 8u) ? s_warp[lane] : 0.0f;
            total_ss = warp_sum_f32(total_ss);
            if (lane == 0u) s_warp[0] = rsqrtf(total_ss / static_cast<float>(latent_dim) + eps);
        }
        __syncthreads();
        const float inv_rms = s_warp[0];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t i = tid + static_cast<uint32_t>(k) * 256u;
            if (i < latent_dim) {
                const float gamma = Bf16Weight ? bf16_to_f32(w_bf16[i]) : w_f32[i];
                out_row[i] = vals[k] * inv_rms * gamma;
            }
        }
        return;
    }

    // General two-pass fallback for latent_dim > 2048.
    for (uint32_t i = tid; i < latent_dim; i += 256u) {
        float v = g_row[i];
        if constexpr (HasCpu) v += c_row[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum_f32(ss);
    __shared__ float s_warp[8];
    if (lane == 0u) s_warp[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float total_ss = (lane < 8u) ? s_warp[lane] : 0.0f;
        total_ss = warp_sum_f32(total_ss);
        if (lane == 0u) s_warp[0] = rsqrtf(total_ss / static_cast<float>(latent_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    for (uint32_t i = tid; i < latent_dim; i += 256u) {
        float v = g_row[i];
        if constexpr (HasCpu) v += c_row[i];
        const float gamma = Bf16Weight ? bf16_to_f32(w_bf16[i]) : w_f32[i];
        out_row[i] = v * inv_rms * gamma;
    }
}

}  // namespace

bool rmsnorm_per_stream(const float* in_dev,
                        const float* gamma_dev,
                        float* out_dev,
                        uint32_t hidden,
                        uint32_t hc,
                        float eps,
                        void* stream,
                        std::string& err,
                        uint32_t batch,
                        uint16_t* out_bf16_dev) {
    return ::extensa::pdl_launch("rmsnorm_per_stream", err, rmsnorm_per_stream_kernel,
                                 dim3(hc, batch), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 in_dev, gamma_dev, out_dev, out_bf16_dev, hidden, hc, eps);
}

bool moe_latent_sum_rmsnorm(const float* gpu_latent_dev,
                            const float* cpu_latent_dev,
                            const float* norm_weight_f32_dev,
                            const uint16_t* norm_weight_bf16_dev,
                            float* y_norm_dev,
                            uint32_t batch,
                            uint32_t latent_dim,
                            float eps,
                            void* stream,
                            std::string& err) {
    if (batch == 0u) return true;
    if (latent_dim == 0u) {
        err = "moe_latent_sum_rmsnorm requires latent_dim > 0";
        return false;
    }
    if ((norm_weight_f32_dev == nullptr) == (norm_weight_bf16_dev == nullptr)) {
        err = "moe_latent_sum_rmsnorm requires exactly one of norm_weight_f32_dev or norm_weight_bf16_dev";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool has_cpu = (cpu_latent_dev != nullptr);
    const bool is_bf16 = (norm_weight_bf16_dev != nullptr);

    if (has_cpu && is_bf16) {
        moe_latent_sum_rmsnorm_kernel<true, true><<<batch, 256u, 0, cs>>>(
            gpu_latent_dev, cpu_latent_dev, nullptr, norm_weight_bf16_dev, y_norm_dev, latent_dim, eps);
    } else if (has_cpu && !is_bf16) {
        moe_latent_sum_rmsnorm_kernel<true, false><<<batch, 256u, 0, cs>>>(
            gpu_latent_dev, cpu_latent_dev, norm_weight_f32_dev, nullptr, y_norm_dev, latent_dim, eps);
    } else if (!has_cpu && is_bf16) {
        moe_latent_sum_rmsnorm_kernel<false, true><<<batch, 256u, 0, cs>>>(
            gpu_latent_dev, nullptr, nullptr, norm_weight_bf16_dev, y_norm_dev, latent_dim, eps);
    } else {
        moe_latent_sum_rmsnorm_kernel<false, false><<<batch, 256u, 0, cs>>>(
            gpu_latent_dev, nullptr, norm_weight_f32_dev, nullptr, y_norm_dev, latent_dim, eps);
    }
    return check_cuda("moe_latent_sum_rmsnorm_kernel", err);
}

}  // namespace extensa::ops
