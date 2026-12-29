// Shared GPU activation kernels: SwiGLU, fused SwiGLU + rowwise FP8-E4M3 quantization,
// and Clamped Squared ReLU (FP32 / BF16).

#include "extensa/ops/activations.hpp"
#include "gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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

__device__ __forceinline__ float sigmoidf_act(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint16_t f32x2_to_fp8x2_u16(float a, float b) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    const __nv_bfloat16 b = __float2bfloat16_rn(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

// Clamped ReLU^2 in strict FP32: y = (max(0, c * tanh(x / c)))^2, range [0, c^2].
__device__ __forceinline__ float clamped_relu2_scalar(float x, float clamp_scale, float inv_clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
    const float t = tanhf(x * inv_clamp_scale);
    const float y = fminf(fmaxf(0.0f, clamp_scale * t), clamp_scale);
    return y * y;
}

__global__ void swiglu_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out,
                              uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g * sigmoidf_act(g)) * up[i];
    }
}

// Fast warp-per-row fused SwiGLU + rowwise FP8-E4M3 quantization for cols == 512 (8 warps = 256 threads/CTA).
// Each lane holds 4 float4s = 16 elements in registers (zero __syncthreads(), zero F32 intermediate!).
__global__ void __launch_bounds__(256, 4)
swiglu_quantize_f32_to_fp8_warp512_kernel(const float* __restrict__ gate,
                                          const float* __restrict__ up,
                                          uint8_t* __restrict__ dst_fp8,
                                          float* __restrict__ dst_scales,
                                          uint32_t rows) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wid;
    if (row >= rows) return;

    const float4* g4 = reinterpret_cast<const float4*>(gate + static_cast<size_t>(row) * 512u);
    const float4* u4 = reinterpret_cast<const float4*>(up + static_cast<size_t>(row) * 512u);
    uint32_t* out4 = reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<size_t>(row) * 512u);

    float4 v[4];
    float amax = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float4 gv = g4[i * 32u + lane];
        const float4 uv = u4[i * 32u + lane];
        const float x0 = (gv.x * sigmoidf_act(gv.x)) * uv.x;
        const float x1 = (gv.y * sigmoidf_act(gv.y)) * uv.y;
        const float x2 = (gv.z * sigmoidf_act(gv.z)) * uv.z;
        const float x3 = (gv.w * sigmoidf_act(gv.w)) * uv.w;
        v[i] = make_float4(x0, x1, x2, x3);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
    }
    const float rmax = detail::warp_reduce_max_abs_f32(amax);
    const float sc = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / 448.0f), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) dst_scales[row] = sc;

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint16_t p0 = f32x2_to_fp8x2_u16(v[i].x * inv, v[i].y * inv);
        const uint16_t p1 = f32x2_to_fp8x2_u16(v[i].z * inv, v[i].w * inv);
        out4[i * 32u + lane] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
}

__global__ void swiglu_quantize_f32_to_fp8_block_kernel(const float* __restrict__ gate,
                                                        const float* __restrict__ up,
                                                        uint8_t* __restrict__ dst_fp8,
                                                        float* __restrict__ dst_scales,
                                                        uint32_t rows,
                                                        uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const size_t base = static_cast<size_t>(row) * cols;
    float amax = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float g = gate[base + c];
        const float v = (g * sigmoidf_act(g)) * up[base + c];
        amax = fmaxf(amax, fabsf(v));
    }
    amax = detail::warp_reduce_max_abs_f32(amax);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        float m = detail::warp_reduce_max_abs_f32((tid < 8u) ? sm[tid] : 0.0f);
        if (tid == 0u) sm[0] = m;
    }
    __syncthreads();
    const float rmax = sm[0];
    const float sc = (rmax > 0.0f) ? fmaxf(rmax * (1.0f / 448.0f), 1e-30f) : 1.0f;
    const float inv = (rmax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0u) dst_scales[row] = sc;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float g = gate[base + c];
        const float v = (g * sigmoidf_act(g)) * up[base + c];
        dst_fp8[base + c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
    }
}

__global__ void __launch_bounds__(256)
clamped_relu2_f32_vec4_kernel(const float4* __restrict__ in4,
                              float4* __restrict__ out4,
                              size_t n4,
                              float clamp_scale,
                              float inv_clamp_scale) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
         i < n4;
         i += static_cast<size_t>(gridDim.x) * 256u) {
        const float4 v = in4[i];
        out4[i] = make_float4(clamped_relu2_scalar(v.x, clamp_scale, inv_clamp_scale),
                              clamped_relu2_scalar(v.y, clamp_scale, inv_clamp_scale),
                              clamped_relu2_scalar(v.z, clamp_scale, inv_clamp_scale),
                              clamped_relu2_scalar(v.w, clamp_scale, inv_clamp_scale));
    }
}

__global__ void __launch_bounds__(256)
clamped_relu2_f32_scalar_kernel(const float* __restrict__ in,
                                float* __restrict__ out,
                                size_t n,
                                float clamp_scale,
                                float inv_clamp_scale) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
         i < n;
         i += static_cast<size_t>(gridDim.x) * 256u) {
        out[i] = clamped_relu2_scalar(in[i], clamp_scale, inv_clamp_scale);
    }
}

__global__ void __launch_bounds__(256)
clamped_relu2_bf16_kernel(const uint16_t* __restrict__ in,
                          uint16_t* __restrict__ out,
                          size_t n,
                          float clamp_scale,
                          float inv_clamp_scale) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
         i < n;
         i += static_cast<size_t>(gridDim.x) * 256u) {
        const float x = bf16_to_f32(in[i]);
        out[i] = f32_to_bf16(clamped_relu2_scalar(x, clamp_scale, inv_clamp_scale));
    }
}

}  // namespace

bool swiglu(const float* gate_dev,
            const float* up_dev,
            float* out_dev,
            uint32_t n,
            void* stream,
            std::string& err) {
    swiglu_kernel<<<(n + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(gate_dev, up_dev, out_dev, n);
    return check_cuda("swiglu", err);
}

bool swiglu_quantize_f32_to_fp8_rowwise(const float* gate_dev,
                                        const float* up_dev,
                                        uint8_t* dst_fp8_dev,
                                        float* dst_row_scales_dev,
                                        uint32_t rows,
                                        uint32_t cols,
                                        void* stream,
                                        std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (cols == 512u) {
        swiglu_quantize_f32_to_fp8_warp512_kernel<<<(rows + 7u) / 8u, 256u, 0, cs>>>(
            gate_dev, up_dev, dst_fp8_dev, dst_row_scales_dev, rows);
    } else {
        swiglu_quantize_f32_to_fp8_block_kernel<<<rows, 256u, 0, cs>>>(
            gate_dev, up_dev, dst_fp8_dev, dst_row_scales_dev, rows, cols);
    }
    return check_cuda("swiglu_quantize_f32_to_fp8_rowwise", err);
}

bool clamped_relu2_f32(const float* in_dev,
                       float* out_dev,
                       size_t n,
                       float clamp_scale,
                       void* stream,
                       std::string& err) {
    if (n == 0u) return true;
    if (!(clamp_scale > 0.0f)) {
        err = "clamped_relu2_f32 requires clamp_scale > 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const float inv_c = 1.0f / clamp_scale;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(in_dev) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(out_dev) & 15u) == 0u) &&
                           ((n & 3u) == 0u);
    if (aligned16) {
        const size_t n4 = n >> 2;
        const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((n4 + 255u) >> 8, 4096u));
        clamped_relu2_f32_vec4_kernel<<<blocks, 256u, 0, cs>>>(
            reinterpret_cast<const float4*>(in_dev), reinterpret_cast<float4*>(out_dev), n4, clamp_scale, inv_c);
        return check_cuda("clamped_relu2_f32_vec4_kernel", err);
    }
    const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((n + 255u) >> 8, 4096u));
    clamped_relu2_f32_scalar_kernel<<<blocks, 256u, 0, cs>>>(in_dev, out_dev, n, clamp_scale, inv_c);
    return check_cuda("clamped_relu2_f32_scalar_kernel", err);
}

bool clamped_relu2_bf16(const uint16_t* in_dev,
                        uint16_t* out_dev,
                        size_t n,
                        float clamp_scale,
                        void* stream,
                        std::string& err) {
    if (n == 0u) return true;
    if (!(clamp_scale > 0.0f)) {
        err = "clamped_relu2_bf16 requires clamp_scale > 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const float inv_c = 1.0f / clamp_scale;
    const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((n + 255u) >> 8, 4096u));
    clamped_relu2_bf16_kernel<<<blocks, 256u, 0, cs>>>(in_dev, out_dev, n, clamp_scale, inv_c);
    return check_cuda("clamped_relu2_bf16_kernel", err);
}

}  // namespace extensa::ops
