// Module: Mistral 5 3-Stream Wide Residual & shortcut_moe_pos1 fused CUDA kernels.
// Header: include/extensa/models/mistral5/ops_wide_res.hpp
// Exact math:
//   - Init: H[b, s, d] = emb[b, d] (BF16 storage, num_streams=3).
//   - Read (RAW streams FIRST, THEN RMSNorm — NOT Qwen4's norm-first HC):
//       x_read = sum_{s} sigmoid(read_logit[s]) * fp32(H[s])
//       y      = x_read * rsqrt(mean(x_read^2) + eps) * gamma
//   - Write (strict FP32 math before rounding once to BF16):
//       rho_s = 1.0f - max_forget * sigmoid(-retention_logit[s])
//       w_s   = 2.0f * sigmoid(write_logit[s])
//       H'[s] = bf16(rho_s * fp32(H[s]) + w_s * (delta_a + delta_b))
//   - Fused wide_write_dual_read_rmsnorm: single pass over H updating H and emitting both
//     next mixer read+RMSNorm and shortcut_moe_reader+shortcut_moe_pre_norm (+ optional per-32 MXFP8 quant).
// Targets: sm_61, sm_75, sm_86, sm_89, sm_120a.

#include "extensa/models/mistral5/ops_wide_res.hpp"
#include "extensa/core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace extensa::models::mistral5::kernels {
namespace {

constexpr uint32_t kMaxWideStreams = 8u;
constexpr uint32_t kMaxRegChunks = 12u;  // covers dim<=3072 @ 256T (Nano) and dim<=6144 @ 512T (Flash) in 0-stack regs

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    const __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

template <bool IsBf16>
__device__ __forceinline__ float load_elem(const void* ptr, uint64_t idx) {
    if constexpr (IsBf16) {
        return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    } else {
        return reinterpret_cast<const float*>(ptr)[idx];
    }
}

// Warp-level dynamic per-32 MXFP8 (E4M3 + UE8M0) activation quantization.
// Requires all 32 lanes of the warp to cover one contiguous 32-element group (d = group_idx * 32 + lane).
__device__ __forceinline__ void quantize_warp32_mxfp8(float val,
                                                      bool active,
                                                      uint64_t scale_row_idx,
                                                      uint32_t group_idx,
                                                      uint32_t dim,
                                                      uint32_t d,
                                                      uint64_t row_elem_base,
                                                      const WideResFp8QuantOut& out) {
    const float amax = warp_max(active ? fabsf(val) : 0.0f);
    const uint32_t bits = __float_as_uint(__fdiv_rn(amax, 448.0f));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t e8m0 = exp + (((mant != 0u) && ((exp != 0u) || (mant > 0x400000u))) ? 1u : 0u);
    if (e8m0 > 254u) e8m0 = 254u;
    const float inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
    if (active) {
        const float qv = fminf(fmaxf(val * inv_scale, -448.0f), 448.0f);
        out.fp8_out[row_elem_base + d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
    }
    if ((d & 31u) == 0u && (group_idx * 32u) < dim && out.scales_out != nullptr) {
        uint64_t sc_off;
        if (out.swizzle_scales) {
            const uint64_t r = scale_row_idx;
            const uint64_t g = group_idx;
            const uint64_t kg_pad = ((static_cast<uint64_t>(dim) / 32ull) + 3ull) & ~3ull;
            sc_off = (g & 3ull) + (g >> 2) * 512ull + (r & 31ull) * 16ull +
                     ((r & 127ull) >> 5) * 4ull + (r >> 7) * 128ull * kg_pad;
        } else {
            sc_off = scale_row_idx * (static_cast<uint64_t>(dim) / 32ull) + group_idx;
        }
        out.scales_out[sc_off] = static_cast<uint8_t>(e8m0);
    }
}

inline bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// Replicate BF16 embeddings [batch, dim] -> BF16 H [batch, num_streams, dim].
__global__ void wide_res_init_kernel(const uint16_t* __restrict__ emb_bf16,
                                     uint16_t* __restrict__ H_bf16,
                                     uint32_t dim,
                                     uint32_t num_streams) {
    const uint64_t b = blockIdx.y;
    ::extensa::pdl_wait();
    const bool vec8 = ((dim & 7u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(emb_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(H_bf16) & 15u) == 0u);
    if (vec8) {
        const uint32_t d8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
        if (d8 < dim) {
            const uint4 v = *reinterpret_cast<const uint4*>(emb_bf16 + b * dim + d8);
            const uint64_t h_base = b * num_streams * dim + d8;
            for (uint32_t s = 0u; s < num_streams; ++s) {
                *reinterpret_cast<uint4*>(H_bf16 + h_base + static_cast<uint64_t>(s) * dim) = v;
            }
        }
    } else {
        const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
        if (d < dim) {
            const uint16_t v = emb_bf16[b * dim + d];
            const uint64_t h_base = b * num_streams * dim + d;
            for (uint32_t s = 0u; s < num_streams; ++s) {
                H_bf16[h_base + static_cast<uint64_t>(s) * dim] = v;
            }
        }
    }
    ::extensa::pdl_trigger();
}

// Strict FP32 wide-residual write kernel (stores rounded BF16 H' and optional pre-round FP32 H').
template <bool HasDeltaB, bool DeltaBf16>
__global__ void wide_res_write_kernel(uint16_t* __restrict__ H_bf16,
                                      const void* __restrict__ delta_a,
                                      const void* __restrict__ delta_b,
                                      const float* __restrict__ write_logits,
                                      const float* __restrict__ retention_logits,
                                      float* __restrict__ H_f32_out,
                                      uint32_t dim,
                                      uint32_t num_streams,
                                      float max_forget) {
    __shared__ float s_rho[kMaxWideStreams];
    __shared__ float s_w[kMaxWideStreams];
    if (threadIdx.x < num_streams) {
        const uint32_t s = threadIdx.x;
        s_rho[s] = 1.0f - max_forget * sigmoid_f32(-retention_logits[s]);
        s_w[s] = 2.0f * sigmoid_f32(write_logits[s]);
    }
    ::extensa::pdl_wait();
    __syncthreads();

    const uint64_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) {
        const uint64_t db_idx = b * dim + d;
        float delta = load_elem<DeltaBf16>(delta_a, db_idx);
        if constexpr (HasDeltaB) {
            delta += load_elem<DeltaBf16>(delta_b, db_idx);
        }
        const uint64_t h_base = b * num_streams * dim + d;
        if (num_streams == 3u) {
#pragma unroll
            for (uint32_t s = 0u; s < 3u; ++s) {
                const uint64_t off = h_base + static_cast<uint64_t>(s) * dim;
                const float h_old = bf16_to_f32(H_bf16[off]);
                const float h_new = fmaf(s_w[s], delta, s_rho[s] * h_old);
                H_bf16[off] = f32_to_bf16(h_new);
                if (H_f32_out != nullptr) H_f32_out[off] = h_new;
            }
        } else {
            for (uint32_t s = 0u; s < num_streams; ++s) {
                const uint64_t off = h_base + static_cast<uint64_t>(s) * dim;
                const float h_old = bf16_to_f32(H_bf16[off]);
                const float h_new = fmaf(s_w[s], delta, s_rho[s] * h_old);
                H_bf16[off] = f32_to_bf16(h_new);
                if (H_f32_out != nullptr) H_f32_out[off] = h_new;
            }
        }
    }
    ::extensa::pdl_trigger();
}

// Unified fused kernel: optional FP32 Write -> BF16 H' + Read 1 + RMSNorm (+ optional MXFP8 quant)
// + optional Read 2 + RMSNorm (+ optional MXFP8 quant) in ONE pass over H!
// 1 CTA per token b; each warp of 32 lanes owns contiguous 32-element MXFP8 blocks.
template <bool DoWrite, bool HasDeltaB, bool DeltaBf16, bool GammaBf16, bool DoRead2, uint32_t BlockThreads>
__global__ void __launch_bounds__(BlockThreads, (BlockThreads == 256u) ? 2 : 1)
wide_res_fused_kernel(WideWriteDualReadParams p) {
    constexpr uint32_t kNumWarps = BlockThreads >> 5;
    const uint64_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dim = p.dim;
    const uint32_t num_streams = p.num_streams;

    __shared__ float s_rho[kMaxWideStreams];
    __shared__ float s_w[kMaxWideStreams];
    __shared__ float s_r1[kMaxWideStreams];
    __shared__ float s_r2[kMaxWideStreams];
    __shared__ float s_ss1[kNumWarps];
    __shared__ float s_ss2[kNumWarps];

    if (tid < num_streams) {
        if constexpr (DoWrite) {
            s_rho[tid] = 1.0f - p.max_forget * sigmoid_f32(-p.retention_logits[tid]);
            s_w[tid] = 2.0f * sigmoid_f32(p.write_logits[tid]);
        }
        s_r1[tid] = sigmoid_f32(p.read1_logits[tid]);
        if constexpr (DoRead2) {
            s_r2[tid] = sigmoid_f32(p.read2_logits[tid]);
        }
    }
    ::extensa::pdl_wait();
    __syncthreads();

    const uint64_t h_tok_base = b * num_streams * dim;
    const uint64_t d_tok_base = b * dim;
    const uint32_t n_chunks = (dim + BlockThreads - 1u) / BlockThreads;

    if (n_chunks <= kMaxRegChunks) {
        float reg_x1[kMaxRegChunks];
        float reg_x2[DoRead2 ? kMaxRegChunks : 1u];
        float ss1 = 0.0f;
        float ss2 = 0.0f;

#pragma unroll
        for (uint32_t c = 0u; c < kMaxRegChunks; ++c) {
            float x1 = 0.0f;
            float x2 = 0.0f;
            if (c < n_chunks) {
                const uint32_t g = c * kNumWarps + wid;
                const uint32_t d = g * 32u + lane;
                if (d < dim) {
                    float delta = 0.0f;
                    if constexpr (DoWrite) {
                        delta = load_elem<DeltaBf16>(p.delta_a, d_tok_base + d);
                        if constexpr (HasDeltaB) {
                            delta += load_elem<DeltaBf16>(p.delta_b, d_tok_base + d);
                        }
                    }
                    if (num_streams == 3u) {
#pragma unroll
                        for (uint32_t s = 0u; s < 3u; ++s) {
                            const uint64_t off = h_tok_base + static_cast<uint64_t>(s) * dim + d;
                            float h = bf16_to_f32(p.H_bf16[off]);
                            if constexpr (DoWrite) {
                                const uint16_t hb = f32_to_bf16(fmaf(s_w[s], delta, s_rho[s] * h));
                                p.H_bf16[off] = hb;
                                h = bf16_to_f32(hb);
                            }
                            x1 = fmaf(s_r1[s], h, x1);
                            if constexpr (DoRead2) {
                                x2 = fmaf(s_r2[s], h, x2);
                            }
                        }
                    } else {
                        for (uint32_t s = 0u; s < num_streams; ++s) {
                            const uint64_t off = h_tok_base + static_cast<uint64_t>(s) * dim + d;
                            float h = bf16_to_f32(p.H_bf16[off]);
                            if constexpr (DoWrite) {
                                const uint16_t hb = f32_to_bf16(fmaf(s_w[s], delta, s_rho[s] * h));
                                p.H_bf16[off] = hb;
                                h = bf16_to_f32(hb);
                            }
                            x1 = fmaf(s_r1[s], h, x1);
                            if constexpr (DoRead2) {
                                x2 = fmaf(s_r2[s], h, x2);
                            }
                        }
                    }
                }
            }
            reg_x1[c] = x1;
            ss1 = fmaf(x1, x1, ss1);
            if constexpr (DoRead2) {
                reg_x2[c] = x2;
                ss2 = fmaf(x2, x2, ss2);
            }
        }

        ss1 = warp_sum(ss1);
        if (lane == 0u) s_ss1[wid] = ss1;
        if constexpr (DoRead2) {
            ss2 = warp_sum(ss2);
            if (lane == 0u) s_ss2[wid] = ss2;
        }
        __syncthreads();

        float tot1 = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kNumWarps; ++w) tot1 += s_ss1[w];
        const float inv_rms1 = rsqrtf(tot1 / static_cast<float>(dim) + p.eps1);

        float inv_rms2 = 0.0f;
        if constexpr (DoRead2) {
            float tot2 = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < kNumWarps; ++w) tot2 += s_ss2[w];
            inv_rms2 = rsqrtf(tot2 / static_cast<float>(dim) + p.eps2);
        }

        const bool q1 = (p.out1_fp8.fp8_out != nullptr);
        const bool q2 = DoRead2 && (p.out2_fp8.fp8_out != nullptr);
#pragma unroll
        for (uint32_t c = 0u; c < kMaxRegChunks; ++c) {
            if (c < n_chunks) {
                const uint32_t g = c * kNumWarps + wid;
                const uint32_t d = g * 32u + lane;
                const bool active = (d < dim);
                float y1 = 0.0f;
                if (active) {
                    y1 = reg_x1[c] * inv_rms1 * load_elem<GammaBf16>(p.gamma1, d);
                    if (p.out1_bf16 != nullptr) p.out1_bf16[d_tok_base + d] = f32_to_bf16(y1);
                    if (p.out1_f32 != nullptr) p.out1_f32[d_tok_base + d] = y1;
                }
                if (q1) {
                    quantize_warp32_mxfp8(y1, active, b + p.out1_fp8.row_offset, g, dim, d, d_tok_base, p.out1_fp8);
                }
                if constexpr (DoRead2) {
                    float y2 = 0.0f;
                    if (active) {
                        y2 = reg_x2[c] * inv_rms2 * load_elem<GammaBf16>(p.gamma2, d);
                        if (p.out2_bf16 != nullptr) p.out2_bf16[d_tok_base + d] = f32_to_bf16(y2);
                        if (p.out2_f32 != nullptr) p.out2_f32[d_tok_base + d] = y2;
                    }
                    if (q2) {
                        quantize_warp32_mxfp8(y2, active, b + p.out2_fp8.row_offset, g, dim, d, d_tok_base, p.out2_fp8);
                    }
                }
            }
        }
    } else {
        // General 2-pass fallback for arbitrarily large dim > BlockThreads * kMaxRegChunks.
        float ss1 = 0.0f;
        float ss2 = 0.0f;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t g = c * kNumWarps + wid;
            const uint32_t d = g * 32u + lane;
            if (d < dim) {
                float delta = 0.0f;
                if constexpr (DoWrite) {
                    delta = load_elem<DeltaBf16>(p.delta_a, d_tok_base + d);
                    if constexpr (HasDeltaB) {
                        delta += load_elem<DeltaBf16>(p.delta_b, d_tok_base + d);
                    }
                }
                float x1 = 0.0f;
                float x2 = 0.0f;
                for (uint32_t s = 0u; s < num_streams; ++s) {
                    const uint64_t off = h_tok_base + static_cast<uint64_t>(s) * dim + d;
                    float h = bf16_to_f32(p.H_bf16[off]);
                    if constexpr (DoWrite) {
                        const uint16_t hb = f32_to_bf16(fmaf(s_w[s], delta, s_rho[s] * h));
                        p.H_bf16[off] = hb;
                        h = bf16_to_f32(hb);
                    }
                    x1 = fmaf(s_r1[s], h, x1);
                    if constexpr (DoRead2) x2 = fmaf(s_r2[s], h, x2);
                }
                ss1 = fmaf(x1, x1, ss1);
                if constexpr (DoRead2) ss2 = fmaf(x2, x2, ss2);
            }
        }
        ss1 = warp_sum(ss1);
        if (lane == 0u) s_ss1[wid] = ss1;
        if constexpr (DoRead2) {
            ss2 = warp_sum(ss2);
            if (lane == 0u) s_ss2[wid] = ss2;
        }
        __syncthreads();

        float tot1 = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kNumWarps; ++w) tot1 += s_ss1[w];
        const float inv_rms1 = rsqrtf(tot1 / static_cast<float>(dim) + p.eps1);

        float inv_rms2 = 0.0f;
        if constexpr (DoRead2) {
            float tot2 = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < kNumWarps; ++w) tot2 += s_ss2[w];
            inv_rms2 = rsqrtf(tot2 / static_cast<float>(dim) + p.eps2);
        }

        const bool q1 = (p.out1_fp8.fp8_out != nullptr);
        const bool q2 = DoRead2 && (p.out2_fp8.fp8_out != nullptr);
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t g = c * kNumWarps + wid;
            const uint32_t d = g * 32u + lane;
            const bool active = (d < dim);
            float x1 = 0.0f;
            float x2 = 0.0f;
            if (active) {
                for (uint32_t s = 0u; s < num_streams; ++s) {
                    const float h = bf16_to_f32(p.H_bf16[h_tok_base + static_cast<uint64_t>(s) * dim + d]);
                    x1 = fmaf(s_r1[s], h, x1);
                    if constexpr (DoRead2) x2 = fmaf(s_r2[s], h, x2);
                }
            }
            float y1 = 0.0f;
            if (active) {
                y1 = x1 * inv_rms1 * load_elem<GammaBf16>(p.gamma1, d);
                if (p.out1_bf16 != nullptr) p.out1_bf16[d_tok_base + d] = f32_to_bf16(y1);
                if (p.out1_f32 != nullptr) p.out1_f32[d_tok_base + d] = y1;
            }
            if (q1) {
                quantize_warp32_mxfp8(y1, active, b + p.out1_fp8.row_offset, g, dim, d, d_tok_base, p.out1_fp8);
            }
            if constexpr (DoRead2) {
                float y2 = 0.0f;
                if (active) {
                    y2 = x2 * inv_rms2 * load_elem<GammaBf16>(p.gamma2, d);
                    if (p.out2_bf16 != nullptr) p.out2_bf16[d_tok_base + d] = f32_to_bf16(y2);
                    if (p.out2_f32 != nullptr) p.out2_f32[d_tok_base + d] = y2;
                }
                if (q2) {
                    quantize_warp32_mxfp8(y2, active, b + p.out2_fp8.row_offset, g, dim, d, d_tok_base, p.out2_fp8);
                }
            }
        }
    }
    ::extensa::pdl_trigger();
}

template <bool DoWrite, bool HasDeltaB, bool DeltaBf16, bool GammaBf16, bool DoRead2>
bool launch_wide_fused(const WideWriteDualReadParams& p, cudaStream_t s, std::string& err) {
    if (p.dim <= 3072u) {
        wide_res_fused_kernel<DoWrite, HasDeltaB, DeltaBf16, GammaBf16, DoRead2, 256u>
            <<<p.batch, 256u, 0, s>>>(p);
    } else {
        wide_res_fused_kernel<DoWrite, HasDeltaB, DeltaBf16, GammaBf16, DoRead2, 512u>
            <<<p.batch, 512u, 0, s>>>(p);
    }
    return check_launch("wide_res_fused_kernel", err);
}

template <bool DoWrite, bool HasDeltaB, bool DeltaBf16>
bool dispatch_wide_fused_gamma_read2(const WideWriteDualReadParams& p, cudaStream_t s, std::string& err) {
    const bool do_r2 = (p.read2_logits != nullptr);
    if (p.gamma_is_bf16) {
        return do_r2 ? launch_wide_fused<DoWrite, HasDeltaB, DeltaBf16, true, true>(p, s, err)
                     : launch_wide_fused<DoWrite, HasDeltaB, DeltaBf16, true, false>(p, s, err);
    } else {
        return do_r2 ? launch_wide_fused<DoWrite, HasDeltaB, DeltaBf16, false, true>(p, s, err)
                     : launch_wide_fused<DoWrite, HasDeltaB, DeltaBf16, false, false>(p, s, err);
    }
}

}  // namespace

bool wide_res_init(const uint16_t* emb_bf16_dev,
                   uint16_t* H_bf16_dev,
                   uint32_t dim,
                   uint32_t batch,
                   void* stream,
                   std::string& err,
                   uint32_t num_streams) {
    if (batch == 0u || dim == 0u) return true;
    if (emb_bf16_dev == nullptr || H_bf16_dev == nullptr || num_streams == 0u || num_streams > kMaxWideStreams) {
        err = "wide_res_init: invalid argument";
        return false;
    }
    const bool vec8 = ((dim & 7u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(emb_bf16_dev) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(H_bf16_dev) & 15u) == 0u);
    const uint32_t work = vec8 ? (dim >> 3) : dim;
    const dim3 grid((work + 255u) / 256u, batch);
    wide_res_init_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        emb_bf16_dev, H_bf16_dev, dim, num_streams);
    return check_launch("wide_res_init", err);
}

bool wide_res_read_rmsnorm(const uint16_t* H_bf16_dev,
                           const float* read_logits_dev,
                           const float* gamma_f32_dev,
                           uint16_t* out_bf16_dev,
                           float* out_f32_dev,
                           uint32_t dim,
                           uint32_t batch,
                           float eps,
                           void* stream,
                           std::string& err,
                           uint32_t num_streams,
                           WideResFp8QuantOut fp8_out) {
    WideWriteDualReadParams p{};
    p.H_bf16 = const_cast<uint16_t*>(H_bf16_dev);
    p.read1_logits = read_logits_dev;
    p.gamma1 = gamma_f32_dev;
    p.eps1 = eps;
    p.out1_bf16 = out_bf16_dev;
    p.out1_f32 = out_f32_dev;
    p.out1_fp8 = fp8_out;
    p.gamma_is_bf16 = false;
    p.dim = dim;
    p.batch = batch;
    p.num_streams = num_streams;
    return wide_write_dual_read_rmsnorm(p, stream, err);
}

bool wide_res_read_rmsnorm_bf16_gamma(const uint16_t* H_bf16_dev,
                                      const float* read_logits_dev,
                                      const uint16_t* gamma_bf16_dev,
                                      uint16_t* out_bf16_dev,
                                      float* out_f32_dev,
                                      uint32_t dim,
                                      uint32_t batch,
                                      float eps,
                                      void* stream,
                                      std::string& err,
                                      uint32_t num_streams,
                                      WideResFp8QuantOut fp8_out) {
    WideWriteDualReadParams p{};
    p.H_bf16 = const_cast<uint16_t*>(H_bf16_dev);
    p.read1_logits = read_logits_dev;
    p.gamma1 = gamma_bf16_dev;
    p.eps1 = eps;
    p.out1_bf16 = out_bf16_dev;
    p.out1_f32 = out_f32_dev;
    p.out1_fp8 = fp8_out;
    p.gamma_is_bf16 = true;
    p.dim = dim;
    p.batch = batch;
    p.num_streams = num_streams;
    return wide_write_dual_read_rmsnorm(p, stream, err);
}

bool wide_res_write(uint16_t* H_bf16_dev,
                    const void* delta_a_dev,
                    const void* delta_b_dev,
                    bool delta_is_bf16,
                    const float* write_logits_dev,
                    const float* retention_logits_dev,
                    uint32_t dim,
                    uint32_t batch,
                    float max_forget,
                    void* stream,
                    std::string& err,
                    uint32_t num_streams,
                    float* H_f32_out_dev) {
    if (batch == 0u || dim == 0u) return true;
    if (H_bf16_dev == nullptr || delta_a_dev == nullptr || write_logits_dev == nullptr ||
        retention_logits_dev == nullptr || num_streams == 0u || num_streams > kMaxWideStreams) {
        err = "wide_res_write: invalid argument";
        return false;
    }
    const dim3 grid((dim + 255u) / 256u, batch);
    auto s = static_cast<cudaStream_t>(stream);
    const bool has_b = (delta_b_dev != nullptr);
    if (delta_is_bf16) {
        if (has_b) {
            wide_res_write_kernel<true, true><<<grid, 256u, 0, s>>>(
                H_bf16_dev, delta_a_dev, delta_b_dev, write_logits_dev, retention_logits_dev,
                H_f32_out_dev, dim, num_streams, max_forget);
        } else {
            wide_res_write_kernel<false, true><<<grid, 256u, 0, s>>>(
                H_bf16_dev, delta_a_dev, delta_b_dev, write_logits_dev, retention_logits_dev,
                H_f32_out_dev, dim, num_streams, max_forget);
        }
    } else {
        if (has_b) {
            wide_res_write_kernel<true, false><<<grid, 256u, 0, s>>>(
                H_bf16_dev, delta_a_dev, delta_b_dev, write_logits_dev, retention_logits_dev,
                H_f32_out_dev, dim, num_streams, max_forget);
        } else {
            wide_res_write_kernel<false, false><<<grid, 256u, 0, s>>>(
                H_bf16_dev, delta_a_dev, delta_b_dev, write_logits_dev, retention_logits_dev,
                H_f32_out_dev, dim, num_streams, max_forget);
        }
    }
    return check_launch("wide_res_write", err);
}

bool wide_write_dual_read_rmsnorm(const WideWriteDualReadParams& p,
                                  void* stream,
                                  std::string& err) {
    if (p.batch == 0u || p.dim == 0u) return true;
    if (p.H_bf16 == nullptr || p.read1_logits == nullptr || p.gamma1 == nullptr ||
        p.num_streams == 0u || p.num_streams > kMaxWideStreams) {
        err = "wide_write_dual_read_rmsnorm: invalid H/read1/num_streams";
        return false;
    }
    if (p.delta_a != nullptr && (p.write_logits == nullptr || p.retention_logits == nullptr)) {
        err = "wide_write_dual_read_rmsnorm: write_logits and retention_logits required when delta_a != nullptr";
        return false;
    }
    if (p.read2_logits != nullptr && p.gamma2 == nullptr) {
        err = "wide_write_dual_read_rmsnorm: gamma2 required when read2_logits != nullptr";
        return false;
    }
    if ((p.out1_fp8.fp8_out != nullptr || p.out2_fp8.fp8_out != nullptr) && ((p.dim & 31u) != 0u)) {
        err = "wide_write_dual_read_rmsnorm: dim must be a multiple of 32 for per-32 MXFP8 quant";
        return false;
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (p.delta_a == nullptr) {
        return dispatch_wide_fused_gamma_read2<false, false, true>(p, s, err);
    }
    if (p.delta_is_bf16) {
        return (p.delta_b != nullptr)
                   ? dispatch_wide_fused_gamma_read2<true, true, true>(p, s, err)
                   : dispatch_wide_fused_gamma_read2<true, false, true>(p, s, err);
    } else {
        return (p.delta_b != nullptr)
                   ? dispatch_wide_fused_gamma_read2<true, true, false>(p, s, err)
                   : dispatch_wide_fused_gamma_read2<true, false, false>(p, s, err);
    }
}

}  // namespace extensa::models::mistral5::kernels
